# -*- coding: utf-8 -*-
"""sweep6_full.py — Consolidated ALL-6-venue x 4-feed Family A FULL census (571 configs).

User's literal spec: every one of the six exchanges contributes to each of the four feeds
(BTC spot/perp, XRP spot/perp), INCLUDING HTX BTC-spot. Only the panel input changes; the
engine, ports, fees, stops, exits and execution reference are the frozen kit, untouched.

Pooling (verbatim lovo_ablation / panel.build_day):
  buy_usd[feed]  = sum_v taker_buy_quote_volume_v
  sell_usd[feed] = sum_v max(quote_volume_v - taker_buy_quote_volume_v, 0.0)
Execution OHLC = Binance XRP-perp reference (cfg reference_feed). Engine 1dc8ca7e...

Modes:
  equiv : BN4-only Aug 1-31 -> cross_audit_study.run_census(aug_mode=True) -> 53 anchors EXACT.
  probe : 1 day, pool+bn4, measures seconds/variant-day.
  full  : --panel pool|bn4 --days-file F -> census_with_rows over those days (mergeable).

Fail-closed: every minute of every feed must have exactly the declared source count.
Outputs -> GitHub Actions artifact only. ZERO writes to any canonical HF prefix.
"""
import argparse, datetime, json, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import panel as P
import run_study as RS
import cross_audit_study as CA
import refine_tighten_study as RT

SERIES = P.SERIES
VENUES6 = ["binance", "bybit", "okx", "kucoin", "gate", "htx"]
BN_PREFIX = {"2026-01": "parquet_2026-01", "2026-02": "parquet_2026-02", "2026-03": "parquet_2026-03",
             "2026-04": "parquet_2026-04", "2026-05": "parquet_2026-05", "2026-06": "parquet_2026-06",
             "2026-07": "parquet_july", "2026-08": "parquet"}
VENUE_PREFIX = {"bybit": "parquet_bybit_%s", "okx": "parquet_okx_%s", "kucoin": "parquet_kucoin_%s",
                "gate": "parquet_gate_%s", "htx": "parquet_htx_%s"}
MONTHS_8 = ["2026-%02d" % i for i in range(1, 9)]
HTX_LAST_DAY = "2026-08-03"          # HTX archive ends here (proven 404 x3 for Aug 4+)
OKX_EXCL = {"2026-02-07", "2026-03-28"}
HTX_EXCL = {"2026-04-26", "2026-04-27", "2026-05-26", "2026-05-27"}


def month_days(m):
    import calendar
    y, mo = int(m[:4]), int(m[5:7])
    nd = calendar.monthrange(y, mo)[1]
    d0 = datetime.date(y, mo, 1)
    days = [(d0 + datetime.timedelta(days=i)).isoformat() for i in range(nd)]
    ms = [int(datetime.datetime(y, mo, i + 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
          for i in range(nd)]
    return days, ms


def build_mask(excl_okx, excl_htx):
    """209 constant-membership days: Jan1-Aug3 minus OKX/HTX exclusions."""
    days = []
    for m in MONTHS_8:
        dl, _ = month_days(m)
        for d in dl:
            if d > HTX_LAST_DAY:
                continue
            if d in excl_okx or d in excl_htx:
                continue
            days.append(d)
    return sorted(days)


def _extract_excluded(obj):
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("excluded_days", "quarantined_days", "quarantine_days", "days") and isinstance(v, list):
                out |= {x for x in v if isinstance(x, str) and len(x) == 10 and x.startswith("2026-")}
            else:
                out |= _extract_excluded(v)
    elif isinstance(obj, list):
        for x in obj:
            out |= _extract_excluded(x)
    return out


HTX_AUG_PARTIAL = "parquet_htx_2026-08_partial"   # A1: published PARTIAL prefix (Aug 1-3 only)


def _pick_one(files, prefix):
    hits = sorted(f for f in files if f.startswith(prefix + "/") and f.endswith(".parquet"))
    if len(hits) != 1:
        raise RuntimeError("expected 1 parquet under %s/, got %r (fail-closed)" % (prefix, hits))
    return hits[0]


def resolve_paths(files):
    """Pure offline (venue, month) -> HF parquet mapping. A1: HTX Aug resolves ONLY to the
    published partial prefix; a full-month HTX Aug prefix is ambiguous => STOP. Every missing
    month now RAISES at resolve time (pre-A1 silently skipped -> late crash in the builder)."""
    paths = {}
    for m in MONTHS_8:
        paths[("binance", m)] = _pick_one(files, BN_PREFIX[m])
        for v in ("bybit", "okx", "kucoin", "gate"):
            paths[(v, m)] = _pick_one(files, VENUE_PREFIX[v] % m)
        if m < "2026-08":
            paths[("htx", m)] = _pick_one(files, VENUE_PREFIX["htx"] % m)
        else:
            full = sorted(f for f in files
                          if f.startswith("parquet_htx_2026-08/") and f.endswith(".parquet"))
            if full:
                raise RuntimeError("HTX Aug full-month prefix present %r; A1 expects partial-only "
                                   "(ambiguous publication, fail-closed)" % full)
            paths[("htx", m)] = _pick_one(files, HTX_AUG_PARTIAL)
    return paths


def _hf_retry(fn, *a, **kw):
    """A2: bounded retry (5 attempts; 20/40/80/160 s backoff) for TRANSIENT HF transport
    errors only (429 / 5xx / connection resets). 401/403/404 and any other error re-raise
    immediately. Transport-only: no data semantics change; missing files still fail closed."""
    delays = (20, 40, 80, 160)
    for i in range(5):
        try:
            return fn(*a, **kw)
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            s = str(e)
            transient = code in (429, 500, 502, 503, 504) or any(
                t in s for t in ("429", "Too Many Requests", "500 Server Error", "502 Server Error",
                                 "503 Server Error", "504 Server Error", "ConnectionError",
                                 "ReadTimeout", "ConnectTimeout", "RemoteDisconnected", "Connection reset"))
            if not transient or i == 4:
                raise
            time.sleep(delays[i])


def resolve_hf(repo, token):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=token)
    files = set(_hf_retry(api.list_repo_files, repo_id=repo, repo_type="dataset"))
    paths = resolve_paths(files)
    excl = {"okx": set(OKX_EXCL), "htx": set(HTX_EXCL)}
    for v, ms in (("okx", ["2026-02", "2026-03"]), ("htx", ["2026-04", "2026-05"])):
        for m in ms:
            fn = "meta/%s_quarantine_%s.json" % (v, m)
            if fn in files:
                lp = _hf_retry(hf_hub_download, repo_id=repo, repo_type="dataset", filename=fn, token=token)
                excl[v] |= _extract_excluded(json.load(open(lp, encoding="utf-8")))
    return paths, excl, hf_hub_download


def load_month(local_path, days_ms):
    """dict[(asset,market)][day_ms] = (buy, sell, O, H, L, C) float64[1440]. Fail-closed."""
    df = pd.read_parquet(local_path, columns=["asset", "market", "open_time_ms", "open", "high",
                                              "low", "close", "quote_volume", "taker_buy_quote_volume"])
    out = {}
    for (a, mk), g in df.groupby(["asset", "market"], sort=False):
        g = g.sort_values("open_time_ms")
        t = g["open_time_ms"].to_numpy(dtype="int64")
        qv = g["quote_volume"].to_numpy(dtype="float64")
        tbq = g["taker_buy_quote_volume"].to_numpy(dtype="float64")
        sell = np.maximum(qv - tbq, 0.0)
        o, h, l, c = (g[k].to_numpy(dtype="float64") for k in ("open", "high", "low", "close"))
        ds = (t // 86400000) * 86400000
        by_day = {}
        for dms in days_ms:
            mask = ds == dms
            if int(mask.sum()) != 1440:
                raise RuntimeError("%s %s_%s day_ms=%d rows=%d != 1440" %
                                   (local_path, a, mk, dms, int(mask.sum())))
            by_day[dms] = (tbq[mask], sell[mask], o[mask], h[mask], l[mask], c[mask])
        out[(a, mk)] = by_day
    return out


def build_panel(day, venues_data, venues, ref_venue="binance"):
    """Sum buy/sell across `venues` per feed; OHLC from ref_venue XRP-perp. Fail-closed on membership."""
    dms = int(datetime.datetime.fromisoformat(day).replace(tzinfo=datetime.timezone.utc).timestamp() * 1000)
    mins = dms + np.arange(1440, dtype="int64") * 60000
    cb = np.zeros((1440, 4)); cs = np.zeros((1440, 4))
    for si, (a, mk) in enumerate(SERIES):
        for v in venues:
            if v not in venues_data or (a, mk) not in venues_data[v]:
                raise RuntimeError("MEMBERSHIP %s %s %s_%s absent venue/feed (fail-closed)" % (day, v, a, mk))
            arr = venues_data[v][(a, mk)].get(dms)
            if arr is None:
                raise RuntimeError("MEMBERSHIP %s %s %s_%s missing day (fail-closed)" % (day, v, a, mk))
            cb[:, si] += arr[0]
            cs[:, si] += arr[1]
    ra, rm = "XRP", "perpetual"
    ref = venues_data[ref_venue][(ra, rm)].get(dms)
    if ref is None:
        raise RuntimeError("REFERENCE %s %s missing (fail-closed)" % (day, ref_venue))
    return dict(folder="sweep6:%s:%s" % ("+".join(venues), day), mins=mins,
                O=ref[2], H=ref[3], L=ref[4], C=ref[5], cb=cb, cs=cs,
                recon=0.0, source_count=len(venues))


def census_with_rows(A, panels, days, cfg, grid, lo, n):
    """Mirror of cross_audit_study.run_census (frozen primitives) that RETAINS rows_by_day so
    shards can be merged and RS.aggregate recomputed over the full day set. Equivalence gates
    identical: sim_custom static_06/both == A.sim, tighten NONE == A.sim, trade-for-trade EVERY day."""
    cache = {d: {} for d in days}
    tr_cache = {}
    for day in days:
        d = panels[day]
        tr = np.zeros(n); tr[0] = d["H"][0] - d["L"][0]
        for idx in range(1, n):
            tr[idx] = max(d["H"][idx] - d["L"][idx], abs(d["H"][idx] - d["C"][idx - 1]),
                          abs(d["L"][idx] - d["C"][idx - 1]))
        tr_cache[day] = tr
    out = {}

    def agg_of(per_day, rbd):
        a = RS.aggregate(per_day, days, rbd, cfg["rubric"])
        a["rubric"]["exploratory_pass"] = a["rubric"].pop("certified")
        return a

    all_cells = list(grid["cells"]) + [dict(c, windows=[t[0] for t in c["triples"]], k=None, th=None)
                                       for c in grid.get("mixed_k_cells", [])]
    mixed_by_id = {c["id"]: c for c in grid.get("mixed_k_cells", [])}
    for c in all_cells:
        per_day, rbd = {}, {}
        for day in days:
            d = panels[day]
            if c["id"] in mixed_by_id:
                jd, ju = CA.joint_triples(A, d, mixed_by_id[c["id"]]["triples"], cache[day])
            else:
                jd, ju = RS.joint_masks(A, d, tuple(c["windows"]), c["k"], c["th"], cache[day])
            tr = A.sim(A.fresh(jd), A.fresh(ju), ju, jd, c["side"], d["O"], d["H"], d["L"], d["C"], lo, n)
            per_day[day] = RS.metrics(tr, d, n)
            rbd[day] = CA._collect(tr, d, day)
        out[c["id"]] = dict(id=c["id"], kind="none", windows=c["windows"], k=c["k"], th=c["th"],
                            side=c["side"], family=c.get("family"),
                            triples=mixed_by_id[c["id"]]["triples"] if c["id"] in mixed_by_id else None,
                            per_day=per_day, rows=rbd, aggregate=agg_of(per_day, rbd))

    ax = grid["audit_axis"]
    ax_cells = {c["id"]: c for c in grid["cells"] if c["id"] in ax["cells"]}
    eq_custom = {}
    for cid in ax["cells"]:
        c = ax_cells[cid]
        variants = [("STOP_" + sm, "both", sm) for sm in ax["stop_modes"]] + \
                   [("MODE_" + m, m, "static_06") for m in ax["side_modes"]]
        per_var = {v[0]: {"per_day": {}, "rows": {}} for v in variants}
        eq = dict(days_checked=0, trades_compared=0, mismatches=0)
        for day in days:
            d = panels[day]
            jd, ju = RS.joint_masks(A, d, tuple(c["windows"]), c["k"], c["th"], cache[day])
            fdn, fup = A.fresh(jd), A.fresh(ju)
            frozen = A.sim(fdn, fup, ju, jd, "both", d["O"], d["H"], d["L"], d["C"], lo, n)
            port0 = CA.sim_custom(A, fdn, fup, ju, jd, d["O"], d["H"], d["L"], d["C"], lo, n,
                                  side_mode="both", stop_mode="static_06", tr=tr_cache[day])
            ok, why = RT.trades_equal(frozen, port0)
            if not ok:
                raise RuntimeError("SIM_CUSTOM EQUIVALENCE FAILED %s %s: %s" % (cid, day, why))
            eq["days_checked"] += 1; eq["trades_compared"] += len(frozen)
            for vname, smode, stopm in variants:
                tr = CA.sim_custom(A, fdn, fup, ju, jd, d["O"], d["H"], d["L"], d["C"], lo, n,
                                   side_mode=smode, stop_mode=stopm, tr=tr_cache[day])
                per_var[vname]["per_day"][day] = RS.metrics(tr, d, n)
                per_var[vname]["rows"][day] = CA._collect(tr, d, day)
        eq_custom[cid] = eq
        for vname, smode, stopm in variants:
            vid = "%s__%s" % (cid, vname)
            pd_, rb = per_var[vname]["per_day"], per_var[vname]["rows"]
            out[vid] = dict(id=vid, kind="audit", cell=cid, side_mode=smode, stop_mode=stopm,
                            per_day=pd_, rows=rb, aggregate=agg_of(pd_, rb))

    tg = grid["tighten"]; tg_cells = {c["id"]: c for c in grid["cells"] if c["id"] in tg["cells"]}
    wc = tg["warning_cell"]; eq_tg = {}
    for cid in tg["cells"]:
        c = tg_cells[cid]
        per_buf = {b: {"per_day": {}, "rows": {}} for b in tg["buffers_bps"]}
        eq = dict(days_checked=0, trades_compared=0, mismatches=0)
        for day in days:
            d = panels[day]
            jd, ju = RS.joint_masks(A, d, tuple(c["windows"]), c["k"], c["th"], cache[day])
            wjd, wju = RS.joint_masks(A, d, tuple(wc["windows"]), wc["k"], wc["th"], cache[day])
            fdn, fup = A.fresh(jd), A.fresh(ju)
            frozen = A.sim(fdn, fup, ju, jd, "both", d["O"], d["H"], d["L"], d["C"], lo, n)
            port0 = RT.sim_tighten(A, fdn, fup, ju, jd, wju, wjd, d["O"], d["H"], d["L"], d["C"], None, lo, n)
            ok, why = RT.trades_equal(frozen, port0)
            if not ok:
                raise RuntimeError("TIGHTEN EQUIVALENCE FAILED %s %s: %s" % (cid, day, why))
            eq["days_checked"] += 1; eq["trades_compared"] += len(frozen)
            for b in tg["buffers_bps"]:
                tr = frozen if b is None else RT.sim_tighten(A, fdn, fup, ju, jd, wju, wjd,
                                                             d["O"], d["H"], d["L"], d["C"], b, lo, n)
                per_buf[b]["per_day"][day] = RS.metrics(tr, d, n)
                per_buf[b]["rows"][day] = CA._collect(tr, d, day)
        eq_tg[cid] = eq
        for b in tg["buffers_bps"]:
            vid = "%s__%s" % (cid, "NONE" if b is None else "%db" % b)
            pd_, rb = per_buf[b]["per_day"], per_buf[b]["rows"]
            out[vid] = dict(id=vid, kind="tighten", cell=cid, buf_bps=b, per_day=pd_, rows=rb,
                            aggregate=agg_of(pd_, rb), extras=RT.extras([t for day in days for t in rb[day]], pd_, days))
    return out, dict(sim_custom=eq_custom, tighten=eq_tg)


def build_panels_for_days(days, venues, paths, hf_download, token, repo):
    """Load month-by-month (RAM-light), build one panel per day, free venue arrays each month."""
    by_month = {}
    for d in days:
        by_month.setdefault(d[:7], []).append(d)
    panels = {}
    for m, dl in sorted(by_month.items()):
        _, mslist = month_days(m)
        ms_set = {int(datetime.datetime.fromisoformat(d).replace(tzinfo=datetime.timezone.utc).timestamp() * 1000)
                  for d in dl}
        vdata = {}
        for v in venues:
            key = (v, m)
            if key not in paths:
                raise RuntimeError("NO HF PARQUET for %s %s (fail-closed)" % (v, m))
            lp = _hf_retry(hf_download, repo_id=repo, repo_type="dataset", filename=paths[key], token=token)
            vdata[v] = load_month(lp, sorted(ms_set))
        for d in dl:
            panels[d] = build_panel(d, vdata, venues)
        del vdata
    return panels


def _meta(engine, grid_path, cfg, days, panel, venues, mask_excl):
    return dict(lane="sweep6-full", engine_sha256=SG.sha256(engine),
                grid_sha256=SG.sha256(grid_path), config_sha256=SG.sha256(SG.CFG_PATH),
                kit_version=cfg["kit_version"], panel=panel, venues=venues, days=days,
                n_days=len(days), mask_exclusions=sorted(mask_excl),
                status="DESCRIPTIVE_HYPOTHESIS_NOT_EVIDENCE",
                labels=["consolidated all-6-venue x 4-feed USD sum (identity USDT FX)",
                        "execution = Binance XRP-perp reference prints, zero slippage/funding",
                        "frozen engine 1dc8ca7e; ports equivalence-gated every day",
                        "fees net13=2.6 / net50=10.0 bps RT", "no orders, no trading API keys",
                        "multiplicity: BH-FDR 0.05 across 571; selector=consistency not argmax"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--mode", required=True, choices=["equiv", "probe", "full"])
    ap.add_argument("--panel", default="pool", choices=["pool", "bn4"])
    ap.add_argument("--days-file", default=None)
    ap.add_argument("--days", default=None, help="comma list of days (full mode)")
    ap.add_argument("--day", default="2026-01-05")
    ap.add_argument("--none-grid", default=os.path.join(HERE, "cross_audit_cells.json"))
    ap.add_argument("--repo", default=os.environ.get("HF_DATASET_REPO", "rishavkumar/xrp-btc-flow"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = SG.load_config()
    A = SG.load_engine(a.engine, cfg)                 # hash + constants gate (before)
    n = cfg["frozen"]["N"]; lo = cfg["frozen"]["LO"]
    grid = json.load(open(a.none_grid, encoding="utf-8"))
    if SG.sha256(a.none_grid) != "3101720738fba3c8ef19f7bba09ea45dadea7b386d5fb623f619b2cdcdf9c46c":
        raise RuntimeError("GRID SHA DRIFT (fail-closed)")
    CA.validate_grid(grid, cfg)
    token = os.environ["HF_TOKEN"]
    paths, excl, hf_download = resolve_hf(a.repo, token)
    mask_excl = excl["okx"] | excl["htx"]
    t0 = time.time()

    if a.mode == "equiv":
        dl, _ = month_days("2026-08")
        panels = build_panels_for_days(dl, ["binance"], paths, hf_download, token, a.repo)
        res = CA.run_census(A, panels, dl, cfg, grid, lo, n, aug_mode=True, log=print)
        mine, eq = census_with_rows(A, panels, dl, cfg, grid, lo, n)
        # prove my mergeable loop == frozen run_census on every cell aggregate
        drift = {}
        for cid, c in res["cells"].items():
            for k, v in c["aggregate"].items():
                if k == "rubric":
                    continue
                if mine[cid]["aggregate"].get(k) != v:
                    drift.setdefault(cid, {})[k] = (mine[cid]["aggregate"].get(k), v)
        if drift:
            raise RuntimeError("CENSUS LOOP DRIFT vs frozen run_census: %r" % drift)
        SG.assert_constants(A, cfg)
        out = dict(_meta(a.engine, a.none_grid, cfg, dl, "bn4_equiv", ["binance"], mask_excl),
                   mode="equiv", anchor_check=res["anchor_check"], equivalence=res["equivalence"],
                   anchors_matched=len(res["anchor_check"]), loop_equals_frozen=True,
                   seconds=round(time.time() - t0, 1))
    else:
        if a.mode == "probe":
            days = [a.day]
        elif a.days:
            days = sorted(d.strip() for d in a.days.split(",") if d.strip())
        else:
            days = sorted(json.load(open(a.days_file, encoding="utf-8")))
        full_mask = build_mask(excl["okx"], excl["htx"])
        if not set(days) <= set(full_mask):
            raise RuntimeError("DAYS OUTSIDE 209 MASK (fail-closed): %r" % (set(days) - set(full_mask)))
        venues = VENUES6 if a.panel == "pool" else ["binance"]
        panels = build_panels_for_days(days, venues, paths, hf_download, token, a.repo)
        cells, eq = census_with_rows(A, panels, days, cfg, grid, lo, n)
        SG.assert_constants(A, cfg)
        dt = round(time.time() - t0, 1)
        out = dict(_meta(a.engine, a.none_grid, cfg, days, a.panel, venues, mask_excl),
                   mode=a.mode, equivalence=eq, seconds=dt,
                   seconds_per_variant_day=round(dt / max(1, len(cells) * len(days)), 5),
                   n_cells=len(cells), cells=cells)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(RS._py(out), open(a.out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("WROTE %s %d B | mode=%s cells=%d seconds=%.1f" %
          (a.out, os.path.getsize(a.out), a.mode, out.get("n_cells", 571), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
