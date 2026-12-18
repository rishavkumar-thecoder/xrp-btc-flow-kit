# -*- coding: utf-8 -*-
"""pool6_sweep.py — Consolidated multi-venue 4-feed sweep (Family A, 524 NONE census cells).

Pooling formula verbatim from studies/lovo_ablation_dec01/lovo_ablation.py:
  For each minute & (asset, market) in [(BTC,spot), (BTC,perpetual), (XRP,spot), (XRP,perpetual)]:
    buy_usd  = sum_v taker_buy_quote_volume_v
    sell_usd = sum_v max(quote_volume_v - taker_buy_quote_volume_v, 0.0)
  rate = A.lagdiff(A.ratio(buy_usd, sell_usd, W), K)
Execution OHLC (O,H,L,C) = Binance reference feed (cfg['reference_feed']), frozen engine 1dc8ca7e...

Panels evaluated (apples-to-apples day sets):
  - bn4_241 / pool5_241 : Jan-Aug 2026 clean common days (excludes OKX quarantined days)
  - bn4_208 / pool6_208 : Jan-Jul 2026 clean common days (excludes OKX quarantined + HTX excluded days;
                          HTX BTC_spot excluded from USD pool due to 0.337-0.932 tape/kline ratio)
Zero writes to any canonical HF prefix. Outputs go strictly to GitHub Actions artifact.
"""
import argparse, datetime, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import run_study as RS

SERIES = [("BTC", "spot"), ("BTC", "perpetual"), ("XRP", "spot"), ("XRP", "perpetual")]
BN_PREFIX = {
    "2026-01": "parquet_2026-01",
    "2026-02": "parquet_2026-02",
    "2026-03": "parquet_2026-03",
    "2026-04": "parquet_2026-04",
    "2026-05": "parquet_2026-05",
    "2026-06": "parquet_2026-06",
    "2026-07": "parquet_july",
    "2026-08": "parquet",
}
VENUE_PREFIX = {
    "bybit":  lambda m: f"parquet_bybit_{m}",
    "okx":    lambda m: f"parquet_okx_{m}",
    "kucoin": lambda m: f"parquet_kucoin_{m}",
    "gate":   lambda m: f"parquet_gate_{m}",
    "htx":    lambda m: f"parquet_htx_{m}",
}
MONTHS_8 = [f"2026-{i:02d}" for i in range(1, 9)]
MONTHS_7 = [f"2026-{i:02d}" for i in range(1, 8)]


def _extract_excluded_days(obj):
    days = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("excluded_days", "quarantined_days", "quarantine_days", "days") and isinstance(v, list):
                for x in v:
                    if isinstance(x, str) and len(x) == 10 and x.startswith("2026-"):
                        days.add(x)
            else:
                days |= _extract_excluded_days(v)
    elif isinstance(obj, list):
        for x in obj:
            days |= _extract_excluded_days(x)
    return days


def resolve_hf_files(repo, token):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=token)
    all_files = set(api.list_repo_files(repo_id=repo, repo_type="dataset"))

    def pick_parquet(prefix, m):
        hits = sorted(f for f in all_files if f.startswith(prefix + "/") and f.endswith(".parquet"))
        if len(hits) != 1:
            raise RuntimeError(f"Expected 1 parquet under {prefix}/ for {m}, got {hits}")
        return hits[0]

    paths = {}
    for m in MONTHS_8:
        paths[("binance", m)] = pick_parquet(BN_PREFIX[m], m)
        for v in ("bybit", "okx", "kucoin", "gate"):
            paths[(v, m)] = pick_parquet(VENUE_PREFIX[v](m), m)
        if m in MONTHS_7:
            paths[("htx", m)] = pick_parquet(VENUE_PREFIX["htx"](m), m)

    # Read authoritative exclusion sidecars from HF meta/
    excl = {"okx": set(), "htx": set()}
    for v, ms in (("okx", ["2026-02", "2026-03"]), ("htx", ["2026-04", "2026-05"])):
        for m in ms:
            fn = f"meta/{v}_quarantine_{m}.json"
            if fn in all_files:
                lp = hf_hub_download(repo_id=repo, repo_type="dataset", filename=fn, token=token)
                excl[v] |= _extract_excluded_days(json.load(open(lp, encoding="utf-8")))
    return paths, excl


def load_venue_month_arrays(local_path, expected_days_ms):
    """Returns dict[(asset,market)] -> (buy_usd, sell_usd, O, H, L, C) indexed by day_ms -> 1440 float64."""
    df = pd.read_parquet(local_path, columns=[
        "asset", "market", "open_time_ms", "open", "high", "low", "close",
        "quote_volume", "taker_buy_quote_volume"
    ])
    out = {}
    for (a, mkt), g in df.groupby(["asset", "market"], sort=False):
        g = g.sort_values("open_time_ms")
        t = g["open_time_ms"].to_numpy(dtype="int64")
        qv = g["quote_volume"].to_numpy(dtype="float64")
        tbq = g["taker_buy_quote_volume"].to_numpy(dtype="float64")
        sell = np.maximum(qv - tbq, 0.0)
        o = g["open"].to_numpy(dtype="float64")
        h = g["high"].to_numpy(dtype="float64")
        l = g["low"].to_numpy(dtype="float64")
        c = g["close"].to_numpy(dtype="float64")
        by_day = {}
        day_starts = (t // 86400000) * 86400000
        for ds in expected_days_ms:
            mask = (day_starts == ds)
            if int(mask.sum()) != 1440:
                raise RuntimeError(f"{local_path} {a}_{mkt} day_ms={ds} rows={int(mask.sum())} != 1440")
            by_day[ds] = (tbq[mask], sell[mask], o[mask], h[mask], l[mask], c[mask])
        out[(a, mkt)] = by_day
    return out


def month_days(m):
    import calendar
    y, mo = int(m[:4]), int(m[5:7])
    nd = calendar.monthrange(y, mo)[1]
    d0 = datetime.date(y, mo, 1)
    days = [(d0 + datetime.timedelta(days=i)).isoformat() for i in range(nd)]
    ms = [int(datetime.datetime(y, mo, i + 1, tzinfo=datetime.timezone.utc).timestamp() * 1000) for i in range(nd)]
    return days, ms


def run_panel_sweep(A, panels, days, all_cells, mixed_by_id, lo, n, cfg):
    cache = {d: {} for d in days}
    results = {}
    for c in all_cells:
        cid = c["id"]
        per_day, rbd = {}, {}
        for day in days:
            d = panels[day]
            if cid in mixed_by_id:
                jd = ju = None
                for w, k, th in mixed_by_id[cid]["triples"]:
                    md, mu = RS.joint_masks(A, d, (w,), k, th, cache[day])
                    jd = md.copy() if jd is None else (jd & md)
                    ju = mu.copy() if ju is None else (ju & mu)
            else:
                jd, ju = RS.joint_masks(A, d, tuple(c["windows"]), c["k"], c["th"], cache[day])
            tr = A.sim(A.fresh(jd), A.fresh(ju), ju, jd, c["side"],
                       d["O"], d["H"], d["L"], d["C"], lo, n)
            per_day[day] = RS.metrics(tr, d, n)
            rr = RS.trade_rows(tr, d)
            for r in rr:
                r["day"] = day
            rbd[day] = rr
        agg = RS.aggregate(per_day, days, rbd, cfg["rubric"])
        # Monthly green count (net13 > 0)
        by_m = {}
        for day in days:
            mo = day[:7]
            by_m[mo] = by_m.get(mo, 0.0) + per_day[day]["net13"]
        m_pos = sum(1 for v in by_m.values() if v > 0)
        results[cid] = dict(
            id=cid,
            family=c.get("family"),
            side=c["side"],
            trades=agg["trades"],
            gross_total=agg["gross_total"],
            net13_total=agg["net13_total"],
            net50_total=agg["net50_total"],
            timing_alpha_total=agg["timing_alpha_total"],
            ex_best_trade_net13=agg["ex_best_trade_net13"],
            ex_best_day_net13=agg["ex_best_day_net13"],
            worst_day_net13=agg["worst_day_net13"],
            max_dd_net13=agg["cumulative_net13_max_drawdown_bps"],
            top1_share=agg["top_trade_share_of_total_gross"],
            win_rate_net13=agg["win_rate_net13"],
            stops_total=agg["stops_total"],
            months_pos=m_pos,
            months_total=len(by_m),
            by_month={k: round(v, 2) for k, v in sorted(by_m.items())},
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--none-grid", default=os.path.join(HERE, "cross_audit_cells.json"))
    ap.add_argument("--repo", default=os.environ.get("HF_DATASET_REPO", "rishavkumar/xrp-btc-flow"))
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    token = os.environ["HF_TOKEN"]
    cfg = SG.load_config()
    A = SG.load_engine(a.engine, cfg)
    n = cfg["frozen"]["N"]; lo = cfg["frozen"]["LO"]
    ra, rm = cfg["reference_feed"]["asset"], cfg["reference_feed"]["market"]

    from huggingface_hub import hf_hub_download
    paths, excl = resolve_hf_files(a.repo, token)
    print("EXCLUDED OKX:", sorted(excl["okx"]), flush=True)
    print("EXCLUDED HTX:", sorted(excl["htx"]), flush=True)

    # Build day-level panels month by month to keep RAM light
    panels_bn, panels_p5, panels_p6 = {}, {}, {}
    days_241, days_208 = [], []
    for m in MONTHS_8:
        dlist, mslist = month_days(m)
        venues_m = ["binance", "bybit", "okx", "kucoin", "gate"] + (["htx"] if m in MONTHS_7 else [])
        data_m = {}
        for v in venues_m:
            lp = hf_hub_download(repo_id=a.repo, repo_type="dataset", filename=paths[(v, m)], token=token)
            data_m[v] = load_venue_month_arrays(lp, mslist)
            try:
                os.remove(lp)
            except Exception:
                pass
        for day, ds in zip(dlist, mslist):
            if day in excl["okx"]:
                continue
            ref = data_m["binance"][(ra, rm)][ds]
            O, H, L, C = ref[2], ref[3], ref[4], ref[5]
            mins = np.arange(ds, ds + n * 60000, 60000, dtype="int64")

            def pool(vlist, drop_htx_btc_spot=False):
                cb = np.zeros((n, 4), dtype="float64")
                cs = np.zeros((n, 4), dtype="float64")
                for si, key in enumerate(SERIES):
                    for v in vlist:
                        if drop_htx_btc_spot and v == "htx" and key == ("BTC", "spot"):
                            continue
                        b, s = data_m[v][key][ds][0], data_m[v][key][ds][1]
                        cb[:, si] += b
                        cs[:, si] += s
                return dict(cb=cb, cs=cs, O=O, H=H, L=L, C=C, mins=mins)

            panels_bn[day] = pool(["binance"])
            panels_p5[day] = pool(["binance", "bybit", "okx", "kucoin", "gate"])
            days_241.append(day)

            if m in MONTHS_7 and day not in excl["htx"]:
                panels_p6[day] = pool(["binance", "bybit", "okx", "kucoin", "gate", "htx"], drop_htx_btc_spot=True)
                days_208.append(day)
        print(f"LOADED {m} | cumulative p5={len(days_241)} p6={len(days_208)}", flush=True)

    ng = json.load(open(a.none_grid, encoding="utf-8"))
    mixed_by_id = {c["id"]: c for c in ng.get("mixed_k_cells", [])}
    all_cells = list(ng["cells"]) + [dict(c, windows=[t[0] for t in c["triples"]], k=None, th=None)
                                     for c in ng.get("mixed_k_cells", [])]
    print(f"RUNNING {len(all_cells)} Family A cells across 4 panels...", flush=True)

    res = {}
    res["bn4_241"] = run_panel_sweep(A, panels_bn, days_241, all_cells, mixed_by_id, lo, n, cfg)
    print("DONE bn4_241", flush=True)
    res["pool5_241"] = run_panel_sweep(A, panels_p5, days_241, all_cells, mixed_by_id, lo, n, cfg)
    print("DONE pool5_241", flush=True)
    res["bn4_208"] = run_panel_sweep(A, panels_bn, days_208, all_cells, mixed_by_id, lo, n, cfg)
    print("DONE bn4_208", flush=True)
    res["pool6_208"] = run_panel_sweep(A, panels_p6, days_208, all_cells, mixed_by_id, lo, n, cfg)
    print("DONE pool6_208", flush=True)

    # Flat CSV with all 524 cells across all 4 panels
    rows_csv = []
    for c in all_cells:
        cid = c["id"]
        row = dict(id=cid, family=c.get("family"), side=c["side"])
        for pname in ("bn4_241", "pool5_241", "bn4_208", "pool6_208"):
            r = res[pname][cid]
            for k in ("trades", "gross_total", "net13_total", "net50_total", "timing_alpha_total",
                      "ex_best_trade_net13", "worst_day_net13", "max_dd_net13", "top1_share",
                      "win_rate_net13", "months_pos"):
                row[f"{pname}_{k}"] = r[k]
        rows_csv.append(row)
    csv_path = os.path.join(a.out_dir, "pool6_sweep_all524.csv")
    pd.DataFrame(rows_csv).to_csv(csv_path, index=False)

    def top(pname, key, k=15):
        return sorted(res[pname].values(), key=lambda x: x[key], reverse=True)[:k]

    summary = dict(
        lineage="pooled_usd_sum_lovo_ablation_formula_binance_ohlc_ref",
        engine_sha256=SG.assert_engine(a.engine, cfg),
        cells=len(all_cells),
        days_241=len(days_241),
        days_208=len(days_208),
        excluded_okx=sorted(excl["okx"]),
        excluded_htx=sorted(excl["htx"]),
        htx_btc_spot_excluded_from_pool=True,
        reference_feed=f"{ra}_{rm}",
        counts_net13_pos={p: sum(1 for r in res[p].values() if r["net13_total"] > 0) for p in res},
        counts_gross_pos={p: sum(1 for r in res[p].values() if r["gross_total"] > 0) for p in res},
        counts_alpha_pos={p: sum(1 for r in res[p].values() if r["timing_alpha_total"] > 0) for p in res},
        top15_net13={p: top(p, "net13_total") for p in res},
        top15_gross={p: top(p, "gross_total") for p in res},
        top15_exbt={p: top(p, "ex_best_trade_net13") for p in res},
        top15_alpha={p: top(p, "timing_alpha_total") for p in res},
    )
    sum_path = os.path.join(a.out_dir, "pool6_sweep_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print("WROTE", sum_path, "and", csv_path, flush=True)


if __name__ == "__main__":
    main()
