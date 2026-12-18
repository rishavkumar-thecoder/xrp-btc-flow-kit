# -*- coding: utf-8 -*-
"""BIG_EXTRA_R1 x six-venue paired replay (306 original configurations).

The only strategy input changed is the 4-feed buy/sell quote-notional panel.
The six-venue panel includes Binance, Bybit, OKX, KuCoin, Gate.io and HTX.
HTX BTC Spot is included as published despite its disclosed incomplete magnitude.
Days where any venue/feed is unavailable or quarantined are omitted as whole UTC
days; no zero-fill, forward-fill, substitute venue or partial membership is used.

The same 209-day mask is replayed twice: (1) BN4 control and (2) six-venue pool.
Execution OHLC remains Binance XRP-perpetual reference. No C4.
"""
import argparse, datetime, json, os, sys, time, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import seal_guard as SG
import panel as P
import run_study as RS
import cross_audit_study as CA
import refine_tighten_study as RT
import aug_exit_hypotheses as R4
import aug_exit_management as R5
import big_extra_study as BE
import big_sample_study as BS
import sweep6_full as S6

VENUES6 = ["binance", "bybit", "okx", "kucoin", "gate", "htx"]
FEE13, FEE50 = RS.FEE13, RS.FEE50
EXPECTED_GRID_SHA = "51ecbb1a239541f5bffaea0ce58a1e535740e8ffcf05400f87bd8f309bcf39ec"
EXPECTED_ENGINE_SHA = "1dc8ca7eb15ddc0afb8458d0e028abaa69eef094cfb0e51f17727a308a0beea6"


def month_days(m):
    return S6.month_days(m)


def find_one(files, prefix):
    hits = sorted(f for f in files if f.startswith(prefix + "/") and f.endswith(".parquet"))
    if len(hits) != 1:
        raise RuntimeError("expected exactly one parquet under %s/, got %r" % (prefix, hits))
    return hits[0]


def resolve_hf(repo, token):
    """Resolve exact HF objects. HTX Aug intentionally uses its partial prefix."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=token)
    files = set(S6._hf_retry(api.list_repo_files, repo_id=repo, repo_type="dataset"))
    # Reuse the already-sealed A1 exact resolver: HTX August must resolve to the published
    # partial-only prefix; full/partial ambiguity and missing month objects STOP immediately.
    paths = S6.resolve_paths(files)

    excl = {"okx": set(S6.OKX_EXCL), "htx": set(S6.HTX_EXCL)}
    sidecars = {
        "okx": ["meta/okx_quarantine_2026-02.json", "meta/okx_quarantine_2026-03.json"],
        "htx": ["meta/htx_quarantine_2026-04.json", "meta/htx_quarantine_2026-05.json"],
    }
    for venue, names in sidecars.items():
        for name in names:
            if name not in files:
                raise RuntimeError("missing authoritative exclusion sidecar " + name)
            local = S6._hf_retry(hf_hub_download, repo_id=repo, repo_type="dataset",
                                   filename=name, token=token)
            excl[venue] |= S6._extract_excluded(json.load(open(local, encoding="utf-8")))
    # This lane's sealed exclusions are explicitly audited against the sidecars.
    if not S6.OKX_EXCL.issubset(excl["okx"]):
        raise RuntimeError("OKX exclusion sidecar misses a declared quarantined date")
    if not S6.HTX_EXCL.issubset(excl["htx"]):
        raise RuntimeError("HTX exclusion sidecar misses a quarantined/unverified date")
    def hf_download_retry(**kwargs):
        return S6._hf_retry(hf_hub_download, **kwargs)
    return paths, excl, hf_download_retry


def full_mask(excl):
    """Full Binance/venue-calendar window. Missing exchange feed-days stay absent, not imputed."""
    days = []
    for month in S6.MONTHS_8:
        month_dates, _ = month_days(month)
        days.extend(month_dates)
    if len(days) != 243 or days[0] != "2026-01-01" or days[-1] != "2026-08-31":
        raise RuntimeError("expected complete Jan-Aug UTC calendar (243 days)")
    return days


def feed_exclusions(excl):
    """Only remove the feed observations explicitly quarantined/unverified by source audits."""
    return {
        "okx": {("XRP", "perpetual"): set(excl["okx"])},
        "htx": {
            ("BTC", "perpetual"): set(excl["htx"]),
            ("XRP", "perpetual"): set(excl["htx"]),
        },
    }


def build_panel_available(day, venue_data, venues, excluded_by_feed):
    """Aggregate only real venue/feed/day observations. Missing contributors remain absent."""
    dms = int(datetime.datetime.fromisoformat(day).replace(
        tzinfo=datetime.timezone.utc).timestamp() * 1000)
    mins = dms + np.arange(1440, dtype="int64") * 60000
    cb = np.zeros((1440, 4), dtype="float64")
    cs = np.zeros((1440, 4), dtype="float64")
    source_count = {}
    contributors = {}
    for si, key in enumerate(S6.SERIES):
        key_name = "%s_%s" % key
        present = []
        for venue in venues:
            if day in excluded_by_feed.get(venue, {}).get(key, set()):
                continue
            if venue not in venue_data or key not in venue_data[venue]:
                continue
            arr = venue_data[venue][key].get(dms)
            if arr is None:
                continue
            cb[:, si] += arr[0]
            cs[:, si] += arr[1]
            present.append(venue)
        if not present:
            raise RuntimeError("no available source for %s %s on %s" % (key_name, day, key))
        source_count[key_name] = len(present)
        contributors[key_name] = present

    # Reference OHLC stays Binance XRP perpetual (unchanged from the frozen study).
    ref_key = ("XRP", "perpetual")
    ref = venue_data["binance"][ref_key].get(dms)
    if ref is None:
        raise RuntimeError("missing Binance XRP-perpetual execution reference " + day)
    return dict(folder="big-extra6-available:%s" % day, mins=mins,
                O=ref[2], H=ref[3], L=ref[4], C=ref[5],
                cb=cb, cs=cs, recon=0.0,
                source_count=min(source_count.values()),
                source_count_by_feed=source_count,
                contributors_by_feed=contributors)


def load_month_available(local_path, expected_days_by_feed):
    """Read each feed only on its expected dates; missing observations stay absent, never imputed."""
    import pandas as pd
    df = pd.read_parquet(local_path, columns=[
        "asset", "market", "open_time_ms", "open", "high", "low", "close",
        "quote_volume", "taker_buy_quote_volume"
    ])
    out = {}
    for key in S6.SERIES:
        expected_days = sorted(set(expected_days_by_feed.get(key, set())))
        by_day = {}
        if not expected_days:
            out[key] = by_day
            continue
        g = df[(df["asset"] == key[0]) & (df["market"] == key[1])]
        if g.empty:
            raise RuntimeError("%s missing required feed %s on all expected days" % (local_path, key))
        g = g.sort_values("open_time_ms")
        t = g["open_time_ms"].to_numpy(dtype="int64")
        qv = g["quote_volume"].to_numpy(dtype="float64")
        tbq = g["taker_buy_quote_volume"].to_numpy(dtype="float64")
        sell = np.maximum(qv - tbq, 0.0)
        o, h, l, c = (g[k].to_numpy(dtype="float64") for k in ("open", "high", "low", "close"))
        starts = (t // 86400000) * 86400000
        keep = np.isin(starts, np.asarray(expected_days, dtype="int64"))
        t, starts = t[keep], starts[keep]
        tbq, sell = tbq[keep], sell[keep]
        o, h, l, c = o[keep], h[keep], l[keep], c[keep]
        if np.unique(t).size != t.size:
            raise RuntimeError("duplicate minute timestamp in expected source days for %s %s_%s" %
                               (local_path, key[0], key[1]))
        for dms in expected_days:
            mask = starts == dms
            want = dms + np.arange(1440, dtype="int64") * 60000
            if int(mask.sum()) != 1440 or not np.array_equal(t[mask], want):
                raise RuntimeError("%s %s_%s day_ms=%d expected full 1440-minute source day; found %d" %
                                   (local_path, key[0], key[1], dms, int(mask.sum())))
            by_day[dms] = (tbq[mask], sell[mask], o[mask], h[mask], l[mask], c[mask])
        out[key] = by_day
    return out


def build_panels_available(days, venues, paths, hf_download, token, repo, excl):
    """Build 243-day calendar panels while leaving missing venue/feed observations absent."""
    by_month = {}
    for day in days:
        by_month.setdefault(day[:7], []).append(day)
    unavailable = feed_exclusions(excl)
    panels = {}
    for month, month_dates in sorted(by_month.items()):
        venue_data = {}
        for venue in venues:
            key = (venue, month)
            if key not in paths:
                if venue == "htx" and month == "2026-08":
                    continue
                raise RuntimeError("required venue/month Parquet missing: %s %s" % (venue, month))
            expected = {}
            for feed in S6.SERIES:
                expected_days = set()
                for day in month_dates:
                    if day in unavailable.get(venue, {}).get(feed, set()):
                        continue
                    if venue == "htx" and month == "2026-08" and day > "2026-08-03":
                        continue
                    dms = int(datetime.datetime.fromisoformat(day).replace(
                        tzinfo=datetime.timezone.utc).timestamp() * 1000)
                    expected_days.add(dms)
                expected[feed] = expected_days
            local = hf_download(repo_id=repo, repo_type="dataset", filename=paths[key], token=token)
            venue_data[venue] = load_month_available(local, expected)
        loaded_venues = sorted(venue_data)
        for day in month_dates:
            panel = build_panel_available(day, venue_data, venues, unavailable)
            panels[day] = panel
        print("PANEL", month, "days", len(month_dates), "venues", loaded_venues, "PASS", flush=True)
        del venue_data
    if sorted(panels) != sorted(days):
        raise RuntimeError("panel builder day coverage mismatch")
    return panels


def summarize_source_coverage(panels, days):
    coverage = {}
    for key in ("BTC_spot", "BTC_perpetual", "XRP_spot", "XRP_perpetual"):
        counts = {}
        gaps = {}
        for day in days:
            detail = panels[day]["contributors_by_feed"][key]
            n = len(detail)
            counts[str(n)] = counts.get(str(n), 0) + 1
            for venue in VENUES6:
                if venue not in detail:
                    gaps.setdefault(venue, []).append(day)
        coverage[key] = dict(source_count_histogram=counts, missing_venue_days=gaps)
    return coverage


def load_month_strict(local_path, days_ms):
    """Strict schema reader: every selected UTC day must have exactly 1440 unique, ordered minute stamps."""
    import pandas as pd
    df = pd.read_parquet(local_path, columns=[
        "asset", "market", "open_time_ms", "open", "high", "low", "close",
        "quote_volume", "taker_buy_quote_volume"
    ])
    out = {}
    expected_keys = set(S6.SERIES)
    found_keys = set()
    for (asset, market), g in df.groupby(["asset", "market"], sort=False):
        key = (asset, market)
        found_keys.add(key)
        g = g.sort_values("open_time_ms")
        t = g["open_time_ms"].to_numpy(dtype="int64")
        if np.unique(t).size != t.size:
            raise RuntimeError("duplicate minute timestamp in %s %s_%s" % (local_path, asset, market))
        qv = g["quote_volume"].to_numpy(dtype="float64")
        tbq = g["taker_buy_quote_volume"].to_numpy(dtype="float64")
        sell = np.maximum(qv - tbq, 0.0)
        o, h, l, c = (g[k].to_numpy(dtype="float64") for k in ("open", "high", "low", "close"))
        by_day = {}
        day_starts = (t // 86400000) * 86400000
        for dms in days_ms:
            mask = day_starts == dms
            want = dms + np.arange(1440, dtype="int64") * 60000
            if int(mask.sum()) != 1440 or not np.array_equal(t[mask], want):
                raise RuntimeError("%s %s_%s day_ms=%d does not have exact 1440-minute UTC grid" %
                                   (local_path, asset, market, dms))
            by_day[dms] = (tbq[mask], sell[mask], o[mask], h[mask], l[mask], c[mask])
        out[key] = by_day
    if found_keys != expected_keys:
        raise RuntimeError("%s feed-set mismatch: got=%r expected=%r" %
                           (local_path, sorted(found_keys), sorted(expected_keys)))
    return out


def build_panels_strict(days, venues, paths, hf_download, token, repo):
    """RAM-light builder; selected venue/feed/day grids are exact and no gap is imputed."""
    by_month = {}
    for day in days:
        by_month.setdefault(day[:7], []).append(day)
    panels = {}
    for month, month_dates in sorted(by_month.items()):
        day_ms = sorted(int(datetime.datetime.fromisoformat(d).replace(
            tzinfo=datetime.timezone.utc).timestamp() * 1000) for d in month_dates)
        venue_data = {}
        for venue in venues:
            key = (venue, month)
            if key not in paths:
                raise RuntimeError("missing HF object for %s %s" % (venue, month))
            local = hf_download(repo_id=repo, repo_type="dataset", filename=paths[key], token=token)
            venue_data[venue] = load_month_strict(local, day_ms)
        for day in month_dates:
            panel = S6.build_panel(day, venue_data, venues)
            if panel.get("source_count") != len(venues):
                raise RuntimeError("source count drift on " + day)
            panels[day] = panel
        del venue_data
        print("PANEL", month, "days", len(month_dates), "venues", len(venues), "PASS", flush=True)
    if sorted(panels) != sorted(days):
        raise RuntimeError("panel builder day coverage mismatch")
    return panels


def assert_sealed_inputs(engine, grid_path, fixtures_path, none_grid, r4_grid, r5_grid):
    cfg = SG.load_config()
    if SG.sha256(engine) != EXPECTED_ENGINE_SHA or SG.sha256(engine) != cfg["engine_sha256"]:
        raise RuntimeError("FROZEN ENGINE SHA mismatch")
    grid = BE.load_json(grid_path)
    if grid.get("grid_id") != "BIG_EXTRA_R1" or int(grid.get("counts", {}).get("total", -1)) != 306:
        raise RuntimeError("original BIG_EXTRA_R1 grid is not the 306-row sealed grid")
    if SG.sha256(fixtures_path) != grid["fixtures_sha256"]:
        raise RuntimeError("August fixture hash mismatch")
    if SG.sha256(none_grid) != grid["source_shas"]["cross_audit_cells"]:
        raise RuntimeError("cross-audit source grid hash mismatch")
    if SG.sha256(r4_grid) != grid["source_shas"]["r4_grid"]:
        raise RuntimeError("R4 source grid hash mismatch")
    if SG.sha256(r5_grid) != grid["source_shas"]["r5_grid"]:
        raise RuntimeError("R5 source grid hash mismatch")
    for rel, key in (
        ("cross_audit_study.py", "cross_audit_study"),
        ("refine_tighten_study.py", "tighten_module"),
        ("aug_exit_hypotheses.py", "r4_module"),
        ("aug_exit_management.py", "r5_module"),
        ("panel.py", "panel_module"),
        ("run_study.py", "run_study_module"),
        ("big_sample_cells.json", "big_sample_cells"),
    ):
        if SG.sha256(os.path.join(HERE, rel)) != grid["source_shas"][key]:
            raise RuntimeError("analysis source hash mismatch: " + rel)
    for rel, key in (
        ("big_extra_study.py", "big_extra_study"),
        ("big_extra_pool.py", "big_extra_pool"),
        ("test_big_extra.py", "test_big_extra"),
        ("big_sample_study.py", "big_sample_study"),
        ("big_sample_pool.py", "big_sample_pool"),
    ):
        if SG.sha256(os.path.join(HERE, rel)) != grid["code_shas"][key]:
            raise RuntimeError("BIG_EXTRA code hash mismatch: " + rel)
    for rel, key in (
        ("../.github/workflows/big_extra.yml", "big_extra_workflow"),
        ("../.github/workflows/big_extra_pool.yml", "big_extra_pool_workflow"),
    ):
        if SG.sha256(os.path.normpath(os.path.join(HERE, rel))) != grid["code_shas"][key]:
            raise RuntimeError("BIG_EXTRA workflow hash mismatch: " + rel)
    if SG.sha256(grid_path) != EXPECTED_GRID_SHA:
        raise RuntimeError("BIG_EXTRA_R1 monthly grid file hash mismatch")
    ng = BE.load_json(none_grid)
    rg4 = BE.load_json(r4_grid)
    rg5 = BE.load_json(r5_grid)
    CA.validate_grid(ng, cfg)
    R4.validate_grid(rg4, cfg, engine, r4_grid)
    R5.validate_grid(rg5, engine, r5_grid)
    return cfg, grid, ng, rg4, rg5


def check_aug_fixture_with_rounding(rid, packed, fixtures, kind, tol=0.011):
    """Exact discrete August gate; tolerate <=0.011 bps only for float aggregate roundoff."""
    if kind not in ("audit_axis", "tighten"):
        BE.check_aug_row(rid, packed, fixtures, kind)
        return {}
    want = fixtures[kind][rid]
    drift = {}
    for key in BE.AGG16:
        if key not in want:
            continue
        got, ref = packed["agg"].get(key), want[key]
        if got is None or ref is None:
            if got is not ref:
                raise RuntimeError("AUG REPRO %s %s %s null mismatch %r != %r" %
                                   (kind, rid, key, got, ref))
        elif isinstance(got, float) or isinstance(ref, float):
            delta = abs(float(got) - float(ref))
            if delta > tol:
                raise RuntimeError("AUG REPRO %s %s %s drift %.6f > %.3f bps: %r != %r" %
                                   (kind, rid, key, delta, tol, got, ref))
            if delta > 1e-12:
                drift[key] = dict(got=got, fixture=ref, abs_delta=round(delta, 6))
        elif got != ref:
            raise RuntimeError("AUG REPRO %s %s %s exact mismatch %r != %r" %
                               (kind, rid, key, got, ref))
    return drift


def compute_306(A, panels, days, cfg, big_grid, ng, rg4, rg5, lo, n, fixtures=None):
    started = time.time()
    rows, eq = BE.axis_and_tighten(A, panels, days, cfg, ng, big_grid, lo, n)
    if len(rows) != 44:
        raise RuntimeError("expected 44 audit-axis + stop-tightening rows, got %d" % len(rows))

    for i, cell in enumerate(rg4["cells"], 1):
        baseline, variants = R4.run_one_cell(A, panels, days, cfg, cell, rg4["variants"], lo, n)
        if fixtures is not None:
            anchor = rg4["baseline_anchors"][cell["id"]]
            diff = {k: (baseline.get(k), v) for k, v in anchor.items() if baseline.get(k) != v}
            if diff:
                raise RuntimeError("R4 baseline fixture mismatch %s %r" % (cell["id"], diff))
        for x in variants:
            rid = x["cell"] + "__" + x["variant"]
            rows[rid] = BE.pack_exit_variant(rid, x, "r4")
        if i % 5 == 0:
            print("R4 cells %d/20 complete" % i, flush=True)

    for i, cell in enumerate(rg5["cells"], 1):
        baseline, variants = R5.run_cell(A, panels, days, cfg, cell, rg5["variants"], lo, n)
        if fixtures is not None:
            anchor = rg5["baseline_anchors"][cell["id"]]
            diff = {k: (baseline.get(k), v) for k, v in anchor.items() if baseline.get(k) != v}
            if diff:
                raise RuntimeError("R5 baseline fixture mismatch %s %r" % (cell["id"], diff))
        for x in variants:
            rid = x["cell"] + "__" + x["variant"]
            rows[rid] = BE.pack_exit_variant(rid, x, "r5")
        print("R5 cells %d/2 complete" % i, flush=True)

    if len(rows) != 306:
        raise RuntimeError("expected exactly 306 BIG_EXTRA_R1 rows, got %d" % len(rows))

    fixture_rounding = {}
    if fixtures is not None:
        for rid, row in rows.items():
            if row["role"] == "audit_axis":
                drift = check_aug_fixture_with_rounding(rid, row, fixtures, "audit_axis")
            elif row["role"] == "tighten":
                drift = check_aug_fixture_with_rounding(rid, row, fixtures, "tighten")
            elif row["role"] == "r4":
                drift = check_aug_fixture_with_rounding(rid, row, fixtures, "r4")
            elif row["role"] == "r5":
                drift = check_aug_fixture_with_rounding(rid, row, fixtures, "r5")
            else:
                drift = {}
            if drift:
                fixture_rounding[rid] = drift

    SG.assert_constants(A, cfg)
    return rows, eq, round(time.time() - started, 2), fixture_rounding


def row_daily(row):
    """Return {day: [trades,gross,net13,net50,alpha,stops,wins13]} for every row family."""
    d = row.get("daily")
    if isinstance(d, dict):
        return d
    raise RuntimeError("row missing daily metrics: " + str(row.get("id")))


def compact_summary(rows, days):
    out = {}
    for rid, row in rows.items():
        daily = row_daily(row)
        by_month = {}
        for day in days:
            arr = daily[day]
            by_month.setdefault(day[:7], 0.0)
            by_month[day[:7]] += float(arr[2])
        agg = row.get("agg", {})
        if not agg:
            raise RuntimeError("row missing aggregate " + rid)
        out[rid] = dict(
            id=rid, role=row.get("role", row.get("params", {}).get("kind")),
            trades=int(agg["trades"]),
            gross_total=float(agg["gross_total"]),
            net13_total=float(agg["net13_total"]),
            net50_total=float(agg["net50_total"]),
            timing_alpha_total=float(agg["timing_alpha_total"]),
            worst_day_net13=float(agg["worst_day_net13"]),
            ex_best_day_net13=float(agg["ex_best_day_net13"]),
            ex_best_trade_net13=float(agg["ex_best_trade_net13"]),
            max_dd_net13=float(agg["cumulative_net13_max_drawdown_bps"]),
            top_trade_share=agg.get("top_trade_share_of_total_gross"),
            win_rate_net13=agg.get("win_rate_net13"),
            days_net13_positive=int(agg.get("days_net13_positive", 0)),
            days_net50_positive=int(agg.get("days_net50_positive", 0)),
            months_pos=sum(v > 0 for v in by_month.values()),
            months_total=len(by_month),
            by_month={m: round(v, 2) for m, v in sorted(by_month.items())},
        )
    return out


def fixture_check(rows, fixtures):
    axis_ids = set()
    for cell in BE.load_json(os.path.join(HERE, "big_extra_cells.json"))["audit_axis"]["cells"]:
        axis_ids |= {cell + "__STOP_static_10", cell + "__STOP_atr60_25x",
                     cell + "__MODE_long_only", cell + "__MODE_short_only", cell + "__MODE_drift_240"}
    tight_ids = set()
    eg = BE.load_json(os.path.join(HERE, "big_extra_cells.json"))
    for cell in eg["tighten"]["cells"]:
        tight_ids |= {cell + "__10b", cell + "__15b", cell + "__20b"}
    if not axis_ids.issubset(rows) or not tight_ids.issubset(rows):
        raise RuntimeError("August fixture row families are incomplete")
    for rid, row in rows.items():
        if rid in axis_ids:
            BE.check_aug_row(rid, row, fixtures, "audit_axis")
        elif rid in tight_ids:
            BE.check_aug_row(rid, row, fixtures, "tighten")
        elif row["role"] == "r4":
            BE.check_aug_row(rid, row, fixtures, "r4")
        elif row["role"] == "r5":
            BE.check_aug_row(rid, row, fixtures, "r5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--mode", required=True, choices=["equiv", "probe", "full"])
    ap.add_argument("--panel", default="pool", choices=["pool", "bn4"])
    ap.add_argument("--day", default="2026-01-05")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=os.environ.get("HF_DATASET_REPO", "rishavkumar/xrp-btc-flow"))
    ap.add_argument("--grid", default=os.path.join(HERE, "big_extra_cells.json"))
    ap.add_argument("--fixtures", default=os.path.join(HERE, "big_extra_aug_fixtures.json"))
    ap.add_argument("--none-grid", default=os.path.join(HERE, "cross_audit_cells.json"))
    ap.add_argument("--r4-grid", default=os.path.join(HERE, "aug_exit_hypotheses.json"))
    ap.add_argument("--r5-grid", default=os.path.join(HERE, "aug_exit_management.json"))
    a = ap.parse_args()

    cfg, big_grid, ng, rg4, rg5 = assert_sealed_inputs(
        a.engine, a.grid, a.fixtures, a.none_grid, a.r4_grid, a.r5_grid)
    n, lo = cfg["frozen"]["N"], cfg["frozen"]["LO"]
    token = os.environ["HF_TOKEN"]
    paths, exclusions, hf_download = resolve_hf(a.repo, token)
    days_mask = full_mask(exclusions)

    if a.mode == "equiv":
        days = ["2026-08-%02d" % d for d in range(1, 32)]
        panel_name = "bn4_equivalence"
        venues = ["binance"]
        use_fixtures = True
    elif a.mode == "probe":
        if a.day not in days_mask:
            raise RuntimeError("probe day is outside the six-way clean mask")
        days = [a.day]
        panel_name = a.panel
        venues = VENUES6 if a.panel == "pool" else ["binance"]
        use_fixtures = None
    else:
        days = days_mask
        panel_name = a.panel
        venues = VENUES6 if a.panel == "pool" else ["binance"]
        use_fixtures = None

    for day in days:
        meta = SG.assert_day(day, None, cfg, allow_out_of_range=False)
        if meta["cls"] != "teacher":
            raise RuntimeError("refusing non-teacher date " + day)

    print("MASK", len(days_mask), "days; selected", len(days),
          "| panel", panel_name, "| venues", venues, flush=True)
    panels = build_panels_available(days, venues, paths, hf_download, token, a.repo, exclusions)
    expected_min = 5 if a.panel == "pool" else 1
    expected_max = 6 if a.panel == "pool" else 1
    if a.mode == "equiv":
        expected_min = expected_max = 1
    for day, d in panels.items():
        for feed, count in d["source_count_by_feed"].items():
            if not (expected_min <= count <= expected_max):
                raise RuntimeError("source count mismatch %s %s=%s expected [%s,%s]" %
                                   (day, feed, count, expected_min, expected_max))
        if len(d["C"]) != n or len(d["cb"]) != n or len(d["cs"]) != n:
            raise RuntimeError("invalid panel length " + day)
    source_coverage = summarize_source_coverage(panels, days)

    started = time.time()
    rows, eq, compute_s, fixture_rounding = compute_306(
        SG.load_engine(a.engine, cfg), panels, days, cfg, big_grid, ng, rg4, rg5, lo, n,
        fixtures=BE.load_json(a.fixtures) if use_fixtures else None)
    summary = compact_summary(rows, days)
    meta = dict(
        lane="BIG_EXTRA_R1_SIX_VENUE_306",
        status="DESCRIPTIVE_HISTORICAL_NOT_EVIDENCE",
        mode=a.mode, panel=panel_name, venues=venues,
        days=days, n_days=len(days), calendar_days=len(days_mask),
        source_coverage_by_feed=source_coverage,
        source_gap_policy="Missing venue/feed/day observations are omitted from that feed's venue sum only; other venues continue. No zero-fill, forward-fill, synthetic candles or date-wide deletion.",
        okx_quarantined_feed_days=sorted(exclusions["okx"]),
        htx_unusable_perpetual_feed_days=sorted(exclusions["htx"]),
        htx_august_full_data_through="2026-08-03",
        engine_sha256=SG.sha256(a.engine), big_extra_grid_sha256=SG.sha256(a.grid),
        none_grid_sha256=SG.sha256(a.none_grid), r4_grid_sha256=SG.sha256(a.r4_grid),
        r5_grid_sha256=SG.sha256(a.r5_grid), config_sha256=SG.sha256(SG.CFG_PATH),
        rows=306, compute_seconds=compute_s,
        variant_days=306 * len(days),
        seconds_per_variant_day=round(compute_s / max(1, 306 * len(days)), 6),
        reference="Binance XRP perpetual OHLC (frozen host_config reference_feed)",
        buy_formula="sum venue taker_buy_quote_volume; identity USDT FX",
        sell_formula="sum max(quote_volume - taker_buy_quote_volume, 0); identity USDT FX",
        htx_btc_spot_included=True,
        htx_btc_spot_quality="known incomplete tape magnitude; included as published by explicit user instruction",
        gaps="feed-level venue contributions absent where the publisher/source audit has a gap; remaining available venues are summed",
        fees_roundtrip_bps=dict(net13=2.6, net50=10.0),
        august_fixture_float_tolerance_bps=0.011 if use_fixtures else None,
        august_fixture_rounding_differences=fixture_rounding,
        c4=False, c4_status="retired; not used",
        equivalence=eq,
        row_summary=summary,
    )
    out = dict(meta=meta, rows=rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(RS._py(out), open(a.out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("WROTE", a.out, os.path.getsize(a.out), "bytes; compute", compute_s,
          "sec; seconds/variant-day", meta["seconds_per_variant_day"], flush=True)


if __name__ == "__main__":
    main()
