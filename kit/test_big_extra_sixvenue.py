# -*- coding: utf-8 -*-
"""Offline tests for BIG_EXTRA_R1 six-venue paired panel. Synthetic data only."""
import os, sys, json, tempfile, datetime, hashlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import panel as P
import sweep6_full as S6
import big_extra_sixvenue as B6
import big_extra_study as BE

PASS = []

def check(name, cond):
    if not cond:
        raise AssertionError("FAIL " + name)
    PASS.append(name)

def expect_runtime(name, fn):
    try:
        fn()
    except RuntimeError:
        PASS.append(name)
        return
    raise AssertionError("FAIL " + name + " (expected RuntimeError)")

def synthetic_venue_day(day, venue_index):
    dms = int(datetime.datetime.fromisoformat(day).replace(tzinfo=datetime.timezone.utc).timestamp() * 1000)
    out = {}
    for i, key in enumerate(S6.SERIES):
        buy = np.full(1440, 100.0 + venue_index + i)
        sell = np.full(1440, 50.0 + venue_index + i)
        o = np.full(1440, 1.0 + venue_index * 0.001)
        h = o + 0.02
        l = o - 0.02
        c = o + 0.005
        out[key] = {dms: (buy, sell, o, h, l, c)}
    return out

def main():
    # Full clean common date mask.
    exclusions = {"okx": set(S6.OKX_EXCL), "htx": set(S6.HTX_EXCL)}
    days = B6.full_mask(exclusions)
    check("calendar_243", len(days) == 243)
    check("calendar_starts_jan1_ends_aug31", days[0] == "2026-01-01" and days[-1] == "2026-08-31")
    check("quarantined_dates_remain_calendar_days", set(days) >= (S6.OKX_EXCL | S6.HTX_EXCL))
    check("htx_august_tail_remains_calendar_days", "2026-08-31" in days)
    check("six_venue_count", len(B6.VENUES6) == 6)

    # Original BIG_EXTRA_R1 grid / engine identities are immutable.
    gp = os.path.join(HERE, "big_extra_cells.json")
    grid = json.load(open(gp, encoding="utf-8"))
    check("grid_count_306", grid["grid_id"] == "BIG_EXTRA_R1" and grid["counts"]["total"] == 306)
    check("grid_hash_frozen", SG.sha256(gp) == B6.EXPECTED_GRID_SHA)
    ep = os.path.join(HERE, "..", "engine", "analyze_locked.py")
    check("engine_hash_frozen", SG.sha256(ep) == B6.EXPECTED_ENGINE_SHA)

    # Correct exact monthly prefix resolution for HTX's August partial archive.
    files = {
        "parquet_htx_2026-08_partial/flow_2026-08.parquet",
        "parquet_htx_2026-08_partial/meta.json"
    }
    check("htx_aug_partial_prefix", B6.find_one(files, "parquet_htx_2026-08_partial").endswith(".parquet"))
    expect_runtime("htx_aug_full_prefix_not_faked",
                   lambda: B6.find_one(files, "parquet_htx_2026-08"))

    def synth_hf_files(htx_aug="partial", drop=None):
        fs = set()
        for month in S6.MONTHS_8:
            fs.add(S6.BN_PREFIX[month] + "/flow.parquet")
            for venue in ("bybit", "okx", "kucoin", "gate"):
                fs.add((S6.VENUE_PREFIX[venue] % month) + "/flow.parquet")
            if month < "2026-08":
                fs.add((S6.VENUE_PREFIX["htx"] % month) + "/flow.parquet")
        if htx_aug in ("partial", "both"):
            fs.add(S6.HTX_AUG_PARTIAL + "/flow_2026-08.parquet")
        if htx_aug in ("full", "both"):
            fs.add("parquet_htx_2026-08/flow_2026-08.parquet")
        if drop:
            fs.discard(drop)
        return fs

    resolved = S6.resolve_paths(synth_hf_files())
    check("exact_resolver_htx_partial", resolved[("htx", "2026-08")] ==
          S6.HTX_AUG_PARTIAL + "/flow_2026-08.parquet")
    check("exact_resolver_48_venue_month_paths", len(resolved) == 48)
    expect_runtime("exact_resolver_rejects_missing_htx_partial",
                   lambda: S6.resolve_paths(synth_hf_files(htx_aug="none")))
    expect_runtime("exact_resolver_rejects_ambiguous_htx_aug",
                   lambda: S6.resolve_paths(synth_hf_files(htx_aug="both")))
    expect_runtime("exact_resolver_rejects_htx_full_only",
                   lambda: S6.resolve_paths(synth_hf_files(htx_aug="full")))
    expect_runtime("exact_resolver_rejects_missing_venue_month",
                   lambda: S6.resolve_paths(synth_hf_files(drop="parquet_htx_2026-03/flow.parquet")))
    expect_runtime("exact_resolver_rejects_duplicate_parquet",
                   lambda: S6.resolve_paths(synth_hf_files() |
                       {"parquet_htx_2026-08_partial/extra.parquet"}))

    # Pooling semantics: six venue buy/sell quote notionals sum; OHLC uses BN XRP-perp.
    day = "2026-01-05"
    venue_data = {v: synthetic_venue_day(day, i) for i, v in enumerate(B6.VENUES6)}
    no_exclusions = {"okx": {}, "htx": {}}
    panel6 = B6.build_panel_available(day, venue_data, B6.VENUES6, no_exclusions)
    expected_buy = np.array([
        sum(venue_data[v][key][next(iter(venue_data[v][key]))][0][0] for v in B6.VENUES6)
        for key in S6.SERIES
    ])
    expected_sell = np.array([
        sum(venue_data[v][key][next(iter(venue_data[v][key]))][1][0] for v in B6.VENUES6)
        for key in S6.SERIES
    ])
    check("pool_buy_six_way", np.allclose(panel6["cb"][0], expected_buy))
    check("pool_sell_six_way", np.allclose(panel6["cs"][0], expected_sell))
    check("pool_source_count_six", set(panel6["source_count_by_feed"].values()) == {6})

    # OKX quarantines XRP perpetual on two dates; other OKX feeds remain.
    okx_gap = {"okx": {("XRP", "perpetual"): {day}}, "htx": {}}
    panel_okx_gap = B6.build_panel_available(day, venue_data, B6.VENUES6, okx_gap)
    check("okx_gap_only_one_feed", panel_okx_gap["source_count_by_feed"]["XRP_perpetual"] == 5 and
          panel_okx_gap["source_count_by_feed"]["BTC_spot"] == 6)

    # HTX perps are unavailable on April/May affected days; HTX Spot still contributes.
    htx_perp_gap = {"okx": {}, "htx": {
        ("BTC", "perpetual"): {day}, ("XRP", "perpetual"): {day}
    }}
    panel_htx_gap = B6.build_panel_available(day, venue_data, B6.VENUES6, htx_perp_gap)
    check("htx_perp_gap_keeps_spot", panel_htx_gap["source_count_by_feed"]["BTC_perpetual"] == 5 and
          panel_htx_gap["source_count_by_feed"]["XRP_perpetual"] == 5 and
          panel_htx_gap["source_count_by_feed"]["BTC_spot"] == 6)

    # After HTX archive ends, all four feeds simply have five real contributors.
    without_htx = dict(venue_data); without_htx.pop("htx")
    panel_htx_absent = B6.build_panel_available(day, without_htx, B6.VENUES6, no_exclusions)
    check("htx_day_absent_no_imputation", set(panel_htx_absent["source_count_by_feed"].values()) == {5})
    bn = B6.build_panel_available(day, venue_data, ["binance"], no_exclusions)
    check("bn4_control_source_count", set(bn["source_count_by_feed"].values()) == {1})
    check("bn4_control_buy_one_venue", np.allclose(bn["cb"][:, 0], venue_data["binance"][S6.SERIES[0]][
        next(iter(venue_data["binance"][S6.SERIES[0]]))][0]))

    # Test strict Parquet timestamps and feed membership on one synthetic day.
    dms = int(datetime.datetime.fromisoformat(day).replace(tzinfo=datetime.timezone.utc).timestamp() * 1000)
    grid_ms = dms + np.arange(1440, dtype="int64") * 60000
    frames = []
    for asset, market in S6.SERIES:
        frames.append(pd.DataFrame({
            "asset": asset, "market": market, "open_time_ms": grid_ms,
            "open": np.full(1440, 1.0), "high": np.full(1440, 1.1),
            "low": np.full(1440, 0.9), "close": np.full(1440, 1.02),
            "quote_volume": np.full(1440, 150.0),
            "taker_buy_quote_volume": np.full(1440, 100.0),
        }))
    df = pd.concat(frames, ignore_index=True)
    with tempfile.TemporaryDirectory() as td:
        pq = os.path.join(td, "valid.parquet")
        df.to_parquet(pq, index=False)
        loaded = B6.load_month_strict(pq, [dms])
        check("strict_reader_four_feeds", set(loaded) == set(S6.SERIES))
        check("strict_reader_1440", all(len(loaded[k][dms][0]) == 1440 for k in S6.SERIES))

        # Feed-level availability loader: HTX perp gaps omit only those feeds for that day.
        expected = {key: {dms} for key in S6.SERIES}
        expected[("BTC", "perpetual")] = set()
        expected[("XRP", "perpetual")] = set()
        sparse = B6.load_month_available(pq, expected)
        check("sparse_loader_keeps_available_spot", all(dms in sparse[k] for k in
              (("BTC", "spot"), ("XRP", "spot"))))
        check("sparse_loader_keeps_perp_gaps_absent", not sparse[("BTC", "perpetual")] and
              not sparse[("XRP", "perpetual")])
        expected_bad = {key: {dms + 86400000} for key in S6.SERIES}
        expect_runtime("sparse_loader_rejects_unexpected_missing_required_day",
                       lambda: B6.load_month_available(pq, expected_bad))

        bad = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        bad_path = os.path.join(td, "duplicate.parquet")
        bad.to_parquet(bad_path, index=False)
        expect_runtime("strict_reader_rejects_duplicate", lambda: B6.load_month_strict(bad_path, [dms]))
        short = df[df["open_time_ms"] != grid_ms[100]]
        short_path = os.path.join(td, "missing-minute.parquet")
        short.to_parquet(short_path, index=False)
        expect_runtime("strict_reader_rejects_missing_minute", lambda: B6.load_month_strict(short_path, [dms]))

    # Empty fixed-entry R4/R5 cohorts expose None win-rate; display as neutral 0.0 only when trades=0.
    original_packer = BE.pack_exit_variant
    try:
        BE.pack_exit_variant = lambda rid, result, kind: dict(result)
        empty = B6.pack_exit_variant_available("EMPTY", {"trades": 0, "win_rate_gross": None}, "r4")
        check("zero_trade_win_rate_normalized", empty["win_rate_gross"] == 0.0)
        nonempty = B6.pack_exit_variant_available("NONEMPTY", {"trades": 1, "win_rate_gross": 0.5}, "r5")
        check("nonempty_win_rate_preserved", nonempty["win_rate_gross"] == 0.5)
        expect_runtime("nonempty_none_win_rate_rejected",
                       lambda: B6.pack_exit_variant_available(
                           "BAD", {"trades": 1, "win_rate_gross": None}, "r4"))
    finally:
        BE.pack_exit_variant = original_packer

    # August fixtures are strict: float values and discrete fields must reproduce exactly.
    fixture = {"audit_axis": {"STRICT_TEST": {"gross_total": 10.0, "trades": 3}}}
    BE.check_aug_row("STRICT_TEST", {"agg": {"gross_total": 10.0, "trades": 3}},
                     fixture, "audit_axis")
    check("fixture_exact_aggregate_passes", True)
    expect_runtime("fixture_float_drift_rejected",
        lambda: BE.check_aug_row("STRICT_TEST",
            {"agg": {"gross_total": 10.01, "trades": 3}}, fixture, "audit_axis"))
    expect_runtime("fixture_trade_count_drift_rejected",
        lambda: BE.check_aug_row("STRICT_TEST",
            {"agg": {"gross_total": 10.0, "trades": 4}}, fixture, "audit_axis"))

    # Trade-level export adds only completed pre-entry context and never mutates simulator outcomes.
    class FakeEngine:
        @staticmethod
        def ratio(buy, sell, w):
            rb = np.zeros_like(buy, dtype="float64")
            rs = np.zeros_like(sell, dtype="float64")
            for j in range(w-1, len(buy)):
                rb[j] = np.sum(buy[j-w+1:j+1], axis=0)
                rs[j] = np.sum(sell[j-w+1:j+1], axis=0)
            den = rb + rs
            return np.divide(rb-rs, den, out=np.full_like(rb, np.nan), where=den > 0)
        @staticmethod
        def lagdiff(rate, k):
            out = np.full_like(rate, np.nan)
            out[k:] = rate[k:] - rate[:-k]
            return out

    mins = dms + np.arange(1440, dtype="int64") * 60000
    synthetic_panel = dict(
        mins=mins, cb=np.full((1440, 4), 100.0), cs=np.full((1440, 4), 50.0),
        O=np.full(1440, 1.0), H=np.full(1440, 1.01), L=np.full(1440, 0.99),
        C=np.linspace(1.0, 1.005, 1440),
        source_count_by_feed={"BTC_spot": 6, "BTC_perpetual": 6, "XRP_spot": 6, "XRP_perpetual": 6}
    )
    synthetic_trade = dict(
        config_id="SYNTH__TEST", row_role="audit_axis", base_cell="SYNTH",
        exit_family="frozen_engine", exit_variant="STOP_static_06",
        windows="5", k=1, theta=0.05, side_mode="both", stop_mode="static_06",
        buffer_bps=None, day=day, side="LONG", sig=80, entry=81, exit=86, hold=5,
        gross=5.0, reason="signal", ep=1.0, xp=1.0005,
        entry_utc="2026-01-05 01:21:00", exit_utc="2026-01-05 01:26:00"
    )
    enriched = B6.enrich_trade_ledger(FakeEngine(), {day: synthetic_panel}, [dict(synthetic_trade)])
    check("trade_ledger_preserves_trade_key", enriched.iloc[0]["config_id"] == "SYNTH__TEST" and
          enriched.iloc[0]["sig"] == 80 and enriched.iloc[0]["entry"] == 81)
    check("trade_ledger_adds_preentry_flow_context",
          "signal_min_margin_over_threshold_pp" in enriched.columns and
          enriched.iloc[0]["contributors_btc_spot"] == 6)
    check("trade_ledger_adds_fee_sensitivity",
          enriched.iloc[0]["net13_bps"] == 2.4 and enriched.iloc[0]["net50_bps"] == -5.0)
    expect_runtime("trade_ledger_rejects_duplicate_trade_keys",
                   lambda: B6.enrich_trade_ledger(FakeEngine(), {day: synthetic_panel},
                                                  [dict(synthetic_trade), dict(synthetic_trade)]))

    # No strategy logic added to this experiment.
    source = open(os.path.join(HERE, "big_extra_sixvenue.py"), encoding="utf-8").read()
    check("c4_disabled", "c4=False" in source and 'c4_status="retired; not used"' in source)
    check("all_six_included", all(('"'+v+'"') in source for v in B6.VENUES6))
    check("feed_gaps_not_whole_days", "build_panel_available" in source and
          "source_count_by_feed" in source and "other venues continue" in source)
    print("ALL %d BIG_EXTRA SIX-VENUE OFFLINE TESTS PASS" % len(PASS))
    for item in PASS:
        print("  " + item)

if __name__ == "__main__":
    main()
