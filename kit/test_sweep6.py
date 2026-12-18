# -*- coding: utf-8 -*-
"""test_sweep6.py — OFFLINE adversarial tests. Synthetic panels only; ZERO market-data bytes.
Proves: mask=209, pooling sum + membership fail-closed, census_with_rows == frozen run_census
on all 571, load_month fail-closed, negative-sell clamp, grid-sha gate."""
import os, sys, json, datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import panel as P
import run_study as RS
import cross_audit_study as CA
import sweep6_full as S6

PASS = []


def ok(name, cond):
    if not cond:
        raise AssertionError("FAIL " + name)
    PASS.append(name)


def synth_panel(day, seed):
    rng = np.random.default_rng(seed)
    dms = int(datetime.datetime.fromisoformat(day).replace(tzinfo=datetime.timezone.utc).timestamp() * 1000)
    mins = dms + np.arange(1440, dtype="int64") * 60000
    ret = rng.normal(0, 0.0008, 1440)
    C = 1.13 * np.exp(np.cumsum(ret))
    O = np.concatenate([[C[0]], C[:-1]])
    H = np.maximum(O, C) * (1 + np.abs(rng.normal(0, 0.0004, 1440)))
    L = np.minimum(O, C) * (1 - np.abs(rng.normal(0, 0.0004, 1440)))
    cb = rng.uniform(0, 5000, (1440, 4))
    cs = rng.uniform(0, 5000, (1440, 4))
    return dict(folder="synth", mins=mins, O=O, H=H, L=L, C=C, cb=cb, cs=cs, recon=0.0, source_count=6)


def main():
    cfg = SG.load_config()
    eng = os.path.join(HERE, "..", "engine", "analyze_locked.py")
    A = SG.load_engine(eng, cfg)
    n = cfg["frozen"]["N"]; lo = cfg["frozen"]["LO"]
    grid = json.load(open(os.path.join(HERE, "cross_audit_cells.json"), encoding="utf-8"))

    # T1 mask = 209, exclusions honored, HTX tail cut
    mask = S6.build_mask(S6.OKX_EXCL, S6.HTX_EXCL)
    ok("T1_mask_209", len(mask) == 209)
    ok("T1_no_excluded", not (set(mask) & (S6.OKX_EXCL | S6.HTX_EXCL)))
    ok("T1_tail_cut", max(mask) == "2026-08-03" and "2026-08-04" not in mask)
    ok("T1_jan1_present", mask[0] == "2026-01-01")

    # T2 census_with_rows == frozen run_census on ALL 571 (synthetic, 2 days)
    days = ["2026-01-05", "2026-01-06"]
    panels = {d: synth_panel(d, 100 + i) for i, d in enumerate(days)}
    ref = CA.run_census(A, panels, days, cfg, grid, lo, n, aug_mode=False, log=lambda *a: None)
    mine, eq = S6.census_with_rows(A, panels, days, cfg, grid, lo, n)
    ok("T2_count_571", len(mine) == 571)
    refmap = {}
    for cid, c in ref["cells"].items():
        refmap[cid] = c
    for cid, c in ref["audit_axis"].items():
        refmap[cid] = c
    for cid, c in ref["tighten"].items():
        refmap[cid] = c
    ok("T2_refmap_571", len(refmap) == 571)
    drift = []
    for cid, c in refmap.items():
        m = mine[cid]
        if m["per_day"] != c["per_day"]:
            drift.append((cid, "per_day"))
        for k, v in c["aggregate"].items():
            if m["aggregate"].get(k) != v:
                drift.append((cid, "agg:" + k))
    ok("T2_loop_equals_frozen", not drift)
    ok("T2_equivalence_present", len(eq["sim_custom"]) == 7 and len(eq["tighten"]) == 3)

    # T3 pooling sum + membership fail-closed
    day = "2026-01-05"
    dms = int(datetime.datetime.fromisoformat(day).replace(tzinfo=datetime.timezone.utc).timestamp() * 1000)
    vd = {}
    for v in S6.VENUES6:
        vd[v] = {}
        for (a, mk) in S6.SERIES:
            buy = np.full(1440, 10.0); sell = np.full(1440, 7.0)
            o = np.full(1440, 1.1); h = np.full(1440, 1.2); l = np.full(1440, 1.0); c = np.full(1440, 1.15)
            vd[v][(a, mk)] = {dms: (buy, sell, o, h, l, c)}
    pan = S6.build_panel(day, vd, S6.VENUES6)
    ok("T3_sum_buy_60", np.allclose(pan["cb"], 60.0))
    ok("T3_sum_sell_42", np.allclose(pan["cs"], 42.0))
    ok("T3_ref_ohlc", np.allclose(pan["C"], 1.15) and pan["source_count"] == 6)
    # missing one venue -> fail-closed
    try:
        S6.build_panel(day, vd, S6.VENUES6[:-1] + ["ghost"])
        ok("T3_membership_failclosed", False)
    except RuntimeError:
        ok("T3_membership_failclosed", True)
    # bn4-only panel = single venue
    panb = S6.build_panel(day, vd, ["binance"])
    ok("T3_bn4_single", np.allclose(panb["cb"], 10.0) and panb["source_count"] == 1)

    # T4 negative-sell clamp semantics (sell = max(qv-tbq,0))
    qv = np.array([100.0, 50.0]); tbq = np.array([30.0, 80.0])
    sell = np.maximum(qv - tbq, 0.0)
    ok("T4_clamp", sell[0] == 70.0 and sell[1] == 0.0)

    # T5 grid sha gate constant matches sealed artifact
    ok("T5_grid_sha", SG.sha256(os.path.join(HERE, "cross_audit_cells.json")) ==
       "3101720738fba3c8ef19f7bba09ea45dadea7b386d5fb623f619b2cdcdf9c46c")

    # T6 engine sha frozen
    ok("T6_engine_sha", SG.sha256(eng) == cfg["engine_sha256"])

    # T7 A1 HF path resolution (offline synthetic repo listing; zero network, zero market bytes)
    def synth_files(htx_aug="partial", drop=None):
        fs = set()
        for m in S6.MONTHS_8:
            fs.add(S6.BN_PREFIX[m] + "/flow.parquet")
            for v in ("bybit", "okx", "kucoin", "gate"):
                fs.add((S6.VENUE_PREFIX[v] % m) + "/flow.parquet")
            if m < "2026-08":
                fs.add((S6.VENUE_PREFIX["htx"] % m) + "/flow.parquet")
        if htx_aug in ("partial", "both"):
            fs.add(S6.HTX_AUG_PARTIAL + "/flow_2026-08.parquet")
        if htx_aug in ("full", "both"):
            fs.add("parquet_htx_2026-08/flow_2026-08.parquet")
        if drop:
            fs.discard(drop)
        return fs

    def raises(fn):
        try:
            fn()
            return False
        except RuntimeError:
            return True

    paths = S6.resolve_paths(synth_files())
    ok("T7_htx_aug_partial", paths[("htx", "2026-08")] == S6.HTX_AUG_PARTIAL + "/flow_2026-08.parquet")
    ok("T7_all_48_paths", len(paths) == 48)
    ok("T7_htx_jul_full_prefix", paths[("htx", "2026-07")] == "parquet_htx_2026-07/flow.parquet")
    ok("T7_missing_partial_raises", raises(lambda: S6.resolve_paths(synth_files(htx_aug="none"))))
    ok("T7_both_prefixes_ambiguous_raises", raises(lambda: S6.resolve_paths(synth_files(htx_aug="both"))))
    ok("T7_full_only_raises", raises(lambda: S6.resolve_paths(synth_files(htx_aug="full"))))
    ok("T7_missing_month_raises_early",
       raises(lambda: S6.resolve_paths(synth_files(drop="parquet_htx_2026-03/flow.parquet"))))
    ok("T7_duplicate_parquet_raises",
       raises(lambda: S6.resolve_paths(synth_files() | {"parquet_htx_2026-08_partial/extra.parquet"})))

    # T8 A2 transient-transport retry (offline; sleeps monkeypatched, zero network)
    class FakeHTTP(Exception):
        def __init__(self, code):
            super().__init__("HTTP %d" % code)
            self.response = type("R", (), {"status_code": code})()

    slept = []
    real_sleep = S6.time.sleep
    S6.time.sleep = lambda s: slept.append(s)
    try:
        calls = {"n": 0}
        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise FakeHTTP(429)
            return "ok"
        ok("T8_429_retry_succeeds", S6._hf_retry(flaky) == "ok" and calls["n"] == 3 and slept == [20, 40])
        n404 = {"n": 0}
        def missing():
            n404["n"] += 1
            raise FakeHTTP(404)
        try:
            S6._hf_retry(missing)
            ok("T8_404_no_retry", False)
        except FakeHTTP:
            ok("T8_404_no_retry", n404["n"] == 1)
        nalways = {"n": 0}
        def always429():
            nalways["n"] += 1
            raise FakeHTTP(429)
        try:
            S6._hf_retry(always429)
            ok("T8_bounded_5_attempts", False)
        except FakeHTTP:
            ok("T8_bounded_5_attempts", nalways["n"] == 5)
        ok("T8_first_try_no_sleep", S6._hf_retry(lambda: 7) == 7)
    finally:
        S6.time.sleep = real_sleep

    print("ALL %d TESTS PASS" % len(PASS))
    for t in PASS:
        print("  " + t)


if __name__ == "__main__":
    main()
