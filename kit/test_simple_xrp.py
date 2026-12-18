# -*- coding: utf-8 -*-
"""test_simple_xrp.py — offline adversarial tests (synthetic only; ZERO market bytes).
Run: python test_simple_xrp.py  (from kit/). Proves sim_stop == frozen sim, stop-30 mechanics,
frozen entry/exit/re-entry/LO semantics, single-feed mask degeneration, resolver fail-closed.
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import run_study as RS
import simple_xrp_study as SX
import sweep6_full as S6

ENGINE = os.path.join(HERE, "..", "engine", "analyze_locked.py")
PASS = []


def ok(name):
    PASS.append(name)
    print("PASS", name, flush=True)


def t01_engine_gate():
    cfg = SG.load_config()
    A = SG.load_engine(ENGINE, cfg)
    assert A.STOP == 0.006 and A.LO == 10 and cfg["frozen"]["N"] == 1440
    SG.assert_constants(A, cfg)
    ok("T01 engine hash+constants gate")
    return A, cfg


def t02_parity_random(A):
    rng = np.random.default_rng(7)
    total = 0
    for seed in range(30):
        n = 1440
        C = 1.0 * np.exp(np.cumsum(rng.normal(0, 0.0012, n)))
        O = np.r_[1.0, C[:-1]]
        H = np.maximum(O, C) * (1 + np.abs(rng.normal(0, 0.0006, n)))
        L = np.minimum(O, C) * (1 - np.abs(rng.normal(0, 0.0006, n)))
        fdn = rng.random(n) < 0.015
        fup = (rng.random(n) < 0.015) & ~fdn
        exs = rng.random(n) < 0.04
        exl = rng.random(n) < 0.04
        ref = A.sim(fdn, fup, exs, exl, "both", O, H, L, C, 10, n)
        mine = SX.sim_stop(fdn, fup, exs, exl, "both", O, H, L, C, 10, n, 0.006)
        assert mine == ref, ("parity mismatch", seed)
        total += len(ref)
    assert total > 200, total
    ok("T02 sim_stop(0.006)==A.sim on 30 random days (%d trades)" % total)


def t03_stop30_long():
    n = 60
    O = np.ones(n); H = np.ones(n); L = np.ones(n); C = np.ones(n)
    fdn = np.zeros(n, bool); fup = np.zeros(n, bool); ex = np.zeros(n, bool)
    fup[12] = True                       # entry e=13 at ep=1.0
    L[20] = 0.9960                       # -40 bps crosses the 30bps stop (0.997)
    tr = SX.sim_stop(fdn, fup, ex, ex, "both", O, H, L, C, 10, n, 0.003)
    assert len(tr) == 1 and tr[0]["reason"] == "stop" and tr[0]["exit"] == 20
    assert abs(tr[0]["gross"] - (-30.0)) < 1e-9, tr
    tr60 = SX.sim_stop(fdn, fup, ex, ex, "both", O, H, L, C, 10, n, 0.006)
    assert len(tr60) == 1 and tr60[0]["reason"] == "end" and tr60[0]["gross"] == 0.0
    ok("T03 stop30 hits at -30 exactly; same path survives stop60")


def t04_gap_protection():
    n = 60
    O = np.ones(n); H = np.ones(n); L = np.ones(n); C = np.ones(n)
    fdn = np.zeros(n, bool); fup = np.zeros(n, bool); ex = np.zeros(n, bool)
    fup[12] = True
    O[20] = 0.990; L[20] = 0.985         # gap open BELOW the 0.997 stop
    tr = SX.sim_stop(fdn, fup, ex, ex, "both", O, H, L, C, 10, n, 0.003)
    assert tr[0]["reason"] == "stop" and abs(tr[0]["gross"] - (-100.0)) < 1e-9, tr
    # short mirror: gap open ABOVE the 1.003 stop
    fdn2 = np.zeros(n, bool); fdn2[12] = True
    O2 = np.ones(n); H2 = np.ones(n); L2 = np.ones(n); C2 = np.ones(n)
    O2[20] = 1.010; H2[20] = 1.015
    tr2 = SX.sim_stop(fdn2, np.zeros(n, bool), ex, ex, "both", O2, H2, L2, C2, 10, n, 0.003)
    assert tr2[0]["side"] == -1 and tr2[0]["reason"] == "stop" and abs(tr2[0]["gross"] - (-100.0)) < 1e-9
    ok("T04 gap-protected fills both sides (loss worse than stop, conservative)")


def t05_stop_before_signal():
    n = 60
    O = np.ones(n); H = np.ones(n); L = np.ones(n); C = np.ones(n)
    fdn = np.zeros(n, bool); fup = np.zeros(n, bool); ex = np.zeros(n, bool)
    fup[12] = True
    L[20] = 0.996; ex[20] = True         # stop AND opposite signal same bar -> stop wins
    O[21] = 1.05
    tr = SX.sim_stop(fdn, fup, ex, ex, "both", O, H, L, C, 10, n, 0.003)
    assert tr[0]["reason"] == "stop" and tr[0]["exit"] == 20
    ok("T05 stop checked before signal within bar")


def t06_signal_exit_next_open():
    n = 60
    O = np.ones(n); H = np.ones(n); L = np.ones(n); C = np.ones(n)
    fdn = np.zeros(n, bool); fup = np.zeros(n, bool); ex = np.zeros(n, bool)
    fup[12] = True; ex[25] = True; O[26] = 1.004
    tr = SX.sim_stop(fdn, fup, ex, ex, "both", O, H, L, C, 10, n, 0.003)
    assert tr[0]["reason"] == "signal" and tr[0]["exit"] == 26 and abs(tr[0]["gross"] - 40.0) < 1e-9
    ok("T06 opposite-signal exit at NEXT open")


def t07_reentry_and_lo(A):
    n = 60
    O = np.ones(n); H = np.ones(n); L = np.ones(n); C = np.ones(n)
    fdn = np.zeros(n, bool); fup = np.zeros(n, bool); ex = np.zeros(n, bool)
    fup[12] = True; L[20] = 0.996
    fup[20] = True                       # fresh signal AT the stop bar -> must be skipped (t=xb+1)
    fup[30] = True                       # next fresh signal -> entry 31
    tr = SX.sim_stop(fdn, fup, ex, ex, "both", O, H, L, C, 10, n, 0.003)
    assert [t["entry"] for t in tr] == [13, 31], tr
    fup2 = np.zeros(n, bool); fup2[5] = True   # before LO=10 -> ignored
    tr2 = SX.sim_stop(fdn, fup2, ex, ex, "both", O, H, L, C, 10, n, 0.003)
    assert tr2 == []
    ok("T07 re-entry only after exit+1; LO=10 skip")


def t08_single_feed_masks(A):
    rng = np.random.default_rng(3)
    n = 500
    buy = rng.uniform(50, 200, (n, 1)); sell = rng.uniform(50, 200, (n, 1))
    rate = A.lagdiff(A.ratio(buy, sell, 10), 3)
    dn, up, dna, upa = A.masks(rate, 0.05)
    fin = np.isfinite(rate[:, 0])
    assert np.array_equal(up, fin & (rate[:, 0] > 0.05))
    assert np.array_equal(dn, fin & (rate[:, 0] < -0.05))
    assert np.array_equal(up, upa) and np.array_equal(dn, dna)   # 1 feed: all==any
    r2 = rate.copy(); r2[100, 0] = 0.05                          # exact threshold -> NOT up (strict)
    dn2, up2, _, _ = A.masks(r2, 0.05)
    assert not up2[100]
    r3 = rate.copy(); r3[101, 0] = np.nan                        # NaN -> no signal
    dn3, up3, _, _ = A.masks(r3, 0.05)
    assert not up3[101] and not dn3[101]
    ok("T08 single-feed masks degenerate correctly; strict th; NaN guard")


def t09_fresh(A):
    m = np.array([False, True, True, False, True, False])
    f = A.fresh(m)
    assert list(f) == [False, True, False, False, True, False]
    ok("T09 fresh edge-trigger (no consecutive re-fire, first bar False)")


def t10_resolver_fail_closed():
    files = ["parquet_2026-01/a.parquet"]
    assert S6._pick_one(files, "parquet_2026-01") == "parquet_2026-01/a.parquet"
    for bad in ([], ["parquet_2026-01/a.parquet", "parquet_2026-01/b.parquet"]):
        try:
            S6._pick_one(bad, "parquet_2026-01")
            raise AssertionError("resolver accepted %r" % bad)
        except RuntimeError:
            pass
    ok("T10 resolver: 1 parquet ACCEPT; 0 or 2 REJECT")


def t11_wiring_equals_sim_cell(A):
    rng = np.random.default_rng(9)
    n = 1440
    C = 1.0 * np.exp(np.cumsum(rng.normal(0, 0.0012, n)))
    O = np.r_[1.0, C[:-1]]
    H = np.maximum(O, C) * (1 + np.abs(rng.normal(0, 0.0006, n)))
    L = np.minimum(O, C) * (1 - np.abs(rng.normal(0, 0.0006, n)))
    cb = rng.uniform(50, 200, (n, 4)); cs = rng.uniform(50, 200, (n, 4))
    p4 = dict(cb=cb, cs=cs, O=O, H=H, L=L, C=C, mins=np.arange(n, dtype="int64") * 60000)
    p1 = SX.single_view(p4)
    rate = A.lagdiff(A.ratio(p1["cb"], p1["cs"], 10), 3)
    dn, up, _, _ = A.masks(rate, 0.05)
    mine = SX.sim_stop(A.fresh(dn), A.fresh(up), up, dn, "both", O, H, L, C, 10, n, 0.006)
    cell = RS.sim_cell(A, p1, (10,), 3, 0.05, {}, 10, n)
    assert mine == cell
    ok("T11 study wiring == frozen sim_cell on single-feed panel")


def t12_no_mutation(A, cfg):
    SG.assert_constants(A, cfg)
    assert A.STOP == 0.006
    ok("T12 engine constants never mutated by sim_stop")


def t13_days():
    days = SX.all_days_jan_aug()
    assert len(days) == 243 and days[0] == "2026-01-01" and days[-1] == "2026-08-31"
    assert "2026-02-29" not in days            # 2026 not a leap year
    ok("T13 243-day Jan-Aug mask exact")


if __name__ == "__main__":
    A, cfg = t01_engine_gate()
    t02_parity_random(A)
    t03_stop30_long()
    t04_gap_protection()
    t05_stop_before_signal()
    t06_signal_exit_next_open()
    t07_reentry_and_lo(A)
    t08_single_feed_masks(A)
    t09_fresh(A)
    t10_resolver_fail_closed()
    t11_wiring_equals_sim_cell(A)
    t12_no_mutation(A, cfg)
    t13_days()
    print("ALL %d TESTS PASS" % len(PASS), flush=True)
