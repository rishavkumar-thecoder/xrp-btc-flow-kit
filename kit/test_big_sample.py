# -*- coding: utf-8 -*-
"""test_big_sample.py — offline unit tests for the BIG_SAMPLE_R1 lane. No network, no market data."""
import socket
def _blocked(*a, **k): raise RuntimeError("OFFLINE GUARD: network forbidden in tests")
socket.socket.connect = _blocked; socket.socket.connect_ex = _blocked
socket.create_connection = _blocked; socket.getaddrinfo = _blocked; socket.gethostbyname = _blocked

import os, sys, json, copy
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import big_sample_study as BS
import big_sample_pool as BP
import july_validate as JV
import refine_tighten_study as RT
import cross_audit_study as CA
import seal_guard as SG
import numpy as np

PASS = []
def ok(name): PASS.append(name); print("ok %s" % name, flush=True)
def L(p): return json.load(open(os.path.join(HERE, p), encoding="utf-8"))

grid = L("big_sample_cells.json"); corpus = L("big_sample_corpus.json"); fx = L("big_sample_fixtures.json")
none_path = os.path.join(HERE, "cross_audit_cells.json")

# T1 grid validation passes on the sealed files
BS.validate_grid(grid, corpus, "2026-01", none_path); ok("T1_grid_valid")

# T2 month whitelist / spend guards
for bad in ("2026-12", "2026-09", "2025-08", "2026-13"):
    try:
        BS.validate_grid(grid, corpus, bad, none_path); raise AssertionError("accepted " + bad)
    except RuntimeError: pass
ok("T2_month_guards")

# T3 tampered grids refused
g2 = copy.deepcopy(grid); g2["overlays"] = g2["overlays"][:-1]
try: BS.validate_grid(g2, corpus, "2026-01", none_path); raise AssertionError("10 overlays accepted")
except RuntimeError: pass
g3 = copy.deepcopy(grid); g3["tighten_spec"]["warning_cell"]["th"] = 0.07
try: BS.validate_grid(g3, corpus, "2026-01", none_path); raise AssertionError("bad warning cell accepted")
except RuntimeError: pass
g4 = copy.deepcopy(grid); g4["none_census_ref"]["sha256"] = "0" * 64
try: BS.validate_grid(g4, corpus, "2026-01", none_path); raise AssertionError("bad none sha accepted")
except RuntimeError: pass
ok("T3_tamper_guards")

# T4 corpus integrity
assert len(corpus) == 8 and sum(c["days"] for c in corpus.values()) == 243
assert all(c["rows"] == c["days"] * 5760 for c in corpus.values())
assert corpus["2026-07"]["hf_prefix"] == "parquet_july" and corpus["2026-08"]["hf_prefix"] == "parquet"
assert all(corpus["2026-%s" % m]["hf_prefix"] == "parquet_2026-%s" % m for m in ("01","02","03","04","05","06"))
ok("T4_corpus_243d")

# T5 fixtures integrity
assert len(fx["2026-07"]["none"]) == 524 and len(fx["2026-08"]["none"]) == 524
assert len(fx["2026-07"]["overlays"]) == 3 and len(fx["2026-08"]["overlays"]) == 9
assert len(fx["2026-07"]["passive_long"]) == 31 and len(fx["2026-08"]["passive_long"]) == 31
assert fx["2026-08"]["overlays"]["H_A__SHORT"]["net13_total"] == -1452.51
assert fx["2026-07"]["overlays"]["C2__20b"]["net13_total"] == 426.61
assert fx["2026-07"]["overlays"]["C2__20b"]["timing_alpha_total"] == 5.78
assert round(sum(fx["2026-07"]["passive_long"].values()), 2) == 262.37
assert round(sum(fx["2026-08"]["passive_long"].values()), 2) == 2916.56
ok("T5_fixtures")

# T6 pool math on a hand-computed synthetic case
# month A: d1 [2, 100, 94.8, 80, 10, 1, 1], d2 [1, -50, -52.6, -60, -5, 1, 0]
# month B: d3 [1, 200, 197.4, 190, 20, 0, 1], d4 [0, 0, 0, 0, 0, 0, 0]
dbm = {"A": {"d1": [2, 100.0, 94.8, 80.0, 10.0, 1, 1], "d2": [1, -50.0, -52.6, -60.0, -5.0, 1, 0]},
       "B": {"d3": [1, 200.0, 197.4, 190.0, 20.0, 0, 1], "d4": [0, 0.0, 0.0, 0.0, 0.0, 0, 0]}}
sbm = {"A": {"max_trade_gross": 90.0}, "B": {"max_trade_gross": 200.0}}
p = BP.pool_metrics(["A", "B"], dbm, sbm, [0, 1, 2, 3])
assert p["n"] == 4 and p["gross"] == 250.0 and p["net13"] == 239.6 and p["net50"] == 210.0
assert p["alpha"] == 25.0 and p["alpha0"] == 35.4 and p["stops"] == 2
assert p["worst13"] == -52.6 and p["best_day"] == ("B", "d3")
assert p["exBD13"] == 42.2 and p["exBD_g"] == 50.0            # 239.6-197.4 ; 250-200
assert p["exBT13"] == 42.2 and p["exBT_g"] == 50.0            # 239.6-(200-2.6) ; 250-200
assert p["top1"] == 0.8 and p["green13"] == 2 and p["wr13"] == 0.5
assert p["dd13"] == 52.6                                       # peak 94.8 -> 42.2
assert p["ladder"]["2"]["net"] == 242.0                        # 250-2*4
assert p["ladder"]["2"]["exBD"] == 44.0                        # 50-2*(4-1), best day d3 has 1 trade
assert p["ladder"]["2"]["exBT"] == 44.0                        # 50-2*(4-1)
ok("T6_pool_math")

# T7 fee_screen identical to the sealed July screen implementation
sc = grid["primary_fee_screen"]
cases = [dict(trades=20, net13_total=100.0, timing_alpha_total=5.0, ex_best_day_net13=10.0,
              ex_best_trade_net13=10.0, worst_day_net13=-100.0, top_trade_share_of_total_gross=0.3),
         dict(trades=10, net13_total=100.0, timing_alpha_total=5.0, ex_best_day_net13=10.0,
              ex_best_trade_net13=10.0, worst_day_net13=-100.0, top_trade_share_of_total_gross=0.3),
         dict(trades=20, net13_total=100.0, timing_alpha_total=-5.0, ex_best_day_net13=10.0,
              ex_best_trade_net13=10.0, worst_day_net13=-100.0, top_trade_share_of_total_gross=0.3),
         dict(trades=20, net13_total=100.0, timing_alpha_total=5.0, ex_best_day_net13=-1.0,
              ex_best_trade_net13=10.0, worst_day_net13=-100.0, top_trade_share_of_total_gross=0.3),
         dict(trades=20, net13_total=100.0, timing_alpha_total=5.0, ex_best_day_net13=10.0,
              ex_best_trade_net13=10.0, worst_day_net13=-160.0, top_trade_share_of_total_gross=0.3),
         dict(trades=20, net13_total=100.0, timing_alpha_total=5.0, ex_best_day_net13=10.0,
              ex_best_trade_net13=10.0, worst_day_net13=None, top_trade_share_of_total_gross=None)]
for c in cases:
    assert BP.fee_screen(c, sc) == JV.fee_screen(c, sc)
ok("T7_screen_equivalence")

# T8 zero-fee pass logic
good = dict(alpha0=10.0, ladder={"2": dict(net=5.0, exBD=1.0, exBT=1.0)})
bad1 = dict(alpha0=-1.0, ladder={"2": dict(net=5.0, exBD=1.0, exBT=1.0)})
bad2 = dict(alpha0=10.0, ladder={"2": dict(net=5.0, exBD=-1.0, exBT=1.0)})
assert BP.zf_pass(good) and not BP.zf_pass(bad1) and not BP.zf_pass(bad2)
ok("T8_zf_logic")

# T9 ratchet mechanics (synthetic, stub engine constants only)
class Stub: STOP = 0.006
n, lo = 12, 1
O = [100.0] * n; H = [100.0] * n; L = [100.0] * n; C = [100.0] * n
ent_up = [False] * n; ent_up[2] = True
ent_dn = [False] * n; exd = [False] * n; exu = [False] * n
wjd = [False] * n; wju = [False] * n
C[5] = 101.0; wjd[5] = True; L[6] = 100.5
tr = RT.sim_tighten(Stub, ent_dn, ent_up, exd, exu, wju, wjd, O, H, L, C, 10, lo, n)
assert len(tr) == 1 and tr[0]["reason"] == "rm_stop" and tr[0]["exit"] == 6
tr0 = RT.sim_tighten(Stub, ent_dn, ent_up, exd, exu, wju, wjd, O, H, L, C, None, lo, n)
assert len(tr0) == 1 and tr0[0]["reason"] == "end"
ent_dn2 = [False] * n; ent_dn2[2] = True
H2 = [100.0] * n; C2 = [100.0] * n; C2[5] = 99.0; wju2 = [False] * n; wju2[5] = True; H2[6] = 99.5
trs = RT.sim_tighten(Stub, ent_dn2, [False] * n, exd, exu, wju2, [False] * n, O, H2, L, C2, 10, lo, n)
assert len(trs) == 1 and trs[0]["reason"] == "rm_stop" and trs[0]["side"] == -1
ok("T9_ratchet")

# T10 jackknife arithmetic (leave-one-month-out)
per_month = {"A": [3, 50.0, 42.2, 5.0], "B": [1, 200.0, 197.4, 20.0]}
tot13, tota = 239.6, 25.0
jn = [round(tot13 - per_month[m][2], 2) for m in ("A", "B")]
ja = [round(tota - per_month[m][3], 2) for m in ("A", "B")]
assert jn == [197.4, 42.2] and ja == [20.0, 5.0]
assert (all(x > 0 for x in jn) and all(x > 0 for x in ja)) is True
ok("T10_jackknife")

# T11 overlay roles / eligibility
elig = grid["eligible_roles"]
assert "baseline_reference" not in elig
assert [o["id"] for o in grid["overlays"] if o["role"] == "primary_challenger"] == ["C2__20b"]
assert len([o for o in grid["overlays"] if o["buf_bps"] is None]) == 1  # H_A only
ok("T11_roles")

# T12 August H_A short-only source simulator is trade-for-trade equivalent to frozen A.sim.
cfg = SG.load_config()
A = SG.load_engine(os.path.join(HERE, "..", "engine", "analyze_locked.py"), cfg)
n, lo = 64, 10
O = np.full(n, 100.0); H = np.full(n, 100.2); L = np.full(n, 99.8); C = np.full(n, 100.0)
fdn = np.zeros(n, dtype=bool); fup = np.zeros(n, dtype=bool)
ex_dn = np.zeros(n, dtype=bool); ex_up = np.zeros(n, dtype=bool)
fdn[12] = True; ex_dn[20] = True
frozen = A.sim(fdn, fup, ex_dn, ex_up, "short", O, H, L, C, lo, n)
source = CA.sim_custom(A, fdn, fup, ex_dn, ex_up, O, H, L, C, lo, n,
                       side_mode="short_only", stop_mode="static_06")
ok_eq, why = RT.trades_equal(frozen, source)
assert ok_eq, why
ok("T12_ha_source_port_equivalence")

# T13 half-cent tie tolerance is scoped + documented (Aug H_A reference row only)
got = {"net13_total": -1452.50}; want = {"net13_total": -1452.51}
BS.repro_check("tie_ok", got, want, ("net13_total",), tol=0.011)          # 0.01 tie absorbed
try:
    BS.repro_check("tie_default", got, want, ("net13_total",)); raise AssertionError("default tol accepted 0.01")
except RuntimeError: pass
try:
    BS.repro_check("tie_toobig", {"net13_total": -1452.49}, want, ("net13_total",), tol=0.011)
    raise AssertionError("0.02 drift accepted under 0.011 tol")
except RuntimeError: pass
assert fx["2026-08"]["overlays"]["H_A__SHORT"]["_repro_float_tol_bps"] == 0.011
assert fx["2026-08"]["overlays"]["H_A__SHORT"]["net13_total"] == -1452.51   # published value kept
assert "_repro_float_tol_bps" not in fx["2026-07"]["overlays"]["H_A__SHORT"]  # scoped to Aug only
assert all("_repro_float_tol_bps" not in v for v in fx["2026-08"]["none"].values())  # NONE stays exact
ok("T13_halfcent_tie_tolerance")

print("ALL %d TESTS PASS" % len(PASS), flush=True)
