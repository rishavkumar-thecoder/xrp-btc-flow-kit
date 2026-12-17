# -*- coding: utf-8 -*-
"""Offline BIG_EXTRA_R1 structural and simulator-equivalence tests. No network/market data."""
import os,sys,json,socket,numpy as np
def blocked(*a,**k): raise RuntimeError("OFFLINE TEST: network blocked")
socket.socket.connect=blocked; socket.socket.connect_ex=blocked
socket.create_connection=blocked; socket.getaddrinfo=blocked; socket.gethostbyname=blocked
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE)
import seal_guard as SG
import cross_audit_study as CA
import refine_tighten_study as RT
import aug_exit_hypotheses as R4
import aug_exit_management as R5
import big_extra_study as X
import big_extra_pool as XP
import big_sample_pool as BP
def L(n): return json.load(open(os.path.join(HERE,n),encoding="utf-8"))
PASS=[]
def ok(n): PASS.append(n); print("ok",n,flush=True)
g=L("big_extra_cells.json"); fx=L("big_extra_aug_fixtures.json")
ng=L("cross_audit_cells.json"); r4=L("aug_exit_hypotheses.json"); r5=L("aug_exit_management.json")
assert g["counts"]==dict(audit_axis=35,tighten_non_none=9,r4=220,r5=42,total=306)
ids=[]
for c in g["audit_axis"]["cells"]:
 ids += [c+"__STOP_"+s for s in g["audit_axis"]["stop_modes"]]
 ids += [c+"__MODE_"+s for s in g["audit_axis"]["side_modes"]]
for c in g["tighten"]["cells"]:
 ids += [c+"__%db"%b for b in (10,15,20)]
ids += [c["id"]+"__"+v["id"] for c in r4["cells"] for v in r4["variants"]]
ids += [c["id"]+"__"+v["id"] for c in r5["cells"] for v in r5["variants"]]
assert len(ids)==306 and len(set(ids))==306
ok("T1_frozen_306_id_universe")
assert len(g["months"])==8 and sum(x["days"] for x in g["corpus"].values())==243
assert len(fx["audit_axis"])==35 and len(fx["tighten"])==9 and len(fx["r4"])==220 and len(fx["r5"])==42
def sha(path):
 import hashlib
 h=hashlib.sha256()
 with open(path,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""): h.update(b)
 return h.hexdigest()
assert sha(os.path.join(HERE,"big_extra_aug_fixtures.json"))==g["fixtures_sha256"]
assert sha(os.path.join(HERE,"big_sample_cells.json"))==g["source_shas"]["big_sample_cells"]
assert g["primary_fee_screen"]==L("big_sample_cells.json")["primary_fee_screen"]
assert g["monthly_grid_sha256"]=="51ecbb1a239541f5bffaea0ce58a1e535740e8ffcf05400f87bd8f309bcf39ec"
ok("T2_243d_corpus_Aug_fixtures_and_sealed_screen_hashes")
cfg=SG.load_config(); engine=os.path.join(HERE,"..","engine","analyze_locked.py")
A=SG.load_engine(engine,cfg)
CA.validate_grid(ng,cfg); R4.validate_grid(r4,cfg,engine,os.path.join(HERE,"aug_exit_hypotheses.json"))
R5.validate_grid(r5,engine,os.path.join(HERE,"aug_exit_management.json"))
ok("T3_source_grid_and_hash_validation")
# Synthetic one-position sequence: prove the cross-audit static_06 port and tighten NONE port
n=96; lo=10
O=np.full(n,100.0); H=np.full(n,100.3); L=np.full(n,99.7); C=np.full(n,100.0)
fdn=np.zeros(n,dtype=bool); fup=np.zeros(n,dtype=bool)
exdn=np.zeros(n,dtype=bool); exup=np.zeros(n,dtype=bool)
fdn[12]=True; exdn[24]=True; fup[38]=True; exup[50]=True
frozen=A.sim(fdn,fup,exdn,exup,"both",O,H,L,C,lo,n)
source=CA.sim_custom(A,fdn,fup,exdn,exup,O,H,L,C,lo,n,side_mode="both",stop_mode="static_06")
same,why=RT.trades_equal(frozen,source); assert same,why
ok("T4_sim_custom_frozen_equivalence")
# warning masks identical; RT NONE must preserve trade-for-trade
wjd=fdn.copy(); wju=fup.copy()
tight=RT.sim_tighten(A,fdn,fup,exdn,exup,wju,wjd,O,H,L,C,None,lo,n)
same,why=RT.trades_equal(frozen,tight); assert same,why
ok("T5_tighten_NONE_frozen_equivalence")
# Exit-variant aggregation preserves daily timing alpha and Net13 wins.
sample=dict(cell="x",variant="y",family="BE",trades=1,gross_total=10.0,max_trade_gross=10.0,
 min_trade_gross=10.0,top3_trade_gross=10.0,net13_total=7.4,net50_total=0.0,
 close_to_close_timing_alpha_proxy=3.0,worst_day_net13=7.4,worst_day_net50=0.0,
 ex_best_day_net13=0.0,ex_best_trade_net13=0.0,top_trade_share=1.0,dd_net13_bps=0.0,
 hard_stop_exits=0,break_even_exits=0,partial_trades=0,trailing_exits=0,
 daily=[dict(day="2026-08-01",trades=1,gross=10.0,net13=7.4,net50=0.0,
             timing_alpha=3.0,wins=1,wins_net13=1,stops=0)])
p=X.pack_exit_variant("x__y",sample,"r5")
assert p["daily"]["2026-08-01"]==[1,10.0,7.4,0.0,3.0,0,1]
assert abs(p["scalars"]["max_trade_gross"]-10.0)<1e-9
assert p["scalars"]["max_trade_identity_delta"]==0.0
ok("T6_exit_packing_daily_alpha_and_concentration")
# T9 R4/R5 variants can legitimately have undefined concentration ratios if gross<=0.
sample["top_trade_share"]=None; sample["top_day_share"]=None
pn=X.pack_exit_variant("x__null",sample,"r4")
assert pn["agg"]["top_trade_share_of_total_gross"] is None
assert pn["agg"]["top_day_share_of_total_gross"] is None
fxnull={"r4":{"x__null":{"agg":{"top_trade_share":None,
    "close_to_close_timing_alpha_proxy":3.0},
    "daily":[dict(day="2026-08-01",trades=1,gross=10.0,net13=7.4,net50=0.0)]}}}
X.check_aug_row("x__null",pn,fxnull,"r4")
ok("T9_null_concentration_fixture_handling")
# Pooled metric sanity and fee-sensitivity path.
dm={"2026-01":{"2026-01-01":[1,10.0,7.4,0.0,3.0,0,1]}}
sm={"2026-01":{"max_trade_gross":10.0}}
po=BP.pool_metrics(["2026-01"],dm,sm,[0,1,2,3])
assert po["n"]==1 and po["net13"]==7.4 and po["alpha"]==3.0 and po["exBT13"]==0.0
ok("T7_pool_math")
# T8 pooled exit-family rounding: exact monthly trade-row totals override per-day rounded sums.
daily={"2026-01":{"2026-01-01":[1,10.01,7.41,0.0,1.0,0,1],
                  "2026-01-02":[1,10.01,7.41,0.0,1.0,0,1]}}
scalar={"2026-01":{"max_trade_gross":10.0}}
agg={"2026-01":dict(trades=2,gross_total=20.0,net13_total=14.8,net50_total=0.0,timing_alpha_total=2.0)}
px=XP.pool_extra_metrics(["2026-01"],daily,scalar,agg,[0,1,2,3])
assert (px["n"],px["gross"],px["net13"],px["net50"],px["alpha"])==(2,20.0,14.8,0.0,2.0)
assert px["exBT13"]==7.4 and px["top1"]==0.5 and px["ladder"]["2"]["net"]==16.0
# Zero-trade configuration must remain poolable (no best_day tuple).
zero_daily={"2026-01":{"2026-01-01":[0,0.0,0.0,0.0,0.0,0,0]}}
zero_scalar={"2026-01":{"max_trade_gross":0.0}}
zero_agg={"2026-01":dict(trades=0,gross_total=0.0,net13_total=0.0,net50_total=0.0,timing_alpha_total=0.0)}
pz=XP.pool_extra_metrics(["2026-01"],zero_daily,zero_scalar,zero_agg,[0,1,2,3])
assert pz["n"]==0 and pz["top1"] is None and pz["exBT13"]==0.0
ok("T8_pool_exact_trade_totals_and_zero_trade_guard")
# T10 monthly artifact signature contract: no config_sha256 is emitted or required.
expected_sig=(g["engine_sha256"],g["monthly_grid_sha256"],g["source_shas"]["cross_audit_cells"],
              g["source_shas"]["r4_grid"],g["source_shas"]["r5_grid"])
detail_sig={m:dict(zip(("engine_sha256","grid_sha256","none_grid_sha256","r4_grid_sha256","r5_grid_sha256"),expected_sig)) for m in g["months"]}
assert XP.validate_monthly_signatures(detail_sig,g)==expected_sig
bad_grid=dict(g); bad_grid["monthly_grid_sha256"]="0"*64
try: XP.validate_monthly_signatures(detail_sig,bad_grid)
except RuntimeError: pass
else: raise AssertionError("monthly grid mismatch was not rejected")
ok("T10_monthly_hash_contract_without_config_sha256")
print("ALL",len(PASS),"TESTS PASS",flush=True)
