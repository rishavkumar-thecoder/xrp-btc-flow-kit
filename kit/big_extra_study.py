# -*- coding: utf-8 -*-
"""BIG_EXTRA_R1 monthly runner: 35 audit-axis + 9 tighten + 220 R4 + 42 R5."""
import os,json,argparse
import numpy as np
import seal_guard as SG
import panel as P
import run_study as RS
import refine_tighten_study as RT
import cross_audit_study as CA
import aug_exit_hypotheses as R4
import aug_exit_management as R5
import big_sample_study as BS

HERE=os.path.dirname(os.path.abspath(__file__))
AGG16=BS.AGG16
FEE13=RS.FEE13
def load_json(p): return json.load(open(p,encoding="utf-8"))
def assert_month(day,month,cfg):
 if not day.startswith(month+"-"): raise RuntimeError("non-month day "+day)
 meta=SG.assert_day(day,None,cfg,allow_out_of_range=False)
 if meta["cls"]!="teacher": raise RuntimeError("refused non-teacher "+day)
 return meta

def true_range(d,n):
 tr=np.zeros(n); tr[0]=d["H"][0]-d["L"][0]
 for i in range(1,n):
  tr[i]=max(d["H"][i]-d["L"][i],abs(d["H"][i]-d["C"][i-1]),abs(d["L"][i]-d["C"][i-1]))
 return tr

def make_row(rid,params,role,per_day,rows_by_day,days,cfg):
 return BS.row_pack(rid,params,role,per_day,rows_by_day,days,cfg)

def axis_and_tighten(A,panels,days,cfg,ng,eg,lo,n,trade_ledger=None):
 cache={d:{} for d in days}
 trc={d:true_range(panels[d],n) for d in days}
 rows={}; eq_custom={}; eq_tighten={}
 # ---- Audit-axis variants: exact registered simulator family ----
 ax=eg["audit_axis"]
 cells={c["id"]:c for c in ng["cells"] if c["id"] in ax["cells"]}
 for cid in ax["cells"]:
  c=cells[cid]
  variants=[("STOP_"+sm,"both",sm) for sm in ax["stop_modes"]]+[("MODE_"+m,m,"static_06") for m in ax["side_modes"]]
  per={v[0]:{} for v in variants}; rbd={v[0]:{} for v in variants}
  e=dict(days_checked=0,trades_compared=0,mismatches=0)
  for day in days:
   d=panels[day]
   jd,ju=RS.joint_masks(A,d,tuple(c["windows"]),c["k"],c["th"],cache[day])
   fdn,fup=A.fresh(jd),A.fresh(ju)
   frozen=A.sim(fdn,fup,ju,jd,"both",d["O"],d["H"],d["L"],d["C"],lo,n)
   port0=CA.sim_custom(A,fdn,fup,ju,jd,d["O"],d["H"],d["L"],d["C"],lo,n,
                       side_mode="both",stop_mode="static_06",tr=trc[day])
   ok,why=RT.trades_equal(frozen,port0)
   if not ok: raise RuntimeError("AUDIT AXIS SIM PORT MISMATCH %s %s: %s"%(cid,day,why))
   e["days_checked"]+=1; e["trades_compared"]+=len(frozen)
   for vid,side_mode,stop_mode in variants:
    tr=CA.sim_custom(A,fdn,fup,ju,jd,d["O"],d["H"],d["L"],d["C"],lo,n,
                     side_mode=side_mode,stop_mode=stop_mode,tr=trc[day])
    per[vid][day]=RS.metrics(tr,d,n)
    rr=RS.trade_rows(tr,d)
    for x in rr: x["day"]=day
    rbd[vid][day]=rr
  eq_custom[cid]=e
  for vid,side_mode,stop_mode in variants:
   rid=cid+"__"+vid
   role="baseline_reference" if cid=="S10_K1_TH5" and side_mode=="short_only" else "audit_axis"
   params=dict(cell=cid,windows=c["windows"],k=c["k"],th=c["th"],side_mode=side_mode,
               stop_mode=stop_mode,buf_bps=None)
   rows[rid]=make_row(rid,params,role,per[vid],rbd[vid],days,cfg)
   if trade_ledger is not None:
    for day in days:
     for tr in rbd[vid][day]:
      rec=dict(config_id=rid,row_role=role,base_cell=cid,exit_family="frozen_engine",
               exit_variant=vid,windows="_".join(str(x) for x in c["windows"]),
               k=int(c["k"]),theta=float(c["th"]),side_mode=side_mode,
               stop_mode=stop_mode,buffer_bps=None,**tr)
      rec["base_trade_id"]="%s|%s|%s|%s|%s"%(cid,day,tr["sig"],tr["entry"],tr["side"])
      trade_ledger.append(rec)
 # ---- Stop-tightening variants; NONE is already in the 524-core census ----
 tg=eg["tighten"]; cells={c["id"]:c for c in ng["cells"] if c["id"] in tg["cells"]}
 wc=tg["warning_cell"]
 for cid in tg["cells"]:
  c=cells[cid]; eq=dict(days_checked=0,trades_compared=0,mismatches=0)
  per={b:{} for b in (10,15,20)}; rbd={b:{} for b in (10,15,20)}
  for day in days:
   d=panels[day]
   jd,ju=RS.joint_masks(A,d,tuple(c["windows"]),c["k"],c["th"],cache[day])
   wjd,wju=RS.joint_masks(A,d,tuple(wc["windows"]),wc["k"],wc["th"],cache[day])
   fdn,fup=A.fresh(jd),A.fresh(ju)
   frozen=A.sim(fdn,fup,ju,jd,"both",d["O"],d["H"],d["L"],d["C"],lo,n)
   port0=RT.sim_tighten(A,fdn,fup,ju,jd,wju,wjd,d["O"],d["H"],d["L"],d["C"],None,lo,n)
   ok,why=RT.trades_equal(frozen,port0)
   if not ok: raise RuntimeError("TIGHTEN NONE PORT MISMATCH %s %s: %s"%(cid,day,why))
   eq["days_checked"]+=1; eq["trades_compared"]+=len(frozen)
   for b in (10,15,20):
    tr=RT.sim_tighten(A,fdn,fup,ju,jd,wju,wjd,d["O"],d["H"],d["L"],d["C"],b,lo,n)
    per[b][day]=RS.metrics(tr,d,n)
    rr=RS.trade_rows(tr,d)
    for x in rr: x["day"]=day
    rbd[b][day]=rr
  eq_tighten[cid]=eq
  for b in (10,15,20):
   rid=cid+"__%db"%b
   params=dict(cell=cid,windows=c["windows"],k=c["k"],th=c["th"],side="both",
               side_mode="both",stop_mode="static_06",buf_bps=b)
   rows[rid]=make_row(rid,params,"tighten",per[b],rbd[b],days,cfg)
   if trade_ledger is not None:
    for day in days:
     for tr in rbd[b][day]:
      rec=dict(config_id=rid,row_role="tighten",base_cell=cid,exit_family="stop_tighten",
               exit_variant="%db"%b,windows="_".join(str(x) for x in c["windows"]),
               k=int(c["k"]),theta=float(c["th"]),side_mode="both",
               stop_mode="static_06",buffer_bps=int(b),**tr)
      rec["base_trade_id"]="%s|%s|%s|%s|%s"%(cid,day,tr["sig"],tr["entry"],tr["side"])
      trade_ledger.append(rec)
 return rows,dict(sim_custom=eq_custom,tighten=eq_tighten)

def pack_exit_variant(rid,x,kind):
 daily={}
 for z in x["daily"]:
  d=z["day"]
  daily[d]=[int(z["trades"]),float(z["gross"]),float(z["net13"]),float(z["net50"]),
            float(z["timing_alpha"]),int(z["stops"]),int(z["wins_net13"])]
 n=int(x["trades"])
 max_trade=round(float(x["max_trade_gross"]),3) if n else 0.0
 identity=round(float(x["net13_total"])-float(x["ex_best_trade_net13"])+FEE13,3) if n else 0.0
 # ex_best_trade_net13 is derived from daily-rounded PnL; max_trade_gross is
 # calculated directly from trade rows. Preserve the observed rounding delta rather
 # than treating the two independently rounded aggregates as an exact identity.
 identity_delta=round(max_trade-identity,3)
 rm_stops=int(x.get("dynamic_stop_exits",x.get("break_even_exits",0)))+int(x.get("trailing_exits",0))
 scalars=dict(max_trade_gross=max_trade,max_trade_identity_delta=identity_delta,
              min_trade_gross=float(x.get("min_trade_gross",0.0)),
              top3_trade_gross=float(x.get("top3_trade_gross",0.0)),
              wins13_total=sum(v[6] for v in daily.values()),long_gross=0.0,short_gross=0.0,
              hard_stops=int(x.get("hard_stop_exits",x.get("stops",0))),rm_stops=rm_stops)
 agg=dict(trades=n,gross_total=float(x["gross_total"]),net13_total=float(x["net13_total"]),
          net50_total=float(x["net50_total"]),timing_alpha_total=float(x["close_to_close_timing_alpha_proxy"]),
          worst_day_net13=float(x["worst_day_net13"]),worst_day_net50=float(x["worst_day_net50"]),
          ex_best_day_net13=float(x["ex_best_day_net13"]),ex_best_trade_net13=float(x["ex_best_trade_net13"]),
          top_trade_share_of_total_gross=(float(x["top_trade_share"]) if x.get("top_trade_share") is not None else None),
          cumulative_net13_max_drawdown_bps=float(x["dd_net13_bps"]),
          win_rate_gross=float(x.get("win_rate_gross",0.0)),
          win_rate_net13=round(sum(v[6] for v in daily.values())/n,4) if n else 0.0,
          stops_total=int(x.get("hard_stop_exits",0))+int(x.get("dynamic_stop_exits",x.get("break_even_exits",0))),
          days_net13_positive=sum(1 for v in daily.values() if v[2]>0),
          days_net50_positive=sum(1 for v in daily.values() if v[3]>0),
          top_day_share_of_total_gross=(float(x["top_day_share"]) if x.get("top_day_share") is not None else None))
 return dict(id=rid,params=dict(cell=x["cell"],variant=x["variant"],family=x["family"],kind=kind),
             role=kind,daily=daily,scalars=scalars,agg=agg)

def check_aug_row(rid,packed,fixture,kind):
 # Exact aggregate checks, plus common daily fields. This is a reproduction gate, not a fresh test.
 if kind in ("audit_axis","tighten"):
  want=fixture[kind][rid]
  for k in AGG16:
   if k in want and packed["agg"].get(k)!=want[k]:
    raise RuntimeError("AUG REPRO %s %s mismatch %r != %r"%(kind,rid,packed["agg"].get(k),want[k]))
 elif kind in ("r4","r5"):
  want=fixture[kind][rid]
  mp={"close_to_close_timing_alpha_proxy":"timing_alpha_total",
      "dd_net13_bps":"cumulative_net13_max_drawdown_bps","top_trade_share":"top_trade_share_of_total_gross"}
  for k,v in want["agg"].items():
   kk=mp.get(k,k)
   if kk in packed["agg"]:
    got=packed["agg"][kk]
    if got is None or v is None:
     if got is not v:
      raise RuntimeError("AUG REPRO %s %s %s null mismatch %r != %r"%(kind,rid,k,got,v))
    elif abs(float(got)-float(v))>0.011:
     raise RuntimeError("AUG REPRO %s %s %s mismatch %r != %r"%(kind,rid,k,got,v))
  got=packed["daily"]
  alpha_sum=0.0
  for old in want["daily"]:
   g=got[old["day"]]
   for idx,key in enumerate(("trades","gross","net13","net50")):
    if abs(float(g[idx])-float(old[key]))>0.011:
     raise RuntimeError("AUG REPRO %s %s %s mismatch %s"%(kind,rid,key,old["day"]))
   alpha_sum+=float(g[4])
  if abs(alpha_sum-float(want["agg"]["close_to_close_timing_alpha_proxy"]))>0.011:
   raise RuntimeError("AUG REPRO %s %s daily alpha sum mismatch %r != %r"%(kind,rid,alpha_sum,want["agg"]["close_to_close_timing_alpha_proxy"]))
 # Otherwise exact discrete gates are held by daily comparison above.

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--engine",required=True); ap.add_argument("--month",required=True)
 ap.add_argument("--manifest",required=True); ap.add_argument("--parquet",required=True)
 ap.add_argument("--grid",default=os.path.join(HERE,"big_extra_cells.json"))
 ap.add_argument("--fixtures",default=os.path.join(HERE,"big_extra_aug_fixtures.json"))
 ap.add_argument("--none-grid",default=os.path.join(HERE,"cross_audit_cells.json"))
 ap.add_argument("--r4-grid",default=os.path.join(HERE,"aug_exit_hypotheses.json"))
 ap.add_argument("--r5-grid",default=os.path.join(HERE,"aug_exit_management.json"))
 ap.add_argument("--out",required=True)
 a=ap.parse_args()
 cfg=SG.load_config(); A=SG.load_engine(a.engine,cfg); SG.assert_constants(A,cfg)
 grid=load_json(a.grid); fixtures=load_json(a.fixtures); corpus=grid["corpus"]
 if a.month not in grid["months"]: raise RuntimeError("month outside sealed grid")
 if SG.sha256(a.engine)!=grid["engine_sha256"]: raise RuntimeError("engine hash changed")
 if SG.sha256(a.fixtures)!=grid["fixtures_sha256"]: raise RuntimeError("August reproduction fixture sha mismatch")
 for p,key in ((a.none_grid,"cross_audit_cells"),(a.r4_grid,"r4_grid"),(a.r5_grid,"r5_grid")):
  if SG.sha256(p)!=grid["source_shas"][key]: raise RuntimeError("source grid sha mismatch "+key)
 for rel,key in (("cross_audit_study.py","cross_audit_study"),("refine_tighten_study.py","tighten_module"),
                 ("aug_exit_hypotheses.py","r4_module"),("aug_exit_management.py","r5_module"),
                 ("panel.py","panel_module"),("run_study.py","run_study_module"),
                 ("big_sample_cells.json","big_sample_cells")):
  if SG.sha256(os.path.join(HERE,rel))!=grid["source_shas"][key]:
   raise RuntimeError("analysis source sha mismatch "+rel)
 for rel,key in (("big_extra_study.py","big_extra_study"),("big_extra_pool.py","big_extra_pool"),
                 ("test_big_extra.py","test_big_extra"),("big_sample_study.py","big_sample_study"),
                 ("big_sample_pool.py","big_sample_pool")):
  if SG.sha256(os.path.join(HERE,rel))!=grid["code_shas"][key]:
   raise RuntimeError("BIG_EXTRA code sha mismatch "+rel)
 for rel,key in (("../.github/workflows/big_extra.yml","big_extra_workflow"),
                 ("../.github/workflows/big_extra_pool.yml","big_extra_pool_workflow")):
  if SG.sha256(os.path.normpath(os.path.join(HERE,rel)))!=grid["code_shas"][key]:
   raise RuntimeError("BIG_EXTRA workflow sha mismatch "+rel)
 ng=load_json(a.none_grid); r4g=load_json(a.r4_grid); r5g=load_json(a.r5_grid)
 CA.validate_grid(ng,cfg)
 R4.validate_grid(r4g,cfg,a.engine,a.r4_grid)
 R5.validate_grid(r5g,a.engine,a.r5_grid)
 ca=corpus[a.month]
 if os.path.getsize(a.parquet)!=ca["bytes"]: raise RuntimeError("parquet byte mismatch")
 import pyarrow.parquet as pq
 if pq.ParquetFile(a.parquet).metadata.num_rows!=ca["rows"]: raise RuntimeError("parquet row mismatch")
 dm=RS.discover(None,a.manifest); days=sorted(dm)
 if len(days)!=ca["days"] or any(not d.startswith(a.month+"-") for d in days):
  raise RuntimeError("manifest does not exactly match month corpus")
 for d in days: assert_month(d,a.month,cfg)
 panels={d:P.load_day(dm[d]) for d in days}
 for d in days:
  if len(panels[d]["C"])!=cfg["frozen"]["N"]: raise RuntimeError("bad 1m day "+d)
 lo=cfg["frozen"]["LO"]; n=cfg["frozen"]["N"]
 print("BIG_EXTRA",a.month,"accepted",len(days),"days; source and engine hashes OK",flush=True)
 rows,eq=axis_and_tighten(A,panels,days,cfg,ng,grid,lo,n)
 if len(rows)!=44: raise RuntimeError("expected 44 signal/stop additions, got %d"%len(rows))
 # R4 exit hypotheses
 for cell in r4g["cells"]:
  baseline,variants=R4.run_one_cell(A,panels,days,cfg,cell,r4g["variants"],lo,n)
  if a.month=="2026-08":
   anchor=r4g["baseline_anchors"][cell["id"]]
   diff={k:(baseline.get(k),v) for k,v in anchor.items() if baseline.get(k)!=v}
   if diff: raise RuntimeError("R4 AUG baseline anchor mismatch "+cell["id"]+" "+repr(diff))
  for x in variants:
   rid=x["cell"]+"__"+x["variant"]
   rows[rid]=pack_exit_variant(rid,x,"r4")
 # R5 exit hypotheses
 for cell in r5g["cells"]:
  baseline,variants=R5.run_cell(A,panels,days,cfg,cell,r5g["variants"],lo,n)
  if a.month=="2026-08":
   anchor=r5g["baseline_anchors"][cell["id"]]
   diff={k:(baseline.get(k),v) for k,v in anchor.items() if baseline.get(k)!=v}
   if diff: raise RuntimeError("R5 AUG baseline anchor mismatch "+cell["id"]+" "+repr(diff))
  for x in variants:
   rid=x["cell"]+"__"+x["variant"]
   rows[rid]=pack_exit_variant(rid,x,"r5")
 if len(rows)!=306: raise RuntimeError("expected 306 extra variants, got %d"%len(rows))
 if a.month=="2026-08":
  for rid in [x for x in rows if x.endswith(("STOP_static_10","STOP_atr60_25x","MODE_long_only","MODE_short_only","MODE_drift_240"))]:
   check_aug_row(rid,rows[rid],fixtures,"audit_axis")
  for rid in [x for x in rows if "__" in x and x.rsplit("__",1)[-1] in ("10b","15b","20b") and rid_in_tighten(x,grid)]:
   check_aug_row(rid,rows[rid],fixtures,"tighten")
  for rid,x in rows.items():
   if x["role"]=="r4": check_aug_row(rid,x,fixtures,"r4")
   elif x["role"]=="r5": check_aug_row(rid,x,fixtures,"r5")
 SG.assert_constants(A,cfg)
 out=dict(status=grid["status"],grid_id=grid["grid_id"],month=a.month,days=days,
          engine_sha256=SG.sha256(a.engine),grid_sha256=SG.sha256(a.grid),
          none_grid_sha256=SG.sha256(a.none_grid),r4_grid_sha256=SG.sha256(a.r4_grid),
          r5_grid_sha256=SG.sha256(a.r5_grid),parquet_bytes=ca["bytes"],parquet_rows=ca["rows"],
          gates=dict(engine=True,constants_post=True,axis_equivalence=eq["sim_custom"],
                     tighten_equivalence=eq["tighten"],aug_reproduction=(a.month!="2026-08" or "ALL_MATCHED")),
          row_count=len(rows),rows=rows)
 os.makedirs(os.path.dirname(os.path.abspath(a.out)),exist_ok=True)
 json.dump(RS._py(out),open(a.out,"w",encoding="utf-8"),indent=1,sort_keys=True)
 print("WROTE",a.out,os.path.getsize(a.out),"bytes | rows",len(rows),"axis/tighten eq",eq,flush=True)

def rid_in_tighten(rid,grid):
 return any(rid.startswith(c+"__") for c in grid["tighten"]["cells"])

if __name__=="__main__": main()
