# -*- coding: utf-8 -*-
"""R5: August 1m-OHLC proxy for 21 BE/PT/TR variants on TH5/TH7 only.

SPENT August teacher only. Fixed-entry paired replay. Not an aggTrades/tick replay.
"""
import os,json,argparse,hashlib,math
import numpy as np
import seal_guard as SG
import panel as P
import run_study as RS

AUG_PREFIX="2026-08-"
EXPECTED_DAYS=["2026-08-%02d"%d for d in range(1,32)]
EXPECTED_GRID_SHA256="48a83909a0a6fbf0928a41295c68dcb7667252e5dbe81188af389979bc7e76ff"
FEE13,FEE50=2.6,10.0
DEFAULT_GRID=os.path.join(os.path.dirname(os.path.abspath(__file__)),"aug_exit_management.json")

def sha(path):
 h=hashlib.sha256()
 with open(path,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""): h.update(b)
 return h.hexdigest()

def _cross(side,op,hi,lo,stop):
 return lo<=stop if side==1 else hi>=stop

def _fill(side,op,stop):
 return min(op,stop) if side==1 else max(op,stop)

def _tighten(old,new,side):
 return max(old,new) if side==1 else min(old,new)

def simulate_trade_ohlc(d,base,v,stop_pct):
 side=int(base["side"]); ep=float(base["ep"])
 entry=int(base["entry"]); end=int(base["exit"])
 O,H,L,C=d["O"],d["H"],d["L"],d["C"]
 hard=ep*(1-stop_pct) if side==1 else ep*(1+stop_pct)
 active=hard; dynamic=False
 highwater=ep; lowwater=ep; peak_mfe=0.0
 partial=False; fraction=0.0; partial_px=None
 final_px=float(base["xp"]); final_exit=end; reason=str(base["reason"])
 fam=v["family"]
 for m in range(entry,end+1):
  # A signal exit is at this minute's open. The frozen engine checked the active
  # stop on the preceding signal bar; do not invent an extra stop check after exit.
  if m==end and base["reason"]=="signal":
   final_px=float(base["xp"]); final_exit=end; reason="signal"; break

  op,hi,lo,cl=map(float,(O[m],H[m],L[m],C[m]))
  # Stop in force at the start of the candle always has priority over any target.
  if _cross(side,op,hi,lo,active):
   final_px=_fill(side,op,active); final_exit=m
   reason=("break_even" if fam=="BE" and dynamic else
           "trailing" if fam=="TR" and dynamic else "stop")
   break

  # Partial TP is checked only after the active stop. A touch is assumed filled
  # at the exact target; if both stop and target occur in one bar, stop wins.
  if fam=="PT" and not partial:
   target=float(v["target"])
   target_px=ep*(1+side*target/10000.0)
   touched=(hi>=target_px) if side==1 else (lo<=target_px)
   if touched:
    partial=True; fraction=float(v["fraction"]); partial_px=target_px

  # Original source stop/end boundary remains the maximum holding time.
  if m==end:
   final_px=float(base["xp"]); final_exit=end; reason=str(base["reason"]); break

  # Current candle has completed. New stop changes are active from next candle.
  fav_px=hi if side==1 else lo
  mfe=side*(fav_px/ep-1.0)*10000.0
  if mfe>peak_mfe+1e-10:
   peak_mfe=mfe
   if side==1: highwater=max(highwater,fav_px)
   else: lowwater=min(lowwater,fav_px)

  candidate=None
  if fam=="BE":
   if peak_mfe+1e-8>=float(v["activation"]):
    candidate=ep*(1+side*float(v["lock"])/10000.0)
  elif fam=="TR":
   if peak_mfe+1e-8>=float(v["activation"]):
    candidate=(highwater*(1-float(v["distance"])/10000.0) if side==1
               else lowwater*(1+float(v["distance"])/10000.0))
  elif fam=="PT":
   candidate=None
  else:
   raise ValueError("unknown family "+str(fam))
  if candidate is not None:
   newer=_tighten(active,float(candidate),side)
   if abs(newer-active)>1e-12:
    active=newer; dynamic=(active>hard+1e-12 if side==1 else active<hard-1e-12)

 # Weighted P&L for partial fills: fee charged once per original trade.
 if partial:
  remaining=1.0-fraction
  gross=fraction*(side*(partial_px-ep)/ep*10000.0)+remaining*(side*(final_px-ep)/ep*10000.0)
  final_reason=reason
 else:
  gross=side*(final_px-ep)/ep*10000.0
  final_reason=reason
 out=dict(base)
 out.update(exit=final_exit,xp=final_px,gross=round(gross,3),hold=final_exit-entry,
  reason=final_reason,exit_reason=reason,partial_taken=partial,partial_fraction=fraction,
  dynamic_exit=reason in ("break_even","trailing"),dynamic_exit_reason=(reason if reason in ("break_even","trailing") else None),
  hard_stop=reason=="stop",break_even_exit=reason=="break_even",trailing_exit=reason=="trailing")
 return out

def _daily_dd(vals):
 peak=0.0; cur=0.0; worst=0.0
 for x in vals:
  cur+=float(x); peak=max(peak,cur); worst=max(worst,peak-cur)
 return round(worst,2)

def summarize(cell,v,per_day,rows_by_day,base_rows):
 days=list(per_day)
 agg=RS.aggregate(per_day,days,rows_by_day,{"min_green_frac_net50":0.60,"worst_day_net13_floor":-150.0,
  "max_cum_drawdown_bps":300.0,"max_top_day_share":0.40,"max_top_trade_share":0.50,"min_trades_per_day":1.0})
 flat=[t for d in days for t in rows_by_day[d]]
 baseflat=[t for d in days for t in base_rows[d]]
 n=len(flat); gross=round(sum(float(t["gross"]) for t in flat),2)
 deltas=[float(x["gross"])-float(y["gross"]) for x,y in zip(flat,baseflat)]
 if len(flat)!=len(baseflat): raise RuntimeError("fixed-entry trade count changed")
 reasons={k:sum(1 for t in flat if t["reason"].startswith(k)) for k in ("stop","break_even","trailing","partial")}
 gross_days=[per_day[d]["gross"] for d in days]
 return dict(cell=cell["id"],label=cell["label"],variant=v["id"],family=v["family"],params=v,
  trades=n,gross_total=gross,zero_fee_pnl_bps=gross,
  max_trade_gross=round(max((float(t["gross"]) for t in flat),default=0.0),3),
  min_trade_gross=round(min((float(t["gross"]) for t in flat),default=0.0),3),
  top3_trade_gross=round(sum(sorted((float(t["gross"]) for t in flat),reverse=True)[:3]),3),
  net13_total=round(gross-FEE13*n,2),net50_total=round(gross-FEE50*n,2),wins=sum(t["gross"]>0 for t in flat),
  losses=sum(t["gross"]<0 for t in flat),win_rate_gross=round(sum(t["gross"]>0 for t in flat)/n,4) if n else None,
  long_trades=sum(t["side"]=="LONG" for t in flat),short_trades=sum(t["side"]=="SHORT" for t in flat),
  days_gross_positive=sum(per_day[d]["gross"]>0 for d in days),
  days_net13_positive=agg["days_net13_positive"],days_net50_positive=agg["days_net50_positive"],
  worst_day_gross=round(min(gross_days),2) if gross_days else None,
  worst_day_net13=agg["worst_day_net13"],worst_day_net50=agg["worst_day_net50"],
  dd_gross_bps=_daily_dd(gross_days),dd_net13_bps=agg["cumulative_net13_max_drawdown_bps"],
  dd_net50_bps=_daily_dd([per_day[d]["net50"] for d in days]),
  ex_best_day_net13=agg["ex_best_day_net13"],ex_best_trade_net13=agg["ex_best_trade_net13"],
  top_day_share=agg["top_day_share_of_total_gross"],top_trade_share=agg["top_trade_share_of_total_gross"],
  median_hold_minutes=float(np.median([t["hold"] for t in flat])) if n else None,
  break_even_exits=reasons["break_even"],trailing_exits=reasons["trailing"],
  hard_stop_exits=reasons["stop"],partial_trades=sum(t.get("partial_taken",False) for t in flat),
  partial_fraction_total=round(sum(float(t.get("partial_fraction",0)) for t in flat),3),
  improved_trades=sum(x>0.01 for x in deltas),worsened_trades=sum(x<-0.01 for x in deltas),
  unchanged_trades=sum(abs(x)<=0.01 for x in deltas),
  delta_gross_vs_baseline=round(gross-sum(float(t["gross"]) for t in baseflat),2),
  delta_net13_vs_baseline=round(gross-sum(float(t["gross"]) for t in baseflat),2),
  delta_net50_vs_baseline=round(gross-sum(float(t["gross"]) for t in baseflat),2),
  close_to_close_timing_alpha_proxy=agg["timing_alpha_total"],
  daily=[dict(day=d,trades=per_day[d]["n"],gross=per_day[d]["gross"],net13=per_day[d]["net13"],
    net50=per_day[d]["net50"],timing_alpha=per_day[d]["timing_alpha"],wins=per_day[d]["wins"],
    wins_net13=sum(1 for t in rows_by_day[d] if t["gross"]-FEE13>0),stops=per_day[d]["stops"],
    partial_trades=sum(t.get("partial_taken",False) for t in flat if t.get("day")==d)) for d in days])

def run_cell(A,panels,days,cfg,cell,variants,lo,n,trade_ledger=None):
 cache={d:{} for d in days}; base_trades={}; base_metrics={}; base_rows={}
 for day in days:
  d=panels[day]
  jd,ju=RS.joint_masks(A,d,tuple(cell["windows"]),cell["k"],cell["th"],cache[day])
  tr=A.sim(A.fresh(jd),A.fresh(ju),ju,jd,"both",d["O"],d["H"],d["L"],d["C"],lo,n)
  base_trades[day]=tr; base_metrics[day]=RS.metrics(tr,d,n); base_rows[day]=RS.trade_rows(tr,d)
  for row in base_rows[day]: row["day"]=day
 base_agg=RS.aggregate(base_metrics,days,base_rows,cfg["rubric"])
 baseline=dict(cell=cell["id"],label=cell["label"],trades=base_agg["trades"],
  gross_total=base_agg["gross_total"],net13_total=base_agg["net13_total"],net50_total=base_agg["net50_total"],
  timing_alpha_total=base_agg["timing_alpha_total"],worst_day_net13=base_agg["worst_day_net13"],
  worst_day_net50=base_agg["worst_day_net50"],stops_total=base_agg["stops_total"],
  days_net13_positive=base_agg["days_net13_positive"],days_net50_positive=base_agg["days_net50_positive"],
  ex_best_day_net13=base_agg["ex_best_day_net13"],ex_best_trade_net13=base_agg["ex_best_trade_net13"],
  cumulative_net13_max_drawdown_bps=base_agg["cumulative_net13_max_drawdown_bps"],
  win_rate_net13=base_agg["win_rate_net13"])
 out=[]
 for v in variants:
  per_day={}; rows_by_day={}
  for day in days:
   d=panels[day]
   newtr=[simulate_trade_ohlc(d,t,v,A.STOP) for t in base_trades[day]]
   m=RS.metrics(newtr,d,n)
   m["stops"]=sum(t["reason"].startswith(("stop","break_even","trailing")) for t in newtr)
   m["partial_trades"]=sum(t.get("partial_taken",False) for t in newtr)
   per_day[day]=m
   rows=RS.trade_rows(newtr,d)
   # Keep partial metadata for summary counts; RS.trade_rows intentionally omits it.
   for ix,row in enumerate(rows):
    row["day"]=day
    row["partial_taken"]=newtr[ix].get("partial_taken",False)
    row["partial_fraction"]=newtr[ix].get("partial_fraction",0.0)
   rows_by_day[day]=rows
   if trade_ledger is not None:
    config_id=cell["id"]+"__"+v["id"]
    for ix,row in enumerate(rows):
     base=base_trades[day][ix]
     enriched=dict(config_id=config_id,row_role="r5",base_cell=cell["id"],
                   exit_family=v["family"],exit_variant=v["id"],
                   windows="_".join(str(x) for x in cell["windows"]),
                   k=int(cell["k"]),theta=float(cell["th"]),side_mode="both",
                   stop_mode="static_06",buffer_bps=None,
                   baseline_gross=float(base["gross"]),baseline_reason=base["reason"],
                   baseline_exit=int(base["exit"]),baseline_hold=int(base["hold"]),
                   dynamic_exit=bool(newtr[ix].get("dynamic_exit",False)),
                   dynamic_exit_reason=newtr[ix].get("dynamic_exit_reason"),
                   exit_reason=newtr[ix].get("exit_reason",newtr[ix].get("reason")),
                   **row)
     enriched["base_trade_id"]="%s|%s|%s|%s|%s"%(cell["id"],day,row["sig"],row["entry"],row["side"])
     enriched["gross_delta_vs_base"]=round(float(row["gross"])-float(base["gross"]),3)
     trade_ledger.append(enriched)
  out.append(summarize(cell,v,per_day,rows_by_day,base_rows))
 return baseline,out

def validate_grid(g,engine,grid_path):
 if sha(grid_path)!=EXPECTED_GRID_SHA256: raise RuntimeError("R5 predeclared grid hash mismatch")
 if g.get("grid_id")!="AUG_EXIT_MANAGEMENT_OHLC_PROXY_R1": raise RuntimeError("wrong grid id")
 if g.get("engine_sha256")!=SG.sha256(engine): raise RuntimeError("frozen engine hash mismatch")
 if len(g["cells"])!=2 or len(g["variants"])!=21 or g["max_total_variants"]<42: raise RuntimeError("grid count/cap")
 src=os.path.join(os.path.dirname(engine),"..","kit","cross_audit_cells.json")
 if SG.sha256(src)!=g["source_r3_grid_sha256"]: raise RuntimeError("R3 grid changed")
 with open(src,encoding="utf-8") as f: source={x["id"]:x for x in json.load(f)["cells"]}
 for c in g["cells"]:
  s=source.get(c["id"])
  if not s or (s["windows"],s["k"],s["th"],s["side"])!=(c["windows"],c["k"],c["th"],"both"):
   raise RuntimeError("cell mismatch "+c["id"])
 return True

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--engine",required=True); ap.add_argument("--manifest",required=True)
 ap.add_argument("--grid",default=DEFAULT_GRID); ap.add_argument("--out",required=True); ap.add_argument("--summary",required=True)
 a=ap.parse_args()
 cfg=SG.load_config(); A=SG.load_engine(a.engine,cfg); SG.assert_constants(A,cfg)
 with open(a.grid,encoding="utf-8") as f: g=json.load(f)
 validate_grid(g,a.engine,a.grid)
 days_map=RS.discover(None,a.manifest); days=list(days_map)
 if days!=EXPECTED_DAYS: raise RuntimeError("R5 requires exactly 31 Aug teacher days")
 for day in days:
  if not day.startswith(AUG_PREFIX) or SG.assert_day(day,None,cfg,allow_out_of_range=False)["cls"]!="teacher":
   raise RuntimeError("R5 refuses non-Aug teacher day "+day)
 panels={d:P.load_day(folder) for d,folder in days_map.items()}
 base_out={}; var_out={}; checks={}
 for i,cell in enumerate(g["cells"],1):
  base,rows=run_cell(A,panels,days,cfg,cell,g["variants"],cfg["frozen"]["LO"],cfg["frozen"]["N"])
  anchor=g["baseline_anchors"][cell["id"]]
  diffs={k:(base.get(k),v) for k,v in anchor.items() if base.get(k)!=v}
  if diffs: raise RuntimeError("R5 baseline anchor mismatch "+cell["id"]+" "+repr(diffs))
  checks[cell["id"]]=dict(matched=True,fields_checked=sorted(anchor)); base_out[cell["id"]]=base
  for x in rows: var_out[x["cell"]+"__"+x["variant"]]=x
  print("CELL",i,"/2",cell["id"],"baseline",base["gross_total"],"21 variants done",flush=True)
 SG.assert_constants(A,cfg)
 labels=[
  "DESCRIPTIVE R5 OHLC proxy on SPENT Aug-2026 teacher; not evidence or certification",
  "TH5/TH7 signals recomputed on Aug; this is not the original Dec fixed 76-trade cohort",
  "1m OHLC only, no aggTrades; active stop checked before target; new BE/trailing stop activates next bar",
  "Partial target touch assumes fill at exact target; optimistic queue/limit fill, and stop wins if both touch in same candle",
  "Fixed entries; early exits do not create replacement entries",
  "Gross is zero-commission; Net13/Net50 are 2.6/10 bps round-trip fee sensitivities; no spread/slippage/funding/impact",
  "All baseline aggregates must match R3 anchors; frozen engine hash/constants checked before and after"
 ]
 out=dict(status="DESCRIPTIVE_OHLC_PROXY_SPENT_AUG_NOT_EVIDENCE",labels=labels,
  grid_id=g["grid_id"],grid_sha256=sha(a.grid),source_r3_run=g["source_r3_run"],
  source_r3_grid_sha256=g["source_r3_grid_sha256"],engine_sha256=SG.sha256(a.engine),
  config_sha256=SG.sha256(SG.CFG_PATH),days=days,cells=base_out,baseline_anchor_check=checks,
  variants=var_out,methodology=g["methodology"])
 for p in [a.out,a.summary]:
  os.makedirs(os.path.dirname(p),exist_ok=True)
  with open(p,"w",encoding="utf-8") as f: json.dump(RS._py(out),f,indent=1,sort_keys=True)
 print("R5 COMPLETE",len(base_out),"cells",len(var_out),"variants; 2/2 anchors matched; output bytes",os.path.getsize(a.summary),flush=True)

if __name__=="__main__": main()
