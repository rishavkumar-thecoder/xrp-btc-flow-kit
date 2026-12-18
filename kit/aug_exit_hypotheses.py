# -*- coding: utf-8 -*-
"""R4: fixed-entry, causal 1m-OHLC proxy for fee/trailing exit hypotheses.

SPENT August teacher ONLY. This is NOT the December aggTrades replay and does not
infer intrabar high/low order. Frozen engine and canonical data are read-only.
"""
import os, json, argparse, math, hashlib
import numpy as np
import seal_guard as SG
import panel as P
import run_study as RS

AUG_PREFIX = "2026-08-"
FEE13, FEE50 = 2.6, 10.0
DEFAULT_GRID = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aug_exit_hypotheses.json")
EXPECTED_DAYS = ["2026-08-%02d" % d for d in range(1, 32)]
EXPECTED_GRID_SHA256 = "5cce9c4aed64087118fcc8ee318274939067a52071f38b2a39a98848b6769c54"


def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()


def true_range_and_atr20(d):
    H,L,C=d["H"],d["L"],d["C"]
    n=len(C)
    tr=np.zeros(n,dtype=np.float64)
    tr[0]=H[0]-L[0]
    for j in range(1,n):
        tr[j]=max(H[j]-L[j],abs(H[j]-C[j-1]),abs(L[j]-C[j-1]))
    # atr_dist[m] uses only the 20 completed bars before minute m.
    atr_dist=np.full(n,45.0,dtype=np.float64)
    for m in range(1,n):
        left=max(0,m-20)
        atr=float(np.mean(tr[left:m]))
        ref=float(C[m-1])
        atr_dist[m]=atr/ref*10000.0 if ref>0 else 45.0
    return tr,atr_dist


def tighten_stop(current,candidate,side):
    return max(current,candidate) if side==1 else min(current,candidate)


def _crossed_stop(side,op,hi,lo,stop):
    return (lo<=stop) if side==1 else (hi>=stop)


def _stop_fill(side,op,stop):
    # Gap-through fills at the adverse open; otherwise at the stop level.
    return min(op,stop) if side==1 else max(op,stop)


def simulate_trade_ohlc(d,base,variant,stop_pct,atr_dist):
    """Causal candle proxy. Stop in force is checked before current-bar peak update.
    New stops ratchet at bar close and become active next bar. Fixed baseline entry/exit.
    """
    side=int(base["side"]); ep=float(base["ep"])
    entry=int(base["entry"]); end=int(base["exit"])
    O,H,L,C=d["O"],d["H"],d["L"],d["C"]
    hard=ep*(1.0-stop_pct) if side==1 else ep*(1.0+stop_pct)
    active=hard; dynamic_active=False
    peak_mfe=0.0; highwater=ep; lowwater=ep; last_peak=entry
    final_px=float(base["xp"]); final_exit=end; reason=str(base["reason"])
    fam=variant["family"]

    for m in range(entry,end+1):
        # Stall rule evaluates only completed prior candles, at the next minute open.
        if fam=="stall_retrace" and m>entry and peak_mfe>=float(variant["activation"]):
            stale=m-last_peak
            prev=m-1; prev2=m-2
            threshold=max(15.0,float(variant["giveback"])*peak_mfe)
            confirmed=(stale>=int(variant["stale"]) and prev2>=entry)
            if confirmed:
                for q in (prev,prev2):
                    close_fav=side*(float(C[q])/ep-1.0)*10000.0
                    pullback=peak_mfe-close_fav
                    if close_fav<10.0 or pullback<threshold:
                        confirmed=False
                        break
            if confirmed:
                op=float(O[m])
                if _crossed_stop(side,op,op,op,active):
                    final_px=_stop_fill(side,op,active)
                    reason="dynamic_stop" if dynamic_active else "stop"
                else:
                    final_px=op
                    reason="stall_exit"
                final_exit=m
                break

        # A baseline signal exit is filled at this minute's open. The frozen engine
        # already checked the stop on the preceding signal bar, not after this open.
        if m==end and base["reason"]=="signal":
            final_px=float(base["xp"]); final_exit=end; reason="signal"
            break

        # Stop active before this candle is checked before updating the favourable extreme.
        if _crossed_stop(side,float(O[m]),float(H[m]),float(L[m]),active):
            final_px=_stop_fill(side,float(O[m]),active)
            final_exit=m
            reason="dynamic_stop" if dynamic_active else "stop"
            break

        # Original stop/end boundary is the maximum hold. If it was not crossed,
        # preserve the frozen engine's exact exit price and reason.
        if m==end:
            final_px=float(base["xp"]); final_exit=end; reason=str(base["reason"])
            break

        # Completed candle m: update MFE / high-water / low-water only now.
        fav_px=float(H[m]) if side==1 else float(L[m])
        fav=side*(fav_px/ep-1.0)*10000.0
        if fav>peak_mfe+1e-10:
            peak_mfe=fav
            if side==1: highwater=max(highwater,fav_px)
            else: lowwater=min(lowwater,fav_px)
            last_peak=m

        candidate=None
        if fam=="fee_step":
            step=float(variant["step"])
            rungs=int(math.floor(max(0.0,peak_mfe)/step+1e-10))
            if rungs>=1:
                lock=(rungs-1)*step
                candidate=ep*(1.0+side*lock/10000.0)
        elif fam=="s_curve":
            if peak_mfe>=float(variant["activation"]):
                lock=max(float(variant["min_lock"]),
                         peak_mfe-max(float(variant["min_pullback"]),
                                      float(variant["giveback"])*peak_mfe))
                candidate=ep*(1.0+side*lock/10000.0)
        elif fam=="atr_chandelier":
            if peak_mfe>=float(variant["activation"]) and m+1<len(C):
                dist=float(np.clip(float(variant["multiplier"])*float(atr_dist[m+1]),
                                   float(variant["min_distance"]),float(variant["max_distance"])))
                candidate=(highwater*(1.0-dist/10000.0) if side==1
                           else lowwater*(1.0+dist/10000.0))
        elif fam=="stall_retrace":
            candidate=None
        else:
            raise ValueError("unknown exit family: "+str(fam))

        if candidate is not None:
            new_stop=tighten_stop(active,float(candidate),side)
            if abs(new_stop-active)>1e-12:
                active=new_stop
                dynamic_active=(active>hard+1e-12 if side==1 else active<hard-1e-12)

    gross=round(side*(final_px-ep)/ep*10000.0,3)
    out=dict(base)
    out.update(exit=final_exit,xp=float(final_px),gross=gross,
               hold=final_exit-entry,reason=reason,
               dynamic_exit=reason in ("dynamic_stop","stall_exit"),
               dynamic_stop=reason=="dynamic_stop",stall_exit=reason=="stall_exit",
               hard_stop=reason=="stop")
    return out


def _daily_dd(values):
    peak=0.0; cur=0.0; worst=0.0
    for x in values:
        cur+=float(x); peak=max(peak,cur); worst=max(worst,peak-cur)
    return round(worst,2)


def summarize_variant(cell,variant,per_day,rows_by_day,baseline_rows):
    days=list(per_day)
    agg=RS.aggregate(per_day,days,rows_by_day,{"min_green_frac_net50":0.60,
       "worst_day_net13_floor":-150.0,"max_cum_drawdown_bps":300.0,
       "max_top_day_share":0.40,"max_top_trade_share":0.50,"min_trades_per_day":1.0})
    flat=[t for d in days for t in rows_by_day[d]]
    baseflat=[t for d in days for t in baseline_rows[d]]
    gross_by_day=[per_day[d]["gross"] for d in days]
    net0_total=round(sum(gross_by_day),2)
    net0_dd=_daily_dd(gross_by_day)
    net50_dd=_daily_dd([per_day[d]["net50"] for d in days])
    n=len(flat)
    reasons={k:sum(1 for t in flat if t["reason"]==k) for k in ("stop","dynamic_stop","stall_exit","signal","end")}
    deltas=[float(x["gross"])-float(y["gross"]) for x,y in zip(flat,baseflat)]
    if len(flat)!=len(baseflat):
        raise RuntimeError("fixed-entry cohort changed trade count for %s/%s"%(cell["id"],variant["id"]))
    gross=round(sum(float(t["gross"]) for t in flat),2)
    result=dict(
      cell=cell["id"],rank=cell["rank"],windows=cell["windows"],k=cell["k"],theta_pp=round(cell["th"]*100,4),
      variant=variant["id"],family=variant["family"],
      trades=n,gross_total=gross,zero_fee_pnl_bps=gross,
      max_trade_gross=round(max((float(t["gross"]) for t in flat),default=0.0),3),
      min_trade_gross=round(min((float(t["gross"]) for t in flat),default=0.0),3),
      top3_trade_gross=round(sum(sorted((float(t["gross"]) for t in flat),reverse=True)[:3]),3),
      net13_total=round(gross-FEE13*n,2),net50_total=round(gross-FEE50*n,2),
      wins=sum(1 for t in flat if t["gross"]>0),losses=sum(1 for t in flat if t["gross"]<0),
      win_rate_gross=round(sum(1 for t in flat if t["gross"]>0)/n,4) if n else None,
      long_trades=sum(1 for t in flat if t["side"]=="LONG"),short_trades=sum(1 for t in flat if t["side"]=="SHORT"),
      days_gross_positive=sum(1 for d in days if per_day[d]["gross"]>0),
      days_net13_positive=agg["days_net13_positive"],days_net50_positive=agg["days_net50_positive"],
      worst_day_gross=round(min(gross_by_day),2) if gross_by_day else None,
      worst_day_net13=agg["worst_day_net13"],worst_day_net50=agg["worst_day_net50"],
      dd_gross_bps=round(net0_dd,2),
      dd_net13_bps=agg["cumulative_net13_max_drawdown_bps"],
      dd_net50_bps=net50_dd,
      ex_best_day_net13=agg["ex_best_day_net13"],ex_best_trade_net13=agg["ex_best_trade_net13"],
      top_day_share=agg["top_day_share_of_total_gross"],top_trade_share=agg["top_trade_share_of_total_gross"],
      median_hold_minutes=float(np.median([t["hold"] for t in flat])) if n else None,
      hard_stop_exits=reasons["stop"],dynamic_stop_exits=reasons["dynamic_stop"],
      stall_exits=reasons["stall_exit"],signal_exits=reasons["signal"],end_exits=reasons["end"],
      improved_trades=sum(1 for x in deltas if x>0.01),worsened_trades=sum(1 for x in deltas if x<-0.01),
      unchanged_trades=sum(1 for x in deltas if abs(x)<=0.01),
      delta_gross_vs_baseline=round(gross-sum(float(t["gross"]) for t in baseflat),2),
      delta_net13_vs_baseline=round((gross-FEE13*n)-(sum(float(t["gross"]) for t in baseflat)-FEE13*n),2),
      delta_net50_vs_baseline=round((gross-FEE50*n)-(sum(float(t["gross"]) for t in baseflat)-FEE50*n),2),
      close_to_close_timing_alpha_proxy=agg["timing_alpha_total"],
      daily=[dict(day=d,trades=per_day[d]["n"],gross=per_day[d]["gross"],
                  net13=per_day[d]["net13"],net50=per_day[d]["net50"],
                  timing_alpha=per_day[d]["timing_alpha"],
                  wins=per_day[d]["wins"],
                  wins_net13=sum(1 for t in rows_by_day[d] if t["gross"]-FEE13>0),
                  stops=per_day[d]["stops"],
                  dynamic_stops=per_day[d].get("dynamic_stops",0),
                  stall_exits=per_day[d].get("stall_exits",0)) for d in days]
    )
    return result


def run_one_cell(A,panels,days,cfg,cell,variants,lo,n,trade_ledger=None):
    cache={d:{} for d in days}
    baseline_trades={}; baseline_rows={}; baseline_metrics={}
    for day in days:
        d=panels[day]
        jd,ju=RS.joint_masks(A,d,tuple(cell["windows"]),cell["k"],cell["th"],cache[day])
        tr=A.sim(A.fresh(jd),A.fresh(ju),ju,jd,"both",d["O"],d["H"],d["L"],d["C"],lo,n)
        baseline_trades[day]=tr
        baseline_metrics[day]=RS.metrics(tr,d,n)
        baseline_rows[day]=RS.trade_rows(tr,d)
        for row in baseline_rows[day]: row["day"]=day
    base_agg=RS.aggregate(baseline_metrics,days,baseline_rows,cfg["rubric"])
    baseflat=[t for day in days for t in baseline_trades[day]]
    if trade_ledger is not None:
        for day in days:
            for row in baseline_rows[day]:
                rec=dict(config_id=cell["id"]+"__BASE_ENGINE",row_role="r4_baseline",
                         base_cell=cell["id"],exit_family="frozen_engine",exit_variant="BASE_ENGINE",
                         windows="_".join(str(x) for x in cell["windows"]),k=int(cell["k"]),
                         theta=float(cell["th"]),side_mode="both",stop_mode="static_06",
                         buffer_bps=None,**row)
                rec["base_trade_id"]="%s|%s|%s|%s|%s"%(cell["id"],day,row["sig"],row["entry"],row["side"])
                trade_ledger.append(rec)
    atr_by_day={day:true_range_and_atr20(panels[day])[1] for day in days}
    baseline=dict(cell=cell["id"],rank=cell["rank"],trades=base_agg["trades"],
       gross_total=base_agg["gross_total"],zero_fee_pnl_bps=base_agg["gross_total"],
       net13_total=base_agg["net13_total"],net50_total=base_agg["net50_total"],
       timing_alpha_total=base_agg["timing_alpha_total"],
       worst_day_net13=base_agg["worst_day_net13"],worst_day_net50=base_agg["worst_day_net50"],
       stops_total=base_agg["stops_total"],days_net13_positive=base_agg["days_net13_positive"],
       days_net50_positive=base_agg["days_net50_positive"],
       ex_best_day_net13=base_agg["ex_best_day_net13"],ex_best_trade_net13=base_agg["ex_best_trade_net13"],
       cumulative_net13_max_drawdown_bps=base_agg["cumulative_net13_max_drawdown_bps"],
       win_rate_net13=base_agg["win_rate_net13"])
    out=[]
    for v in variants:
        per_day={}; rows_by_day={}
        for day in days:
            d=panels[day]
            atr_dist=atr_by_day[day]
            newtr=[simulate_trade_ohlc(d,t,v,A.STOP,atr_dist) for t in baseline_trades[day]]
            m=RS.metrics(newtr,d,n)
            m["stops"]=sum(1 for t in newtr if t["reason"] in ("stop","dynamic_stop"))
            m["dynamic_stops"]=sum(1 for t in newtr if t["reason"]=="dynamic_stop")
            m["stall_exits"]=sum(1 for t in newtr if t["reason"]=="stall_exit")
            per_day[day]=m
            rows=RS.trade_rows(newtr,d)
            for row in rows: row["day"]=day
            rows_by_day[day]=rows
            if trade_ledger is not None:
                config_id=cell["id"]+"__"+v["id"]
                for ix,row in enumerate(rows):
                    base=baseline_trades[day][ix]
                    enriched=dict(config_id=config_id,row_role="r4",base_cell=cell["id"],
                                  exit_family=v["family"],exit_variant=v["id"],
                                  windows="_".join(str(x) for x in cell["windows"]),
                                  k=int(cell["k"]),theta=float(cell["th"]),side_mode="both",
                                  stop_mode="static_06",buffer_bps=None,
                                  baseline_gross=float(base["gross"]),
                                  baseline_reason=base["reason"],baseline_exit=int(base["exit"]),
                                  baseline_hold=int(base["hold"]),
                                  dynamic_exit=bool(newtr[ix].get("dynamic_exit",False)),
                                  dynamic_stop=bool(newtr[ix].get("dynamic_stop",False)),
                                  stall_exit=bool(newtr[ix].get("stall_exit",False)),
                                  **row)
                    enriched["base_trade_id"]="%s|%s|%s|%s|%s"%(cell["id"],day,row["sig"],row["entry"],row["side"])
                    enriched["gross_delta_vs_base"]=round(float(row["gross"])-float(base["gross"]),3)
                    trade_ledger.append(enriched)
        out.append(summarize_variant(cell,v,per_day,rows_by_day,baseline_rows))
    return baseline,out


def validate_grid(grid,cfg,engine_path,grid_path):
    if sha(grid_path)!=EXPECTED_GRID_SHA256:
        raise RuntimeError("predeclared R4 grid hash mismatch")
    if grid.get("grid_id")!="AUG_EXIT_OHLC_PROXY_R1":
        raise RuntimeError("wrong grid id")
    if grid.get("engine_sha256")!=SG.sha256(engine_path):
        raise RuntimeError("frozen engine hash differs from predeclared grid")
    if grid.get("max_total_variants",0)<len(grid["cells"])*len(grid["variants"]):
        raise RuntimeError("variant cap exceeded")
    if len(grid["cells"])!=20 or len(grid["variants"])!=11:
        raise RuntimeError("unexpected cell/variant count")
    if len({c["id"] for c in grid["cells"]})!=20:
        raise RuntimeError("duplicate cells")
    if len({v["id"] for v in grid["variants"]})!=11:
        raise RuntimeError("duplicate variants")
    source_grid_path=os.path.join(os.path.dirname(engine_path),"..","kit","cross_audit_cells.json")
    if grid["source_r3_grid_sha256"]!=SG.sha256(source_grid_path):
        raise RuntimeError("R3 source grid changed after pre-declaration")
    with open(source_grid_path,encoding="utf-8") as f:
        source_cells={c["id"]:c for c in json.load(f)["cells"]}
    for c in grid["cells"]:
        src=source_cells.get(c["id"])
        if not src or (src["windows"],src["k"],src["th"],src["side"])!=(c["windows"],c["k"],c["th"],"both"):
            raise RuntimeError("R4 cell does not match frozen R3 grid: "+c["id"])
    for c in grid["cells"]:
        if c["side"]!="both" or c["windows"]!=sorted(c["windows"]):
            raise RuntimeError("invalid cell "+c["id"])
        if c["id"] not in grid["baseline_anchors"]:
            raise RuntimeError("missing R3 anchor "+c["id"])
    return True


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--engine",required=True)
    ap.add_argument("--manifest",required=True)
    ap.add_argument("--grid",default=DEFAULT_GRID)
    ap.add_argument("--out",required=True)
    ap.add_argument("--summary",required=True)
    a=ap.parse_args()
    cfg=SG.load_config()
    A=SG.load_engine(a.engine,cfg)
    SG.assert_constants(A,cfg)
    with open(a.grid,encoding="utf-8") as f:
        grid=json.load(f)
    validate_grid(grid,cfg,a.engine,a.grid)
    days_map=RS.discover(None,a.manifest)
    days=list(days_map)
    if days!=EXPECTED_DAYS:
        raise RuntimeError("August corpus must be exactly 31 complete days; got %s"%(days,))
    for day in days:
        if not day.startswith(AUG_PREFIX):
            raise RuntimeError("R4 refuses non-Aug day: "+day)
        meta=SG.assert_day(day,None,cfg,allow_out_of_range=False)
        if meta["cls"]!="teacher":
            raise RuntimeError("R4 refuses non-teacher day: "+day)
    panels={day:P.load_day(folder) for day,folder in days_map.items()}
    print("R4 ACCEPTED 31 Aug-2026 teacher days; SPENT; BN4 1m OHLC; 20 cells × 11 variants.",flush=True)

    baseline_out={}; variants_out={}; anchor_check={}
    for i,cell in enumerate(grid["cells"],1):
        base,variants=run_one_cell(A,panels,days,cfg,cell,grid["variants"],cfg["frozen"]["LO"],cfg["frozen"]["N"])
        anchor=grid["baseline_anchors"][cell["id"]]
        diffs={k:(base.get(k),v) for k,v in anchor.items() if base.get(k)!=v}
        if diffs:
            raise RuntimeError("BASELINE ANCHOR MISMATCH %s: %r (FAIL CLOSED)"%(cell["id"],diffs))
        anchor_check[cell["id"]]=dict(matched=True,fields_checked=sorted(anchor))
        baseline_out[cell["id"]]=base
        for row in variants:
            variants_out[row["cell"]+"__"+row["variant"]]=row
        print("CELL %02d/20 %s baseline=%+0.2f; 11 exit variants complete"%(i,cell["id"],base["gross_total"]),flush=True)

    SG.assert_constants(A,cfg)
    labels=[
      "DESCRIPTIVE R4 OHLC proxy on SPENT Aug-2026 teacher month; NOT evidence, NOT certification",
      "20 cells were selected from the Dec01-12 zero-commission gross top-20 leaderboard before this run; selection is retrospective",
      "August source is Binance-only 4-feed 1m kline data; it has no aggTrades/tick tape",
      "Fixed-entry paired replay: original frozen entries and original opposite-signal/day-end max exit retained; no replacement entries after early exit",
      "OHLC ordering is conservative and causal: active stop checked before peak update; newly ratcheted stop activates next bar; no intrabar high/low ordering inferred",
      "Zero-fee scenario = gross P&L; Net13=2.6 bps/RT and Net50=10 bps/RT are cost sensitivities; spread/slippage/funding/queue/impact omitted",
      "Prior December stall_retrace implementation hard-coded stale_minutes>=8; ASRUN8 controls reproduce it; corrected variants use intended 15m/20m gates",
      "All 20 baseline aggregates must exactly reproduce R3 anchors; frozen engine SHA/constants checked before and after; no orders or API keys"
    ]
    out=dict(status="DESCRIPTIVE_OHLC_PROXY_SPENT_AUG_NOT_EVIDENCE",labels=labels,
      grid_id=grid["grid_id"],grid_sha256=SG.sha256(a.grid),source_r3_grid_sha256=grid["source_r3_grid_sha256"],
      source_r3_run=grid["source_r3_run"],engine_sha256=SG.sha256(a.engine),
      config_sha256=SG.sha256(SG.CFG_PATH),days=days,cells=baseline_out,
      baseline_anchor_check=anchor_check,variants=variants_out,
      methodology=grid["methodology"],stall_bug_note=grid["stall_bug_note"])
    os.makedirs(os.path.dirname(a.out),exist_ok=True); os.makedirs(os.path.dirname(a.summary),exist_ok=True)
    with open(a.out,"w",encoding="utf-8") as f: json.dump(RS._py(out),f,indent=1,sort_keys=True)
    # The summary is intentionally identical to the compact result; no tick/trade rows are emitted.
    with open(a.summary,"w",encoding="utf-8") as f: json.dump(RS._py(out),f,indent=1,sort_keys=True)
    print("WROTE R4 results %d bytes; summary %d bytes; 20/20 baseline anchors matched; NOTHING PROMOTED."%
          (os.path.getsize(a.out),os.path.getsize(a.summary)),flush=True)


if __name__=="__main__":
    main()
