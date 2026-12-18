# -*- coding: utf-8 -*-
"""BIG_EXTRA_R1 C4 overlay. Binance-only Jan-Aug 2026; paired with exact original artifacts."""
import os, sys, json, csv, argparse
import numpy as np
import seal_guard as SG
import panel as P
import run_study as RS
import refine_tighten_study as RT
import cross_audit_study as CA
import aug_exit_hypotheses as R4
import aug_exit_management as R5
import big_extra_study as BE
import big_extra_pool as BPX

HERE = os.path.dirname(os.path.abspath(__file__))
MONTHS = tuple("2026-%02d" % m for m in range(1, 9))
ORIGINAL_RUN_IDS = [50177411008, 50177446484, 50177484194, 50177518536,
                    50177553360, 50177588306, 50177622970, 50177191931]
C4_Q = 0.25
C4_MIN_PRIOR_ACTIVE_DAYS = 4
FEE13 = 2.6

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def assert_source_locks(grid, engine, grid_path, fixtures, none_grid, r4_grid, r5_grid):
    if SG.sha256(engine) != grid["engine_sha256"]:
        raise RuntimeError("FROZEN ENGINE HASH MISMATCH")
    if not grid.get("monthly_grid_sha256"):
        raise RuntimeError("MISSING SEALED BIG_EXTRA_R1 MONTHLY GRID HASH")
    if SG.sha256(fixtures) != grid["fixtures_sha256"]:
        raise RuntimeError("AUGUST FIXTURE HASH MISMATCH")
    for p, key in ((none_grid, "cross_audit_cells"), (r4_grid, "r4_grid"), (r5_grid, "r5_grid")):
        if SG.sha256(p) != grid["source_shas"][key]:
            raise RuntimeError("REGISTERED GRID HASH MISMATCH: " + key)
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
            raise RuntimeError("REGISTERED SOURCE HASH MISMATCH: " + rel)
    for rel, key in (
        ("big_extra_study.py", "big_extra_study"),
        ("big_extra_pool.py", "big_extra_pool"),
        ("test_big_extra.py", "test_big_extra"),
        ("big_sample_study.py", "big_sample_study"),
        ("big_sample_pool.py", "big_sample_pool"),
    ):
        if SG.sha256(os.path.join(HERE, rel)) != grid["code_shas"][key]:
            raise RuntimeError("REGISTERED BIG_EXTRA CODE HASH MISMATCH: " + rel)
    for rel, key in (
        ("../.github/workflows/big_extra.yml", "big_extra_workflow"),
        ("../.github/workflows/big_extra_pool.yml", "big_extra_pool_workflow"),
    ):
        if SG.sha256(os.path.normpath(os.path.join(HERE, rel))) != grid["code_shas"][key]:
            raise RuntimeError("REGISTERED WORKFLOW HASH MISMATCH: " + rel)

def c4_scalar(rate_row, side):
    """December C4 bottleneck ratio; lack of same-direction 5m support is C4=0."""
    support = np.asarray(rate_row, dtype=float) * float(side)
    if not np.all(np.isfinite(support)):
        raise RuntimeError("C4 encountered a non-finite 5m feed support")
    if float(np.min(support)) <= 0.0:
        return 0.0
    mean_support = float(np.mean(support))
    if mean_support <= 0.0:
        return 0.0
    value = float(np.min(support) / mean_support)
    if value < -1e-12 or value > 1.0 + 1e-10:
        raise RuntimeError("C4 outside [0,1]: %.16g" % value)
    return min(1.0, max(0.0, value))

def prior_c4_threshold(prior_active_day_medians):
    if len(prior_active_day_medians) < C4_MIN_PRIOR_ACTIVE_DAYS:
        return None
    return float(np.quantile(np.asarray(prior_active_day_medians, dtype=float), C4_Q))

def apply_c4_day_gate(raw_dn, raw_up, rate5, prior_active_day_medians):
    """Threshold is frozen for the whole UTC day; today's median is appended afterwards."""
    raw_dn = np.asarray(raw_dn, dtype=bool)
    raw_up = np.asarray(raw_up, dtype=bool)
    if raw_dn.shape != raw_up.shape or raw_dn.ndim != 1:
        raise ValueError("C4 entry masks must be same-length vectors")
    if np.any(raw_dn & raw_up):
        raise RuntimeError("Timestamp cannot be fresh long and short simultaneously")
    if rate5.shape != (len(raw_dn), 4):
        raise ValueError("C4 needs an N x 4 5m-rate panel")
    threshold = prior_c4_threshold(prior_active_day_medians)
    entry_dn = np.zeros_like(raw_dn)
    entry_up = np.zeros_like(raw_up)
    indices = np.flatnonzero(raw_dn | raw_up)
    values = []
    accepted = 0
    for idx in indices:
        side = -1 if raw_dn[idx] else 1
        value = c4_scalar(rate5[idx], side)
        values.append(value)
        if threshold is None or (value > 0.0 and value >= threshold):
            if side == -1:
                entry_dn[idx] = True
            else:
                entry_up[idx] = True
            accepted += 1
    median = float(np.median(values)) if values else None
    prior_count = len(prior_active_day_medians)
    if values:
        prior_active_day_medians.append(median)
    return dict(entry_dn=entry_dn, entry_up=entry_up,
                signal_count=len(indices), accepted_count=accepted,
                rejected_count=len(indices)-accepted, c4_median=median,
                prior_q25=threshold, prior_active_days=prior_count,
                warmup=threshold is None)

def test_c4_primitives():
    assert abs(c4_scalar([0.3,0.3,0.3,0.3], 1)-1.0) < 1e-12
    assert abs(c4_scalar([0.1,0.3,0.3,0.3], 1)-0.4) < 1e-12
    assert abs(c4_scalar([-0.1,-0.3,-0.3,-0.3], -1)-0.4) < 1e-12
    assert c4_scalar([-0.1,0.3,0.3,0.3], 1) == 0.0
    hist = [0.1,0.2,0.3]
    dn = np.zeros(4,dtype=bool); up = np.zeros(4,dtype=bool); up[1] = True
    rates = np.full((4,4),0.4)
    first = apply_c4_day_gate(dn,up,rates,hist)
    assert first["warmup"] and first["accepted_count"] == 1 and len(hist) == 4
    prior = [0.6,0.7,0.8,0.9]
    dn[:] = False; up[:] = False; up[2] = True
    rates[:] = [0.01,0.4,0.4,0.4]
    second = apply_c4_day_gate(dn,up,rates,prior)
    assert second["prior_q25"] == float(np.quantile([0.6,0.7,0.8,0.9],0.25))
    assert second["rejected_count"] == 1 and second["accepted_count"] == 0
    empty_history = [0.2,0.3,0.4,0.5]
    empty = apply_c4_day_gate(np.zeros(4,bool),np.zeros(4,bool),rates,empty_history)
    assert empty["signal_count"] == 0 and len(empty_history) == 4
    same_day_history = [0.1,0.2,0.3,0.4]
    dn[:] = False; up[:] = False; up[[0,1]] = True; rates[:] = 0.5
    same = apply_c4_day_gate(dn,up,rates,same_day_history)
    assert same["accepted_count"] == 2 and len(same_day_history) == 5
    print("C4_PRIMITIVE_TESTS PASS", flush=True)

def build_cell_specs(none_grid, extra_grid, r4_grid, r5_grid):
    source = {c["id"]: c for c in none_grid["cells"]}
    specs = {}
    def add(cell):
        cid = cell["id"]
        if cell.get("side","both") != "both":
            raise RuntimeError("C4 overlay expects both-side base cell: " + cid)
        item = dict(id=cid, windows=list(cell["windows"]), k=int(cell["k"]), th=float(cell["th"]))
        old = specs.get(cid)
        if old and (old["windows"],old["k"],old["th"]) != (item["windows"],item["k"],item["th"]):
            raise RuntimeError("Conflicting signal parameters for " + cid)
        specs[cid] = item
    for cid in extra_grid["audit_axis"]["cells"] + extra_grid["tighten"]["cells"]:
        if cid not in source:
            raise RuntimeError("Missing base cell " + cid)
        add(source[cid])
    for cell in r4_grid["cells"] + r5_grid["cells"]:
        add(cell)
    if len(specs) != 27:
        raise RuntimeError("Expected 27 unique base signal cells; got %d" % len(specs))
    return specs

def build_c4_gate_cache(A, panels, days, cell_specs):
    histories = {cid: [] for cid in cell_specs}
    gates, log = {}, []
    mask_caches = {day:{} for day in days}
    for day in days:
        d = panels[day]
        gates[day] = {}
        rate_by_k = {}
        for cid, cell in cell_specs.items():
            jd, ju = RS.joint_masks(A,d,tuple(cell["windows"]),cell["k"],cell["th"],mask_caches[day])
            if cell["k"] not in rate_by_k:
                rate_by_k[cell["k"]] = A.lagdiff(A.ratio(d["cb"],d["cs"],5),cell["k"])
            gate = apply_c4_day_gate(A.fresh(jd),A.fresh(ju),rate_by_k[cell["k"]],histories[cid])
            gates[day][cid] = dict(
                entry_dn=gate["entry_dn"], entry_up=gate["entry_up"],
                exit_dn_on=ju, exit_up_on=jd,
                prior_q25=gate["prior_q25"], prior_active_days=gate["prior_active_days"],
                signal_count=gate["signal_count"], accepted_count=gate["accepted_count"],
                rejected_count=gate["rejected_count"], c4_median=gate["c4_median"],
                warmup=gate["warmup"], fast_window=5, k=cell["k"])
            log.append(dict(
                date=day,cell=cid,c4_window=5,k=cell["k"],theta=cell["th"],
                fresh_signals=gate["signal_count"],accepted=gate["accepted_count"],
                rejected=gate["rejected_count"],c4_median=gate["c4_median"],
                prior_daily_c4_q25=gate["prior_q25"],
                prior_active_days=gate["prior_active_days"],warmup=gate["warmup"]))
        print("C4_HISTORY",day,"base_cells",len(cell_specs),flush=True)
    return gates,log,histories

def run_axis_and_tighten_c4(A,panels,days,cfg,none_grid,extra_grid,gates,lo,n):
    rows = {}
    source = {c["id"]:c for c in none_grid["cells"]}
    for cid in extra_grid["audit_axis"]["cells"]:
        c = source[cid]
        variants = [("STOP_"+sm,"both",sm) for sm in extra_grid["audit_axis"]["stop_modes"]]
        variants += [("MODE_"+m,m,"static_06") for m in extra_grid["audit_axis"]["side_modes"]]
        per = {v[0]:{} for v in variants}; rbd = {v[0]:{} for v in variants}
        for day in days:
            d = panels[day]; g = gates[day][cid]
            trc = BE.true_range(d,n)
            for vid,side_mode,stop_mode in variants:
                tr = CA.sim_custom(A,g["entry_dn"],g["entry_up"],g["exit_dn_on"],g["exit_up_on"],
                                   d["O"],d["H"],d["L"],d["C"],lo,n,
                                   side_mode=side_mode,stop_mode=stop_mode,tr=trc)
                per[vid][day] = RS.metrics(tr,d,n)
                rr = RS.trade_rows(tr,d)
                for row in rr: row["day"] = day
                rbd[vid][day] = rr
        for vid,side_mode,stop_mode in variants:
            rid = cid+"__"+vid
            role = "baseline_reference" if cid=="S10_K1_TH5" and side_mode=="short_only" else "audit_axis"
            params = dict(cell=cid,windows=c["windows"],k=c["k"],th=c["th"],
                          side_mode=side_mode,stop_mode=stop_mode,buf_bps=None)
            rows[rid] = BE.make_row(rid,params,role,per[vid],rbd[vid],days,cfg)

    tg = extra_grid["tighten"]; wc = tg["warning_cell"]
    for cid in tg["cells"]:
        c = source[cid]
        per = {b:{} for b in (10,15,20)}; rbd = {b:{} for b in (10,15,20)}
        for day in days:
            d = panels[day]; g = gates[day][cid]
            wjd,wju = RS.joint_masks(A,d,tuple(wc["windows"]),wc["k"],wc["th"],{})
            for b in (10,15,20):
                tr = RT.sim_tighten(A,g["entry_dn"],g["entry_up"],g["exit_dn_on"],g["exit_up_on"],
                                    wju,wjd,d["O"],d["H"],d["L"],d["C"],b,lo,n)
                per[b][day] = RS.metrics(tr,d,n)
                rr = RS.trade_rows(tr,d)
                for row in rr: row["day"] = day
                rbd[b][day] = rr
        for b in (10,15,20):
            rid = cid+"__%db"%b
            params = dict(cell=cid,windows=c["windows"],k=c["k"],th=c["th"],side="both",
                          side_mode="both",stop_mode="static_06",buf_bps=b)
            rows[rid] = BE.make_row(rid,params,"tighten",per[b],rbd[b],days,cfg)
    return rows

def run_r4_c4(A,panels,days,cell,variants,gates,lo,n):
    base_trades,base_rows = {},{}
    atr = {day:R4.true_range_and_atr20(panels[day])[1] for day in days}
    for day in days:
        d=panels[day]; g=gates[day][cell["id"]]
        tr=A.sim(g["entry_dn"],g["entry_up"],g["exit_dn_on"],g["exit_up_on"],
                 "both",d["O"],d["H"],d["L"],d["C"],lo,n)
        base_trades[day]=tr
        rr=RS.trade_rows(tr,d)
        for row in rr: row["day"]=day
        base_rows[day]=rr
    out={}
    for v in variants:
        per,rbd={},{}
        for day in days:
            d=panels[day]
            tr=[R4.simulate_trade_ohlc(d,t,v,A.STOP,atr[day]) for t in base_trades[day]]
            m=RS.metrics(tr,d,n)
            m["stops"]=sum(t["reason"] in ("stop","dynamic_stop") for t in tr)
            m["dynamic_stops"]=sum(t["reason"]=="dynamic_stop" for t in tr)
            m["stall_exits"]=sum(t["reason"]=="stall_exit" for t in tr)
            per[day]=m
            rr=RS.trade_rows(tr,d)
            for row in rr: row["day"]=day
            rbd[day]=rr
        x=R4.summarize_variant(cell,v,per,rbd,base_rows)
        rid=cell["id"]+"__"+v["id"]
        out[rid]=BE.pack_exit_variant(rid,x,"r4")
    return out

def run_r5_c4(A,panels,days,cell,variants,gates,lo,n):
    base_trades,base_rows={},{}
    for day in days:
        d=panels[day]; g=gates[day][cell["id"]]
        tr=A.sim(g["entry_dn"],g["entry_up"],g["exit_dn_on"],g["exit_up_on"],
                 "both",d["O"],d["H"],d["L"],d["C"],lo,n)
        base_trades[day]=tr
        rr=RS.trade_rows(tr,d)
        for row in rr: row["day"]=day
        base_rows[day]=rr
    out={}
    for v in variants:
        per,rbd={},{}
        for day in days:
            d=panels[day]
            tr=[R5.simulate_trade_ohlc(d,t,v,A.STOP) for t in base_trades[day]]
            m=RS.metrics(tr,d,n)
            m["stops"]=sum(t["reason"].startswith(("stop","break_even","trailing")) for t in tr)
            m["partial_trades"]=sum(t.get("partial_taken",False) for t in tr)
            per[day]=m
            rr=RS.trade_rows(tr,d)
            for i,row in enumerate(rr):
                row["day"]=day
                row["partial_taken"]=tr[i].get("partial_taken",False)
                row["partial_fraction"]=tr[i].get("partial_fraction",0.0)
            rbd[day]=rr
        x=R5.summarize(cell,v,per,rbd,base_rows)
        rid=cell["id"]+"__"+v["id"]
        out[rid]=BE.pack_exit_variant(rid,x,"r5")
    return out

def validate_original_rows(computed,original,month,fixtures):
    if len(computed)!=306 or len(original.get("rows",{}))!=306:
        raise RuntimeError(month+" expected exactly 306 baseline rows")
    if set(computed)!=set(original["rows"]):
        raise RuntimeError(month+" original row-id universe mismatch")
    for rid in sorted(computed):
        if computed[rid]!=original["rows"][rid]:
            raise RuntimeError(month+" original baseline artifact parity mismatch: "+rid)
    if month=="2026-08":
        for rid,row in computed.items():
            role=row["role"]
            if role in ("audit_axis","baseline_reference"): BE.check_aug_row(rid,row,fixtures,"audit_axis")
            elif role=="tighten": BE.check_aug_row(rid,row,fixtures,"tighten")
            elif role=="r4": BE.check_aug_row(rid,row,fixtures,"r4")
            elif role=="r5": BE.check_aug_row(rid,row,fixtures,"r5")
    return True

def pooled_stats(month_rows,months,ladder):
    daily_by_month={m:month_rows[m]["daily"] for m in months}
    scalar_by_month={m:month_rows[m]["scalars"] for m in months}
    agg_by_month={m:month_rows[m]["agg"] for m in months}
    pooled=BPX.pool_extra_metrics(months,daily_by_month,scalar_by_month,agg_by_month,ladder)
    daily={}
    monthly={}
    for m in months:
        row=month_rows[m]; a=row["agg"]
        monthly[m]=dict(trades=int(a["trades"]),gross=float(a["gross_total"]),
                        net13=float(a["net13_total"]),net50=float(a["net50_total"]),
                        alpha=float(a["timing_alpha_total"]))
        for day,v in row["daily"].items():
            if day in daily: raise RuntimeError("duplicate pooled UTC day "+day)
            daily[day]=v
    days=sorted(daily)
    n13=[float(daily[d][2]) for d in days]
    n50=[float(daily[d][3]) for d in days]
    gross_daily=[float(daily[d][1]) for d in days]
    mnet=[monthly[m]["net13"] for m in months]
    malpha=[monthly[m]["alpha"] for m in months]
    total_gross=float(pooled["gross"])
    top_day=max(gross_daily) if gross_daily else 0.0
    return dict(
        days=len(days),trades=int(pooled["n"]),gross=round(total_gross,2),
        net13=round(float(pooled["net13"]),2),net50=round(float(pooled["net50"]),2),
        timing_alpha=round(float(pooled["alpha"]),2),
        win_rate_net13=pooled.get("wr13"),
        green_days_net13=int(pooled["green13"]),
        red_days_net13=sum(x<0 for x in n13),
        green_months=sum(x>0 for x in mnet),red_months=sum(x<0 for x in mnet),
        alpha_positive_months=sum(x>0 for x in malpha),
        worst_month_net13=min(mnet) if mnet else 0.0,
        worst_day_net13=round(float(pooled["worst13"]),2),
        worst_day_net50=round(min(n50) if n50 else 0.0,2),
        max_drawdown_net13=round(float(pooled["dd13"]),2),
        max_drawdown_net50=RS._dd(n50),
        daily_net13_std=float(np.std(n13)) if n13 else 0.0,
        top_day_share=(round(top_day/total_gross,6) if total_gross>0 else None),
        top_trade_gross=float(pooled["max_trade_gross"]),
        top_trade_share=pooled.get("top1"),
        ex_best_day_net13=float(pooled["exBD13"]),
        ex_best_trade_net13=float(pooled["exBT13"]),
        stops=int(pooled["stops"]),monthly=monthly,days_covered=days,
        screen_agg=BPX.BP.as_screen_agg(pooled))

def make_comparison(rid,base_months,c4_months,months,specs,screen,ladder):
    b=pooled_stats(base_months,months,ladder)
    c=pooled_stats(c4_months,months,ladder)
    params=base_months[months[0]]["params"]
    cell_id=params["cell"]
    return dict(id=rid,role=base_months[months[0]]["role"],base_cell=cell_id,
        c4_window=5,k=specs[cell_id]["k"],baseline=b,c4=c,
        delta=dict(
            net13=round(c["net13"]-b["net13"],2),
            net50=round(c["net50"]-b["net50"],2),
            timing_alpha=round(c["timing_alpha"]-b["timing_alpha"],2),
            trades=c["trades"]-b["trades"],
            green_months=c["green_months"]-b["green_months"],
            alpha_positive_months=c["alpha_positive_months"]-b["alpha_positive_months"],
            max_drawdown_net13=round(c["max_drawdown_net13"]-b["max_drawdown_net13"],2),
            worst_day_net13=round(c["worst_day_net13"]-b["worst_day_net13"],2),
            top_trade_share=(None if c["top_trade_share"] is None or b["top_trade_share"] is None
                             else round(c["top_trade_share"]-b["top_trade_share"],6))),
        baseline_primary_screen=BPX.BP.fee_screen(b["screen_agg"],screen),
        c4_primary_screen=BPX.BP.fee_screen(c["screen_agg"],screen))

def write_summary_csv(path,rows):
    fields=["stability_rank","id","role","base_cell","c4_window","k",
      "baseline_trades","c4_trades","delta_trades","baseline_net13","c4_net13","delta_net13",
      "baseline_net50","c4_net50","delta_net50","baseline_alpha","c4_alpha","delta_alpha",
      "baseline_green_months","c4_green_months","delta_green_months",
      "baseline_alpha_positive_months","c4_alpha_positive_months",
      "baseline_max_dd_net13","c4_max_dd_net13","delta_max_dd_net13",
      "baseline_worst_day","c4_worst_day","baseline_top_trade_share","c4_top_trade_share",
      "baseline_ex_best_day","c4_ex_best_day","baseline_ex_best_trade","c4_ex_best_trade",
      "baseline_screen_pass","c4_screen_pass","baseline_monthly_net13","c4_monthly_net13"]
    ranked=sorted(rows,key=lambda x:(-x["c4"]["green_months"],
        -x["c4"]["alpha_positive_months"],x["c4"]["max_drawdown_net13"],
        x["c4"]["top_trade_share"] if x["c4"]["top_trade_share"] is not None else 1.0,
        -x["c4"]["net13"]))
    os.makedirs(os.path.dirname(os.path.abspath(path)),exist_ok=True)
    with open(path,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for rank,x in enumerate(ranked,1):
            b,c,d=x["baseline"],x["c4"],x["delta"]
            w.writerow(dict(stability_rank=rank,id=x["id"],role=x["role"],base_cell=x["base_cell"],
                c4_window=x["c4_window"],k=x["k"],
                baseline_trades=b["trades"],c4_trades=c["trades"],delta_trades=d["trades"],
                baseline_net13=b["net13"],c4_net13=c["net13"],delta_net13=d["net13"],
                baseline_net50=b["net50"],c4_net50=c["net50"],delta_net50=d["net50"],
                baseline_alpha=b["timing_alpha"],c4_alpha=c["timing_alpha"],delta_alpha=d["timing_alpha"],
                baseline_green_months=b["green_months"],c4_green_months=c["green_months"],
                delta_green_months=d["green_months"],
                baseline_alpha_positive_months=b["alpha_positive_months"],
                c4_alpha_positive_months=c["alpha_positive_months"],
                baseline_max_dd_net13=b["max_drawdown_net13"],c4_max_dd_net13=c["max_drawdown_net13"],
                delta_max_dd_net13=d["max_drawdown_net13"],
                baseline_worst_day=b["worst_day_net13"],c4_worst_day=c["worst_day_net13"],
                baseline_top_trade_share=b["top_trade_share"],c4_top_trade_share=c["top_trade_share"],
                baseline_ex_best_day=b["ex_best_day_net13"],c4_ex_best_day=c["ex_best_day_net13"],
                baseline_ex_best_trade=b["ex_best_trade_net13"],c4_ex_best_trade=c["ex_best_trade_net13"],
                baseline_screen_pass=x["baseline_primary_screen"],c4_screen_pass=x["c4_primary_screen"],
                baseline_monthly_net13=json.dumps({m:v["net13"] for m,v in b["monthly"].items()},separators=(",",":")),
                c4_monthly_net13=json.dumps({m:v["net13"] for m,v in c["monthly"].items()},separators=(",",":"))))
    return ranked

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--engine",required=True)
    ap.add_argument("--manifest-dir",required=True)
    ap.add_argument("--parquet-root",required=True)
    ap.add_argument("--grid",default=os.path.join(HERE,"big_extra_cells.json"))
    ap.add_argument("--fixtures",default=os.path.join(HERE,"big_extra_aug_fixtures.json"))
    ap.add_argument("--none-grid",default=os.path.join(HERE,"cross_audit_cells.json"))
    ap.add_argument("--r4-grid",default=os.path.join(HERE,"aug_exit_hypotheses.json"))
    ap.add_argument("--r5-grid",default=os.path.join(HERE,"aug_exit_management.json"))
    ap.add_argument("--out",required=True);ap.add_argument("--summary-csv",required=True)
    ap.add_argument("--gate-csv",required=True)
    ap.add_argument("--old-details",default="summary/original_monthly_details")
    a=ap.parse_args()
    test_c4_primitives()
    cfg=SG.load_config();A=SG.load_engine(a.engine,cfg);SG.assert_constants(A,cfg)
    grid=load_json(a.grid);fixtures=load_json(a.fixtures)
    ng=load_json(a.none_grid);r4g=load_json(a.r4_grid);r5g=load_json(a.r5_grid)
    assert_source_locks(grid,a.engine,a.grid,a.fixtures,a.none_grid,a.r4_grid,a.r5_grid)
    CA.validate_grid(ng,cfg);R4.validate_grid(r4g,cfg,a.engine,a.r4_grid)
    R5.validate_grid(r5g,a.engine,a.r5_grid)
    if tuple(grid["months"])!=MONTHS: raise RuntimeError("BIG_EXTRA_R1 month order changed")

    import pyarrow.parquet as pq
    all_panels={};month_days={}
    for month in MONTHS:
        spec=grid["corpus"][month]
        parquet=os.path.join(a.parquet_root,spec["hf_prefix"],spec["parquet"])
        if not os.path.isfile(parquet) or os.path.getsize(parquet)!=int(spec["bytes"]):
            raise RuntimeError("BINANCE PARQUET BYTE/FILE GATE FAILED "+month)
        if pq.ParquetFile(parquet).metadata.num_rows!=int(spec["rows"]):
            raise RuntimeError("BINANCE PARQUET ROW GATE FAILED "+month)
        manifest=os.path.join(a.manifest_dir,month+".json")
        dm=RS.discover(None,manifest);days=sorted(dm)
        if len(days)!=int(spec["days"]) or any(not d.startswith(month+"-") for d in days):
            raise RuntimeError("BINANCE MONTH MANIFEST GATE FAILED "+month)
        for day in days:
            BE.assert_month(day,month,cfg)
            p=P.load_day(dm[day])
            if len(p["C"])!=cfg["frozen"]["N"] or p["recon"]>0.011:
                raise RuntimeError("BINANCE DAY PANEL GATE FAILED "+day)
            all_panels[day]=p
        month_days[month]=days
        print("LOADED_BINANCE",month,"days",len(days),flush=True)
    days_all=sorted(all_panels)
    if len(days_all)!=243 or len(set(days_all))!=243:
        raise RuntimeError("Expected 243 unique Jan-Aug dates")

    specs=build_cell_specs(ng,grid,r4g,r5g)
    gates,gate_log,histories=build_c4_gate_cache(A,all_panels,days_all,specs)
    print("C4_GATE_READY",len(specs),"base cells",len(days_all),"days",flush=True)

    token=os.environ.get("GITHUB_TOKEN");repo=os.environ.get("GITHUB_REPOSITORY")
    if not token or not repo: raise RuntimeError("GITHUB_TOKEN/GITHUB_REPOSITORY required")
    original=BPX.pool_details(ORIGINAL_RUN_IDS,token,repo,a.old_details)
    if sorted(original)!=list(MONTHS): raise RuntimeError("Original monthly artifacts incomplete")
    BPX.validate_monthly_signatures(original,grid)

    monthly_out={}
    summaries=[]
    lo=cfg["frozen"]["LO"];n=cfg["frozen"]["N"]
    for month in MONTHS:
        days=month_days[month];panels={d:all_panels[d] for d in days}
        baseline,eq=BE.axis_and_tighten(A,panels,days,cfg,ng,grid,lo,n)
        c4rows=run_axis_and_tighten_c4(A,panels,days,cfg,ng,grid,gates,lo,n)
        if len(baseline)!=44 or len(c4rows)!=44: raise RuntimeError(month+" audit/tighten count mismatch")
        for cell in r4g["cells"]:
            _,variants=R4.run_one_cell(A,panels,days,cfg,cell,r4g["variants"],lo,n)
            for x in variants:
                rid=x["cell"]+"__"+x["variant"];baseline[rid]=BE.pack_exit_variant(rid,x,"r4")
            c4rows.update(run_r4_c4(A,panels,days,cell,r4g["variants"],gates,lo,n))
        for cell in r5g["cells"]:
            _,variants=R5.run_cell(A,panels,days,cfg,cell,r5g["variants"],lo,n)
            for x in variants:
                rid=x["cell"]+"__"+x["variant"];baseline[rid]=BE.pack_exit_variant(rid,x,"r5")
            c4rows.update(run_r5_c4(A,panels,days,cell,r5g["variants"],gates,lo,n))
        if len(baseline)!=306 or len(c4rows)!=306:
            raise RuntimeError(month+" expected 306 baseline+C4 rows")
        validate_original_rows(baseline,original[month],month,fixtures)
        monthly_out[month]=dict(days=days,original_run_id=ORIGINAL_RUN_IDS[MONTHS.index(month)],
            original_baseline_rows_exact=True,baseline_rows=baseline,c4_rows=c4rows)
        print("MONTH_COMPLETE",month,"306 baseline rows match original artifacts; C4 replay complete",flush=True)

    ladder=grid["zero_fee_screen"]["ladder_bps"];screen=grid["primary_fee_screen"]
    ids=sorted(monthly_out[MONTHS[0]]["baseline_rows"])
    for rid in ids:
        bm={m:monthly_out[m]["baseline_rows"][rid] for m in MONTHS}
        cm={m:monthly_out[m]["c4_rows"][rid] for m in MONTHS}
        summaries.append(make_comparison(rid,bm,cm,MONTHS,specs,screen,ladder))
    ranked=write_summary_csv(a.summary_csv,summaries)
    os.makedirs(os.path.dirname(os.path.abspath(a.gate_csv)),exist_ok=True)
    with open(a.gate_csv,"w",newline="",encoding="utf-8") as f:
        fields=["date","cell","c4_window","k","theta","fresh_signals","accepted","rejected",
                "c4_median","prior_daily_c4_q25","prior_active_days","warmup"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(gate_log)

    improved=sum(x["delta"]["net13"]>0 for x in summaries)
    dd_better=sum(x["delta"]["max_drawdown_net13"]<0 for x in summaries)
    months_better=sum(x["delta"]["green_months"]>0 for x in summaries)
    top20=[dict(id=x["id"],role=x["role"],base_cell=x["base_cell"],net13=x["c4"]["net13"],
        green_months=x["c4"]["green_months"],alpha_positive_months=x["c4"]["alpha_positive_months"],
        max_drawdown_net13=x["c4"]["max_drawdown_net13"],top_trade_share=x["c4"]["top_trade_share"],
        delta_net13=x["delta"]["net13"],delta_max_drawdown_net13=x["delta"]["max_drawdown_net13"])
        for x in ranked[:20]]
    out=dict(
        status="EXPLORATORY_SPENT_JAN_AUG_2026_NO_PROMOTION",
        grid_id=grid["grid_id"],months=list(MONTHS),days=days_all,
        data_lineage="Binance Vision 1m klines; buy=taker_buy_quote_volume; sell=quote_volume-taker_buy_quote_volume; four feeds BTC spot/perp and XRP spot/perp only.",
        c4_policy=dict(
            formula="min(side_adjusted_5m_rate[4]) / mean(side_adjusted_5m_rate[4]); C4=0 if any feed does not support the signal direction",
            horizon_minutes=5,k="same K as each base signal cell",
            threshold="25th percentile of daily median C4 from strictly earlier active UTC signal-days",
            warmup="accept all entries until four prior active signal-days are complete",
            history="continuous Jan-Aug per base cell; not reset at month boundaries",
            entry_only=True,
            opposite_signal_exits_unchanged=True,
            stop_and_exit_families_unchanged=True,
            same_day_threshold_frozen_before_any_current_day_decision=True,
            exact_D5_30_reference="5m/K5 C4, identical horizon and K for D5_30_K5_TH10"),
        baseline_reproduction=dict(original_run_ids=dict(zip(MONTHS,ORIGINAL_RUN_IDS)),
            monthly_rows=306,months=8,exact_original_artifact_parity=True,
            sealed_monthly_grid_sha256=grid["monthly_grid_sha256"],
            current_grid_file_sha256=SG.sha256(a.grid),
            august_fixtures_reproduced=True),
        data_gates=dict(days=243,monthly_parquet_bytes={m:grid["corpus"][m]["bytes"] for m in MONTHS},
            monthly_parquet_rows={m:grid["corpus"][m]["rows"] for m in MONTHS},
            feed_scope="Binance four-feed only",bybit_files_read=False,bybit_data_used=False),
        summary=dict(total_configurations=306,net13_improved=improved,
            drawdown_improved=dd_better,green_month_count_improved=months_better,
            baseline_primary_screen_pass=sum(x["baseline_primary_screen"] for x in summaries),
            c4_primary_screen_pass=sum(x["c4_primary_screen"] for x in summaries)),
        top20_stability_first=top20,gate_base_cell_count=len(specs),
        gate_daily_records=len(gate_log),monthly=monthly_out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)),exist_ok=True)
    with open(a.out,"w",encoding="utf-8") as f:
        json.dump(RS._py(out),f,indent=1,sort_keys=True,allow_nan=False)
    print("C4_COMPLETE",len(summaries),"configurations; net13 improved",improved,
          "drawdown improved",dd_better,"green-month count improved",months_better,
          "detail bytes",os.path.getsize(a.out),flush=True)
    print("TOP_STABILITY",json.dumps(top20[:10],separators=(",",":")),flush=True)

if __name__=="__main__":
    main()
