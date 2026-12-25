#!/usr/bin/env python3
"""Frozen confirmatory BTCUSDT test on 2026-07-01 through 2026-11-30.

This is a NEW, untouched period relative to all prior Q-FLOW/H6/H8 runs.
2024 is the only training period. 2025 and 2026-H1 are not used for fitting,
threshold selection or model selection.

Strict point-in-time correction:
- Funding event timestamps are shifted forward one 5m bar before joining.
- Binance daily-metrics create_time (OI/top-trader metrics) are shifted one
  5m bar before joining.
- The same one-bar-lagged construction is applied to 2024 training data so
  feature distributions and model fitting remain consistent.

Frozen comparisons:
A. Q09 rank-2 tensor train (64 parameters) vs additive 4-site logistic and
   continuous 4-channel logistic. Quantile boundaries come only from 2024.
B. Q11 4-qubit exact statevector kernel vs classical RBF SVC, degree-2 SVC
   and logistic regression.
C. Q10 4-spin generative QBM (gamma=0 classical Ising, gamma=0.30 primary,
   gamma=1.0 upper grid point) vs independent and empirical-smoothed models.
D. H6b OI-build + 4h return rules, plus H8 trailing-volume-asymmetry split,
   using frozen rule thresholds from the prior six-coin test.

No result from 2025 or 2026-H1 is used to set the new-period rules.
H8 is named a volume-asymmetry filter, not WKB/Kramers tunneling: this script
does not solve a barrier-action or escape-rate equation.

All data run on GitHub Actions. No raw data are downloaded to the user's PC.
"""
from __future__ import annotations
import concurrent.futures
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

import exp_h4_h5_btc as panel
import qflow_q03_q04_multiyear as q34
import qflow_q09_tensor_train as q09
import qflow_q10_qbm_generative as q10
import qflow_q11_quantum_kernel as q11
from exp_h6b_h8_6coin import compute_potential_asymmetry

SYMBOL="BTCUSDT"
TRAIN_START="2024-01-01"
TRAIN_END="2024-12-31 23:55:00"
OOS_START="2026-07-01"
OOS_END="2026-11-30 23:55:00"
MONTHS=[
    f"{y}-{m:02d}"
    for y in (2024,2025)
    for m in range(1,13)
] + [f"2026-{m:02d}" for m in range(1,12)]
HORIZON_BARS=48
STEP_BARS=48
FLAT_BAND_BPS=5.0
TK10_BPS=10.0
Q09_RANK=2
Q11_C=1.0
Q10_GAMMAS=(0.0,0.30,1.0)
H6_RULES=(
    ("OI10_R100",1.0,100.0),
    ("OI15_R150",1.5,150.0),
)
BOOTSTRAPS=5000
LAG_MINUTES=5

# Keep a concise source-availability audit for the summary.
DATA_AUDIT={}


def load_funding_lagged()->pd.DataFrame:
    parts=[]
    missing=[]
    rows_by_month={}
    for ym in MONTHS:
        url=f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{SYMBOL}/{SYMBOL}-fundingRate-{ym}.zip"
        df=panel.fetch_zip_csv(url)
        if df is None or len(df)==0:
            missing.append(ym)
            continue
        df.columns=["calc_time","funding_interval_hours","last_funding_rate"][:len(df.columns)]
        df["calc_time"]=pd.to_numeric(df["calc_time"],errors="coerce")
        df["last_funding_rate"]=pd.to_numeric(df["last_funding_rate"],errors="coerce")
        p=df[["calc_time","last_funding_rate"]].dropna().copy()
        parts.append(p)
        rows_by_month[ym]=int(len(p))
    if not parts:
        raise RuntimeError("No funding-rate monthly archives were returned")
    fdf=pd.concat(parts,ignore_index=True)
    fdf["ts"]=pd.to_datetime(fdf["calc_time"].astype(np.int64),unit="ms",utc=True).dt.floor("5min")
    fdf["ts"]+=pd.Timedelta(minutes=LAG_MINUTES)
    fdf=fdf.sort_values("ts").drop_duplicates("ts",keep="last").reset_index(drop=True)
    DATA_AUDIT["funding"]={
        "rows":int(len(fdf)),
        "months_loaded":sorted(rows_by_month),
        "months_missing":missing,
        "lag_minutes":LAG_MINUTES,
        "first_ts":str(fdf["ts"].min()),
        "last_ts":str(fdf["ts"].max()),
    }
    if missing:
        raise RuntimeError(f"Funding archive month(s) missing: {missing}")
    return fdf[["ts","last_funding_rate"]]


def load_metrics_lagged()->pd.DataFrame:
    start=dt.date(2024,1,1)
    end=dt.date(2026,11,30)
    days=[]
    cur=start
    while cur<=end:
        days.append(cur.strftime("%Y-%m-%d"))
        cur+=dt.timedelta(days=1)
    print(f"[FETCH] OI/top-trader metrics: {len(days)} daily files; applying +5m availability lag",flush=True)

    def one(day:str)->pd.DataFrame|None:
        url=f"https://data.binance.vision/data/futures/um/daily/metrics/{SYMBOL}/{SYMBOL}-metrics-{day}.zip"
        df=panel.fetch_zip_csv(url,timeout=30)
        if df is None or len(df)==0:
            return None
        required=("create_time","sum_open_interest")
        if not all(c in df.columns for c in required):
            return None
        columns=["create_time","sum_open_interest"]
        if "count_toptrader_long_short_ratio" in df.columns:
            columns.append("count_toptrader_long_short_ratio")
        out=df[columns].copy()
        for c in columns[1:]:
            out[c]=pd.to_numeric(out[c],errors="coerce")
        return out

    parts=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        for v in ex.map(one,days):
            if v is not None and len(v):
                parts.append(v)
    if not parts:
        raise RuntimeError("No daily metrics files returned")
    mdf=pd.concat(parts,ignore_index=True)
    mdf["ts"]=pd.to_datetime(mdf["create_time"],utc=True,errors="coerce").dt.floor("5min")
    mdf["ts"]+=pd.Timedelta(minutes=LAG_MINUTES)
    mdf=mdf.dropna(subset=["ts"]).sort_values("ts").drop_duplicates("ts",keep="last").reset_index(drop=True)
    loaded_days=len(parts)
    DATA_AUDIT["metrics"]={
        "expected_days":len(days),
        "loaded_days":loaded_days,
        "coverage_pct":round(100.0*loaded_days/len(days),3),
        "rows":int(len(mdf)),
        "lag_minutes":LAG_MINUTES,
        "first_ts":str(mdf["ts"].min()),
        "last_ts":str(mdf["ts"].max()),
    }
    if loaded_days!=len(days):
        raise RuntimeError(f"Daily metrics incomplete: {loaded_days}/{len(days)} days")
    cols=["ts","sum_open_interest"]
    if "count_toptrader_long_short_ratio" in mdf.columns:
        cols.append("count_toptrader_long_short_ratio")
    return mdf[cols]


def install_extended_point_in_time_panel()->None:
    panel.MONTHS=MONTHS
    panel.load_funding=load_funding_lagged
    panel.load_metrics=load_metrics_lagged


def aligned_sample_data(df:pd.DataFrame)->dict:
    n=len(df)
    raw=df[q34.FEATURES].to_numpy(np.float64)
    close=df["close"].to_numpy(np.float64)
    entry=df["entry_open"].to_numpy(np.float64)
    years=df["year"].to_numpy(np.int64)
    ts=pd.to_datetime(df["ts"],utc=True)
    first=((1020+STEP_BARS-1)//STEP_BARS)*STEP_BARS
    idx=np.arange(first,n-HORIZON_BARS,STEP_BARS,dtype=np.int64)
    fwd=(close[idx+HORIZON_BARS]/entry[idx]-1.0)*1e4
    valid=(
        np.isfinite(fwd)
        & np.isfinite(entry[idx])
        & (entry[idx]>0)
        & np.isfinite(raw[idx]).all(axis=1)
    )
    idx=idx[valid]
    fwd=fwd[valid]
    sample_year=years[idx]
    sample_ts=ts.iloc[idx].reset_index(drop=True)
    dates=sample_ts.dt.strftime("%Y-%m-%d").to_numpy()
    labels=np.ones(len(idx),dtype=np.int64)
    labels[fwd < -FLAT_BAND_BPS]=0
    labels[fwd > FLAT_BAND_BPS]=2
    train=(sample_year==2024)&(
        idx+HORIZON_BARS <= int(np.where(years==2024)[0][-1])
    )
    test=(
        (sample_ts>=pd.Timestamp(OOS_START,tz="UTC"))
        &(sample_ts<=pd.Timestamp(OOS_END,tz="UTC"))
    ).to_numpy(copy=True)
    # Strictly remove any label whose 4h exit crosses the end of the OOS window.
    test_end=int(np.where(ts<=pd.Timestamp(OOS_END,tz="UTC"))[0][-1])
    test &= idx+HORIZON_BARS <= test_end
    if train.sum()<500 or test.sum()<300:
        raise RuntimeError(f"Insufficient fixed-period samples: train={train.sum()} OOS={test.sum()}")
    return {
        "raw":raw,
        "idx":idx,
        "fwd":fwd,
        "labels":labels,
        "train":train,
        "test":test,
        "dates":dates,
        "sample_ts":sample_ts,
        "close":close,
        "entry":entry,
        "years":years,
    }


def evaluate_classifier(name:str,p:np.ndarray,y:np.ndarray,r:np.ndarray,dates:np.ndarray)->dict:
    return q34.evaluate(name,p,y,r,dates)


def run_q09_rank2(data:dict)->dict:
    raw=data["raw"];idx=data["idx"];train=data["train"];test=data["test"]
    y=data["labels"];fwd=data["fwd"];dates=data["dates"]
    scaler=StandardScaler().fit(raw[idx[train]])
    channels=q34.channel_scalars(scaler.transform(raw[idx]))
    # All bin cutpoints are learned on 2024 training rows only.
    xbins,bins,cuts=q09.onehot_quantiles(channels,train)
    theta,fit_info=q09.fit_tt(xbins[train],y[train],rank=Q09_RANK)
    p_tt=q09.tt_probabilities(theta,xbins[test],Q09_RANK)
    p_add=q34.fit_logistic(
        xbins[train].reshape(int(train.sum()),-1),y[train],
        xbins[test].reshape(int(test.sum()),-1)
    )
    p_cont=q34.fit_logistic(channels[train],y[train],channels[test])
    idx_tt=np.where(test)[0]
    result={
        "train_n":int(train.sum()),
        "oos_n":int(test.sum()),
        "rank":Q09_RANK,
        "parameter_count":int(len(theta)),
        "fit_info":fit_info,
        "quantile_cutpoints_2024":cuts.tolist(),
        "models":{
            "TT_rank2":evaluate_classifier("TT_rank2",p_tt,y[test],fwd[test],dates[test]),
            "additive_site_logistic":evaluate_classifier("additive_site_logistic",p_add,y[test],fwd[test],dates[test]),
            "continuous_4channel_logistic":evaluate_classifier("continuous_4channel_logistic",p_cont,y[test],fwd[test],dates[test]),
        },
    }
    # Save probabilities to make this confirmatory result auditable.
    return result, pd.DataFrame({
        "date":dates[test],
        "forward_return_bps":fwd[test],
        "label":y[test],
        "tt_p_down":p_tt[:,0],
        "tt_p_flat":p_tt[:,1],
        "tt_p_up":p_tt[:,2],
        "add_p_down":p_add[:,0],
        "add_p_flat":p_add[:,1],
        "add_p_up":p_add[:,2],
    })


def run_q11_kernel(data:dict)->dict:
    raw=data["raw"];idx=data["idx"];train=data["train"];test=data["test"]
    y=data["labels"];fwd=data["fwd"];dates=data["dates"]
    scaler=StandardScaler().fit(raw[idx[train]])
    channel=q34.channel_scalars(scaler.transform(raw[idx]))
    tr=channel[train];te=channel[test]
    Ktr=q11.quantum_kernel(tr,tr)
    Kte=q11.quantum_kernel(te,tr)
    eig_min=float(np.linalg.eigvalsh(0.5*(Ktr+Ktr.T)).min())
    if eig_min < -1e-8:
        raise RuntimeError(f"Quantum kernel PSD failure: min eigenvalue {eig_min}")
    p_q,info=q11.kernel_svc(Ktr,Kte,y[train])
    rbf=SVC(C=1.0,kernel="rbf",gamma="scale",probability=True,random_state=17)
    rbf.fit(tr,y[train])
    p_rbf=q11.align_svc(rbf.predict_proba(te),rbf.classes_)
    p_lr=q34.fit_logistic(tr,y[train],te)
    oos_dates=dates[test];oos_y=y[test];oos_r=fwd[test]
    return {
        "train_n":int(train.sum()),
        "oos_n":int(test.sum()),
        "kernel_min_eigenvalue":eig_min,
        "quantum_svc_info":info,
        "models":{
            "quantum_kernel":evaluate_classifier("quantum_kernel",p_q,oos_y,oos_r,oos_dates),
            "classical_rbf":evaluate_classifier("classical_rbf",p_rbf,oos_y,oos_r,oos_dates),
            "logistic":evaluate_classifier("logistic",p_lr,oos_y,oos_r,oos_dates),
        },
    },pd.DataFrame({
        "date":oos_dates,"forward_return_bps":oos_r,"label":oos_y,
        "qkernel_p_down":p_q[:,0],"qkernel_p_flat":p_q[:,1],"qkernel_p_up":p_q[:,2],
        "rbf_p_down":p_rbf[:,0],"rbf_p_flat":p_rbf[:,1],"rbf_p_up":p_rbf[:,2],
    })


def run_q10_generative(data:dict)->dict:
    raw=data["raw"];idx=data["idx"];train=data["train"];test=data["test"]
    scaler=StandardScaler().fit(raw[idx[train]])
    channels=q34.channel_scalars(scaler.transform(raw[idx]))
    med=np.median(channels[train],axis=0)
    bits=(channels>med).astype(np.int64)
    ids=q10.state_ids(bits)
    counts=np.bincount(ids[train],minlength=q10.N_STATES).astype(np.float64)
    models={
        "empirical_dirichlet_0_5":q10.empirical_model(counts),
        "independent_bernoulli":q10.independent_model(counts),
    }
    fits={}
    for gamma in Q10_GAMMAS:
        theta,info=q10.fit_qbm(counts,float(gamma))
        models[f"QBM_gamma_{gamma:.2f}"]=q10.qbm_probabilities(theta,float(gamma))
        fits[str(gamma)]=info

    oos_ids=ids[test]
    oos_dates=data["dates"][test]
    unique_dates=np.unique(oos_dates)
    result={"train_n":int(train.sum()),"oos_n":int(test.sum()),
            "state_thresholds_2024_median":med.tolist(),
            "gamma_fits":fits,"models":{},"paired_daily_cross_entropy_differences":{}}
    daily_losses={}
    for name,p in models.items():
        result["models"][name]=q10.distribution_metrics(
            p,np.bincount(oos_ids,minlength=q10.N_STATES),len(oos_ids),name
        )
        daily={}
        for d in unique_dates:
            state=oos_ids[oos_dates==d]
            daily[d]=float(-np.log(np.clip(p[state],1e-15,1.0)).mean())
        daily_losses[name]=daily
    # Paired day bootstrap: QBM gamma 0.30 / 1.0 minus classical Ising gamma 0.
    rng=np.random.default_rng(20261230)
    for name in ("QBM_gamma_0.30","QBM_gamma_1.00"):
        diff=np.array([
            daily_losses[name][d]-daily_losses["QBM_gamma_0.00"][d]
            for d in unique_dates
        ])
        boots=np.empty(BOOTSTRAPS)
        for b in range(BOOTSTRAPS):
            boots[b]=rng.choice(diff,size=len(diff),replace=True).mean()
        result["paired_daily_cross_entropy_differences"][name]={
            "mean_delta_vs_gamma0_nats":float(diff.mean()),
            "day_bootstrap_95pct_ci":[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))],
            "negative_favors_transverse_field":True,
        }
    return result


def summarize_trades(trades:list[dict],rule:str)->dict:
    if not trades:
        return {"rule":rule,"n":0,"gross_bps":0.0,"net_tk10_bps":0.0,"n_days":0,"day_block_ci_gross_bps":[None,None]}
    frame=pd.DataFrame(trades)
    per_day=frame.groupby("date")["gross_bps"].mean()
    rng=np.random.default_rng(20261230)
    vals=per_day.to_numpy(np.float64)
    boots=np.array([rng.choice(vals,size=len(vals),replace=True).mean() for _ in range(BOOTSTRAPS)])
    gross=float(frame["gross_bps"].mean())
    arr=frame["gross_bps"].to_numpy()
    sd=float(arr.std(ddof=1)) if len(arr)>1 else 0.0
    return {
        "rule":rule,
        "n":int(len(frame)),
        "n_days":int(len(per_day)),
        "gross_bps":gross,
        "net_tk10_bps":gross-TK10_BPS,
        "win_rate_pct":float((arr>0).mean()*100.0),
        "naive_trade_t_stat":float(gross/(sd/math.sqrt(len(arr)))) if sd>0 else 0.0,
        "day_block_ci_gross_bps":[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))],
        "monthly_gross_bps":{k:float(v) for k,v in frame.groupby("month")["gross_bps"].mean().items()},
        "monthly_net_tk10_bps":{k:float(v-TK10_BPS) for k,v in frame.groupby("month")["gross_bps"].mean().items()},
    }


def collect_h6b_h8_trades(df:pd.DataFrame,signal:np.ndarray,horizon:int,rule:str,
                           do_asym:bool=True)->tuple[list[dict],list[dict],list[dict]]:
    ts=pd.to_datetime(df["ts"],utc=True)
    oos=(ts>=pd.Timestamp(OOS_START,tz="UTC"))&(ts<=pd.Timestamp(OOS_END,tz="UTC"))
    close=df["close"].to_numpy(np.float64)
    entry=df["entry_open"].to_numpy(np.float64)
    qv=df["quote_volume"].to_numpy(np.float64)
    all_trades=[];air=[];wall=[]
    next_ok=int(np.where(oos)[0][0])
    for i in np.where(oos.to_numpy())[0]:
        if i<next_ok or i+horizon>=len(df):
            continue
        direction=int(signal[i])
        if direction==0:
            continue
        pin=float(entry[i]);pout=float(close[i+horizon])
        if not np.isfinite(pin) or not np.isfinite(pout) or pin<=0:
            continue
        gross=direction*(pout-pin)/pin*1e4
        day=ts.iloc[i].strftime("%Y-%m-%d")
        month=ts.iloc[i].strftime("%Y-%m")
        rec={"rule":rule,"date":day,"month":month,"direction":direction,"gross_bps":float(gross),
             "oi_chg_4h_pct":float(df["oi_chg_4h"].iloc[i]),
             "ret_4h_bps":float(df["ret_4h"].iloc[i])}
        all_trades.append(rec)
        if do_asym:
            asym=compute_potential_asymmetry(i,direction,close,qv)
            rec["volume_asymmetry"]=float(asym)
            if asym>0.25:
                air.append(dict(rec,rule=f"{rule}_AIR"))
            elif asym< -0.25:
                wall.append(dict(rec,rule=f"{rule}_WALL"))
        next_ok=i+horizon+1
    return all_trades,air,wall


def run_h6b_h8(df:pd.DataFrame)->dict:
    oi=df["oi_chg_4h"].to_numpy(np.float64)
    r4=df["ret_4h"].to_numpy(np.float64)
    all_records=[]
    summary={}
    for name,oi_th,r_th in H6_RULES:
        cond=(oi>=oi_th)&(np.abs(r4)>=r_th)
        sig=np.where(cond,np.sign(r4),0)
        for horizon,label in ((48,"4h"),(288,"24h")):
            key=f"{name}_{label}"
            base,air,wall=collect_h6b_h8_trades(df,sig.astype(np.int8),horizon,key,True)
            all_records.extend(base+air+wall)
            summary[key]={
                "base":summarize_trades(base,key),
                "air":summarize_trades(air,key+"_AIR"),
                "wall":summarize_trades(wall,key+"_WALL"),
            }
        # Negative/flat OI control with same return threshold.
        control=np.where((oi<=0.0)&(np.abs(r4)>=r_th),np.sign(r4),0).astype(np.int8)
        for horizon,label in ((48,"4h"),(288,"24h")):
            key=f"NO_OI_BUILD_R{int(r_th)}_{label}"
            base,_,_=collect_h6b_h8_trades(df,control,horizon,key,False)
            all_records.extend(base)
            summary[key]=summarize_trades(base,key)
    return summary,all_records


def self_test()->int:
    # Re-run the three underlying model-kernel checks in this isolated runner.
    q09.self_test()
    q10.self_test()
    q11.self_test()
    # H6/H8 logic: direction flips the signed price-volume profile; empty signals
    # must produce no trades and stable summary shapes.
    assert len(MONTHS)==35 and MONTHS[-1]=="2026-11"
    sig=np.zeros(20,dtype=np.int8)
    fake=pd.DataFrame({
        "ts":pd.date_range("2026-07-01",periods=20,freq="5min",tz="UTC"),
        "close":np.linspace(100,101,20),
        "open":np.linspace(100,101,20),
        "entry_open":np.r_[np.linspace(100,101,19),np.nan],
        "quote_volume":np.full(20,1000.0),
        "oi_chg_4h":np.zeros(20),
        "ret_4h":np.zeros(20),
    })
    tr,air,wall=collect_h6b_h8_trades(fake,sig,4,"synthetic",True)
    assert not tr and not air and not wall
    print(json.dumps({"self_test":"PASS","point_in_time_lag_minutes":LAG_MINUTES,
                      "confirmatory_months":MONTHS[-5:],"empty_signal_guard":"PASS"},indent=2),flush=True)
    return 0


def main()->int:
    import sys
    if "--self-test" in sys.argv:
        return self_test()
    install_extended_point_in_time_panel()
    print("[PANEL] Loading BTCUSDT data Jan-2024 to Nov-2026...",flush=True)
    df=panel.build_panel()
    expected_ts=pd.date_range(
        start=pd.Timestamp("2024-01-01 00:00:00",tz="UTC"),
        end=pd.Timestamp("2026-11-30 23:55:00",tz="UTC"),
        freq="5min",
    )
    actual_ts=pd.DatetimeIndex(pd.to_datetime(df["ts"],utc=True))
    if len(actual_ts)!=len(expected_ts) or not actual_ts.equals(expected_ts):
        missing=expected_ts.difference(actual_ts)
        extra=actual_ts.difference(expected_ts)
        raise RuntimeError(
            f"Fail-closed panel coverage guard: expected {len(expected_ts)} continuous 5m bars, "
            f"got {len(actual_ts)}; missing={len(missing)}, extra={len(extra)}"
        )
    DATA_AUDIT["panel"]={
        "rows":int(len(df)),
        "expected_contiguous_5m_rows":int(len(expected_ts)),
        "continuity_check":"PASS",
        "first_ts":str(df["ts"].min()),
        "last_ts":str(df["ts"].max()),
        "months_requested":MONTHS,
        "training_period":f"{TRAIN_START} to {TRAIN_END}",
        "untouched_oos_period":f"{OOS_START} to {OOS_END}",
        "oi_and_funding_join_lag_minutes":LAG_MINUTES,
    }
    t=aligned_sample_data(df)
    print(f"[SAMPLES] train={int(t['train'].sum())} untouched_2026H2={int(t['test'].sum())}",flush=True)

    print("[Q09] Frozen rank-2 tensor train...",flush=True)
    q09_result,q09_preds=run_q09_rank2(t)
    print("[Q11] Four-qubit exact kernel vs classical RBF...",flush=True)
    q11_result,q11_preds=run_q11_kernel(t)
    print("[Q10] Generative QBM, fit only on 2024...",flush=True)
    q10_result=run_q10_generative(t)
    print("[H6b/H8] Frozen BTC OI-build and volume-asymmetry rules...",flush=True)
    h6_result,h6_trades=run_h6b_h8(df)

    summary={
        "experiment_id":"QFLOW-CONFIRMATORY-2026H2-001",
        "status":"NEW_CONFIRMATORY_PERIOD",
        "symbol":SYMBOL,
        "source":"Binance Vision USD-M BTCUSDT 5m klines, fundingRate and daily metrics",
        "period":{
            "training":"2024-01-01 to 2024-12-31",
            "untouched_oos":"2026-07-01 to 2026-11-30",
            "excluded_from_fit_and_selection":"2025-01-01 to 2026-06-30",
        },
        "data_audit":DATA_AUDIT,
        "point_in_time_rule":"Funding and OI/top-trader daily-metric timestamps delayed one full 5m bar for both train and OOS features.",
        "sample_counts":{"train_2024":int(t["train"].sum()),"untouched_2026H2":int(t["test"].sum())},
        "Q09_frozen_rank2":q09_result,
        "Q11_quantum_kernel":q11_result,
        "Q10_QBM_generative":q10_result,
        "H6b_H8_volume_asymmetry":h6_result,
        "limitations":[
            "This is a single-venue, single-instrument BTC confirmation period.",
            "A one-bar-lagged funding/OI merge is deliberately more conservative than prior research runs.",
            "Q09 is the same rank-2 architecture and 2024-only training protocol; weights are deterministically re-estimated on 2024 with lag-corrected features.",
            "Q11 SVC uses its sklearn internal Platt probability calibration on training data, not a separate chronological calibration split.",
            "H8 is only a trailing quote-volume price asymmetry filter, not a WKB/Kramers tunneling model.",
            "H6b/H8 summary includes naïve trade t-statistics only; day-clustered bootstrap CIs are reported, but no cross-symbol clustering is needed for this BTC-only run.",
            "Fixed TK10 subtraction is not an execution simulator for spread, impact, slippage, fill probability or latency.",
        ],
    }
    Path("qflow_confirmatory_2026h2_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    q09_preds.to_csv("qflow_confirmatory_2026h2_q09_predictions.csv",index=False)
    q11_preds.to_csv("qflow_confirmatory_2026h2_q11_predictions.csv",index=False)
    pd.DataFrame(h6_trades).to_csv("qflow_confirmatory_2026h2_h6b_h8_trades.csv",index=False)
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
    print("SAVED confirmatory summary and audit CSVs",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
