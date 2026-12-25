#!/usr/bin/env python3
"""Q10 small exact-diagonalization quantum Boltzmann generative model.

Objective: model the joint distribution of four discretized BTC evidence
channels (trade flow, price response, OI/funding crowding, volatility), then
compare synthetic scenario coverage and held-out joint-state likelihood.

This is NOT a directional price predictor and does NOT claim a quantum
computer advantage. It is a classical exact simulation of a 4-spin quantum
Gibbs model with transverse-field terms.

Models:
- Independent Bernoulli product baseline.
- Smoothed empirical 16-state distribution (Dirichlet alpha=0.5).
- Classical 4-spin Ising Boltzmann model (transverse field gamma=0).
- Quantum Boltzmann models with fixed transverse field gamma=0.15,0.30,0.60,1.0.

Data: BTCUSDT USD-M 5m panel 2024-2026; model fitted on 2024 and evaluated
separately on 2025 and Jan-Jun 2026. Sample one point per 4h.
"""
from __future__ import annotations
import json
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import jensenshannon
from sklearn.preprocessing import StandardScaler

import exp_h4_h5_btc as panel
import qflow_q03_q04_multiyear as q34

YEARS=(2025,2026)
STEP=48
GAMMAS=(0.0,0.15,0.30,0.60,1.00)
PRIMARY_GAMMA=0.30
ALPHA=0.5
BETA=1.0
L2=0.01
STARTS=3

# Computational basis states, each spin in {-1,+1}; 16 visible scenarios.
SPIN_STATES=np.asarray(list(product([-1.0,1.0],repeat=4)),dtype=np.float64)
N_STATES=len(SPIN_STATES)
PAIRS=((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))
FLIP=np.asarray([np.arange(N_STATES) ^ (1<<i) for i in range(4)],dtype=np.int64)


def hamiltonian(theta:np.ndarray,gamma:float)->np.ndarray:
    h=theta[:4]
    j=theta[4:10]
    diag=-(SPIN_STATES@h)
    for k,(a,b) in enumerate(PAIRS):
        diag-=j[k]*SPIN_STATES[:,a]*SPIN_STATES[:,b]
    H=np.diag(diag.astype(np.complex128))
    # Transverse field flips each spin: -gamma * sum_i X_i.
    for i in range(4):
        H[np.arange(N_STATES),FLIP[i]]-=float(gamma)
    return 0.5*(H+H.conj().T)


def qbm_probabilities(theta:np.ndarray,gamma:float)->np.ndarray:
    H=hamiltonian(theta,gamma)
    vals,vecs=np.linalg.eigh(H)
    weights=np.exp(-BETA*(vals-vals.min()))
    diag_rho=(np.abs(vecs)**2)@weights
    p=np.real(diag_rho)
    p=np.clip(p,1e-15,None)
    return p/p.sum()


def objective(theta:np.ndarray,counts:np.ndarray,gamma:float)->float:
    p=qbm_probabilities(theta,gamma)
    n=float(counts.sum())
    return float(-np.dot(counts,np.log(p))/max(1.0,n)+0.5*L2*np.sum(theta**2))


def fit_qbm(counts:np.ndarray,gamma:float)->tuple[np.ndarray,dict]:
    best=None
    runs=[]
    for seed in range(20261226,20261226+STARTS):
        rng=np.random.default_rng(seed)
        x0=rng.normal(0.0,0.08,size=10)
        opt=minimize(
            objective,x0,args=(counts,float(gamma)),method="L-BFGS-B",
            options={"maxiter":500,"ftol":1e-11,"maxls":40,"gtol":1e-8}
        )
        runs.append({"seed":seed,"success":bool(opt.success),"message":str(opt.message),
                     "iterations":int(opt.nit),"objective":float(opt.fun),
                     "gradient_norm":float(np.linalg.norm(opt.jac)) if opt.jac is not None else None})
        if best is None or opt.fun<best.fun:best=opt
    return best.x,{"gamma":float(gamma),"parameter_count":10,
                   "best_success":bool(best.success),"best_objective":float(best.fun),
                   "best_gradient_norm":float(np.linalg.norm(best.jac)),
                   "converged_starts":int(sum(r["success"] for r in runs)),"starts":runs}


def state_ids(bits:np.ndarray)->np.ndarray:
    return ((bits[:,0]<<3)|(bits[:,1]<<2)|(bits[:,2]<<1)|bits[:,3]).astype(np.int64)


def distribution_metrics(p:np.ndarray,emp:np.ndarray,n:int,model:str)->dict:
    p=np.clip(p,1e-15,None);p/=p.sum()
    emp=np.clip(emp,0.0,None);emp/=max(emp.sum(),1e-15)
    cross_entropy=float(-np.sum(emp*np.log(p)))
    kl=float(np.sum(np.where(emp>0,emp*np.log(emp/p),0.0)))
    js=float(jensenshannon(emp,p,base=np.e)**2)
    # Sampling checks generation/coverage, not future returns.
    rng=np.random.default_rng(20261227)
    draws=rng.choice(N_STATES,size=10000,p=p)
    unique=int(len(np.unique(draws)))
    sampled=np.bincount(draws,minlength=N_STATES)/len(draws)
    pair_corr=[]
    for i,j in PAIRS:
        mi=float(np.dot(p,SPIN_STATES[:,i]))
        mj=float(np.dot(p,SPIN_STATES[:,j]))
        mij=float(np.dot(p,SPIN_STATES[:,i]*SPIN_STATES[:,j]))
        pair_corr.append((mij-mi*mj)/max(np.sqrt((1-mi**2)*(1-mj**2)),1e-12))
    all_positive=int(np.where(np.all(SPIN_STATES==1,axis=1))[0][0])
    all_negative=int(np.where(np.all(SPIN_STATES==-1,axis=1))[0][0])
    return {
        "model":model,"n":int(n),"cross_entropy_nats":cross_entropy,
        "kl_empirical_to_model_nats":kl,"js_divergence_nats":js,
        "empirical_entropy_nats":float(-np.sum(np.where(emp>0,emp*np.log(emp),0.0))),
        "unique_states_sampled_10k":unique,"state_coverage_pct":100.0*unique/N_STATES,
        "max_sample_vs_model_frequency_error":float(np.max(np.abs(sampled-p))),
        "mean_pairwise_spin_correlation":float(np.mean(pair_corr)),
        "all_four_positive_probability":float(p[all_positive]),
        "all_four_negative_probability":float(p[all_negative]),
        "empirical_all_four_positive":float(emp[all_positive]),
        "empirical_all_four_negative":float(emp[all_negative]),
    }


def empirical_model(counts:np.ndarray)->np.ndarray:
    p=counts.astype(np.float64)+ALPHA
    return p/p.sum()


def independent_model(counts:np.ndarray)->np.ndarray:
    emp=(counts.astype(np.float64)+ALPHA)
    emp/=emp.sum()
    marg=[]
    for bit in range(4):
        marg.append(float(emp[SPIN_STATES[:,bit]>0].sum()))
    p=np.ones(N_STATES,dtype=np.float64)
    for bit in range(4):
        p*=np.where(SPIN_STATES[:,bit]>0,marg[bit],1.0-marg[bit])
    return p/p.sum()


def self_test()->int:
    rng=np.random.default_rng(20261226)
    theta=rng.normal(0.0,0.2,size=10)
    for gamma in GAMMAS:
        H=hamiltonian(theta,gamma)
        assert np.allclose(H,H.conj().T,atol=1e-12)
        p=qbm_probabilities(theta,gamma)
        assert np.isfinite(p).all() and (p>0).all()
        assert abs(float(p.sum())-1.0)<1e-10
    # At gamma=0 the distribution equals the classical Ising Gibbs softmax.
    H0=hamiltonian(theta,0.0)
    expected=np.exp(-np.diag(H0).real)
    expected/=expected.sum()
    assert np.allclose(qbm_probabilities(theta,0.0),expected,atol=1e-10)
    counts=np.arange(1,17,dtype=np.float64)
    fitted,info=fit_qbm(counts,0.30)
    pf=qbm_probabilities(fitted,0.30)
    assert np.isfinite(pf).all() and abs(float(pf.sum())-1.0)<1e-10
    print(json.dumps({"self_test":"PASS","hermitian_hamiltonian":"PASS",
                      "gibbs_probabilities_positive_normalized":"PASS",
                      "gamma_zero_equals_classical_Ising":"PASS",
                      "synthetic_fit_gradient_norm":info["best_gradient_norm"],
                      "synthetic_fit_objective":info["best_objective"]},indent=2),flush=True)
    return 0


def main()->int:
    import sys
    if "--self-test" in sys.argv:return self_test()
    print("[PANEL] Loading BTCUSDT 5m panel...",flush=True)
    df=panel.build_panel()
    raw=df[q34.FEATURES].to_numpy(np.float64)
    years=df["year"].to_numpy(np.int64)
    ts=pd.to_datetime(df["ts"],utc=True)
    first=((1020+STEP-1)//STEP)*STEP
    idx=np.arange(first,len(df),STEP,dtype=np.int64)
    keep=np.isfinite(raw[idx]).all(axis=1)
    idx=idx[keep]
    sy=years[idx]
    dates=ts.iloc[idx].dt.strftime("%Y-%m-%d").to_numpy()
    train=sy==2024
    tests={yr:sy==yr for yr in YEARS}
    if train.sum()<500 or any(m.sum()<200 for m in tests.values()):
        raise RuntimeError(f"Insufficient joint-state samples: train={train.sum()}, OOS={[(y,int(m.sum())) for y,m in tests.items()]}")
    scaler=StandardScaler().fit(raw[idx[train]])
    z=scaler.transform(raw[idx])
    channels=q34.channel_scalars(z)
    medians=np.median(channels[train],axis=0)
    bits=(channels>medians).astype(np.int64)
    ids=state_ids(bits)
    train_counts=np.bincount(ids[train],minlength=N_STATES).astype(np.float64)
    p_emp=empirical_model(train_counts)
    p_ind=independent_model(train_counts)

    models={"empirical_dirichlet_0_5":p_emp,"independent_bernoulli":p_ind}
    fit_info={}
    for gamma in GAMMAS:
        theta,info=fit_qbm(train_counts,float(gamma))
        models[f"QBM_gamma_{gamma:.2f}"]=qbm_probabilities(theta,float(gamma))
        fit_info[str(gamma)]=info

    results={
        "experiment_id":"QFLOW-Q10-QBM-GENERATIVE-001",
        "symbol":"BTCUSDT",
        "source":"Binance Vision USD-M BTCUSDT 5m klines + fundingRate + daily metrics",
        "period":"2024-01-01 to 2026-06-30",
        "train_samples":int(train.sum()),
        "oos_samples":{str(y):int(m.sum()) for y,m in tests.items()},
        "four_evidence_channels":["trade_flow","price_response","OI_funding_crowding","volatility"],
        "binarization":"channel > 2024 training median; thresholds frozen for OOS",
        "spin_states":16,
        "hamiltonian":"H=-sum_i h_i Z_i - sum_{i<j} J_ij Z_i Z_j - gamma sum_i X_i",
        "beta":BETA,"gamma_grid":list(GAMMAS),"primary_gamma":PRIMARY_GAMMA,
        "parameter_count":10,"fit_info":fit_info,"models":{},
        "limitations":[
            "Four binary sign indicators compress each evidence channel to high/low.",
            "The exact-diagonalization QBM has four visible spins and no hidden layer.",
            "This is a classical simulation of a quantum Gibbs distribution, not quantum hardware.",
            "Generative state coverage is not price-direction prediction or trading profitability.",
            "No incremental L2 order-book events are in the source panel."
        ],
    }
    for name,p in models.items():
        results["models"][name]={}
        for yr in YEARS:
            emp_counts=np.bincount(ids[tests[yr]],minlength=N_STATES).astype(np.float64)
            n=int(tests[yr].sum())
            emp=emp_counts/max(emp_counts.sum(),1.0)
            results["models"][name][str(yr)]=distribution_metrics(p,emp,n,name)
    results["preliminary_verdict"]="GENERATIVE MODEL ONLY. Quantum Gibbs distribution must beat classical Ising gamma=0, independent and empirical-smoothed baselines on held-out joint-state cross entropy and tail coverage; no directional forecast is claimed."
    Path("qflow_q10_qbm_generative_summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(results,indent=2,allow_nan=False),flush=True)
    print("SAVED qflow_q10_qbm_generative_summary.json",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
