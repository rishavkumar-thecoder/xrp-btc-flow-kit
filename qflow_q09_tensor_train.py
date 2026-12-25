#!/usr/bin/env python3
"""Q09 tensor-train / matrix-product-state classifier for BTCUSDT market states.

Four physical sites correspond to trade flow, price response, OI/funding
crowding and volatility. Each site is discretized into four quantile bins
whose thresholds are fit on 2024 training data only.

Models:
- Q00 continuous four-channel logistic regression.
- Classical additive one-hot logistic (16 input columns).
- Full joint categorical logistic (4^4 = 256 states, 768 weights).
- TT/MPS rank-2 (64 core parameters) and rank-4 (192 core parameters).
All use the same 4h labels, non-overlapping decisions and annual OOS splits.

This is a classical tensor-network parameterization, not quantum hardware.
The panel contains 5m derived channels and no incremental L2 event data.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import exp_h4_h5_btc as panel
import qflow_q03_q04_multiyear as q34

H = 48
STEP = 48
FLAT = 5.0
FEE = 10.0
YEARS = (2025, 2026)
SITES = 4
PHYSICAL = 4
RANKS = (2,4)
STARTS = 3


def core_shapes(rank: int) -> tuple[tuple[int,...],...]:
    return ((PHYSICAL,rank),(rank,PHYSICAL,rank),(rank,PHYSICAL,rank),(rank,PHYSICAL,3))


def unpack(theta: np.ndarray, rank: int) -> tuple[np.ndarray,...]:
    shapes=core_shapes(rank)
    out=[]
    offset=0
    for shape in shapes:
        size=int(np.prod(shape))
        out.append(theta[offset:offset+size].reshape(shape))
        offset+=size
    if offset!=len(theta):
        raise ValueError(f"TT parameter size mismatch {offset} vs {len(theta)}")
    return tuple(out)


def tt_forward(theta: np.ndarray, x: np.ndarray, rank: int) -> tuple[np.ndarray, tuple[np.ndarray,...]]:
    g=unpack(theta,rank)
    # x shape: samples x 4 sites x 4 one-hot physical states.
    h=np.einsum("np,pr->nr",x[:,0,:],g[0])
    hlist=[h]
    for site in (1,2):
        tmp=np.einsum("ni,ijr->njr",h,g[site])
        h=np.einsum("nj,njr->nr",x[:,site,:],tmp)
        hlist.append(h)
    logits=np.einsum("nr,nc,rck->nk",h,x[:,3,:],g[3])
    return logits,hlist


def tt_objective(theta: np.ndarray, x: np.ndarray, y: np.ndarray,
                 rank: int, l2: float = 1e-3) -> tuple[float,np.ndarray]:
    g=unpack(theta,rank)
    logits,hlist=tt_forward(theta,x,rank)
    p=softmax(logits,axis=1)
    n=len(y)
    loss=-float(np.log(np.clip(p[np.arange(n),y],1e-12,1.0)).mean())
    dz=p.copy()
    dz[np.arange(n),y]-=1.0
    dz/=n

    grads=[None,None,None,None]
    # Final class core.
    grads[3]=np.einsum("nr,nc,nk->rck",hlist[-1],x[:,3,:],dz)
    dh=np.einsum("nk,nc,rck->nr",dz,x[:,3,:],g[3])
    # Reverse through site 2 and site 1.
    for site in (2,1):
        hbefore=hlist[site-1]
        grads[site]=np.einsum("ni,nj,nr->ijr",hbefore,x[:,site,:],dh)
        dh=np.einsum("nr,nj,ijr->ni",dh,x[:,site,:],g[site])
    grads[0]=np.einsum("np,nr->pr",x[:,0,:],dh)

    reg=0.5*l2*sum(float(np.sum(core**2)) for core in g)
    for i in range(4):
        grads[i]+=l2*g[i]
    loss+=reg
    return loss,np.concatenate([z.ravel() for z in grads])


def tt_probabilities(theta: np.ndarray,x: np.ndarray,rank:int)->np.ndarray:
    return softmax(tt_forward(theta,x,rank)[0],axis=1)


def init_tt_parameters(rng:np.random.Generator,xtrain:np.ndarray,rank:int)->tuple[np.ndarray,dict]:
    shapes=core_shapes(rank)
    scales=(0.65,0.70,0.70,0.35)
    cores=[rng.normal(0.0,sc,size=shape) for sc,shape in zip(scales,shapes)]
    # Rescale the terminal class core so initial logits have a useful,
    # controlled variance instead of vanishing as a product of tiny cores.
    theta=np.concatenate([g.ravel() for g in cores])
    logits,_=tt_forward(theta,xtrain,rank)
    initial_std=float(np.std(logits))
    if not np.isfinite(initial_std) or initial_std<1e-8:
        raise RuntimeError(f"Degenerate TT initializer logits: std={initial_std}")
    cores[3] *= (0.50/initial_std)
    theta=np.concatenate([g.ravel() for g in cores])
    loss,grad=tt_objective(theta,xtrain,np.zeros(len(xtrain),dtype=np.int64),rank)
    return theta,{"initial_logit_std_before_rescale":initial_std,
                  "initial_logit_std_after_rescale":float(np.std(tt_forward(theta,xtrain,rank)[0])),
                  "initial_gradient_norm":float(np.linalg.norm(grad))}


def fit_tt(xtrain:np.ndarray,ytrain:np.ndarray,rank:int)->tuple[np.ndarray,dict]:
    best=None
    runs=[]
    for seed in range(20261226,20261226+STARTS):
        rng=np.random.default_rng(seed)
        x0,init_stats=init_tt_parameters(rng,xtrain,rank)
        init_loss,init_grad=tt_objective(x0,xtrain,ytrain,rank)
        opt=minimize(
            lambda th:tt_objective(th,xtrain,ytrain,rank),
            x0,jac=True,method="L-BFGS-B",
            options={"maxiter":1600,"ftol":1e-12,"gtol":1e-8,"maxls":60}
        )
        runs.append({"seed":seed,"success":bool(opt.success),"message":str(opt.message),
                     "initial_loss":float(init_loss),"initial_gradient_norm":float(np.linalg.norm(init_grad)),
                     "final_gradient_norm":float(np.linalg.norm(opt.jac)),
                     "initial_logit_std":init_stats["initial_logit_std_after_rescale"],
                     "train_loss":float(opt.fun),"iterations":int(opt.nit)})
        if best is None or opt.fun<best.fun:
            best=opt
    return best.x, {
        "rank":rank,
        "parameter_count":int(len(best.x)),
        "best_success":bool(best.success),
        "best_training_loss":float(best.fun),
        "converged_starts":int(sum(v["success"] for v in runs)),
        "starts":runs,
    }


def onehot_quantiles(channels:np.ndarray,train_mask:np.ndarray)->tuple[np.ndarray,np.ndarray,np.ndarray]:
    cuts=np.quantile(channels[train_mask], [0.25,0.50,0.75],axis=0).T
    bins=np.zeros((len(channels),SITES),dtype=np.int64)
    for j in range(SITES):
        bins[:,j]=np.digitize(channels[:,j],cuts[j])
    x=np.zeros((len(channels),SITES,PHYSICAL),dtype=np.float64)
    for j in range(SITES):
        x[np.arange(len(channels)),j,bins[:,j]]=1.0
    return x,bins,cuts


def categorical_joint_features(bins:np.ndarray)->np.ndarray:
    code=(((bins[:,0]*4+bins[:,1])*4+bins[:,2])*4+bins[:,3]).astype(np.int64)
    return np.eye(256,dtype=np.float64)[code]


def ece(y:np.ndarray,p:np.ndarray,bins:int=10)->float:
    conf=p.max(axis=1);pred=p.argmax(axis=1);correct=(pred==y).astype(float)
    edges=np.linspace(0,1,bins+1);val=0.0
    for i in range(bins):
        m=(conf>=edges[i])&(conf<edges[i+1] if i<bins-1 else conf<=edges[i+1])
        if m.any():val+=float(m.mean()*abs(correct[m].mean()-conf[m].mean()))
    return val


def evaluate(name:str,p:np.ndarray,y:np.ndarray,r:np.ndarray,dates:np.ndarray)->dict:
    return q34.evaluate(name,p,y,r,dates)


def self_test()->int:
    rng=np.random.default_rng(20261226)
    n=60
    x=np.zeros((n,4,4),dtype=np.float64)
    bins=rng.integers(0,4,size=(n,4))
    x[np.arange(n)[:,None],np.arange(4)[None,:],bins]=1.0
    y=np.tile(np.array([0,1,2]),20)
    rank=2
    npar=sum(int(np.prod(s)) for s in core_shapes(rank))
    theta=rng.normal(0,0.04,size=npar)
    loss,grad=tt_objective(theta,x,y,rank)
    assert np.isfinite(loss) and np.isfinite(grad).all()
    check=[0,1,4,8,15,24,35,47,63]
    maxerr=0.0
    for j in check:
        step=1e-6
        plus,minus=theta.copy(),theta.copy()
        plus[j]+=step;minus[j]-=step
        lp=tt_objective(plus,x,y,rank)[0]
        lm=tt_objective(minus,x,y,rank)[0]
        num=(lp-lm)/(2*step)
        maxerr=max(maxerr,abs(num-grad[j])/(1+abs(num)))
    if maxerr>2e-4:
        raise AssertionError(f"TT gradient finite-difference error {maxerr}")
    probs=tt_probabilities(theta,x,rank)
    assert probs.shape==(n,3)
    assert np.allclose(probs.sum(axis=1),1.0,atol=1e-9)
    # Check a rank-4 contraction too.
    r4=sum(int(np.prod(s)) for s in core_shapes(4))
    p4=tt_probabilities(rng.normal(0,0.02,size=r4),x,4)
    assert p4.shape==(n,3) and np.isfinite(p4).all()
    # Explicitly test that rescaled initialization produces a non-uniform,
    # trainable contraction rather than immediate uniform ln(3) convergence.
    synthetic_y=((bins[:,0]+2*bins[:,1]+bins[:,2])%3).astype(np.int64)
    fitted,fit_info=fit_tt(x,synthetic_y,rank=2)
    fitted_p=tt_probabilities(fitted,x,2)
    fitted_loss=float(-np.log(np.clip(fitted_p[np.arange(n),synthetic_y],1e-12,1.0)).mean())
    assert np.std(tt_forward(fitted,x,2)[0])>1e-3
    assert fitted_loss<np.log(3.0)-1e-3, f"TT optimizer did not learn synthetic labels: {fitted_loss}"
    print(json.dumps({"self_test":"PASS","gradient_max_relative_error":maxerr,
                      "probability_normalization":"PASS","rank2_parameters":npar,
                      "rank4_parameters":r4,"synthetic_fit_log_loss":fitted_loss,
                      "synthetic_fit_iterations":[v["iterations"] for v in fit_info["starts"]]},indent=2),flush=True)
    return 0


def main()->int:
    import sys
    if "--self-test" in sys.argv:return self_test()

    print("[PANEL] Loading BTCUSDT 5m panel...",flush=True)
    df=panel.build_panel()
    n=len(df)
    raw=df[q34.FEATURES].to_numpy(np.float64)
    close=df["close"].to_numpy(np.float64)
    entry=df["entry_open"].to_numpy(np.float64)
    years=df["year"].to_numpy(np.int64)
    ts=pd.to_datetime(df["ts"],utc=True)
    first=((1020+STEP-1)//STEP)*STEP
    idx=np.arange(first,n-H,STEP,dtype=np.int64)
    fwd=(close[idx+H]/entry[idx]-1.0)*1e4
    validwin=np.array([np.isfinite(raw[i-11:i+1]).all() for i in idx])
    keep=np.isfinite(fwd)&np.isfinite(entry[idx])&np.isfinite(raw[idx]).all(axis=1)&validwin
    idx,fwd=idx[keep],fwd[keep]
    sy=years[idx]
    dates=ts.iloc[idx].dt.strftime("%Y-%m-%d").to_numpy()
    y=np.ones(len(idx),dtype=np.int64)
    y[fwd< -FLAT]=0;y[fwd>FLAT]=2
    year_ends={yr:int(np.where(years==yr)[0][-1]) for yr in (2024,2025,2026)}
    train=(sy==2024)&(idx+H<=year_ends[2024])
    tests={yr:(sy==yr)&(idx+H<=year_ends[yr]) for yr in YEARS}
    if train.sum()<500 or any(m.sum()<200 for m in tests.values()):
        raise RuntimeError(f"Insufficient samples train={train.sum()} OOS={[(k,int(v.sum())) for k,v in tests.items()]}")

    scaler=StandardScaler().fit(raw[idx[train]])
    z=scaler.transform(raw[idx])
    channels=q34.channel_scalars(z)
    xbins,bins,cuts=onehot_quantiles(channels,train)
    additive=xbins.reshape(len(xbins),-1)
    joint=categorical_joint_features(bins)

    p_cont=q34.fit_logistic(channels[train],y[train],np.vstack([channels[m] for m in tests.values()]))
    p_add=q34.fit_logistic(additive[train],y[train],np.vstack([additive[m] for m in tests.values()]))
    p_joint=q34.fit_logistic(joint[train],y[train],np.vstack([joint[m] for m in tests.values()]))

    mps={}
    mps_info={}
    for rank in RANKS:
        theta,info=fit_tt(xbins[train],y[train],rank)
        p=tt_probabilities(theta,np.vstack([xbins[m] for m in tests.values()]),rank)
        mps[f"Q09_TT_rank_{rank}"]=p
        mps_info[str(rank)]=info

    slices,off={},0
    for yr in YEARS:
        cnt=int(tests[yr].sum());slices[yr]=slice(off,off+cnt);off+=cnt
    dates_oos={yr:dates[tests[yr]] for yr in YEARS}
    y_oos={yr:y[tests[yr]] for yr in YEARS}
    r_oos={yr:fwd[tests[yr]] for yr in YEARS}
    models={
        "Q00_continuous_four_channel_logistic":p_cont,
        "Q00_additive_four_site_onehot_logistic":p_add,
        "Q00_full_joint_256_state_logistic":p_joint,
        **mps
    }
    results={
        "experiment_id":"QFLOW-Q09-TENSOR-TRAIN-001",
        "symbol":"BTCUSDT",
        "source":"Binance Vision USD-M 5m klines + fundingRate + daily metrics",
        "period":"2024-01-01 to 2026-06-30",
        "train_samples":int(train.sum()),
        "oos_samples":{str(yr):int(tests[yr].sum()) for yr in YEARS},
        "horizon_hours":4,"decision_interval_bars":STEP,"physical_sites":SITES,
        "physical_dimension":PHYSICAL,"quantile_cutpoints_2024":cuts.tolist(),
        "tt_parameter_counts":{str(rank):sum(int(np.prod(s)) for s in core_shapes(rank)) for rank in RANKS},
        "full_joint_logistic_parameter_count":256*3,
        "additive_logistic_parameter_count":16*3,
        "tt_training":mps_info,"models":{},
        "limitations":[
            "Quantile cutpoints learned on 2024 only and held fixed OOS.",
            "The TT model is a classical low-rank tensor parameterization; no quantum hardware.",
            "Only four derived 5m evidence channels; no incremental L2 order-book events.",
            "Fixed TK10 markout subtraction is not a fill/spread/impact simulator."
        ]
    }
    for name,p in models.items():
        results["models"][name]={}
        for yr in YEARS:
            results["models"][name][str(yr)]=q34.evaluate(name,p[slices[yr]],y_oos[yr],r_oos[yr],dates_oos[yr])
    results["preliminary_verdict"]="INCONCLUSIVE unless TT ranks beat both additive and full-joint controls on both OOS years, converge reliably and improve cost-aware markout."
    Path("qflow_q09_tensor_train_summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(results,indent=2,allow_nan=False),flush=True)
    print("SAVED qflow_q09_tensor_train_summary.json",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
