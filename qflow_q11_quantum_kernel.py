#!/usr/bin/env python3
"""Q11 exact four-qubit quantum-kernel classifier vs classical SVMs.

The feature map is simulated exactly with 16-component statevectors on a
classical CPU. Four market evidence channels are encoded as local Z phases
plus nearest-neighbour ZZ entangling phases. The quantum kernel is
K(x,x') = |<phi(x)|phi(x')>|^2.

Same samples, labels and yearly splits are used for:
- Quantum statevector kernel SVC.
- Classical RBF SVC.
- Classical degree-2 polynomial SVC.
- Logistic regression baseline.
No quantum hardware is used; this is an exact small-qubit kernel experiment.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

import exp_h4_h5_btc as panel
import qflow_q03_q04_multiyear as q34

H=48
STEP=48
FLAT=5.0
FEE=10.0
YEARS=(2025,2026)
N_QUBITS=4
C_SVC=1.0

BITS=np.asarray([[int((i>>(3-j))&1) for j in range(N_QUBITS)] for i in range(16)],dtype=np.float64)
Z_EIGEN=1.0-2.0*BITS
ZZ_PAIRS=((0,1),(1,2),(2,3),(3,0))
LOCAL_SCALE=np.pi/2.0
ENTANGLE_SCALE=np.pi/4.0


def quantum_state(x:np.ndarray)->np.ndarray:
    """Normalized 4-qubit phase state with local Z and nearest-neighbour ZZ phases."""
    z=np.asarray(Z_EIGEN,dtype=np.float64)
    xx=np.tanh(np.asarray(x,dtype=np.float64))
    phase=LOCAL_SCALE*(z@xx)
    pair_strength=np.asarray([xx[a]*xx[b] for a,b in ZZ_PAIRS],dtype=np.float64)
    pair_eigen=np.asarray([z[:,a]*z[:,b] for a,b in ZZ_PAIRS],dtype=np.float64)
    phase+=ENTANGLE_SCALE*(pair_eigen.T@pair_strength)
    psi=np.exp(1j*phase)/4.0
    return psi.astype(np.complex128)


def statevectors(x:np.ndarray)->np.ndarray:
    return np.stack([quantum_state(row) for row in x],axis=0)


def quantum_kernel(xa:np.ndarray,xb:np.ndarray)->np.ndarray:
    pa=statevectors(xa)
    pb=statevectors(xb)
    overlap=pa.conj()@pb.T
    return np.abs(overlap)**2


def align_svc(raw:np.ndarray,classes:np.ndarray)->np.ndarray:
    out=np.full((len(raw),3),1e-9,dtype=np.float64)
    for j,c in enumerate(classes):
        out[:,int(c)]=raw[:,j]
    out/=out.sum(axis=1,keepdims=True)
    return out


def kernel_svc(train_kernel:np.ndarray,test_kernel:np.ndarray,y_train:np.ndarray)->tuple[np.ndarray,dict]:
    model=SVC(C=C_SVC,kernel="precomputed",probability=True,random_state=17,
              decision_function_shape="ovr")
    model.fit(train_kernel,y_train)
    raw=model.predict_proba(test_kernel)
    return align_svc(raw,model.classes_),{
        "C":C_SVC,"support_vectors":int(len(model.support_)),
        "classes":model.classes_.astype(int).tolist(),
        "probability_calibration":"SVC internal Platt calibration on training data only"
    }


def self_test()->int:
    rng=np.random.default_rng(20261226)
    x=rng.normal(0,1,size=(24,4))
    psi=statevectors(x)
    assert psi.shape==(24,16)
    assert np.allclose(np.sum(np.abs(psi)**2,axis=1),1.0,atol=1e-12)
    k=quantum_kernel(x,x)
    assert np.allclose(k,k.T,atol=1e-12)
    assert np.allclose(np.diag(k),1.0,atol=1e-12)
    mineig=float(np.linalg.eigvalsh(k).min())
    assert mineig>=-1e-9
    cross=quantum_kernel(x[:7],x[7:])
    assert cross.shape==(7,17)
    assert np.isfinite(cross).all()
    print(json.dumps({
        "self_test":"PASS","qubits":N_QUBITS,"statevector_dimension":16,
        "state_norm":"PASS","kernel_symmetry":"PASS","kernel_diagonal":"PASS",
        "kernel_min_eigenvalue":mineig,"cross_kernel_shape":list(cross.shape)
    },indent=2),flush=True)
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
    keep=np.isfinite(fwd)&np.isfinite(entry[idx])&np.isfinite(raw[idx]).all(axis=1)
    idx,fwd=idx[keep],fwd[keep]
    sy=years[idx]
    dates=ts.iloc[idx].dt.strftime("%Y-%m-%d").to_numpy()
    y=np.ones(len(idx),dtype=np.int64)
    y[fwd< -FLAT]=0;y[fwd>FLAT]=2
    ends={yr:int(np.where(years==yr)[0][-1]) for yr in (2024,2025,2026)}
    train=(sy==2024)&(idx+H<=ends[2024])
    tests={yr:(sy==yr)&(idx+H<=ends[yr]) for yr in YEARS}
    if train.sum()<500 or any(m.sum()<200 for m in tests.values()):
        raise RuntimeError(f"Insufficient samples train={train.sum()} OOS={[(a,int(b.sum())) for a,b in tests.items()]}")
    scaler=StandardScaler().fit(raw[idx[train]])
    channel=q34.channel_scalars(scaler.transform(raw[idx]))
    tr_x=channel[train]
    te_x=np.vstack([channel[m] for m in tests.values()])
    ytr=y[train]
    print(f"[KERNEL] Building exact {N_QUBITS}-qubit feature states...",flush=True)
    Ktr=quantum_kernel(tr_x,tr_x)
    Kte=quantum_kernel(te_x,tr_x)
    min_eig=float(np.linalg.eigvalsh(0.5*(Ktr+Ktr.T)).min())
    if min_eig < -1e-8:
        raise RuntimeError(f"Quantum kernel is not PSD: min eigenvalue={min_eig}")
    p_q,svm_info=kernel_svc(Ktr,Kte,ytr)

    rb=SVC(C=C_SVC,kernel="rbf",gamma="scale",probability=True,random_state=17)
    rb.fit(tr_x,ytr)
    p_rbf=align_svc(rb.predict_proba(te_x),rb.classes_)
    poly=SVC(C=C_SVC,kernel="poly",degree=2,gamma="scale",coef0=1.0,
             probability=True,random_state=17)
    poly.fit(tr_x,ytr)
    p_poly=align_svc(poly.predict_proba(te_x),poly.classes_)
    p_lr=q34.fit_logistic(tr_x,ytr,te_x)

    slices,off={},0
    for yr in YEARS:
        cnt=int(tests[yr].sum());slices[yr]=slice(off,off+cnt);off+=cnt
    dates_oos={yr:dates[tests[yr]] for yr in YEARS}
    y_oos={yr:y[tests[yr]] for yr in YEARS}
    r_oos={yr:fwd[tests[yr]] for yr in YEARS}
    models={"Q11_exact_quantum_kernel_svc":p_q,
            "Q00_classical_rbf_svc":p_rbf,
            "Q00_classical_poly2_svc":p_poly,
            "Q00_logistic_regression":p_lr}
    res={
        "experiment_id":"QFLOW-Q11-QUANTUM-KERNEL-001",
        "symbol":"BTCUSDT","source":"Binance Vision USD-M BTCUSDT 5m klines + funding + daily metrics",
        "period":"2024-01-01 to 2026-06-30",
        "train_samples":int(train.sum()),
        "oos_samples":{str(yr):int(tests[yr].sum()) for yr in YEARS},
        "horizon_hours":4,"decision_interval_bars":STEP,"flat_band_bps":FLAT,
        "fee_rt_bps":FEE,"qubits":N_QUBITS,"statevector_dimension":16,
        "feature_map":"4 local Z phase encodings plus nearest-neighbour ZZ entanglement; exact statevector",
        "quantum_kernel_min_eigenvalue":min_eig,
        "quantum_kernel_train_shape":list(Ktr.shape),
        "quantum_kernel_test_shape":list(Kte.shape),
        "svc_info":svm_info,
        "models":{},
        "limitations":[
            "Exact classical simulation of a four-qubit feature map; no quantum hardware or shot noise.",
            "SVC probability uses internal training-only Platt calibration; calibration is not independently nested.",
            "The input is four derived 5m channels, not incremental L2 or event-time order.",
            "TK10 markout is fixed price-return subtraction, not a fill simulator."
        ]
    }
    for name,p in models.items():
        res["models"][name]={}
        for yr in YEARS:
            sl=slices[yr]
            res["models"][name][str(yr)]=q34.evaluate(name,p[sl],y_oos[yr],r_oos[yr],dates_oos[yr])
    res["verdict"]="INCONCLUSIVE until the exact quantum kernel improves calibration and cost-aware markout over both RBF and polynomial controls on both OOS years."
    Path("qflow_q11_quantum_kernel_summary.json").write_text(json.dumps(res,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(res,indent=2,allow_nan=False),flush=True)
    print("SAVED qflow_q11_quantum_kernel_summary.json",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
