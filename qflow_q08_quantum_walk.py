#!/usr/bin/env python3
"""Q08 quantum-walk representation for BTCUSDT 5m market-state sequences.

A coined discrete-time quantum walk is simulated classically on a 31-node
periodic lattice with a two-state coin. Twelve 5m evidence vectors drive
position-dependent coin rotations and conditional left/right shifts. The
maximum 12-step displacement cannot wrap the 31-node ring.

Research contract matches Q03-Q06:
- 4h future return, next 5m open entry -> close at i+48.
- Sample every 48 bars, 2024 train, 2025/Jan-Jun 2026 OOS, year-boundary purge.
- DOWN < -5 bps, FLAT [-5,+5], UP > +5 bps; TK10=10 bps RT.
- Classical baselines: current channels, rolling mean/std/last and KMeans Markov regimes.
- Falsification: shuffled-time windows (5 seeds) and classical controls.
No incremental L2 or sub-second event ordering exists in this panel.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import exp_h4_h5_btc as panel
import qflow_q03_q04_multiyear as q34

H, STEP, WINDOW = 48, 48, 12
FLAT, FEE = 5.0, 10.0
YEARS = (2025, 2026)
SHUFFLES = (11, 23, 37, 51, 73)
N_POS = 31
CENTER = N_POS // 2
COIN_THETA_BASE = np.pi / 4.0
COIN_FLOW_SCALE = 0.22
COIN_PHASE_SCALE = np.pi / 2.0


def coin_unitary(flow: float, price_response: float, crowding: float, volatility: float) -> np.ndarray:
    theta = COIN_THETA_BASE + COIN_FLOW_SCALE * np.tanh(flow) * (1.0 + 0.15 * np.tanh(volatility))
    phi = COIN_PHASE_SCALE * np.tanh(price_response + 0.5 * crowding)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c, -np.exp(-1j * phi) * s],
        [np.exp(1j * phi) * s, c],
    ], dtype=np.complex128)


def walk_one_window(window: np.ndarray) -> tuple[np.ndarray, dict]:
    # Start at the neutral displacement node in a balanced coin superposition.
    psi = np.zeros((N_POS, 2), dtype=np.complex128)
    psi[CENTER, :] = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    norm_before = float(np.sum(np.abs(psi) ** 2))
    for row in window:
        u = coin_unitary(float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        rotated = psi @ u.T
        nxt = np.zeros_like(psi)
        # Coin 0 moves one node down; coin 1 moves one node up.
        # Ring shifts are exactly unitary; 12 steps cannot reach the wrap seam.
        nxt[:, 0] = np.roll(rotated[:, 0], -1)
        nxt[:, 1] = np.roll(rotated[:, 1], +1)
        psi = nxt
    prob_joint = np.abs(psi) ** 2
    prob_pos = prob_joint.sum(axis=1)
    prob_coin = prob_joint.sum(axis=0)
    displacement = np.arange(N_POS, dtype=np.float64) - CENTER
    mean = float(np.sum(prob_pos * displacement))
    second = float(np.sum(prob_pos * displacement ** 2))
    entropy = float(-np.sum(prob_pos * np.log(prob_pos + 1e-12)))
    coin_entropy = float(-np.sum(prob_coin * np.log(prob_coin + 1e-12)))
    # Mutual information between lattice position and coin direction.
    mi = 0.0
    for p in range(N_POS):
        for c in range(2):
            q = prob_joint[p, c]
            if q > 1e-12:
                mi += q * np.log(q / (prob_pos[p] * prob_coin[c] + 1e-12))
    feat = np.r_[prob_pos, prob_coin, mean, second, entropy, coin_entropy, mi]
    return feat.astype(np.float64), {
        "norm_before": norm_before,
        "norm_after": float(prob_joint.sum()),
        "probability_mass": float(prob_pos.sum()),
        "mean_displacement": mean,
        "position_entropy": entropy,
        "coin_position_mutual_information": float(mi),
    }


def walk_features(seqs: np.ndarray, shuffle_seed: int | None = None) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    out = np.empty((len(seqs), N_POS + 2 + 5), dtype=np.float64)
    norm = []
    entropy = []
    mi = []
    for i, seq in enumerate(seqs):
        if rng is not None:
            seq = seq[rng.permutation(len(seq))]
        out[i], st = walk_one_window(seq)
        norm.append(st["norm_after"])
        entropy.append(st["position_entropy"])
        mi.append(st["coin_position_mutual_information"])
    return out, {
        "position_nodes": N_POS,
        "coin_states": 2,
        "window_bars": WINDOW,
        "mean_norm_after": float(np.mean(norm)),
        "maximum_norm_error": float(np.max(np.abs(np.asarray(norm) - 1.0))),
        "mean_position_entropy": float(np.mean(entropy)),
        "mean_coin_position_mutual_information": float(np.mean(mi)),
        "feature_count": int(out.shape[1]),
    }


def markov_window_features(state_grid: np.ndarray, sample_idx: np.ndarray) -> np.ndarray:
    out = []
    for idx in sample_idx:
        states = state_grid[int(idx)-WINDOW+1:int(idx)+1]
        if len(states) != WINDOW or (states < 0).any():
            raise RuntimeError(f"Invalid Markov state window at {idx}")
        occupancy = np.bincount(states, minlength=3).astype(float) / WINDOW
        last = np.eye(3)[states[-1]]
        trans = np.zeros((3,3), dtype=float)
        for a,b in zip(states[:-1], states[1:]):
            trans[int(a),int(b)] += 1.0
        trans /= WINDOW-1
        out.append(np.r_[occupancy,last,trans.ravel()])
    return np.asarray(out, dtype=np.float64)


def rolling_control(seqs: np.ndarray) -> np.ndarray:
    return np.concatenate([seqs.mean(axis=1), seqs.std(axis=1), seqs[:, -1, :]], axis=1)


def self_test() -> int:
    # Coin matrix is unitary for broad synthetic inputs.
    for row in [(-1,-1,-1,-1), (0,0,0,0), (1,1,1,1)]:
        u = coin_unitary(*row)
        assert np.allclose(u.conj().T @ u, np.eye(2), atol=1e-10)
    rng = np.random.default_rng(20261226)
    w = rng.uniform(-0.8,0.8,size=(WINDOW,4))
    f1,s1 = walk_one_window(w)
    f2,s2 = walk_one_window(w[rng.permutation(WINDOW)])
    assert f1.shape == (N_POS+7,)
    assert abs(s1["norm_after"]-1.0) < 1e-10
    assert np.isfinite(f1).all()
    assert not np.allclose(f1,f2,atol=1e-8)
    assert np.all(f1[:N_POS] >= 0)
    print(json.dumps({
        "self_test":"PASS",
        "coin_unitary":"PASS",
        "walk_norm_preserved":s1["norm_after"],
        "position_probabilities_sum":float(f1[:N_POS].sum()),
        "time_order_changes_walk_state":"PASS",
        "mean_displacement":s1["mean_displacement"],
        "mutual_information":s1["coin_position_mutual_information"]
    },indent=2),flush=True)
    return 0


def main() -> int:
    import sys
    if "--self-test" in sys.argv:
        return self_test()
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
    window_ok=np.array([np.isfinite(raw[i-WINDOW+1:i+1]).all() for i in idx])
    keep=np.isfinite(fwd)&np.isfinite(entry[idx])&np.isfinite(raw[idx]).all(axis=1)&window_ok
    idx,fwd=idx[keep],fwd[keep]
    sample_year=years[idx]
    dates=ts.iloc[idx].dt.strftime("%Y-%m-%d").to_numpy()
    y=np.ones(len(idx),dtype=np.int64)
    y[fwd< -FLAT]=0
    y[fwd> FLAT]=2
    year_ends={yr:int(np.where(years==yr)[0][-1]) for yr in (2024,2025,2026)}
    train=(sample_year==2024)&(idx+H<=year_ends[2024])
    tests={yr:(sample_year==yr)&(idx+H<=year_ends[yr]) for yr in YEARS}
    if train.sum()<500 or any(m.sum()<200 for m in tests.values()):
        raise RuntimeError(f"Insufficient samples train={train.sum()} tests={[(k,int(v.sum())) for k,v in tests.items()]}")
    scaler=StandardScaler().fit(raw[idx[train]])
    full=np.full_like(raw,np.nan)
    valid=np.isfinite(raw).all(axis=1)
    full[valid]=np.clip(scaler.transform(raw[valid]),-6,6)
    channels=q34.channel_scalars(full)
    seqs=np.stack([channels[i-WINDOW+1:i+1] for i in idx])
    train_y=y[train]
    current=seqs[:,-1,:]
    rolling=rolling_control(seqs)
    p_current=q34.fit_logistic(current[train],train_y,np.vstack([current[m] for m in tests.values()]))
    p_rolling=q34.fit_logistic(rolling[train],train_y,np.vstack([rolling[m] for m in tests.values()]))

    walk,walk_stats=walk_features(seqs)
    p_walk=q34.fit_logistic(walk[train],train_y,np.vstack([walk[m] for m in tests.values()]))

    # Classical Markov regime-state control, clusters learned only in 2024.
    train_rows=(years==2024)&valid
    kmeans=KMeans(n_clusters=3,n_init=10,random_state=17).fit(full[train_rows])
    state_grid=np.full(n,-1,dtype=np.int64)
    state_grid[valid]=kmeans.predict(full[valid])
    mk=markov_window_features(state_grid,idx)
    p_mk=q34.fit_logistic(mk[train],train_y,np.vstack([mk[m] for m in tests.values()]))

    shuffle_models=[]
    for seed in SHUFFLES:
        wf,_=walk_features(seqs,shuffle_seed=seed)
        shuffle_models.append(q34.fit_logistic(wf[train],train_y,np.vstack([wf[m] for m in tests.values()])))

    slices,off={},0
    for yr in YEARS:
        count=int(tests[yr].sum());slices[yr]=slice(off,off+count);off+=count
    dates_oos={yr:dates[tests[yr]] for yr in YEARS}
    y_oos={yr:y[tests[yr]] for yr in YEARS}
    r_oos={yr:fwd[tests[yr]] for yr in YEARS}
    models={
        "Q00_current_channels":p_current,
        "Q00_rolling_mean_std_last":p_rolling,
        "Q06_markov_regime_control":p_mk,
        "Q08_quantum_walk":p_walk,
    }
    results={
        "experiment_id":"QFLOW-Q08-WALK-001",
        "symbol":"BTCUSDT",
        "source":"Binance Vision USD-M 5m klines + fundingRate + daily metrics",
        "period":"2024-01-01 to 2026-06-30",
        "train_samples":int(train.sum()),
        "oos_samples":{str(yr):int(tests[yr].sum()) for yr in YEARS},
        "horizon_hours":4,
        "window_bars":WINDOW,
        "lattice_nodes":N_POS,
        "coin_states":2,
        "theta_base":float(COIN_THETA_BASE),
        "flow_rotation_scale":float(COIN_FLOW_SCALE),
        "phase_scale":float(COIN_PHASE_SCALE),
        "fee_rt_bps":FEE,
        "year_boundary_purge":True,
        "walk_state_diagnostics":walk_stats,
        "models":{},
        "q08_shuffled_time_control":{},
        "limitations":[
            "Derived 5m channels only; no actual L2 add/cancel/replenishment events.",
            "Quantum walk is a classical simulation of a unitary coined walk.",
            "12-bar time sequence is coarse; not sub-second trade/book ordering.",
            "TK10 is fixed price-markout subtraction, not a fill simulator."
        ]
    }
    for name,p in models.items():
        results["models"][name]={}
        for yr in YEARS:
            sl=slices[yr]
            results["models"][name][str(yr)]=q34.evaluate(name,p[sl],y_oos[yr],r_oos[yr],dates_oos[yr])
    for yr in YEARS:
        scores=[]
        for p in shuffle_models:
            scores.append(q34.evaluate("Q08_shuffled_walk",p[slices[yr]],y_oos[yr],r_oos[yr],dates_oos[yr]))
        results["q08_shuffled_time_control"][str(yr)]={
            "log_loss_mean":float(np.mean([x["log_loss"] for x in scores])),
            "log_loss_sd":float(np.std([x["log_loss"] for x in scores],ddof=1)),
            "brier_mean":float(np.mean([x["multiclass_brier"] for x in scores])),
            "brier_sd":float(np.std([x["multiclass_brier"] for x in scores],ddof=1)),
            "top10_net_mean":float(np.mean([x["top10_simple_net_tk10_bps"] for x in scores])),
            "top10_net_sd":float(np.std([x["top10_simple_net_tk10_bps"] for x in scores],ddof=1)),
            "seed_results":scores
        }
    results["verdict"]="INCONCLUSIVE until the walk beats Markov, rolling-feature and shuffled-time controls on both OOS years and improves after-cost markout."
    Path("qflow_q08_walk_summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(results,indent=2,allow_nan=False),flush=True)
    print("SAVED qflow_q08_walk_summary.json",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
