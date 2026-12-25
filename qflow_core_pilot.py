#!/usr/bin/env python3
"""Q-FLOW core pilot: Q03 amplitudes, Q04 density matrix, Q05 coarse event sequence.

Research-only, BTCUSDT USD-M, Tardis 2026-07-01 dataset already in HF.
Primary label: 60-second forward midprice return, three classes:
  DOWN < -2 bps; FLAT [-2,+2] bps; UP > +2 bps.
Decision samples are 60 seconds apart; train labels end before the H1/H2 split.
This is a one-day feasibility pilot, NOT evidence of generalisation/profitability.

Q03: learned complex amplitudes with Born probabilities vs incoherent amplitudes,
     LogisticRegression, and a small parameter-budget MLP.
Q04: rolling mixed density matrix features vs raw and polynomial classical LR.
Q05: one-second time-ordered non-commuting Pauli updates vs within-window shuffled
     chronology, reversed operator-order sensitivity, and aggregate-feature LR.
The source is 1-second resampled; it cannot reveal true sub-second trade/book order.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SYMBOL = "BTCUSDT"
DATE = "2026-07-01"
HORIZON_S = 60
STEP_S = 60
FLAT_BAND_BPS = 2.0
TK10_BPS = 10.0
SPLIT_S = 43_200
CLASSES = [0, 1, 2]  # DOWN, FLAT, UP
GROUPS = {
    "flow": ["imb_trade_10s", "imb_trade_60s", "imb_trade_5m"],
    "book": ["microprice_bias_bps", "imb_L1", "imb_L5", "imb_L25"],
    "response": ["ret_past_10s", "ret_past_60s", "ret_past_5m"],
    "activity": ["bt_updates_10s", "liq_delta_60s", "oi_chg_60s", "bt_spread_bps_mean"],
}
FEATURES = [f for group in GROUPS.values() for f in group]
EPS = 1e-10


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def align_probabilities(proba: np.ndarray, model_classes: np.ndarray) -> np.ndarray:
    out = np.full((len(proba), 3), 1e-8, dtype=float)
    for j, c in enumerate(model_classes):
        out[:, int(c)] = proba[:, j]
    out /= out.sum(axis=1, keepdims=True)
    return out


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        mask = (conf >= edges[i]) & (conf < edges[i + 1] if i < bins - 1 else conf <= edges[i + 1])
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def score_model(name: str, p: np.ndarray, y: np.ndarray, returns_bps: np.ndarray) -> dict:
    p = np.clip(p, 1e-8, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    onehot = np.eye(3)[y]
    directional_conf = np.abs(p[:, 2] - p[:, 0])
    n_select = max(1, int(np.ceil(0.10 * len(y))))
    selected = np.argsort(directional_conf)[-n_select:]
    side = np.where(p[selected, 2] >= p[selected, 0], 1.0, -1.0)
    gross = float(np.mean(side * returns_bps[selected]))
    return {
        "model": name,
        "n_test": int(len(y)),
        "class_counts_test": {str(c): int((y == c).sum()) for c in CLASSES},
        "log_loss": float(log_loss(y, p, labels=CLASSES)),
        "multiclass_brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        "ece_top_confidence": expected_calibration_error(y, p),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)),
        "top10_directional_selection_n": int(n_select),
        "top10_gross_markout_bps": gross,
        "top10_simple_net_after_tk10_bps": gross - TK10_BPS,
        "warning": "Markout is from midprice; simple TK10 subtraction is not a fill/impact simulator."
    }


def group_scalars(z: np.ndarray) -> np.ndarray:
    """Map scaled base features to four bounded evidence-channel scalars."""
    cols = []
    cursor = 0
    for group in GROUPS.values():
        width = len(group)
        cols.append(np.tanh(np.mean(z[:, cursor:cursor + width], axis=1) / np.sqrt(width)))
        cursor += width
    return np.column_stack(cols)


def amplitude_probabilities(theta: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Born-rule probabilities from class x pathway positive amplitudes and phases."""
    pars = theta.reshape(3, 4, 4)
    u = pars[:, :, 0][None, :, :] + pars[:, :, 1][None, :, :] * s[:, None, :]
    q = pars[:, :, 2][None, :, :] + pars[:, :, 3][None, :, :] * s[:, None, :]
    a = np.logaddexp(0.0, np.clip(u, -20, 20)) + 1e-5
    phi = np.pi * np.tanh(q)
    comp = a * np.exp(1j * phi)
    alpha = comp.sum(axis=2)
    r = np.abs(alpha) ** 2 + EPS
    return r / r.sum(axis=1, keepdims=True)


def amplitude_objective(theta: np.ndarray, s: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    pars = theta.reshape(3, 4, 4)
    u = pars[:, :, 0][None, :, :] + pars[:, :, 1][None, :, :] * s[:, None, :]
    q = pars[:, :, 2][None, :, :] + pars[:, :, 3][None, :, :] * s[:, None, :]
    sig = expit(np.clip(u, -20, 20))
    a = np.logaddexp(0.0, np.clip(u, -20, 20)) + 1e-5
    tq = np.tanh(q)
    phi = np.pi * tq
    e = np.exp(1j * phi)
    alpha = (a * e).sum(axis=2)
    r = np.abs(alpha) ** 2 + EPS
    total = r.sum(axis=1, keepdims=True)
    prob = r / total
    row = np.arange(len(y))
    loss = -np.log(prob[row, y]).mean()

    dldr = np.repeat(1.0 / total, 3, axis=1)
    dldr[row, y] -= 1.0 / r[row, y]
    dldr /= len(y)

    dr_da = 2.0 * np.real(np.conj(alpha)[:, :, None] * e)
    dr_dphi = 2.0 * np.real(np.conj(alpha)[:, :, None] * (1j * a * e))
    dl_da = dldr[:, :, None] * dr_da
    dl_dphi = dldr[:, :, None] * dr_dphi

    grad = np.zeros((3, 4, 4), dtype=float)
    grad[:, :, 0] = np.sum(dl_da * sig, axis=0)
    grad[:, :, 1] = np.sum(dl_da * sig * s[:, None, :], axis=0)
    dphi_dq = np.pi * (1.0 - tq ** 2)
    dl_dq = dl_dphi * dphi_dq
    grad[:, :, 2] = np.sum(dl_dq, axis=0)
    grad[:, :, 3] = np.sum(dl_dq * s[:, None, :], axis=0)

    reg = 1e-3
    loss += reg * float(np.sum(pars[:, :, [1, 3]] ** 2))
    grad[:, :, 1] += 2 * reg * pars[:, :, 1]
    grad[:, :, 3] += 2 * reg * pars[:, :, 3]
    return float(loss), grad.ravel()


def incoherent_probabilities(theta: np.ndarray, s: np.ndarray) -> np.ndarray:
    pars = theta.reshape(3, 4, 2)
    u = pars[:, :, 0][None, :, :] + pars[:, :, 1][None, :, :] * s[:, None, :]
    a = np.logaddexp(0.0, np.clip(u, -20, 20)) + 1e-5
    r = np.sum(a ** 2, axis=2) + EPS
    return r / r.sum(axis=1, keepdims=True)


def incoherent_objective(theta: np.ndarray, s: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    pars = theta.reshape(3, 4, 2)
    u = pars[:, :, 0][None, :, :] + pars[:, :, 1][None, :, :] * s[:, None, :]
    sig = expit(np.clip(u, -20, 20))
    a = np.logaddexp(0.0, np.clip(u, -20, 20)) + 1e-5
    r = np.sum(a ** 2, axis=2) + EPS
    total = r.sum(axis=1, keepdims=True)
    prob = r / total
    row = np.arange(len(y))
    loss = -np.log(prob[row, y]).mean()
    dldr = np.repeat(1.0 / total, 3, axis=1)
    dldr[row, y] -= 1.0 / r[row, y]
    dldr /= len(y)
    dl_da = dldr[:, :, None] * 2.0 * a
    grad = np.zeros((3, 4, 2), dtype=float)
    grad[:, :, 0] = np.sum(dl_da * sig, axis=0)
    grad[:, :, 1] = np.sum(dl_da * sig * s[:, None, :], axis=0)
    reg = 1e-3
    loss += reg * float(np.sum(pars[:, :, 1] ** 2))
    grad[:, :, 1] += 2 * reg * pars[:, :, 1]
    return float(loss), grad.ravel()


def fit_amplitude_models(s_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(20261226)
    theta0 = rng.normal(0.0, 0.04, size=3 * 4 * 4)
    opt = minimize(
        lambda th: amplitude_objective(th, s_train, y_train),
        theta0, jac=True, method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-9, "maxls": 30}
    )
    th_i0 = rng.normal(0.0, 0.04, size=3 * 4 * 2)
    opt_i = minimize(
        lambda th: incoherent_objective(th, s_train, y_train),
        th_i0, jac=True, method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-9, "maxls": 30}
    )
    return opt.x, opt_i.x, {
        "coherent_optimizer_success": bool(opt.success),
        "coherent_optimizer_message": str(opt.message),
        "coherent_final_train_loss": float(opt.fun),
        "coherent_iterations": int(opt.nit),
        "incoherent_optimizer_success": bool(opt_i.success),
        "incoherent_optimizer_message": str(opt_i.message),
        "incoherent_final_train_loss": float(opt_i.fun),
        "incoherent_iterations": int(opt_i.nit),
        "coherent_parameter_count": int(theta0.size),
        "incoherent_parameter_count": int(th_i0.size),
    }


def density_features(group_grid: np.ndarray, sample_idx: np.ndarray, window: int = 10) -> tuple[np.ndarray, dict]:
    base_phase = np.array([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi])
    tanh_s = np.tanh(group_grid)
    amp = 1.0 + 0.30 * np.abs(tanh_s)
    phase = base_phase[None, :] + np.pi * tanh_s
    psi = amp * np.exp(1j * phase)
    psi /= np.linalg.norm(psi, axis=1, keepdims=True) + EPS

    out = []
    purities = []
    entropies = []
    coherences = []
    for t in sample_idx:
        lo = max(0, int(t) - window + 1)
        states = psi[lo:int(t) + 1]
        rho = np.einsum("ni,nj->ij", states, np.conj(states)) / max(1, len(states))
        vals = np.linalg.eigvalsh(rho).real
        vals = np.clip(vals, 0.0, 1.0)
        vals /= vals.sum() + EPS
        entropy = -float(np.sum(vals * np.log(vals + EPS)))
        purity = float(np.trace(rho @ rho).real)
        coherence = float(np.sum(np.abs(rho - np.diag(np.diag(rho)))) )
        feat = list(np.diag(rho).real)
        for i in range(4):
            for j in range(i + 1, 4):
                feat.extend([float(rho[i, j].real), float(rho[i, j].imag)])
        feat.extend([entropy, purity, coherence])
        out.append(feat)
        purities.append(purity)
        entropies.append(entropy)
        coherences.append(coherence)
    return np.asarray(out, dtype=float), {
        "window_seconds": int(window),
        "mean_entropy": float(np.mean(entropies)),
        "mean_purity": float(np.mean(purities)),
        "mean_coherence": float(np.mean(coherences)),
    }


def pauli_sequence_features(group_grid: np.ndarray, sample_idx: np.ndarray, rng_seed: int | None = None,
                            reverse_operator_order: bool = False) -> np.ndarray:
    """Coarse 1-second sequence encoding. Within-second trade/book order is NOT observed."""
    rng = np.random.default_rng(rng_seed) if rng_seed is not None else None
    output = []
    identity = np.eye(2, dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    initial = np.array([1.0, 0.0], dtype=complex)
    for t in sample_idx:
        lo = max(0, int(t) - 59)
        window = group_grid[lo:int(t) + 1]
        if rng is not None:
            order = rng.permutation(len(window))
            window = window[order]
        state = initial.copy()
        comm_norms = []
        for row in window:
            theta_f = 0.25 * np.tanh(row[0])
            theta_b = 0.25 * np.tanh(row[1])
            uf = np.cos(theta_f) * identity - 1j * np.sin(theta_f) * sx
            ub = np.cos(theta_b) * identity - 1j * np.sin(theta_b) * sz
            comm_norms.append(float(np.linalg.norm(ub @ uf - uf @ ub, ord="fro")))
            if reverse_operator_order:
                state = uf @ (ub @ state)
            else:
                state = ub @ (uf @ state)
        # Bloch coordinates; pure-state norm is preserved by unitary updates.
        rho01 = state[0] * np.conj(state[1])
        bloch_x = 2.0 * float(rho01.real)
        bloch_y = -2.0 * float(rho01.imag)
        bloch_z = float(abs(state[0]) ** 2 - abs(state[1]) ** 2)
        output.append([bloch_x, bloch_y, bloch_z, float(np.mean(comm_norms))])
    return np.asarray(output, dtype=float)


def fit_lr_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, c: float = 0.2) -> np.ndarray:
    scaler = StandardScaler()
    xs = scaler.fit_transform(X_train)
    xt = scaler.transform(X_test)
    model = LogisticRegression(C=c, max_iter=1000, class_weight=None, random_state=7)
    model.fit(xs, y_train)
    return align_probabilities(model.predict_proba(xt), model.classes_)


def add_prediction(predictions: list[dict], name: str, p: np.ndarray, y_test: np.ndarray,
                   ret_test: np.ndarray, sample_idx: np.ndarray, test_idx: np.ndarray) -> dict:
    metrics = score_model(name, p, y_test, ret_test)
    for j, i in enumerate(test_idx):
        predictions.append({
            "sample_second": int(sample_idx[i]),
            "model": name,
            "y_true": int(y_test[j]),
            "return_bps": float(ret_test[j]),
            "p_down": float(p[j, 0]),
            "p_flat": float(p[j, 1]),
            "p_up": float(p[j, 2]),
        })
    return metrics


def self_test() -> int:
    rng = np.random.default_rng(20261226)
    s = rng.normal(size=(24, 4))
    y = np.tile(np.array([0, 1, 2]), 8)
    theta = rng.normal(0.0, 0.08, size=3 * 4 * 4)
    loss, grad = amplitude_objective(theta, s, y)
    assert np.isfinite(loss) and np.isfinite(grad).all()

    # Finite-difference check for representative amplitude and phase parameters.
    checked = [0, 1, 2, 3, 7, 18, 35, 47]
    max_err = 0.0
    for j in checked:
        step = 1e-6
        plus = theta.copy()
        minus = theta.copy()
        plus[j] += step
        minus[j] -= step
        lp = amplitude_objective(plus, s, y)[0]
        lm = amplitude_objective(minus, s, y)[0]
        numeric = (lp - lm) / (2 * step)
        max_err = max(max_err, abs(numeric - grad[j]) / (1.0 + abs(numeric)))
    if max_err > 2e-4:
        raise AssertionError(f"Amplitude gradient finite-difference error too high: {max_err}")

    theta_i = rng.normal(0.0, 0.08, size=3 * 4 * 2)
    loss_i, grad_i = incoherent_objective(theta_i, s, y)
    assert np.isfinite(loss_i) and np.isfinite(grad_i).all()
    for probs in [amplitude_probabilities(theta, s), incoherent_probabilities(theta_i, s)]:
        assert np.isfinite(probs).all()
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-9)
        assert (probs >= 0).all()

    theta_fit, theta_incoherent, opt_info = fit_amplitude_models(s, y)
    assert np.isfinite(amplitude_probabilities(theta_fit, s)).all()
    assert np.isfinite(incoherent_probabilities(theta_incoherent, s)).all()
    assert np.isfinite(opt_info["coherent_final_train_loss"])
    assert np.isfinite(opt_info["incoherent_final_train_loss"])

    group_grid = rng.normal(size=(180, 4))
    idx = np.array([60, 90, 120, 150])
    rho, stats = density_features(group_grid, idx, window=10)
    assert rho.shape == (len(idx), 19)
    assert np.isfinite(rho).all()
    assert np.allclose(rho[:, :4].sum(axis=1), 1.0, atol=1e-7)
    assert 0.0 <= stats["mean_purity"] <= 1.0 + 1e-7
    assert stats["mean_entropy"] >= -1e-8

    ordered = pauli_sequence_features(group_grid, idx)
    reverse = pauli_sequence_features(group_grid, idx, reverse_operator_order=True)
    shuffled = pauli_sequence_features(group_grid, idx, rng_seed=19)
    assert ordered.shape == reverse.shape == shuffled.shape == (len(idx), 4)
    assert np.isfinite(ordered).all() and np.isfinite(reverse).all() and np.isfinite(shuffled).all()
    if np.allclose(ordered, reverse, atol=1e-10):
        raise AssertionError("Non-commuting operator order produced no state difference on synthetic input.")

    print(json.dumps({
        "self_test": "PASS",
        "amplitude_gradient_max_relative_error": max_err,
        "born_probability_normalization": "PASS",
        "density_matrix_feature_shape": list(rho.shape),
        "density_matrix_purity": stats["mean_purity"],
        "ordered_vs_reversed_state_max_difference": float(np.max(np.abs(ordered - reverse))),
        "ordered_vs_shuffled_state_max_difference": float(np.max(np.abs(ordered - shuffled)))
    }, indent=2), flush=True)
    return 0


def main() -> int:
    if "--self-test" in sys.argv:
        return self_test()

    import phase1_btcusdt_l2_audit as p1

    cache = Path("tardis_qflow_core_cache")
    cache.mkdir(parents=True, exist_ok=True)
    kinds = ["trades", "book_snapshot_25", "book_ticker", "liquidations", "derivative_ticker"]
    paths = {k: p1.dl(k, cache) for k in kinds}

    tdf = p1.load_trades_1s(paths["trades"])
    bdf = p1.load_book_snapshot_25_1s(paths["book_snapshot_25"])
    bt = p1.load_book_ticker_1s(paths["book_ticker"])
    liq = p1.load_liquidations_1s(paths["liquidations"])
    deriv = p1.load_derivative_ticker_1s(paths["derivative_ticker"])
    df = pd.concat([tdf, bdf, bt, liq, deriv], axis=1)
    df, _ = p1.build_features(df)
    df["fwd_60s"] = (df["mid"].shift(-HORIZON_S) / df["mid"] - 1.0) * 1e4

    # One point every 60 seconds -> labels do not overlap within each split.
    sample_idx = np.arange(600, p1.N_SEC - HORIZON_S, STEP_S, dtype=int)
    returns = df["fwd_60s"].to_numpy(float)[sample_idx]
    x_frame = df[FEATURES]
    x_all = x_frame.to_numpy(dtype=float)
    valid = np.isfinite(returns) & np.isfinite(x_all[sample_idx]).all(axis=1)
    sample_idx = sample_idx[valid]
    returns = returns[valid]

    y = np.ones(len(sample_idx), dtype=int)
    y[returns < -FLAT_BAND_BPS] = 0
    y[returns > FLAT_BAND_BPS] = 2

    train_mask = (sample_idx + HORIZON_S) <= SPLIT_S
    test_mask = sample_idx >= SPLIT_S
    if train_mask.sum() < 150 or test_mask.sum() < 150:
        raise RuntimeError(f"Insufficient samples after point-in-time filtering: train={train_mask.sum()} test={test_mask.sum()}")
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]
    y_train, y_test = y[train_mask], y[test_mask]
    ret_test = returns[test_mask]
    X_train_raw = x_all[sample_idx[train_mask]]
    X_test_raw = x_all[sample_idx[test_mask]]

    scaler_all = StandardScaler().fit(X_train_raw)
    z_train = np.clip(scaler_all.transform(X_train_raw), -6, 6)
    z_test = np.clip(scaler_all.transform(X_test_raw), -6, 6)
    z_grid = np.nan_to_num(np.clip(scaler_all.transform(np.nan_to_num(x_all, nan=0.0, posinf=0.0, neginf=0.0)), -6, 6))
    # Re-standardizing missing rows is only for sequence windows at early timestamps;
    # decisions begin after 600 seconds. Record NaN count explicitly.
    s_train = group_scalars(z_train)
    s_test = group_scalars(z_test)
    s_grid = group_scalars(z_grid)

    pred_rows: list[dict] = []
    results: dict[str, dict] = {}
    results["data_quality"] = {
        "symbol": SYMBOL,
        "date": DATE,
        "source_streams": kinds,
        "files": {
            k: {"size_bytes": int(paths[k].stat().st_size), "sha256": sha256_file(paths[k])}
            for k in kinds
        },
        "decision_horizon_seconds": HORIZON_S,
        "sample_interval_seconds": STEP_S,
        "train_split": "first 12 UTC hours; training label endpoint <= 12:00 UTC",
        "test_split": "second 12 UTC hours",
        "train_samples": int(train_mask.sum()),
        "test_samples": int(test_mask.sum()),
        "class_counts_train": {str(c): int((y_train == c).sum()) for c in CLASSES},
        "class_counts_test": {str(c): int((y_test == c).sum()) for c in CLASSES},
        "flat_band_bps": FLAT_BAND_BPS,
        "tk10_round_trip_bps": TK10_BPS,
        "feature_names": FEATURES,
        "feature_groups": list(GROUPS.keys()),
        "missing_feature_rows_at_sample_times": int((~np.isfinite(x_all[sample_idx])).any(axis=1).sum()),
        "limitations": [
            "One UTC day only; H1/H2 is exploratory, not a sealed multi-day holdout.",
            "book_snapshot_25 is shallow near-touch depth, not incremental_book_L2.",
            "Data is resampled to one second; sub-second trade/book event chronology is unavailable.",
            "The simple TK10 net markout subtracts a fee assumption from midprice returns and is not an execution simulator.",
            "Forward outcomes are labels only and are not passed to model features."
        ]
    }

    # Q00 reference models.
    p_lr = fit_lr_predict(X_train_raw, y_train, X_test_raw, c=0.2)
    results["Q00_logistic_raw_features"] = add_prediction(
        pred_rows, "Q00_logistic_raw_features", p_lr, y_test, ret_test,
        sample_idx, test_idx
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp = MLPClassifier(hidden_layer_sizes=(3,), alpha=0.05, max_iter=1200,
                            random_state=7, early_stopping=False, solver="lbfgs")
        mlp.fit(z_train, y_train)
    p_mlp = align_probabilities(mlp.predict_proba(z_test), mlp.classes_)
    results["Q00_parameter_matched_mlp"] = add_prediction(
        pred_rows, "Q00_parameter_matched_mlp", p_mlp, y_test, ret_test,
        sample_idx, test_idx
    )
    results["Q00_parameter_matched_mlp"]["parameter_count_approx"] = int(
        (z_train.shape[1] + 1) * 3 + (3 + 1) * 3
    )

    # Q03 complex amplitudes vs incoherent sum of pathway intensities.
    opt_c, opt_i, opt_info = fit_amplitude_models(s_train, y_train)
    p_amp = amplitude_probabilities(opt_c, s_test)
    p_inc = incoherent_probabilities(opt_i, s_test)
    results["Q03_complex_amplitude_interference"] = add_prediction(
        pred_rows, "Q03_complex_amplitude_interference", p_amp, y_test, ret_test,
        sample_idx, test_idx
    )
    results["Q03_incoherent_amplitude_ablation"] = add_prediction(
        pred_rows, "Q03_incoherent_amplitude_ablation", p_inc, y_test, ret_test,
        sample_idx, test_idx
    )
    results["Q03_training"] = opt_info
    amp_pars = opt_c.reshape(3, 4, 4)
    amp_u = amp_pars[:, :, 0][None, :, :] + amp_pars[:, :, 1][None, :, :] * s_test[:, None, :]
    amp_q = amp_pars[:, :, 2][None, :, :] + amp_pars[:, :, 3][None, :, :] * s_test[:, None, :]
    amp_a = np.logaddexp(0.0, np.clip(amp_u, -20, 20)) + 1e-5
    amp_e = np.exp(1j * np.pi * np.tanh(amp_q))
    amp_alpha = (amp_a * amp_e).sum(axis=2)
    incoherent_intensity = np.sum(amp_a ** 2, axis=2)
    coherent_intensity = np.abs(amp_alpha) ** 2
    results["Q03_training"]["phase_interference_term_mean_abs_relative"] = float(
        np.mean(np.abs(coherent_intensity - incoherent_intensity) /
                (np.sum(incoherent_intensity, axis=1, keepdims=True) + EPS))
    )
    results["Q03_training"]["caveat"] = (
        "Amplitude phases are learned as a classical parameterization. This is quantum-inspired probability, "
        "not physical quantum market behaviour or a quantum-computer result."
    )

    # Q04 mixed density matrices from a rolling ensemble of four channel states.
    rho_all, rho_stats = density_features(s_grid, sample_idx, window=10)
    rho_train, rho_test = rho_all[train_mask], rho_all[test_mask]
    p_rho = fit_lr_predict(rho_train, y_train, rho_test, c=0.2)
    results["Q04_density_matrix_features"] = add_prediction(
        pred_rows, "Q04_density_matrix_features", p_rho, y_test, ret_test,
        sample_idx, test_idx
    )
    poly = PolynomialFeatures(degree=2, include_bias=False)
    poly_train = poly.fit_transform(s_train)
    poly_test = poly.transform(s_test)
    p_poly = fit_lr_predict(poly_train, y_train, poly_test, c=0.2)
    results["Q04_classical_quadratic_interaction_control"] = add_prediction(
        pred_rows, "Q04_classical_quadratic_interaction_control", p_poly, y_test, ret_test,
        sample_idx, test_idx
    )
    results["Q04_state_statistics"] = rho_stats

    # Q05 non-commuting event-operator sequence on 1-second buckets.
    seq_ordered = pauli_sequence_features(s_grid, sample_idx)
    seq_reversed = pauli_sequence_features(s_grid, sample_idx, reverse_operator_order=True)
    p_seq = fit_lr_predict(seq_ordered[train_mask], y_train, seq_ordered[test_mask], c=0.2)
    p_rev = fit_lr_predict(seq_reversed[train_mask], y_train, seq_reversed[test_mask], c=0.2)
    results["Q05_ordered_operator_sequence"] = add_prediction(
        pred_rows, "Q05_ordered_operator_sequence", p_seq, y_test, ret_test,
        sample_idx, test_idx
    )
    results["Q05_reversed_operator_order_sensitivity"] = add_prediction(
        pred_rows, "Q05_reversed_operator_order_sensitivity", p_rev, y_test, ret_test,
        sample_idx, test_idx
    )
    seq_windows = np.stack([s_grid[int(t) - 59:int(t) + 1] for t in sample_idx], axis=0)
    seq_aggregate = np.column_stack([
        seq_windows[:, :, 0].mean(axis=1), seq_windows[:, :, 0].std(axis=1),
        seq_windows[:, :, 1].mean(axis=1), seq_windows[:, :, 1].std(axis=1),
    ])
    p_agg = fit_lr_predict(seq_aggregate[train_mask], y_train, seq_aggregate[test_mask], c=0.2)
    results["Q05_classical_sequence_aggregate_control"] = add_prediction(
        pred_rows, "Q05_classical_sequence_aggregate_control", p_agg, y_test, ret_test,
        sample_idx, test_idx
    )

    shuffled_scores = []
    for seed in [11, 23, 37, 51, 73]:
        seq_shuffled = pauli_sequence_features(s_grid, sample_idx, rng_seed=seed)
        p_shuf = fit_lr_predict(seq_shuffled[train_mask], y_train, seq_shuffled[test_mask], c=0.2)
        shuffled_scores.append(score_model(f"shuffle_seed_{seed}", p_shuf, y_test, ret_test))
    results["Q05_shuffled_order_control"] = {
        "repetitions": len(shuffled_scores),
        "log_loss_mean": float(np.mean([x["log_loss"] for x in shuffled_scores])),
        "log_loss_sd": float(np.std([x["log_loss"] for x in shuffled_scores], ddof=1)),
        "brier_mean": float(np.mean([x["multiclass_brier"] for x in shuffled_scores])),
        "brier_sd": float(np.std([x["multiclass_brier"] for x in shuffled_scores], ddof=1)),
        "top10_net_tk10_mean_bps": float(np.mean([x["top10_simple_net_after_tk10_bps"] for x in shuffled_scores])),
        "seed_results": shuffled_scores,
        "caveat": "Shuffle preserves paired flow/book values within each 60s window but destroys their 1s temporal order."
    }
    results["Q05_sequence_limitations"] = [
        "The stream grid is resampled to one second; order of trade and book events inside each second is not observed.",
        "The chosen flow-then-book operator order is a model convention, not a measured within-second event sequence.",
        "This tests inter-second chronology only; a full event-order claim requires incremental_book_L2 and original event timestamps."
    ]

    # Record raw metric comparisons and conservative verdicts.
    q03_gain = (
        results["Q03_complex_amplitude_interference"]["log_loss"]
        - results["Q03_incoherent_amplitude_ablation"]["log_loss"]
    )
    q03_vs_lr = (
        results["Q03_complex_amplitude_interference"]["log_loss"]
        - results["Q00_logistic_raw_features"]["log_loss"]
    )
    results["preliminary_verdicts"] = {
        "Q03": "INCONCLUSIVE: pilot only; coherent-vs-incoherent and classical controls recorded. Requires multi-day validation and parameter-matched ablation.",
        "Q04": "INCONCLUSIVE: one-day density-matrix feature-map pilot; compare with classical quadratic control and replicate on multiple days.",
        "Q05": "INCONCLUSIVE / COARSE-GRID ONLY: 1-second chronology tested; true event-order operators are blocked by loss of sub-second ordering."
    }
    results["comparative_deltas"] = {
        "Q03_logloss_coherent_minus_incoherent": float(q03_gain),
        "Q03_logloss_coherent_minus_logistic": float(q03_vs_lr),
        "Q04_logloss_density_minus_quadratic": float(
            results["Q04_density_matrix_features"]["log_loss"]
            - results["Q04_classical_quadratic_interaction_control"]["log_loss"]
        ),
        "Q05_logloss_ordered_minus_shuffle_mean": float(
            results["Q05_ordered_operator_sequence"]["log_loss"]
            - results["Q05_shuffled_order_control"]["log_loss_mean"]
        )
    }
    results["metadata"] = {
        "experiment_id": "QFLOW-CORE-PILOT-001",
        "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
        "commit_sha": os.environ.get("GITHUB_SHA", "local"),
        "code_version": "qflow-core-pilot-v1",
        "created_utc": pd.Timestamp.utcnow().isoformat(),
        "source_prefix": os.environ.get("HF_PREFIX", "tardis_ws/2026-07-01"),
        "cost_model": "TK10=10 bps round-trip fixed assumption; not a fill simulator",
        "research_only": True
    }

    Path("qflow_core_pilot_summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame(pred_rows).to_csv("qflow_core_pilot_predictions.csv", index=False)
    print(json.dumps(results, indent=2, allow_nan=False), flush=True)
    print("SAVED qflow_core_pilot_summary.json and qflow_core_pilot_predictions.csv", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
