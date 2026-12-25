#!/usr/bin/env python3
"""Multi-year Q03 complex-amplitude and Q04 density-matrix challenger tests.

Source panel is the existing Binance Vision BTCUSDT USD-M 5-minute panel
from exp_h4_h5_btc.py (2024-01-01 through 2026-06-30).
No incremental order-book L2 is in this panel. This is a derived state/flow
representation test, not a complete order-book microstructure test.

Evaluation contract:
- Features available at close of bar i.
- Enter at next bar open (i+1); exit at close of bar i+48 (4 hours later).
- 4-hour decisions every 48 bars, so labels/positions do not overlap.
- 2024 only for training; last 48 bars of 2024 purged so labels end in 2024.
- 2025 and Jan-Jun 2026 are separate OOS years.
- Three classes: DOWN (< -5 bps), FLAT ([-5,+5] bps), UP (> +5 bps).
- TK10 = fixed 10 bps round-trip fee; markout is mid/price-based, not a fill simulator.

Q03:
- Four evidence channels: trade imbalance, price response, OI/funding crowding,
  volatility regime.
- Coherent complex amplitudes/Born rule (48 parameters) vs incoherent intensity
  ablation (24), logistic regression on same four channels, and parameter-matched
  MLP (4 -> 6 -> 3 = 51 parameters).
- Additional logistic baseline on all 11 underlying features.

Q04:
- Rolling mixed density matrix from the last 12 five-minute channel states.
- Compare against current-channel logistic, polynomial feature logistic,
  and rolling mean/std/last-state logistic on identical decision timestamps.

The quantum-inspired parameterization is classical CPU computation, not evidence
that markets are physical quantum systems and not a quantum-computer result.
"""
from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import exp_h4_h5_btc as panel
import qflow_core_pilot as core

SYMBOL = "BTCUSDT"
TK10_BPS = 10.0
HORIZON_BARS = 48
SAMPLE_STEP_BARS = 48
FLAT_BAND_BPS = 5.0
TRAIN_YEAR = 2024
TEST_YEARS = (2025, 2026)
WINDOW_BARS = 12
CLASSES = [0, 1, 2]  # DOWN, FLAT, UP

FEATURES = [
    "imb_15m", "imb_1h", "imb_4h",
    "ret_15m", "ret_1h", "ret_4h",
    "oi_chg_1h", "oi_chg_4h",
    "fund_z30d", "ls_z30d",
    "vol_ratio_4h",
]
GROUPS = {
    "trade_flow": ["imb_15m", "imb_1h", "imb_4h"],
    "price_response": ["ret_15m", "ret_1h", "ret_4h"],
    "crowding": ["oi_chg_1h", "oi_chg_4h", "fund_z30d", "ls_z30d"],
    "volatility": ["vol_ratio_4h"],
}


def channel_scalars(z: np.ndarray) -> np.ndarray:
    cols = []
    cursor = 0
    for names in GROUPS.values():
        width = len(names)
        cols.append(np.tanh(np.mean(z[:, cursor:cursor + width], axis=1) / np.sqrt(width)))
        cursor += width
    return np.column_stack(cols)


def align_probabilities(raw: np.ndarray, classes: np.ndarray) -> np.ndarray:
    out = np.full((len(raw), len(CLASSES)), 1e-8, dtype=np.float64)
    for j, c in enumerate(classes):
        out[:, int(c)] = raw[:, j]
    out /= out.sum(axis=1, keepdims=True)
    return out


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, c: float = 0.2) -> np.ndarray:
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(C=c, max_iter=1200, random_state=17)
    model.fit(scaler.transform(x_train), y_train)
    return align_probabilities(model.predict_proba(scaler.transform(x_test)), model.classes_)


def fit_amplitude_multi_start(s_train: np.ndarray, y_train: np.ndarray, starts: int = 5) -> tuple[np.ndarray, np.ndarray, dict]:
    best_coherent = None
    coherent_runs = []
    best_incoherent = None
    incoherent_runs = []
    for seed in range(20261226, 20261226 + starts):
        rng = np.random.default_rng(seed)
        th0 = rng.normal(0.0, 0.04, size=3 * 4 * 4)
        opt = minimize(
            lambda th: core.amplitude_objective(th, s_train, y_train),
            th0, jac=True, method="L-BFGS-B",
            options={"maxiter": 1200, "ftol": 1e-10, "maxls": 40},
        )
        rec = {
            "seed": int(seed),
            "success": bool(opt.success),
            "message": str(opt.message),
            "train_loss": float(opt.fun),
            "iterations": int(opt.nit),
        }
        coherent_runs.append(rec)
        if best_coherent is None or opt.fun < best_coherent.fun:
            best_coherent = opt

        th0_i = rng.normal(0.0, 0.04, size=3 * 4 * 2)
        opt_i = minimize(
            lambda th: core.incoherent_objective(th, s_train, y_train),
            th0_i, jac=True, method="L-BFGS-B",
            options={"maxiter": 1200, "ftol": 1e-10, "maxls": 40},
        )
        rec_i = {
            "seed": int(seed),
            "success": bool(opt_i.success),
            "message": str(opt_i.message),
            "train_loss": float(opt_i.fun),
            "iterations": int(opt_i.nit),
        }
        incoherent_runs.append(rec_i)
        if best_incoherent is None or opt_i.fun < best_incoherent.fun:
            best_incoherent = opt_i

    info = {
        "coherent_parameter_count": 48,
        "incoherent_parameter_count": 24,
        "parameter_matched_mlp_parameter_count": 51,
        "coherent_best_success": bool(best_coherent.success),
        "coherent_best_train_loss": float(best_coherent.fun),
        "coherent_runs": coherent_runs,
        "coherent_converged_runs": int(sum(x["success"] for x in coherent_runs)),
        "incoherent_best_success": bool(best_incoherent.success),
        "incoherent_best_train_loss": float(best_incoherent.fun),
        "incoherent_runs": incoherent_runs,
        "incoherent_converged_runs": int(sum(x["success"] for x in incoherent_runs)),
    }
    return best_coherent.x, best_incoherent.x, info


def fit_probability_mlp(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, dict]:
    scaler = StandardScaler().fit(x_train)
    model = MLPClassifier(
        hidden_layer_sizes=(6,), activation="tanh", alpha=0.05,
        solver="lbfgs", max_iter=1800, random_state=17,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(scaler.transform(x_train), y_train)
    return align_probabilities(model.predict_proba(scaler.transform(x_test)), model.classes_), {
        "parameter_count": int(sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)),
        "converged": bool(model.n_iter_ < model.max_iter),
        "iterations": int(model.n_iter_),
    }


def ece_multiclass(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    confidence = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for j in range(bins):
        mask = (confidence >= edges[j]) & (confidence < edges[j + 1] if j < bins - 1 else confidence <= edges[j + 1])
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def evaluate(name: str, p: np.ndarray, y: np.ndarray, returns: np.ndarray, dates: np.ndarray) -> dict:
    p = np.clip(p, 1e-8, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    onehot = np.eye(3)[y]
    conf = np.abs(p[:, 2] - p[:, 0])
    n_select = max(1, int(np.ceil(0.10 * len(y))))
    selected = np.argsort(conf)[-n_select:]
    side = np.where(p[selected, 2] >= p[selected, 0], 1.0, -1.0)
    selected_returns = side * returns[selected]
    gross = float(selected_returns.mean())
    daily = pd.DataFrame({"date": dates[selected], "gross": selected_returns}).groupby("date")["gross"].mean().to_numpy()
    rng = np.random.default_rng(20261226)
    boot = np.empty(3000, dtype=np.float64)
    for i in range(len(boot)):
        boot[i] = rng.choice(daily, size=len(daily), replace=True).mean()
    ci = np.quantile(boot, [0.025, 0.975]) if len(daily) else [float("nan"), float("nan")]
    return {
        "model": name,
        "n_test": int(len(y)),
        "class_counts": {str(c): int((y == c).sum()) for c in CLASSES},
        "log_loss": float(log_loss(y, p, labels=CLASSES)),
        "multiclass_brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        "ece": ece_multiclass(y, p),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)),
        "top10_n": int(n_select),
        "top10_gross_bps": gross,
        "top10_simple_net_tk10_bps": gross - TK10_BPS,
        "top10_daily_block_bootstrap_95pct_ci_gross_bps": [float(ci[0]), float(ci[1])],
        "top10_selected_days": int(len(daily)),
        "warning": "Price markout less fixed TK10 subtraction; no spread/market-impact/partial-fill simulator."
    }


def amplitude_interference_relative(theta: np.ndarray, s: np.ndarray) -> float:
    pars = theta.reshape(3, 4, 4)
    u = pars[:, :, 0][None, :, :] + pars[:, :, 1][None, :, :] * s[:, None, :]
    q = pars[:, :, 2][None, :, :] + pars[:, :, 3][None, :, :] * s[:, None, :]
    amplitudes = np.logaddexp(0.0, np.clip(u, -20, 20)) + 1e-5
    phases = np.pi * np.tanh(q)
    coherent = np.abs((amplitudes * np.exp(1j * phases)).sum(axis=2)) ** 2
    incoherent = np.sum(amplitudes ** 2, axis=2)
    return float(np.mean(np.abs(coherent - incoherent) / (np.sum(incoherent, axis=1, keepdims=True) + 1e-9)))


def density_window_summary(s_grid: np.ndarray, sample_idx: np.ndarray) -> np.ndarray:
    rows = []
    for idx in sample_idx:
        w = s_grid[int(idx) - WINDOW_BARS + 1:int(idx) + 1]
        rows.append(np.concatenate([w.mean(axis=0), w.std(axis=0), w[-1]]))
    return np.asarray(rows, dtype=np.float64)


def self_test() -> int:
    rng = np.random.default_rng(20261226)
    s = rng.normal(0.0, 0.5, size=(90, 4))
    y = np.tile(np.array([0, 1, 2]), 30)
    theta = rng.normal(0.0, 0.04, size=48)
    loss, grad = core.amplitude_objective(theta, s, y)
    assert np.isfinite(loss) and np.isfinite(grad).all()
    for j in [0, 1, 2, 3, 12, 24, 35, 47]:
        step = 1e-6
        a, b = theta.copy(), theta.copy()
        a[j] += step
        b[j] -= step
        num = (core.amplitude_objective(a, s, y)[0] - core.amplitude_objective(b, s, y)[0]) / (2 * step)
        assert abs(num - grad[j]) / (1.0 + abs(num)) < 2e-4
    p = core.amplitude_probabilities(theta, s)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-8)

    grid = rng.normal(0.0, 0.4, size=(200, 4))
    idx = np.array([20, 40, 80, 140])
    rho, stats = core.density_features(grid, idx, window=WINDOW_BARS)
    assert rho.shape == (4, 19)
    assert np.isfinite(rho).all()
    assert np.allclose(rho[:, :4].sum(axis=1), 1.0, atol=1e-7)
    assert 0.0 <= stats["mean_purity"] <= 1.0 + 1e-7
    ws = density_window_summary(grid, idx)
    assert ws.shape == (4, 12) and np.isfinite(ws).all()
    print(json.dumps({"self_test": "PASS", "amplitude_gradient": "PASS", "born_normalization": "PASS",
                      "density_trace": "PASS", "density_purity": stats["mean_purity"]}, indent=2))
    return 0


def main() -> int:
    import sys
    if "--self-test" in sys.argv:
        return self_test()

    print("[PANEL] Loading existing Binance Vision BTC 5m panel...", flush=True)
    df = panel.build_panel()
    n = len(df)
    missing = df[FEATURES].isna().any(axis=1).to_numpy()
    entry_open = df["entry_open"].to_numpy(np.float64)
    close = df["close"].to_numpy(np.float64)
    ts = pd.to_datetime(df["ts"], utc=True)
    years = df["year"].to_numpy(np.int64)

    # Every 48 bars = 4 hours. Features close at i; entry next-bar open; exit close i+48.
    first_aligned = ((1020 + SAMPLE_STEP_BARS - 1) // SAMPLE_STEP_BARS) * SAMPLE_STEP_BARS
    sample_idx = np.arange(first_aligned, n - HORIZON_BARS, SAMPLE_STEP_BARS, dtype=np.int64)
    fwd = (close[sample_idx + HORIZON_BARS] / entry_open[sample_idx] - 1.0) * 1e4
    x_raw = df[FEATURES].to_numpy(np.float64)
    valid_window = np.array([
        np.isfinite(x_raw[i - WINDOW_BARS + 1:i + 1]).all()
        for i in sample_idx
    ])
    valid = (
        np.isfinite(fwd)
        & np.isfinite(entry_open[sample_idx])
        & np.isfinite(x_raw[sample_idx]).all(axis=1)
        & valid_window
    )
    sample_idx = sample_idx[valid]
    fwd = fwd[valid]
    x = x_raw[sample_idx]
    sample_years = years[sample_idx]
    sample_dates = ts.iloc[sample_idx].dt.strftime("%Y-%m-%d").to_numpy()

    y = np.ones(len(sample_idx), dtype=np.int64)
    y[fwd < -FLAT_BAND_BPS] = 0
    y[fwd > FLAT_BAND_BPS] = 2

    year_ends = {yr: int(np.where(years == yr)[0][-1]) for yr in (2024, 2025, 2026)}
    train = (sample_years == TRAIN_YEAR) & (sample_idx + HORIZON_BARS <= year_ends[TRAIN_YEAR])
    test_masks = {
        yr: (sample_years == yr) & (sample_idx + HORIZON_BARS <= year_ends[yr])
        for yr in TEST_YEARS
    }
    if train.sum() < 500 or any(mask.sum() < 200 for mask in test_masks.values()):
        raise RuntimeError(f"Insufficient sample counts: train={train.sum()}, tests={[(yr,int(m.sum())) for yr,m in test_masks.items()]}")

    scaler = StandardScaler().fit(x[train])
    z_grid = np.zeros_like(x_raw, dtype=np.float64)
    full_valid = np.isfinite(x_raw).all(axis=1)
    z_grid[full_valid] = np.clip(scaler.transform(x_raw[full_valid]), -6, 6)
    s_all = channel_scalars(scaler.transform(x))
    s_grid = channel_scalars(z_grid)

    train_y = y[train]
    results: dict[str, dict] = {"metadata": {
        "experiment_id": "QFLOW-Q03-Q04-MULTIYEAR-001",
        "symbol": SYMBOL,
        "source": "Binance Vision USD-M 5m klines + fundingRate + daily metrics",
        "period": "2024-01-01 to 2026-06-30",
        "panel_rows": int(n),
        "decision_interval_bars": SAMPLE_STEP_BARS,
        "horizon_bars": HORIZON_BARS,
        "horizon_hours": 4,
        "entry_rule": "next 5-minute bar open",
        "exit_rule": "close of bar i+48",
        "feature_cutoff": "close of bar i",
        "train_year": 2024,
        "oos_years": [2025, 2026],
        "train_samples": int(train.sum()),
        "oos_samples": {str(yr): int(mask.sum()) for yr, mask in test_masks.items()},
        "purge": "Each yearly split excludes any sample whose 4h label exit would cross into the next calendar year",
        "nonoverlap": "sample every 48 5m bars; 4h forward labels do not overlap",
        "classes": {"0": "DOWN below -5 bps", "1": "FLAT from -5 to +5 bps", "2": "UP above +5 bps"},
        "feature_names": FEATURES,
        "feature_groups": GROUPS,
        "decision_samples_with_any_missing_raw_feature": int(missing[sample_idx].sum()) if len(sample_idx) else 0,
        "fee_rt_bps": TK10_BPS,
        "limitations": [
            "No incremental L2/order-book add-cancel events in this panel.",
            "Derived state uses price/quote-volume taker imbalance, open interest, funding, top-trader ratio and volatility.",
            "Funding/metrics are timestamp-aligned and forward-filled; upstream publication/event-time semantics not independently verified in this script.",
            "Fixed TK10 subtraction is not a fill/spread/impact simulator.",
            "2024 is training only; 2025 and 2026 are OOS but the 2026 period covers only January-June.",
        ],
    }}

    Xtr = x[train]
    Xte_year = {yr: x[mask] for yr, mask in test_masks.items()}
    Str = s_all[train]
    Ste_year = {yr: s_all[mask] for yr, mask in test_masks.items()}

    # Classical same-channel and full-feature baselines.
    p_lr_channel = fit_logistic(Str, train_y, np.vstack([Ste_year[yr] for yr in TEST_YEARS]))
    p_lr_full = fit_logistic(Xtr, train_y, np.vstack([Xte_year[yr] for yr in TEST_YEARS]))
    p_mlp, mlp_info = fit_probability_mlp(Str, train_y, np.vstack([Ste_year[yr] for yr in TEST_YEARS]))

    # Q03 multi-start coherent and incoherent amplitude models on exactly the same 4 channels.
    th_coh, th_inc, q03_info = fit_amplitude_multi_start(Str, train_y, starts=5)
    p_coh = core.amplitude_probabilities(th_coh, np.vstack([Ste_year[yr] for yr in TEST_YEARS]))
    p_inc = core.incoherent_probabilities(th_inc, np.vstack([Ste_year[yr] for yr in TEST_YEARS]))
    q03_info["amplitude_parameter_count"] = 48
    q03_info["incoherent_parameter_count"] = 24
    q03_info["interference_term_mean_abs_relative_oos"] = amplitude_interference_relative(
        th_coh, np.vstack([Ste_year[yr] for yr in TEST_YEARS])
    )

    # Q04 density matrix uses the trailing 12-bar (1h) sequence of channel states.
    rho_all, rho_stats = core.density_features(s_grid, sample_idx, window=WINDOW_BARS)
    wsum_all = density_window_summary(s_grid, sample_idx)
    # sample_idx is aligned with x/y after the valid filter.
    density_features_aligned = rho_all
    window_features_aligned = wsum_all
    poly = PolynomialFeatures(degree=2, include_bias=False)
    poly_train = poly.fit_transform(Str)
    poly_test_all = poly.transform(np.vstack([Ste_year[yr] for yr in TEST_YEARS]))
    p_poly = fit_logistic(poly_train, train_y, poly_test_all)

    # Split combined OOS probability blocks back into years.
    slices = {}
    start = 0
    for yr, mask in zip(TEST_YEARS, [test_masks[x] for x in TEST_YEARS]):
        size = int(mask.sum())
        slices[yr] = slice(start, start + size)
        start += size

    # Train Q04 models once on 2024 and evaluate 2025/2026.
    p_density = fit_logistic(density_features_aligned[train], train_y, np.vstack([
        density_features_aligned[mask] for mask in test_masks.values()
    ]))
    p_window = fit_logistic(window_features_aligned[train], train_y, np.vstack([
        window_features_aligned[mask] for mask in test_masks.values()
    ]))

    all_models = {
        "Q00_logistic_same_four_channels": p_lr_channel,
        "Q00_logistic_all_11_features": p_lr_full,
        "Q00_parameter_matched_mlp": p_mlp,
        "Q03_coherent_amplitudes": p_coh,
        "Q03_incoherent_ablation": p_inc,
        "Q04_density_matrix": p_density,
        "Q04_window_mean_std_last_control": p_window,
        "Q04_quadratic_current_state_control": p_poly,
    }

    dates_test = {yr: sample_dates[test_masks[yr]] for yr in TEST_YEARS}
    returns_test = {yr: fwd[test_masks[yr]] for yr in TEST_YEARS}
    labels_test = {yr: y[test_masks[yr]] for yr in TEST_YEARS}
    model_info = {
        "Q00_parameter_matched_mlp": mlp_info,
        "Q03": q03_info,
        "Q04_state_statistics": rho_stats,
        "Q04_density_feature_count": int(density_features_aligned.shape[1]),
        "Q04_window_control_feature_count": int(window_features_aligned.shape[1]),
        "Q04_quadratic_feature_count": int(poly_train.shape[1]),
    }

    for name, p_all in all_models.items():
        results[name] = {}
        for yr in TEST_YEARS:
            sl = slices[yr]
            results[name][str(yr)] = evaluate(name, p_all[sl], labels_test[yr], returns_test[yr], dates_test[yr])

    results["model_training_info"] = model_info
    results["preliminary_verdicts"] = {
        "Q03": "INCONCLUSIVE unless coherent model converges and beats both same-channel LR and parameter-matched MLP on both OOS years; trading markout must also clear TK10.",
        "Q04": "INCONCLUSIVE unless density state beats rolling-window and polynomial classical controls on both OOS years with calibration retained.",
    }
    out_path = Path("qflow_q03_q04_multiyear_summary.json")
    out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, allow_nan=False), flush=True)
    print(f"SAVED {out_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
