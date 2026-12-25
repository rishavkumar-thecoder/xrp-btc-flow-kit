#!/usr/bin/env python3
"""Q07 finite-horizon competing-risk first-passage BTCUSDT test.

Uses Binance Vision USD-M BTCUSDT 5m klines + funding + daily metrics through
exp_h4_h5_btc.py. It does not use incremental L2.

Event definition for each daily-spaced decision:
- Entry at next 5m bar open.
- Look forward H bars (12h or 24h) for symmetric +/- barrier.
- Classes: DOWN_FIRST, UP_FIRST, TIMEOUT, SAME_BAR_AMBIGUOUS.
- If both barriers are crossed inside the same 5m OHLC bar, keep AMBIGUOUS;
  do not guess intrabar order or hide it as a resolved hit.

Models:
1. Direct multinomial logistic regression on the four finite-horizon outcomes.
2. Discrete-time cause-specific hazard logistic regression. At every 5m risk
   interval it predicts NO_EVENT / UP / DOWN / AMBIGUOUS. Integrating hazards
   yields probabilities for all four finite-horizon outcomes, including timeout.
3. Fokker-Planck eventual first-passage probability, evaluated ONLY conditional
   on a resolved upper/lower hit. Timeouts and ambiguous bars are reported
   separately and are not silently dropped from the primary model comparison.

Train only on 2024; evaluate 2025 and Jan-Jun 2026; starts are one day apart,
so paths up to 24h do not overlap. Each year is purged at its end.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import brier_score_loss
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

import exp_h4_h5_btc as panel

FEATURES = panel.FEATURE_COLS
TK10 = 10.0
DAY_BARS = 288
FIRST_START = 36 * DAY_BARS
YEARS = (2025, 2026)
CONFIGS = (
    {"name": "barrier100_12h", "barrier_bps": 100.0, "horizon_bars": 144, "drift_h": 12},
    {"name": "barrier150_24h", "barrier_bps": 150.0, "horizon_bars": 288, "drift_h": 48},
)
# Outcome order for main classifier: DOWN, UP, TIMEOUT, AMBIGUOUS.
OUTCOME_NAMES = ("DOWN_FIRST", "UP_FIRST", "TIMEOUT", "SAME_BAR_AMBIGUOUS")
# Hazard order: NO_EVENT, UP, DOWN, AMBIGUOUS.
HAZARD_CLASSES = (0, 1, 2, 3)


def align_proba(raw: np.ndarray, classes: np.ndarray, n_classes: int = 4) -> np.ndarray:
    out = np.full((len(raw), n_classes), 1e-9, dtype=np.float64)
    for j, c in enumerate(classes):
        out[:, int(c)] = raw[:, j]
    out /= out.sum(axis=1, keepdims=True)
    return out


def first_event(i: int, entry: np.ndarray, high: np.ndarray, low: np.ndarray,
                close: np.ndarray, barrier: float, horizon: int) -> tuple[int, int, float]:
    ep = float(entry[i])
    if not np.isfinite(ep) or ep <= 0:
        return -1, -1, float("nan")
    upper = ep * (1.0 + barrier / 1e4)
    lower = ep * (1.0 - barrier / 1e4)
    for k in range(1, horizon + 1):
        j = i + k
        up = bool(high[j] >= upper)
        dn = bool(low[j] <= lower)
        if up and dn:
            return 3, k, 0.0
        if up:
            return 1, k, barrier
        if dn:
            return 0, k, -barrier
    r = (float(close[i + horizon]) / ep - 1.0) * 1e4
    return 2, horizon, r


def create_paths(starts: np.ndarray, entry: np.ndarray, high: np.ndarray,
                 low: np.ndarray, close: np.ndarray, barrier: float,
                 horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    outcome = np.full(len(starts), -1, dtype=np.int64)
    event_step = np.full(len(starts), -1, dtype=np.int64)
    realized = np.full(len(starts), np.nan, dtype=np.float64)
    for j, i in enumerate(starts):
        outcome[j], event_step[j], realized[j] = first_event(
            int(i), entry, high, low, close, barrier, horizon
        )
    return outcome, event_step, realized


def time_features(step: np.ndarray, horizon: int) -> np.ndarray:
    frac = np.asarray(step, dtype=np.float64) / float(horizon)
    return np.column_stack([frac, frac ** 2, np.sqrt(frac)])


def build_hazard_training(x_train: np.ndarray, event_steps: np.ndarray,
                          outcomes: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    labels = []
    for x, step, out in zip(x_train, event_steps, outcomes):
        if step < 1 or out < 0:
            continue
        for t in range(1, int(step) + 1):
            if t < step or out == 2:  # survived this 5m interval / eventual timeout
                lab = 0
            elif out == 1:
                lab = 1
            elif out == 0:
                lab = 2
            else:
                lab = 3
            rows.append(np.r_[x, time_features(np.array([t]), horizon)[0]])
            labels.append(lab)
    return np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def integrate_hazards(model: LogisticRegression, scaler: StandardScaler,
                      x_test: np.ndarray, horizon: int) -> np.ndarray:
    n = len(x_test)
    repeated = np.repeat(x_test, horizon, axis=0)
    steps = np.tile(np.arange(1, horizon + 1, dtype=np.int64), n)
    design = np.column_stack([repeated, time_features(steps, horizon)])
    p_step = align_proba(model.predict_proba(scaler.transform(design)), model.classes_, 4)
    p_step = p_step.reshape(n, horizon, 4)  # NO_EVENT, UP, DOWN, AMBIGUOUS

    survival = np.ones(n, dtype=np.float64)
    p_down = np.zeros(n, dtype=np.float64)
    p_up = np.zeros(n, dtype=np.float64)
    p_amb = np.zeros(n, dtype=np.float64)
    for t in range(horizon):
        p_up += survival * p_step[:, t, 1]
        p_down += survival * p_step[:, t, 2]
        p_amb += survival * p_step[:, t, 3]
        survival *= p_step[:, t, 0]
    out = np.column_stack([p_down, p_up, survival, p_amb])
    out = np.clip(out, 1e-12, 1.0)
    out /= out.sum(axis=1, keepdims=True)
    return out


def fp_eventual_probability(mu_bar: np.ndarray, sigma_bar: np.ndarray,
                            barrier: float) -> np.ndarray:
    sigma2 = np.clip(np.asarray(sigma_bar, dtype=np.float64) ** 2, 1e-6, None)
    theta = np.clip(2.0 * np.asarray(mu_bar, dtype=np.float64) / sigma2, -0.5, 0.5)
    a = b = float(barrier)
    out = np.empty_like(theta)
    small = np.abs(theta * (a + b)) < 1e-5
    out[small] = 0.5 + 0.25 * theta[small] * a
    t = theta[~small]
    ea = np.exp(np.clip(-t * a, -50, 50))
    eb = np.exp(np.clip(t * b, -50, 50))
    num = 1.0 - eb
    den = ea - eb
    out[~small] = num / np.where(np.abs(den) < 1e-12, 1e-12, den)
    return np.clip(out, 1e-6, 1.0 - 1e-6)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    corr = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    result = 0.0
    for k in range(bins):
        m = (conf >= edges[k]) & (conf < edges[k + 1] if k < bins - 1 else conf <= edges[k + 1])
        if m.any():
            result += float(m.mean() * abs(corr[m].mean() - conf[m].mean()))
    return result


def evaluate_four_class(name: str, p: np.ndarray, y: np.ndarray,
                        realized: np.ndarray, dates: np.ndarray) -> dict:
    p = np.clip(p, 1e-9, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    onehot = np.eye(4)[y]
    pred = p.argmax(axis=1)
    # Directional confidence compares first-hit UP vs DOWN; timeouts/ambiguous
    # retain their probability mass in the four-class scores above.
    directional = np.abs(p[:, 1] - p[:, 0])
    n_select = max(1, int(np.ceil(0.10 * len(y))))
    selected = np.argsort(directional)[-n_select:]
    side = np.where(p[selected, 1] >= p[selected, 0], 1.0, -1.0)
    gross_rows = side * realized[selected]
    gross = float(gross_rows.mean())
    day_frame = pd.DataFrame({"date": dates[selected], "gross": gross_rows}).groupby("date")["gross"].mean()
    daily = day_frame.to_numpy()
    rng = np.random.default_rng(20261227)
    boot = np.array([rng.choice(daily, size=len(daily), replace=True).mean() for _ in range(2500)])
    return {
        "model": name,
        "n": int(len(y)),
        "class_counts": {OUTCOME_NAMES[i]: int((y == i).sum()) for i in range(4)},
        "log_loss": float(log_loss(y, p, labels=[0,1,2,3])),
        "multiclass_brier": float(np.mean(np.sum((p-onehot)**2, axis=1))),
        "ece": ece(y, p),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=[0,1,2,3], average="macro", zero_division=0)),
        "top10_directional_n": int(n_select),
        "top10_gross_markout_bps": gross,
        "top10_simple_net_tk10_bps": gross - TK10,
        "top10_daily_block_bootstrap_95pct_ci_gross_bps": [
            float(np.quantile(boot, .025)), float(np.quantile(boot, .975))
        ],
        "timeout_pct": float((y == 2).mean() * 100),
        "ambiguous_pct": float((y == 3).mean() * 100),
    }


def evaluate_fp_conditional(p_up: np.ndarray, outcome: np.ndarray) -> dict:
    resolved = (outcome == 0) | (outcome == 1)
    if resolved.sum() < 20:
        return {"n_resolved": int(resolved.sum()), "verdict": "INSUFFICIENT"}
    y = (outcome[resolved] == 1).astype(int)
    p = np.clip(p_up[resolved], 1e-6, 1 - 1e-6)
    return {
        "n_resolved": int(len(y)),
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0,1])),
        "scope": "Conditional on a resolved first hit; not a full finite-horizon probability.",
    }


def self_test() -> int:
    # Synthetic paths exercise UP, DOWN, TIMEOUT and same-bar ambiguity.
    n = 25
    entry = np.full(n, 100.0)
    high = np.full(n, 100.2)
    low = np.full(n, 99.8)
    close = np.full(n, 100.0)
    high[2] = 101.2  # up first
    low[7] = 98.8    # down first
    high[11] = 101.2
    low[11] = 98.8   # ambiguous same bar
    assert first_event(0, entry, high, low, close, 100.0, 12)[0] == 1
    assert first_event(4, entry, high, low, close, 100.0, 12)[0] == 0
    assert first_event(12, entry, high, low, close, 100.0, 8)[0] == 2
    assert first_event(9, entry, high, low, close, 100.0, 5)[0] == 3

    # Hazard integration must sum to one and retain timeout probability.
    class Dummy:
        classes_ = np.array([0,1,2,3])
        def predict_proba(self, x):
            p = np.tile(np.array([0.90,0.03,0.04,0.03]), (len(x),1))
            return p
    class IdentityScaler:
        def transform(self, x): return x
    p = integrate_hazards(Dummy(), IdentityScaler(), np.zeros((3, len(FEATURES))), 12)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-10)
    assert np.all(p[:,2] > 0.0)
    assert np.all(p >= 0.0)
    print(json.dumps({
        "self_test": "PASS",
        "upper_lower_timeout_ambiguous_labels": "PASS",
        "finite_horizon_hazard_probability_normalization": "PASS",
        "mean_synthetic_timeout_probability": float(p[:,2].mean()),
    }, indent=2), flush=True)
    return 0


def run_config(df: pd.DataFrame, cfg: dict) -> dict:
    barrier = float(cfg["barrier_bps"])
    horizon = int(cfg["horizon_bars"])
    drift_h = int(cfg["drift_h"])
    n = len(df)
    xall = df[FEATURES].to_numpy(np.float64)
    entry = df["entry_open"].to_numpy(np.float64)
    hi = df["high"].to_numpy(np.float64)
    lo = df["low"].to_numpy(np.float64)
    close = df["close"].to_numpy(np.float64)
    years = df["year"].to_numpy(np.int64)
    sigma = df["sigma_5m_24h"].to_numpy(np.float64)
    ts = pd.to_datetime(df["ts"], utc=True)

    # One start per UTC day; first 36 days are skipped for feature warm-up.
    starts = np.arange(FIRST_START, n - horizon, DAY_BARS, dtype=np.int64)
    outcomes, event_steps, realized = create_paths(starts, entry, hi, lo, close, barrier, horizon)
    features = xall[starts]
    mu_target = (np.log(close[starts + drift_h] / close[starts]) * 1e4) / float(drift_h)
    usable = np.isfinite(features).all(axis=1) & np.isfinite(realized) & np.isfinite(mu_target) & np.isfinite(sigma[starts])
    starts, outcomes, event_steps, realized, features, mu_target = (
        starts[usable], outcomes[usable], event_steps[usable], realized[usable], features[usable], mu_target[usable]
    )
    yrs = years[starts]
    dates = ts.iloc[starts].dt.strftime("%Y-%m-%d").to_numpy()
    year_ends = {yr: int(np.where(years == yr)[0][-1]) for yr in (2024, 2025, 2026)}
    train = (yrs == 2024) & (starts + horizon <= year_ends[2024])
    test_masks = {
        yr: (yrs == yr) & (starts + horizon <= year_ends[yr])
        for yr in YEARS
    }
    if train.sum() < 100 or any(m.sum() < 50 for m in test_masks.values()):
        raise RuntimeError(f"{cfg['name']}: insufficient samples train={train.sum()} OOS={[(yr,int(m.sum())) for yr,m in test_masks.items()]}")

    # Direct competing-risk multinomial model on the full finite-horizon label.
    x_scaler = StandardScaler().fit(features[train])
    xtr = x_scaler.transform(features[train])
    xte = np.vstack([x_scaler.transform(features[m]) for m in test_masks.values()])
    direct = LogisticRegression(C=0.2, max_iter=1200, random_state=17)
    direct.fit(xtr, outcomes[train])
    p_direct = align_proba(direct.predict_proba(xte), direct.classes_)

    # Discrete-time cause-specific hazard: no-event at each step until the
    # observed first event or timeout. No-event rows retain the at-risk sample.
    hx, hy = build_hazard_training(features[train], event_steps[train], outcomes[train], horizon)
    h_scaler = StandardScaler().fit(hx)
    hazard = LogisticRegression(C=0.2, max_iter=1200, random_state=17)
    hazard.fit(h_scaler.transform(hx), hy)
    p_hazard = integrate_hazards(hazard, h_scaler, np.vstack([features[m] for m in test_masks.values()]), horizon)

    # Eventual Fokker-Planck score is explicitly conditional on resolved UP/DOWN hits.
    ridge = Ridge(alpha=100.0)
    ridge.fit(xtr, mu_target[train])
    mu_hat = ridge.predict(xte)
    sig_oos = np.concatenate([sigma[starts[m]] for m in test_masks.values()])
    p_fp = fp_eventual_probability(mu_hat, sig_oos, barrier)

    # Aggregate results by OOS year.
    slices, offset = {}, 0
    for yr in YEARS:
        count = int(test_masks[yr].sum())
        slices[yr] = slice(offset, offset + count)
        offset += count
    results = {
        "config": cfg,
        "n_train_2024": int(train.sum()),
        "n_oos": {str(yr): int(test_masks[yr].sum()) for yr in YEARS},
        "n_hazard_training_rows": int(len(hy)),
        "hazard_training_class_counts": {str(k): int((hy==k).sum()) for k in range(4)},
        "hazard_model_classes": hazard.classes_.astype(int).tolist(),
        "years": {},
    }
    oos_outcomes = {yr: outcomes[test_masks[yr]] for yr in YEARS}
    oos_realized = {yr: realized[test_masks[yr]] for yr in YEARS}
    oos_dates = {yr: dates[test_masks[yr]] for yr in YEARS}
    for yr in YEARS:
        sl = slices[yr]
        y = oos_outcomes[yr]
        p_d = p_direct[sl]
        p_h = p_hazard[sl]
        p_f = p_fp[sl]
        results["years"][str(yr)] = {
            "direct_multinomial": evaluate_four_class("direct_multinomial", p_d, y, oos_realized[yr], oos_dates[yr]),
            "discrete_time_hazard": evaluate_four_class("discrete_time_hazard", p_h, y, oos_realized[yr], oos_dates[yr]),
            "fokker_planck_conditional_resolved_only": evaluate_fp_conditional(p_f, y),
        }
    return results


def main() -> int:
    import sys
    if "--self-test" in sys.argv:
        return self_test()
    print("[PANEL] Loading multi-year BTCUSDT panel...", flush=True)
    df = panel.build_panel()
    results = {
        "experiment_id": "QFLOW-Q07-COMPETING-RISK-001",
        "symbol": "BTCUSDT",
        "source": "Binance Vision USD-M 5m klines + fundingRate + daily metrics",
        "period": "2024-01-01 to 2026-06-30",
        "feature_names": FEATURES,
        "fee_rt_bps": TK10,
        "outcome_classes": list(OUTCOME_NAMES),
        "configs": {},
        "limitations": [
            "The 5m OHLC bar cannot reveal intrabar sequence if both barriers are touched; such cases are kept as AMBIGUOUS.",
            "Daily-spaced decisions; one 24h maximum horizon, so observations do not overlap.",
            "No incremental L2 event data and no queue/depth inference.",
            "Fixed TK10 markout subtraction is not a full fill/spread/slippage model.",
            "Fokker-Planck eventual-hit probability is scored only conditional on resolved upper/lower hits; the direct and hazard models score all four finite-horizon outcomes.",
        ],
    }
    for cfg in CONFIGS:
        print(f"[RUN] {cfg['name']}", flush=True)
        results["configs"][cfg["name"]] = run_config(df, cfg)
    Path("qflow_q07_competing_risk_summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2, allow_nan=False), flush=True)
    print("SAVED qflow_q07_competing_risk_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
