#!/usr/bin/env python3
"""Corrected H3 volume-profile test + Q02 trade-side Hawkes pilot.

Instrument: Binance USD-M BTCUSDT aggregate trades.
Dates: first UTC day of each month, Jan-2024 through Jun-2026 (30 sampled days).
No bulk data are downloaded to the user's PC; the GitHub Actions runner fetches
Binance Vision daily aggTrades ZIP files.

H3 corrections vs the original exploratory script:
- Price-bin width anchored to the first observed trade price, never the noon price.
- Quote-notional volume (price * BTC quantity) is profiled on H1 (00:00-12:00).
- H2 (12:00-24:00) dwell runs include the terminal run.
- Deep/thin bins are evaluated against a within-day permutation null that shuffles
  H1 volume ranks over the same H2-visited price bins.
- Report day-level permutation p-values and a day-block bootstrap interval.

Q02:
- Bivariate exponential Hawkes model on 5-second aggressive-buy/sell event counts.
- Fit parameters only on 2024 sampled days; evaluate point-process likelihood on 2025/2026.
- Compare Hawkes intensities with a no-excitation Poisson count model.
- Compare downstream 15-minute ternary probability forecasts from Hawkes-intensity
  features vs matched rolling-count features with the same logistic classifier.

Limitations:
- 30 first-of-month days are sparse; not continuous multi-year tick coverage.
- Q02 uses executed trades only; no resting-book add/cancel/replenishment marks.
- Hawkes time resolution is 5 seconds; no sub-second event ordering is tested.
- Simple TK10 markout subtracts a fixed 10 bps from mid/last-trade movement; it is
  not a fill, spread, impact or slippage simulator.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss
from sklearn.preprocessing import StandardScaler

SYMBOL = "BTCUSDT"
TK10_BPS = 10.0
DATES = (
    [f"2024-{m:02d}-01" for m in range(1, 13)]
    + [f"2025-{m:02d}-01" for m in range(1, 13)]
    + [f"2026-{m:02d}-01" for m in range(1, 7)]
)
DAY_SECONDS = 86_400
HALF_DAY = 43_200
BIN_SECONDS = 5
BINS_PER_DAY = DAY_SECONDS // BIN_SECONDS
HAWKES_DECAY = math.exp(-BIN_SECONDS / 30.0)
H3_PERMUTATIONS = 1000
H3_BOOTSTRAPS = 5000
FLAT_BAND_BPS = 5.0
CLASSES = [0, 1, 2]  # DOWN, FLAT, UP


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def fetch_day(date_str: str) -> tuple[pd.DataFrame | None, dict]:
    url = (
        f"https://data.binance.vision/data/futures/um/daily/aggTrades/"
        f"{SYMBOL}/{SYMBOL}-aggTrades-{date_str}.zip"
    )
    last_error = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "xrp-btc-flow-kit/h3-q02"}
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = resp.read()
            digest = sha256(raw)
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                name = zf.namelist()[0]
                with zf.open(name) as f:
                    first = f.readline().decode("utf-8", errors="ignore").strip()
                    f.seek(0)
                    has_header = "price" in first.lower() or "transact_time" in first.lower()
                    if has_header:
                        df = pd.read_csv(
                            f,
                            usecols=["price", "quantity", "transact_time", "is_buyer_maker"],
                        )
                    else:
                        df = pd.read_csv(
                            f,
                            header=None,
                            usecols=[1, 2, 5, 6],
                            names=["price", "quantity", "transact_time", "is_buyer_maker"],
                        )
            df["price"] = pd.to_numeric(df["price"], errors="coerce")
            df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
            df["transact_time"] = pd.to_numeric(df["transact_time"], errors="coerce")
            if df["is_buyer_maker"].dtype == object:
                df["is_sell"] = df["is_buyer_maker"].astype(str).str.lower().isin(["true", "1"])
            else:
                df["is_sell"] = df["is_buyer_maker"].astype(bool)
            df = df.dropna(subset=["price", "quantity", "transact_time"])
            df = df.sort_values("transact_time", kind="stable").reset_index(drop=True)
            return df, {
                "date": date_str,
                "url": url,
                "zip_bytes": len(raw),
                "zip_sha256": digest,
                "rows": int(len(df)),
                "status": "OK",
            }
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None, {"date": date_str, "status": "MISSING_404", "url": url}
            last_error = f"HTTP {exc.code}"
        except Exception as exc:
            last_error = repr(exc)
        time.sleep(2 * attempt)
    return None, {"date": date_str, "status": "ERROR", "error": last_error, "url": url}


def rle_runs(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(values) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    starts = np.r_[0, 1 + np.flatnonzero(values[1:] != values[:-1])]
    ends = np.r_[starts[1:], len(values)]
    return values[starts].astype(np.int64), (ends - starts).astype(np.int64)


def h3_day(df: pd.DataFrame, date_str: str, rng: np.random.Generator) -> dict:
    ms0 = int(pd.Timestamp(f"{date_str} 00:00:00", tz="UTC").value // 1_000_000)
    sec = ((df["transact_time"].to_numpy(np.int64) - ms0) // 1000).astype(np.int64)
    px = df["price"].to_numpy(np.float64)
    qty = df["quantity"].to_numpy(np.float64)
    valid = (sec >= 0) & (sec < DAY_SECONDS) & np.isfinite(px) & np.isfinite(qty) & (qty > 0)
    sec, px, qty = sec[valid], px[valid], qty[valid]
    if len(sec) < 100:
        return {"date": date_str, "ok": False, "reason": "too_few_trades"}

    # First observed trade is a causal, as-of-day-start bin anchor.
    first_i = int(np.argmin(sec))
    p0 = float(px[first_i])
    bin_width = p0 * 0.0010  # 10 bps of the first observed price
    if not np.isfinite(bin_width) or bin_width <= 0:
        return {"date": date_str, "ok": False, "reason": "invalid_bin_width"}

    h1 = sec < HALF_DAY
    h2 = sec >= HALF_DAY
    if int(h1.sum()) < 100 or int(h2.sum()) < 100:
        return {"date": date_str, "ok": False, "reason": "insufficient_half_day_trades"}

    h1_bins = np.floor(px[h1] / bin_width).astype(np.int64)
    h1_quote_notional = px[h1] * qty[h1]
    vol_by_bin: dict[int, float] = {}
    for b, v in zip(h1_bins, h1_quote_notional):
        bi = int(b)
        vol_by_bin[bi] = vol_by_bin.get(bi, 0.0) + float(v)

    # Last traded price per second; forward-fill only. No backfill from later prices.
    px_1s = np.full(DAY_SECONDS, np.nan, dtype=np.float64)
    px_1s[sec] = px
    px_1s = pd.Series(px_1s).ffill().to_numpy(np.float64)
    h2_px = px_1s[HALF_DAY:]
    if not np.isfinite(h2_px).any():
        return {"date": date_str, "ok": False, "reason": "no_h2_price"}
    # Fill any H2 leading gap from the last observed H1 trade only (known by noon).
    if not np.isfinite(h2_px[0]):
        prior = px_1s[:HALF_DAY]
        prior = prior[np.isfinite(prior)]
        if len(prior) == 0:
            return {"date": date_str, "ok": False, "reason": "no_price_before_noon"}
        h2_px = h2_px.copy()
        h2_px[:np.argmax(np.isfinite(h2_px))] = prior[-1]
    h2_px = pd.Series(h2_px).ffill().to_numpy(np.float64)
    h2_bins = np.floor(h2_px / bin_width).astype(np.int64)

    run_bins, run_seconds = rle_runs(h2_bins)  # includes the final run
    run_df = pd.DataFrame({"bin": run_bins, "seconds": run_seconds})
    # Only price bins with H1 profile data can be classified as deep/thin.
    visited = np.array(sorted(set(run_bins.tolist()) & set(vol_by_bin.keys())), dtype=np.int64)
    if len(visited) < 8:
        return {
            "date": date_str,
            "ok": False,
            "reason": "too_few_profile_bins_visited",
            "profile_bins": int(len(vol_by_bin)),
            "h2_visited_profile_bins": int(len(visited)),
        }
    vals = np.array([vol_by_bin[int(b)] for b in visited], dtype=np.float64)
    k = max(2, int(round(0.25 * len(visited))))
    k = min(k, len(visited) // 2)
    if k < 2:
        return {"date": date_str, "ok": False, "reason": "too_few_quartile_bins"}

    # Aggregate H2 dwell episodes by bin for fast permutations.
    dwell_by_bin = {
        int(b): run_df.loc[run_df["bin"] == int(b), "seconds"].to_numpy(np.float64)
        for b in visited
    }

    rank = np.argsort(vals, kind="stable")
    thin_bins = visited[rank[:k]]
    deep_bins = visited[rank[-k:]]
    deep_dwells = np.concatenate([dwell_by_bin[int(b)] for b in deep_bins])
    thin_dwells = np.concatenate([dwell_by_bin[int(b)] for b in thin_bins])
    deep_mean = float(deep_dwells.mean())
    thin_mean = float(thin_dwells.mean())
    observed_diff = deep_mean - thin_mean
    observed_ratio = deep_mean / max(thin_mean, 1e-12)

    null = np.empty(H3_PERMUTATIONS, dtype=np.float64)
    for i in range(H3_PERMUTATIONS):
        perm = rng.permutation(vals)
        pr = np.argsort(perm, kind="stable")
        pthin = visited[pr[:k]]
        pdeep = visited[pr[-k:]]
        pdeep_d = np.concatenate([dwell_by_bin[int(b)] for b in pdeep])
        pthin_d = np.concatenate([dwell_by_bin[int(b)] for b in pthin])
        null[i] = float(pdeep_d.mean() - pthin_d.mean())
    p_value = float((1 + np.sum(null >= observed_diff)) / (H3_PERMUTATIONS + 1))

    return {
        "date": date_str,
        "ok": True,
        "first_observed_price": p0,
        "bin_width_bps": 10.0,
        "profile_bins_h1": int(len(vol_by_bin)),
        "h2_visited_profile_bins": int(len(visited)),
        "deep_bin_count": int(k),
        "thin_bin_count": int(k),
        "deep_visit_count": int(len(deep_dwells)),
        "thin_visit_count": int(len(thin_dwells)),
        "deep_mean_dwell_s": deep_mean,
        "thin_mean_dwell_s": thin_mean,
        "deep_minus_thin_s": observed_diff,
        "deep_vs_thin_ratio": observed_ratio,
        "matched_bin_permutation_null_mean_s": float(null.mean()),
        "matched_bin_permutation_null_p95_s": float(np.quantile(null, 0.95)),
        "matched_bin_permutation_p_value": p_value,
        "matched_bin_permutation_reps": H3_PERMUTATIONS,
        "terminal_run_included": True,
        "profile_anchor": "first observed trade price",
        "profile_volume": "quote notional (price * BTC quantity)",
    }


def summarize_h3(rows: list[dict]) -> dict:
    valid = [x for x in rows if x.get("ok")]
    if not valid:
        return {"n_valid_days": 0, "verdict": "BLOCKED"}
    diff = np.array([x["deep_minus_thin_s"] for x in valid], dtype=np.float64)
    ratio = np.array([x["deep_vs_thin_ratio"] for x in valid], dtype=np.float64)
    pvals = np.array([x["matched_bin_permutation_p_value"] for x in valid], dtype=np.float64)
    rng = np.random.default_rng(20261226)
    boot = np.empty(H3_BOOTSTRAPS, dtype=np.float64)
    for i in range(H3_BOOTSTRAPS):
        boot[i] = rng.choice(diff, size=len(diff), replace=True).mean()
    ci = np.quantile(boot, [0.025, 0.975])
    return {
        "n_valid_days": int(len(valid)),
        "n_requested_days": int(len(DATES)),
        "mean_deep_minus_thin_dwell_s": float(diff.mean()),
        "median_deep_vs_thin_ratio": float(np.median(ratio)),
        "mean_deep_vs_thin_ratio": float(ratio.mean()),
        "pct_days_deep_gt_thin": float((diff > 0).mean() * 100),
        "pct_days_permutation_p_lt_0_05": float((pvals < 0.05).mean() * 100),
        "median_day_permutation_p": float(np.median(pvals)),
        "day_block_bootstrap_95pct_ci_mean_dwell_difference_s": [float(ci[0]), float(ci[1])],
        "verdict": "STRUCTURAL_ASSOCIATION_SIGNAL_ONLY_REPLICATION_REQUIRED" if ci[0] > 0 and (pvals < 0.05).mean() >= 0.5 else "NO_CLEAR_STRUCTURAL_EFFECT",
        "limitations": [
            "First-of-month daily sample, not continuous days.",
            "Permutation control conditions on the H2-visited bins and shuffles H1 volume ranks across those bins.",
            "Second-half dwell runs are one-second price-bin runs, not trade executions or queue residence.",
        ],
    }


def hawkes_state(counts: np.ndarray, decay: float, a_matrix: np.ndarray, mu: np.ndarray) -> np.ndarray:
    # x_t = decay*x_(t-1) + counts_(t-1); lfilter yields this with x_0=0.
    x = lfilter([0.0, 1.0], [1.0, -decay], counts, axis=0)
    lam = mu[None, :] + x @ a_matrix.T
    return np.clip(lam, 1e-6, None)


def hawkes_objective(theta: np.ndarray, daily_counts: list[np.ndarray], decay: float) -> float:
    mu = np.exp(np.clip(theta[:2], -10.0, 20.0))
    a_matrix = (1.0 - decay) * 0.4 * expit(theta[2:].reshape(2, 2))
    total_nll = 0.0
    total_bins = 0
    for counts in daily_counts:
        lam = hawkes_state(counts, decay, a_matrix, mu)
        total_nll += float(np.sum(lam - counts * np.log(lam)))
        total_bins += len(counts)
    return total_nll / max(1, total_bins)


def fit_hawkes(train_daily_counts: list[np.ndarray]) -> dict:
    all_counts = np.concatenate(train_daily_counts, axis=0)
    mean_counts = np.clip(all_counts.mean(axis=0), 1e-4, None)
    theta0 = np.r_[np.log(mean_counts * 0.75), np.full(4, -1.0)]
    opt = minimize(
        hawkes_objective,
        theta0,
        args=(train_daily_counts, HAWKES_DECAY),
        method="L-BFGS-B",
        options={"maxiter": 300, "ftol": 1e-9},
    )
    mu = np.exp(np.clip(opt.x[:2], -10.0, 20.0))
    a_matrix = (1.0 - HAWKES_DECAY) * 0.4 * expit(opt.x[2:].reshape(2, 2))
    branching = a_matrix / (1.0 - HAWKES_DECAY)
    return {
        "optimizer_success": bool(opt.success),
        "optimizer_message": str(opt.message),
        "iterations": int(opt.nit),
        "mu_counts_per_5s_bin": mu.tolist(),
        "alpha_matrix": a_matrix.tolist(),
        "decay_per_5s_bin": float(HAWKES_DECAY),
        "branching_matrix": branching.tolist(),
        "branching_spectral_radius": float(max(abs(np.linalg.eigvals(branching)))),
        "train_nll_per_bin": float(opt.fun),
        "n_train_bins": int(sum(len(x) for x in train_daily_counts)),
        "parameter_constraint": "each row's total branching ratio < 0.8 by construction",
    }


def build_q02_samples(day_df: pd.DataFrame, date_str: str, hawkes_params: dict) -> tuple[list[dict], dict]:
    ms0 = int(pd.Timestamp(f"{date_str} 00:00:00", tz="UTC").value // 1_000_000)
    sec = ((day_df["transact_time"].to_numpy(np.int64) - ms0) // 1000).astype(np.int64)
    px = day_df["price"].to_numpy(np.float64)
    qty = day_df["quantity"].to_numpy(np.float64)
    is_sell = day_df["is_sell"].to_numpy(bool)
    valid = (sec >= 0) & (sec < DAY_SECONDS)
    sec, px, qty, is_sell = sec[valid], px[valid], qty[valid], is_sell[valid]

    buy = np.zeros(BINS_PER_DAY, dtype=np.float64)
    sell = np.zeros(BINS_PER_DAY, dtype=np.float64)
    bin_idx = sec // BIN_SECONDS
    np.add.at(buy, bin_idx[~is_sell], 1.0)
    np.add.at(sell, bin_idx[is_sell], 1.0)
    counts = np.column_stack([buy, sell])

    mu = np.asarray(hawkes_params["mu_counts_per_5s_bin"], dtype=np.float64)
    a_matrix = np.asarray(hawkes_params["alpha_matrix"], dtype=np.float64)
    lam = hawkes_state(counts, HAWKES_DECAY, a_matrix, mu)

    # Five-minute close prices from the last trade in each 5-minute bucket.
    px_1s = np.full(DAY_SECONDS, np.nan, dtype=np.float64)
    px_1s[sec] = px
    px_1s = pd.Series(px_1s).ffill().to_numpy(np.float64)
    px_5m = np.full(288, np.nan, dtype=np.float64)
    for j in range(288):
        end_sec = (j + 1) * 300 - 1
        px_5m[j] = px_1s[end_sec] if end_sec < len(px_1s) else np.nan
    px_5m = pd.Series(px_5m).ffill().to_numpy(np.float64)

    returns_5m = np.full(288, np.nan, dtype=np.float64)
    returns_5m[1:] = (px_5m[1:] / px_5m[:-1] - 1.0) * 1e4
    samples = []
    for j in range(3, 285, 3):  # 15-minute decision grid; next 15m label does not overlap
        end_bin = (j + 1) * 60
        lo = max(0, end_bin - 180)
        raw_window = counts[lo:end_bin]
        hawkes_window = lam[lo:end_bin]
        if len(raw_window) < 180 or not np.isfinite(px_5m[j + 3]) or not np.isfinite(px_5m[j]):
            continue

        raw_buy, raw_sell = raw_window.sum(axis=0)
        h_buy, h_sell = hawkes_window.sum(axis=0)
        raw_imb = float((raw_buy - raw_sell) / max(raw_buy + raw_sell, 1.0))
        h_imb = float((h_buy - h_sell) / max(h_buy + h_sell, 1e-9))

        recent_raw = raw_window[-36:].sum(axis=0)
        recent_h = hawkes_window[-36:].sum(axis=0)
        recent_raw_imb = float((recent_raw[0] - recent_raw[1]) / max(recent_raw.sum(), 1.0))
        recent_h_imb = float((recent_h[0] - recent_h[1]) / max(recent_h.sum(), 1e-9))

        ret15 = float((px_5m[j] / px_5m[j - 3] - 1.0) * 1e4)
        v1h = float(np.nanstd(returns_5m[max(1, j - 12):j + 1])) if j > 12 else float("nan")
        if not np.isfinite(v1h):
            continue  # no complete trailing 1h volatility window yet; prevents NaN model features
        fwd15 = float((px_5m[j + 3] / px_5m[j] - 1.0) * 1e4)
        year = int(date_str[:4])
        samples.append({
            "date": date_str,
            "year": year,
            "sample_bar": int(j),
            "forward_return_bps": fwd15,
            "y": 0 if fwd15 < -FLAT_BAND_BPS else 2 if fwd15 > FLAT_BAND_BPS else 1,
            "raw_features": [
                raw_imb,
                float(np.log1p(raw_buy + raw_sell)),
                recent_raw_imb - raw_imb,
                ret15 / 50.0,
                v1h / 50.0,
            ],
            "hawkes_features": [
                h_imb,
                float(np.log1p((h_buy + h_sell) / len(hawkes_window))),
                recent_h_imb - h_imb,
                ret15 / 50.0,
                v1h / 50.0,
            ],
        })

    return samples, {
        "date": date_str,
        "buy_events": int(buy.sum()),
        "sell_events": int(sell.sum()),
        "event_bins_5s": int(BINS_PER_DAY),
        "mean_hawkes_buy_intensity": float(lam[:, 0].mean()),
        "mean_hawkes_sell_intensity": float(lam[:, 1].mean()),
    }


def ece_multiclass(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    confidence = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = 0.0
    for k in range(bins):
        m = (confidence >= edges[k]) & (
            confidence < edges[k + 1] if k < bins - 1 else confidence <= edges[k + 1]
        )
        if m.any():
            out += m.mean() * abs(correct[m].mean() - confidence[m].mean())
    return float(out)


def fit_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray) -> np.ndarray:
    scaler = StandardScaler().fit(train_x)
    model = LogisticRegression(C=0.2, max_iter=1000, random_state=17)
    model.fit(scaler.transform(train_x), train_y)
    raw = model.predict_proba(scaler.transform(test_x))
    out = np.full((len(test_x), 3), 1e-8, dtype=np.float64)
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = raw[:, j]
    out /= out.sum(axis=1, keepdims=True)
    return out


def score_predictions(name: str, p: np.ndarray, y: np.ndarray, returns: np.ndarray) -> dict:
    pred = p.argmax(axis=1)
    n_select = max(1, int(math.ceil(0.10 * len(y))))
    confidence = np.abs(p[:, 2] - p[:, 0])
    selected = np.argsort(confidence)[-n_select:]
    side = np.where(p[selected, 2] >= p[selected, 0], 1.0, -1.0)
    gross = float(np.mean(side * returns[selected]))
    return {
        "model": name,
        "n": int(len(y)),
        "class_counts": {str(c): int((y == c).sum()) for c in CLASSES},
        "log_loss": float(log_loss(y, p, labels=CLASSES)),
        "multiclass_brier": float(np.mean(np.sum((p - np.eye(3)[y]) ** 2, axis=1))),
        "ece": ece_multiclass(y, p),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)),
        "top10_n": int(n_select),
        "top10_gross_markout_bps": gross,
        "top10_simple_net_after_tk10_bps": gross - TK10_BPS,
    }


def self_test() -> int:
    # H3: terminal run included and permutation null deterministic/finite.
    test_bins = np.array([1, 1, 2, 2, 2, 3, 3, 1], dtype=np.int64)
    rb, rl = rle_runs(test_bins)
    assert rb.tolist() == [1, 2, 3, 1]
    assert rl.tolist() == [2, 3, 2, 1]

    # Hawkes recurrence: first intensity is baseline; later intensity is finite.
    counts = np.array([[5.0, 4.0], [6.0, 2.0], [3.0, 7.0]], dtype=np.float64)
    mu = np.array([4.0, 4.0])
    a = np.array([[0.01, 0.005], [0.004, 0.01]])
    lam = hawkes_state(counts, HAWKES_DECAY, a, mu)
    assert lam.shape == counts.shape and np.isfinite(lam).all()
    assert np.all(lam > 0)
    params = fit_hawkes([np.tile(counts, (30, 1))])
    assert np.isfinite(params["train_nll_per_bin"])
    assert params["branching_spectral_radius"] < 1.0

    # Synthetic full-day H3 fixture: confirms both halves and the permutation path work.
    rng_h3 = np.random.default_rng(91)
    n_trades = 43_200  # one trade every two seconds
    ms0 = int(pd.Timestamp("2026-01-01 00:00:00", tz="UTC").value // 1_000_000)
    sec = np.arange(n_trades, dtype=np.int64) * 2
    px = 60_000.0 * np.exp(np.cumsum(rng_h3.normal(0.0, 0.00012, size=n_trades)))
    fixture = pd.DataFrame({
        "transact_time": ms0 + sec * 1000,
        "price": px,
        "quantity": rng_h3.lognormal(mean=-2.0, sigma=0.5, size=n_trades),
        "is_sell": rng_h3.integers(0, 2, size=n_trades).astype(bool),
    })
    h3_fixture = h3_day(fixture, "2026-01-01", np.random.default_rng(92))
    assert h3_fixture.get("ok") is True, h3_fixture
    assert h3_fixture["terminal_run_included"] is True
    assert np.isfinite(h3_fixture["matched_bin_permutation_p_value"])
    assert 0.0 <= h3_fixture["matched_bin_permutation_p_value"] <= 1.0
    q02_fixture, _ = build_q02_samples(fixture, "2026-01-01", params)
    assert len(q02_fixture) > 0
    for row in q02_fixture:
        assert np.isfinite(np.asarray(row["raw_features"], dtype=float)).all()
        assert np.isfinite(np.asarray(row["hawkes_features"], dtype=float)).all()
        assert np.isfinite(row["forward_return_bps"])

    print(json.dumps({
        "self_test": "PASS",
        "terminal_run_included": True,
        "hawkes_positive_intensity": True,
        "q02_synthetic_samples_finite": len(q02_fixture),
        "hawkes_branching_spectral_radius": params["branching_spectral_radius"],
    }, indent=2), flush=True)
    return 0


def main() -> int:
    import sys
    if "--self-test" in sys.argv:
        return self_test()

    daily_h3 = []
    daily_trade = {}
    daily_meta = []
    for date_str in DATES:
        print(f"[FETCH] {date_str}", flush=True)
        df, meta = fetch_day(date_str)
        daily_meta.append(meta)
        if df is None or len(df) == 0:
            print(f"  [SKIP] {meta.get('status')}", flush=True)
            continue
        rng = np.random.default_rng(int(date_str.replace("-", "")))
        h3_row = h3_day(df, date_str, rng)
        daily_h3.append(h3_row)
        daily_trade[date_str] = df
        print(
            f"  rows={len(df):,} H3_ok={h3_row.get('ok')} "
            f"ratio={h3_row.get('deep_vs_thin_ratio')} p={h3_row.get('matched_bin_permutation_p_value')}",
            flush=True,
        )

    # Fit Hawkes only on 2024 sampled days; use held-out years as OOS.
    train_counts = []
    for date_str, day_df in daily_trade.items():
        if date_str.startswith("2024-"):
            ms0 = int(pd.Timestamp(f"{date_str} 00:00:00", tz="UTC").value // 1_000_000)
            sec = ((day_df["transact_time"].to_numpy(np.int64) - ms0) // 1000).astype(np.int64)
            is_sell = day_df["is_sell"].to_numpy(bool)
            m = (sec >= 0) & (sec < DAY_SECONDS)
            buys = np.zeros(BINS_PER_DAY, dtype=np.float64)
            sells = np.zeros(BINS_PER_DAY, dtype=np.float64)
            bb = sec[m] // BIN_SECONDS
            np.add.at(buys, bb[~is_sell[m]], 1.0)
            np.add.at(sells, bb[is_sell[m]], 1.0)
            train_counts.append(np.column_stack([buys, sells]))

    if len(train_counts) < 6:
        raise RuntimeError(f"Insufficient 2024 Hawkes train days: {len(train_counts)}")
    hawkes = fit_hawkes(train_counts)

    all_samples = []
    for date_str, day_df in daily_trade.items():
        samples, dmeta = build_q02_samples(day_df, date_str, hawkes)
        all_samples.extend(samples)
        daily_meta.append(dmeta)

    sdf = pd.DataFrame(all_samples)
    if len(sdf) == 0:
        raise RuntimeError("No Q02 samples generated")
    raw_x = np.vstack(sdf["raw_features"].to_numpy())
    hawkes_x = np.vstack(sdf["hawkes_features"].to_numpy())
    y = sdf["y"].to_numpy(np.int64)
    returns = sdf["forward_return_bps"].to_numpy(np.float64)
    years = sdf["year"].to_numpy(np.int64)
    train = years == 2024
    oos = (years == 2025) | (years == 2026)
    if train.sum() < 100 or oos.sum() < 100:
        raise RuntimeError(f"Insufficient Q02 samples: train={train.sum()} oos={oos.sum()}")

    p_raw = fit_predict(raw_x[train], y[train], raw_x[oos])
    p_hawkes = fit_predict(hawkes_x[train], y[train], hawkes_x[oos])
    q02 = {"poisson_rolling_count_logistic": {}, "hawkes_intensity_logistic": {}}
    oos_idx = np.where(oos)[0]
    for yr in [2025, 2026]:
        local = years[oos_idx] == yr
        idx = oos_idx[local]
        q02["poisson_rolling_count_logistic"][str(yr)] = score_predictions(
            "poisson_rolling_count_logistic", p_raw[local], y[idx], returns[idx]
        )
        q02["hawkes_intensity_logistic"][str(yr)] = score_predictions(
            "hawkes_intensity_logistic", p_hawkes[local], y[idx], returns[idx]
        )

    # OOS point-process log-likelihood versus Poisson baseline.
    mu_pois = np.concatenate(train_counts, axis=0).mean(axis=0)
    ll_summary = {}
    for yr in [2025, 2026]:
        days = [v for k, v in daily_trade.items() if k.startswith(str(yr))]
        ll_h = []
        ll_p = []
        n_bins = 0
        for day_df in days:
            date_str = str(day_df["transact_time"].iloc[0])
            # Recover date from the source timestamp (millisecond event times).
            ds = pd.to_datetime(day_df["transact_time"].iloc[0], unit="ms", utc=True).strftime("%Y-%m-%d")
            ms0 = int(pd.Timestamp(f"{ds} 00:00:00", tz="UTC").value // 1_000_000)
            sec = ((day_df["transact_time"].to_numpy(np.int64) - ms0) // 1000).astype(np.int64)
            side = day_df["is_sell"].to_numpy(bool)
            m = (sec >= 0) & (sec < DAY_SECONDS)
            cnt_b = np.zeros(BINS_PER_DAY, dtype=np.float64)
            cnt_s = np.zeros(BINS_PER_DAY, dtype=np.float64)
            bb = sec[m] // BIN_SECONDS
            np.add.at(cnt_b, bb[~side[m]], 1.0)
            np.add.at(cnt_s, bb[side[m]], 1.0)
            cnt = np.column_stack([cnt_b, cnt_s])
            lam = hawkes_state(
                cnt, HAWKES_DECAY,
                np.asarray(hawkes["alpha_matrix"], dtype=np.float64),
                np.asarray(hawkes["mu_counts_per_5s_bin"], dtype=np.float64),
            )
            pois = np.broadcast_to(mu_pois, cnt.shape)
            ll_h.append(float(np.sum(cnt * np.log(lam) - lam)))
            ll_p.append(float(np.sum(cnt * np.log(np.clip(pois, 1e-6, None)) - pois)))
            n_bins += len(cnt)
        ll_summary[str(yr)] = {
            "n_days": int(len(days)),
            "n_bins": int(n_bins),
            "hawkes_loglik_per_bin": float(sum(ll_h) / n_bins),
            "poisson_loglik_per_bin": float(sum(ll_p) / n_bins),
            "hawkes_minus_poisson_loglik_per_bin": float((sum(ll_h) - sum(ll_p)) / n_bins),
        }

    # Convert arrays to records with predictions, preserving OOS sample IDs.
    pred_rows = []
    for j, src_i in enumerate(oos_idx):
        pred_rows.append({
            "date": sdf.iloc[src_i]["date"],
            "year": int(years[src_i]),
            "forward_return_bps": float(returns[src_i]),
            "y": int(y[src_i]),
            "raw_p_down": float(p_raw[j, 0]),
            "raw_p_flat": float(p_raw[j, 1]),
            "raw_p_up": float(p_raw[j, 2]),
            "hawkes_p_down": float(p_hawkes[j, 0]),
            "hawkes_p_flat": float(p_hawkes[j, 1]),
            "hawkes_p_up": float(p_hawkes[j, 2]),
        })

    summary = {
        "experiment": "QFLOW-H3-Q02-001",
        "symbol": SYMBOL,
        "sampled_dates_requested": DATES,
        "sampled_dates_loaded": sorted(daily_trade.keys()),
        "source_file_audit": daily_meta[:],
        "h3_corrected": summarize_h3(daily_h3),
        "h3_daily": daily_h3,
        "q02_hawkes_fit_2024": hawkes,
        "q02_oos_point_process_loglik": ll_summary,
        "q02_forecast_comparison": q02,
        "q02_sample_counts": {
            "all": int(len(sdf)),
            "2024_train": int(train.sum()),
            "2025_oos": int((years == 2025).sum()),
            "2026_oos": int((years == 2026).sum()),
            "flat_band_bps": FLAT_BAND_BPS,
            "sample_interval_minutes": 15,
            "forward_horizon_minutes": 15,
        },
        "limitations": [
            "30 first-of-month trade samples only, not continuous multi-year tick coverage.",
            "No resting order-book depth, order additions, cancellations or replenishment marks.",
            "Hawkes fit is trained on 2024 only; 2025 and 2026 are held out.",
            "Hawkes time step is 5 seconds; no sub-second event sequence claims.",
            "H3 price-bin dwell measures one-second last-trade-price runs, not order queue residence.",
            "TK10 markout is a fixed subtraction from mid/last-trade returns, not an execution simulator.",
        ],
    }
    Path("exp_h3_q02_btc_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame(daily_h3).to_csv("exp_h3_q02_h3_daily.csv", index=False)
    pd.DataFrame(pred_rows).to_csv("exp_h3_q02_q02_oos_predictions.csv", index=False)
    print(json.dumps({
        "experiment": summary["experiment"],
        "h3": summary["h3_corrected"],
        "hawkes_fit": summary["q02_hawkes_fit_2024"],
        "hawkes_oos_ll": ll_summary,
        "q02_forecast": q02,
        "sample_counts": summary["q02_sample_counts"],
    }, indent=2), flush=True)
    print("SAVED exp_h3_q02_btc_summary.json and CSVs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
