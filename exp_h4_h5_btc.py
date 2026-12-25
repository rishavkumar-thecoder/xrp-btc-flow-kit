#!/usr/bin/env python3
"""Experiments H4 (Fokker-Planck Drift-Diffusion First-Passage vs LogReg)
and H5 (Quantum State-Vector Hamiltonian + Decoherence + Event-Order Shuffle Control vs LogReg)
on BTCUSDT USD-M Futures, 2.5 years: 2024-01-01 to 2026-06-30 (5m grid).

Uses Binance Vision ONLY (0 bytes on user's PC, runs on GitHub Actions):
  - monthly 5m klines (OHLCV + taker buy quote volume)
  - monthly fundingRate
  - daily metrics (5m Open Interest + top-trader L/S ratio)

Standing rules (locked):
  - Fee tier: TK10 = 10.0 bps RT taker fee exclusively.
  - Strict chronological split: TRAIN=2024 | OOS=2025 | OOS=2026 (Jan-Jun).
  - Causal features only, next-bar open entry, non-overlapping trades.
  - Anti-illusion rules:
      * H4 (Fokker-Planck) must beat plain Logistic Regression on same features (AUC / Brier / TK10 net bps).
      * H5 (State-Vector) must beat plain Logistic Regression AND beat its shuffled-order control.
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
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
from scipy.linalg import expm
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

SYMBOL = "BTCUSDT"
TK10_BPS = 10.0
MONTHS = [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 7)]

FEATURE_COLS = [
    "ret_15m", "ret_1h", "ret_4h",
    "imb_15m", "imb_1h", "imb_4h",
    "oi_chg_1h", "oi_chg_4h",
    "fund_z30d", "ls_z30d",
    "vol_ratio_4h",
]


def fetch_zip_csv(url: str, timeout: int = 60) -> pd.DataFrame | None:
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/h4-h5"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                with zf.open(zf.namelist()[0]) as f:
                    first = f.readline().decode("utf-8", errors="ignore").strip()
                    f.seek(0)
                    has_hdr = any(k in first.lower() for k in ("open_time", "create_time", "calc_time", "open"))
                    return pd.read_csv(f, header=0 if has_hdr else None)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(1.5 * attempt)
        except Exception:
            time.sleep(1.5 * attempt)
    return None


def load_klines_5m() -> pd.DataFrame:
    print(f"[FETCH] 5m klines for {len(MONTHS)} months...", flush=True)
    parts = []
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "count", "taker_buy_volume",
        "taker_buy_quote_volume", "ignore",
    ]
    for ym in MONTHS:
        url = f"https://data.binance.vision/data/futures/um/monthly/klines/{SYMBOL}/5m/{SYMBOL}-5m-{ym}.zip"
        df = fetch_zip_csv(url)
        if df is None or len(df) == 0:
            continue
        df.columns = cols[: len(df.columns)]
        df = df[["open_time", "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"]].copy()
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        parts.append(df)
    kdf = pd.concat(parts, ignore_index=True).dropna(subset=["open_time", "close"])
    kdf["ts"] = pd.to_datetime(kdf["open_time"].astype(np.int64), unit="ms", utc=True)
    kdf = kdf.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    print(f"  OK klines rows={len(kdf):,} ({kdf['ts'].iloc[0]} -> {kdf['ts'].iloc[-1]})", flush=True)
    return kdf


def load_funding() -> pd.DataFrame:
    print(f"[FETCH] fundingRate for {len(MONTHS)} months...", flush=True)
    parts = []
    for ym in MONTHS:
        url = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{SYMBOL}/{SYMBOL}-fundingRate-{ym}.zip"
        df = fetch_zip_csv(url)
        if df is None or len(df) == 0:
            continue
        df.columns = ["calc_time", "funding_interval_hours", "last_funding_rate"][: len(df.columns)]
        df["calc_time"] = pd.to_numeric(df["calc_time"], errors="coerce")
        df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce")
        parts.append(df[["calc_time", "last_funding_rate"]].dropna())
    fdf = pd.concat(parts, ignore_index=True)
    fdf["ts"] = pd.to_datetime(fdf["calc_time"].astype(np.int64), unit="ms", utc=True).dt.floor("5min")
    fdf = fdf.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
    print(f"  OK funding rows={len(fdf):,}", flush=True)
    return fdf[["ts", "last_funding_rate"]]


def load_metrics() -> pd.DataFrame:
    start = dt.date(2024, 1, 1)
    end = dt.date(2026, 6, 30)
    days = []
    cur = start
    while cur <= end:
        days.append(cur.strftime("%Y-%m-%d"))
        cur += dt.timedelta(days=1)
    print(f"[FETCH] daily metrics for {len(days)} days (parallel 16 workers)...", flush=True)

    def one(d: str) -> pd.DataFrame | None:
        url = f"https://data.binance.vision/data/futures/um/daily/metrics/{SYMBOL}/{SYMBOL}-metrics-{d}.zip"
        df = fetch_zip_csv(url, timeout=30)
        if df is None or len(df) == 0:
            return None
        need = ["create_time", "sum_open_interest", "count_toptrader_long_short_ratio"]
        if not all(c in df.columns for c in need[:2]):
            return None
        keep = [c for c in need if c in df.columns]
        out = df[keep].copy()
        for c in keep[1:]:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        return out

    parts = []
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(one, days):
            if res is not None and len(res) > 0:
                parts.append(res)
                ok += 1
    mdf = pd.concat(parts, ignore_index=True)
    mdf["ts"] = pd.to_datetime(mdf["create_time"], utc=True, errors="coerce").dt.floor("5min")
    mdf = mdf.dropna(subset=["ts"]).sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
    print(f"  OK metrics days={ok}/{len(days)}, rows={len(mdf):,}", flush=True)
    return mdf[["ts", "sum_open_interest", "count_toptrader_long_short_ratio"]]


def build_panel() -> pd.DataFrame:
    k = load_klines_5m()
    f = load_funding()
    m = load_metrics()
    df = k.merge(f, on="ts", how="left").merge(m, on="ts", how="left")
    df["last_funding_rate"] = df["last_funding_rate"].ffill()
    df["sum_open_interest"] = df["sum_open_interest"].ffill()
    df["count_toptrader_long_short_ratio"] = df["count_toptrader_long_short_ratio"].ffill()

    df["year"] = df["ts"].dt.year
    # Causal returns in bps
    df["ret_5m"] = np.log(df["close"] / df["close"].shift(1)) * 1e4
    df["ret_15m"] = np.log(df["close"] / df["close"].shift(3)) * 1e4
    df["ret_1h"] = np.log(df["close"] / df["close"].shift(12)) * 1e4
    df["ret_4h"] = np.log(df["close"] / df["close"].shift(48)) * 1e4

    # Causal taker imbalance
    qv = df["quote_volume"].clip(lower=1e-9)
    buy_qv = df["taker_buy_quote_volume"].clip(lower=0.0)
    sell_qv = (qv - buy_qv).clip(lower=0.0)
    df["imb_5m"] = (buy_qv - sell_qv) / qv
    for w, nm in [(3, "15m"), (12, "1h"), (48, "4h")]:
        b = buy_qv.rolling(w, min_periods=w).sum()
        s = sell_qv.rolling(w, min_periods=w).sum()
        df[f"imb_{nm}"] = (b - s) / (b + s).clip(lower=1e-9)

    # Causal OI change (%)
    df["oi_chg_5m"] = df["sum_open_interest"].pct_change(1) * 100.0
    df["oi_chg_1h"] = df["sum_open_interest"].pct_change(12) * 100.0
    df["oi_chg_4h"] = df["sum_open_interest"].pct_change(48) * 100.0

    # Causal 30d z-scores (8640 5m bars = 30 days)
    W30 = 8640
    fm = df["last_funding_rate"].rolling(W30, min_periods=1000).mean()
    fs = df["last_funding_rate"].rolling(W30, min_periods=1000).std().clip(lower=1e-9)
    df["fund_z30d"] = (df["last_funding_rate"] - fm) / fs

    lm = df["count_toptrader_long_short_ratio"].rolling(W30, min_periods=1000).mean()
    ls = df["count_toptrader_long_short_ratio"].rolling(W30, min_periods=1000).std().clip(lower=1e-9)
    df["ls_z30d"] = (df["count_toptrader_long_short_ratio"] - lm) / ls

    # Causal vol ratio & sigma (bps per 5m bar)
    df["sigma_5m_24h"] = df["ret_5m"].rolling(288, min_periods=144).std().clip(lower=1.0)
    sigma_7d = df["ret_5m"].rolling(288 * 7, min_periods=288 * 2).std().clip(lower=1.0)
    df["vol_ratio_4h"] = (df["sigma_5m_24h"] / sigma_7d).clip(0.2, 5.0)

    # Next-bar open entry price
    df["entry_open"] = df["open"].shift(-1)
    return df


def compute_first_passage(
    entry_open: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    barrier_bps: float,
    max_bars: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal triple-barrier first-passage label starting at bar i+1 (entry_open[i]).
    Returns:
      y_hit: 1 if +barrier hit before -barrier, 0 if -barrier hit first, -1 if timeout/ambiguous
      ret_bps: signed realized gross return in bps (exit - entry) for long side
      exit_idx: index of exit bar (for non-overlapping stepping)
    """
    n = len(entry_open)
    y_hit = np.full(n, -1, dtype=np.int8)
    ret_bps = np.full(n, np.nan, dtype=np.float64)
    exit_idx = np.full(n, -1, dtype=np.int64)

    for i in range(n - max_bars - 2):
        ep = entry_open[i]
        if not np.isfinite(ep) or ep <= 0:
            continue
        up = ep * (1.0 + barrier_bps / 1e4)
        dn = ep * (1.0 - barrier_bps / 1e4)
        hit = -1
        rb = (close[i + max_bars] - ep) / ep * 1e4
        ex = i + max_bars
        for k in range(1, max_bars + 1):
            j = i + k
            h = high[j]
            l = low[j]
            hit_up = h >= up
            hit_dn = l <= dn
            if hit_up and hit_dn:
                # Conservative: ambiguous bar -> mark timeout
                hit = -1
                ex = j
                rb = 0.0
                break
            elif hit_up:
                hit = 1
                ex = j
                rb = barrier_bps
                break
            elif hit_dn:
                hit = 0
                ex = j
                rb = -barrier_bps
                break
        y_hit[i] = hit
        ret_bps[i] = rb
        exit_idx[i] = ex
    return y_hit, ret_bps, exit_idx


def eval_nonoverlap(
    probs: np.ndarray,
    ret_bps_long: np.ndarray,
    exit_idx: np.ndarray,
    threshold: float,
    valid_mask: np.ndarray,
) -> dict:
    """Symmetric non-overlapping trade simulator:
      long if prob >= threshold; short if prob <= 1 - threshold.
    Strictly TK10 = 10.0 bps RT fee.
    """
    n = len(probs)
    gross = []
    next_ok = 0
    for i in range(n):
        if i < next_ok or not valid_mask[i]:
            continue
        p = probs[i]
        if not np.isfinite(p) or not np.isfinite(ret_bps_long[i]):
            continue
        if p >= threshold:
            direction = 1.0
        elif p <= 1.0 - threshold:
            direction = -1.0
        else:
            continue
        ex = exit_idx[i]
        if ex < 0:
            continue
        gross.append(direction * ret_bps_long[i])
        next_ok = int(ex) + 1
    if len(gross) == 0:
        return {"n": 0, "gross_bps": 0.0, "net_tk10_bps": 0.0, "wr": 0.0, "t_stat": 0.0}
    arr = np.asarray(gross, dtype=np.float64)
    g = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t = float(g / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0
    wr = float((arr > 0).mean() * 100.0)
    return {
        "n": int(len(arr)),
        "gross_bps": round(g, 2),
        "net_tk10_bps": round(g - TK10_BPS, 2),
        "wr": round(wr, 1),
        "t_stat": round(t, 2),
    }


def fp_first_passage_prob(mu_bar: np.ndarray, sigma_bar: np.ndarray, a: float, b: float) -> np.ndarray:
    """Fokker-Planck / drift-diffusion first-passage probability of hitting +a before -b:
        P = (1 - exp(theta * b)) / (exp(-theta * a) - exp(theta * b)),  theta = 2 * mu / sigma^2
    Uses numerically stable evaluation near theta -> 0.
    """
    sig2 = np.clip(sigma_bar ** 2, 1e-6, None)
    theta = np.clip(2.0 * mu_bar / sig2, -0.5, 0.5)
    out = np.empty_like(theta, dtype=np.float64)
    small = np.abs(theta * (a + b)) < 1e-5
    out[small] = b / (a + b) + 0.5 * theta[small] * a * b / (a + b)
    ts = theta[~small]
    # Clip exponents to avoid overflow
    ea = np.clip(-ts * a, -50.0, 50.0)
    eb = np.clip(ts * b, -50.0, 50.0)
    num = 1.0 - np.exp(eb)
    den = np.exp(ea) - np.exp(eb)
    out[~small] = np.clip(num / np.where(np.abs(den) < 1e-12, 1e-12, den), 1e-4, 1.0 - 1e-4)
    return np.clip(out, 1e-4, 1.0 - 1e-4)


def run_h4(df: pd.DataFrame) -> dict:
    print("\n================ H4: FOKKER-PLANCK vs LOGISTIC REGRESSION ================", flush=True)
    # Two clean symmetric barrier setups: 100 bps (max 12h=144 bars) and 150 bps (max 24h=288 bars)
    configs = [
        {"name": "a100b_12h", "barrier": 100.0, "max_bars": 144, "drift_h": 12},
        {"name": "a150b_24h", "barrier": 150.0, "max_bars": 288, "drift_h": 48},
    ]
    results = {}
    X_all = df[FEATURE_COLS].values
    sigma_all = df["sigma_5m_24h"].values
    years = df["year"].values
    entry_open = df["entry_open"].values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    for cfg in configs:
        nm = cfg["name"]
        barrier = cfg["barrier"]
        max_bars = cfg["max_bars"]
        dh = cfg["drift_h"]
        print(f"\n--- H4 Config: {nm} (barrier=+/-{barrier:.0f}b, max_bars={max_bars}, drift_h={dh}) ---", flush=True)

        y_hit, ret_bps, exit_idx = compute_first_passage(entry_open, high, low, close, barrier, max_bars)
        # Forward drift target per 5m bar (causal training only on 2024)
        fwd_mu_bar = (np.log(np.roll(close, -dh) / close) * 1e4) / float(dh)
        fwd_mu_bar[-dh:] = np.nan

        feat_ok = np.all(np.isfinite(X_all), axis=1) & np.isfinite(sigma_all)
        tr_mask = (years == 2024) & feat_ok & (y_hit >= 0) & np.isfinite(fwd_mu_bar)
        # Keep train strictly non-overlapping with 2025 boundary
        last_tr = np.where(years == 2024)[0][-1]
        tr_mask[max(0, last_tr - max_bars):] = False

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_all[tr_mask])
        X_all_s = np.zeros_like(X_all, dtype=np.float64)
        X_all_s[feat_ok] = scaler.transform(X_all[feat_ok])

        # Plain Logistic Regression baseline on EXACT same features & binary label
        clf = LogisticRegression(C=0.5, max_iter=500)
        clf.fit(X_tr, y_hit[tr_mask])
        p_lr = np.full(len(df), np.nan)
        p_lr[feat_ok] = clf.predict_proba(X_all_s[feat_ok])[:, 1]

        # Fokker-Planck: Ridge predicts drift mu_bar, analytic first-passage gives P(+a before -b)
        ridge = Ridge(alpha=100.0)
        ridge.fit(X_tr, fwd_mu_bar[tr_mask])
        mu_hat = np.full(len(df), np.nan)
        mu_hat[feat_ok] = ridge.predict(X_all_s[feat_ok])
        p_fp = np.full(len(df), np.nan)
        p_fp[feat_ok] = fp_first_passage_prob(mu_hat[feat_ok], sigma_all[feat_ok], barrier, barrier)

        cfg_res = {}
        for split_name, yr in [("2025_OOS", 2025), ("2026_OOS", 2026)]:
            sm = (years == yr) & feat_ok & (y_hit >= 0)
            y_s = y_hit[sm]
            lr_s = p_lr[sm]
            fp_s = p_fp[sm]
            metrics = {
                "n_resolved": int(sm.sum()),
                "lr_auc": round(float(roc_auc_score(y_s, lr_s)), 4),
                "fp_auc": round(float(roc_auc_score(y_s, fp_s)), 4),
                "lr_brier": round(float(brier_score_loss(y_s, lr_s)), 4),
                "fp_brier": round(float(brier_score_loss(y_s, fp_s)), 4),
                "lr_logloss": round(float(log_loss(y_s, lr_s)), 4),
                "fp_logloss": round(float(log_loss(y_s, fp_s)), 4),
                "trades_tk10": {},
            }
            for th in (0.55, 0.60, 0.65):
                tm = (years == yr) & feat_ok & np.isfinite(ret_bps)
                metrics["trades_tk10"][f"th_{th:.2f}"] = {
                    "lr": eval_nonoverlap(p_lr, ret_bps, exit_idx, th, tm),
                    "fp": eval_nonoverlap(p_fp, ret_bps, exit_idx, th, tm),
                }
            cfg_res[split_name] = metrics
            print(
                f"  {split_name} (n={metrics['n_resolved']:,}): "
                f"LR AUC={metrics['lr_auc']:.4f} Brier={metrics['lr_brier']:.4f} | "
                f"FP AUC={metrics['fp_auc']:.4f} Brier={metrics['fp_brier']:.4f}",
                flush=True,
            )
            for th in (0.55, 0.60, 0.65):
                tr_lr = metrics["trades_tk10"][f"th_{th:.2f}"]["lr"]
                tr_fp = metrics["trades_tk10"][f"th_{th:.2f}"]["fp"]
                print(
                    f"    th={th:.2f}: LR n={tr_lr['n']:4d} g={tr_lr['gross_bps']:+6.1f}b net={tr_lr['net_tk10_bps']:+6.1f}b t={tr_lr['t_stat']:+5.2f} | "
                    f"FP n={tr_fp['n']:4d} g={tr_fp['gross_bps']:+6.1f}b net={tr_fp['net_tk10_bps']:+6.1f}b t={tr_fp['t_stat']:+5.2f}",
                    flush=True,
                )
        results[nm] = cfg_res
    return results


# ---------------------- H5: QUANTUM STATE-VECTOR HAMILTONIAN ----------------------
# 3-state Hilbert space: |0>=UP, |1>=FLAT, |2>=DOWN
def build_generators() -> tuple[np.ndarray, list[np.ndarray]]:
    # H0: slight symmetric coupling between FLAT and UP/DOWN
    H0 = np.array([
        [0.0, 0.1, 0.0],
        [0.1, 0.0, 0.1],
        [0.0, 0.1, 0.0],
    ], dtype=np.complex128)
    # 4 directional/phase Hermitian generators (non-commuting so event order mathematically matters!)
    # H1: ret_5m -> drives FLAT <-> UP/DOWN antisymmetrically
    H1 = np.array([
        [0.0, -1j, 0.0],
        [1j, 0.0, -1j],
        [0.0, 1j, 0.0],
    ], dtype=np.complex128)
    # H2: imb_5m -> energy tilt (phase rotation between UP and DOWN)
    H2 = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ], dtype=np.complex128)
    # H3: oi_chg_5m -> real coupling UP <-> FLAT <-> DOWN (non-commuting with H1 and H2)
    H3 = np.array([
        [0.0, 1.0, 0.0],
        [1.0, 0.0, -1.0],
        [0.0, -1.0, 0.0],
    ], dtype=np.complex128)
    # H4: fund_z30d -> direct UP <-> DOWN imaginary tunneling
    H4 = np.array([
        [0.0, 0.0, -1j],
        [0.0, 0.0, 0.0],
        [1j, 0.0, 0.0],
    ], dtype=np.complex128)
    return H0, [H1, H2, H3, H4]


H0_MAT, HK_MATS = build_generators()


def evolve_windows_born(
    seq_feats: np.ndarray,
    params: np.ndarray,
) -> np.ndarray:
    """seq_feats shape: (N, W, 4).
    params: [w0, w1, w2, w3, alpha_h0, decoherence_raw, logit_scale, logit_bias]
    Returns P(UP given UP or DOWN) for each sample, shape (N,).
    """
    w = params[:4]
    alpha0 = float(params[4])
    gamma = 1.0 / (1.0 + math.exp(-float(params[5])))  # (0, 1) retention toward |psi>, (1-gamma) pulls to |FLAT>
    scale = float(params[6])
    bias = float(params[7])

    N, W, K = seq_feats.shape
    # Initial state |FLAT> = [0, 1, 0]
    psi = np.zeros((N, 3), dtype=np.complex128)
    psi[:, 1] = 1.0

    # Precompute fixed matrix list
    base_H = alpha0 * H0_MAT
    for t in range(W):
        # Compute per-sample Hamiltonian H_t = base_H + sum_k w_k * x_{t,k} * H_k
        # Fast 2nd-order Padé/Taylor unitary approximation? Better: exact expm via vectorized eigen/Taylor6
        # For small step magnitudes (clipped), Taylor order 6 is accurate and fully vectorized!
        x = seq_feats[:, t, :]  # (N, 4)
        H = np.broadcast_to(base_H, (N, 3, 3)).copy()
        for k in range(K):
            coef = np.clip(w[k] * x[:, k], -1.5, 1.5)[:, None, None]
            H += coef * HK_MATS[k][None, :, :]
        A = -1j * H
        # Order-5 Taylor step: psi_new = (I + A + A^2/2 + A^3/6 + A^4/24 + A^5/120) @ psi
        p_vec = psi[:, :, None]  # (N, 3, 1)
        term = p_vec
        acc = p_vec.copy()
        for deg in range(1, 6):
            term = (A @ term) / float(deg)
            acc += term
        psi = acc[:, :, 0]
        # Decoherence: fade old coherence gently toward |FLAT>
        psi[:, 0] *= gamma
        psi[:, 2] *= gamma
        psi[:, 1] = gamma * psi[:, 1] + (1.0 - gamma)
        # Re-normalize
        norm = np.linalg.norm(psi, axis=1, keepdims=True)
        psi /= np.clip(norm, 1e-12, None)

    p_up = np.abs(psi[:, 0]) ** 2
    p_dn = np.abs(psi[:, 2]) ** 2
    diff = p_up - p_dn
    z = np.clip(scale * diff + bias, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def run_h5(df: pd.DataFrame) -> dict:
    print("\n================ H5: STATE-VECTOR HAMILTONIAN + SHUFFLE CONTROL ================", flush=True)
    H5_COLS = ["ret_5m", "imb_5m", "oi_chg_5m", "fund_z30d"]
    W = 12  # 12 x 5m = 1 hour trailing window
    horizon_bars = 48  # 4h forward return sign
    stride = 12  # sample every 1 hour for fast, clean training/eval

    raw_x = df[H5_COLS].values
    years = df["year"].values
    entry_open = df["entry_open"].values
    close = df["close"].values
    fwd_ret = (close[np.clip(np.arange(len(df)) + horizon_bars, 0, len(df) - 1)] - entry_open) / entry_open * 1e4
    fwd_ret[-horizon_bars - 2:] = np.nan

    # Subsample indices at stride=12 (1h steps)
    idxs = np.arange(W + 100, len(df) - horizon_bars - 5, stride)
    feat_ok = np.array([np.all(np.isfinite(raw_x[i - W + 1 : i + 1])) and np.isfinite(fwd_ret[i]) for i in idxs])
    idxs = idxs[feat_ok]
    idx_years = years[idxs]

    # Build raw sequence tensor (N, W, 4)
    seqs = np.stack([raw_x[i - W + 1 : i + 1] for i in idxs], axis=0)
    y_bin = (fwd_ret[idxs] > 0).astype(np.int64)
    ret_arr = fwd_ret[idxs]
    exit_arr = idxs + horizon_bars

    # Scale strictly using 2024 train statistics
    tr_m = idx_years == 2024
    mean = seqs[tr_m].reshape(-1, 4).mean(axis=0)
    std = np.clip(seqs[tr_m].reshape(-1, 4).std(axis=0), 1e-6, None)
    seqs_s = np.clip((seqs - mean) / std, -4.0, 4.0)

    # Flattened mean/std features for fair Logistic Regression baseline (same window!)
    X_flat = np.concatenate([seqs_s.mean(axis=1), seqs_s[:, -1, :]], axis=1)
    lr = LogisticRegression(C=0.5, max_iter=500)
    lr.fit(X_flat[tr_m], y_bin[tr_m])
    p_lr_all = lr.predict_proba(X_flat)[:, 1]

    # Train H5 Hamiltonian strictly on 2024 train via L-BFGS-B
    seqs_tr = seqs_s[tr_m]
    y_tr = y_bin[tr_m].astype(np.float64)

    def obj(p: np.ndarray) -> float:
        prob = np.clip(evolve_windows_born(seqs_tr, p), 1e-6, 1.0 - 1e-6)
        ll = -np.mean(y_tr * np.log(prob) + (1.0 - y_tr) * np.log(1.0 - prob))
        reg = 1e-3 * float(np.sum(p[:5] ** 2))
        return float(ll + reg)

    x0 = np.array([0.15, 0.15, 0.10, 0.05, 0.10, 1.0, 2.0, 0.0], dtype=np.float64)
    print(f"  Optimizing H5 Hamiltonian on 2024 train ({tr_m.sum():,} windows, W={W}, h=4h)...", flush=True)
    opt = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 180, "xatol": 1e-3, "fatol": 1e-5})
    best_p = opt.x
    print(f"  Best params: w={np.round(best_p[:4], 4).tolist()} alpha0={best_p[4]:.4f} gamma={1/(1+math.exp(-best_p[5])):.4f} scale={best_p[6]:.3f} bias={best_p[7]:.3f}", flush=True)

    # Evaluate Real Order vs Shuffled Order vs Logistic Regression
    rng = np.random.default_rng(42)
    seqs_shuf = seqs_s.copy()
    for i in range(len(seqs_shuf)):
        perm = rng.permutation(W)
        seqs_shuf[i] = seqs_shuf[i, perm, :]

    p_h5_real = evolve_windows_born(seqs_s, best_p)
    p_h5_shuf = evolve_windows_born(seqs_shuf, best_p)

    # Non-overlapping evaluator on subsampled 1h grid (4h hold = step 4 indices)
    def eval_sub(probs: np.ndarray, mask: np.ndarray, th: float) -> dict:
        gross = []
        next_i = 0
        indices = np.where(mask)[0]
        for k in indices:
            if k < next_i:
                continue
            p = probs[k]
            if p >= th:
                d = 1.0
            elif p <= 1.0 - th:
                d = -1.0
            else:
                continue
            gross.append(d * ret_arr[k])
            next_i = k + (horizon_bars // stride)
        if len(gross) == 0:
            return {"n": 0, "gross_bps": 0.0, "net_tk10_bps": 0.0, "wr": 0.0, "t_stat": 0.0}
        arr = np.asarray(gross, dtype=np.float64)
        g = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        t = float(g / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0
        return {
            "n": int(len(arr)),
            "gross_bps": round(g, 2),
            "net_tk10_bps": round(g - TK10_BPS, 2),
            "wr": round(float((arr > 0).mean() * 100.0), 1),
            "t_stat": round(t, 2),
        }

    out = {"best_params": [round(float(v), 5) for v in best_p], "splits": {}}
    for split_name, yr in [("2024_TRAIN", 2024), ("2025_OOS", 2025), ("2026_OOS", 2026)]:
        sm = idx_years == yr
        y_s = y_bin[sm]
        res = {
            "n_windows": int(sm.sum()),
            "lr_auc": round(float(roc_auc_score(y_s, p_lr_all[sm])), 4),
            "h5_real_auc": round(float(roc_auc_score(y_s, p_h5_real[sm])), 4),
            "h5_shuf_auc": round(float(roc_auc_score(y_s, p_h5_shuf[sm])), 4),
            "lr_brier": round(float(brier_score_loss(y_s, p_lr_all[sm])), 4),
            "h5_real_brier": round(float(brier_score_loss(y_s, p_h5_real[sm])), 4),
            "h5_shuf_brier": round(float(brier_score_loss(y_s, p_h5_shuf[sm])), 4),
            "order_delta_auc": round(float(roc_auc_score(y_s, p_h5_real[sm]) - roc_auc_score(y_s, p_h5_shuf[sm])), 4),
            "trades_tk10_th55": {
                "lr": eval_sub(p_lr_all, sm, 0.55),
                "h5_real": eval_sub(p_h5_real, sm, 0.55),
                "h5_shuf": eval_sub(p_h5_shuf, sm, 0.55),
            },
        }
        out["splits"][split_name] = res
        print(
            f"  {split_name} (n={res['n_windows']:,}): "
            f"LR AUC={res['lr_auc']:.4f} | H5_REAL AUC={res['h5_real_auc']:.4f} | H5_SHUF AUC={res['h5_shuf_auc']:.4f} "
            f"(dAUC={res['order_delta_auc']:+.4f})",
            flush=True,
        )
        t_lr = res["trades_tk10_th55"]["lr"]
        t_hr = res["trades_tk10_th55"]["h5_real"]
        t_hs = res["trades_tk10_th55"]["h5_shuf"]
        print(
            f"    th=0.55 TK10: LR n={t_lr['n']:4d} g={t_lr['gross_bps']:+6.1f}b net={t_lr['net_tk10_bps']:+6.1f}b | "
            f"REAL n={t_hr['n']:4d} g={t_hr['gross_bps']:+6.1f}b net={t_hr['net_tk10_bps']:+6.1f}b | "
            f"SHUF n={t_hs['n']:4d} g={t_hs['gross_bps']:+6.1f}b net={t_hs['net_tk10_bps']:+6.1f}b",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.time()
    df = build_panel()
    h4 = run_h4(df)
    h5 = run_h5(df)
    summary = {
        "symbol": SYMBOL,
        "fee_tier": "TK10",
        "fee_rt_bps": TK10_BPS,
        "period": "2024-01-01 to 2026-06-30",
        "rows_5m": int(len(df)),
        "elapsed_s": round(time.time() - t0, 1),
        "h4_fokker_planck_vs_lr": h4,
        "h5_state_vector_vs_lr": h5,
    }
    Path("exp_h4_h5_btc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] exp_h4_h5_btc finished in {summary['elapsed_s']}s. Wrote exp_h4_h5_btc_summary.json", flush=True)


if __name__ == "__main__":
    main()
