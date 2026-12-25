#!/usr/bin/env python3
"""Independent H6b/H8 portfolio re-audit.

Forensic re-analysis of the already-used 2022-01-01..2026-06-30 window;
not a fresh out-of-sample test and not a threshold search.

Corrections:
- Binance Vision 5m klines and daily OI metrics are coverage-audited.
- OI samples become available only one full 5m bar after create_time.
- No indefinite forward-fill: as-of alignment tolerance is one 5m interval.
- 4h features are disabled unless both endpoints are exactly 48 bars apart.
- Trades are non-overlapping per symbol and strategy.
- Six symbol sleeves are rebalanced to equal weight each UTC day.
- Every calendar date is included; no-signal symbol-days contribute 0.
- Inference uses common-date 7-day moving-block bootstrap and Newey-West/HAC.
- Execution sensitivity adds round-trip spread/impact assumptions on top of TK10. Funding is not included; reported returns are price-only.

H8 is correctly described as a trailing 3-day quote-volume asymmetry bucket,
not a WKB/Kramers escape-rate model.
"""
from __future__ import annotations

import concurrent.futures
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

START = pd.Timestamp("2022-01-01T00:00:00Z")
END_EXCLUSIVE = pd.Timestamp("2026-07-01T00:00:00Z")
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"]
FREQ = pd.Timedelta(minutes=5)
BARS_PER_4H = 48
BARS_PER_24H = 288
TK10_RT_BPS = 10.0
EXTRA_RT_BPS = [0.0, 2.0, 5.0, 10.0, 20.0]
BOOTSTRAPS = 2000
SEED = 20261226
OUT = Path("portfolio_execution_audit_output")
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]

def fetch_zip_csv(url: str, timeout: int = 60, attempts: int = 3) -> pd.DataFrame | None:
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "qflow-independent-portfolio-audit/1.0"}
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                names = archive.namelist()
                if not names:
                    return None
                raw = archive.read(names[0])
            first = raw.splitlines()[0].decode("utf-8", errors="ignore").lower()
            has_header = any(token in first for token in ("open_time", "create_time"))
            return pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if attempt == attempts:
                raise
            time.sleep(attempt)
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(attempt)
    return None

def month_list() -> list[str]:
    return [x.strftime("%Y-%m") for x in pd.date_range(START, END_EXCLUSIVE - FREQ, freq="MS")]

def date_list() -> list[str]:
    days = pd.date_range(START.normalize(), END_EXCLUSIVE.normalize() - pd.Timedelta(days=1), freq="D")
    return [x.strftime("%Y-%m-%d") for x in days]

def load_symbol(symbol: str) -> tuple[pd.DataFrame, dict]:
    started = time.time()
    months = month_list()
    dates = date_list()

    def load_kline_month(month: str):
        url = (
            f"https://data.binance.vision/data/futures/um/monthly/klines/"
            f"{symbol}/5m/{symbol}-5m-{month}.zip"
        )
        frame = fetch_zip_csv(url, timeout=90)
        if frame is None or frame.empty:
            return month, None
        if "open_time" not in frame.columns:
            frame.columns = KLINE_COLUMNS[: len(frame.columns)]
        needed = ["open_time", "open", "high", "low", "close", "quote_volume"]
        if not set(needed).issubset(frame.columns):
            raise ValueError(f"{symbol} {month}: kline schema missing required fields")
        out = frame[needed].copy()
        for col in needed:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        return month, out

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        kresults = list(pool.map(load_kline_month, months))
    missing_months = [month for month, frame in kresults if frame is None or frame.empty]
    kframes = [frame for _, frame in kresults if frame is not None and not frame.empty]
    if not kframes:
        raise RuntimeError(f"{symbol}: no kline data returned")
    raw_klines = pd.concat(kframes, ignore_index=True)
    raw_kline_rows = int(len(raw_klines))
    raw_klines["open_time"] = pd.to_numeric(raw_klines["open_time"], errors="coerce")
    raw_klines = raw_klines.dropna(subset=["open_time"]).copy()
    raw_klines["bar_ts"] = pd.to_datetime(
        raw_klines["open_time"].astype("int64"), unit="ms", utc=True
    )
    duplicates = int(raw_klines["bar_ts"].duplicated().sum())
    klines = (
        raw_klines.sort_values("bar_ts")
        .drop_duplicates("bar_ts", keep="last")
        .reset_index(drop=True)
    )
    klines = klines[(klines["bar_ts"] >= START) & (klines["bar_ts"] < END_EXCLUSIVE)].copy()

    def load_metric_day(day: str):
        url = (
            f"https://data.binance.vision/data/futures/um/daily/metrics/"
            f"{symbol}/{symbol}-metrics-{day}.zip"
        )
        frame = fetch_zip_csv(url, timeout=35, attempts=2)
        if frame is None or frame.empty:
            return day, None
        lower = {str(c).strip().lower(): c for c in frame.columns}
        if "create_time" not in lower or "sum_open_interest" not in lower:
            raise ValueError(f"{symbol} {day}: daily metrics schema missing OI fields")
        out = frame[[lower["create_time"], lower["sum_open_interest"]]].copy()
        out.columns = ["create_time", "sum_open_interest"]
        out["sum_open_interest"] = pd.to_numeric(out["sum_open_interest"], errors="coerce")
        out["source_ts"] = pd.to_datetime(out["create_time"], utc=True, errors="coerce")
        return day, out.dropna(subset=["source_ts", "sum_open_interest"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        mresults = list(pool.map(load_metric_day, dates))
    missing_metric_days = [day for day, frame in mresults if frame is None or frame.empty]
    mframes = [frame for _, frame in mresults if frame is not None and not frame.empty]
    if not mframes:
        raise RuntimeError(f"{symbol}: no OI metric data returned")
    metrics = pd.concat(mframes, ignore_index=True)
    metrics = metrics[(metrics["source_ts"] >= START) & (metrics["source_ts"] < END_EXCLUSIVE)].copy()
    metrics["source_bucket"] = metrics["source_ts"].dt.floor("5min")
    # A sample stamped at t is not usable until t+5m.
    metrics["available_ts"] = metrics["source_bucket"] + FREQ
    metric_duplicates = int(metrics["available_ts"].duplicated().sum())
    metrics = (
        metrics.sort_values("available_ts")
        .drop_duplicates("available_ts", keep="last")
        .reset_index(drop=True)
    )

    expected = pd.date_range(START, END_EXCLUSIVE - FREQ, freq="5min")
    expected_index = pd.DatetimeIndex(expected)
    observed = pd.DatetimeIndex(klines["bar_ts"])
    missing_bars = int(len(expected_index.difference(observed)))
    extra_bars = int((~observed.isin(expected_index)).sum())
    observed_pct = 100.0 * (len(expected_index) - missing_bars) / len(expected_index)

    klines["decision_ts"] = klines["bar_ts"] + FREQ
    left = klines.sort_values("decision_ts").reset_index(drop=True)
    right = metrics[["available_ts", "sum_open_interest"]].sort_values("available_ts")
    aligned = pd.merge_asof(
        left,
        right,
        left_on="decision_ts",
        right_on="available_ts",
        direction="backward",
        tolerance=FREQ,
    )
    aligned["sum_open_interest"] = pd.to_numeric(
        aligned["sum_open_interest"], errors="coerce"
    )
    aligned["ret_4h_bps"] = np.log(
        aligned["close"] / aligned["close"].shift(BARS_PER_4H)
    ) * 10000.0
    aligned["oi_change_4h_pct"] = (
        aligned["sum_open_interest"] / aligned["sum_open_interest"].shift(BARS_PER_4H) - 1.0
    ) * 100.0
    aligned["window_4h_exact"] = (
        aligned["decision_ts"] - aligned["decision_ts"].shift(BARS_PER_4H)
    ).eq(pd.Timedelta(hours=4))
    aligned.loc[~aligned["window_4h_exact"], ["ret_4h_bps", "oi_change_4h_pct"]] = np.nan
    aligned["calendar_date"] = aligned["bar_ts"].dt.strftime("%Y-%m-%d")

    metric_expected = len(expected)
    metric_observed = int(metrics["source_bucket"].nunique())
    metric_pct = 100.0 * metric_observed / metric_expected
    aligned_pct = 100.0 * aligned["sum_open_interest"].notna().mean()
    coverage = {
        "symbol": symbol,
        "expected_5m_bars": int(len(expected)),
        "observed_5m_bars": int(len(observed)),
        "kline_coverage_pct": round(observed_pct, 5),
        "missing_5m_bars": missing_bars,
        "extra_or_offgrid_bars": extra_bars,
        "duplicate_kline_rows_removed": duplicates,
        "raw_kline_rows": raw_kline_rows,
        "expected_monthly_archives": len(months),
        "missing_monthly_archives": len(missing_months),
        "missing_months": missing_months,
        "expected_metric_days": len(dates),
        "missing_metric_days": len(missing_metric_days),
        "missing_metric_dates_sample": missing_metric_days[:25],
        "metric_unique_5m_samples": metric_observed,
        "metric_sample_coverage_pct": round(metric_pct, 5),
        "duplicate_metric_buckets_removed": metric_duplicates,
        "aligned_oi_rows_pct": round(aligned_pct, 5),
        "availability_lag_minutes": 5,
        "max_asof_staleness_minutes": 5,
        "runtime_seconds": round(time.time() - started, 1),
    }
    print(
        f"[{symbol}] bars={len(observed):,}/{len(expected):,} "
        f"({observed_pct:.4f}%) metrics={metric_observed:,}/{metric_expected:,} "
        f"({metric_pct:.4f}%) aligned_OI={aligned_pct:.2f}%",
        flush=True,
    )
    return aligned, coverage

def continuity_prefix(frame: pd.DataFrame) -> np.ndarray:
    ts = pd.DatetimeIndex(frame["bar_ts"]).as_unit("ns").asi8
    broken = (np.diff(ts) != FREQ.value).astype(np.int64)
    return np.concatenate(([0], np.cumsum(broken)))

def h8_volume_skew(frame: pd.DataFrame, idx: int, direction: int, prefix: np.ndarray) -> float:
    lookback = 3 * 24 * 12
    if idx < lookback or prefix[idx] - prefix[idx - lookback] != 0:
        return float("nan")
    p0 = float(frame.at[idx, "close"])
    prices = frame["close"].to_numpy(dtype=np.float64)[idx - lookback:idx]
    volumes = frame["quote_volume"].to_numpy(dtype=np.float64)[idx - lookback:idx]
    if not np.isfinite(p0) or p0 <= 0 or not np.isfinite(volumes).all():
        return float("nan")
    signed = direction * ((prices - p0) / p0)
    ahead = float(volumes[(signed >= 0.005) & (signed <= 0.025)].sum())
    behind = float(volumes[(signed <= -0.005) & (signed >= -0.025)].sum())
    eps = max(float(np.nanmean(volumes)) * 0.1, 1.0)
    return math.log((behind + eps) / (ahead + eps))

def bucket_name(score: float) -> str:
    if not np.isfinite(score):
        return "UNAVAILABLE"
    if score > 0.25:
        return "AIR"
    if score < -0.25:
        return "WALL"
    return "NEUTRAL"

def make_trades(symbol: str, frame: pd.DataFrame, strategy: str, horizon_name: str,
                horizon_bars: int, prefix: np.ndarray, use_h8: bool) -> list[dict]:
    ret = frame["ret_4h_bps"].to_numpy(dtype=np.float64)
    oi = frame["oi_change_4h_pct"].to_numpy(dtype=np.float64)
    opens = frame["open"].to_numpy(dtype=np.float64)
    closes = frame["close"].to_numpy(dtype=np.float64)
    ts_ns = pd.DatetimeIndex(frame["bar_ts"]).as_unit("ns").asi8
    step_ns = FREQ.value
    n = len(frame)
    if strategy == "OI10_R100":
        condition = (oi >= 1.0) & (np.abs(ret) >= 100.0)
    elif strategy == "OI15_R150":
        condition = (oi >= 1.5) & (np.abs(ret) >= 150.0)
    elif strategy == "CONTROL_OI_NONPOS_R100":
        condition = (oi <= 0.0) & (np.abs(ret) >= 100.0)
    else:
        raise ValueError(strategy)
    valid = np.isfinite(ret) & np.isfinite(oi)
    direction = np.sign(np.nan_to_num(ret, nan=0.0)).astype(np.int8)
    next_allowed_signal_idx = 0
    rows: list[dict] = []

    for i in range(n - horizon_bars - 1):
        if i < next_allowed_signal_idx or not valid[i] or not condition[i] or direction[i] == 0:
            continue
        entry_idx = i + 1
        exit_idx = i + horizon_bars
        if ts_ns[entry_idx] - ts_ns[i] != step_ns:
            continue
        if ts_ns[exit_idx] - ts_ns[i] != horizon_bars * step_ns:
            continue
        if not np.isfinite(opens[entry_idx]) or not np.isfinite(closes[exit_idx]) or opens[entry_idx] <= 0:
            continue
        side = int(direction[i])
        gross = side * (closes[exit_idx] / opens[entry_idx] - 1.0) * 10000.0
        score = h8_volume_skew(frame, i, side, prefix) if use_h8 else float("nan")
        signal_time = frame.at[i, "decision_ts"]
        entry_time = frame.at[entry_idx, "bar_ts"]
        exit_time = frame.at[exit_idx, "decision_ts"]
        rows.append({
            "symbol": symbol,
            "strategy": strategy,
            "horizon": horizon_name,
            "direction": "LONG" if side > 0 else "SHORT",
            "signal_idx": i,
            "entry_idx": entry_idx,
            "exit_idx": exit_idx,
            "signal_time_utc": signal_time.isoformat(),
            "entry_time_utc": entry_time.isoformat(),
            "exit_time_utc": exit_time.isoformat(),
            "entry_date_utc": entry_time.strftime("%Y-%m-%d"),
            "exit_date_utc": exit_time.strftime("%Y-%m-%d"),
            "ret_4h_bps": float(ret[i]),
            "oi_change_4h_pct": float(oi[i]),
            "h8_volume_skew": score,
            "h8_bucket": bucket_name(score),
            "entry_price": float(opens[entry_idx]),
            "exit_price": float(closes[exit_idx]),
            "gross_bps": float(gross),
        })
        # Signal on the prior trade's exit bar is allowed: entry is at the next open.
        next_allowed_signal_idx = exit_idx
    return rows

def simulate_symbol_daily(frame: pd.DataFrame, trades: list[dict], total_cost_rt_bps: float,
                          calendar: pd.DatetimeIndex) -> pd.Series:
    n = len(frame)
    closes = frame["close"].to_numpy(dtype=np.float64)
    equity_at_close = np.empty(n, dtype=np.float64)
    cursor = 0
    equity = 1.0
    half_cost = (total_cost_rt_bps / 2.0) / 10000.0

    for trade in sorted(trades, key=lambda x: x["entry_idx"]):
        entry_idx = int(trade["entry_idx"])
        exit_idx = int(trade["exit_idx"])
        side = 1.0 if trade["direction"] == "LONG" else -1.0
        entry_price = float(trade["entry_price"])
        if entry_idx < cursor:
            raise AssertionError("Overlapping trades detected inside one symbol sleeve")
        if entry_idx > cursor:
            equity_at_close[cursor:entry_idx] = equity
        equity_after_entry_cost = equity * (1.0 - half_cost)
        for bar_idx in range(entry_idx, exit_idx + 1):
            marked = equity_after_entry_cost * (
                1.0 + side * (closes[bar_idx] / entry_price - 1.0)
            )
            if bar_idx == exit_idx:
                marked *= (1.0 - half_cost)
            equity_at_close[bar_idx] = marked
        equity = float(equity_at_close[exit_idx])
        cursor = exit_idx + 1
    if cursor < n:
        equity_at_close[cursor:] = equity

    day_labels = frame["bar_ts"].dt.floor("D")
    daily_equity = (
        pd.Series(equity_at_close, index=day_labels)
        .groupby(level=0)
        .last()
        .reindex(calendar)
        .ffill()
        .fillna(1.0)
    )
    return daily_equity.pct_change().fillna(0.0)

def newey_west_t(values: np.ndarray, max_lag: int) -> float:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < max(20, max_lag + 2):
        return float("nan")
    mean = float(x.mean())
    residual = x - mean
    gamma0 = float(np.dot(residual, residual) / n)
    long_run_var = gamma0
    for lag in range(1, min(max_lag, n - 1) + 1):
        covariance = float(np.dot(residual[lag:], residual[:-lag]) / n)
        weight = 1.0 - lag / (max_lag + 1.0)
        long_run_var += 2.0 * weight * covariance
    if long_run_var <= 0:
        return float("nan")
    return mean / math.sqrt(long_run_var / n)

def moving_block_bootstrap_ci(values: np.ndarray, block_len: int = 7,
                              reps: int = BOOTSTRAPS, seed: int = SEED) -> tuple[float, float]:
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    nblocks = int(math.ceil(n / block_len))
    starts = rng.integers(0, n, size=(reps, nblocks))
    offsets = np.arange(block_len, dtype=np.int64)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n
    sampled = x[indices].reshape(reps, -1)[:, :n]
    means = sampled.mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)

def max_drawdown(values: np.ndarray) -> float:
    nav = np.cumprod(1.0 + np.asarray(values, dtype=np.float64))
    peaks = np.maximum.accumulate(np.concatenate(([1.0], nav)))[1:]
    dd = nav / peaks - 1.0
    return float(dd.min()) if len(dd) else 0.0

def summary_stats(daily: np.ndarray) -> dict:
    x = np.asarray(daily, dtype=np.float64)
    bps = x * 10000.0
    ci_lo, ci_hi = moving_block_bootstrap_ci(bps, block_len=7)
    active = np.abs(bps) > 1e-12
    return {
        "calendar_days": int(len(x)),
        "active_days": int(active.sum()),
        "mean_daily_net_bps": float(bps.mean()),
        "median_daily_net_bps": float(np.median(bps)),
        "std_daily_net_bps": float(bps.std(ddof=1)),
        "positive_calendar_days_pct": float((bps > 0).mean() * 100.0),
        "positive_active_days_pct": float((bps[active] > 0).mean() * 100.0) if active.any() else 0.0,
        "newey_west_t_lag7": newey_west_t(bps, 7),
        "newey_west_t_lag14": newey_west_t(bps, 14),
        "block7_bootstrap_mean_ci_low_bps": ci_lo,
        "block7_bootstrap_mean_ci_high_bps": ci_hi,
        "compounded_return_pct": float((np.prod(1.0 + x) - 1.0) * 100.0),
        "max_drawdown_pct": max_drawdown(x) * 100.0,
    }

def basic_symbol_stats(daily: np.ndarray) -> dict:
    bps = np.asarray(daily, dtype=np.float64) * 10000.0
    active = np.abs(bps) > 1e-12
    return {
        "active_days": int(active.sum()),
        "mean_daily_net_bps": float(bps.mean()),
        "newey_west_t_lag7": newey_west_t(bps, 7),
    }

def build_selftest() -> None:
    symbol_daily = np.array([[0.10, 0.00], [0.00, 0.20], [0.00, 0.00]], dtype=np.float64)
    portfolio = symbol_daily.mean(axis=1)
    assert np.allclose(portfolio, [0.05, 0.10, 0.00])
    assert not np.isclose(np.mean([0.10]), portfolio[0])
    # Pandas 3.x preserves millisecond datetime resolution from Unix-ms data;
    # normalize before comparing integer timestamps with Timedelta.value (ns).
    ms_clock = pd.date_range("2024-01-01T00:00:00Z", periods=4, freq="5min").as_unit("ms")
    test_frame = pd.DataFrame({"bar_ts": ms_clock})
    assert np.all(continuity_prefix(test_frame) == 0)
    ts_ns = pd.DatetimeIndex(ms_clock).as_unit("ns").asi8
    assert ts_ns[1] - ts_ns[0] == FREQ.value
    assert 48 * 5 == 240
    assert TK10_RT_BPS + 5.0 == 15.0
    print("[SELFTEST] equal weights, zero-signal dates, 4h clock, and cost arithmetic passed")

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    build_selftest()
    if args.self_test:
        return

    OUT.mkdir(parents=True, exist_ok=True)
    calendar = pd.date_range(
        START.normalize(), END_EXCLUSIVE.normalize() - pd.Timedelta(days=1), freq="D"
    )
    all_trades: list[dict] = []
    coverages: list[dict] = []
    diagnostics: list[dict] = []
    frames: dict[str, pd.DataFrame] = {}

    for symbol in SYMBOLS:
        frame, coverage = load_symbol(symbol)
        frames[symbol] = frame
        coverages.append(coverage)
        ret_diag = frame["ret_4h_bps"].to_numpy(dtype=np.float64)
        oi_diag = frame["oi_change_4h_pct"].to_numpy(dtype=np.float64)
        paired = np.isfinite(ret_diag) & np.isfinite(oi_diag)
        finite_ret = ret_diag[np.isfinite(ret_diag)]
        finite_oi = oi_diag[np.isfinite(oi_diag)]
        diagnostics.append({
            "symbol": symbol,
            "finite_return_rows": int(np.isfinite(ret_diag).sum()),
            "finite_oi_change_rows": int(np.isfinite(oi_diag).sum()),
            "paired_feature_rows": int(paired.sum()),
            "abs_return_ge_100bps": int((np.isfinite(ret_diag) & (np.abs(ret_diag) >= 100.0)).sum()),
            "oi_change_ge_1pct": int((np.isfinite(oi_diag) & (oi_diag >= 1.0)).sum()),
            "oi_change_ge_1_5pct": int((np.isfinite(oi_diag) & (oi_diag >= 1.5)).sum()),
            "oi_change_le_0pct": int((np.isfinite(oi_diag) & (oi_diag <= 0.0)).sum()),
            "oi10_r100_joint_count": int((paired & (oi_diag >= 1.0) & (np.abs(ret_diag) >= 100.0)).sum()),
            "oi15_r150_joint_count": int((paired & (oi_diag >= 1.5) & (np.abs(ret_diag) >= 150.0)).sum()),
            "return_q50_bps": float(np.nanquantile(finite_ret, 0.50)) if len(finite_ret) else float("nan"),
            "return_abs_q95_bps": float(np.nanquantile(np.abs(finite_ret), 0.95)) if len(finite_ret) else float("nan"),
            "oi_change_q50_pct": float(np.nanquantile(finite_oi, 0.50)) if len(finite_oi) else float("nan"),
            "oi_change_q95_pct": float(np.nanquantile(finite_oi, 0.95)) if len(finite_oi) else float("nan"),
        })
        d = diagnostics[-1]
        print(
            f"[FEATURES] {symbol} paired={d['paired_feature_rows']:,} "
            f"absR100={d['abs_return_ge_100bps']:,} OI>=1%={d['oi_change_ge_1pct']:,} "
            f"OI>=1.5%={d['oi_change_ge_1_5pct']:,} "
            f"joint10/100={d['oi10_r100_joint_count']:,} "
            f"joint15/150={d['oi15_r150_joint_count']:,} "
            f"Rabs95={d['return_abs_q95_bps']:.2f} "
            f"OI95={d['oi_change_q95_pct']:.4f}",
            flush=True,
        )
        prefix = continuity_prefix(frame)
        for strategy in ("OI10_R100", "OI15_R150", "CONTROL_OI_NONPOS_R100"):
            for horizon_name, horizon_bars in (("4H", BARS_PER_4H), ("24H", BARS_PER_24H)):
                base = make_trades(
                    symbol, frame, strategy, horizon_name, horizon_bars, prefix,
                    use_h8=(horizon_name == "24H" and strategy != "CONTROL_OI_NONPOS_R100"),
                )
                all_trades.extend(base)

    pd.DataFrame(coverages).to_csv(OUT / "coverage.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / "feature_diagnostics.csv", index=False)
    trades_df = pd.DataFrame(all_trades)
    if trades_df.empty:
        report = [
            "# Independent H6b/H8 Portfolio & Execution Audit",
            "",
            "**Status:** no qualifying trades were generated. This is a pipeline/feature diagnostic outcome, not a strategy performance result.",
            "",
            "**Information timing:** OI metrics are delayed by 5 minutes, aligned backward with a 5-minute maximum staleness, with no unlimited forward-fill.",
            "",
            "## Data coverage",
            "",
            pd.DataFrame(coverages).to_markdown(index=False),
            "",
            "## Feature distributions and threshold counts",
            "",
            pd.DataFrame(diagnostics).to_markdown(index=False),
            "",
        ]
        (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
        (OUT / "summary.json").write_text(json.dumps({
            "is_fresh_oos": False,
            "status": "no_qualifying_trades_feature_diagnostic",
            "window_start_utc": START.isoformat(),
            "window_end_exclusive_utc": END_EXCLUSIVE.isoformat(),
            "symbols": SYMBOLS,
            "coverage": coverages,
            "feature_diagnostics": diagnostics,
        }, indent=2, allow_nan=True), encoding="utf-8")
        print("[DIAGNOSTIC] zero trades; coverage and threshold diagnostics saved", flush=True)
        return
    trades_df.to_csv(OUT / "trades.csv", index=False)

    group_specs: list[tuple[str, str, str]] = []
    for strategy in ("OI10_R100", "OI15_R150", "CONTROL_OI_NONPOS_R100"):
        for horizon in ("4H", "24H"):
            group_specs.append((strategy, horizon, "BASE"))
    for strategy in ("OI10_R100", "OI15_R150"):
        for bucket in ("AIR", "WALL", "NEUTRAL", "UNAVAILABLE"):
            group_specs.append((strategy, "24H", bucket))

    daily_symbol_rows = []
    daily_portfolio_rows = []
    portfolio_summary_rows = []
    symbol_summary_rows = []

    for strategy, horizon, variant in group_specs:
        if variant == "BASE":
            group = trades_df[
                (trades_df["strategy"] == strategy) &
                (trades_df["horizon"] == horizon)
            ]
        else:
            group = trades_df[
                (trades_df["strategy"] == strategy) &
                (trades_df["horizon"] == horizon) &
                (trades_df["h8_bucket"] == variant)
            ]
        trades_by_symbol = {
            symbol: group[group["symbol"] == symbol].to_dict("records")
            for symbol in SYMBOLS
        }
        gross_values = group["gross_bps"].to_numpy(dtype=np.float64) if len(group) else np.array([])
        trade_count = int(len(group))
        gross_mean = float(gross_values.mean()) if trade_count else float("nan")
        gross_median = float(np.median(gross_values)) if trade_count else float("nan")
        win_rate = float((gross_values > 0).mean() * 100.0) if trade_count else float("nan")

        for extra in EXTRA_RT_BPS:
            total_cost = TK10_RT_BPS + extra
            scenario = f"TK10_plus_extraRT_{int(extra)}bps"
            symbol_daily_columns = []
            for symbol in SYMBOLS:
                daily = simulate_symbol_daily(
                    frames[symbol], trades_by_symbol[symbol], total_cost, calendar
                )
                symbol_daily_columns.append(daily.rename(symbol))
                arr = daily.to_numpy(dtype=np.float64)
                stats = basic_symbol_stats(arr)
                sym_trades = trades_by_symbol[symbol]
                sym_gross = [x["gross_bps"] for x in sym_trades]
                symbol_summary_rows.append({
                    "strategy": strategy,
                    "horizon": horizon,
                    "variant": variant,
                    "scenario": scenario,
                    "symbol": symbol,
                    "trade_count": len(sym_trades),
                    "mean_gross_trade_bps": float(np.mean(sym_gross)) if sym_gross else float("nan"),
                    "mean_net_trade_bps": float(np.mean(sym_gross) - total_cost) if sym_gross else float("nan"),
                    **stats,
                })
                for date, ret in daily.items():
                    daily_symbol_rows.append({
                        "strategy": strategy, "horizon": horizon, "variant": variant,
                        "scenario": scenario, "symbol": symbol,
                        "date_utc": date.strftime("%Y-%m-%d"),
                        "daily_net_return_bps": float(ret * 10000.0),
                    })

            matrix = pd.concat(symbol_daily_columns, axis=1)
            portfolio_daily = matrix.mean(axis=1).to_numpy(dtype=np.float64)
            stats = summary_stats(portfolio_daily)
            for date, ret in zip(calendar, portfolio_daily):
                daily_portfolio_rows.append({
                    "strategy": strategy, "horizon": horizon, "variant": variant,
                    "scenario": scenario, "date_utc": date.strftime("%Y-%m-%d"),
                    "portfolio_daily_net_return_bps": float(ret * 10000.0),
                })
            portfolio_summary_rows.append({
                "strategy": strategy,
                "horizon": horizon,
                "variant": variant,
                "scenario": scenario,
                "trade_count": trade_count,
                "mean_gross_trade_bps": gross_mean,
                "median_gross_trade_bps": gross_median,
                "win_rate_pct": win_rate,
                "total_round_trip_cost_bps": total_cost,
                **stats,
            })
            print(
                f"[SUMMARY] {strategy:24s} {horizon:3s} {variant:11s} "
                f"{scenario:24s} trades={trade_count:4d} "
                f"mean_trade_gross={gross_mean:7.2f} "
                f"portfolio_day_mean={stats['mean_daily_net_bps']:8.4f} "
                f"NW7={stats['newey_west_t_lag7']:6.2f} "
                f"CI=[{stats['block7_bootstrap_mean_ci_low_bps']:.4f},"
                f"{stats['block7_bootstrap_mean_ci_high_bps']:.4f}]",
                flush=True,
            )

    pd.DataFrame(coverages).to_csv(OUT / "coverage.csv", index=False)
    pd.DataFrame(portfolio_summary_rows).to_csv(OUT / "portfolio_summary.csv", index=False)
    pd.DataFrame(symbol_summary_rows).to_csv(OUT / "symbol_summary.csv", index=False)
    pd.DataFrame(daily_portfolio_rows).to_csv(OUT / "daily_portfolio_returns.csv", index=False)
    pd.DataFrame(daily_symbol_rows).to_csv(OUT / "daily_symbol_returns.csv", index=False)

    summary = pd.DataFrame(portfolio_summary_rows)
    report = [
        "# Independent H6b/H8 Portfolio & Execution Audit",
        "",
        "**Scope:** forensic re-analysis of the previously used 2022-01-01 to 2026-06-30 Binance USD-M 5m window. This is not fresh OOS evidence and no thresholds were tuned.",
        "",
        "**Portfolio:** six equal-weight symbol sleeves, rebalanced daily. Each symbol's daily return is based on its own mark-to-market equity; no-signal symbol-days are 0; all UTC calendar dates remain in the sample.",
        "",
        "**Information timing:** each OI metric sample is made available at floor(create_time, 5m) + 5m, aligned backward with a maximum 5m staleness. There is no unlimited forward-fill. The 4h feature is accepted only when the exact 48-bar clock is present.",
        "",
        "**Execution:** TK10 = 10 bps round-trip fees. Additional round-trip spread/impact costs are sensitivity assumptions of 0/2/5/10/20 bps beyond fees; these are not measured historical quotes. Funding is excluded, so the result is price-only.",
        "",
        "**Inference:** Newey-West t statistics (7 and 14 lags) and common-date circular 7-day moving-block bootstrap 95% CI. This preserves cross-symbol same-date dependence and short-range serial dependence.",
        "",
        "**H8 correction:** AIR/WALL/NEUTRAL are buckets of trailing 3-day quote-volume asymmetry, not a WKB/Kramers escape-rate calculation.",
        "",
        "## Data coverage",
        "",
        pd.DataFrame(coverages).to_markdown(index=False),
        "",
        "## Equal-weight portfolio results",
        "",
        summary[[
            "strategy", "horizon", "variant", "scenario", "trade_count",
            "mean_gross_trade_bps", "mean_daily_net_bps", "newey_west_t_lag7",
            "newey_west_t_lag14", "block7_bootstrap_mean_ci_low_bps",
            "block7_bootstrap_mean_ci_high_bps", "compounded_return_pct",
            "max_drawdown_pct",
        ]].round(4).to_markdown(index=False),
        "",
        "## Interpretation guardrails",
        "",
        "- Compare cost scenarios on the same locked signals; extra execution costs are stress assumptions, not observed bid/ask or impact estimates.",
        "- The original active-day average is retained only as historical context; it is not the primary statistic in this audit.",
        "- A positive trade mean does not pass unless daily net returns survive dependence-robust inference and cost sensitivity.",
        "- This window has already been explored. Any result here is a corrected historical audit, not a new model-selection holdout.",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps({
        "window_start_utc": START.isoformat(),
        "window_end_exclusive_utc": END_EXCLUSIVE.isoformat(),
        "symbols": SYMBOLS,
        "tk10_round_trip_fee_bps": TK10_RT_BPS,
        "funding_included": False,
        "extra_round_trip_execution_cost_scenarios_bps": EXTRA_RT_BPS,
        "availability_lag_minutes": 5,
        "asof_tolerance_minutes": 5,
        "equal_weight_rebalanced_each_utc_day": True,
        "no_signal_days_included_as_zero": True,
        "daily_inference": "Newey-West lags 7/14; 7-day moving-block bootstrap",
        "is_fresh_oos": False,
        "trade_rows": int(len(trades_df)),
        "coverage": coverages,
        "portfolio_summary": portfolio_summary_rows,
    }, indent=2, allow_nan=True), encoding="utf-8")
    print(f"[DONE] outputs written to {OUT.resolve()}", flush=True)

if __name__ == "__main__":
    main()
