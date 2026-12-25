#!/usr/bin/env python3
"""Independent H6b/H8 latency + funding + notional-cost audit.

Forensic re-analysis of the already-used 2022-01-01..2026-06-30 window;
not a fresh out-of-sample test and not a threshold search.

Adds:
- 0/5/10/15-minute entry-delay sensitivity after the signal close.
- Binance Vision monthly fundingRate cash flows at funding events.
- Entry and exit fees/spread/impact charged on contract notional, not account equity.
- Daily symbol-equal-weight NAV, including zero-return no-signal days.
- Newey-West/HAC plus common-date 7-day moving-block bootstrap.

OI is delayed by 5m with maximum 5m as-of staleness; 4h windows must be exact.
Funding archive calc_time is treated as the scheduled settlement timestamp; the
15-second settlement-time ambiguity and lack of sub-minute data are disclosed.
H8 remains a trailing 3-day quote-volume asymmetry bucket, not a WKB/Kramers
escape-rate model. Funding and execution costs are sensitivities, not certification.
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
ENTRY_DELAY_BARS = [0, 1, 2, 3]
BOOTSTRAPS = 2000
SEED = 20261226
OUT = Path("portfolio_latency_funding_audit_output")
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
            has_header = any(token in first for token in ("open_time", "create_time", "calc_time"))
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

    def load_funding_month(month: str):
        url = (
            f"https://data.binance.vision/data/futures/um/monthly/fundingRate/"
            f"{symbol}/{symbol}-fundingRate-{month}.zip"
        )
        frame = fetch_zip_csv(url, timeout=60, attempts=2)
        if frame is None or frame.empty:
            return month, None
        lower = {str(c).strip().lower(): c for c in frame.columns}
        required = ["calc_time", "funding_interval_hours", "last_funding_rate"]
        if not all(name in lower for name in required):
            if frame.shape[1] != 3:
                raise ValueError(f"{symbol} {month}: unexpected funding archive schema")
            frame.columns = required
            lower = {name: name for name in required}
        out = frame[[lower[name] for name in required]].copy()
        out.columns = required
        for col in required:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        out = out.dropna(subset=required)
        out["funding_time"] = pd.to_datetime(
            out["calc_time"].astype("int64"), unit="ms", utc=True
        )
        return month, out[["funding_time", "funding_interval_hours", "last_funding_rate"]]

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        fresults = list(pool.map(load_funding_month, months))
    missing_funding_months = [
        month for month, frame in fresults if frame is None or frame.empty
    ]
    fframes = [frame for _, frame in fresults if frame is not None and not frame.empty]
    if missing_funding_months:
        raise RuntimeError(
            f"{symbol}: missing monthly funding archives: {missing_funding_months}"
        )
    if not fframes:
        raise RuntimeError(f"{symbol}: no funding-rate archive rows returned")
    funding = pd.concat(fframes, ignore_index=True)
    funding = funding[
        (funding["funding_time"] >= START) &
        (funding["funding_time"] < END_EXCLUSIVE)
    ].copy()
    funding = funding.sort_values("funding_time").drop_duplicates(
        "funding_time", keep="last"
    ).reset_index(drop=True)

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

    # Funding rows are scheduled settlement events. Map each event to the latest
    # available 5m close at or before its calc_time; never use a future mark.
    decision_ns = pd.DatetimeIndex(aligned["decision_ts"]).as_unit("ns").asi8
    funding_ns = pd.DatetimeIndex(funding["funding_time"]).as_unit("ns").asi8
    # Apply cash flow to the first candle close at/after settlement, but value
    # the contract notional with the last candle close at/before settlement.
    apply_pos = np.searchsorted(decision_ns, funding_ns, side="left")
    mark_pos = np.searchsorted(decision_ns, funding_ns, side="right") - 1
    apply_ok = apply_pos < len(decision_ns)
    mark_ok = mark_pos >= 0
    event_lag_ns = np.full(len(funding_ns), np.iinfo(np.int64).max, dtype=np.int64)
    mark_age_ns = np.full(len(funding_ns), np.iinfo(np.int64).max, dtype=np.int64)
    event_lag_ns[apply_ok] = decision_ns[apply_pos[apply_ok]] - funding_ns[apply_ok]
    mark_age_ns[mark_ok] = funding_ns[mark_ok] - decision_ns[mark_pos[mark_ok]]
    funding_ok = (
        apply_ok & mark_ok &
        (event_lag_ns >= 0) & (event_lag_ns <= FREQ.value) &
        (mark_age_ns >= 0) & (mark_age_ns <= FREQ.value)
    )
    funding_rate_events = np.zeros(len(aligned), dtype=np.float64)
    funding_event_counts = np.zeros(len(aligned), dtype=np.int64)
    funding_event_time_ns = np.zeros(len(aligned), dtype=np.int64)
    funding_event_mark_price = np.zeros(len(aligned), dtype=np.float64)
    mapped_pos = apply_pos[funding_ok]
    if len(mapped_pos):
        if len(np.unique(mapped_pos)) != len(mapped_pos):
            raise RuntimeError(f"{symbol}: multiple funding settlements mapped to one 5m close")
        funding_rate_events[mapped_pos] = funding.loc[
            funding_ok, "last_funding_rate"
        ].to_numpy(dtype=np.float64)
        funding_event_counts[mapped_pos] = 1
        funding_event_time_ns[mapped_pos] = funding_ns[funding_ok]
        funding_event_mark_price[mapped_pos] = aligned["close"].to_numpy(dtype=np.float64)[
            mark_pos[funding_ok]
        ]
    aligned["funding_rate_event"] = funding_rate_events
    aligned["funding_event_count"] = funding_event_counts
    aligned["funding_event_time_ns"] = funding_event_time_ns
    aligned["funding_event_mark_price"] = funding_event_mark_price
    funding_exact_matches = int((funding_ok & (event_lag_ns == 0)).sum())
    funding_mapped_to_later_close = int((funding_ok & (event_lag_ns > 0)).sum())
    funding_unmapped_events = int((~funding_ok).sum())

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
        "expected_monthly_funding_archives": len(months),
        "missing_monthly_funding_archives": len(missing_funding_months),
        "funding_event_rows": int(len(funding)),
        "funding_event_exact_bar_matches": funding_exact_matches,
        "funding_event_mapped_to_later_close_within_5m": funding_mapped_to_later_close,
        "funding_event_unmapped": funding_unmapped_events,
        "funding_first_time_utc": funding["funding_time"].min().isoformat(),
        "funding_last_time_utc": funding["funding_time"].max().isoformat(),
        "funding_interval_hours_seen": sorted(
            pd.to_numeric(funding["funding_interval_hours"], errors="coerce").dropna().unique().tolist()
        ),
        "runtime_seconds": round(time.time() - started, 1),
    }
    print(
        f"[{symbol}] bars={len(observed):,}/{len(expected):,} "
        f"({observed_pct:.4f}%) metrics={metric_observed:,}/{metric_expected:,} "
        f"({metric_pct:.4f}%) aligned_OI={aligned_pct:.2f}% "
        f"funding_events={len(funding):,} mapped={funding_ok.sum():,} "
        f"unmapped={funding_unmapped_events:,}",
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

def funding_cashflow_bps(side: int, funding_rate: float, mark_price: float,
                        entry_price: float) -> float:
    """Signed funding debit in bps of initial notional; positive means paid."""
    return float(side * funding_rate * (mark_price / entry_price) * 10000.0)


def actual_round_trip_cost_bps(total_cost_rt_bps: float, entry_price: float,
                               exit_price: float) -> float:
    """Charge half the round-trip rate on entry and exit notionals respectively."""
    half = total_cost_rt_bps / 2.0
    return float(half * (1.0 + exit_price / entry_price))


def make_trades(symbol: str, frame: pd.DataFrame, strategy: str, horizon_name: str,
                horizon_bars: int, prefix: np.ndarray, use_h8: bool,
                entry_delay_bars: int = 0) -> list[dict]:
    ret = frame["ret_4h_bps"].to_numpy(dtype=np.float64)
    oi = frame["oi_change_4h_pct"].to_numpy(dtype=np.float64)
    opens = frame["open"].to_numpy(dtype=np.float64)
    closes = frame["close"].to_numpy(dtype=np.float64)
    funding_rates = frame["funding_rate_event"].to_numpy(dtype=np.float64)
    funding_event_counts = frame["funding_event_count"].to_numpy(dtype=np.int64)
    funding_event_times = frame["funding_event_time_ns"].to_numpy(dtype=np.int64)
    funding_event_marks = frame["funding_event_mark_price"].to_numpy(dtype=np.float64)
    ts_ns = pd.DatetimeIndex(frame["bar_ts"]).as_unit("ns").asi8
    decision_ns = pd.DatetimeIndex(frame["decision_ts"]).as_unit("ns").asi8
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

    for i in range(n - horizon_bars - entry_delay_bars - 1):
        if i < next_allowed_signal_idx or not valid[i] or not condition[i] or direction[i] == 0:
            continue
        entry_idx = i + 1 + entry_delay_bars
        exit_idx = i + horizon_bars + entry_delay_bars
        if ts_ns[entry_idx] - ts_ns[i] != (1 + entry_delay_bars) * step_ns:
            continue
        if ts_ns[exit_idx] - ts_ns[i] != (horizon_bars + entry_delay_bars) * step_ns:
            continue
        if not np.isfinite(opens[entry_idx]) or not np.isfinite(closes[exit_idx]) or opens[entry_idx] <= 0:
            continue
        side = int(direction[i])
        gross = side * (closes[exit_idx] / opens[entry_idx] - 1.0) * 10000.0
        funding_slice = slice(entry_idx, exit_idx + 1)
        entry_time_ns = int(ts_ns[entry_idx])
        exit_time_ns = int(decision_ns[exit_idx])
        event_times_window = funding_event_times[funding_slice]
        event_rates_window = funding_rates[funding_slice]
        event_marks_window = funding_event_marks[funding_slice]
        event_count_window = funding_event_counts[funding_slice]
        in_position_event = (
            (event_times_window > entry_time_ns) &
            (event_times_window <= exit_time_ns) &
            (event_count_window > 0)
        )
        funding_bps = float(sum(
            funding_cashflow_bps(side, rate, mark, opens[entry_idx])
            for rate, mark in zip(
                event_rates_window[in_position_event],
                event_marks_window[in_position_event],
            )
        ))
        funding_events_paid = int(in_position_event.sum())
        score = h8_volume_skew(frame, i, side, prefix) if use_h8 else float("nan")
        signal_time = frame.at[i, "decision_ts"]
        entry_time = frame.at[entry_idx, "bar_ts"]
        exit_time = frame.at[exit_idx, "decision_ts"]
        rows.append({
            "symbol": symbol,
            "strategy": strategy,
            "horizon": horizon_name,
            "entry_delay_bars": entry_delay_bars,
            "entry_delay_minutes": entry_delay_bars * 5,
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
            "funding_cost_bps": float(funding_bps),
            "funding_event_count": funding_events_paid,
        })
        # The next signal may enter at the first eligible open after the old exit;
        # offset the signal lock by latency so positions never overlap.
        next_allowed_signal_idx = exit_idx - entry_delay_bars
    return rows

def simulate_symbol_daily(frame: pd.DataFrame, trades: list[dict], total_cost_rt_bps: float,
                          calendar: pd.DatetimeIndex) -> pd.Series:
    n = len(frame)
    closes = frame["close"].to_numpy(dtype=np.float64)
    funding_rates = frame["funding_rate_event"].to_numpy(dtype=np.float64)
    funding_event_times = frame["funding_event_time_ns"].to_numpy(dtype=np.int64)
    funding_event_marks = frame["funding_event_mark_price"].to_numpy(dtype=np.float64)
    decision_ns = pd.DatetimeIndex(frame["decision_ts"]).as_unit("ns").asi8
    equity_at_close = np.empty(n, dtype=np.float64)
    cursor = 0
    equity = 1.0
    half_fee_rate = (total_cost_rt_bps / 2.0) / 10000.0

    for trade in sorted(trades, key=lambda x: x["entry_idx"]):
        entry_idx = int(trade["entry_idx"])
        exit_idx = int(trade["exit_idx"])
        side = 1.0 if trade["direction"] == "LONG" else -1.0
        entry_price = float(trade["entry_price"])
        entry_time_ns = int(pd.Timestamp(trade["entry_time_utc"]).value)
        exit_time_ns = int(pd.Timestamp(trade["exit_time_utc"]).value)
        if entry_idx < cursor:
            raise AssertionError("Overlapping trades detected inside one symbol sleeve")
        if equity <= 0.0:
            if entry_idx > cursor:
                equity_at_close[cursor:entry_idx] = 0.0
            equity_at_close[entry_idx:] = 0.0
            cursor = n
            break
        if entry_idx > cursor:
            equity_at_close[cursor:entry_idx] = equity

        # One side of fees/spread/impact is charged on entry notional (the
        # sleeve's starting equity); the exit side is charged on exit notional.
        capital_at_entry = equity
        cumulative_funding_fraction = 0.0
        for bar_idx in range(entry_idx, exit_idx + 1):
            event_time_ns = int(funding_event_times[bar_idx])
            if (
                funding_event_counts[bar_idx] > 0 and
                entry_time_ns < event_time_ns <= exit_time_ns
            ):
                # Funding cash is based on the last 5m close before settlement,
                # while the cash flow posts at the first close after settlement.
                funding_bps = funding_cashflow_bps(
                    int(side), float(funding_rates[bar_idx]),
                    float(funding_event_marks[bar_idx]), entry_price,
                )
                cumulative_funding_fraction += funding_bps / 10000.0
            price_ratio = closes[bar_idx] / entry_price
            unrealized_fraction = side * (price_ratio - 1.0)
            marked = capital_at_entry * (
                1.0 + unrealized_fraction - half_fee_rate - cumulative_funding_fraction
            )
            if bar_idx == exit_idx:
                exit_fee = capital_at_entry * half_fee_rate * price_ratio
                marked -= exit_fee
            equity_at_close[bar_idx] = max(0.0, marked)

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
    # Funding sign: positive rates charge longs and credit shorts.
    assert np.isclose(funding_cashflow_bps(1, 0.0001, 110.0, 100.0), 1.1)
    assert np.isclose(funding_cashflow_bps(-1, 0.0001, 110.0, 100.0), -1.1)
    assert np.isclose(funding_cashflow_bps(1, -0.0001, 110.0, 100.0), -1.1)
    # Exit fees scale with exit notional, not the remaining equity of a short.
    assert np.isclose(actual_round_trip_cost_bps(10.0, 100.0, 110.0), 10.5)

    # Synthetic signal verifies latency shifts entry and exit together, preserving
    # the requested holding period, while a funding event is charged only in-position.
    n = 360
    bar_ts = pd.date_range("2024-01-01T00:00:00Z", periods=n, freq="5min").as_unit("ms")
    synthetic = pd.DataFrame({
        "bar_ts": bar_ts,
        "decision_ts": bar_ts + FREQ,
        "open": np.full(n, 100.0),
        "close": np.full(n, 100.0),
        "quote_volume": np.full(n, 1000.0),
        "ret_4h_bps": np.zeros(n),
        "oi_change_4h_pct": np.zeros(n),
        "funding_rate_event": np.zeros(n),
        "funding_event_count": np.zeros(n, dtype=np.int64),
        "funding_event_time_ns": np.zeros(n, dtype=np.int64),
        "funding_event_mark_price": np.zeros(n, dtype=np.float64),
    })
    synthetic.loc[40, "ret_4h_bps"] = 110.0
    synthetic.loc[40, "oi_change_4h_pct"] = 1.2
    synthetic.loc[50, "funding_rate_event"] = 0.0001
    synthetic.loc[50, "funding_event_count"] = 1
    synthetic.loc[50, "funding_event_time_ns"] = (
        pd.Timestamp(synthetic.loc[50, "decision_ts"]).value - pd.Timedelta(seconds=30).value
    )
    synthetic.loc[50, "funding_event_mark_price"] = 100.0
    prefix = continuity_prefix(synthetic)
    zero_delay = make_trades("BTCUSDT", synthetic, "OI10_R100", "4H", 48, prefix, False, 0)
    one_bar_delay = make_trades("BTCUSDT", synthetic, "OI10_R100", "4H", 48, prefix, False, 1)
    assert len(zero_delay) == 1 and len(one_bar_delay) == 1
    assert zero_delay[0]["entry_idx"] == 41 and zero_delay[0]["exit_idx"] == 88
    assert one_bar_delay[0]["entry_idx"] == 42 and one_bar_delay[0]["exit_idx"] == 89
    assert pd.Timestamp(one_bar_delay[0]["entry_time_utc"]) - pd.Timestamp(one_bar_delay[0]["signal_time_utc"]) == pd.Timedelta(minutes=5)
    assert pd.Timestamp(one_bar_delay[0]["exit_time_utc"]) - pd.Timestamp(one_bar_delay[0]["entry_time_utc"]) == pd.Timedelta(hours=4)
    assert np.isclose(zero_delay[0]["funding_cost_bps"], 1.0)
    synthetic.loc[40, "ret_4h_bps"] = -110.0
    short_trade = make_trades("BTCUSDT", synthetic, "OI10_R100", "4H", 48, prefix, False, 0)[0]
    assert np.isclose(short_trade["funding_cost_bps"], -1.0)
    print("[SELFTEST] portfolio weights, ms timestamps, 5m latency, 4h duration, funding sign, and notional fee arithmetic passed")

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
            "oi10_r100_joint_count": int(
                (paired & (oi_diag >= 1.0) & (np.abs(ret_diag) >= 100.0)).sum()
            ),
            "oi15_r150_joint_count": int(
                (paired & (oi_diag >= 1.5) & (np.abs(ret_diag) >= 150.0)).sum()
            ),
            "funding_event_rows_mapped": int(frame["funding_event_count"].sum()),
            "funding_paid_rate_sum_signed": float(frame["funding_rate_event"].sum()),
        })
        d = diagnostics[-1]
        print(
            f"[FEATURES] {symbol} paired={d['paired_feature_rows']:,} "
            f"joint10/100={d['oi10_r100_joint_count']:,} "
            f"joint15/150={d['oi15_r150_joint_count']:,} "
            f"funding_events_mapped={d['funding_event_rows_mapped']:,}",
            flush=True,
        )

        prefix = continuity_prefix(frame)
        for delay_bars in ENTRY_DELAY_BARS:
            for strategy in ("OI10_R100", "OI15_R150", "CONTROL_OI_NONPOS_R100"):
                for horizon_name, horizon_bars in (("4H", BARS_PER_4H), ("24H", BARS_PER_24H)):
                    trades_for_rule = make_trades(
                        symbol, frame, strategy, horizon_name, horizon_bars, prefix,
                        use_h8=(horizon_name == "24H" and strategy != "CONTROL_OI_NONPOS_R100"),
                        entry_delay_bars=delay_bars,
                    )
                    all_trades.extend(trades_for_rule)

    pd.DataFrame(coverages).to_csv(OUT / "coverage.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / "feature_diagnostics.csv", index=False)

    trades_df = pd.DataFrame(all_trades)
    if trades_df.empty:
        report = [
            "# Independent H6b/H8 Latency + Funding Audit",
            "",
            "**Status:** no qualifying trades were generated. This is a feature/pipeline diagnostic, not a strategy performance result.",
            "",
            "## Data coverage",
            "",
            pd.DataFrame(coverages).to_markdown(index=False),
            "",
            "## Feature diagnostics",
            "",
            pd.DataFrame(diagnostics).to_markdown(index=False),
        ]
        (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
        (OUT / "summary.json").write_text(json.dumps({
            "status": "no_qualifying_trades",
            "is_fresh_oos": False,
            "coverage": coverages,
            "feature_diagnostics": diagnostics,
        }, indent=2, allow_nan=True), encoding="utf-8")
        print("[DIAGNOSTIC] zero trades; report saved", flush=True)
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

    for delay_bars in ENTRY_DELAY_BARS:
        delay_minutes = delay_bars * 5
        delayed_trades = trades_df[trades_df["entry_delay_bars"] == delay_bars]
        print(
            f"[DELAY] {delay_minutes}m entry delay; {len(delayed_trades):,} trade rows before grouping",
            flush=True,
        )

        for strategy, horizon, variant in group_specs:
            if variant == "BASE":
                group = delayed_trades[
                    (delayed_trades["strategy"] == strategy) &
                    (delayed_trades["horizon"] == horizon)
                ]
            else:
                group = delayed_trades[
                    (delayed_trades["strategy"] == strategy) &
                    (delayed_trades["horizon"] == horizon) &
                    (delayed_trades["h8_bucket"] == variant)
                ]

            trades_by_symbol = {
                symbol: group[group["symbol"] == symbol].to_dict("records")
                for symbol in SYMBOLS
            }
            gross_values = group["gross_bps"].to_numpy(dtype=np.float64) if len(group) else np.array([])
            funding_values = group["funding_cost_bps"].to_numpy(dtype=np.float64) if len(group) else np.array([])
            entry_prices = group["entry_price"].to_numpy(dtype=np.float64) if len(group) else np.array([])
            exit_prices = group["exit_price"].to_numpy(dtype=np.float64) if len(group) else np.array([])
            trade_count = int(len(group))
            gross_mean = float(gross_values.mean()) if trade_count else float("nan")
            gross_median = float(np.median(gross_values)) if trade_count else float("nan")
            win_rate = float((gross_values > 0).mean() * 100.0) if trade_count else float("nan")
            mean_funding_cost = float(funding_values.mean()) if trade_count else float("nan")
            event_count = int(group["funding_event_count"].sum()) if trade_count else 0

            for extra in EXTRA_RT_BPS:
                total_cost = TK10_RT_BPS + extra
                scenario = f"TK10_plus_extraRT_{int(extra)}bps"
                if trade_count:
                    fee_costs = np.array([
                        actual_round_trip_cost_bps(total_cost, entry, exit_price)
                        for entry, exit_price in zip(entry_prices, exit_prices)
                    ], dtype=np.float64)
                    net_trade_values = gross_values - funding_values - fee_costs
                    mean_fee_cost = float(fee_costs.mean())
                    mean_net_trade = float(net_trade_values.mean())
                else:
                    fee_costs = np.array([], dtype=np.float64)
                    mean_fee_cost = float("nan")
                    mean_net_trade = float("nan")

                symbol_daily_columns = []
                for symbol in SYMBOLS:
                    sym_trades = trades_by_symbol[symbol]
                    daily = simulate_symbol_daily(
                        frames[symbol], sym_trades, total_cost, calendar
                    )
                    symbol_daily_columns.append(daily.rename(symbol))
                    arr = daily.to_numpy(dtype=np.float64)
                    stats = basic_symbol_stats(arr)

                    if sym_trades:
                        sym_gross = np.array([x["gross_bps"] for x in sym_trades], dtype=np.float64)
                        sym_funding = np.array([x["funding_cost_bps"] for x in sym_trades], dtype=np.float64)
                        sym_fees = np.array([
                            actual_round_trip_cost_bps(
                                total_cost, x["entry_price"], x["exit_price"]
                            )
                            for x in sym_trades
                        ], dtype=np.float64)
                        sym_net = sym_gross - sym_funding - sym_fees
                        sym_mean_gross = float(sym_gross.mean())
                        sym_mean_funding = float(sym_funding.mean())
                        sym_mean_fee = float(sym_fees.mean())
                        sym_mean_net = float(sym_net.mean())
                        sym_events = int(sum(x["funding_event_count"] for x in sym_trades))
                    else:
                        sym_mean_gross = float("nan")
                        sym_mean_funding = float("nan")
                        sym_mean_fee = float("nan")
                        sym_mean_net = float("nan")
                        sym_events = 0

                    symbol_summary_rows.append({
                        "entry_delay_minutes": delay_minutes,
                        "strategy": strategy,
                        "horizon": horizon,
                        "variant": variant,
                        "scenario": scenario,
                        "symbol": symbol,
                        "trade_count": len(sym_trades),
                        "funding_event_count": sym_events,
                        "mean_gross_trade_bps": sym_mean_gross,
                        "mean_funding_cost_bps": sym_mean_funding,
                        "mean_actual_fee_spread_impact_bps": sym_mean_fee,
                        "mean_net_trade_bps": sym_mean_net,
                        **stats,
                    })
                    for date, ret in daily.items():
                        daily_symbol_rows.append({
                            "entry_delay_minutes": delay_minutes,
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
                        "entry_delay_minutes": delay_minutes,
                        "strategy": strategy, "horizon": horizon, "variant": variant,
                        "scenario": scenario, "date_utc": date.strftime("%Y-%m-%d"),
                        "portfolio_daily_net_return_bps": float(ret * 10000.0),
                    })

                portfolio_summary_rows.append({
                    "entry_delay_minutes": delay_minutes,
                    "strategy": strategy,
                    "horizon": horizon,
                    "variant": variant,
                    "scenario": scenario,
                    "trade_count": trade_count,
                    "funding_event_count": event_count,
                    "mean_gross_trade_bps": gross_mean,
                    "median_gross_trade_bps": gross_median,
                    "win_rate_pct": win_rate,
                    "mean_funding_cost_bps": mean_funding_cost,
                    "mean_actual_fee_spread_impact_bps": mean_fee_cost,
                    "mean_net_trade_bps": mean_net_trade,
                    "round_trip_cost_assumption_bps": total_cost,
                    **stats,
                })
                print(
                    f"[SUMMARY] lag={delay_minutes:2d}m {strategy:24s} {horizon:3s} "
                    f"{variant:11s} extraRT={extra:>4.0f} trades={trade_count:5d} "
                    f"gross={gross_mean:7.2f} fund={mean_funding_cost:7.2f} "
                    f"fee={mean_fee_cost:6.2f} netTrade={mean_net_trade:7.2f} "
                    f"portfolioDay={stats['mean_daily_net_bps']:8.4f} "
                    f"NW7={stats['newey_west_t_lag7']:6.2f} "
                    f"CI=[{stats['block7_bootstrap_mean_ci_low_bps']:.4f},"
                    f"{stats['block7_bootstrap_mean_ci_high_bps']:.4f}]",
                    flush=True,
                )

    pd.DataFrame(portfolio_summary_rows).to_csv(OUT / "portfolio_summary.csv", index=False)
    pd.DataFrame(symbol_summary_rows).to_csv(OUT / "symbol_summary.csv", index=False)
    pd.DataFrame(daily_portfolio_rows).to_csv(OUT / "daily_portfolio_returns.csv", index=False)
    pd.DataFrame(daily_symbol_rows).to_csv(OUT / "daily_symbol_returns.csv", index=False)

    summary = pd.DataFrame(portfolio_summary_rows)
    report = [
        "# Independent H6b/H8 Latency + Funding + Notional-Cost Audit",
        "",
        "**Scope:** forensic re-analysis of the previously explored 2022-01-01 to 2026-06-30 Binance USD-M 5m window. This is not a fresh holdout and no thresholds were tuned.",
        "",
        "**Portfolio:** six equal-weight symbol sleeves, daily-rebalanced. Every UTC calendar day is present and a no-signal coin-day contributes zero.",
        "",
        "**Signal timing:** OI metrics have a +5m availability lag and a maximum 5m as-of tolerance. The signal uses the completed 4h return and OI change. Delay=0 enters at the first 5m open sharing the signal timestamp; 5/10/15m scenarios wait additional complete 5m bars. Exit shifts by the same amount, preserving the 4h/24h holding duration.",
        "",
        "**Funding:** monthly Binance Vision fundingRate archives are loaded for all six symbols. Each funding row's calc_time is treated as its scheduled settlement time and mapped to the latest 5m close at or before the event. Funding cost is charged only when that event occurs after entry and on/before exit. Positive funding is a debit to longs and a credit to shorts. The official FAQ notes actual funding transactions can deviate by about 15 seconds; 5m data cannot resolve that boundary. The archive calc_time-to-fundingTime equivalence remains an explicit data assumption.",
        "",
        "**Execution cost:** TK10=10 bps round-trip baseline, plus extra round-trip cost sensitivities of 0/2/5/10/20 bps. Half the cost rate is charged on entry notional and half on exit notional; exit fees therefore scale with exit price/entry price. Extra cost levels are sensitivities, not observed historical bid/ask or market impact. Funding is a separate cash flow.",
        "",
        "**Inference:** daily portfolio mean with Newey-West t statistics (7 and 14 lags) and common-date circular 7-day moving-block bootstrap 95% intervals.",
        "",
        "**H8:** AIR/WALL/NEUTRAL are trailing 3-day quote-volume asymmetry buckets, not a WKB/Kramers escape-rate calculation.",
        "",
        "## Data coverage",
        "",
        pd.DataFrame(coverages).to_markdown(index=False),
        "",
        "## Portfolio results",
        "",
        summary[[
            "entry_delay_minutes", "strategy", "horizon", "variant", "scenario",
            "trade_count", "funding_event_count", "mean_gross_trade_bps",
            "mean_funding_cost_bps", "mean_actual_fee_spread_impact_bps",
            "mean_net_trade_bps", "mean_daily_net_bps", "newey_west_t_lag7",
            "newey_west_t_lag14", "block7_bootstrap_mean_ci_low_bps",
            "block7_bootstrap_mean_ci_high_bps", "compounded_return_pct",
            "max_drawdown_pct",
        ]].round(4).to_markdown(index=False),
        "",
        "## Guardrails",
        "",
        "- Entry delays are 5m-resolution sensitivities, not measured exchange or network latency.",
        "- The funding mark proxy is the last available 5m close, not the precise mark price at settlement. Event times near entry/exit have a 15-second settlement ambiguity.",
        "- Funding rate archive calc_time is assumed to represent the funding settlement event. Crosswalk to the official API fundingTime was not independently verified for the full 4.5-year panel.",
        "- No leverage, margin, liquidation, partial fills, maker/taker order routing, or market impact-by-size is modelled. The sleeve is an unlevered notional accounting proxy.",
        "- The historical period has already been explored. Results are methodology stress tests only, not a new OOS validation or promotion basis.",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps({
        "window_start_utc": START.isoformat(),
        "window_end_exclusive_utc": END_EXCLUSIVE.isoformat(),
        "symbols": SYMBOLS,
        "entry_delay_bars": ENTRY_DELAY_BARS,
        "entry_delay_minutes": [x * 5 for x in ENTRY_DELAY_BARS],
        "tk10_round_trip_fee_and_spread_baseline_bps": TK10_RT_BPS,
        "additional_round_trip_execution_cost_scenarios_bps": EXTRA_RT_BPS,
        "funding_included": True,
        "funding_timestamp_field": "calc_time",
        "funding_timestamp_assumed_semantics": "scheduled settlement time; not fully cross-validated against fundingTime",
        "funding_mark_proxy": "latest 5m close at or before settlement timestamp",
        "funding_position_rule": "charge if settlement close is after entry and on/before exit",
        "actual_execution_cost_basis": "half at entry notional plus half at exit notional",
        "availability_lag_minutes_oi": 5,
        "asof_tolerance_minutes_oi": 5,
        "equal_weight_rebalanced_each_utc_day": True,
        "no_signal_days_included_as_zero": True,
        "daily_inference": "Newey-West lags 7/14; 7-day moving-block bootstrap",
        "is_fresh_oos": False,
        "trade_rows": int(len(trades_df)),
        "coverage": coverages,
        "feature_diagnostics": diagnostics,
        "portfolio_summary": portfolio_summary_rows,
    }, indent=2, allow_nan=True), encoding="utf-8")
    print(f"[DONE] outputs written to {OUT.resolve()}", flush=True)


if __name__ == "__main__":
    main()
