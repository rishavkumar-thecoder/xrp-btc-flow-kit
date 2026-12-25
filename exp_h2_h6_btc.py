#!/usr/bin/env python3
"""Experiments H2 (Forced-Flow Exhaustion) & H6 (Hours-Scale OI/Funding/LS Crowding)
on BTCUSDT USD-M Futures, full 2.5 years: 2024-01-01 to 2026-06-30 (5m grid).

Uses Binance Vision ONLY (0 bytes on user's PC, runs on GitHub Actions):
  - monthly 5m klines (OHLCV + taker buy quote volume)
  - monthly fundingRate
  - daily metrics (5m Open Interest + top-trader L/S ratio)

Strictly TK10 = 10.0 bps RT taker fee, causal features, non-overlapping trades,
split cleanly by year: 2024 | 2025_OOS | 2026_OOS (Jan-Jun).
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

SYMBOL = "BTCUSDT"
TK10_BPS = 10.0
MONTHS = [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 7)]


def fetch_zip_csv(url: str, timeout: int = 60) -> pd.DataFrame | None:
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/h2-h6"})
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
            print(f"  [MISS] klines {ym}", flush=True)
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
        need = ["create_time", "sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio", "sum_taker_long_short_vol_ratio"]
        if not all(c in df.columns for c in need[:2]):
            return None
        keep = [c for c in need if c in df.columns]
        out = df[keep].copy()
        for c in keep[1:]:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        return out

    parts = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(one, days):
            if res is not None:
                parts.append(res)
    mdf = pd.concat(parts, ignore_index=True)
    mdf["ts"] = pd.to_datetime(mdf["create_time"], utc=True, errors="coerce").dt.floor("5min")
    mdf = mdf.dropna(subset=["ts"]).sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
    print(f"  OK metrics days={len(parts)}/{len(days)} rows={len(mdf):,}", flush=True)
    return mdf.drop(columns=["create_time"])


def eval_nonoverlap(df: pd.DataFrame, signal_mask: np.ndarray, direction: np.ndarray, h_bars: int) -> dict:
    """Evaluate causal non-overlapping entries at NEXT bar open (i+1) holding h_bars."""
    opens = df["open"].to_numpy(np.float64)
    n = len(df)
    years = df["year"].to_numpy(np.int64)
    idxs = np.where(signal_mask)[0]

    trades = []
    next_free = 0
    for i in idxs:
        ent_i = i + 1
        ex_i = ent_i + h_bars
        if ent_i < next_free or ex_i >= n:
            continue
        side = float(direction[i])
        if side == 0 or math.isnan(side):
            continue
        r_bps = (opens[ex_i] / opens[ent_i] - 1.0) * 1e4 * side
        trades.append((int(years[ent_i]), r_bps))
        next_free = ex_i

    def summarize(arr: np.ndarray) -> dict:
        if len(arr) == 0:
            return {"n": 0, "wr": None, "gross_bps": None, "net_tk10_bps": None, "t_stat": None}
        g = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")
        t_stat = (g / (sd / math.sqrt(len(arr)))) if (len(arr) > 1 and sd > 0) else 0.0
        return {
            "n": int(len(arr)),
            "wr": round(float((arr > 0).mean() * 100), 1),
            "gross_bps": round(g, 2),
            "net_tk10_bps": round(g - TK10_BPS, 2),
            "t_stat": round(t_stat, 2),
        }

    if not trades:
        return {"ALL": summarize(np.array([]))}
    arr_all = np.array([r for _, r in trades], dtype=np.float64)
    out = {"ALL": summarize(arr_all)}
    for y, lbl in [(2024, "2024"), (2025, "2025_OOS"), (2026, "2026_OOS")]:
        ay = np.array([r for yr, r in trades if yr == y], dtype=np.float64)
        out[lbl] = summarize(ay)
    return out


def print_block(title: str, res_by_h: dict) -> None:
    print(f"\n--- {title} ---", flush=True)
    for h_lbl, d in res_by_h.items():
        line = f"  H={h_lbl:<4}"
        for s in ["ALL", "2024", "2025_OOS", "2026_OOS"]:
            x = d.get(s, {})
            if not x or x.get("n", 0) == 0:
                line += f" | {s}: n=0"
            else:
                line += f" | {s}: n={x['n']:3d} g={x['gross_bps']:+6.1f}b net={x['net_tk10_bps']:+6.1f}b WR={x['wr']:4.1f}% t={x['t_stat']:+.2f}"
        print(line, flush=True)


def main() -> int:
    kdf = load_klines_5m()
    fdf = load_funding()
    mdf = load_metrics()

    df = kdf.merge(mdf, on="ts", how="left").merge(fdf, on="ts", how="left")
    df["sum_open_interest"] = df["sum_open_interest"].ffill()
    df["count_toptrader_long_short_ratio"] = df["count_toptrader_long_short_ratio"].ffill()
    df["last_funding_rate"] = df["last_funding_rate"].ffill()
    df["year"] = df["ts"].dt.year

    # Causal features (5m bars)
    df["ret_5m_bps"] = (df["close"] / df["close"].shift(1) - 1.0) * 1e4
    df["ret_15m_bps"] = (df["close"] / df["close"].shift(3) - 1.0) * 1e4
    df["ret_4h_bps"] = (df["close"] / df["close"].shift(48) - 1.0) * 1e4
    df["std_15m_24h"] = df["ret_15m_bps"].rolling(288, min_periods=100).std()

    # Taker imbalance over 15m (3 bars)
    qv15 = df["quote_volume"].rolling(3, min_periods=3).sum()
    tbq15 = df["taker_buy_quote_volume"].rolling(3, min_periods=3).sum()
    df["imb_15m"] = np.where(qv15 > 0, (2.0 * tbq15 - qv15) / qv15, 0.0)

    # OI changes
    df["oi_chg_15m_pct"] = (df["sum_open_interest"] / df["sum_open_interest"].shift(3) - 1.0) * 100.0
    df["oi_chg_4h_pct"] = (df["sum_open_interest"] / df["sum_open_interest"].shift(48) - 1.0) * 100.0

    # Causal rolling 30d z-scores for funding and top-trader L/S ratio (30d = 8640 5m bars)
    f_mean = df["last_funding_rate"].rolling(8640, min_periods=1000).mean()
    f_std = df["last_funding_rate"].rolling(8640, min_periods=1000).std()
    df["funding_z30d"] = (df["last_funding_rate"] - f_mean) / (f_std + 1e-12)

    ls_col = "count_toptrader_long_short_ratio"
    if ls_col in df.columns:
        ls_m = df[ls_col].rolling(8640, min_periods=1000).mean()
        ls_s = df[ls_col].rolling(8640, min_periods=1000).std()
        df["top_ls_z30d"] = (df[ls_col] - ls_m) / (ls_s + 1e-12)
    else:
        df["top_ls_z30d"] = np.nan

    all_results = {}

    # === H2: FORCED-FLOW EXHAUSTION ===
    print("\n================ H2: FORCED-FLOW EXHAUSTION (TK10=10b RT) ================", flush=True)
    # Sharp move (>= 2.0 sigma on 15m), one-sided taker flow (|imb|>=0.25), falling OI (< -0.15%)
    same_dir = np.sign(df["ret_15m_bps"]) == np.sign(df["imb_15m"])
    h2_mask = (
        (df["ret_15m_bps"].abs() >= 2.0 * df["std_15m_24h"])
        & (df["ret_15m_bps"].abs() >= 50.0)
        & (df["imb_15m"].abs() >= 0.25)
        & same_dir
        & (df["oi_chg_15m_pct"] < -0.15)
    ).to_numpy(bool)
    # H2b: + absorption/stall on the current 5m bar (smaller body than prior 5m bar or reversed)
    prev_abs = df["ret_5m_bps"].shift(1).abs()
    h2b_mask = h2_mask & ((df["ret_5m_bps"].abs() < 0.5 * prev_abs) | (np.sign(df["ret_5m_bps"]) != np.sign(df["ret_15m_bps"]))).to_numpy(bool)

    dir_cont = np.sign(df["ret_15m_bps"].to_numpy(np.float64))
    dir_fade = -dir_cont

    for name, mask, dvec in [
        ("H2a Forced-Flow FADE (|r15|>=2sig & >=50b, |imb|>=0.25, OI<-0.15%)", h2_mask, dir_fade),
        ("H2a Forced-Flow CONT (|r15|>=2sig & >=50b, |imb|>=0.25, OI<-0.15%)", h2_mask, dir_cont),
        ("H2b Forced-Flow + ABSORPTION FADE", h2b_mask, dir_fade),
        ("H2b Forced-Flow + ABSORPTION CONT", h2b_mask, dir_cont),
    ]:
        rbh = {lbl: eval_nonoverlap(df, mask, dvec, hb) for hb, lbl in [(12, "1h"), (48, "4h"), (96, "8h"), (288, "24h")]}
        all_results[name] = rbh
        print_block(name, rbh)

    # === H6: HOURS-SCALE CROWDING & OI REGIMES ===
    print("\n================ H6: HOURS-SCALE OI / FUNDING / LS CROWDING (TK10=10b RT) ================", flush=True)

    # H6a: Funding crowding extreme (|z30d| >= 2.0) -> fade extreme funding
    h6a_mask = (df["funding_z30d"].abs() >= 2.0).to_numpy(bool)
    h6a_fade = -np.sign(df["funding_z30d"].to_numpy(np.float64))
    rbh = {lbl: eval_nonoverlap(df, h6a_mask, h6a_fade, hb) for hb, lbl in [(96, "8h"), (288, "24h"), (864, "72h")]}
    all_results["H6a Funding Extreme (|z30d|>=2) FADE"] = rbh
    print_block("H6a Funding Extreme (|z30d|>=2) FADE", rbh)

    # H6b: OI Build-up (+1.0% in 4h) + Strong 4h move (>=100b) -> Continuation vs Fade
    h6b_mask = ((df["oi_chg_4h_pct"] >= 1.0) & (df["ret_4h_bps"].abs() >= 100.0)).to_numpy(bool)
    h6b_cont = np.sign(df["ret_4h_bps"].to_numpy(np.float64))
    for lbl_n, dv in [("H6b OI Build+Move CONT", h6b_cont), ("H6b OI Build+Move FADE", -h6b_cont)]:
        rbh = {lbl: eval_nonoverlap(df, h6b_mask, dv, hb) for hb, lbl in [(48, "4h"), (144, "12h"), (288, "24h")]}
        all_results[lbl_n] = rbh
        print_block(lbl_n, rbh)

    # H6c: Top-Trader L/S Ratio extreme (|z30d| >= 2.0) -> Fade vs Follow
    h6c_mask = (df["top_ls_z30d"].abs() >= 2.0).to_numpy(bool)
    h6c_fade = -np.sign(df["top_ls_z30d"].to_numpy(np.float64))
    for lbl_n, dv in [("H6c Top-Trader LS Extreme (|z|>=2) FADE", h6c_fade), ("H6c Top-Trader LS Extreme (|z|>=2) FOLLOW", -h6c_fade)]:
        rbh = {lbl: eval_nonoverlap(df, h6c_mask, dv, hb) for hb, lbl in [(48, "4h"), (144, "12h"), (288, "24h")]}
        all_results[lbl_n] = rbh
        print_block(lbl_n, rbh)

    Path("exp_h2_h6_btc_summary.json").write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print("\nSAVED exp_h2_h6_btc_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
