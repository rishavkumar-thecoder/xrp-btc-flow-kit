#!/usr/bin/env python3
"""Experiment H6-FOLLOW (Funding Momentum) + H6b-TIGHT (OI Build + Move Continuation + No-OI Control)
+ H6d (OI Build + Move + Funding Alignment) across BOTH BTCUSDT and XRPUSDT USD-M Futures.

Period: 2024-01-01 to 2026-06-30 (2.5 years, 5m grid).
Uses Binance Vision ONLY (0 bytes on user's PC, runs on GitHub Actions).

Standing rules (locked):
  - Fee tier: TK10 = 10.0 bps RT taker fee exclusively.
  - Pass bar: avg gross >= +15.0 bps (net >= +5.0 bps TK10) out-of-sample, consistent across 2024/2025/2026.
  - Causal features, next-bar open entry, strictly non-overlapping trades.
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

SYMBOLS = ["BTCUSDT", "XRPUSDT"]
TK10_BPS = 10.0
MONTHS = [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 7)]


def fetch_zip_csv(url: str, timeout: int = 60) -> pd.DataFrame | None:
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/h6-follow"})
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


def load_symbol(symbol: str) -> pd.DataFrame:
    print(f"\n[FETCH] {symbol}: 5m klines ({len(MONTHS)}m) + funding ({len(MONTHS)}m) + daily metrics (912d)...", flush=True)
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "count", "taker_buy_volume",
        "taker_buy_quote_volume", "ignore",
    ]
    kparts = []
    for ym in MONTHS:
        url = f"https://data.binance.vision/data/futures/um/monthly/klines/{symbol}/5m/{symbol}-5m-{ym}.zip"
        df = fetch_zip_csv(url)
        if df is None or len(df) == 0:
            continue
        df.columns = cols[: len(df.columns)]
        df = df[["open_time", "open", "close"]].copy()
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        kparts.append(df)
    kdf = pd.concat(kparts, ignore_index=True).dropna(subset=["open_time", "close"])
    kdf["ts"] = pd.to_datetime(kdf["open_time"].astype(np.int64), unit="ms", utc=True)
    kdf = kdf.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)

    fparts = []
    for ym in MONTHS:
        url = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip"
        df = fetch_zip_csv(url)
        if df is None or len(df) == 0:
            continue
        df.columns = ["calc_time", "funding_interval_hours", "last_funding_rate"][: len(df.columns)]
        df["calc_time"] = pd.to_numeric(df["calc_time"], errors="coerce")
        df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce")
        fparts.append(df[["calc_time", "last_funding_rate"]].dropna())
    fdf = pd.concat(fparts, ignore_index=True)
    fdf["ts"] = pd.to_datetime(fdf["calc_time"].astype(np.int64), unit="ms", utc=True).dt.floor("5min")
    fdf = fdf.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)

    start = dt.date(2024, 1, 1)
    end = dt.date(2026, 6, 30)
    days = []
    cur = start
    while cur <= end:
        days.append(cur.strftime("%Y-%m-%d"))
        cur += dt.timedelta(days=1)

    def one(d: str) -> pd.DataFrame | None:
        url = f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{d}.zip"
        df = fetch_zip_csv(url, timeout=30)
        if df is None or len(df) == 0 or "create_time" not in df.columns or "sum_open_interest" not in df.columns:
            return None
        out = df[["create_time", "sum_open_interest"]].copy()
        out["sum_open_interest"] = pd.to_numeric(out["sum_open_interest"], errors="coerce")
        return out

    mparts = []
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(one, days):
            if res is not None and len(res) > 0:
                mparts.append(res)
                ok += 1
    mdf = pd.concat(mparts, ignore_index=True)
    mdf["ts"] = pd.to_datetime(mdf["create_time"], utc=True, errors="coerce").dt.floor("5min")
    mdf = mdf.dropna(subset=["ts"]).sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)

    df = kdf.merge(fdf[["ts", "last_funding_rate"]], on="ts", how="left").merge(mdf[["ts", "sum_open_interest"]], on="ts", how="left")
    df["last_funding_rate"] = df["last_funding_rate"].ffill()
    df["sum_open_interest"] = df["sum_open_interest"].ffill()
    df["year"] = df["ts"].dt.year

    # Causal features
    df["ret_4h"] = np.log(df["close"] / df["close"].shift(48)) * 1e4
    df["oi_chg_4h"] = df["sum_open_interest"].pct_change(48) * 100.0
    W30 = 8640
    fm = df["last_funding_rate"].rolling(W30, min_periods=1000).mean()
    fs = df["last_funding_rate"].rolling(W30, min_periods=1000).std().clip(lower=1e-9)
    df["fund_z30d"] = (df["last_funding_rate"] - fm) / fs
    df["entry_open"] = df["open"].shift(-1)

    print(f"  OK {symbol}: klines={len(kdf):,}, funding={len(fdf):,}, metrics_days={ok}/{len(days)}", flush=True)
    return df


def eval_nonoverlap(
    signal_dir: np.ndarray,
    entry_open: np.ndarray,
    close: np.ndarray,
    years: np.ndarray,
    horizon_bars: int,
) -> dict:
    """Strictly non-overlapping next-open trade evaluator split by ALL / 2024 / 2025 / 2026."""
    n = len(signal_dir)
    trades_all = []
    by_yr = {2024: [], 2025: [], 2026: []}
    next_ok = 0
    for i in range(n - horizon_bars - 2):
        if i < next_ok:
            continue
        d = signal_dir[i]
        if d == 0:
            continue
        ep = entry_open[i]
        xp = close[i + horizon_bars]
        if not np.isfinite(ep) or not np.isfinite(xp) or ep <= 0:
            continue
        g = float(d * (xp - ep) / ep * 1e4)
        yr = int(years[i])
        trades_all.append(g)
        if yr in by_yr:
            by_yr[yr].append(g)
        next_ok = i + horizon_bars + 1

    def stats(lst: list[float]) -> dict:
        if len(lst) == 0:
            return {"n": 0, "g": 0.0, "net": 0.0, "wr": 0.0, "t": 0.0}
        arr = np.asarray(lst, dtype=np.float64)
        g = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        t = float(g / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0
        return {
            "n": int(len(arr)),
            "g": round(g, 1),
            "net": round(g - TK10_BPS, 1),
            "wr": round(float((arr > 0).mean() * 100.0), 1),
            "t": round(t, 2),
        }

    return {
        "ALL": stats(trades_all),
        "2024": stats(by_yr[2024]),
        "2025": stats(by_yr[2025]),
        "2026": stats(by_yr[2026]),
    }


def fmt(name: str, hname: str, res: dict) -> str:
    a, y4, y5, y6 = res["ALL"], res["2024"], res["2025"], res["2026"]
    return (
        f"  {name:<30} {hname:<4} | "
        f"ALL n={a['n']:4d} g={a['g']:+6.1f}b net={a['net']:+6.1f}b WR={a['wr']:4.1f}% t={a['t']:+5.2f} | "
        f"24:{y4['g']:+6.1f}({y4['n']}) 25:{y5['g']:+6.1f}({y5['n']}) 26:{y6['g']:+6.1f}({y6['n']})"
    )


def run_symbol(symbol: str) -> dict:
    df = load_symbol(symbol)
    r4 = df["ret_4h"].values
    oi4 = df["oi_chg_4h"].values
    fz = df["fund_z30d"].values
    ep = df["entry_open"].values
    cl = df["close"].values
    yr = df["year"].values

    rules = [
        ("H6a_FOLLOW_z20", np.where(fz >= 2.0, 1, np.where(fz <= -2.0, -1, 0)), [(96, "8h"), (288, "24h"), (864, "72h")]),
        ("H6a_FOLLOW_z25", np.where(fz >= 2.5, 1, np.where(fz <= -2.5, -1, 0)), [(96, "8h"), (288, "24h"), (864, "72h")]),
        ("H6a_LONG_only_z20", np.where(fz >= 2.0, 1, 0), [(96, "8h"), (288, "24h")]),
        ("H6a_SHORT_only_z20", np.where(fz <= -2.0, -1, 0), [(96, "8h"), (288, "24h")]),
        ("H6b_OI10_r100_CONT", np.where((oi4 >= 1.0) & (np.abs(r4) >= 100), np.sign(r4), 0), [(48, "4h"), (144, "12h"), (288, "24h")]),
        ("H6b_OI15_r150_CONT", np.where((oi4 >= 1.5) & (np.abs(r4) >= 150), np.sign(r4), 0), [(48, "4h"), (144, "12h"), (288, "24h")]),
        ("H6b_OI20_r200_CONT", np.where((oi4 >= 2.0) & (np.abs(r4) >= 200), np.sign(r4), 0), [(48, "4h"), (144, "12h"), (288, "24h")]),
        ("CTRL_NoOI_r100_CONT", np.where((oi4 <= 0.0) & (np.abs(r4) >= 100), np.sign(r4), 0), [(48, "4h"), (144, "12h"), (288, "24h")]),
        ("CTRL_NoOI_r150_CONT", np.where((oi4 <= 0.0) & (np.abs(r4) >= 150), np.sign(r4), 0), [(48, "4h"), (144, "12h"), (288, "24h")]),
        ("H6d_OI10_r100_FundAlign", np.where((oi4 >= 1.0) & (np.abs(r4) >= 100) & (np.sign(fz) == np.sign(r4)), np.sign(r4), 0), [(48, "4h"), (144, "12h"), (288, "24h")]),
        ("H6d_OI10_r100_FundExt1", np.where((oi4 >= 1.0) & (np.abs(r4) >= 100) & (fz * np.sign(r4) >= 1.0), np.sign(r4), 0), [(48, "4h"), (144, "12h"), (288, "24h")]),
    ]

    print(f"\n================ {symbol} (TK10 = 10.0 bps RT) ================", flush=True)
    sym_out = {}
    for rname, sig, horizons in rules:
        sig = np.nan_to_num(sig, nan=0.0).astype(np.int8)
        sym_out[rname] = {}
        for hbars, hname in horizons:
            res = eval_nonoverlap(sig, ep, cl, yr, hbars)
            sym_out[rname][hname] = res
            print(fmt(rname, hname, res), flush=True)
    return sym_out


def main() -> None:
    t0 = time.time()
    out = {"fee_tier": "TK10", "fee_rt_bps": TK10_BPS, "period": "2024-01-01 to 2026-06-30", "symbols": {}}
    for sym in SYMBOLS:
        out["symbols"][sym] = run_symbol(sym)
    out["elapsed_s"] = round(time.time() - t0, 1)
    Path("exp_h6_follow_btc_xrp_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] exp_h6_follow_btc_xrp finished in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
