#!/usr/bin/env python3
"""GOLD-STANDARD STRESS TEST for H6b (OI Build + Move Continuation) and
H8 (WKB / Kramers Tilted-Potential Escape Asymmetry: AIR_POCKET vs WALL_AHEAD).

Period: 2022-01-01 to 2026-06-30 (4.5 FULL YEARS, including 2022 bear crash & 2023 chop!).
Coins:  BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, XRPUSDT, DOGEUSDT (6 liquid USD-M perps).
Data:   Binance Vision ONLY (0 bytes on user's PC, runs on GitHub Actions).

Anti-illusion tests built in:
  1. Unseen 2022 (bear) and 2023 (chop) out-of-time regime checks.
  2. Date-clustered (equal-weight daily portfolio) t-stat & Sharpe ratio — fixes 6-coin correlation!
  3. Clean LONG vs SHORT decomposition by year (2022, 2023, 2024, 2025, 2026).
  4. No-OI control (OI <= 0%) & WALL_AHEAD vs AIR_POCKET spread.

Standing rules (locked):
  - Fee tier: TK10 = 10.0 bps RT taker fee exclusively.
  - Zero real money until a rule passes OOS + bear regime + date-clustered t >= 2.0 + paper trading.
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
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"]
TK10_BPS = 10.0
MONTHS = (
    [f"{y}-{m:02d}" for y in (2022, 2023, 2024, 2025) for m in range(1, 13)]
    + [f"2026-{m:02d}" for m in range(1, 7)]
)


def fetch_zip_csv(url: str, timeout: int = 60) -> pd.DataFrame | None:
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/h8-bear"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                with zf.open(zf.namelist()[0]) as f:
                    first = f.readline().decode("utf-8", errors="ignore").strip()
                    f.seek(0)
                    has_hdr = any(k in first.lower() for k in ("open_time", "create_time", "open"))
                    return pd.read_csv(f, header=0 if has_hdr else None)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(1.0 * attempt)
        except Exception:
            time.sleep(1.0 * attempt)
    return None


def load_symbol(symbol: str) -> pd.DataFrame:
    t0 = time.time()
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "count", "taker_buy_volume",
        "taker_buy_quote_volume", "ignore",
    ]
    def one_kline(ym: str):
        url = f"https://data.binance.vision/data/futures/um/monthly/klines/{symbol}/5m/{symbol}-5m-{ym}.zip"
        df = fetch_zip_csv(url)
        if df is None or len(df) == 0:
            return None
        df.columns = cols[: len(df.columns)]
        out = df[["open_time", "open", "close", "quote_volume"]].copy()
        for c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        kparts = [x for x in ex.map(one_kline, MONTHS) if x is not None and len(x) > 0]
    kdf = pd.concat(kparts, ignore_index=True).dropna(subset=["open_time", "close"])
    kdf["ts"] = pd.to_datetime(kdf["open_time"].astype(np.int64), unit="ms", utc=True)
    kdf = kdf.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)

    days = []
    cur = dt.date(2022, 1, 1)
    end = dt.date(2026, 6, 30)
    while cur <= end:
        days.append(cur.strftime("%Y-%m-%d"))
        cur += dt.timedelta(days=1)

    def one_m(d: str):
        url = f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{d}.zip"
        df = fetch_zip_csv(url, timeout=25)
        if df is None or len(df) == 0 or "create_time" not in df.columns or "sum_open_interest" not in df.columns:
            return None
        out = df[["create_time", "sum_open_interest"]].copy()
        out["sum_open_interest"] = pd.to_numeric(out["sum_open_interest"], errors="coerce")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        mparts = [x for x in ex.map(one_m, days) if x is not None and len(x) > 0]
    mdf = pd.concat(mparts, ignore_index=True)
    mdf["ts"] = pd.to_datetime(mdf["create_time"], utc=True, errors="coerce").dt.floor("5min")
    mdf = mdf.dropna(subset=["ts"]).sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)

    df = kdf.merge(mdf[["ts", "sum_open_interest"]], on="ts", how="left")
    df["sum_open_interest"] = df["sum_open_interest"].ffill()
    df["year"] = df["ts"].dt.year
    df["day_str"] = df["ts"].dt.strftime("%Y-%m-%d")
    df["ret_4h"] = np.log(df["close"] / df["close"].shift(48)) * 1e4
    df["oi_chg_4h"] = df["sum_open_interest"].pct_change(48) * 100.0
    df["entry_open"] = df["open"].shift(-1)
    print(f"[OK] {symbol:<9} klines={len(kdf):,} metrics_days={len(mparts)}/{len(days)} ({time.time()-t0:.1f}s)", flush=True)
    return df


def compute_potential_asymmetry(
    idx: int,
    direction: int,
    close: np.ndarray,
    qv: np.ndarray,
    lookback: int = 288 * 3,
    zone_lo: float = 0.005,
    zone_hi: float = 0.025,
) -> float:
    start = max(0, idx - lookback)
    p0 = close[idx]
    if not np.isfinite(p0) or p0 <= 0 or idx - start < 100:
        return 0.0
    ps = close[start:idx]
    vs = qv[start:idx]
    signed = direction * ((ps - p0) / p0)
    vol_ahead = float(vs[(signed >= zone_lo) & (signed <= zone_hi)].sum())
    vol_behind = float(vs[(signed <= -zone_lo) & (signed >= -zone_hi)].sum())
    eps = max(float(vs.mean()) * 0.1, 1.0)
    return math.log((vol_behind + eps) / (vol_ahead + eps))


def eval_trades(
    sig: np.ndarray,
    df: pd.DataFrame,
    horizon_bars: int,
    do_h8: bool = False,
) -> tuple[list[tuple[int, str, float]], list[tuple[int, str, float]], list[tuple[int, str, float]]]:
    ep = df["entry_open"].values
    cl = df["close"].values
    yr = df["year"].values
    ds = df["day_str"].values
    qv = df["quote_volume"].values
    n = len(sig)
    all_t, air_t, wall_t = [], [], []
    next_ok = 0
    for i in range(n - horizon_bars - 2):
        if i < next_ok:
            continue
        d = int(sig[i])
        if d == 0:
            continue
        p_in = ep[i]
        p_out = cl[i + horizon_bars]
        if not np.isfinite(p_in) or not np.isfinite(p_out) or p_in <= 0:
            continue
        g = float(d * (p_out - p_in) / p_in * 1e4)
        tup = (int(yr[i]), str(ds[i]), g)
        all_t.append(tup)
        if do_h8:
            asym = compute_potential_asymmetry(i, d, cl, qv)
            if asym > 0.25:
                air_t.append(tup)
            elif asym < -0.25:
                wall_t.append(tup)
        next_ok = i + horizon_bars + 1
    return all_t, air_t, wall_t


def summarize(trades: list[tuple[int, str, float]]) -> dict:
    if not trades:
        return {"n": 0, "days": 0, "g": 0.0, "net": 0.0, "t_naive": 0.0, "day_g": 0.0, "day_net": 0.0, "t_day": 0.0, "sharpe_net": 0.0, "years": {}}
    arr = np.array([g for _, _, g in trades], dtype=np.float64)
    g = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t_naive = float(g / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0

    # Date-clustered equal-weight daily portfolio (fixes 6-coin correlation!)
    by_day = defaultdict(list)
    by_yr = defaultdict(list)
    for y, d, x in trades:
        by_day[d].append(x)
        by_yr[y].append(x)
    day_arr = np.array([np.mean(v) for v in by_day.values()], dtype=np.float64)
    dg = float(day_arr.mean())
    dsd = float(day_arr.std(ddof=1)) if len(day_arr) > 1 else 0.0
    t_day = float(dg / (dsd / math.sqrt(len(day_arr)))) if dsd > 0 else 0.0
    # Active-day net Sharpe scaled to 252/365 trading days observed
    n_days_active = len(day_arr)
    days_per_yr = n_days_active / 4.5
    net_day = day_arr - TK10_BPS
    sharpe_net = float((net_day.mean() / net_day.std(ddof=1)) * math.sqrt(days_per_yr)) if dsd > 0 else 0.0

    years_g = {str(y): round(float(np.mean(by_yr[y])), 1) if by_yr[y] else 0.0 for y in (2022, 2023, 2024, 2025, 2026)}
    return {
        "n": int(len(arr)),
        "days": int(n_days_active),
        "g": round(g, 1),
        "net": round(g - TK10_BPS, 1),
        "t_naive": round(t_naive, 2),
        "day_g": round(dg, 1),
        "day_net": round(dg - TK10_BPS, 1),
        "t_day": round(t_day, 2),
        "sharpe_net": round(sharpe_net, 2),
        "years": years_g,
    }


def fmt(label: str, s: dict) -> str:
    ys = s["years"]
    return (
        f"  {label:<28} | n={s['n']:5d} d={s['days']:4d} | "
        f"g={s['g']:+6.1f}b net={s['net']:+6.1f}b (t_naive={s['t_naive']:+5.2f}) | "
        f"DAY g={s['day_g']:+6.1f}b net={s['day_net']:+6.1f}b t_day={s['t_day']:+5.2f} Sh={s['sharpe_net']:+5.2f} | "
        f"22:{ys.get('2022',0):+6.1f} 23:{ys.get('2023',0):+6.1f} 24:{ys.get('2024',0):+6.1f} 25:{ys.get('2025',0):+6.1f} 26:{ys.get('2026',0):+6.1f}"
    )


def main() -> None:
    t0 = time.time()
    pooled = defaultdict(list)
    rule_specs = [
        ("H6b_OI10_r100_4h", 1.0, 100.0, 48, "both", True),
        ("H6b_OI10_r100_24h", 1.0, 100.0, 288, "both", True),
        ("H6b_OI15_r150_24h", 1.5, 150.0, 288, "both", True),
        ("H6b_OI10_r100_LONG_24h", 1.0, 100.0, 288, "long", True),
        ("H6b_OI10_r100_SHORT_24h", 1.0, 100.0, 288, "short", True),
        ("CTRL_NoOI_r100_4h", None, 100.0, 48, "both", False),
        ("CTRL_NoOI_r100_24h", None, 100.0, 288, "both", False),
    ]

    for sym in SYMBOLS:
        df = load_symbol(sym)
        r4 = df["ret_4h"].values
        oi4 = df["oi_chg_4h"].values
        for rname, oi_th, r_th, hbars, side, do_h8 in rule_specs:
            cond = ((oi4 <= 0.0) & (np.abs(r4) >= r_th)) if oi_th is None else ((oi4 >= oi_th) & (np.abs(r4) >= r_th))
            if side == "long":
                sig = np.where(cond & (r4 > 0), 1, 0)
            elif side == "short":
                sig = np.where(cond & (r4 < 0), -1, 0)
            else:
                sig = np.where(cond, np.sign(r4), 0)
            sig = np.nan_to_num(sig, nan=0.0).astype(np.int8)
            all_t, air_t, wall_t = eval_trades(sig, df, hbars, do_h8=do_h8)
            pooled[rname].extend(all_t)
            if do_h8:
                pooled[f"H8_AIR_{rname}"].extend(air_t)
                pooled[f"H8_WALL_{rname}"].extend(wall_t)

    print("\n================ 4.5-YEAR (2022-2026) 6-COIN PANEL + DATE-CLUSTERED t-STAT (TK10) ================", flush=True)
    order = [
        "H6b_OI10_r100_4h", "H8_AIR_H6b_OI10_r100_4h", "H8_WALL_H6b_OI10_r100_4h", "CTRL_NoOI_r100_4h",
        "H6b_OI10_r100_24h", "H8_AIR_H6b_OI10_r100_24h", "H8_WALL_H6b_OI10_r100_24h", "CTRL_NoOI_r100_24h",
        "H6b_OI15_r150_24h", "H8_AIR_H6b_OI15_r150_24h", "H8_WALL_H6b_OI15_r150_24h",
        "H6b_OI10_r100_LONG_24h", "H8_AIR_H6b_OI10_r100_LONG_24h",
        "H6b_OI10_r100_SHORT_24h", "H8_AIR_H6b_OI10_r100_SHORT_24h",
    ]
    out_stats = {}
    for k in order:
        if k in pooled:
            s = summarize(pooled[k])
            out_stats[k] = s
            print(fmt(k, s), flush=True)

    summary = {
        "symbols": SYMBOLS,
        "period": "2022-01-01 to 2026-06-30",
        "fee_tier": "TK10",
        "fee_rt_bps": TK10_BPS,
        "elapsed_s": round(time.time() - t0, 1),
        "pooled_4p5yr": out_stats,
    }
    Path("exp_h8_bear_clustered_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] exp_h8_bear_clustered finished in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
