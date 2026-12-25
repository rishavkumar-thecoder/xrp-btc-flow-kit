#!/usr/bin/env python3
"""Experiments H6b-6COIN (Cross-Asset OI Build + Move Continuation + Long/Short Split + No-OI Control)
and H8 (WKB / Kramers Tilted-Potential Escape Formula combining H6b force x H3 volume landscape).

Symbols: BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, XRPUSDT, DOGEUSDT (6 liquid USD-M perps)
Period:  2024-01-01 to 2026-06-30 (2.5 years, 5m grid, Binance Vision ONLY, 0 bytes on user's PC).

New Physics Formula (H8 - Tilted Potential / WKB Escape Asymmetry):
  V(p) = -ln(vol(p) + eps)  built strictly causally from trailing 24h (288 x 5m) OHLCV range profile.
  For a move in direction d in {+1, -1}:
    dV_ahead  = mean V(p) in zone [0.5%, 2.0%] ahead of current price minus V(p0)
    dV_behind = mean V(p) in zone [0.5%, 2.0%] behind current price minus V(p0)
    Asymmetry = dV_ahead - dV_behind
      * AIR_POCKET  (ahead vol > behind vol -> WAIT: remember V = -ln(vol)!
        Thin zone = HIGH V(p) (low volume, low dwell).
        Deep well = LOW V(p) (high volume, high dwell).
        So moving INTO a thin air-pocket means V_ahead > V_behind -> dV_ahead - dV_behind > 0!
        Let's be crystal clear and label both by volume ratio and V(p) sign!)
    We define:
      log_vol_ratio = ln(vol_behind / vol_ahead) = V_ahead - V_behind
      * AIR_POCKET (wall behind, thin air ahead): V_ahead > V_behind  (log_vol_ratio > 0)
      * WALL_AHEAD (thick wall ahead, thin behind): V_ahead < V_behind (log_vol_ratio < 0)

Standing rules (locked):
  - Fee tier: TK10 = 10.0 bps RT taker fee exclusively.
  - Pass bar: avg gross >= +15.0 bps (net >= +5.0 bps TK10), consistent across 2024/2025/2026.
  - Causal features, next-bar open entry, strictly non-overlapping trades per symbol.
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

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"]
TK10_BPS = 10.0
MONTHS = [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 7)]


def fetch_zip_csv(url: str, timeout: int = 60) -> pd.DataFrame | None:
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/h6b-h8"})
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
            time.sleep(1.5 * attempt)
        except Exception:
            time.sleep(1.5 * attempt)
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
        out = df[["open_time", "open", "high", "low", "close", "quote_volume"]].copy()
        for c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        kparts = [x for x in ex.map(one_kline, MONTHS) if x is not None and len(x) > 0]
    kdf = pd.concat(kparts, ignore_index=True).dropna(subset=["open_time", "close"])
    kdf["ts"] = pd.to_datetime(kdf["open_time"].astype(np.int64), unit="ms", utc=True)
    kdf = kdf.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)

    days = []
    cur = dt.date(2024, 1, 1)
    end = dt.date(2026, 6, 30)
    while cur <= end:
        days.append(cur.strftime("%Y-%m-%d"))
        cur += dt.timedelta(days=1)

    def one_m(d: str):
        url = f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{d}.zip"
        df = fetch_zip_csv(url, timeout=30)
        if df is None or len(df) == 0 or "create_time" not in df.columns or "sum_open_interest" not in df.columns:
            return None
        out = df[["create_time", "sum_open_interest"]].copy()
        out["sum_open_interest"] = pd.to_numeric(out["sum_open_interest"], errors="coerce")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        mparts = [x for x in ex.map(one_m, days) if x is not None and len(x) > 0]
    mdf = pd.concat(mparts, ignore_index=True)
    mdf["ts"] = pd.to_datetime(mdf["create_time"], utc=True, errors="coerce").dt.floor("5min")
    mdf = mdf.dropna(subset=["ts"]).sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)

    df = kdf.merge(mdf[["ts", "sum_open_interest"]], on="ts", how="left")
    df["sum_open_interest"] = df["sum_open_interest"].ffill()
    df["year"] = df["ts"].dt.year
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
    lookback: int = 288 * 3,  # 3 days causal volume profile
    zone_lo: float = 0.005,   # 50 bps
    zone_hi: float = 0.025,   # 250 bps
) -> float:
    """Compute causal tilted-potential asymmetry: V_ahead - V_behind = ln(vol_behind / vol_ahead).
    > 0 => AIR_POCKET ahead (thin volume ahead, thicker volume wall behind).
    < 0 => WALL_AHEAD (thick volume wall ahead, thinner volume behind).
    Uses fast bar-close quote_volume binning over trailing 3 days (zero lookahead).
    """
    start = max(0, idx - lookback)
    p0 = close[idx]
    if not np.isfinite(p0) or p0 <= 0 or idx - start < 100:
        return 0.0
    ps = close[start:idx]
    vs = qv[start:idx]
    rel = (ps - p0) / p0
    # Signed relative offset in direction of the trade
    signed = direction * rel
    vol_ahead = float(vs[(signed >= zone_lo) & (signed <= zone_hi)].sum())
    vol_behind = float(vs[(signed <= -zone_lo) & (signed >= -zone_hi)].sum())
    eps = max(float(vs.mean()) * 0.1, 1.0)
    return math.log((vol_behind + eps) / (vol_ahead + eps))


def eval_trades(
    sig: np.ndarray,
    df: pd.DataFrame,
    horizon_bars: int,
    compute_h8: bool = False,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]], list[tuple[int, float]]]:
    """Returns (all_trades, air_pocket_trades, wall_ahead_trades) as lists of (year, gross_bps).
    Strictly non-overlapping, next-bar open entry.
    """
    ep = df["entry_open"].values
    cl = df["close"].values
    yr = df["year"].values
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
        y = int(yr[i])
        all_t.append((y, g))
        if compute_h8:
            asym = compute_potential_asymmetry(i, d, cl, qv)
            if asym > 0.25:
                air_t.append((y, g))
            elif asym < -0.25:
                wall_t.append((y, g))
        next_ok = i + horizon_bars + 1
    return all_t, air_t, wall_t


def stats(trades: list[tuple[int, float]]) -> dict:
    if len(trades) == 0:
        return {"n": 0, "g": 0.0, "net": 0.0, "wr": 0.0, "t": 0.0, "y24": 0.0, "y25": 0.0, "y26": 0.0}
    arr = np.array([g for _, g in trades], dtype=np.float64)
    g = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t = float(g / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0
    wr = float((arr > 0).mean() * 100.0)
    by_y = {}
    for y in (2024, 2025, 2026):
        ys = [x for yy, x in trades if yy == y]
        by_y[y] = round(float(np.mean(ys)), 1) if ys else 0.0
    return {
        "n": int(len(arr)),
        "g": round(g, 1),
        "net": round(g - TK10_BPS, 1),
        "wr": round(wr, 1),
        "t": round(t, 2),
        "y24": by_y[2024],
        "y25": by_y[2025],
        "y26": by_y[2026],
    }


def fmt(label: str, s: dict) -> str:
    return (
        f"  {label:<32} | n={s['n']:5d} g={s['g']:+6.1f}b net={s['net']:+6.1f}b "
        f"WR={s['wr']:4.1f}% t={s['t']:+5.2f} | 24:{s['y24']:+6.1f} 25:{s['y25']:+6.1f} 26:{s['y26']:+6.1f}"
    )


def main() -> None:
    t0 = time.time()
    # Pooled trade buckets across all 6 coins
    pooled = {}
    def add_pool(key: str, trades: list[tuple[int, float]]):
        pooled.setdefault(key, []).extend(trades)

    per_sym = {}
    rule_specs = [
        ("H6b_OI10_r100_4h", 1.0, 100.0, 48, "both", True),
        ("H6b_OI10_r100_24h", 1.0, 100.0, 288, "both", True),
        ("H6b_OI15_r150_4h", 1.5, 150.0, 48, "both", True),
        ("H6b_OI15_r150_24h", 1.5, 150.0, 288, "both", True),
        ("H6b_OI10_r100_LONG_4h", 1.0, 100.0, 48, "long", False),
        ("H6b_OI10_r100_SHORT_4h", 1.0, 100.0, 48, "short", False),
        ("H6b_OI10_r100_LONG_24h", 1.0, 100.0, 288, "long", False),
        ("H6b_OI10_r100_SHORT_24h", 1.0, 100.0, 288, "short", False),
        ("CTRL_NoOI_r100_4h", None, 100.0, 48, "both", False),
        ("CTRL_NoOI_r100_24h", None, 100.0, 288, "both", False),
    ]

    for sym in SYMBOLS:
        df = load_symbol(sym)
        r4 = df["ret_4h"].values
        oi4 = df["oi_chg_4h"].values
        sym_res = {}
        print(f"\n--- {sym} ---", flush=True)
        for rname, oi_th, r_th, hbars, side, do_h8 in rule_specs:
            if oi_th is None:
                cond = (oi4 <= 0.0) & (np.abs(r4) >= r_th)
            else:
                cond = (oi4 >= oi_th) & (np.abs(r4) >= r_th)
            if side == "long":
                sig = np.where(cond & (r4 > 0), 1, 0)
            elif side == "short":
                sig = np.where(cond & (r4 < 0), -1, 0)
            else:
                sig = np.where(cond, np.sign(r4), 0)
            sig = np.nan_to_num(sig, nan=0.0).astype(np.int8)

            all_t, air_t, wall_t = eval_trades(sig, df, hbars, compute_h8=do_h8)
            s_all = stats(all_t)
            sym_res[rname] = s_all
            add_pool(rname, all_t)
            if rname in ("H6b_OI10_r100_4h", "H6b_OI10_r100_24h", "H6b_OI15_r150_24h", "CTRL_NoOI_r100_4h", "CTRL_NoOI_r100_24h"):
                print(fmt(rname, s_all), flush=True)
            if do_h8:
                add_pool(f"H8_AIR_{rname}", air_t)
                add_pool(f"H8_WALL_{rname}", wall_t)
                sym_res[f"H8_AIR_{rname}"] = stats(air_t)
                sym_res[f"H8_WALL_{rname}"] = stats(wall_t)
        per_sym[sym] = sym_res

    print("\n================ POOLED 6-COIN PANEL (TK10 = 10.0 bps RT) ================", flush=True)
    pooled_stats = {}
    for k, lst in pooled.items():
        s = stats(lst)
        pooled_stats[k] = s
    order = [
        "H6b_OI10_r100_4h", "CTRL_NoOI_r100_4h",
        "H6b_OI10_r100_24h", "CTRL_NoOI_r100_24h",
        "H6b_OI15_r150_4h", "H6b_OI15_r150_24h",
        "H6b_OI10_r100_LONG_4h", "H6b_OI10_r100_SHORT_4h",
        "H6b_OI10_r100_LONG_24h", "H6b_OI10_r100_SHORT_24h",
        "H8_AIR_H6b_OI10_r100_4h", "H8_WALL_H6b_OI10_r100_4h",
        "H8_AIR_H6b_OI10_r100_24h", "H8_WALL_H6b_OI10_r100_24h",
        "H8_AIR_H6b_OI15_r150_4h", "H8_WALL_H6b_OI15_r150_4h",
        "H8_AIR_H6b_OI15_r150_24h", "H8_WALL_H6b_OI15_r150_24h",
    ]
    for k in order:
        if k in pooled_stats:
            print(fmt(k, pooled_stats[k]), flush=True)

    summary = {
        "symbols": SYMBOLS,
        "fee_tier": "TK10",
        "fee_rt_bps": TK10_BPS,
        "period": "2024-01-01 to 2026-06-30",
        "elapsed_s": round(time.time() - t0, 1),
        "pooled_6coin": pooled_stats,
        "per_symbol": per_sym,
    }
    Path("exp_h6b_h8_6coin_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] exp_h6b_h8_6coin finished in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
