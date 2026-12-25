#!/usr/bin/env python3
"""PATH B: H3 DEEP-WELL TRAPPED-PARTICLE RANGE SCALPING (5m, 6 coins, 2022-2026, TK10)

Monetizes our ONLY proven structural physics law (H3: 1.84x longer dwell inside deep
volume wells V(p) = -ln(vol(p))) NON-DIRECTIONALLY on 5m bars:

  1. Builds a causal rolling 3-day volume-profile center (POC) & well-width sigma_well.
  2. Defines DEEP_WELL regime: price spent >= 65% of the past 4h inside +/-1.0 sigma_well
     AND local 4h quote-volume density >= 1.25x its 7d median (thick trapping wall).
  3. Tests fading well-edge touches STRICTLY inside confirmed DEEP_WELL regimes:
       - Entry: next-open after close touches upper (+k*W) or lower (-k*W) edge
                with W tested at 20 / 35 / 50 bps half-width (so total well = 40/70/100 bps).
       - Exit 1 (mean-reversion target): return to POC (center), OR
       - Exit 2 (hard well-exit kill-switch): break beyond +/-(k+0.5)*W, OR
       - Exit 3 (timeout): max hold 1h (12 bars) or 4h (48 bars).
  4. Control: exact same edge-fade rule OUTSIDE deep wells (THIN / AIR_POCKET control).

Standing rules: TK10 (10.0 bps RT) exclusively, 0 bytes on user PC, Binance Vision ONLY,
both trade_g AND date-clustered DAY_g / t_day reported, IS (2022-2024) vs OOS (2025-2026H1).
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
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/pathb"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                with zf.open(zf.namelist()[0]) as f:
                    first = f.readline().decode("utf-8", errors="ignore").strip()
                    f.seek(0)
                    has_hdr = any(k in first.lower() for k in ("open_time", "open"))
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
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "cnt", "tbv", "tbqv", "ign"]

    def one_k(ym: str):
        url = f"https://data.binance.vision/data/futures/um/monthly/klines/{symbol}/5m/{symbol}-5m-{ym}.zip"
        df = fetch_zip_csv(url)
        if df is None or len(df) == 0:
            return None
        df.columns = cols[: len(df.columns)]
        out = df[["open_time", "open", "high", "low", "close", "qv"]].copy()
        for c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        parts = [x for x in ex.map(one_k, MONTHS) if x is not None and len(x) > 0]
    df = pd.concat(parts, ignore_index=True).dropna(subset=["open_time", "close"])
    df["open_time"] = df["open_time"].astype(np.int64)
    df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)
    df["year"] = df["ts"].dt.year
    df["day_str"] = df["ts"].dt.strftime("%Y-%m-%d")

    # Causal rolling VWAP-center (24h = 288 5m bars) as fast volume-weighted well POC
    pv = df["close"] * df["qv"].clip(lower=1e-9)
    qv = df["qv"].clip(lower=1e-9)
    df["poc_24h"] = pv.rolling(288, min_periods=144).sum() / qv.rolling(288, min_periods=144).sum()
    df["dist_bps"] = (df["close"] / df["poc_24h"] - 1.0) * 1e4

    # Causal local volume density: 4h quote vol per bps of 4h range vs 7d median
    rng_4h = ((df["high"].rolling(48).max() - df["low"].rolling(48).min()) / df["close"].clip(lower=1e-9)) * 1e4
    dens_4h = qv.rolling(48).sum() / (rng_4h + 10.0)
    dens_med = dens_4h.rolling(288 * 7, min_periods=288 * 2).median().clip(lower=1e-9)
    df["dens_ratio"] = dens_4h / dens_med

    # Fraction of past 4h (48 bars) spent inside +/- 1.0x half-width will be computed per width W
    print(f"[OK] {symbol:<9} rows={len(df):,} ({time.time()-t0:.1f}s)", flush=True)
    return df


def sim_well_fade(df: pd.DataFrame, edge_bps: float, max_hold: int, deep_well: bool) -> list[tuple[int, str, float]]:
    op = df["open"].values
    cl = df["close"].values
    hi = df["high"].values
    lo = df["low"].values
    poc = df["poc_24h"].values
    dist = df["dist_bps"].values
    dr = df["dens_ratio"].values
    yr = df["year"].values
    ds = df["day_str"].values
    n = len(df)

    # Trapping ratio: fraction of past 4h inside +/- (edge_bps * 1.15)
    inside = (np.abs(dist) <= edge_bps * 1.15).astype(np.float64)
    dwell_frac = pd.Series(inside).rolling(48, min_periods=24).mean().values

    out = []
    next_ok = 288
    kill_bps = edge_bps * 0.65  # stop out if price breaks 0.65*edge_bps past the edge (leaves well)
    for i in range(288, n - max_hold - 2):
        if i < next_ok:
            continue
        if not (np.isfinite(dist[i]) and np.isfinite(dr[i]) and np.isfinite(poc[i]) and np.isfinite(dwell_frac[i])):
            continue
        is_deep = (dwell_frac[i] >= 0.65) and (dr[i] >= 1.25)
        if deep_well and not is_deep:
            continue
        if (not deep_well) and (dr[i] > 0.85):
            continue

        # Entry: fade touch of upper (+edge_bps) or lower (-edge_bps) well edge
        if dist[i] >= edge_bps and dist[i] < edge_bps * 1.5:
            d = -1  # SHORT back toward POC
        elif dist[i] <= -edge_bps and dist[i] > -edge_bps * 1.5:
            d = 1   # LONG back toward POC
        else:
            continue

        p_in = op[i + 1]
        if not np.isfinite(p_in) or p_in <= 0:
            continue
        target_px = poc[i]
        stop_px = p_in * (1.0 - d * (kill_bps / 1e4))

        exit_idx = i + 1 + max_hold
        p_out = cl[exit_idx]
        for j in range(i + 1, i + 1 + max_hold):
            # Conservative order: check stop first (well exit kill-switch)
            if d == 1:
                if lo[j] <= stop_px:
                    p_out = stop_px
                    exit_idx = j
                    break
                if hi[j] >= target_px:
                    p_out = target_px
                    exit_idx = j
                    break
            else:
                if hi[j] >= stop_px:
                    p_out = stop_px
                    exit_idx = j
                    break
                if lo[j] <= target_px:
                    p_out = target_px
                    exit_idx = j
                    break
        g = float(d * (p_out - p_in) / p_in * 1e4)
        out.append((int(yr[i]), str(ds[i]), g))
        next_ok = exit_idx + 1
    return out


def summarize(label: str, trades: list) -> dict:
    if not trades:
        return {"n": 0, "days": 0, "g": 0.0, "net": 0.0, "t_naive": 0.0, "day_g": 0.0, "day_net": 0.0, "t_day": 0.0, "sh": 0.0, "wr": 0.0, "y": {}}
    arr = np.array([g for _, _, g in trades], dtype=np.float64)
    g = float(arr.mean())
    wr = float((arr > 0).mean() * 100.0)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    tn = float(g / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0
    by_day = defaultdict(list)
    by_yr = defaultdict(list)
    for y, d, x in trades:
        by_day[d].append(x)
        by_yr[y].append(x)
    darr = np.array([np.mean(v) for v in by_day.values()], dtype=np.float64)
    dg = float(darr.mean())
    dsd = float(darr.std(ddof=1)) if len(darr) > 1 else 0.0
    td = float(dg / (dsd / math.sqrt(len(darr)))) if dsd > 0 else 0.0
    nd = darr - TK10_BPS
    sh = float((nd.mean() / nd.std(ddof=1)) * math.sqrt(len(darr) / 4.5)) if dsd > 0 else 0.0
    ys = {str(y): round(float(np.mean(by_yr[y])), 1) if by_yr[y] else 0.0 for y in (2022, 2023, 2024, 2025, 2026)}
    print(
        f"  {label:<28} | n={len(arr):5d} d={len(darr):4d} WR={wr:4.1f}% | "
        f"g={g:+6.1f}b net={g-TK10_BPS:+6.1f}b t={tn:+5.2f} | "
        f"DAY g={dg:+6.1f}b net={dg-TK10_BPS:+6.1f}b t_day={td:+5.2f} Sh={sh:+5.2f} | "
        f"22:{ys['2022']:+5.1f} 23:{ys['2023']:+5.1f} 24:{ys['2024']:+5.1f} 25:{ys['2025']:+5.1f} 26:{ys['2026']:+5.1f}",
        flush=True,
    )
    return {"n": len(arr), "days": len(darr), "wr": round(wr, 1), "g": round(g, 1), "net": round(g - TK10_BPS, 1), "t_naive": round(tn, 2), "day_g": round(dg, 1), "day_net": round(dg - TK10_BPS, 1), "t_day": round(td, 2), "sh": round(sh, 2), "y": ys}


def main() -> None:
    t0 = time.time()
    dfs = {sym: load_symbol(sym) for sym in SYMBOLS}
    out = {}

    print("\n================ PATH B: H3 DEEP-WELL RANGE SCALPING vs THIN-AIR CTRL (TK10) ================", flush=True)
    for edge in (20.0, 35.0, 50.0, 75.0):
        for mh, hn in [(12, "1h"), (48, "4h")]:
            dw_t = []
            th_t = []
            for sym in SYMBOLS:
                dw_t.extend(sim_well_fade(dfs[sym], edge, mh, deep_well=True))
                th_t.extend(sim_well_fade(dfs[sym], edge, mh, deep_well=False))
            out[f"DEEP_e{int(edge)}_{hn}"] = summarize(f"DEEP_WELL_e{int(edge)}b_{hn}", dw_t)
            out[f"THIN_e{int(edge)}_{hn}"] = summarize(f"THIN_CTRL_e{int(edge)}b_{hn}", th_t)

    summary = {"symbols": SYMBOLS, "period": "2022-01-01 to 2026-06-30", "fee_tier": "TK10", "elapsed_s": round(time.time() - t0, 1), "results": out}
    Path("exp_h3_deepwell_scalp_6coin_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] exp_h3_deepwell_scalp_6coin finished in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
