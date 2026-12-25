#!/usr/bin/env python3
"""PATH C: 14-COIN FUNDING-RATE CARRY & CROSS-SECTIONAL DISPERSION (2022-2026, TK10)

Tests structural, non-directional carry strategies using Binance Vision monthly:
  - fundingRate (8h settled funding)
  - klines/1h   (exact prices at 00:00 / 08:00 / 16:00 UTC settlements)

Strategies tested (exact funding leg + price leg + TK10 turnover fee leg!):
  C1. Cross-sectional dollar-neutral (Short top-2 / Long bot-2 trailing funding), 8h rebalance
  C2. Cross-sectional dollar-neutral (Short top-2 / Long bot-2 trailing 3d funding), 7d rebalance
  C3. Extreme spread carry (only enter when top-bot funding spread >= 3 bps/8h), 3d hold
  C4. Pure spot-perp delta-neutral carry (Short perp + Long spot, zero price risk):
      enter when trailing 3d funding >= 1.5 / 3.0 / 5.0 bps per 8h, exit when < 0.5 bps.

Baskets: ORIG6, UNSEEN8, and ALL14 (2022-01-01 -> 2026-11-30).
Standing rules: TK10 (5.0 bps/side = 10.0 bps RT) exclusively, 0 bytes on user PC,
date-clustered daily t_day & Sharpe, IS (2022-2024) vs OOS (2025-2026), year-by-year.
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

ORIG6 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"]
UNSEEN8 = ["AVAXUSDT", "LINKUSDT", "ADAUSDT", "DOTUSDT", "LTCUSDT", "ATOMUSDT", "NEARUSDT", "UNIUSDT"]
ALL14 = ORIG6 + UNSEEN8
SIDE_FEE_BPS = 5.0  # TK10 = 10.0 bps RT (5.0 bps per side)
MONTHS = [f"{y}-{m:02d}" for y in (2022, 2023, 2024, 2025) for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 12)]


def fetch_zip_csv(url: str, timeout: int = 45) -> pd.DataFrame | None:
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/carry"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                with zf.open(zf.namelist()[0]) as f:
                    first = f.readline().decode("utf-8", errors="ignore").strip()
                    f.seek(0)
                    has_hdr = any(k in first.lower() for k in ("calc_time", "open_time", "funding", "open"))
                    return pd.read_csv(f, header=0 if has_hdr else None)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(0.5 * attempt)
        except Exception:
            time.sleep(0.5 * attempt)
    return None


def load_symbol(sym: str) -> pd.DataFrame:
    t0 = time.time()
    kcols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "cnt", "tbv", "tbqv", "ign"]

    def one_fr(ym: str):
        url = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip"
        df = fetch_zip_csv(url)
        if df is None or len(df) == 0:
            return None
        df.columns = [c.strip().lower() for c in df.columns]
        tcol = "calc_time" if "calc_time" in df.columns else df.columns[0]
        rcol = "last_funding_rate" if "last_funding_rate" in df.columns else df.columns[-1]
        out = pd.DataFrame({
            "ms": pd.to_numeric(df[tcol], errors="coerce"),
            "fr_bps": pd.to_numeric(df[rcol], errors="coerce") * 1e4,
        })
        return out.dropna()

    def one_k(ym: str):
        url = f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{ym}.zip"
        df = fetch_zip_csv(url)
        if df is None or len(df) == 0:
            return None
        df.columns = kcols[: len(df.columns)]
        out = pd.DataFrame({
            "ms": pd.to_numeric(df["open_time"], errors="coerce"),
            "open": pd.to_numeric(df["open"], errors="coerce"),
        })
        return out.dropna()

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        fparts = [x for x in ex.map(one_fr, MONTHS) if x is not None and len(x) > 0]
        kparts = [x for x in ex.map(one_k, MONTHS) if x is not None and len(x) > 0]

    fdf = pd.concat(fparts, ignore_index=True)
    # Snap funding calc_time to exact 1h boundary (3,600,000 ms)
    fdf["ms"] = (fdf["ms"].astype(np.int64) // 3_600_000) * 3_600_000
    fdf = fdf.sort_values("ms").drop_duplicates("ms", keep="last").reset_index(drop=True)

    kdf = pd.concat(kparts, ignore_index=True)
    kdf["ms"] = kdf["ms"].astype(np.int64)
    kdf = kdf.sort_values("ms").drop_duplicates("ms", keep="last").reset_index(drop=True)

    df = fdf.merge(kdf, on="ms", how="inner").sort_values("ms").reset_index(drop=True)
    df["px_ret_bps"] = (df["open"].shift(-1) / df["open"] - 1.0) * 1e4
    df["fr_trail_3d"] = df["fr_bps"].rolling(9, min_periods=3).mean()
    print(f"[OK] {sym:<9} rows={len(df):,} avg_fr={df['fr_bps'].mean():+.3f}b/8h ({time.time()-t0:.1f}s)", flush=True)
    return df


def summarize_daily(dates: list[str], years: list[int], daily_gross: np.ndarray, daily_fee: np.ndarray, label: str) -> dict:
    # Aggregate 8h intervals -> UTC calendar day sum (exact daily portfolio return in bps)
    by_day_g = defaultdict(float)
    by_day_f = defaultdict(float)
    by_day_y = {}
    for d, y, g, f in zip(dates, years, daily_gross, daily_fee):
        by_day_g[d] += float(g)
        by_day_f[d] += float(f)
        by_day_y[d] = int(y)
    ds = sorted(by_day_g.keys())
    dg = np.array([by_day_g[d] for d in ds], dtype=np.float64)
    df = np.array([by_day_f[d] for d in ds], dtype=np.float64)
    dn = dg - df
    yrs = np.array([by_day_y[d] for d in ds])

    def _st(arr: np.ndarray) -> tuple[float, float, float]:
        if len(arr) < 3:
            return (0.0, 0.0, 0.0)
        m = float(arr.mean())
        sd = float(arr.std(ddof=1))
        t = float(m / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0
        sh = float((m / sd) * math.sqrt(365.0)) if sd > 0 else 0.0
        return (m, t, sh)

    gm, _, _ = _st(dg)
    nm, nt, nsh = _st(dn)
    fm = float(df.mean())
    eq = np.cumsum(dn)
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    mdd = float(np.min(eq - peak)) if len(eq) > 0 else 0.0
    is_m = np.isin(yrs, [2022, 2023, 2024])
    oos_m = np.isin(yrs, [2025, 2026])
    is_nm, is_t, _ = _st(dn[is_m])
    oos_nm, oos_t, _ = _st(dn[oos_m])
    ann_net_pct = nm * 365.0 / 100.0
    y_str = {str(y): round(float(dn[yrs == y].mean()), 2) if (yrs == y).any() else 0.0 for y in (2022, 2023, 2024, 2025, 2026)}
    line = (
        f"  {label:<30} | d={len(ds):4d} | g={gm:+6.2f}b fee={fm:5.2f}b net={nm:+6.2f}b/d ({ann_net_pct:+6.1f}%/y) | "
        f"t_day={nt:+5.2f} Sh={nsh:+5.2f} DD={mdd:+7.0f}b | IS:{is_nm:+5.2f}({is_t:+4.2f}) OOS:{oos_nm:+5.2f}({oos_t:+4.2f}) | "
        f"22:{y_str['2022']:+5.2f} 23:{y_str['2023']:+5.2f} 24:{y_str['2024']:+5.2f} 25:{y_str['2025']:+5.2f} 26:{y_str['2026']:+5.2f}"
    )
    print(line, flush=True)
    return {
        "days": len(ds), "gross_day": round(gm, 2), "fee_day": round(fm, 2), "net_day": round(nm, 2),
        "ann_net_pct": round(ann_net_pct, 1), "t_day": round(nt, 2), "sharpe": round(nsh, 2), "max_dd_bps": round(mdd, 0),
        "is_net_day": round(is_nm, 2), "oos_net_day": round(oos_nm, 2), "years_net_day": y_str,
    }


def run_cs_carry(name: str, syms: list[str], dfs: dict[str, pd.DataFrame], rebal_every: int, k: int = 2, min_spread: float = 0.0, use_trail: bool = True) -> dict:
    common_ms = set(dfs[syms[0]]["ms"].tolist())
    for s in syms[1:]:
        common_ms &= set(dfs[s]["ms"].tolist())
    ms_arr = sorted(common_ms)
    aligned = {s: dfs[s][dfs[s]["ms"].isin(common_ms)].sort_values("ms").reset_index(drop=True) for s in syms}
    T = len(ms_arr)
    N = len(syms)
    fr_mat = np.column_stack([aligned[s]["fr_bps"].values for s in syms])
    sig_mat = np.column_stack([(aligned[s]["fr_trail_3d"] if use_trail else aligned[s]["fr_bps"]).values for s in syms])
    pr_mat = np.column_stack([aligned[s]["px_ret_bps"].values for s in syms])
    ts = pd.to_datetime(ms_arr, unit="ms", utc=True)
    dates = ts.strftime("%Y-%m-%d").tolist()
    years = ts.year.tolist()

    w = np.zeros(N, dtype=np.float64)
    g_arr = np.zeros(T, dtype=np.float64)
    f_arr = np.zeros(T, dtype=np.float64)
    for t in range(1, T - 1):
        # Decide new target weights using ONLY t-1 known funding!
        if t % rebal_every == 0:
            s_prev = sig_mat[t - 1]
            if np.all(np.isfinite(s_prev)):
                order = np.argsort(s_prev)  # ascending
                bot = order[:k]
                top = order[-k:]
                spread = float(s_prev[top].mean() - s_prev[bot].mean())
                new_w = np.zeros(N, dtype=np.float64)
                if spread >= min_spread:
                    new_w[top] = -0.5 / k  # Short high funding (earns +fr)
                    new_w[bot] = +0.5 / k  # Long low funding (pays -fr)
                turnover = float(np.abs(new_w - w).sum())
                f_arr[t] = turnover * SIDE_FEE_BPS
                w = new_w
        # Realize interval t -> t+1: price PnL + funding cashflow
        pr = np.nan_to_num(pr_mat[t], nan=0.0)
        fr = np.nan_to_num(fr_mat[t + 1], nan=0.0)  # funding settled at end of interval
        # Short weight (negative) earns +fr, Long weight (positive) pays -fr -> -w * fr
        g_arr[t] = float(np.sum(w * pr - w * fr))

    return summarize_daily(dates[:-1], years[:-1], g_arr[:-1], f_arr[:-1], name)


def run_spot_perp_carry(sym: str, df: pd.DataFrame, enter_th: float, exit_th: float, cost_side_bps: float = SIDE_FEE_BPS) -> dict:
    fr = df["fr_bps"].values
    tr = df["fr_trail_3d"].values
    ts = pd.to_datetime(df["ms"].values, unit="ms", utc=True)
    dates = ts.strftime("%Y-%m-%d").tolist()
    years = ts.year.tolist()
    T = len(df)
    pos = 0.0  # 1.0 = Short Perp + Long Spot (delta-neutral)
    g_arr = np.zeros(T, dtype=np.float64)
    f_arr = np.zeros(T, dtype=np.float64)
    for t in range(1, T):
        prev = tr[t - 1]
        if np.isfinite(prev):
            if pos == 0.0 and prev >= enter_th:
                pos = 1.0
                f_arr[t] = cost_side_bps * 2.0  # entry (spot+perp = 2 sides)
            elif pos == 1.0 and prev < exit_th:
                pos = 0.0
                f_arr[t] = cost_side_bps * 2.0  # exit
        if pos > 0.0 and np.isfinite(fr[t]):
            g_arr[t] = pos * float(fr[t])
    return summarize_daily(dates, years, g_arr, f_arr, f"C4_SpotPerp_{sym}_{enter_th:.1f}b")


def main() -> None:
    t0 = time.time()
    dfs = {sym: load_symbol(sym) for sym in ALL14}
    out = {}

    print("\n================ C1-C3: CROSS-SECTIONAL DOLLAR-NEUTRAL FUNDING CARRY (TK10) ================", flush=True)
    for bname, syms in [("ORIG6", ORIG6), ("UNSEEN8", UNSEEN8), ("ALL14", ALL14)]:
        k = 2 if bname != "ALL14" else 3
        out[f"C1_8h_{bname}"] = run_cs_carry(f"C1_CS_8h_{bname}", syms, dfs, rebal_every=1, k=k, min_spread=0.0, use_trail=False)
        out[f"C2_7d_{bname}"] = run_cs_carry(f"C2_CS_7d_{bname}", syms, dfs, rebal_every=21, k=k, min_spread=0.0, use_trail=True)
        out[f"C3_3d_sp3_{bname}"] = run_cs_carry(f"C3_CS_3d_sp3_{bname}", syms, dfs, rebal_every=9, k=k, min_spread=3.0, use_trail=True)

    print("\n================ C4: PURE DELTA-NEUTRAL SPOT+PERP CARRY (ZERO PRICE RISK, TK10) ================", flush=True)
    for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT"]:
        for th in (1.5, 3.0):
            out[f"C4_{sym}_{th}"] = run_spot_perp_carry(sym, dfs[sym], enter_th=th, exit_th=0.5)

    summary = {"period": "2022-01-01 to 2026-11-30", "fee_tier": "TK10", "elapsed_s": round(time.time() - t0, 1), "results": out}
    Path("exp_funding_carry_14coin_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] exp_funding_carry_14coin finished in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
