#!/usr/bin/env python3
"""ALL-IN-ONE STRESS AUDIT + SHORT-HORIZON QUANTUM/PHYSICS SUITE (6 coins, 2022-2026, TK10).

Parts:
  A. Full Stress Audit of L1_Iso_24h_H8_AIR_ge05 (our 5/5-year near-pass):
     - asym plateau (0.0 / 0.3 / 0.5 / 0.7 / 1.0)
     - per-coin breakdown (BTC, ETH, SOL, BNB, XRP, DOGE)
     - slippage stress (10 / 12 / 15 bps RT) + cumulative daily EW max drawdown
     - LONG vs SHORT vs hedged-day (both L & S active) vs unhedged-day decomposition
     - hold horizon grid (12h / 24h / 36h / 48h)
  B. Born-Oppenheimer Multi-Scale Coupling (Slow 24h L1_AIR_ge05 bias -> Fast 5m trigger)
  C. Anomalous Diffusion / Quantum-Walk Exponent alpha_t (15m / 30m / 1h / 4h)
  D. H3 Potential-Well Tunneling (5m tail range >= 3x 24h median + asym >= 0.50)
  E. Critical Slowing Down (Landau-Zener: lag-1 autocorr rho_1 + swelling var + climbing OI)
  F. Fast-Physics Combinations (BO x Superdiff, Tunnel x Superdiff)

Standing rules: TK10 (10.0 bps RT) primary fee tier, 0 bytes on user PC, Binance Vision ONLY,
both trade_g AND date-clustered DAY_g / t_day reported on every row, IS (2022-2024) vs OOS (2025-2026H1).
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
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/fastphys"})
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
        out = df[["open_time", "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"]].copy()
        for c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        kparts = [x for x in ex.map(one_kline, MONTHS) if x is not None and len(x) > 0]
    kdf = pd.concat(kparts, ignore_index=True).dropna(subset=["open_time", "close"])
    kdf["open_time"] = kdf["open_time"].astype(np.int64)
    kdf["ts"] = pd.to_datetime(kdf["open_time"], unit="ms", utc=True)
    kdf = kdf.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)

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

    # Returns (bps)
    df["ret_5m"] = np.log(df["close"] / df["close"].shift(1)) * 1e4
    df["ret_15m"] = np.log(df["close"] / df["close"].shift(3)) * 1e4
    df["ret_1h"] = np.log(df["close"] / df["close"].shift(12)) * 1e4
    df["ret_4h"] = np.log(df["close"] / df["close"].shift(48)) * 1e4
    df["entry_open"] = df["open"].shift(-1)

    # Bar range (bps) and tail multiple vs 24h median
    df["rng_5m"] = ((df["high"] - df["low"]) / df["close"].clip(lower=1e-9)) * 1e4
    rng_med = df["rng_5m"].rolling(288, min_periods=144).median().clip(lower=1.0)
    df["rng_mult"] = df["rng_5m"] / rng_med

    # 5m taker imbalance
    qv = df["quote_volume"].clip(lower=1e-9)
    bqv = df["taker_buy_quote_volume"].clip(lower=0.0)
    df["imb_5m"] = (2.0 * bqv - qv) / qv

    # OI changes (%)
    df["oi_chg_4h"] = df["sum_open_interest"].pct_change(48) * 100.0

    # Anomalous diffusion / Quantum-Walk exponent alpha_t over 24h (288 5m bars)
    var_5m = df["ret_5m"].rolling(288, min_periods=144).var().clip(lower=1e-6)
    var_1h = df["ret_1h"].rolling(288, min_periods=144).var().clip(lower=1e-6)
    df["alpha_t"] = (np.log(var_1h / var_5m) / math.log(12.0)).clip(0.0, 2.5)

    # Critical Slowing Down: rolling 4h lag-1 autocorr rho_1 of 5m returns + var ratio
    r5 = df["ret_5m"]
    df["rho1_4h"] = r5.rolling(48, min_periods=36).corr(r5.shift(1))
    var_4h = r5.rolling(48, min_periods=36).var()
    var_24h = r5.rolling(288, min_periods=144).var().clip(lower=1e-6)
    df["var_swell"] = var_4h / var_24h

    print(f"[OK] {symbol:<9} rows={len(df):,} metrics={len(mparts)}/{len(days)} ({time.time()-t0:.1f}s)", flush=True)
    return df


def compute_potential_asymmetry(idx: int, direction: int, close: np.ndarray, qv: np.ndarray) -> float:
    start = max(0, idx - 288 * 3)
    p0 = close[idx]
    if not np.isfinite(p0) or p0 <= 0 or idx - start < 100:
        return 0.0
    signed = direction * ((close[start:idx] - p0) / p0)
    vs = qv[start:idx]
    va = float(vs[(signed >= 0.005) & (signed <= 0.025)].sum())
    vb = float(vs[(signed <= -0.005) & (signed >= -0.025)].sum())
    eps = max(float(vs.mean()) * 0.1, 1.0)
    return math.log((vb + eps) / (va + eps))


def eval_nonoverlap(sig: np.ndarray, df: pd.DataFrame, hbars: int) -> list[tuple[int, str, int, float]]:
    ep = df["entry_open"].values
    cl = df["close"].values
    yr = df["year"].values
    ds = df["day_str"].values
    n = len(sig)
    out = []
    next_ok = 0
    for i in range(n - hbars - 2):
        if i < next_ok:
            continue
        d = int(sig[i])
        if d == 0:
            continue
        p_in = ep[i]
        p_out = cl[i + hbars]
        if not np.isfinite(p_in) or not np.isfinite(p_out) or p_in <= 0:
            continue
        out.append((int(yr[i]), str(ds[i]), d, float(d * (p_out - p_in) / p_in * 1e4)))
        next_ok = i + hbars + 1
    return out


def _day_stats(trades: list, fee_bps: float, span_years: float) -> tuple[float, float, float, float, float, int]:
    if not trades:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0)
    by_day = defaultdict(list)
    for _, d, _, x in trades:
        by_day[d].append(x)
    days_sorted = sorted(by_day.keys())
    darr = np.array([np.mean(by_day[d]) for d in days_sorted], dtype=np.float64)
    dg = float(darr.mean())
    dsd = float(darr.std(ddof=1)) if len(darr) > 1 else 0.0
    t_day = float(dg / (dsd / math.sqrt(len(darr)))) if dsd > 0 else 0.0
    net_d = darr - fee_bps
    sh = float((net_d.mean() / net_d.std(ddof=1)) * math.sqrt(len(darr) / span_years)) if dsd > 0 else 0.0
    # Cumulative daily EW equity curve max drawdown (bps, additive unlevered)
    eq = np.cumsum(net_d)
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    max_dd = float(np.min(eq - peak)) if len(eq) > 0 else 0.0
    return (dg, dg - fee_bps, t_day, sh, max_dd, int(len(darr)))


def summarize(trades: list, fee_bps: float = TK10_BPS) -> dict:
    if not trades:
        return {"n": 0, "days": 0, "g": 0.0, "net": 0.0, "t_naive": 0.0, "day_g": 0.0, "day_net": 0.0, "t_day": 0.0, "sh": 0.0, "max_dd_bps": 0.0, "is": {}, "oos": {}, "y": {}}
    arr = np.array([g for _, _, _, g in trades], dtype=np.float64)
    g = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t_naive = float(g / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0
    dg, dn, t_day, sh, max_dd, d_n = _day_stats(trades, fee_bps, 4.5)
    is_t = [t for t in trades if t[0] in (2022, 2023, 2024)]
    oos_t = [t for t in trades if t[0] in (2025, 2026)]
    is_g, is_n, is_td, _, _, _ = _day_stats(is_t, fee_bps, 3.0)
    oos_g, oos_n, oos_td, _, _, _ = _day_stats(oos_t, fee_bps, 1.5)
    by_yr = defaultdict(list)
    for y, _, _, x in trades:
        by_yr[y].append(x)
    ys = {str(y): round(float(np.mean(by_yr[y])), 1) if by_yr[y] else 0.0 for y in (2022, 2023, 2024, 2025, 2026)}
    return {
        "n": int(len(arr)), "days": d_n,
        "g": round(g, 1), "net": round(g - fee_bps, 1), "t_naive": round(t_naive, 2),
        "day_g": round(dg, 1), "day_net": round(dn, 1), "t_day": round(t_day, 2), "sh": round(sh, 2),
        "max_dd_bps": round(max_dd, 0),
        "is": {"day_g": round(is_g, 1), "t_day": round(is_td, 2)},
        "oos": {"day_g": round(oos_g, 1), "t_day": round(oos_td, 2)},
        "y": ys,
    }


def fmt(label: str, s: dict) -> str:
    ys = s["y"]
    i_s = s.get("is", {})
    o_s = s.get("oos", {})
    return (
        f"  {label:<32} | n={s['n']:5d} d={s['days']:4d} | "
        f"g={s['g']:+6.1f}b net={s['net']:+6.1f}b t={s['t_naive']:+5.2f} | "
        f"DAY g={s['day_g']:+6.1f}b net={s['day_net']:+6.1f}b t_day={s['t_day']:+5.2f} Sh={s['sh']:+5.2f} DD={s['max_dd_bps']:+7.0f}b | "
        f"IS:{i_s.get('day_g',0):+5.1f}({i_s.get('t_day',0):+4.2f}) OOS:{o_s.get('day_g',0):+5.1f}({o_s.get('t_day',0):+4.2f}) | "
        f"22:{ys.get('2022',0):+5.1f} 23:{ys.get('2023',0):+5.1f} 24:{ys.get('2024',0):+5.1f} 25:{ys.get('2025',0):+5.1f} 26:{ys.get('2026',0):+5.1f}"
    )


def main() -> None:
    t0 = time.time()
    dfs = {sym: load_symbol(sym) for sym in SYMBOLS}
    common_ms = set(dfs[SYMBOLS[0]]["open_time"].astype(np.int64).tolist())
    for sym in SYMBOLS[1:]:
        common_ms &= set(dfs[sym]["open_time"].astype(np.int64).tolist())
    print(f"[ALIGN] common_ms={len(common_ms):,} bars across {len(SYMBOLS)} coins", flush=True)
    aligned = {
        sym: dfs[sym][dfs[sym]["open_time"].isin(common_ms)].sort_values("open_time").reset_index(drop=True)
        for sym in SYMBOLS
    }

    n_len = len(aligned[SYMBOLS[0]])
    long_cnt4 = np.zeros(n_len, dtype=np.int8)
    short_cnt4 = np.zeros(n_len, dtype=np.int8)
    for sym in SYMBOLS:
        d = aligned[sym]
        oi4 = d["oi_chg_4h"].values
        r4 = d["ret_4h"].values
        long_cnt4 += ((oi4 >= 1.0) & (r4 >= 100.0)).astype(np.int8)
        short_cnt4 += ((oi4 >= 1.0) & (r4 <= -100.0)).astype(np.int8)

    pooled = defaultdict(list)
    per_coin_l1 = {}

    for sym in SYMBOLS:
        df = aligned[sym]
        r5 = df["ret_5m"].values
        r15 = df["ret_15m"].values
        r1 = df["ret_1h"].values
        r4 = df["ret_4h"].values
        oi4 = df["oi_chg_4h"].values
        imb5 = df["imb_5m"].values
        rmult = df["rng_mult"].values
        alpha = df["alpha_t"].values
        rho1 = df["rho1_4h"].values
        vsw = df["var_swell"].values
        ep = df["entry_open"].values
        cl = df["close"].values
        qv = df["quote_volume"].values
        yr = df["year"].values
        ds = df["day_str"].values

        own_l = (oi4 >= 1.0) & (r4 >= 100.0)
        own_s = (oi4 >= 1.0) & (r4 <= -100.0)
        iso_l = own_l & (long_cnt4 <= 2)
        iso_s = own_s & (short_cnt4 <= 2)
        sig_iso = np.where(iso_l, 1, np.where(iso_s, -1, 0)).astype(np.int8)

        # ---- PART A: Full Stress Audit of L1_Iso_24h_H8_AIR_ge05 ----
        l1_coin_trades = []
        air05_mask = np.zeros(n_len, dtype=np.int8)  # tracks active L1_AIR_ge05 entries for Part B
        next_ok = 0
        hb24 = 288
        for i in range(n_len - hb24 - 2):
            if i < next_ok:
                continue
            d = int(sig_iso[i])
            if d == 0:
                continue
            p_in = ep[i]
            p_out = cl[i + hb24]
            if not np.isfinite(p_in) or not np.isfinite(p_out) or p_in <= 0:
                continue
            g = float(d * (p_out - p_in) / p_in * 1e4)
            tup = (int(yr[i]), str(ds[i]), d, g)
            asym = compute_potential_asymmetry(i, d, cl, qv)
            for th in (0.0, 0.3, 0.5, 0.7, 1.0):
                if asym >= th:
                    pooled[f"A_L1_AIR_ge_{th:.1f}_24h"].append(tup)
            if asym >= 0.5:
                air05_mask[i] = d
                l1_coin_trades.append(tup)
                # Hold horizon grid on asym >= 0.5 entries
                for hb, hn in [(144, "12h"), (432, "36h"), (576, "48h")]:
                    if i + hb < n_len and np.isfinite(cl[i + hb]):
                        gh = float(d * (cl[i + hb] - p_in) / p_in * 1e4)
                        pooled[f"A_L1_AIR05_HOLD_{hn}"].append((int(yr[i]), str(ds[i]), d, gh))
            next_ok = i + hb24 + 1
        per_coin_l1[sym] = l1_coin_trades

        # ---- PART B: Born-Oppenheimer (Slow 24h L1_AIR_ge05 Field -> Fast 5m Trigger) ----
        # Forward-fill the slow field direction for 24h (288 5m bars) after an L1_AIR_ge05 signal
        slow_bias = np.zeros(n_len, dtype=np.int8)
        rem = 0
        cur_d = 0
        for i in range(n_len):
            if air05_mask[i] != 0:
                cur_d = int(air05_mask[i])
                rem = 288
            if rem > 0:
                slow_bias[i] = cur_d
                rem -= 1

        bo_burst = np.where(
            (slow_bias == 1) & (imb5 >= 0.25) & (r5 > 0), 1,
            np.where((slow_bias == -1) & (imb5 <= -0.25) & (r5 < 0), -1, 0)
        ).astype(np.int8)
        bo_reclaim = np.where(
            (slow_bias == 1) & (r1 < -20.0) & (r5 > 10.0), 1,
            np.where((slow_bias == -1) & (r1 > 20.0) & (r5 < -10.0), -1, 0)
        ).astype(np.int8)
        ctrl_burst = np.where(
            (imb5 >= 0.25) & (r5 > 10.0), 1,
            np.where((imb5 <= -0.25) & (r5 < -10.0), -1, 0)
        ).astype(np.int8)
        for hb, hn in [(3, "15m"), (12, "1h"), (48, "4h"), (144, "12h")]:
            pooled[f"B_BO_Burst5m_{hn}"].extend(eval_nonoverlap(bo_burst, df, hb))
            pooled[f"B_BO_PullbackRecl_{hn}"].extend(eval_nonoverlap(bo_reclaim, df, hb))
        pooled["B_CTRL_UncondBurst_1h"].extend(eval_nonoverlap(ctrl_burst, df, 12))

        # ---- PART C: Anomalous Diffusion / Quantum-Walk Exponent alpha_t ----
        dir15 = np.where(r15 >= 30.0, 1, np.where(r15 <= -30.0, -1, 0)).astype(np.int8)
        sd_ball = np.where(alpha >= 1.35, dir15, 0).astype(np.int8)
        sd_diff = np.where((alpha >= 0.85) & (alpha <= 1.15), dir15, 0).astype(np.int8)
        sd_sub_fade = np.where(alpha <= 0.80, -dir15, 0).astype(np.int8)
        for hb, hn in [(3, "15m"), (6, "30m"), (12, "1h"), (48, "4h")]:
            pooled[f"C_Superdiff_ge135_{hn}"].extend(eval_nonoverlap(sd_ball, df, hb))
            pooled[f"C_Diffusive_CTRL_{hn}"].extend(eval_nonoverlap(sd_diff, df, hb))
            pooled[f"C_Subdiff_FADE_{hn}"].extend(eval_nonoverlap(sd_sub_fade, df, hb))

        # ---- PART D: H3 Potential-Well Tunneling (5m tail rng >= 3x median) ----
        tail_idx = np.where((rmult >= 3.0) & (np.abs(r5) >= 25.0))[0]
        next_ok_d = {3: 0, 6: 0, 12: 0, 48: 0}
        for i in tail_idx:
            if i >= n_len - 50:
                continue
            d = 1 if r5[i] > 0 else -1
            p_in = ep[i]
            if not np.isfinite(p_in) or p_in <= 0:
                continue
            asym = compute_potential_asymmetry(i, d, cl, qv)
            is_super = np.isfinite(alpha[i]) and (alpha[i] >= 1.35)
            for hb, hn in [(3, "15m"), (6, "30m"), (12, "1h"), (48, "4h")]:
                if i < next_ok_d[hb]:
                    continue
                p_out = cl[i + hb]
                if not np.isfinite(p_out):
                    continue
                g = float(d * (p_out - p_in) / p_in * 1e4)
                tup = (int(yr[i]), str(ds[i]), d, g)
                tup_f = (int(yr[i]), str(ds[i]), -d, -g)
                if asym >= 0.50:
                    pooled[f"D_Tunnel_AIR_CONT_{hn}"].append(tup)
                    pooled[f"D_Tunnel_AIR_FADE_{hn}"].append(tup_f)
                    if is_super:
                        pooled[f"F_COMBO_Tunnel_Super_{hn}"].append(tup)
                elif asym <= -0.50:
                    pooled[f"D_Tunnel_WALL_CTRL_{hn}"].append(tup)
                next_ok_d[hb] = i + hb + 1

        # ---- PART E: Critical Slowing Down (Landau-Zener) ----
        csd_hi = np.where((rho1 >= 0.15) & (vsw >= 1.2) & (oi4 >= 0.5) & (np.abs(r5) >= 25.0), np.sign(r5), 0).astype(np.int8)
        csd_lo = np.where((rho1 <= 0.0) & (np.abs(r5) >= 25.0), np.sign(r5), 0).astype(np.int8)
        for hb, hn in [(3, "15m"), (12, "1h"), (48, "4h")]:
            pooled[f"E_CSD_HIGH_{hn}"].extend(eval_nonoverlap(csd_hi, df, hb))
            pooled[f"E_CSD_LOW_CTRL_{hn}"].extend(eval_nonoverlap(csd_lo, df, hb))

        # ---- PART F: Born-Oppenheimer x Superdiffusion ----
        bo_sup = np.where(alpha >= 1.35, bo_burst, 0).astype(np.int8)
        for hb, hn in [(12, "1h"), (48, "4h")]:
            pooled[f"F_COMBO_BO_Super_{hn}"].extend(eval_nonoverlap(bo_sup, df, hb))

    # Build HEDGED vs UNHEDGED day decomposition for A_L1_AIR_ge_0.5_24h
    l1_all = pooled["A_L1_AIR_ge_0.5_24h"]
    day_dirs = defaultdict(set)
    for _, d, sgn, _ in l1_all:
        day_dirs[d].add(sgn)
    pooled["A_L1_AIR05_ONLY_LONG"] = [t for t in l1_all if t[2] == 1]
    pooled["A_L1_AIR05_ONLY_SHORT"] = [t for t in l1_all if t[2] == -1]
    pooled["A_L1_AIR05_HEDGED_DAYS"] = [t for t in l1_all if len(day_dirs[t[1]]) == 2]
    pooled["A_L1_AIR05_UNHEDGED_DAYS"] = [t for t in l1_all if len(day_dirs[t[1]]) == 1]

    out_stats = {}
    sections = [
        ("PART A1: L1_Iso_24h x H8 ASYM PLATEAU (TK10)", [
            "A_L1_AIR_ge_0.0_24h", "A_L1_AIR_ge_0.3_24h", "A_L1_AIR_ge_0.5_24h",
            "A_L1_AIR_ge_0.7_24h", "A_L1_AIR_ge_1.0_24h",
        ]),
        ("PART A2: L1_AIR05 HOLD HORIZONS & LONG/SHORT/HEDGED-DAY SPLIT (TK10)", [
            "A_L1_AIR05_HOLD_12h", "A_L1_AIR_ge_0.5_24h", "A_L1_AIR05_HOLD_36h", "A_L1_AIR05_HOLD_48h",
            "A_L1_AIR05_ONLY_LONG", "A_L1_AIR05_ONLY_SHORT",
            "A_L1_AIR05_HEDGED_DAYS", "A_L1_AIR05_UNHEDGED_DAYS",
        ]),
        ("PART B: BORN-OPPENHEIMER (24h L1_AIR05 FIELD -> 5m TRIGGER, TK10)", [
            "B_BO_Burst5m_15m", "B_BO_Burst5m_1h", "B_BO_Burst5m_4h", "B_BO_Burst5m_12h",
            "B_BO_PullbackRecl_15m", "B_BO_PullbackRecl_1h", "B_BO_PullbackRecl_4h", "B_BO_PullbackRecl_12h",
            "B_CTRL_UncondBurst_1h",
        ]),
        ("PART C: ANOMALOUS DIFFUSION / QUANTUM-WALK EXPONENT alpha_t (TK10)", [
            "C_Superdiff_ge135_15m", "C_Superdiff_ge135_30m", "C_Superdiff_ge135_1h", "C_Superdiff_ge135_4h",
            "C_Diffusive_CTRL_15m", "C_Diffusive_CTRL_1h", "C_Diffusive_CTRL_4h",
            "C_Subdiff_FADE_15m", "C_Subdiff_FADE_1h", "C_Subdiff_FADE_4h",
        ]),
        ("PART D: H3 POTENTIAL-WELL TUNNELING (5m >= 3x rng, TK10)", [
            "D_Tunnel_AIR_CONT_15m", "D_Tunnel_AIR_CONT_30m", "D_Tunnel_AIR_CONT_1h", "D_Tunnel_AIR_CONT_4h",
            "D_Tunnel_AIR_FADE_15m", "D_Tunnel_AIR_FADE_1h",
            "D_Tunnel_WALL_CTRL_15m", "D_Tunnel_WALL_CTRL_1h", "D_Tunnel_WALL_CTRL_4h",
        ]),
        ("PART E: CRITICAL SLOWING DOWN (rho1>=0.15 + swell + OI, TK10)", [
            "E_CSD_HIGH_15m", "E_CSD_HIGH_1h", "E_CSD_HIGH_4h",
            "E_CSD_LOW_CTRL_15m", "E_CSD_LOW_CTRL_1h", "E_CSD_LOW_CTRL_4h",
        ]),
        ("PART F: FAST-PHYSICS COMBINATIONS (TK10)", [
            "F_COMBO_BO_Super_1h", "F_COMBO_BO_Super_4h",
            "F_COMBO_Tunnel_Super_15m", "F_COMBO_Tunnel_Super_1h", "F_COMBO_Tunnel_Super_4h",
        ]),
    ]

    for title, keys in sections:
        print(f"\n================ {title} ================", flush=True)
        for k in keys:
            s = summarize(pooled.get(k, []))
            out_stats[k] = s
            print(fmt(k, s), flush=True)

    print("\n================ PART A3: L1_AIR05 PER-COIN BREAKDOWN (TK10) ================", flush=True)
    pc_stats = {}
    for sym in SYMBOLS:
        s = summarize(per_coin_l1[sym])
        pc_stats[sym] = s
        print(fmt(f"COIN_{sym}", s), flush=True)

    print("\n================ PART A4: L1_AIR05 SLIPPAGE STRESS (10 / 12 / 15 bps RT) ================", flush=True)
    slip_stats = {}
    for fee in (10.0, 12.0, 15.0):
        s = summarize(l1_all, fee_bps=fee)
        slip_stats[f"fee_{int(fee)}b"] = s
        print(fmt(f"L1_AIR05_FEE_{int(fee)}b", s), flush=True)

    summary = {
        "symbols": SYMBOLS,
        "period": "2022-01-01 to 2026-06-30",
        "primary_fee_tier": "TK10",
        "elapsed_s": round(time.time() - t0, 1),
        "results": out_stats,
        "per_coin_l1_air05": pc_stats,
        "slippage_stress_l1_air05": slip_stats,
    }
    Path("exp_l1_stress_and_fastphys_6coin_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] exp_l1_stress_and_fastphys_6coin finished in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
