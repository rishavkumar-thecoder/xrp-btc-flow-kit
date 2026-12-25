#!/usr/bin/env python3
"""FOLLOW-UP TEST (exp-lead3-6coin): The 3 Surviving Leads from Run 51849132496.

Strictly apples-to-apples with exp_quantum_4formulas_6coin.py:
  - 6 USDT-M perpetuals (BTC, ETH, SOL, BNB, XRP, DOGE), 2022-01-01 -> 2026-06-30.
  - TK10 (10.0 bps RT taker fee) exclusively.
  - Exact integer open_time (ms) alignment across all 6 coins.
  - Data hygiene fix: clip imb_z and oi_z to [-10, 10] (no overflow warnings).
  - Non-overlapping next-open entries, date-clustered daily EW t_day & Sharpe,
    explicit IS (2022-2024) vs OOS (2025-2026H1) split, and year-by-year gross bps.

Leads tested:
  1. F1_Isolated_1to2_24h x H8 AIR_POCKET (vs WALL, unfiltered, and LONG/SHORT split)
     using exact H3/H8 rolling 3-day signed quote-volume potential asymmetry:
       AIR_POCKET: asym >= +0.50 (thin liquidity ahead)
       AIR_LIGHT:  asym >= +0.00
       WALL:       asym <= -0.50 (deep wall ahead)
     Also checks Kramers-combined Isolated_1to2 x (k_esc >= 1.0 vs <= 0.0).
  2. F2_Q3_LongLiq_BOUNCE (INVERTED: LONG bounce after imb_z<0, oi_z<0, |z|>=2.0)
     at 4h and 24h, plus causal BTC 7d regime-guard ablations (>-5%, >0%).
  3. F1_SyncWave_ge4_1h_FADE (INVERTED: fade 4+/6 simultaneous 1h spikes)
     at 1h and 4h, explicitly comparing 2022-2024 vs 2025-2026H1.

Standing rules: TK10 ONLY, 0 bytes on user PC, Binance Vision ONLY, date-clustered t_day >= 2.0 gate.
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
Z_CLIP = 10.0
MONTHS = (
    [f"{y}-{m:02d}" for y in (2022, 2023, 2024, 2025) for m in range(1, 13)]
    + [f"2026-{m:02d}" for m in range(1, 7)]
)


def fetch_zip_csv(url: str, timeout: int = 60) -> pd.DataFrame | None:
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/lead3"})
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
        out = df[["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"]].copy()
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

    # Returns (bps / %)
    df["ret_1h"] = np.log(df["close"] / df["close"].shift(12)) * 1e4
    df["ret_4h"] = np.log(df["close"] / df["close"].shift(48)) * 1e4
    df["ret_7d_pct"] = (df["close"] / df["close"].shift(288 * 7) - 1.0) * 100.0
    df["entry_open"] = df["open"].shift(-1)

    # OI changes (%)
    df["oi_chg_1h"] = df["sum_open_interest"].pct_change(12) * 100.0
    df["oi_chg_4h"] = df["sum_open_interest"].pct_change(48) * 100.0

    # Taker flow imbalance (4h)
    qv = df["quote_volume"].clip(lower=1e-9)
    bqv = df["taker_buy_quote_volume"].clip(lower=0.0)
    sqv = (qv - bqv).clip(lower=0.0)
    b4 = bqv.rolling(48, min_periods=48).sum()
    s4 = sqv.rolling(48, min_periods=48).sum()
    df["imb_4h"] = (b4 - s4) / (b4 + s4).clip(lower=1e-9)

    # Causal 30d z-scores clipped to [-10, 10]
    W30 = 8640
    im = df["imb_4h"].rolling(W30, min_periods=1000).mean()
    isd = df["imb_4h"].rolling(W30, min_periods=1000).std().clip(lower=1e-6)
    df["imb_z"] = ((df["imb_4h"] - im) / isd).clip(-Z_CLIP, Z_CLIP)

    om = df["oi_chg_4h"].rolling(W30, min_periods=1000).mean()
    osd = df["oi_chg_4h"].rolling(W30, min_periods=1000).std().clip(lower=1e-6)
    df["oi_z"] = ((df["oi_chg_4h"] - om) / osd).clip(-Z_CLIP, Z_CLIP)

    # Burstiness temperature T_eff (1h quote vol / 30d median)
    qv1h = qv.rolling(12, min_periods=12).sum()
    qv1h_med = qv1h.rolling(W30, min_periods=1000).median().clip(lower=1.0)
    df["t_eff"] = (qv1h / qv1h_med).clip(0.1, 20.0)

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


def eval_nonoverlap(sig: np.ndarray, df: pd.DataFrame, hbars: int) -> list[tuple[int, str, float]]:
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
        out.append((int(yr[i]), str(ds[i]), float(d * (p_out - p_in) / p_in * 1e4)))
        next_ok = i + hbars + 1
    return out


def _day_stats(trades: list[tuple[int, str, float]], span_years: float) -> tuple[float, float, float, float, int]:
    if not trades:
        return (0.0, 0.0, 0.0, 0.0, 0)
    by_day = defaultdict(list)
    for _, d, x in trades:
        by_day[d].append(x)
    darr = np.array([np.mean(v) for v in by_day.values()], dtype=np.float64)
    dg = float(darr.mean())
    dsd = float(darr.std(ddof=1)) if len(darr) > 1 else 0.0
    t_day = float(dg / (dsd / math.sqrt(len(darr)))) if dsd > 0 else 0.0
    net_d = darr - TK10_BPS
    sh = float((net_d.mean() / net_d.std(ddof=1)) * math.sqrt(len(darr) / span_years)) if dsd > 0 else 0.0
    return (dg, dg - TK10_BPS, t_day, sh, int(len(darr)))


def summarize(trades: list[tuple[int, str, float]]) -> dict:
    if not trades:
        return {"n": 0, "days": 0, "g": 0.0, "net": 0.0, "t_naive": 0.0, "day_g": 0.0, "day_net": 0.0, "t_day": 0.0, "sh": 0.0, "is": {}, "oos": {}, "y": {}}
    arr = np.array([g for _, _, g in trades], dtype=np.float64)
    g = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t_naive = float(g / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0
    dg, dn, t_day, sh, d_n = _day_stats(trades, 4.5)

    is_t = [t for t in trades if t[0] in (2022, 2023, 2024)]
    oos_t = [t for t in trades if t[0] in (2025, 2026)]
    is_g, is_n, is_td, is_sh, is_d = _day_stats(is_t, 3.0)
    oos_g, oos_n, oos_td, oos_sh, oos_d = _day_stats(oos_t, 1.5)

    by_yr = defaultdict(list)
    for y, _, x in trades:
        by_yr[y].append(x)
    ys = {str(y): round(float(np.mean(by_yr[y])), 1) if by_yr[y] else 0.0 for y in (2022, 2023, 2024, 2025, 2026)}
    return {
        "n": int(len(arr)), "days": d_n,
        "g": round(g, 1), "net": round(g - TK10_BPS, 1), "t_naive": round(t_naive, 2),
        "day_g": round(dg, 1), "day_net": round(dn, 1), "t_day": round(t_day, 2), "sh": round(sh, 2),
        "is": {"day_g": round(is_g, 1), "day_net": round(is_n, 1), "t_day": round(is_td, 2), "sh": round(is_sh, 2), "days": is_d},
        "oos": {"day_g": round(oos_g, 1), "day_net": round(oos_n, 1), "t_day": round(oos_td, 2), "sh": round(oos_sh, 2), "days": oos_d},
        "y": ys,
    }


def fmt(label: str, s: dict) -> str:
    ys = s["y"]
    i_s = s.get("is", {})
    o_s = s.get("oos", {})
    return (
        f"  {label:<32} | n={s['n']:5d} d={s['days']:4d} | "
        f"g={s['g']:+6.1f}b net={s['net']:+6.1f}b t={s['t_naive']:+5.2f} | "
        f"DAY g={s['day_g']:+6.1f}b net={s['day_net']:+6.1f}b t_day={s['t_day']:+5.2f} Sh={s['sh']:+5.2f} | "
        f"IS:{i_s.get('day_g',0):+5.1f}({i_s.get('t_day',0):+4.2f}) OOS:{o_s.get('day_g',0):+5.1f}({o_s.get('t_day',0):+4.2f}) | "
        f"22:{ys.get('2022',0):+5.1f} 23:{ys.get('2023',0):+5.1f} 24:{ys.get('2024',0):+5.1f} 25:{ys.get('2025',0):+5.1f} 26:{ys.get('2026',0):+5.1f}"
    )


def main() -> None:
    t0 = time.time()
    dfs = {sym: load_symbol(sym) for sym in SYMBOLS}

    # Align on exact integer open_time (ms)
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
    long_cnt1 = np.zeros(n_len, dtype=np.int8)
    short_cnt1 = np.zeros(n_len, dtype=np.int8)
    for sym in SYMBOLS:
        d = aligned[sym]
        oi4 = d["oi_chg_4h"].values
        r4 = d["ret_4h"].values
        long_cnt4 += ((oi4 >= 1.0) & (r4 >= 100.0)).astype(np.int8)
        short_cnt4 += ((oi4 >= 1.0) & (r4 <= -100.0)).astype(np.int8)
        # Same definition as F1_SyncWave_ge4_1h in Run 51849132496 (uses 4h OI>=1%, |r4|>=100b held for 1h)
        long_cnt1 += ((oi4 >= 1.0) & (r4 >= 100.0)).astype(np.int8)
        short_cnt1 += ((oi4 >= 1.0) & (r4 <= -100.0)).astype(np.int8)

    btc_r7d = aligned["BTCUSDT"]["ret_7d_pct"].values
    pooled = defaultdict(list)

    for sym in SYMBOLS:
        df = aligned[sym]
        r4 = df["ret_4h"].values
        oi4 = df["oi_chg_4h"].values
        iz = df["imb_z"].values
        oz = df["oi_z"].values
        te = df["t_eff"].values
        ep = df["entry_open"].values
        cl = df["close"].values
        qv = df["quote_volume"].values
        yr = df["year"].values
        ds = df["day_str"].values

        own_l = (oi4 >= 1.0) & (r4 >= 100.0)
        own_s = (oi4 >= 1.0) & (r4 <= -100.0)

        # ---- LEAD 1: F1_Isolated_1to2_24h x H8 AIR_POCKET / WALL / Kramers ----
        iso_l = own_l & (long_cnt4 <= 2)
        iso_s = own_s & (short_cnt4 <= 2)
        sig_iso = np.where(iso_l, 1, np.where(iso_s, -1, 0)).astype(np.int8)
        sig_iso_l = np.where(iso_l, 1, 0).astype(np.int8)
        sig_iso_s = np.where(iso_s, -1, 0).astype(np.int8)

        pooled["L1_Iso_1to2_24h_ALL"].extend(eval_nonoverlap(sig_iso, df, 288))
        pooled["L1_Iso_1to2_24h_LONG"].extend(eval_nonoverlap(sig_iso_l, df, 288))
        pooled["L1_Iso_1to2_24h_SHORT"].extend(eval_nonoverlap(sig_iso_s, df, 288))

        # Exact H3/H8 rolling 3-day signed quote-volume potential asymmetry on Isolated 1-2 entries
        next_ok = 0
        hb = 288
        for i in range(len(sig_iso) - hb - 2):
            if i < next_ok:
                continue
            d = int(sig_iso[i])
            if d == 0:
                continue
            p_in = ep[i]
            p_out = cl[i + hb]
            if not np.isfinite(p_in) or not np.isfinite(p_out) or p_in <= 0:
                continue
            g = float(d * (p_out - p_in) / p_in * 1e4)
            tup = (int(yr[i]), str(ds[i]), g)
            asym = compute_potential_asymmetry(i, d, cl, qv)
            t_val = float(te[i]) if np.isfinite(te[i]) else 1.0
            k_esc = math.log(max(t_val, 0.1)) + asym
            if asym >= 0.50:
                pooled["L1_Iso_24h_H8_AIR_ge05"].append(tup)
            elif asym >= 0.0:
                pooled["L1_Iso_24h_H8_AIR_0to05"].append(tup)
            elif asym <= -0.50:
                pooled["L1_Iso_24h_H8_WALL_le_m05"].append(tup)
            else:
                pooled["L1_Iso_24h_H8_WALL_m05to0"].append(tup)

            if asym >= 0.0:
                pooled["L1_Iso_24h_H8_AIR_ALL"].append(tup)
            else:
                pooled["L1_Iso_24h_H8_WALL_ALL"].append(tup)

            if k_esc >= 1.2:
                pooled["L1_Iso_24h_Kramers_HIGH"].append(tup)
            elif k_esc <= 0.0:
                pooled["L1_Iso_24h_Kramers_LOW"].append(tup)
            next_ok = i + hb + 1

        # ---- LEAD 2: F2_Q3_LongLiq_BOUNCE (INVERTED: LONG) + BTC 7d Regime Guard ----
        mag = np.sqrt(np.nan_to_num(iz, nan=0.0) ** 2 + np.nan_to_num(oz, nan=0.0) ** 2)
        q3 = (mag >= 2.0) & (iz < 0) & (oz < 0)
        q3_b5 = q3 & (btc_r7d > -5.0)
        q3_b0 = q3 & (btc_r7d > 0.0)
        for name, cond in [
            ("L2_Q3_BOUNCE_ALL", q3),
            ("L2_Q3_BOUNCE_BTC7d_gt_m5", q3_b5),
            ("L2_Q3_BOUNCE_BTC7d_gt_0", q3_b0),
        ]:
            sig = np.where(cond, 1, 0).astype(np.int8)
            for hbars, hn in [(48, "4h"), (288, "24h")]:
                pooled[f"{name}_{hn}"].extend(eval_nonoverlap(sig, df, hbars))

        # ---- LEAD 3: F1_SyncWave_ge4_1h_FADE (INVERTED) ----
        sync_l = own_l & (long_cnt1 >= 4)
        sync_s = own_s & (short_cnt1 >= 4)
        sig_fade = np.where(sync_l, -1, np.where(sync_s, 1, 0)).astype(np.int8)
        pooled["L3_SyncWave_ge4_1h_FADE"].extend(eval_nonoverlap(sig_fade, df, 12))
        pooled["L3_SyncWave_ge4_4h_FADE"].extend(eval_nonoverlap(sig_fade, df, 48))

    sections = [
        ("LEAD 1: F1_Isolated_1to2_24h x H8 AIR_POCKET / WALL / KRAMERS", [
            "L1_Iso_1to2_24h_ALL", "L1_Iso_1to2_24h_LONG", "L1_Iso_1to2_24h_SHORT",
            "L1_Iso_24h_H8_AIR_ALL", "L1_Iso_24h_H8_WALL_ALL",
            "L1_Iso_24h_H8_AIR_ge05", "L1_Iso_24h_H8_AIR_0to05",
            "L1_Iso_24h_H8_WALL_m05to0", "L1_Iso_24h_H8_WALL_le_m05",
            "L1_Iso_24h_Kramers_HIGH", "L1_Iso_24h_Kramers_LOW",
        ]),
        ("LEAD 2: F2_Q3_LongLiq_BOUNCE (LONG) + BTC 7d REGIME GUARD", [
            "L2_Q3_BOUNCE_ALL_4h", "L2_Q3_BOUNCE_BTC7d_gt_m5_4h", "L2_Q3_BOUNCE_BTC7d_gt_0_4h",
            "L2_Q3_BOUNCE_ALL_24h", "L2_Q3_BOUNCE_BTC7d_gt_m5_24h", "L2_Q3_BOUNCE_BTC7d_gt_0_24h",
        ]),
        ("LEAD 3: F1_SyncWave_ge4_FADE (INVERTED 4+/6 SPIKES)", [
            "L3_SyncWave_ge4_1h_FADE", "L3_SyncWave_ge4_4h_FADE",
        ]),
    ]

    out_stats = {}
    for title, keys in sections:
        print(f"\n================ {title} ================", flush=True)
        for k in keys:
            s = summarize(pooled.get(k, []))
            out_stats[k] = s
            print(fmt(k, s), flush=True)

    summary = {
        "symbols": SYMBOLS,
        "period": "2022-01-01 to 2026-06-30",
        "fee_tier": "TK10",
        "fee_rt_bps": TK10_BPS,
        "z_clip": Z_CLIP,
        "elapsed_s": round(time.time() - t0, 1),
        "results": out_stats,
    }
    Path("exp_lead3_6coin_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] exp_lead3_6coin finished in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
