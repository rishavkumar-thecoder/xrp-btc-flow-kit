#!/usr/bin/env python3
"""ALL-IN-ONE TEST: 4 Derived Quantum/Physics Formulas on 4.5-Year (2022-2026) 6-Coin Panel.

Tests BOTH short-timeframe (15m / 1h) AND hours-scale (4h / 24h) horizons strictly at
TK10 (10.0 bps round-trip taker fee), with BOTH trade-level AND date-clustered daily
portfolio t_day & net Sharpe (fixing 6-coin correlation inflation).

Formulas tested:
  1. Multi-Coin Entanglement / Breadth Density Matrix (H9):
       Isolated (1-2/6 coins) vs Moderate (3/6) vs Synchronized Wave (>=4/6 & >=5/6)
       plus matrix purity check lambda_max(rho_t) across the 6-coin OI-flow vector.
  2. Complex Imbalance-OI Phasor (z = imb_z + i * dOI_z = |z| * exp(i * phi)):
       All 4 phase quadrants (Q1 fresh longs, Q2 fresh shorts, Q3 long liq, Q4 short cover)
       at high conviction |z| >= 2.0, PLUS phase rotation (Q4->Q1 & Q3->Q2).
  3. Kramers Escape Rate (Burst Temperature T_eff x H3 Volume Potential Well asym):
       HIGH escape (hot burst + thin air-pocket) vs LOW escape (cold flow + wall ahead).
  4. Heisenberg Compression Trap (Coiled-Spring OI Squeeze):
       Low 24h vol ratio (<=0.70) + rising 24h OI (>=+2%) breaking out (|ret_1h|>=60b)
       vs un-coiled / falling-OI breakout control.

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
MONTHS = (
    [f"{y}-{m:02d}" for y in (2022, 2023, 2024, 2025) for m in range(1, 13)]
    + [f"2026-{m:02d}" for m in range(1, 7)]
)


def fetch_zip_csv(url: str, timeout: int = 60) -> pd.DataFrame | None:
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/q4f"})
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

    # Returns (bps)
    df["ret_5m"] = np.log(df["close"] / df["close"].shift(1)) * 1e4
    df["ret_1h"] = np.log(df["close"] / df["close"].shift(12)) * 1e4
    df["ret_4h"] = np.log(df["close"] / df["close"].shift(48)) * 1e4
    df["entry_open"] = df["open"].shift(-1)

    # OI changes (%)
    df["oi_chg_4h"] = df["sum_open_interest"].pct_change(48) * 100.0
    df["oi_chg_24h"] = df["sum_open_interest"].pct_change(288) * 100.0

    # Taker flow imbalance (4h)
    qv = df["quote_volume"].clip(lower=1e-9)
    bqv = df["taker_buy_quote_volume"].clip(lower=0.0)
    sqv = (qv - bqv).clip(lower=0.0)
    b4 = bqv.rolling(48, min_periods=48).sum()
    s4 = sqv.rolling(48, min_periods=48).sum()
    df["imb_4h"] = (b4 - s4) / (b4 + s4).clip(lower=1e-9)

    # Causal 30d z-scores for complex phasor z = imb_z + i * dOI_z
    W30 = 8640
    im = df["imb_4h"].rolling(W30, min_periods=1000).mean()
    isd = df["imb_4h"].rolling(W30, min_periods=1000).std().clip(lower=1e-6)
    df["imb_z"] = (df["imb_4h"] - im) / isd

    om = df["oi_chg_4h"].rolling(W30, min_periods=1000).mean()
    osd = df["oi_chg_4h"].rolling(W30, min_periods=1000).std().clip(lower=1e-6)
    df["oi_z"] = (df["oi_chg_4h"] - om) / osd

    # Burstiness temperature T_eff (1h quote vol / 30d median)
    qv1h = qv.rolling(12, min_periods=12).sum()
    qv1h_med = qv1h.rolling(W30, min_periods=1000).median().clip(lower=1.0)
    df["t_eff"] = (qv1h / qv1h_med).clip(0.1, 20.0)

    # Volatility compression ratio (24h std / 7d std)
    sig_24h = df["ret_5m"].rolling(288, min_periods=144).std()
    sig_7d = df["ret_5m"].rolling(288 * 7, min_periods=288 * 2).std().clip(lower=1e-6)
    df["vol_ratio"] = sig_24h / sig_7d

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


def summarize(trades: list[tuple[int, str, float]]) -> dict:
    if not trades:
        return {"n": 0, "days": 0, "g": 0.0, "net": 0.0, "t_naive": 0.0, "day_g": 0.0, "day_net": 0.0, "t_day": 0.0, "sh": 0.0, "y": {}}
    arr = np.array([g for _, _, g in trades], dtype=np.float64)
    g = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t_naive = float(g / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0
    by_day = defaultdict(list)
    by_yr = defaultdict(list)
    for y, d, x in trades:
        by_day[d].append(x)
        by_yr[y].append(x)
    darr = np.array([np.mean(v) for v in by_day.values()], dtype=np.float64)
    dg = float(darr.mean())
    dsd = float(darr.std(ddof=1)) if len(darr) > 1 else 0.0
    t_day = float(dg / (dsd / math.sqrt(len(darr)))) if dsd > 0 else 0.0
    net_d = darr - TK10_BPS
    sh = float((net_d.mean() / net_d.std(ddof=1)) * math.sqrt(len(darr) / 4.5)) if dsd > 0 else 0.0
    ys = {str(y): round(float(np.mean(by_yr[y])), 1) if by_yr[y] else 0.0 for y in (2022, 2023, 2024, 2025, 2026)}
    return {
        "n": int(len(arr)), "days": int(len(darr)),
        "g": round(g, 1), "net": round(g - TK10_BPS, 1), "t_naive": round(t_naive, 2),
        "day_g": round(dg, 1), "day_net": round(dg - TK10_BPS, 1), "t_day": round(t_day, 2), "sh": round(sh, 2),
        "y": ys,
    }


def fmt(label: str, s: dict) -> str:
    ys = s["y"]
    return (
        f"  {label:<32} | n={s['n']:5d} d={s['days']:4d} | "
        f"g={s['g']:+6.1f}b net={s['net']:+6.1f}b t={s['t_naive']:+5.2f} | "
        f"DAY g={s['day_g']:+6.1f}b net={s['day_net']:+6.1f}b t_day={s['t_day']:+5.2f} Sh={s['sh']:+5.2f} | "
        f"22:{ys.get('2022',0):+5.1f} 23:{ys.get('2023',0):+5.1f} 24:{ys.get('2024',0):+5.1f} 25:{ys.get('2025',0):+5.1f} 26:{ys.get('2026',0):+5.1f}"
    )


def main() -> None:
    t0 = time.time()
    dfs = {sym: load_symbol(sym) for sym in SYMBOLS}

    # Build aligned cross-coin matrix on common integer open_time (ms) for Formula 1 (Density-Matrix Breadth)
    common_ms = set(dfs[SYMBOLS[0]]["open_time"].astype(np.int64).tolist())
    for sym in SYMBOLS[1:]:
        common_ms &= set(dfs[sym]["open_time"].astype(np.int64).tolist())
    print(f"[ALIGN] common_ms={len(common_ms):,} bars across {len(SYMBOLS)} coins", flush=True)
    aligned = {}
    for sym in SYMBOLS:
        sub = dfs[sym][dfs[sym]["open_time"].astype(np.int64).isin(common_ms)].sort_values("open_time").reset_index(drop=True)
        aligned[sym] = sub

    # Formula 1: compute per-bar breadth (how many of 6 coins have OI_chg_4h >= 1.0% & same direction |r4h|>=100b)
    n_len = len(aligned[SYMBOLS[0]])
    long_cnt = np.zeros(n_len, dtype=np.int8)
    short_cnt = np.zeros(n_len, dtype=np.int8)
    s_mat = np.zeros((n_len, len(SYMBOLS)), dtype=np.float64)
    for j, sym in enumerate(SYMBOLS):
        d = aligned[sym]
        oi = d["oi_chg_4h"].values
        r4 = d["ret_4h"].values
        long_cnt += ((oi >= 1.0) & (r4 >= 100.0)).astype(np.int8)
        short_cnt += ((oi >= 1.0) & (r4 <= -100.0)).astype(np.int8)
        s_mat[:, j] = np.nan_to_num(d["oi_z"].values * np.sign(np.nan_to_num(r4, nan=0.0)), nan=0.0)
    # Coherent purity proxy: (sum s_j)^2 / (6 * sum s_j^2) in [0, 1] (1 = all coins perfectly aligned)
    num = (s_mat.sum(axis=1)) ** 2
    den = (6.0 * (s_mat ** 2).sum(axis=1)) + 1e-9
    coherence = num / den

    pooled = defaultdict(list)

    for sym in SYMBOLS:
        df = aligned[sym]
        r4 = df["ret_4h"].values
        r1 = df["ret_1h"].values
        oi4 = df["oi_chg_4h"].values
        oi24 = df["oi_chg_24h"].values
        iz = df["imb_z"].values
        oz = df["oi_z"].values
        te = df["t_eff"].values
        vr = df["vol_ratio"].values
        cl = df["close"].values
        qv = df["quote_volume"].values

        # ---- F1: Density-Matrix Breadth (H9) ----
        own_l = (oi4 >= 1.0) & (r4 >= 100.0)
        own_s = (oi4 >= 1.0) & (r4 <= -100.0)
        for name, mask_l, mask_s in [
            ("F1_Isolated_1to2", own_l & (long_cnt <= 2), own_s & (short_cnt <= 2)),
            ("F1_Moderate_3", own_l & (long_cnt == 3), own_s & (short_cnt == 3)),
            ("F1_SyncWave_ge4", own_l & (long_cnt >= 4), own_s & (short_cnt >= 4)),
            ("F1_SyncWave_ge5", own_l & (long_cnt >= 5), own_s & (short_cnt >= 5)),
            ("F1_Purity_ge060", own_l & (coherence >= 0.60), own_s & (coherence >= 0.60)),
        ]:
            sig = np.where(mask_l, 1, np.where(mask_s, -1, 0)).astype(np.int8)
            for hb, hn in [(12, "1h"), (48, "4h"), (288, "24h")]:
                pooled[f"{name}_{hn}"].extend(eval_nonoverlap(sig, df, hb))

        # ---- F2: Complex Imbalance-OI Phasor (z = imb_z + i * oi_z) ----
        mag = np.sqrt(np.nan_to_num(iz, nan=0.0) ** 2 + np.nan_to_num(oz, nan=0.0) ** 2)
        strong = mag >= 2.0
        # Quadrants: directional bet follows imb sign for Q1/Q2 (real positioning) and fades or follows Q3/Q4
        q1 = strong & (iz > 0) & (oz > 0)  # Fresh longs opening -> LONG
        q2 = strong & (iz < 0) & (oz > 0)  # Fresh shorts opening -> SHORT
        q3 = strong & (iz < 0) & (oz < 0)  # Long liquidation -> test CONT (-1)
        q4 = strong & (iz > 0) & (oz < 0)  # Short covering -> test CONT (+1)
        # Phase rotation: Q4 (short cover) 1h ago -> Q1 (fresh longs) now
        q4_prev = pd.Series((iz > 0) & (oz < 0)).shift(12).fillna(False).values
        q3_prev = pd.Series((iz < 0) & (oz < 0)).shift(12).fillna(False).values
        rot_l = q1 & q4_prev
        rot_s = q2 & q3_prev

        for name, sig_arr in [
            ("F2_Q1_FreshLong", np.where(q1, 1, 0)),
            ("F2_Q2_FreshShort", np.where(q2, -1, 0)),
            ("F2_Q12_FreshBoth", np.where(q1, 1, np.where(q2, -1, 0))),
            ("F2_Q3_LongLiq_CONT", np.where(q3, -1, 0)),
            ("F2_Q4_ShortCov_CONT", np.where(q4, 1, 0)),
            ("F2_PhaseRot_Q4toQ1_Q3toQ2", np.where(rot_l, 1, np.where(rot_s, -1, 0))),
        ]:
            sig = np.nan_to_num(sig_arr, nan=0.0).astype(np.int8)
            for hb, hn in [(3, "15m"), (12, "1h"), (48, "4h"), (288, "24h")]:
                pooled[f"{name}_{hn}"].extend(eval_nonoverlap(sig, df, hb))

        # ---- F3: Kramers Escape Rate (Burst T_eff x H3 Potential Well) on OI10_r100 ----
        base_sig = np.where(own_l, 1, np.where(own_s, -1, 0)).astype(np.int8)
        for hb, hn in [(12, "1h"), (48, "4h"), (288, "24h")]:
            ep = df["entry_open"].values
            yr = df["year"].values
            ds = df["day_str"].values
            next_ok = 0
            for i in range(len(base_sig) - hb - 2):
                if i < next_ok:
                    continue
                d = int(base_sig[i])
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
                if k_esc >= 1.2:
                    pooled[f"F3_Kramers_HIGH_{hn}"].append(tup)
                elif k_esc <= 0.0:
                    pooled[f"F3_Kramers_LOW_{hn}"].append(tup)
                next_ok = i + hb + 1

        # ---- F4: Heisenberg Compression Trap (Coiled-Spring OI Squeeze) ----
        sqz = (vr <= 0.70) & (oi24 >= 2.0) & (np.abs(r1) >= 60.0)
        ctrl = ((vr >= 1.10) | (oi24 <= 0.0)) & (np.abs(r1) >= 60.0)
        sig_sqz = np.nan_to_num(np.where(sqz, np.sign(r1), 0), nan=0.0).astype(np.int8)
        sig_ctrl = np.nan_to_num(np.where(ctrl, np.sign(r1), 0), nan=0.0).astype(np.int8)
        for hb, hn in [(12, "1h"), (48, "4h"), (288, "24h")]:
            pooled[f"F4_Squeeze_OI_{hn}"].extend(eval_nonoverlap(sig_sqz, df, hb))
            pooled[f"F4_CTRL_Uncoiled_{hn}"].extend(eval_nonoverlap(sig_ctrl, df, hb))

    out_stats = {}
    sections = [
        ("FORMULA 1: DENSITY-MATRIX BREADTH / COHERENCE (H9)", [
            "F1_Isolated_1to2_4h", "F1_Moderate_3_4h", "F1_SyncWave_ge4_4h", "F1_SyncWave_ge5_4h", "F1_Purity_ge060_4h",
            "F1_Isolated_1to2_24h", "F1_Moderate_3_24h", "F1_SyncWave_ge4_24h", "F1_SyncWave_ge5_24h", "F1_Purity_ge060_24h",
            "F1_SyncWave_ge4_1h", "F1_Purity_ge060_1h",
        ]),
        ("FORMULA 2: COMPLEX IMBALANCE-OI PHASOR (z = imb_z + i*oi_z, |z|>=2)", [
            "F2_Q12_FreshBoth_15m", "F2_Q12_FreshBoth_1h", "F2_Q12_FreshBoth_4h", "F2_Q12_FreshBoth_24h",
            "F2_Q1_FreshLong_4h", "F2_Q2_FreshShort_4h", "F2_Q1_FreshLong_24h", "F2_Q2_FreshShort_24h",
            "F2_Q3_LongLiq_CONT_4h", "F2_Q4_ShortCov_CONT_4h", "F2_Q3_LongLiq_CONT_24h", "F2_Q4_ShortCov_CONT_24h",
            "F2_PhaseRot_Q4toQ1_Q3toQ2_4h", "F2_PhaseRot_Q4toQ1_Q3toQ2_24h",
        ]),
        ("FORMULA 3: KRAMERS ESCAPE RATE (Burst Temp x H3 Potential Well)", [
            "F3_Kramers_HIGH_1h", "F3_Kramers_LOW_1h",
            "F3_Kramers_HIGH_4h", "F3_Kramers_LOW_4h",
            "F3_Kramers_HIGH_24h", "F3_Kramers_LOW_24h",
        ]),
        ("FORMULA 4: HEISENBERG COILED-SPRING OI SQUEEZE (vol<=0.7, OI24>=2%, |r1h|>=60b)", [
            "F4_Squeeze_OI_1h", "F4_CTRL_Uncoiled_1h",
            "F4_Squeeze_OI_4h", "F4_CTRL_Uncoiled_4h",
            "F4_Squeeze_OI_24h", "F4_CTRL_Uncoiled_24h",
        ]),
    ]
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
        "elapsed_s": round(time.time() - t0, 1),
        "results": out_stats,
    }
    Path("exp_quantum_4formulas_6coin_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] exp_quantum_4formulas_6coin finished in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
