#!/usr/bin/env python3
"""
1-Gate vs 2-Gate vs 3-Gate Sequential Imbalance Funnel Test (Full-Year 2023, XRPUSDT Perpetual).
Runs strictly on GitHub Actions (zero local downloads on user PC).
Fee tier: TK10 ONLY (10.0 bps round-trip = 0.05% entry + 0.05% exit).
Zero curve-fitted magic thresholds. Uses 100% pure XRPUSDT perpetual data.
"""

import concurrent.futures
import io
import json
import os
import urllib.error
import urllib.request
import zipfile
from datetime import date, timedelta

import numpy as np
import pandas as pd

SYMBOL = "XRPUSDT"
BASE_URL = "https://data.binance.vision/data/futures/um"
YEAR = 2023

TK10_FEE = 10.0  # bps round-trip ONLY
START_EQ = 100.0
LEV = 5.0
SL_TP_PAIRS = [(40.0, 120.0), (60.0, 180.0), (80.0, 240.0)]


def fetch_zip_csv(url: str, timeout: int = 30) -> pd.DataFrame | None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        print(f"WARN HTTP {e.code} {url}", flush=True)
        return None
    except Exception as e:
        print(f"WARN {type(e).__name__} {url}: {e}", flush=True)
        return None

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as f:
            first = f.readline().decode("utf-8", errors="ignore")
            f.seek(0)
            has_hdr = any(c.isalpha() for c in first.split(",")[0])
            return pd.read_csv(f, header=0 if has_hdr else None)


def load_2023_1m() -> pd.DataFrame:
    frames = []
    for m in range(1, 13):
        ym = f"{YEAR}-{m:02d}"
        url = f"{BASE_URL}/monthly/klines/{SYMBOL}/1m/{SYMBOL}-1m-{ym}.zip"
        print(f"Downloading {ym} 1m klines...", flush=True)
        df = fetch_zip_csv(url, timeout=45)
        if df is None or df.empty:
            raise RuntimeError(f"Missing 1m klines for {ym}")
        df = df.iloc[:, [0, 1, 2, 3, 4, 7, 10]].copy()
        df.columns = ["open_time", "open", "high", "low", "close", "qv", "tbq"]
        df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce").astype("int64")
        for c in ["open", "high", "low", "close", "qv", "tbq"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        frames.append(df.dropna())
    out = pd.concat(frames, ignore_index=True).drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    return out


def _fetch_one_metrics(d: date) -> pd.DataFrame | None:
    ds = d.isoformat()
    url = f"{BASE_URL}/daily/metrics/{SYMBOL}/{SYMBOL}-metrics-{ds}.zip"
    df = fetch_zip_csv(url, timeout=20)
    if df is None or df.empty:
        return None
    cols = [str(c).lower().strip() for c in df.columns]
    df.columns = cols
    if "create_time" not in df.columns or "sum_open_interest" not in df.columns:
        return None
    ts = pd.to_datetime(df["create_time"], utc=True, errors="coerce")
    # Verified fix: shift Binance metrics.create_time back -5 min (end-stamped vs klines start-stamped)
    ts = ts - pd.Timedelta(minutes=5)
    oi = pd.to_numeric(df["sum_open_interest"], errors="coerce")
    sub = pd.DataFrame({"open_time": (ts.astype("int64") // 1_000_000), "oi": oi}).dropna()
    sub["open_time"] = sub["open_time"].astype("int64")
    return sub


def load_2023_oi(max_workers: int = 12) -> pd.DataFrame:
    print("Downloading 2023 daily metrics (Open Interest, -5m causal shift)...", flush=True)
    days = []
    cur = date(YEAR, 1, 1)
    end = date(YEAR, 12, 31)
    while cur <= end:
        days.append(cur)
        cur += timedelta(days=1)

    frames = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_fetch_one_metrics, days):
            if res is not None and not res.empty:
                frames.append(res)
    if not frames:
        raise RuntimeError("No metrics/OI data downloaded for 2023")
    out = pd.concat(frames, ignore_index=True).drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    print(f"Loaded {len(out):,} 5m OI records for 2023", flush=True)
    return out


def build_signals(df: pd.DataFrame, oi: pd.DataFrame) -> dict[str, np.ndarray]:
    # Causal merge_asof of 5m OI onto 1m bars
    df = pd.merge_asof(
        df.sort_values("open_time"),
        oi.sort_values("open_time"),
        on="open_time",
        direction="backward",
    )
    df["doi_15m"] = df["oi"] - df["oi"].shift(15)

    qv = df["qv"]
    tbq = df["tbq"]
    tsq = (qv - tbq).clip(lower=0.0)

    sum_b15 = tbq.rolling(15, min_periods=15).sum()
    sum_s15 = tsq.rolling(15, min_periods=15).sum()
    sum_t15 = qv.rolling(15, min_periods=15).sum()
    imb_15m = np.where(sum_t15 > 0, (sum_b15 - sum_s15) / sum_t15, 0.0)

    sum_b3 = tbq.rolling(3, min_periods=3).sum()
    sum_s3 = tsq.rolling(3, min_periods=3).sum()
    sum_t3 = qv.rolling(3, min_periods=3).sum()
    imb_3m = np.where(sum_t3 > 0, (sum_b3 - sum_s3) / sum_t3, 0.0)

    # Rolling 6h average 15m quote volume (360 bars)
    avg_vol_15m = sum_t15.rolling(360, min_periods=60).mean().to_numpy(dtype=np.float64)
    vol_15m = sum_t15.to_numpy(dtype=np.float64)

    # Gate 2: Result (15m price change + close in winning half of 15m range)
    c = df["close"]
    ret_15m = (c / c.shift(15) - 1.0).to_numpy(dtype=np.float64)
    hi_15m = df["high"].rolling(15, min_periods=15).max().to_numpy(dtype=np.float64)
    lo_15m = df["low"].rolling(15, min_periods=15).min().to_numpy(dtype=np.float64)
    mid_15m = 0.5 * (hi_15m + lo_15m)
    close_arr = c.to_numpy(dtype=np.float64)
    doi_arr = df["doi_15m"].to_numpy(dtype=np.float64)

    # G0: flat 15m imbalance baseline
    s_g0 = np.where(imb_15m > 0, 1, np.where(imb_15m < 0, -1, 0)).astype(np.int8)

    # G1: Effort (vol_15m > avg_vol_6h AND fresh 3m flow matches 15m flow)
    g1_ok = np.isfinite(avg_vol_15m) & (vol_15m > avg_vol_15m) & (np.sign(imb_3m) == np.sign(imb_15m)) & (s_g0 != 0)
    s_g1 = np.where(g1_ok, s_g0, 0).astype(np.int8)

    # G2: Effort + Result (price moves in flow direction AND closes in winning half of 15m range)
    res_long = (s_g1 == 1) & (ret_15m > 0) & (close_arr > mid_15m)
    res_short = (s_g1 == -1) & (ret_15m < 0) & (close_arr < mid_15m)
    s_g2 = np.where(res_long, 1, np.where(res_short, -1, 0)).astype(np.int8)

    # G3: Effort + Result + Commitment (fresh positions opening: ΔOI_15m > 0)
    g3_ok = np.isfinite(doi_arr) & (doi_arr > 0) & (s_g2 != 0)
    s_g3 = np.where(g3_ok, s_g2, 0).astype(np.int8)

    print(
        f"Signal bars active: G0={int((s_g0!=0).sum()):,} | G1={int((s_g1!=0).sum()):,} | "
        f"G2={int((s_g2!=0).sum()):,} | G3={int((s_g3!=0).sum()):,}",
        flush=True,
    )
    oi_cov = float(df["oi"].notna().mean() * 100.0)
    print(f"OI coverage across 2023 1m bars: {oi_cov:.1f}%", flush=True)

    return {"G0_FLAT": s_g0, "G1_EFFORT": s_g1, "G2_EFF_RES": s_g2, "G3_ALL_OI": s_g3}


def backtest(df: pd.DataFrame, sig: np.ndarray, sl_bps: float, tp_bps: float) -> dict:
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    months = df["month"].to_numpy()
    halves = df["half"].to_numpy()
    n = len(df)

    net_tk = []
    sides = []
    m_list = []
    h_list = []
    tp_hits = 0
    sl_hits = 0
    ties = 0

    t = 0
    while t < n - 1:
        side = int(sig[t])
        if side == 0:
            t += 1
            continue

        entry_idx = t + 1
        ep = o[entry_idx]
        if side == 1:
            sl_px = ep * (1.0 - sl_bps / 10000.0)
            tp_px = ep * (1.0 + tp_bps / 10000.0)
        else:
            sl_px = ep * (1.0 + sl_bps / 10000.0)
            tp_px = ep * (1.0 - tp_bps / 10000.0)

        xp = c[n - 1]
        exit_idx = n - 1
        hit = 0
        for k in range(entry_idx, n):
            if side == 1:
                isl = l[k] <= sl_px
                itp = h[k] >= tp_px
            else:
                isl = h[k] >= sl_px
                itp = l[k] <= tp_px
            if isl and itp:
                ties += 1
                sl_hits += 1
                xp = sl_px
                exit_idx = k
                hit = -1
                break
            elif isl:
                sl_hits += 1
                xp = sl_px
                exit_idx = k
                hit = -1
                break
            elif itp:
                tp_hits += 1
                xp = tp_px
                exit_idx = k
                hit = 1
                break

        gross = side * (xp / ep - 1.0) * 10000.0
        net_tk.append(gross - TK10_FEE)
        sides.append(side)
        m_list.append(months[entry_idx])
        h_list.append(halves[entry_idx])
        t = exit_idx + 1

    arr = np.array(net_tk, dtype=np.float64)
    n_tr = len(arr)
    if n_tr == 0:
        return {"n": 0}

    closed = tp_hits + sl_hits
    wr = tp_hits / closed * 100.0 if closed > 0 else 0.0
    be_tk10 = (sl_bps + TK10_FEE) / (tp_bps + sl_bps) * 100.0
    tot = float(arr.sum())
    ex_bt = float(tot - arr.max()) if n_tr > 1 else 0.0

    # H1 vs H2 bps
    ha = np.array(h_list)
    h1_tot = float(arr[ha == "H1"].sum())
    h2_tot = float(arr[ha == "H2"].sum())

    # Green months
    tmp = pd.DataFrame({"m": m_list, "tk": arr})
    mo_sum = tmp.groupby("m")["tk"].sum()
    green_mo = int((mo_sum > 0).sum())
    tot_mo = int(len(mo_sum))

    # Equity at 5x leverage
    eq = START_EQ
    peak = START_EQ
    max_dd = 0.0
    for b in arr:
        eq = max(0.0, eq * (1.0 + (b / 10000.0) * LEV))
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0 if peak > 0 else 100.0
        if dd > max_dd:
            max_dd = dd
        if eq <= 0.0:
            max_dd = 100.0
            break

    return {
        "n": n_tr,
        "longs": int(sum(1 for s in sides if s == 1)),
        "shorts": int(sum(1 for s in sides if s == -1)),
        "tp": tp_hits,
        "sl": sl_hits,
        "ties": ties,
        "wr_pct": round(wr, 1),
        "be_tk10_pct": round(be_tk10, 1),
        "tk10_avg_bps": round(float(arr.mean()), 2),
        "tk10_tot_bps": round(tot, 1),
        "ex_bt_bps": round(ex_bt, 1),
        "h1_bps": round(h1_tot, 1),
        "h2_bps": round(h2_tot, 1),
        "green_mo": f"{green_mo}/{tot_mo}",
        "eq5x": round(eq, 2),
        "dd5x_pct": round(max_dd, 1),
    }


def main():
    out_dir = "results_3gate_2023"
    os.makedirs(out_dir, exist_ok=True)

    df = load_2023_1m()
    df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["month"] = df["dt"].dt.strftime("%Y-%m")
    df["half"] = np.where(df["dt"].dt.month <= 6, "H1", "H2")
    oi = load_2023_oi()
    signals = build_signals(df, oi)

    all_out = {}
    for sl_b, tp_b in SL_TP_PAIRS:
        key = f"{int(sl_b)}b/{int(tp_b)}b"
        print(f"\n=== 2023 XRP PERP | 3:1 ({key}) | TK10 ONLY (10 bps RT) | $100 @ 5x ===", flush=True)
        print(
            f"{'FUNNEL':11s} | {'n':>5s} {'L/S':>9s} {'TIE':>4s} | {'WR%':>5s} {'BE%':>5s} | "
            f"{'AVG/TR':>7s} {'TOT_BPS':>9s} {'EX_BT':>9s} | {'H1':>8s} {'H2':>8s} | {'GRN':>5s} | {'$100@5x (DD)':>17s}",
            flush=True,
        )
        pair_res = {}
        for fname, sig in signals.items():
            r = backtest(df, sig, sl_b, tp_b)
            pair_res[fname] = r
            if r["n"] == 0:
                print(f"{fname:11s} | n=0", flush=True)
                continue
            print(
                f"{fname:11s} | {r['n']:5d} {r['longs']:4d}/{r['shorts']:<4d} {r['ties']:4d} | "
                f"{r['wr_pct']:5.1f} {r['be_tk10_pct']:5.1f} | "
                f"{r['tk10_avg_bps']:+7.2f} {r['tk10_tot_bps']:+9.1f} {r['ex_bt_bps']:+9.1f} | "
                f"{r['h1_bps']:+8.1f} {r['h2_bps']:+8.1f} | {r['green_mo']:>5s} | "
                f"${r['eq5x']:7.2f} ({r['dd5x_pct']:5.1f}%)",
                flush=True,
            )
        all_out[key] = pair_res

    with open(os.path.join(out_dir, "summary_3gate_2023.json"), "w", encoding="utf-8") as f:
        json.dump({"year": YEAR, "fee": "TK10", "results": all_out}, f, indent=2)
    print(f"\nDONE. Saved {out_dir}/summary_3gate_2023.json", flush=True)


if __name__ == "__main__":
    main()
