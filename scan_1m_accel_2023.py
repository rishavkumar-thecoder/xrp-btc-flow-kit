#!/usr/bin/env python3
"""
Zero-curve-fit 1m Buying/Selling Pressure & Acceleration Scan (2023 XRPUSDT USD-M).
Runs strictly on GitHub Actions (zero local downloads on user PC).
Measures raw causal forward returns (entry at next bar open o[t+1]) at +1m, +3m, +5m, +15m, +30m.
Splits H1 (Jan-Jun 2023) vs H2 (Jul-Dec 2023) to check stability.
"""

import io
import json
import os
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd

SYMBOL = "XRPUSDT"
BASE_URL = "https://data.binance.vision/data/futures/um/monthly/klines"
YEAR = 2023
HORIZONS = [1, 3, 5, 15, 30]


def fetch_month_1m(year: int, month: int) -> pd.DataFrame:
    ym = f"{year}-{month:02d}"
    url = f"{BASE_URL}/{SYMBOL}/1m/{SYMBOL}-1m-{ym}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as f:
            first = f.readline().decode("utf-8", errors="ignore")
            f.seek(0)
            has_hdr = any(c.isalpha() for c in first.split(",")[0])
            df = pd.read_csv(f, header=0 if has_hdr else None)
    df = df.iloc[:, [0, 1, 2, 3, 4, 7, 10]].copy()
    df.columns = ["open_time", "open", "high", "low", "close", "qv", "tbq"]
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce").astype("int64")
    for c in ["open", "high", "low", "close", "qv", "tbq"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna()


def load_2023_1m() -> pd.DataFrame:
    frames = []
    for m in range(1, 13):
        print(f"Downloading 2023-{m:02d} 1m klines...", flush=True)
        frames.append(fetch_month_1m(YEAR, m))
    df = pd.concat(frames, ignore_index=True).drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["half"] = np.where(df["dt"].dt.month <= 6, "H1", "H2")
    print(f"Loaded {len(df):,} 1m bars for 2023 (H1={(df['half']=='H1').sum():,}, H2={(df['half']=='H2').sum():,})", flush=True)
    return df


def compute_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    qv = df["qv"].to_numpy(dtype=np.float64)
    tbq = df["tbq"].to_numpy(dtype=np.float64)
    tsq = np.maximum(0.0, qv - tbq)
    raw_delta = tbq - tsq
    with np.errstate(divide="ignore", invalid="ignore"):
        dlt = np.where(qv > 0, raw_delta / qv, 0.0)

    s_dlt = pd.Series(dlt)
    s_qv = pd.Series(qv)
    s_rd = pd.Series(raw_delta)

    # Rolling baseline volume (60m)
    qv_ma60 = s_qv.rolling(60, min_periods=20).mean().to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        rvol60 = np.where(qv_ma60 > 0, qv / qv_ma60, 1.0)

    # 1. Raw taker delta (velocity)
    df["dlt"] = dlt

    # 2. 1-bar delta jump (instant acceleration)
    df["dlt_accel_1m"] = s_dlt.diff(1).to_numpy(dtype=np.float64)

    # 3. 3m vs 12m delta acceleration
    df["dlt_accel_3v12"] = (s_dlt.rolling(3, min_periods=3).mean() - s_dlt.rolling(12, min_periods=6).mean()).to_numpy(dtype=np.float64)

    # 4. Normalized CVD acceleration (EMA3(delta) - EMA12(delta)) / EMA60(qv)
    ema3_d = s_rd.ewm(span=3, adjust=False).mean()
    ema12_d = s_rd.ewm(span=12, adjust=False).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        df["cvd_accel"] = np.where(qv_ma60 > 0, (ema3_d - ema12_d).to_numpy(dtype=np.float64) / qv_ma60, 0.0)

    # 5. Volume-weighted delta surge (pressure * relative volume)
    df["dlt_x_rvol"] = dlt * np.minimum(rvol60, 20.0)

    # 6. Effort vs Result (signed absorption proxy: strong delta that FAILED to move price)
    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret1_bps = np.where(o > 0, (c / o - 1.0) * 10000.0, 0.0)
    abs_ret1 = pd.Series(np.abs(ret1_bps)).rolling(60, min_periods=20).mean().to_numpy(dtype=np.float64)
    # Positive = strong buying pressure that barely moved price up (potential hidden seller absorption)
    # Negative = strong selling pressure that barely moved price down (potential hidden buyer absorption)
    df["absorption"] = np.where(np.abs(ret1_bps) < 0.5 * abs_ret1, df["dlt_x_rvol"].to_numpy(dtype=np.float64), 0.0)

    # Causal forward returns in bps: enter at next bar open o[t+1], exit at c[t+h]
    s_o = pd.Series(o)
    s_c = pd.Series(c)
    entry = s_o.shift(-1)
    for h in HORIZONS:
        exit_px = s_c.shift(-h)
        with np.errstate(divide="ignore", invalid="ignore"):
            df[f"fwd_{h}m"] = ((exit_px / entry) - 1.0) * 10000.0

    feats = ["dlt", "dlt_accel_1m", "dlt_accel_3v12", "cvd_accel", "dlt_x_rvol", "absorption"]
    return df, feats


def analyze(df: pd.DataFrame, feats: list[str]) -> dict:
    results = {}
    for h in HORIZONS:
        col_y = f"fwd_{h}m"
        print(f"\n=== HORIZON +{h}m (entry=o[t+1], exit=c[t+{h}], bps) ===", flush=True)
        print(
            f"{'FEATURE':15s} | {'IC_H1':>7s} {'IC_H2':>7s} | "
            f"{'TOP5%':>7s} {'BOT5%':>7s} {'SPR5':>7s} | "
            f"{'TOP1%':>7s} {'BOT1%':>7s} {'SPR1':>7s} | {'DIR':>6s}",
            flush=True,
        )
        h_res = {}
        for f in feats:
            sub = df[[f, col_y, "half"]].dropna()
            # Filter non-zero for sparse absorption feature
            if f == "absorption":
                sub = sub[sub[f] != 0.0]
            h1 = sub[sub["half"] == "H1"]
            h2 = sub[sub["half"] == "H2"]

            ic1 = float(h1[f].corr(h1[col_y])) if len(h1) > 100 else 0.0
            ic2 = float(h2[f].corr(h2[col_y])) if len(h2) > 100 else 0.0

            q95, q05 = np.quantile(sub[f], [0.95, 0.05])
            q99, q01 = np.quantile(sub[f], [0.99, 0.01])

            top5 = float(sub.loc[sub[f] >= q95, col_y].mean())
            bot5 = float(sub.loc[sub[f] <= q05, col_y].mean())
            spr5 = top5 - bot5

            top1 = float(sub.loc[sub[f] >= q99, col_y].mean())
            bot1 = float(sub.loc[sub[f] <= q01, col_y].mean())
            spr1 = top1 - bot1

            same_sign = (ic1 > 0 and ic2 > 0) or (ic1 < 0 and ic2 < 0)
            direction = "FOLLOW" if (spr5 > 0 and same_sign) else ("FADE" if (spr5 < 0 and same_sign) else "MIXED")

            print(
                f"{f:15s} | {ic1:+7.4f} {ic2:+7.4f} | "
                f"{top5:+7.2f} {bot5:+7.2f} {spr5:+7.2f} | "
                f"{top1:+7.2f} {bot1:+7.2f} {spr1:+7.2f} | {direction:>6s}",
                flush=True,
            )
            h_res[f] = {
                "n": int(len(sub)),
                "ic_h1": round(ic1, 4),
                "ic_h2": round(ic2, 4),
                "top5_bps": round(top5, 2),
                "bot5_bps": round(bot5, 2),
                "spread5_bps": round(spr5, 2),
                "top1_bps": round(top1, 2),
                "bot1_bps": round(bot1, 2),
                "spread1_bps": round(spr1, 2),
                "direction": direction,
            }
        results[f"{h}m"] = h_res

    # Fee-survival check note
    print("\n=== FEE WALL CHECK (vs MK4=4.0b, MIX=7.0b, TK10=10.0b RT) ===", flush=True)
    for h in HORIZONS:
        hk = f"{h}m"
        for f, st in results[hk].items():
            best_abs = max(abs(st["top1_bps"]), abs(st["bot1_bps"]))
            if best_abs >= 4.0:
                print(
                    f"  +{hk:3s} {f:15s} | top1={st['top1_bps']:+6.2f}b bot1={st['bot1_bps']:+6.2f}b | "
                    f"IC={st['ic_h1']:+.4f}/{st['ic_h2']:+.4f} ({st['direction']}) | "
                    f"beats_MK4={best_abs>4.0} beats_TK10={best_abs>10.0}",
                    flush=True,
                )
    return results


def main():
    out_dir = "results_accel_2023"
    os.makedirs(out_dir, exist_ok=True)
    df = load_2023_1m()
    df, feats = compute_metrics(df)
    res = analyze(df, feats)
    with open(os.path.join(out_dir, "scan_1m_accel_2023.json"), "w", encoding="utf-8") as f:
        json.dump({"year": YEAR, "bars": int(len(df)), "results": res}, f, indent=2)
    print(f"\nDONE. Saved {out_dir}/scan_1m_accel_2023.json", flush=True)


if __name__ == "__main__":
    main()
