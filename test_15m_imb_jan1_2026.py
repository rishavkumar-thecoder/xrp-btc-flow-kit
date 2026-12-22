#!/usr/bin/env python3
"""
1-day test on 2026-01-01 (XRPUSDT USD-M, 1m klines, GitHub Actions only).
Signal: rolling 15-minute taker buy/sell imbalance (strictly causal).
  imb_15m = (sum(taker_buy_quote, 15m) - sum(taker_sell_quote, 15m)) / sum(quote_vol, 15m)
  Rule (zero fitted threshold): if imb_15m > 0 -> LONG, if imb_15m < 0 -> SHORT.
Execution: enter next bar open o[t+1], non-overlapping sequential, 3:1 TP:SL, SL-first tie-break.
Leverage: 50x full margin on $100 starting balance (capped at $0 liquidation).
Fees: TK10 (10 bps RT = 0.05%/side) and MIX (4 bps limit TP / 7 bps taker SL).
"""

import io
import json
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

SYMBOL = "XRPUSDT"
BASE_URL = "https://data.binance.vision/data/futures/um/daily/klines"
PREV_DAY = "2025-12-31"  # warmup for 15m rolling window at 00:00 UTC on 2026-01-01
TEST_DAY = "2026-01-01"

START_EQ = 100.0
LEVERAGE = 50.0
TK10_RT = 10.0   # 0.05% entry + 0.05% exit = 10 bps
MK4_RT = 4.0     # 0.02% entry + 0.02% exit = 4 bps
MIX_SL_RT = 7.0  # 0.02% entry + 0.05% taker SL = 7 bps
SL_TP_PAIRS = [(10.0, 30.0), (20.0, 60.0), (40.0, 120.0), (60.0, 180.0)]


def fetch_daily_1m(day_str: str) -> pd.DataFrame:
    url = f"{BASE_URL}/{SYMBOL}/1m/{SYMBOL}-1m-{day_str}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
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


def run_one_config(df: pd.DataFrame, sl_bps: float, tp_bps: float) -> dict:
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    imb = df["imb_15m"].to_numpy(dtype=np.float64)
    dts = df["dt"].astype(str).to_numpy()
    n = len(df)

    trades = []
    ties = 0
    t = 0
    while t < n - 1:
        val = imb[t]
        if not np.isfinite(val) or val == 0.0:
            t += 1
            continue

        side = 1 if val > 0 else -1
        entry_idx = t + 1
        ep = o[entry_idx]

        if side == 1:
            sl_px = ep * (1.0 - sl_bps / 10000.0)
            tp_px = ep * (1.0 + tp_bps / 10000.0)
        else:
            sl_px = ep * (1.0 + sl_bps / 10000.0)
            tp_px = ep * (1.0 - tp_bps / 10000.0)

        outcome = "EOD"
        xp = c[n - 1]
        exit_idx = n - 1

        for k in range(entry_idx, n):
            if side == 1:
                hit_sl = l[k] <= sl_px
                hit_tp = h[k] >= tp_px
            else:
                hit_sl = h[k] >= sl_px
                hit_tp = l[k] <= tp_px

            if hit_sl and hit_tp:
                ties += 1
                outcome = "SL_TIE"
                xp = sl_px
                exit_idx = k
                break
            elif hit_sl:
                outcome = "SL"
                xp = sl_px
                exit_idx = k
                break
            elif hit_tp:
                outcome = "TP"
                xp = tp_px
                exit_idx = k
                break

        gross_bps = side * (xp / ep - 1.0) * 10000.0
        tk10_net = gross_bps - TK10_RT
        mix_fee = MK4_RT if outcome == "TP" else MIX_SL_RT
        mix_net = gross_bps - mix_fee

        trades.append({
            "entry_time": dts[entry_idx],
            "exit_time": dts[exit_idx],
            "side": "LONG" if side == 1 else "SHORT",
            "imb_15m": round(float(val), 4),
            "entry_px": round(float(ep), 5),
            "exit_px": round(float(xp), 5),
            "outcome": outcome,
            "gross_bps": round(float(gross_bps), 2),
            "net_tk10_bps": round(float(tk10_net), 2),
            "net_mix_bps": round(float(mix_net), 2),
        })

        # Strictly non-overlapping: next trade can only trigger after exit bar finishes
        t = exit_idx + 1

    # Compute equity curves at 50x leverage
    def sim_eq(bps_list):
        eq = START_EQ
        peak = START_EQ
        max_dd = 0.0
        blown_at = None
        for idx, b in enumerate(bps_list, 1):
            eq = max(0.0, eq * (1.0 + (b / 10000.0) * LEVERAGE))
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak * 100.0 if peak > 0 else 100.0
            if dd > max_dd:
                max_dd = dd
            if eq <= 0.0 and blown_at is None:
                blown_at = idx
                max_dd = 100.0
                break
        return round(eq, 2), round(max_dd, 1), blown_at

    tp_cnt = sum(1 for x in trades if x["outcome"] == "TP")
    sl_cnt = sum(1 for x in trades if x["outcome"] in ("SL", "SL_TIE"))
    eod_cnt = sum(1 for x in trades if x["outcome"] == "EOD")
    long_cnt = sum(1 for x in trades if x["side"] == "LONG")
    short_cnt = sum(1 for x in trades if x["side"] == "SHORT")
    closed = tp_cnt + sl_cnt
    wr = (tp_cnt / closed * 100.0) if closed > 0 else 0.0

    # Exact theoretical break-even WR for 3:1 TP:SL after RT fees
    be_tk10 = (sl_bps + TK10_RT) / (tp_bps + sl_bps) * 100.0
    be_mix = (sl_bps + MIX_SL_RT) / ((tp_bps - MK4_RT) + (sl_bps + MIX_SL_RT)) * 100.0

    eq_tk10, dd_tk10, blow_tk10 = sim_eq([x["net_tk10_bps"] for x in trades])
    eq_mix, dd_mix, blow_mix = sim_eq([x["net_mix_bps"] for x in trades])

    return {
        "sl_bps": sl_bps,
        "tp_bps": tp_bps,
        "n_trades": len(trades),
        "longs": long_cnt,
        "shorts": short_cnt,
        "tp_hits": tp_cnt,
        "sl_hits": sl_cnt,
        "eod_closes": eod_cnt,
        "same_bar_ties": ties,
        "wr_pct": round(wr, 1),
        "be_wr_tk10_pct": round(be_tk10, 1),
        "be_wr_mix_pct": round(be_mix, 1),
        "gross_total_bps": round(sum(x["gross_bps"] for x in trades), 2),
        "tk10_total_bps": round(sum(x["net_tk10_bps"] for x in trades), 2),
        "mix_total_bps": round(sum(x["net_mix_bps"] for x in trades), 2),
        "eq50_tk10": eq_tk10,
        "dd50_tk10_pct": dd_tk10,
        "blown_at_tk10": blow_tk10,
        "eq50_mix": eq_mix,
        "dd50_mix_pct": dd_mix,
        "blown_at_mix": blow_mix,
        "sample_trades": trades[:10],
    }


def main():
    out_dir = "results_15m_imb_20260101"
    os.makedirs(out_dir, exist_ok=True)

    print(f"Downloading {PREV_DAY} (warmup) and {TEST_DAY} 1m klines for {SYMBOL}...", flush=True)
    prev = fetch_daily_1m(PREV_DAY)
    cur = fetch_daily_1m(TEST_DAY)
    full = pd.concat([prev, cur], ignore_index=True).drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)

    full["tsq"] = (full["qv"] - full["tbq"]).clip(lower=0.0)
    sum_b = full["tbq"].rolling(15, min_periods=15).sum()
    sum_s = full["tsq"].rolling(15, min_periods=15).sum()
    sum_t = full["qv"].rolling(15, min_periods=15).sum()
    full["imb_15m"] = np.where(sum_t > 0, (sum_b - sum_s) / sum_t, 0.0)
    full["dt"] = pd.to_datetime(full["open_time"], unit="ms", utc=True)

    day_df = full[full["dt"].dt.strftime("%Y-%m-%d") == TEST_DAY].reset_index(drop=True)
    day_ret = (day_df["close"].iloc[-1] / day_df["open"].iloc[0] - 1.0) * 10000.0
    print(f"Loaded {len(day_df)} bars for {TEST_DAY} | Day O->C: {day_df['open'].iloc[0]:.5f} -> {day_df['close'].iloc[-1]:.5f} ({day_ret:+.1f} bps)", flush=True)
    print(f"Day High: {day_df['high'].max():.5f} | Day Low: {day_df['low'].min():.5f} | Range: {(day_df['high'].max()/day_df['low'].min()-1)*10000:.1f} bps", flush=True)
    print(f"15m Imbalance stats: min={day_df['imb_15m'].min():+.4f} median={day_df['imb_15m'].median():+.4f} max={day_df['imb_15m'].max():+.4f} | >0: {(day_df['imb_15m']>0).sum()} bars | <0: {(day_df['imb_15m']<0).sum()} bars", flush=True)

    print("\n=== 2026-01-01 | 15m IMBALANCE FOLLOW | 3:1 TP:SL | 50x FULL MARGIN ($100) ===", flush=True)
    print(f"{'SL/TP':>9s} | {'n':>3s} {'L/S':>7s} {'TP/SL/E':>9s} {'TIE':>3s} | {'WR%':>5s} {'BE_TK':>5s} {'BE_MX':>5s} | {'GROSS':>8s} {'TK10':>8s} {'MIX':>8s} | {'$100@50x TK10 (DD)':>20s} | {'$100@50x MIX (DD)':>20s}", flush=True)

    all_res = []
    for sl_b, tp_b in SL_TP_PAIRS:
        r = run_one_config(day_df, sl_b, tp_b)
        all_res.append(r)
        print(
            f"{int(sl_b):2d}b/{int(tp_b):3d}b | "
            f"{r['n_trades']:3d} {r['longs']:3d}/{r['shorts']:<3d} {r['tp_hits']:2d}/{r['sl_hits']:2d}/{r['eod_closes']:<2d} {r['same_bar_ties']:3d} | "
            f"{r['wr_pct']:5.1f} {r['be_wr_tk10_pct']:5.1f} {r['be_wr_mix_pct']:5.1f} | "
            f"{r['gross_total_bps']:+8.1f} {r['tk10_total_bps']:+8.1f} {r['mix_total_bps']:+8.1f} | "
            f"${r['eq50_tk10']:6.2f} ({r['dd50_tk10_pct']:5.1f}%)   | "
            f"${r['eq50_mix']:6.2f} ({r['dd50_mix_pct']:5.1f}%)",
            flush=True,
        )

    with open(os.path.join(out_dir, "summary_15m_imb_20260101.json"), "w", encoding="utf-8") as f:
        json.dump({"day": TEST_DAY, "bars": int(len(day_df)), "day_ret_bps": round(float(day_ret), 2), "results": all_res}, f, indent=2)
    print(f"\nDONE. Saved {out_dir}/summary_15m_imb_20260101.json", flush=True)


if __name__ == "__main__":
    main()
