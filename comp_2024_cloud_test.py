#!/usr/bin/env python3
"""
Frozen 2024 Out-of-Sample Cloud Test for COMP_3F and COMP_4F (Binance USD-M XRPUSDT).
Runs strictly on GitHub Actions (zero local downloads on user PC).
All parameters are FROZEN from Jan-Apr 2023 in-sample fit.
September 2026 remains strictly sealed.
"""

import argparse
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

# =============================================================================
# FROZEN JAN-APR 2023 PARAMETERS (DO NOT MODIFY)
# =============================================================================
FROZEN_PARAMS = {
    "ret_24h": {"mean": 34.535744, "std": 344.481192},  # bps
    "bas":     {"mean": -3.572118, "std": 4.342348},    # bps
    "fr":      {"mean": 0.564608,  "std": 0.879991},    # bps (rate * 10000)
    "i1":      {"mean": 0.004308,  "std": 0.064464},    # [-1, +1] imbalance
}

THRESHOLDS = {
    "COMP_3F": {"short_le": -0.9778, "long_ge": 1.0637},
    "COMP_4F": {"short_le": -0.9228, "long_ge": 0.9413},
}

HOLD_BARS = 288        # 24h on 5m bars
SL_BPS = 200.0         # 2.0% hard stop-loss
TK10_FEE = 10.0        # bps round-trip taker fee
MK4_FEE = 4.0          # bps round-trip maker fee


def fetch_zip_csv(url: str, timeout: int = 30) -> pd.DataFrame | None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        print(f"WARN HTTP {e.code} for {url}")
        return None
    except Exception as e:
        print(f"WARN {type(e).__name__} for {url}: {e}")
        return None

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as f:
            first_line = f.readline().decode("utf-8", errors="ignore")
            f.seek(0)
            has_header = any(c.isalpha() for c in first_line.split(",")[0])
            return pd.read_csv(f, header=0 if has_header else None)


def download_monthly_klines(kind: str, year: int, months: list[int]) -> pd.DataFrame:
    """kind in {'klines', 'indexPriceKlines', 'premiumIndexKlines'}."""
    frames = []
    for m in months:
        ym = f"{year}-{m:02d}"
        url = f"{BASE_URL}/monthly/{kind}/{SYMBOL}/5m/{SYMBOL}-5m-{ym}.zip"
        df = fetch_zip_csv(url)
        if df is None or df.empty:
            print(f"WARN missing {kind} {ym}")
            continue
        df = df.iloc[:, :6].copy()
        df.columns = ["open_time", "open", "high", "low", "close", "volume"]
        df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce").astype("int64")
        for c in ["open", "high", "low", "close", "volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        frames.append(df)
    if not frames:
        raise RuntimeError(f"No data downloaded for {kind} {year}")
    out = pd.concat(frames, ignore_index=True).drop_duplicates("open_time").sort_values("open_time")
    return out.reset_index(drop=True)


def download_monthly_funding(year: int, months: list[int]) -> pd.DataFrame:
    frames = []
    for m in months:
        ym = f"{year}-{m:02d}"
        url = f"{BASE_URL}/monthly/fundingRate/{SYMBOL}/{SYMBOL}-fundingRate-{ym}.zip"
        df = fetch_zip_csv(url)
        if df is None or df.empty:
            print(f"WARN missing fundingRate {ym}")
            continue
        t_col = df.columns[0]
        r_col = df.columns[2] if len(df.columns) >= 3 else df.columns[-1]
        sub = pd.DataFrame({
            "calc_time": pd.to_numeric(df[t_col], errors="coerce").astype("int64"),
            "fr_bps": pd.to_numeric(df[r_col], errors="coerce") * 10000.0,
        }).dropna()
        frames.append(sub)
    if not frames:
        raise RuntimeError(f"No fundingRate data downloaded for {year}")
    out = pd.concat(frames, ignore_index=True).drop_duplicates("calc_time").sort_values("calc_time")
    return out.reset_index(drop=True)


def _fetch_one_bookdepth(d: date) -> pd.DataFrame | None:
    ds = d.isoformat()
    url = f"{BASE_URL}/daily/bookDepth/{SYMBOL}/{SYMBOL}-bookDepth-{ds}.zip"
    df = fetch_zip_csv(url, timeout=20)
    if df is None or df.empty:
        return None
    cols = [str(c).lower().strip() for c in df.columns]
    df.columns = cols
    if "percentage" not in df.columns or "notional" not in df.columns:
        return None
    df["percentage"] = pd.to_numeric(df["percentage"], errors="coerce")
    df["notional"] = pd.to_numeric(df["notional"], errors="coerce")
    sub = df[df["percentage"].isin([-1.0, 1.0])].copy()
    if sub.empty:
        return None
    sub["ts"] = pd.to_datetime(sub["timestamp"], utc=True, errors="coerce")
    sub = sub.dropna(subset=["ts", "notional"])
    sub["open_time"] = (sub["ts"].astype("int64") // 1_000_000 // 300_000) * 300_000
    piv = sub.pivot_table(index="open_time", columns="percentage", values="notional", aggfunc="last")
    if -1.0 not in piv.columns or 1.0 not in piv.columns:
        return None
    denom = piv[1.0] + piv[-1.0]
    i1 = (piv[1.0] - piv[-1.0]) / denom.replace(0, np.nan)
    return pd.DataFrame({"open_time": piv.index.astype("int64"), "i1": i1.values}).dropna()


def download_daily_bookdepth(year: int, max_workers: int = 12) -> pd.DataFrame:
    d0 = date(year, 1, 1)
    d1 = date(year, 12, 31)
    days = []
    cur = d0
    while cur <= d1:
        days.append(cur)
        cur += timedelta(days=1)

    frames = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_fetch_one_bookdepth, days):
            if res is not None and not res.empty:
                frames.append(res)
    if not frames:
        return pd.DataFrame(columns=["open_time", "i1"])
    out = pd.concat(frames, ignore_index=True).drop_duplicates("open_time").sort_values("open_time")
    return out.reset_index(drop=True)


def build_features(year: int, with_i1: bool = True) -> pd.DataFrame:
    prev_year = year - 1
    months = list(range(1, 13))

    print(f"Downloading {prev_year}-12 + {year} 5m klines...", flush=True)
    kl_prev = download_monthly_klines("klines", prev_year, [12])
    kl_yr = download_monthly_klines("klines", year, months)
    kl = pd.concat([kl_prev, kl_yr], ignore_index=True).drop_duplicates("open_time").sort_values("open_time")

    print(f"Downloading {year} 5m indexPriceKlines...", flush=True)
    idx = download_monthly_klines("indexPriceKlines", year, months)[["open_time", "close"]].rename(
        columns={"close": "idx_close"}
    )

    print(f"Downloading {prev_year}-12 + {year} fundingRate...", flush=True)
    fr_prev = download_monthly_funding(prev_year, [12])
    fr_yr = download_monthly_funding(year, months)
    fr = pd.concat([fr_prev, fr_yr], ignore_index=True).drop_duplicates("calc_time").sort_values("calc_time")

    df = kl.merge(idx, on="open_time", how="left")
    df["ret_24h"] = (df["close"] / df["close"].shift(HOLD_BARS) - 1.0) * 10000.0
    df["bas"] = (df["close"] / df["idx_close"] - 1.0) * 10000.0

    df = pd.merge_asof(
        df.sort_values("open_time"),
        fr.rename(columns={"calc_time": "open_time", "fr_bps": "fr"}).sort_values("open_time"),
        on="open_time",
        direction="backward",
    )

    if with_i1:
        print(f"Downloading {year} daily bookDepth (for COMP_4F comparison)...", flush=True)
        bd = download_daily_bookdepth(year)
        df = df.merge(bd, on="open_time", how="left")
        df["bookDepth_live"] = df["i1"].notna()
    else:
        df["i1"] = np.nan
        df["bookDepth_live"] = False

    df["dt"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df[df["dt"].dt.year == year].reset_index(drop=True)
    df["month"] = df["dt"].dt.strftime("%Y-%m")

    for col, p in FROZEN_PARAMS.items():
        df[f"z_{col}"] = (df[col] - p["mean"]) / p["std"]

    df["score_3f"] = -(df["z_ret_24h"] + df["z_bas"] + df["z_fr"]) / 3.0
    df["score_4f"] = -(df["z_ret_24h"] + df["z_bas"] + df["z_fr"] + df["z_i1"]) / 4.0
    df.loc[~df["bookDepth_live"], "score_4f"] = np.nan

    print(f"Built {len(df):,} bars for {year} | bookDepth_live={df['bookDepth_live'].mean()*100:.1f}%", flush=True)
    return df


def run_backtest(df: pd.DataFrame, model_name: str, score_col: str) -> pd.DataFrame:
    th = THRESHOLDS[model_name]
    short_le = th["short_le"]
    long_ge = th["long_ge"]

    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    scores = df[score_col].to_numpy()
    months = df["month"].to_numpy()
    dts = df["dt"].astype(str).to_numpy()
    n = len(df)

    trades = []
    t = 0
    while t < n - HOLD_BARS - 1:
        s = scores[t]
        if np.isnan(s):
            t += 1
            continue

        side = 0
        if s <= short_le:
            side = -1
        elif s >= long_ge:
            side = 1
        else:
            t += 1
            continue

        entry_idx = t + 1
        entry_px = opens[entry_idx]
        exit_idx = entry_idx + HOLD_BARS - 1

        if side == 1:
            sl_px = entry_px * (1.0 - SL_BPS / 10000.0)
        else:
            sl_px = entry_px * (1.0 + SL_BPS / 10000.0)

        hit_sl = False
        exit_px = closes[exit_idx]
        actual_exit_idx = exit_idx

        for k in range(entry_idx, exit_idx + 1):
            if side == 1 and lows[k] <= sl_px:
                hit_sl = True
                exit_px = sl_px
                actual_exit_idx = k
                break
            if side == -1 and highs[k] >= sl_px:
                hit_sl = True
                exit_px = sl_px
                actual_exit_idx = k
                break

        gross_bps = side * (exit_px / entry_px - 1.0) * 10000.0
        trades.append({
            "entry_time": dts[entry_idx],
            "exit_time": dts[actual_exit_idx],
            "month": months[entry_idx],
            "side": "LONG" if side == 1 else "SHORT",
            "score": float(s),
            "hit_sl": hit_sl,
            "gross_bps": float(gross_bps),
            "net_mk4_bps": float(gross_bps - MK4_FEE),
            "net_tk10_bps": float(gross_bps - TK10_FEE),
        })

        t = actual_exit_idx + 1

    return pd.DataFrame(trades)


def equity_and_dd(bps_arr: np.ndarray, lev: float) -> tuple[float, float]:
    eq = 100.0
    peak = 100.0
    max_dd = 0.0
    for b in bps_arr:
        ret = (b / 10000.0) * lev
        eq = max(0.0, eq * (1.0 + ret))
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (peak - eq) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
        if eq <= 0:
            max_dd = 100.0
            break
    return eq, max_dd


def summarize_slice(tdf: pd.DataFrame, label: str) -> dict:
    if tdf.empty:
        return {"label": label, "n": 0}
    n = len(tdf)
    tk = tdf["net_tk10_bps"].to_numpy()
    mk = tdf["net_mk4_bps"].to_numpy()
    wr = float((tk > 0).mean() * 100.0)
    sl_pct = float(tdf["hit_sl"].mean() * 100.0)
    tot_tk = float(tk.sum())
    ex_bt = float(tot_tk - tk.max()) if n > 1 else 0.0
    wins = tk[tk > 0]
    losses = tk[tk <= 0]
    avg_w = float(wins.mean()) if len(wins) else 0.0
    avg_l = float(losses.mean()) if len(losses) else 0.0

    lev_stats = {}
    for lev in [1.0, 2.0, 3.0, 5.0]:
        eq, dd = equity_and_dd(tk, lev)
        lev_stats[f"{int(lev)}x"] = {"eq": round(eq, 2), "max_dd_pct": round(dd, 1)}

    return {
        "label": label,
        "n": n,
        "wr_pct": round(wr, 1),
        "sl_pct": round(sl_pct, 1),
        "mk4_avg_bps": round(float(mk.mean()), 2),
        "tk10_avg_bps": round(float(tk.mean()), 2),
        "tk10_total_bps": round(tot_tk, 1),
        "ex_bt_tk10_bps": round(ex_bt, 1),
        "avg_win_bps": round(avg_w, 1),
        "avg_loss_bps": round(avg_l, 1),
        "equity_100": lev_stats,
    }


def print_report(tdf: pd.DataFrame, model_name: str) -> dict:
    print(f"\n=== {model_name} (2024 OOS, 24h, SL=200b, TK10) - MONTH-BY-MONTH ===", flush=True)
    monthly = []
    green = 0
    for m, grp in tdf.groupby("month"):
        s = summarize_slice(grp, m)
        monthly.append(s)
        if s["tk10_total_bps"] > 0:
            green += 1
        print(
            f"{m} | n={s['n']:3d} | WR={s['wr_pct']:5.1f}% | SL={s['sl_pct']:5.1f}% | "
            f"TK10={s['tk10_avg_bps']:+7.2f}b | tot={s['tk10_total_bps']:+8.1f}b | "
            f"exBT={s['ex_bt_tk10_bps']:+8.1f}b | W/L={s['avg_win_bps']:+6.0f}/{s['avg_loss_bps']:+6.0f}b | "
            f"eq3=${s['equity_100']['3x']['eq']:6.2f} | DD3={s['equity_100']['3x']['max_dd_pct']:4.1f}%",
            flush=True,
        )

    full = summarize_slice(tdf, "FULL_2024")
    best_month = max(monthly, key=lambda x: x["tk10_total_bps"])["label"] if monthly else None
    ex_best = summarize_slice(tdf[tdf["month"] != best_month], f"EX_{best_month}")
    long_only = summarize_slice(tdf[tdf["side"] == "LONG"], "LONG_ONLY")
    short_only = summarize_slice(tdf[tdf["side"] == "SHORT"], "SHORT_ONLY")

    print(f"\n=== {model_name} SUMMARY & SPLITS (green months: {green}/{len(monthly)}) ===", flush=True)
    for s in [full, ex_best, long_only, short_only]:
        if s["n"] == 0:
            print(f"{s['label']:14s} | n=0", flush=True)
            continue
        print(
            f"{s['label']:14s} | n={s['n']:3d} | WR={s['wr_pct']:5.1f}% | SL={s['sl_pct']:5.1f}% | "
            f"TK10={s['tk10_avg_bps']:+7.2f}b | tot={s['tk10_total_bps']:+8.1f}b | "
            f"exBT={s['ex_bt_tk10_bps']:+8.1f}b | "
            f"eq1=${s['equity_100']['1x']['eq']:.2f}({s['equity_100']['1x']['max_dd_pct']:.1f}%) | "
            f"eq2=${s['equity_100']['2x']['eq']:.2f}({s['equity_100']['2x']['max_dd_pct']:.1f}%) | "
            f"eq3=${s['equity_100']['3x']['eq']:.2f}({s['equity_100']['3x']['max_dd_pct']:.1f}%) | "
            f"eq5=${s['equity_100']['5x']['eq']:.2f}({s['equity_100']['5x']['max_dd_pct']:.1f}%)",
            flush=True,
        )

    return {
        "model": model_name,
        "thresholds": THRESHOLDS[model_name],
        "green_months": f"{green}/{len(monthly)}",
        "best_month": best_month,
        "full": full,
        "ex_best_month": ex_best,
        "long_only": long_only,
        "short_only": short_only,
        "monthly": monthly,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--no-i1", action="store_true", help="Skip bookDepth download (run COMP_3F only)")
    parser.add_argument("--out-dir", type=str, default="results_2024")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with_i1 = not args.no_i1

    df = build_features(args.year, with_i1=with_i1)

    report = {"year": args.year, "frozen_params": FROZEN_PARAMS, "models": {}}

    t3 = run_backtest(df, "COMP_3F", "score_3f")
    t3.to_csv(os.path.join(args.out_dir, f"trades_comp3f_{args.year}.csv"), index=False)
    report["models"]["COMP_3F"] = print_report(t3, "COMP_3F")

    if with_i1 and df["bookDepth_live"].any():
        t4 = run_backtest(df, "COMP_4F", "score_4f")
        t4.to_csv(os.path.join(args.out_dir, f"trades_comp4f_{args.year}.csv"), index=False)
        report["models"]["COMP_4F"] = print_report(t4, "COMP_4F")

    out_json = os.path.join(args.out_dir, f"summary_comp_{args.year}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved JSON summary and trade CSVs to {args.out_dir}/", flush=True)


if __name__ == "__main__":
    main()
