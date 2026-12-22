"""Full-year 2023 XRPUSDT perpetual test: 10m-baseline vs 1m acceleration.

Compares:
  1. IMB_ONLY     : (imb_10m > THETA) & (imb_accel > 0)  [mirrored for SHORT]
  2. IMB_PLUS_VOL : IMB_ONLY + (vol_ratio > VOL_K) & (dominant_side_ratio > VOL_K)

Rules (strictly zero leakage):
  - Baseline window: prior 10 completed 1m bars (t-10 .. t-1) ONLY (shifted by 1).
  - Trigger bar: just-closed 1m bar (t).
  - Entry: next bar open o[t+1], strictly non-overlapping sequential trades.
  - Tie-breaker: conservative SL-first within each bar.
  - Fee tier: TK10 ONLY (10.0 bps round-trip = 0.05% entry + 0.05% exit).
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

SYMBOL = "XRPUSDT"
YEAR = 2023
TK10_BPS = 10.0
THETA = 0.15
VOL_K = 1.5
BRACKETS = [(40.0, 120.0), (60.0, 180.0), (80.0, 240.0)]
LEVERAGE = 5.0


@dataclass
class BacktestResult:
    name: str
    sl_bps: float
    tp_bps: float
    n_trades: int
    n_long: int
    n_short: int
    tp_hits: int
    sl_hits: int
    eod_hits: int
    wr_pct: float
    be_pct: float
    avg_gross_bps: float
    avg_net_bps: float
    tot_net_bps: float
    ex_bt_bps: float
    h1_avg_bps: float
    h2_avg_bps: float
    green_months: int
    eq_usd: float
    max_dd_pct: float


def download_month_1m(symbol: str, year: int, month: int) -> pd.DataFrame:
    url = (
        f"https://data.binance.vision/data/futures/um/monthly/klines/"
        f"{symbol}/1m/{symbol}-1m-{year}-{month:02d}.zip"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as f:
            first_line = f.readline().decode("utf-8").strip()
            has_header = not first_line[0].isdigit()
            f.seek(0)
            cols = [
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "count",
                "taker_buy_volume", "taker_buy_quote_volume", "ignore",
            ]
            df = pd.read_csv(
                f,
                header=0 if has_header else None,
                names=None if has_header else cols,
                usecols=["open_time", "open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"],
            )

    df = df.rename(columns={
        "open_time": "ts",
        "open": "o",
        "high": "h",
        "low": "l",
        "close": "c",
        "quote_volume": "vol_q",
        "taker_buy_quote_volume": "buy_q",
    })
    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    for col in ("o", "h", "l", "c", "vol_q", "buy_q"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["ts", "o", "h", "l", "c", "vol_q", "buy_q"])
    df["sell_q"] = (df["vol_q"] - df["buy_q"]).clip(lower=0.0)
    return df


def load_year_1m(symbol: str = SYMBOL, year: int = YEAR) -> pd.DataFrame:
    frames = []
    for m in range(1, 13):
        frames.append(download_month_1m(symbol, year, m))
        print(f"Loaded {symbol} 1m {year}-{m:02d}: {len(frames[-1]):,} bars", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df["ym"] = df["dt"].dt.strftime("%Y-%m")
    df["half"] = np.where(df["dt"].dt.month <= 6, "H1", "H2")
    return df


def compute_signals(df: pd.DataFrame, theta: float = THETA, vol_k: float = VOL_K) -> tuple[np.ndarray, np.ndarray]:
    # Prior 10 completed bars ONLY (strictly shifted by 1 to avoid leakage)
    buy_10m_sum = df["buy_q"].shift(1).rolling(10).sum()
    sell_10m_sum = df["sell_q"].shift(1).rolling(10).sum()
    vol_10m_sum = df["vol_q"].shift(1).rolling(10).sum()

    vol_10m_avg = vol_10m_sum / 10.0
    buy_10m_avg = buy_10m_sum / 10.0
    sell_10m_avg = sell_10m_sum / 10.0
    imb_10m = (buy_10m_sum - sell_10m_sum) / vol_10m_sum.replace(0.0, np.nan)

    # Current 1m bar
    imb_1m = (df["buy_q"] - df["sell_q"]) / df["vol_q"].replace(0.0, np.nan)
    vol_ratio = df["vol_q"] / vol_10m_avg.replace(0.0, np.nan)
    buy_ratio = df["buy_q"] / buy_10m_avg.replace(0.0, np.nan)
    sell_ratio = df["sell_q"] / sell_10m_avg.replace(0.0, np.nan)
    imb_accel = imb_1m - imb_10m

    # Signal 1: Imbalance ONLY (10m baseline > theta & 1m accelerating same direction)
    long_imb = (imb_10m > theta) & (imb_accel > 0.0)
    short_imb = (imb_10m < -theta) & (imb_accel < 0.0)
    sig_imb_only = np.where(long_imb, 1, np.where(short_imb, -1, 0)).astype(np.int8)

    # Signal 2: Imbalance + Volume (adds total vol surge & dominant side surge)
    long_iv = long_imb & (vol_ratio > vol_k) & (buy_ratio > vol_k)
    short_iv = short_imb & (vol_ratio > vol_k) & (sell_ratio > vol_k)
    sig_imb_vol = np.where(long_iv, 1, np.where(short_iv, -1, 0)).astype(np.int8)

    return sig_imb_only, sig_imb_vol


def forward_return_check(o: np.ndarray, c: np.ndarray, sig: np.ndarray, label: str) -> None:
    n = len(o)
    print(f"\n[{label}] Directional forward return (gross, before TK10):")
    for h in (5, 15, 30):
        idx = np.flatnonzero(sig != 0)
        idx = idx[idx + h < n]
        if len(idx) == 0:
            print(f"  +{h:2d}m: n=0")
            continue
        entry = o[idx + 1]
        exit_p = c[idx + h]
        signed_ret_bps = sig[idx] * (exit_p / entry - 1.0) * 1e4
        long_m = sig[idx] == 1
        short_m = sig[idx] == -1
        l_mean = signed_ret_bps[long_m].mean() if long_m.any() else np.nan
        s_mean = signed_ret_bps[short_m].mean() if short_m.any() else np.nan
        print(
            f"  +{h:2d}m: n={len(idx):6d} | mean={signed_ret_bps.mean():+6.2f}b | "
            f"LONG={l_mean:+6.2f}b | SHORT={s_mean:+6.2f}b | hit>0={(signed_ret_bps > 0).mean()*100:5.1f}%"
        )


def run_backtest(
    df: pd.DataFrame,
    sig: np.ndarray,
    name: str,
    sl_bps: float,
    tp_bps: float,
    fee_bps: float = TK10_BPS,
    leverage: float = LEVERAGE,
) -> BacktestResult:
    o = df["o"].to_numpy(dtype=np.float64)
    h = df["h"].to_numpy(dtype=np.float64)
    l = df["l"].to_numpy(dtype=np.float64)
    c = df["c"].to_numpy(dtype=np.float64)
    ym = df["ym"].to_numpy()
    half = df["half"].to_numpy()

    n = len(o)
    sl_frac = sl_bps / 1e4
    tp_frac = tp_bps / 1e4

    trades_gross: list[float] = []
    trades_net: list[float] = []
    trades_ym: list[str] = []
    trades_half: list[str] = []
    n_long = 0
    n_short = 0
    tp_hits = 0
    sl_hits = 0
    eod_hits = 0

    i = 0
    while i < n - 1:
        d = int(sig[i])
        if d == 0:
            i += 1
            continue

        entry_idx = i + 1
        entry_px = o[entry_idx]
        if d == 1:
            n_long += 1
            sl_px = entry_px * (1.0 - sl_frac)
            tp_px = entry_px * (1.0 + tp_frac)
        else:
            n_short += 1
            sl_px = entry_px * (1.0 + sl_frac)
            tp_px = entry_px * (1.0 - tp_frac)

        exit_idx = n - 1
        outcome = "EOD"
        gross_bps = d * (c[exit_idx] / entry_px - 1.0) * 1e4

        j = entry_idx
        while j < n:
            if d == 1:
                if l[j] <= sl_px:  # conservative SL-first
                    exit_idx = j
                    outcome = "SL"
                    gross_bps = -sl_bps
                    break
                if h[j] >= tp_px:
                    exit_idx = j
                    outcome = "TP"
                    gross_bps = tp_bps
                    break
            else:
                if h[j] >= sl_px:  # conservative SL-first
                    exit_idx = j
                    outcome = "SL"
                    gross_bps = -sl_bps
                    break
                if l[j] <= tp_px:
                    exit_idx = j
                    outcome = "TP"
                    gross_bps = tp_bps
                    break
            j += 1

        if outcome == "TP":
            tp_hits += 1
        elif outcome == "SL":
            sl_hits += 1
        else:
            eod_hits += 1

        net_bps = gross_bps - fee_bps
        trades_gross.append(gross_bps)
        trades_net.append(net_bps)
        trades_ym.append(ym[entry_idx])
        trades_half.append(half[entry_idx])

        # Next signal can only be evaluated on the exit bar onward (strictly non-overlapping)
        i = exit_idx + 1

    arr_gross = np.array(trades_gross, dtype=np.float64)
    arr_net = np.array(trades_net, dtype=np.float64)
    arr_ym = np.array(trades_ym)
    arr_half = np.array(trades_half)

    n_tr = len(arr_net)
    decisive = tp_hits + sl_hits
    wr_pct = (tp_hits / decisive * 100.0) if decisive > 0 else 0.0
    be_pct = (sl_bps + fee_bps) / (sl_bps + tp_bps) * 100.0

    avg_gross = float(arr_gross.mean()) if n_tr else 0.0
    avg_net = float(arr_net.mean()) if n_tr else 0.0
    tot_net = float(arr_net.sum()) if n_tr else 0.0
    ex_bt = float(tot_net - arr_net.max()) if n_tr > 1 else 0.0

    h1_m = arr_half == "H1"
    h2_m = arr_half == "H2"
    h1_avg = float(arr_net[h1_m].mean()) if h1_m.any() else 0.0
    h2_avg = float(arr_net[h2_m].mean()) if h2_m.any() else 0.0

    green_months = 0
    for m in range(1, 13):
        key = f"{YEAR}-{m:02d}"
        mm = arr_ym == key
        if mm.any() and arr_net[mm].sum() > 0:
            green_months += 1

    eq = 100.0
    peak = 100.0
    max_dd = 0.0
    for nb in arr_net:
        eq *= max(0.0, 1.0 + leverage * (nb / 1e4))
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (peak - eq) / peak * 100.0
            if dd > max_dd:
                max_dd = dd
        if eq <= 0.0:
            eq = 0.0
            max_dd = 100.0
            break

    return BacktestResult(
        name=name,
        sl_bps=sl_bps,
        tp_bps=tp_bps,
        n_trades=n_tr,
        n_long=n_long,
        n_short=n_short,
        tp_hits=tp_hits,
        sl_hits=sl_hits,
        eod_hits=eod_hits,
        wr_pct=wr_pct,
        be_pct=be_pct,
        avg_gross_bps=avg_gross,
        avg_net_bps=avg_net,
        tot_net_bps=tot_net,
        ex_bt_bps=ex_bt,
        h1_avg_bps=h1_avg,
        h2_avg_bps=h2_avg,
        green_months=green_months,
        eq_usd=eq,
        max_dd_pct=max_dd,
    )


def print_summary(results: list[BacktestResult]) -> None:
    print("\n" + "=" * 124)
    print(
        f"XRPUSDT PERPETUAL {YEAR} | TK10 ONLY ({TK10_BPS:.1f} bps RT) | "
        f"THETA={THETA} | VOL_K={VOL_K} | ENTRY=o[t+1] | SL-FIRST | {LEVERAGE:.0f}x EQ"
    )
    print("=" * 124)
    print(
        f"{'RULE':<14} {'BRACKET':<9} {'N(L/S)':<15} {'TP/SL/E':<13} "
        f"{'WR%':>6} {'BE%':>6} {'GROSS':>7} {'TK10':>7} {'TOTAL':>10} "
        f"{'exBT':>10} {'H1':>7} {'H2':>7} {'GRN':>5} {'EQ5(DD%)':>16}"
    )
    print("-" * 124)
    for r in results:
        brk = f"{int(r.sl_bps)}/{int(r.tp_bps)}b"
        nls = f"{r.n_trades}({r.n_long}/{r.n_short})"
        tse = f"{r.tp_hits}/{r.sl_hits}/{r.eod_hits}"
        eqs = f"${r.eq_usd:.2f}({r.max_dd_pct:.1f}%)"
        print(
            f"{r.name:<14} {brk:<9} {nls:<15} {tse:<13} "
            f"{r.wr_pct:5.1f}% {r.be_pct:5.1f}% {r.avg_gross_bps:+6.2f}b {r.avg_net_bps:+6.2f}b "
            f"{r.tot_net_bps:+9.1f}b {r.ex_bt_bps:+9.1f}b {r.h1_avg_bps:+6.2f}b {r.h2_avg_bps:+6.2f}b "
            f"{r.green_months:2d}/12 {eqs:>16}"
        )
    print("=" * 124)


def main() -> None:
    df = load_year_1m(SYMBOL, YEAR)
    sig_imb_only, sig_imb_vol = compute_signals(df, theta=THETA, vol_k=VOL_K)

    print(
        f"\nActive signal bars: IMB_ONLY={(sig_imb_only != 0).sum():,} "
        f"(L={(sig_imb_only == 1).sum():,}, S={(sig_imb_only == -1).sum():,}) | "
        f"IMB_PLUS_VOL={(sig_imb_vol != 0).sum():,} "
        f"(L={(sig_imb_vol == 1).sum():,}, S={(sig_imb_vol == -1).sum():,})"
    )

    o = df["o"].to_numpy(dtype=np.float64)
    c = df["c"].to_numpy(dtype=np.float64)
    forward_return_check(o, c, sig_imb_only, "IMB_ONLY")
    forward_return_check(o, c, sig_imb_vol, "IMB_PLUS_VOL")

    results: list[BacktestResult] = []
    for sl_bps, tp_bps in BRACKETS:
        results.append(run_backtest(df, sig_imb_only, "IMB_ONLY", sl_bps, tp_bps))
        results.append(run_backtest(df, sig_imb_vol, "IMB_PLUS_VOL", sl_bps, tp_bps))

    print_summary(results)


if __name__ == "__main__":
    main()
