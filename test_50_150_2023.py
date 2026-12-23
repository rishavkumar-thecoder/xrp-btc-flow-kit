"""Full-year 2023 XRPUSDT perpetual test: 0.5% SL / 1.5% TP (50b / 150b) under TK10 ONLY.

Tests:
  1. W10_W5_W1_1WAVE : imb_10m>=0.10 & imb_5m>=0.10 & imb_1m>0 (1 trade per wave)
  2. IMB_PLUS_VOL    : imb_10m>0.15 & imb_accel>0 & vol_ratio>1.5 & dom_ratio>1.5

Reports BOTH sides, LONG_ONLY, and SHORT_ONLY.
TK10 ONLY (10.0 bps RT = 0.05%/side). Zero look-ahead, entry=o[t+1], SL-first.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd

SYMBOL = "XRPUSDT"
YEAR = 2023
TK10_BPS = 10.0
SL_BPS = 50.0   # 0.5%
TP_BPS = 150.0  # 1.5%
BE_PCT = (SL_BPS + TK10_BPS) / (SL_BPS + TP_BPS) * 100.0  # 30.0%


def download_month_1m(symbol: str, year: int, month: int) -> pd.DataFrame:
    url = (
        f"https://data.binance.vision/data/futures/um/monthly/klines/"
        f"{symbol}/1m/{symbol}-1m-{year}-{month:02d}.zip"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        with zf.open(zf.namelist()[0]) as f:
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
        "open_time": "ts", "open": "o", "high": "h", "low": "l", "close": "c",
        "quote_volume": "vol_q", "taker_buy_quote_volume": "buy_q",
    })
    for col in ("ts", "o", "h", "l", "c", "vol_q", "buy_q"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["ts", "o", "h", "l", "c", "vol_q", "buy_q"])
    df["sell_q"] = (df["vol_q"] - df["buy_q"]).clip(lower=0.0)
    return df


def load_year() -> pd.DataFrame:
    frames = []
    for m in range(1, 13):
        frames.append(download_month_1m(SYMBOL, YEAR, m))
        print(f"Loaded {SYMBOL} 1m {YEAR}-{m:02d}: {len(frames[-1]):,} bars", flush=True)
    df = pd.concat(frames, ignore_index=True).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df["ym"] = df["dt"].dt.strftime("%Y-%m")
    df["half"] = np.where(df["dt"].dt.month <= 6, "H1", "H2")
    return df


def backtest(df: pd.DataFrame, sig: np.ndarray, d10: np.ndarray | None, one_per_wave: bool, mode: str, label: str) -> None:
    o = df["o"].to_numpy(np.float64)
    h = df["h"].to_numpy(np.float64)
    l = df["l"].to_numpy(np.float64)
    c = df["c"].to_numpy(np.float64)
    ym = df["ym"].to_numpy()
    half = df["half"].to_numpy()
    n = len(o)
    sl_f = SL_BPS / 1e4
    tp_f = TP_BPS / 1e4

    gross_l, net_l, ym_l, half_l = [], [], [], []
    tp_n = sl_n = eod_n = nl = ns = 0
    last_wave = 0
    i = 0
    while i < n - 1:
        if one_per_wave and d10 is not None:
            if last_wave == 1 and d10[i] <= 0:
                last_wave = 0
            elif last_wave == -1 and d10[i] >= 0:
                last_wave = 0
        d = int(sig[i])
        if mode == "LONG" and d != 1:
            i += 1
            continue
        if mode == "SHORT" and d != -1:
            i += 1
            continue
        if d == 0 or (one_per_wave and d == last_wave):
            i += 1
            continue
        last_wave = d
        ent = i + 1
        ep = o[ent]
        if d == 1:
            nl += 1
            sl_px, tp_px = ep * (1.0 - sl_f), ep * (1.0 + tp_f)
        else:
            ns += 1
            sl_px, tp_px = ep * (1.0 + sl_f), ep * (1.0 - tp_f)
        ex = n - 1
        out = "EOD"
        g = d * (c[ex] / ep - 1.0) * 1e4
        j = ent
        while j < n:
            if d == 1:
                if l[j] <= sl_px:
                    ex, out, g = j, "SL", -SL_BPS
                    break
                if h[j] >= tp_px:
                    ex, out, g = j, "TP", TP_BPS
                    break
            else:
                if h[j] >= sl_px:
                    ex, out, g = j, "SL", -SL_BPS
                    break
                if l[j] <= tp_px:
                    ex, out, g = j, "TP", TP_BPS
                    break
            j += 1
        if out == "TP":
            tp_n += 1
        elif out == "SL":
            sl_n += 1
        else:
            eod_n += 1
        gross_l.append(g)
        net_l.append(g - TK10_BPS)
        ym_l.append(ym[ent])
        half_l.append(half[ent])
        i = ex + 1

    ag = np.array(gross_l, np.float64)
    an = np.array(net_l, np.float64)
    ay = np.array(ym_l)
    ah = np.array(half_l)
    nt = len(an)
    dec = tp_n + sl_n
    wr = tp_n / dec * 100.0 if dec else 0.0
    exbt = float(an.sum() - an.max()) if nt > 1 else 0.0
    h1a = float(an[ah == "H1"].mean()) if (ah == "H1").any() else 0.0
    h2a = float(an[ah == "H2"].mean()) if (ah == "H2").any() else 0.0
    grn = sum(1 for m in range(1, 13) if (ay == f"{YEAR}-{m:02d}").any() and an[ay == f"{YEAR}-{m:02d}"].sum() > 0)

    def eq_dd(lev: float) -> tuple[float, float]:
        eq = pk = 100.0
        mdd = 0.0
        for nb in an:
            eq *= max(0.0, 1.0 + lev * nb / 1e4)
            pk = max(pk, eq)
            if pk > 0:
                mdd = max(mdd, (pk - eq) / pk * 100.0)
            if eq <= 0:
                return 0.0, 100.0
        return eq, mdd

    e5, d5 = eq_dd(5.0)
    e50, d50 = eq_dd(50.0)
    print(
        f"{label:<24} | {nt:4d}({nl:4d}/{ns:4d}) | {tp_n:3d}/{sl_n:4d}/{eod_n:1d} | "
        f"{wr:5.1f}% | {ag.mean():+6.2f}b | {an.mean():+6.2f}b | {an.sum():+9.1f}b | "
        f"{exbt:+9.1f}b | {h1a:+6.2f}b/{h2a:+6.2f}b | {grn:2d}/12 | ${e5:6.2f}({d5:5.1f}%) | ${e50:6.2f}({d50:5.1f}%)"
    )


def main() -> None:
    df = load_year()
    delta_1m = df["buy_q"] - df["sell_q"]
    imb_1m = delta_1m / df["vol_q"].replace(0.0, np.nan)

    b10 = df["buy_q"].shift(1).rolling(10).sum()
    s10 = df["sell_q"].shift(1).rolling(10).sum()
    v10 = df["vol_q"].shift(1).rolling(10).sum()
    d10 = (b10 - s10).to_numpy(np.float64)
    i10 = (b10 - s10) / v10.replace(0.0, np.nan)

    b5 = df["buy_q"].shift(1).rolling(5).sum()
    s5 = df["sell_q"].shift(1).rolling(5).sum()
    v5 = df["vol_q"].shift(1).rolling(5).sum()
    i5 = (b5 - s5) / v5.replace(0.0, np.nan)

    vr = df["vol_q"] / (v10 / 10.0).replace(0.0, np.nan)
    br = df["buy_q"] / (b10 / 10.0).replace(0.0, np.nan)
    sr = df["sell_q"] / (s10 / 10.0).replace(0.0, np.nan)
    acc = imb_1m - i10

    sig_w = np.where((i10 >= 0.10) & (i5 >= 0.10) & (imb_1m > 0), 1,
            np.where((i10 <= -0.10) & (i5 <= -0.10) & (imb_1m < 0), -1, 0)).astype(np.int8)

    sig_iv = np.where((i10 > 0.15) & (acc > 0) & (vr > 1.5) & (br > 1.5), 1,
             np.where((i10 < -0.15) & (acc < 0) & (vr > 1.5) & (sr > 1.5), -1, 0)).astype(np.int8)

    print("\n" + "=" * 140)
    print(f"XRPUSDT PERPETUAL {YEAR} | SL=0.5% (50b) / TP=1.5% (150b) | TK10 ONLY ({TK10_BPS:.1f}b RT) | BE={BE_PCT:.1f}% | ENTRY=o[t+1] | SL-FIRST")
    print("=" * 140)
    print(
        f"{'RULE / SIDE':<24} | {'N(L/S)':<15} | {'TP/SL/E':<10} | "
        f"{'WR%':>6} | {'GROSS':>7} | {'TK10':>7} | {'TOTAL':>10} | "
        f"{'exBT':>10} | {'H1 / H2':<15} | {'GRN':>5} | {'EQ5(DD%)':<14} | {'EQ50(DD%)'}"
    )
    print("-" * 140)
    for mode in ("BOTH", "LONG", "SHORT"):
        backtest(df, sig_w, d10, True, mode, f"W10_5_1_1WAVE {mode}")
    print("-" * 140)
    for mode in ("BOTH", "LONG", "SHORT"):
        backtest(df, sig_iv, None, False, mode, f"IMB_PLUS_VOL {mode}")
    print("=" * 140)


if __name__ == "__main__":
    main()
