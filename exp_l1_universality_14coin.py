#!/usr/bin/env python3
"""TRUE OUT-OF-UNIVERSE UNIVERSALITY TEST: exp_l1_universality_14coin.py

Freezes L1_Iso_H8_AIR03 / AIR05 (OI_chg_4h>=1.0%, |ret_4h|>=100b, isolated breadth,
H8 3-day signed quote-volume potential asymmetry >= 0.3 / 0.5) at TK10 (10.0 bps RT)
and tests it across TWO completely separate high-volume baskets (2022-01-01 -> 2026-06-30):

  1. ORIG6   (in-universe):  BTC, ETH, SOL, BNB, XRP, DOGE
     - Includes explicit ex-SOL (5 coins) and per-coin 48h breakdown.
  2. UNSEEN8 (OUT-OF-UNIV.): AVAX, LINK, ADA, DOT, LTC, ATOM, NEAR, UNI
     - Zero parameter tuning! Independent breadth count inside UNSEEN8
       (both <=2/8 exact and <=3/8 proportional ~33% breadth).
     - Includes per-coin 48h breakdown.
  3. CAUSAL TRAILING-24h "NO OPPOSITE SIGNAL" FILTER:
     - Fixes the UTC-day look-ahead catch from Run 51852297381!
     - Uses ONLY past [i-288, i] signals (100% live-tradable).
  4. STRICTLY NON-OVERLAPPING 24h and 48h holds per coin (entry_open -> close[i+hb]).

Standing rules: TK10 ONLY, 0 bytes on user PC, Binance Vision ONLY,
both trade_g AND date-clustered DAY_g / t_day reported on every row.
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

ORIG6 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"]
UNSEEN8 = ["AVAXUSDT", "LINKUSDT", "ADAUSDT", "DOTUSDT", "LTCUSDT", "ATOMUSDT", "NEARUSDT", "UNIUSDT"]
ALL14 = ORIG6 + UNSEEN8
TK10_BPS = 10.0
MONTHS = (
    [f"{y}-{m:02d}" for y in (2022, 2023, 2024, 2025) for m in range(1, 13)]
    + [f"2026-{m:02d}" for m in range(1, 7)]
)


def fetch_zip_csv(url: str, timeout: int = 60) -> pd.DataFrame | None:
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/univ14"})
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
        out = df[["open_time", "open", "close", "quote_volume"]].copy()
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
    df["ret_4h"] = np.log(df["close"] / df["close"].shift(48)) * 1e4
    df["oi_chg_4h"] = df["sum_open_interest"].pct_change(48) * 100.0
    df["entry_open"] = df["open"].shift(-1)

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


def _day_stats(trades: list, span_years: float) -> tuple[float, float, float, float, float, int]:
    if not trades:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0)
    by_day = defaultdict(list)
    for _, d, _, x in trades:
        by_day[d].append(x)
    darr = np.array([np.mean(by_day[d]) for d in sorted(by_day.keys())], dtype=np.float64)
    dg = float(darr.mean())
    dsd = float(darr.std(ddof=1)) if len(darr) > 1 else 0.0
    t_day = float(dg / (dsd / math.sqrt(len(darr)))) if dsd > 0 else 0.0
    net_d = darr - TK10_BPS
    sh = float((net_d.mean() / net_d.std(ddof=1)) * math.sqrt(len(darr) / span_years)) if dsd > 0 else 0.0
    eq = np.cumsum(net_d)
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    max_dd = float(np.min(eq - peak)) if len(eq) > 0 else 0.0
    return (dg, dg - TK10_BPS, t_day, sh, max_dd, int(len(darr)))


def summarize(trades: list) -> dict:
    if not trades:
        return {"n": 0, "days": 0, "g": 0.0, "net": 0.0, "t_naive": 0.0, "day_g": 0.0, "day_net": 0.0, "t_day": 0.0, "sh": 0.0, "max_dd_bps": 0.0, "is": {}, "oos": {}, "y": {}}
    arr = np.array([g for _, _, _, g in trades], dtype=np.float64)
    g = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t_naive = float(g / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0
    dg, dn, t_day, sh, max_dd, d_n = _day_stats(trades, 4.5)
    is_t = [t for t in trades if t[0] in (2022, 2023, 2024)]
    oos_t = [t for t in trades if t[0] in (2025, 2026)]
    is_g, _, is_td, _, _, _ = _day_stats(is_t, 3.0)
    oos_g, _, oos_td, _, _, _ = _day_stats(oos_t, 1.5)
    by_yr = defaultdict(list)
    for y, _, _, x in trades:
        by_yr[y].append(x)
    ys = {str(y): round(float(np.mean(by_yr[y])), 1) if by_yr[y] else 0.0 for y in (2022, 2023, 2024, 2025, 2026)}
    return {
        "n": int(len(arr)), "days": d_n,
        "g": round(g, 1), "net": round(g - TK10_BPS, 1), "t_naive": round(t_naive, 2),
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


def eval_basket(
    name: str,
    symbols: list[str],
    dfs: dict[str, pd.DataFrame],
    max_breadth: int,
    hbars: int,
    asym_th: float,
    exclude_syms: set[str] | None = None,
) -> tuple[list, dict[str, list], list, list]:
    # Align basket on exact integer open_time (ms)
    common_ms = set(dfs[symbols[0]]["open_time"].astype(np.int64).tolist())
    for sym in symbols[1:]:
        common_ms &= set(dfs[sym]["open_time"].astype(np.int64).tolist())
    aligned = {
        sym: dfs[sym][dfs[sym]["open_time"].isin(common_ms)].sort_values("open_time").reset_index(drop=True)
        for sym in symbols
    }
    n_len = len(aligned[symbols[0]])
    long_cnt = np.zeros(n_len, dtype=np.int8)
    short_cnt = np.zeros(n_len, dtype=np.int8)
    for sym in symbols:
        d = aligned[sym]
        oi4 = d["oi_chg_4h"].values
        r4 = d["ret_4h"].values
        long_cnt += ((oi4 >= 1.0) & (r4 >= 100.0)).astype(np.int8)
        short_cnt += ((oi4 >= 1.0) & (r4 <= -100.0)).astype(np.int8)

    # Strictly causal trailing-24h opposite-signal flags (past [i-288, i] ONLY!)
    s_l = pd.Series((long_cnt >= 1).astype(np.float64)).rolling(289, min_periods=1).max().fillna(0).values > 0
    s_s = pd.Series((short_cnt >= 1).astype(np.float64)).rolling(289, min_periods=1).max().fillna(0).values > 0

    pooled = []
    no_opp = []
    had_opp = []
    per_coin = {}
    for sym in symbols:
        if exclude_syms and sym in exclude_syms:
            continue
        df = aligned[sym]
        oi4 = df["oi_chg_4h"].values
        r4 = df["ret_4h"].values
        ep = df["entry_open"].values
        cl = df["close"].values
        qv = df["quote_volume"].values
        yr = df["year"].values
        ds = df["day_str"].values
        iso_l = (oi4 >= 1.0) & (r4 >= 100.0) & (long_cnt <= max_breadth)
        iso_s = (oi4 >= 1.0) & (r4 <= -100.0) & (short_cnt <= max_breadth)
        sig = np.where(iso_l, 1, np.where(iso_s, -1, 0)).astype(np.int8)

        ct = []
        next_ok = 0
        for i in range(n_len - hbars - 2):
            if i < next_ok:
                continue
            d = int(sig[i])
            if d == 0:
                continue
            p_in = ep[i]
            p_out = cl[i + hbars]
            if not np.isfinite(p_in) or not np.isfinite(p_out) or p_in <= 0:
                continue
            asym = compute_potential_asymmetry(i, d, cl, qv)
            if asym < asym_th:
                continue
            g = float(d * (p_out - p_in) / p_in * 1e4)
            tup = (int(yr[i]), str(ds[i]), d, g)
            ct.append(tup)
            pooled.append(tup)
            # Check strictly past 24h for opposite raw signal
            opp_seen = bool(s_s[i]) if d == 1 else bool(s_l[i])
            if opp_seen:
                had_opp.append(tup)
            else:
                no_opp.append(tup)
            next_ok = i + hbars + 1
        per_coin[sym] = ct
    return pooled, per_coin, no_opp, had_opp


def main() -> None:
    t0 = time.time()
    dfs = {sym: load_symbol(sym) for sym in ALL14}
    out = {}

    print("\n================ BASKET 1: ORIG6 (BTC, ETH, SOL, BNB, XRP, DOGE) + ex-SOL ================", flush=True)
    for label, mb, hb, ath, exc in [
        ("ORIG6_AIR03_24h_b2", 2, 288, 0.3, None),
        ("ORIG6_AIR05_24h_b2", 2, 288, 0.5, None),
        ("ORIG6_AIR03_48h_b2", 2, 576, 0.3, None),
        ("ORIG6_AIR05_48h_b2", 2, 576, 0.5, None),
        ("ORIG6_exSOL_AIR03_48h_b2", 2, 576, 0.3, {"SOLUSDT"}),
        ("ORIG6_exSOL_AIR05_48h_b2", 2, 576, 0.5, {"SOLUSDT"}),
    ]:
        trades, pc, no_opp, had_opp = eval_basket(label, ORIG6, dfs, mb, hb, ath, exclude_syms=exc)
        s = summarize(trades)
        out[label] = s
        print(fmt(label, s), flush=True)
        if label == "ORIG6_AIR05_48h_b2":
            print(fmt("  -> CAUSAL_NO_OPP_24h", summarize(no_opp)), flush=True)
            print(fmt("  -> CAUSAL_HAD_OPP_24h", summarize(had_opp)), flush=True)
            out["ORIG6_AIR05_48h_CAUSAL_NO_OPP"] = summarize(no_opp)
            out["ORIG6_AIR05_48h_CAUSAL_HAD_OPP"] = summarize(had_opp)
            print("\n  --- ORIG6 PER-COIN 48h (AIR05) ---", flush=True)
            for sym in ORIG6:
                cs = summarize(pc[sym])
                out[f"COIN_{sym}_48h"] = cs
                print(fmt(f"  COIN_{sym}_48h", cs), flush=True)
            print("", flush=True)

    print("\n================ BASKET 2: UNSEEN8 (AVAX, LINK, ADA, DOT, LTC, ATOM, NEAR, UNI) ================", flush=True)
    for label, mb, hb, ath in [
        ("UNSEEN8_AIR03_24h_b2", 2, 288, 0.3),
        ("UNSEEN8_AIR05_24h_b2", 2, 288, 0.5),
        ("UNSEEN8_AIR03_48h_b2", 2, 576, 0.3),
        ("UNSEEN8_AIR05_48h_b2", 2, 576, 0.5),
        ("UNSEEN8_AIR05_48h_b3", 3, 576, 0.5),
    ]:
        trades, pc, no_opp, had_opp = eval_basket(label, UNSEEN8, dfs, mb, hb, ath)
        s = summarize(trades)
        out[label] = s
        print(fmt(label, s), flush=True)
        if label == "UNSEEN8_AIR05_48h_b2":
            print(fmt("  -> CAUSAL_NO_OPP_24h", summarize(no_opp)), flush=True)
            print(fmt("  -> CAUSAL_HAD_OPP_24h", summarize(had_opp)), flush=True)
            out["UNSEEN8_AIR05_48h_CAUSAL_NO_OPP"] = summarize(no_opp)
            out["UNSEEN8_AIR05_48h_CAUSAL_HAD_OPP"] = summarize(had_opp)
            print("\n  --- UNSEEN8 PER-COIN 48h (AIR05, b<=2) ---", flush=True)
            for sym in UNSEEN8:
                cs = summarize(pc[sym])
                out[f"COIN_{sym}_48h"] = cs
                print(fmt(f"  COIN_{sym}_48h", cs), flush=True)
            print("", flush=True)

    summary = {
        "orig6": ORIG6,
        "unseen8": UNSEEN8,
        "period": "2022-01-01 to 2026-06-30",
        "fee_tier": "TK10",
        "elapsed_s": round(time.time() - t0, 1),
        "results": out,
    }
    Path("exp_l1_universality_14coin_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] exp_l1_universality_14coin finished in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
