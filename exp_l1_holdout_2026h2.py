#!/usr/bin/env python3
"""BLIND FORWARD HOLDOUT TEST: 2026H2 (2026-07-01 -> 2026-12-25, ~5.8 months)

Completely untouched forward period (every earlier run stopped at 2026-06-30).
Tests frozen L1_Iso_H8_AIR03 / AIR05 (strictly non-overlapping 24h & 48h holds,
TK10 = 10.0 bps RT) across BOTH ORIG6 (+ ex-SOL) and UNSEEN8 using Binance Vision
daily 5m klines + daily OI metrics (2026-06-20 warmup -> 2026-12-25).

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
WARMUP_START = dt.date(2026, 6, 20)
SCORE_START_STR = "2026-07-01"
END_DATE = dt.date(2026, 12, 25)


def build_days(start: dt.date, end: dt.date) -> list[str]:
    out = []
    cur = start
    while cur <= end:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += dt.timedelta(days=1)
    return out


DAYS = build_days(WARMUP_START, END_DATE)


def fetch_zip_csv(url: str, timeout: int = 30) -> pd.DataFrame | None:
    for attempt in range(1, 3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/h2"})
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
            time.sleep(0.5 * attempt)
        except Exception:
            time.sleep(0.5 * attempt)
    return None


def load_symbol(symbol: str) -> pd.DataFrame:
    t0 = time.time()
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "count", "taker_buy_volume",
        "taker_buy_quote_volume", "ignore",
    ]

    def one_k(d: str):
        url = f"https://data.binance.vision/data/futures/um/daily/klines/{symbol}/5m/{symbol}-5m-{d}.zip"
        df = fetch_zip_csv(url)
        if df is None or len(df) == 0:
            return None
        df.columns = cols[: len(df.columns)]
        out = df[["open_time", "open", "close", "quote_volume"]].copy()
        for c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        return out

    def one_m(d: str):
        url = f"https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{d}.zip"
        df = fetch_zip_csv(url)
        if df is None or len(df) == 0 or "create_time" not in df.columns or "sum_open_interest" not in df.columns:
            return None
        out = df[["create_time", "sum_open_interest"]].copy()
        out["sum_open_interest"] = pd.to_numeric(out["sum_open_interest"], errors="coerce")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        kparts = [x for x in ex.map(one_k, DAYS) if x is not None and len(x) > 0]
        mparts = [x for x in ex.map(one_m, DAYS) if x is not None and len(x) > 0]

    kdf = pd.concat(kparts, ignore_index=True).dropna(subset=["open_time", "close"])
    kdf["open_time"] = kdf["open_time"].astype(np.int64)
    kdf["ts"] = pd.to_datetime(kdf["open_time"], unit="ms", utc=True)
    kdf = kdf.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)

    mdf = pd.concat(mparts, ignore_index=True)
    mdf["ts"] = pd.to_datetime(mdf["create_time"], utc=True, errors="coerce").dt.floor("5min")
    mdf = mdf.dropna(subset=["ts"]).sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)

    df = kdf.merge(mdf[["ts", "sum_open_interest"]], on="ts", how="left")
    df["sum_open_interest"] = df["sum_open_interest"].ffill()
    df["day_str"] = df["ts"].dt.strftime("%Y-%m-%d")
    df["ym_str"] = df["ts"].dt.strftime("%Y-%m")
    df["ret_4h"] = np.log(df["close"] / df["close"].shift(48)) * 1e4
    df["oi_chg_4h"] = df["sum_open_interest"].pct_change(48) * 100.0
    df["entry_open"] = df["open"].shift(-1)
    max_d = df["day_str"].max()
    print(f"[OK] {symbol:<9} rows={len(df):,} k={len(kparts)}/{len(DAYS)} m={len(mparts)}/{len(DAYS)} last={max_d} ({time.time()-t0:.1f}s)", flush=True)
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


def summarize(trades: list) -> dict:
    if not trades:
        return {"n": 0, "days": 0, "g": 0.0, "net": 0.0, "t_naive": 0.0, "day_g": 0.0, "day_net": 0.0, "t_day": 0.0, "sh": 0.0, "months": {}}
    arr = np.array([g for _, _, g in trades], dtype=np.float64)
    g = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t_naive = float(g / (sd / math.sqrt(len(arr)))) if sd > 0 else 0.0
    by_day = defaultdict(list)
    by_mo = defaultdict(list)
    for d, ym, x in trades:
        by_day[d].append(x)
        by_mo[ym].append(x)
    darr = np.array([np.mean(v) for v in by_day.values()], dtype=np.float64)
    dg = float(darr.mean())
    dsd = float(darr.std(ddof=1)) if len(darr) > 1 else 0.0
    t_day = float(dg / (dsd / math.sqrt(len(darr)))) if dsd > 0 else 0.0
    net_d = darr - TK10_BPS
    sh = float((net_d.mean() / net_d.std(ddof=1)) * math.sqrt(len(darr) / 0.48)) if dsd > 0 else 0.0
    mos = {m: round(float(np.mean(by_mo[m])), 1) if by_mo[m] else 0.0 for m in ("2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12")}
    return {
        "n": int(len(arr)), "days": int(len(darr)),
        "g": round(g, 1), "net": round(g - TK10_BPS, 1), "t_naive": round(t_naive, 2),
        "day_g": round(dg, 1), "day_net": round(dg - TK10_BPS, 1), "t_day": round(t_day, 2), "sh": round(sh, 2),
        "months": mos,
    }


def fmt(label: str, s: dict) -> str:
    ms = s.get("months", {})
    mstr = " ".join(f"{k[-2:]}:{ms.get(k,0):+5.1f}" for k in ("2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"))
    return (
        f"  {label:<28} | n={s['n']:4d} d={s['days']:3d} | "
        f"g={s['g']:+6.1f}b net={s['net']:+6.1f}b t={s['t_naive']:+5.2f} | "
        f"DAY g={s['day_g']:+6.1f}b net={s['day_net']:+6.1f}b t_day={s['t_day']:+5.2f} Sh={s['sh']:+5.2f} | {mstr}"
    )


def eval_basket(symbols: list[str], dfs: dict[str, pd.DataFrame], max_breadth: int, hbars: int, asym_th: float, exclude: set[str] | None = None):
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

    pooled = []
    per_coin = {}
    for sym in symbols:
        if exclude and sym in exclude:
            continue
        df = aligned[sym]
        oi4 = df["oi_chg_4h"].values
        r4 = df["ret_4h"].values
        ep = df["entry_open"].values
        cl = df["close"].values
        qv = df["quote_volume"].values
        ds = df["day_str"].values
        ym = df["ym_str"].values
        iso_l = (oi4 >= 1.0) & (r4 >= 100.0) & (long_cnt <= max_breadth)
        iso_s = (oi4 >= 1.0) & (r4 <= -100.0) & (short_cnt <= max_breadth)
        sig = np.where(iso_l, 1, np.where(iso_s, -1, 0)).astype(np.int8)
        ct = []
        next_ok = 0
        for i in range(n_len - hbars - 2):
            if str(ds[i]) < SCORE_START_STR:
                continue
            if i < next_ok:
                continue
            d = int(sig[i])
            if d == 0:
                continue
            p_in = ep[i]
            p_out = cl[i + hbars]
            if not np.isfinite(p_in) or not np.isfinite(p_out) or p_in <= 0:
                continue
            if compute_potential_asymmetry(i, d, cl, qv) < asym_th:
                continue
            g = float(d * (p_out - p_in) / p_in * 1e4)
            tup = (str(ds[i]), str(ym[i]), g)
            ct.append(tup)
            pooled.append(tup)
            next_ok = i + hbars + 1
        per_coin[sym] = ct
    return pooled, per_coin


def main() -> None:
    t0 = time.time()
    dfs = {sym: load_symbol(sym) for sym in ALL14}
    out = {}

    print("\n================ 2026H2 BLIND HOLDOUT: ORIG6 (+ ex-SOL) ================", flush=True)
    for label, hb, ath, exc in [
        ("ORIG6_AIR03_24h", 288, 0.3, None),
        ("ORIG6_AIR05_24h", 288, 0.5, None),
        ("ORIG6_AIR03_48h", 576, 0.3, None),
        ("ORIG6_AIR05_48h", 576, 0.5, None),
        ("ORIG6_exSOL_AIR05_48h", 576, 0.5, {"SOLUSDT"}),
    ]:
        trades, pc = eval_basket(ORIG6, dfs, 2, hb, ath, exclude=exc)
        s = summarize(trades)
        out[label] = s
        print(fmt(label, s), flush=True)
        if label == "ORIG6_AIR05_48h":
            print("\n  --- ORIG6 PER-COIN 48h (AIR05, 2026H2) ---", flush=True)
            for sym in ORIG6:
                cs = summarize(pc[sym])
                out[f"COIN_{sym}_48h"] = cs
                print(fmt(f"  {sym}_48h", cs), flush=True)
            print("", flush=True)

    print("\n================ 2026H2 BLIND HOLDOUT: UNSEEN8 ================", flush=True)
    for label, hb, ath in [
        ("UNSEEN8_AIR03_24h", 288, 0.3),
        ("UNSEEN8_AIR05_24h", 288, 0.5),
        ("UNSEEN8_AIR03_48h", 576, 0.3),
        ("UNSEEN8_AIR05_48h", 576, 0.5),
    ]:
        trades, pc = eval_basket(UNSEEN8, dfs, 2, hb, ath)
        s = summarize(trades)
        out[label] = s
        print(fmt(label, s), flush=True)
        if label == "UNSEEN8_AIR05_48h":
            print("\n  --- UNSEEN8 PER-COIN 48h (AIR05, 2026H2) ---", flush=True)
            for sym in UNSEEN8:
                cs = summarize(pc[sym])
                out[f"COIN_{sym}_48h"] = cs
                print(fmt(f"  {sym}_48h", cs), flush=True)
            print("", flush=True)

    summary = {
        "period": "2026-07-01 to 2026-12-25 (blind holdout)",
        "fee_tier": "TK10",
        "elapsed_s": round(time.time() - t0, 1),
        "results": out,
    }
    Path("exp_l1_holdout_2026h2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] exp_l1_holdout_2026h2 finished in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
