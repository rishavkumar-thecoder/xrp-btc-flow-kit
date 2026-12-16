# -*- coding: utf-8 -*-
"""panel.py — Vision 1m klines -> our exact day-folder schema, and a PORTABLE loader.

Why a portable loader: the frozen engine's load() uses Windows backslash paths, so on a Linux
host we build the panel ourselves and call only the engine's path-independent primitives
(rollsum/ratio/lagdiff/masks/fresh/sim). This is exactly what every local study already does,
and it reproduced H_C's published per-day numbers exactly.

Lineage: buy_usd = taker_buy_quote_volume, sell_usd = quote_volume - taker_buy_quote_volume,
identity USDT->USD FX (same as the Vision/H_C lineage). R is scale-invariant per feed, so the
identity FX does not change signals; it is disclosed in every result.
"""
import os, json, datetime
import numpy as np
import pandas as pd

N_MIN = 1440
KLINE_COLS = ["open_time_ms", "open", "high", "low", "close", "volume", "close_time_ms",
              "quote_volume", "trade_count", "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"]
SERIES = [("BTC", "spot"), ("BTC", "perpetual"), ("XRP", "spot"), ("XRP", "perpetual")]


def read_klines(path):
    """Read a Vision kline CSV (with or without header). Normalise timestamps to MILLISECONDS.
    Vision switched ms -> microseconds on 2025-01-01; detect per file, never guess."""
    # A BytesIO/file handle is CONSUMED by the first read_csv; rewind before every read.
    # (Without this, real Vision zips raise EmptyDataError on the second parse.)
    if hasattr(path, "seek"):
        path.seek(0)
    head = pd.read_csv(path, nrows=1, header=None)
    has_header = str(head.iloc[0, 0]).strip().lower() in ("open_time", "opentime", "open time")
    if hasattr(path, "seek"):
        path.seek(0)
    df = pd.read_csv(path, header=0 if has_header else None)
    if not has_header:
        if df.shape[1] < 12:
            raise RuntimeError("kline file has %d columns, expected 12: %s" % (df.shape[1], path))
        df = df.iloc[:, :12]
        df.columns = KLINE_COLS
    else:
        df = df.rename(columns={df.columns[0]: "open_time_ms", df.columns[6]: "close_time_ms",
                                df.columns[8]: "trade_count", df.columns[9]: "taker_buy_base_volume",
                                df.columns[10]: "taker_buy_quote_volume"})
    t = pd.to_numeric(df["open_time_ms"], errors="raise").astype("int64")
    unit = "us" if int(t.iloc[0]) > 10**14 else "ms"
    if unit == "us":
        df["open_time_ms"] = t // 1000
        df["close_time_ms"] = pd.to_numeric(df["close_time_ms"]).astype("int64") // 1000
    else:
        df["open_time_ms"] = t
    for c in ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"):
        df[c] = pd.to_numeric(df[c], errors="raise").astype(float)
    df.attrs["timestamp_unit"] = unit
    return df.sort_values("open_time_ms").reset_index(drop=True)


def day_bounds_ms(day):
    d = datetime.datetime.fromisoformat(day).replace(tzinfo=datetime.timezone.utc)
    start = int(d.timestamp() * 1000)
    return start, start + N_MIN * 60000


def slice_day(kl, day):
    lo, hi = day_bounds_ms(day)
    sub = kl[(kl.open_time_ms >= lo) & (kl.open_time_ms < hi)]
    return sub


def _utc(ms):
    return pd.to_datetime(int(ms), unit="ms", utc=True).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def build_day(klines_by_feed, day, cfg):
    """klines_by_feed: {(asset,market): DataFrame}. Returns (consolidated, by_source, ref, validation)."""
    lo, hi = day_bounds_ms(day)
    grid = np.arange(lo, hi, 60000, dtype="int64")
    rows, checks, units = [], {}, {}
    frames = {}
    for (a, m) in SERIES:
        kl = klines_by_feed[(a, m)]
        units["%s_%s" % (a, m)] = kl.attrs.get("timestamp_unit", "ms")
        sub = slice_day(kl, day).set_index("open_time_ms")
        miss = int((~pd.Index(grid).isin(sub.index)).sum())
        dup = int(sub.index.duplicated().sum())
        checks["%s_%s" % (a, m)] = dict(minutes=len(sub), missing=miss, duplicates=dup)
        if miss or dup:
            raise RuntimeError("INCOMPLETE FEED %s %s on %s: missing=%d dup=%d (fail-closed)" % (a, m, day, miss, dup))
        frames[(a, m)] = sub.loc[grid]
    for i, ms in enumerate(grid):
        for (a, m) in SERIES:
            r = frames[(a, m)].iloc[i]
            buy = float(r.taker_buy_quote_volume)
            sell = float(r.quote_volume) - buy
            if sell < -1e-6:
                raise RuntimeError("negative sell notional %s %s %s" % (a, m, day))
            sell = max(sell, 0.0)
            rows.append(dict(minute_start_ms=int(ms), minute_start_utc=_utc(ms), asset=a, market=m,
                             buy_usd=buy, sell_usd=sell, delta_usd=buy - sell, source_count=1,
                             complete_source_count=1, partial_source_count=0, sources="binance",
                             source_details="binance:%s%s:COMPLETE" % (a, m), price_disagreement_bps=0.0,
                             fx_missing_trade_count=0, trade_count=int(r.trade_count),
                             coverage_quality="BINANCE_ONLY_KLINES_IDENTITY_FX"))
    con = pd.DataFrame(rows)
    bys = con.copy(); bys["venue"] = "binance"
    ra, rm = cfg["reference_feed"]["asset"], cfg["reference_feed"]["market"]
    rf = frames[(ra, rm)].reset_index()
    ref = pd.DataFrame(dict(open_time_ms=rf.open_time_ms.astype("int64"),
                            open_time_utc=[_utc(x) for x in rf.open_time_ms],
                            close_time_ms=(rf.open_time_ms.astype("int64") + 59999),
                            close_time_utc=[_utc(x + 59999) for x in rf.open_time_ms],
                            open=rf.open, high=rf.high, low=rf.low, close=rf.close,
                            base_volume=rf.volume, quote_volume=rf.quote_volume,
                            trade_count=rf.trade_count, taker_buy_base_volume=rf.taker_buy_base_volume,
                            taker_buy_quote_volume=rf.taker_buy_quote_volume, ignore=0))
    val = dict(day=day, all_pass=True, minutes=N_MIN, grid_ok=True, feeds=checks,
               timestamp_units=units, lineage="binance_vision_1m_klines_identity_fx",
               reference="%s_%s" % (ra, rm))
    return con, bys, ref, val


def write_day(out_root, day, frames_tuple):
    con, bys, ref, val = frames_tuple
    folder = os.path.join(out_root, day.replace("-", "") + "_000000UTC")
    os.makedirs(folder, exist_ok=True)
    con.to_csv(os.path.join(folder, "minute_flow_consolidated.csv"), index=False)
    bys.to_csv(os.path.join(folder, "minute_flow_by_source.csv"), index=False)
    ref.to_csv(os.path.join(folder, "binance_xrpusdt_perpetual_1m_reference.csv"), index=False)
    with open(os.path.join(folder, "validation.json"), "w", encoding="utf-8") as f:
        json.dump(val, f, indent=1, sort_keys=True)
    return folder


def panel_from(frame, mins, n=N_MIN):
    mi = {int(m): i for i, m in enumerate(mins)}
    buy = np.zeros((n, 4)); sell = np.zeros((n, 4))
    for si, (a, m) in enumerate(SERIES):
        d = frame[(frame.asset == a) & (frame.market == m)]
        g = d.groupby("minute_start_ms")[["buy_usd", "sell_usd"]].sum()
        for ms, row in g.iterrows():
            i = mi[int(ms)]; buy[i, si] = row.buy_usd; sell[i, si] = row.sell_usd
    return buy, sell


def load_day(folder, use_consolidated=True):
    """Portable equivalent of the studies' build(). Returns dict used by run_study."""
    fc = pd.read_csv(os.path.join(folder, "minute_flow_consolidated.csv"))
    fs = pd.read_csv(os.path.join(folder, "minute_flow_by_source.csv"))
    ref = pd.read_csv(os.path.join(folder, "binance_xrpusdt_perpetual_1m_reference.csv"))
    ref = ref.sort_values("open_time_ms").reset_index(drop=True)
    mins = np.sort(fc.minute_start_ms.unique())
    if len(mins) != N_MIN or len(ref) != N_MIN or not np.array_equal(mins, ref.open_time_ms.values):
        raise RuntimeError("grid mismatch in %s (%d minutes)" % (folder, len(mins)))
    cb, cs = panel_from(fc if use_consolidated else fs[fs.venue == "binance"], mins)
    ab, as_ = panel_from(fs[fs.venue == "binance"], mins)
    recon = float(np.max(np.abs(ab - cb) + np.abs(as_ - cs)))
    v = json.load(open(os.path.join(folder, "validation.json"), encoding="utf-8"))
    if not v.get("all_pass"):
        raise RuntimeError("validation not all_pass: %s" % folder)
    return dict(folder=folder, mins=mins, O=ref.open.values, H=ref.high.values,
                L=ref.low.values, C=ref.close.values, cb=cb, cs=cs, recon=recon)
