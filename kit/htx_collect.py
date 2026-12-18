# -*- coding: utf-8 -*-
"""htx_collect.py — HTX_HTX6_COLLECTION_R1 (BTC/XRP spot + linear-swap USDT-perp, daily .zip).

DATA-ONLY lane. Engine frozen & never imported for testing. Sealed tail Sep-Nov refused.
HTX daily ZIPs are UTC+8 partitioned, so for month YYYY-MM we fetch YYYY-MM-01 .. last_day+1
and strictly filter rows into [month_start_utc_ms, month_end_utc_ms).
"""
import argparse, calendar, datetime, hashlib, json, os, sys, time, urllib.error, urllib.request, zipfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import parquet_io as PQ

ENGINE = os.path.join(os.path.dirname(HERE), "engine", "analyze_locked.py")
ALLOWED_HOSTS = {"futures.htx.com", "data.binance.vision"}
ALLOWED_MONTHS = {f"2026-{m:02d}" for m in range(1, 9)}  # A1: 2026-08 admitted ONLY as PARTIAL

# --- HTX6b Amendment A1 (disclosed, sealed before dispatch) -------------------------
# Census htx6b_census.json (514 metadata-only HEADs, 0 body bytes, 404s confirmed 3x)
# proves the HTX Vision archive ENDS at file 2026-08-04: every one of the 8 series is
# 404 from 2026-08-05 onward. So 2026-08 can only ever yield 3 complete UTC days.
# It is collected as an explicitly PARTIAL month under its own HF prefix, never as a
# full month, and can never be silently mixed into a 243-day panel.
PARTIAL_MONTHS = {
    "2026-08": {"last_file": "2026-08-04",
                "utc_days": ["2026-08-01", "2026-08-02", "2026-08-03"]},
}
# A genuinely absent TRADES file may be QUARANTINED (persisted for calendar completeness,
# published in an exclusion list, never usable for signals). Caps are pre-registered so
# this can never become a blanket escape hatch: exceed any cap -> FATAL, nothing quarantined.
MISSING_FILE_CAP_PER_FEED = 1
MISSING_FILE_CAP_PER_MONTH = 2
QUARANTINE_DAY_CAP_PER_FEED = 2

FEEDS = [
    ("BTC", "spot",
     "https://futures.htx.com/data/data/trades/spot/daily/BTCUSDT/BTCUSDT-trades-{d}.zip",
     "https://futures.htx.com/data/data/klines/spot/daily/BTCUSDT/1min/BTCUSDT-1min-{d}.zip"),
    ("XRP", "spot",
     "https://futures.htx.com/data/data/trades/spot/daily/XRPUSDT/XRPUSDT-trades-{d}.zip",
     "https://futures.htx.com/data/data/klines/spot/daily/XRPUSDT/1min/XRPUSDT-1min-{d}.zip"),
    ("BTC", "perpetual",
     "https://futures.htx.com/data/data/trades/linear-swap/daily/BTC-USDT/BTC-USDT-trades-{d}.zip",
     "https://futures.htx.com/data/data/klines/linear-swap/daily/BTC-USDT/1min/BTC-USDT-1min-{d}.zip"),
    ("XRP", "perpetual",
     "https://futures.htx.com/data/data/trades/linear-swap/daily/XRP-USDT/XRP-USDT-trades-{d}.zip",
     "https://futures.htx.com/data/data/klines/linear-swap/daily/XRP-USDT/1min/XRP-USDT-1min-{d}.zip"),
]
BINANCE_URLS = {
    ("BTC", "spot"):      "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-{m}.zip",
    ("XRP", "spot"):      "https://data.binance.vision/data/spot/monthly/klines/XRPUSDT/1m/XRPUSDT-1m-{m}.zip",
    ("BTC", "perpetual"): "https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-{m}.zip",
    ("XRP", "perpetual"): "https://data.binance.vision/data/futures/um/monthly/klines/XRPUSDT/1m/XRPUSDT-1m-{m}.zip",
}

def _check_url(url):
    from urllib.parse import urlparse
    h = urlparse(url).hostname or ""
    if h not in ALLOWED_HOSTS:
        raise RuntimeError(f"G3 ALLOWLIST: blocked host {h} in {url}")

def _download(url, dest, retries=5):
    _check_url(url)
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "htx6-collector/1.0"})
            h = hashlib.sha256(); n = 0
            with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
                _check_url(r.geturl())
                while True:
                    buf = r.read(1 << 20)
                    if not buf: break
                    f.write(buf); h.update(buf); n += len(buf)
            return n, h.hexdigest()
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            raise
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            raise
    raise last_err

def _download_trades_or_missing(url, dest, fk, d, rep):
    """Return (bytes, sha256), or None ONLY if the publisher genuinely lacks the file.
    A 404 is accepted as 'absent' only after 3 independent confirmations, so a transient
    CDN failure can never be laundered into a quarantined day."""
    try:
        return _download(url, dest)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        codes = [404]
        for k in range(2):
            time.sleep(3.0 * (k + 1))
            try:
                req = urllib.request.Request(url, method="HEAD",
                                             headers={"User-Agent": "htx6b-collector/1.0"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    codes.append(int(r.status))
            except urllib.error.HTTPError as e2:
                codes.append(e2.code)
            except Exception as e2:
                codes.append(type(e2).__name__)
        if codes != [404, 404, 404]:
            raise RuntimeError(f"G6c ABSENCE NOT CONFIRMED {fk} {d}: codes={codes} (refusing to quarantine)")
        rep.setdefault("missing_trades", []).append(
            dict(feed=fk, file_day=d, url=url, http_codes=codes))
        print(f"WARN G6c MISSING TRADES 404 CONFIRMED 3x: {fk} {d}", flush=True)
        return None


def _utc_days_for_file(d, day_list):
    """HTX file D is UTC+8 partitioned: it covers UTC [D-1 16:00, D 16:00).
    So one absent file damages TWO UTC days (tail of D-1, head of D)."""
    dd = datetime.date.fromisoformat(d)
    prev = (dd - datetime.timedelta(days=1)).isoformat()
    return [x for x in (prev, d) if x in day_list]


def _day_start_ms(d):
    return int(datetime.datetime.fromisoformat(d).replace(tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _clean_mask(idx_ms, excl_days):
    """True for minutes that belong to a fully-sourced, fully-anchored UTC day."""
    keep = np.ones(len(idx_ms), dtype=bool)
    for d in excl_days:
        s = _day_start_ms(d)
        keep &= ~((idx_ms >= s) & (idx_ms < s + 86400000))
    return keep


def _classify_missing(fk, miss_t, miss_k, days, partial):
    """A1: absent TRADES -> QUARANTINED; absent official KLINE -> UNVERIFIED.
    Pre-registered caps make this a narrow, disclosed exception, never a blanket pass."""
    q_days = sorted({x for d in miss_t for x in _utc_days_for_file(d, days)})
    u_days = sorted({x for d in miss_k for x in _utc_days_for_file(d, days)} - set(q_days))
    if len(miss_t) > MISSING_FILE_CAP_PER_FEED:
        raise RuntimeError(f"G6c CAP: {fk} absent trade files {len(miss_t)} > {MISSING_FILE_CAP_PER_FEED}")
    if len(q_days) > QUARANTINE_DAY_CAP_PER_FEED:
        raise RuntimeError(f"G6c CAP: {fk} quarantined days {q_days} > {QUARANTINE_DAY_CAP_PER_FEED}")
    if partial and (miss_t or miss_k):
        raise RuntimeError(f"G6c PARTIAL: every pre-registered file must exist: {fk} t={miss_t} k={miss_k}")
    excl = sorted(set(q_days) | set(u_days))
    return q_days, u_days, excl


def _assert_month_missing_cap(quarantine):
    n = sum(len(v["missing_trade_files"]) for v in quarantine.values())
    if n > MISSING_FILE_CAP_PER_MONTH:
        raise RuntimeError(f"G6c CAP: month absent trade files {n} > {MISSING_FILE_CAP_PER_MONTH}")
    return n


def _assert_no_undeclared_empty(df_raw, fk, q_days):
    """G8: a UTC day with zero reconstructed volume MUST be a declared quarantine day.
    Stops a silent hole from ever being published as usable data."""
    dv = df_raw.groupby(df_raw["open_time_ms"] // 86400000)["volume"].sum()
    for dnum, v in dv.items():
        ds = datetime.datetime.fromtimestamp(int(dnum) * 86400, datetime.timezone.utc).date().isoformat()
        if float(v) <= 0.0 and ds not in q_days:
            raise RuntimeError(f"G8 UNDECLARED EMPTY DAY {fk} {ds} (vol={v})")


def month_bounds_ms(ym_dash, partial=False):
    y, m = int(ym_dash[:4]), int(ym_dash[5:7])
    days = calendar.monthrange(y, m)[1]
    d0 = datetime.date(y, m, 1)
    lo = int(datetime.datetime(y, m, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    hi = int(datetime.datetime(y, m, days, tzinfo=datetime.timezone.utc).timestamp() * 1000) + 86400000
    day_list = [(d0 + datetime.timedelta(days=i)).isoformat() for i in range(days)]
    # Extra +1 day file because HTX daily ZIPs are UTC+8 (file YYYY-MM-DD covers [D-1 16:00, D 16:00) UTC)
    fetch_days = day_list + [(d0 + datetime.timedelta(days=days)).isoformat()]
    if partial:
        spec = PARTIAL_MONTHS.get(ym_dash)
        if spec is None:
            raise RuntimeError(f"G2 SCOPE: --partial refused, {ym_dash} is not a pre-registered partial month")
        keep = list(spec["utc_days"])
        if day_list[:len(keep)] != keep:
            raise RuntimeError(f"G2 SCOPE: partial day list mismatch {day_list[:len(keep)]} != {keep}")
        nxt = (datetime.date.fromisoformat(keep[-1]) + datetime.timedelta(days=1)).isoformat()
        if spec["last_file"] != nxt:
            raise RuntimeError(f"G2 SCOPE: last_file {spec['last_file']} != day after last kept UTC day {nxt}")
        day_list = keep
        hi = lo + len(keep) * 86400000
        fetch_days = day_list + [spec["last_file"]]
    return lo, hi, day_list, fetch_days

def _to_ms(arr):
    a = arr.astype("float64")
    med = float(np.median(a))
    if med > 1e17:   return (a / 1e6).astype("int64")
    if med > 1e14:   return (a / 1e3).astype("int64")
    if med > 1e11:   return a.astype("int64")
    if med > 1e8:    return np.floor(a * 1000.0).astype("int64")
    raise RuntimeError(f"G4 TS UNIT: unexpected median timestamp {med}")

def _peek_zip_csv(zp, n=5):
    with zipfile.ZipFile(zp) as zf:
        nm = next(x for x in zf.namelist() if x.endswith(".csv"))
        lines = []
        with zf.open(nm) as f:
            for _ in range(n):
                ln = f.readline()
                if not ln: break
                lines.append(ln.decode("utf-8", "replace").rstrip("\r\n"))
    return nm, lines

def _parse_trades_zip(zp, market, mlo, mhi, row_base):
    """Parse HTX headerless trades CSV and filter strictly to [mlo, mhi) UTC.
    spot: [trade_id, ts_ms, price, base_qty, direction]
    perpetual: [trade_id, ts_ms, price, contracts, base_qty, quote_usdt, direction]
    """
    with zipfile.ZipFile(zp) as zf:
        nm = next(x for x in zf.namelist() if x.endswith(".csv"))
        df = pd.read_csv(zf.open(nm), header=None, low_memory=False)
    if len(df) == 0:
        return None, 0, 0
    # HTX added a header row (e.g. 'Trade Time', ...) starting in 2026-03
    if not str(df.iloc[0, 1]).strip().replace(".", "").isdigit():
        df = df.iloc[1:].reset_index(drop=True)
        if len(df) == 0:
            return None, 0, 0
    if market == "spot":
        if df.shape[1] != 5:
            raise RuntimeError(f"G4 LAYOUT spot expected 5 cols, got {df.shape[1]}")
        ts = _to_ms(pd.to_numeric(df.iloc[:, 1], errors="raise").to_numpy())
        px = pd.to_numeric(df.iloc[:, 2], errors="raise").to_numpy(dtype="float64")
        qty = pd.to_numeric(df.iloc[:, 3], errors="raise").to_numpy(dtype="float64")
        s = df.iloc[:, 4].astype(str).str.strip().str.lower().to_numpy()
    else:
        if df.shape[1] != 7:
            raise RuntimeError(f"G4 LAYOUT perp expected 7 cols, got {df.shape[1]}")
        ts = _to_ms(pd.to_numeric(df.iloc[:, 1], errors="raise").to_numpy())
        px = pd.to_numeric(df.iloc[:, 2], errors="raise").to_numpy(dtype="float64")
        qty = pd.to_numeric(df.iloc[:, 4], errors="raise").to_numpy(dtype="float64")
        s = df.iloc[:, 6].astype(str).str.strip().str.lower().to_numpy()

    raw_n = len(df)
    uniq = set(np.unique(s))
    if not (uniq <= {"buy", "sell"}):
        raise RuntimeError(f"G4 SIDE: unexpected side values {sorted(uniq)[:10]}")
    is_buy = (s == "buy")

    # Filter strictly to UTC month window (drops UTC+8 spillover outside [mlo, mhi))
    in_win = (ts >= mlo) & (ts < mhi)
    if not in_win.any():
        return None, raw_n, 0
    ts, px, qty, is_buy = ts[in_win], px[in_win], qty[in_win], is_buy[in_win]

    good = np.isfinite(px) & np.isfinite(qty) & (px > 0) & (qty >= 0)
    if not good.all():
        n_bad = int((~good).sum())
        if n_bad > max(20, int(0.001 * len(ts))):
            raise RuntimeError(f"G4 VALUES: {n_bad}/{len(ts)} bad price/qty rows in {os.path.basename(zp)}")
        print(f"WARN G4 DROPPED {n_bad}/{len(ts)} bad rows in {os.path.basename(zp)}", flush=True)
        ts, px, qty, is_buy = ts[good], px[good], qty[good], is_buy[good]

    idx = row_base + np.arange(len(ts), dtype="int64")
    mt = (ts // 60000) * 60000
    quote = px * qty
    tmp = pd.DataFrame({
        "mt": mt, "ts": ts, "idx": idx, "px": px, "vol": qty, "quote": quote,
        "tbv": np.where(is_buy, qty, 0.0), "tbq": np.where(is_buy, quote, 0.0),
    }).sort_values(["mt", "ts", "idx"], kind="mergesort")
    g = tmp.groupby("mt", sort=True)
    part = pd.DataFrame({
        "first_ts": g["ts"].first(), "first_idx": g["idx"].first(), "open": g["px"].first(),
        "last_ts": g["ts"].last(),   "last_idx": g["idx"].last(),   "close": g["px"].last(),
        "hi": g["px"].max(), "lo": g["px"].min(),
        "vol": g["vol"].sum(), "quote": g["quote"].sum(), "n": g["px"].size(),
        "tbv": g["tbv"].sum(), "tbq": g["tbq"].sum(),
    })
    return part, raw_n, len(ts)

def _parse_kline_zip(zp, mlo, mhi):
    """HTX 1m kline (headerless 7-col): [ts_sec, open, close, high, low, quote_or_contracts, base_vol]"""
    nm, head = _peek_zip_csv(zp, 4)
    with zipfile.ZipFile(zp) as zf:
        df = pd.read_csv(zf.open(nm), header=None, low_memory=False)
    if df.shape[1] < 7:
        raise RuntimeError(f"G4 LAYOUT kline expected >=7 cols, got {df.shape[1]} head={head}")
    if len(df) > 0 and not str(df.iloc[0, 0]).strip().replace(".", "").isdigit():
        df = df.iloc[1:].reset_index(drop=True)
    t = _to_ms(pd.to_numeric(df.iloc[:, 0]).to_numpy())
    o = pd.to_numeric(df.iloc[:, 1]).to_numpy(dtype="float64")
    c = pd.to_numeric(df.iloc[:, 2]).to_numpy(dtype="float64")
    h = pd.to_numeric(df.iloc[:, 3]).to_numpy(dtype="float64")
    l = pd.to_numeric(df.iloc[:, 4]).to_numpy(dtype="float64")
    v = pd.to_numeric(df.iloc[:, 6]).to_numpy(dtype="float64")  # base_vol
    k = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=t)
    k = k[(k.index >= mlo) & (k.index < mhi)]
    return k, head

def _merge(a, b):
    if a is None: return b
    if b is None: return a
    both = a.join(b, how="outer", lsuffix="_a", rsuffix="_b")
    out = pd.DataFrame(index=both.index)
    pick_a_first = both["first_ts_b"].isna() | (both["first_ts_a"] < both["first_ts_b"]) | (
        (both["first_ts_a"] == both["first_ts_b"]) & (both["first_idx_a"] <= both["first_idx_b"]))
    pick_a_last = both["last_ts_b"].isna() | (both["last_ts_a"] > both["last_ts_b"]) | (
        (both["last_ts_a"] == both["last_ts_b"]) & (both["last_idx_a"] >= both["last_idx_b"]))
    for c in ("first_ts", "first_idx", "open"):
        out[c] = np.where(pick_a_first, both[f"{c}_a"], both[f"{c}_b"])
    for c in ("last_ts", "last_idx", "close"):
        out[c] = np.where(pick_a_last, both[f"{c}_a"], both[f"{c}_b"])
    out["hi"] = np.fmax(both["hi_a"], both["hi_b"])
    out["lo"] = np.fmin(both["lo_a"], both["lo_b"])
    for c in ("vol", "quote", "n", "tbv", "tbq"):
        out[c] = both[f"{c}_a"].fillna(0.0) + both[f"{c}_b"].fillna(0.0)
    return out

def _to_1m_grid(part, mlo, mhi):
    grid = np.arange(mlo, mhi, 60000, dtype="int64")
    df = part.reindex(grid)
    c_ff = df["close"].ffill()
    first_open = float(part["open"].iloc[0])
    c_prev = c_ff.shift(1).fillna(first_open)
    for col in ("open", "hi", "lo", "close"):
        df[col] = df[col].fillna(c_prev)
    for col in ("vol", "quote", "n", "tbv", "tbq"):
        df[col] = df[col].fillna(0.0)
    return pd.DataFrame({
        "open_time_ms": grid,
        "open": df["open"].to_numpy(dtype="float64"),
        "high": df["hi"].to_numpy(dtype="float64"),
        "low": df["lo"].to_numpy(dtype="float64"),
        "close": df["close"].to_numpy(dtype="float64"),
        "volume": df["vol"].to_numpy(dtype="float64"),
        "close_time_ms": grid + 59999,
        "quote_volume": df["quote"].to_numpy(dtype="float64"),
        "trade_count": df["n"].to_numpy(dtype="int64"),
        "taker_buy_base_volume": df["tbv"].to_numpy(dtype="float64"),
        "taker_buy_quote_volume": df["tbq"].to_numpy(dtype="float64"),
    })

def _binance_flow(asset, market, month, tmp_dir):
    url = BINANCE_URLS[(asset, market)].format(m=month)
    zp = os.path.join(tmp_dir, f"bn_{asset}_{market}.zip")
    _download(url, zp)
    with zipfile.ZipFile(zp) as zf:
        nm = zf.namelist()[0]
        raw = pd.read_csv(zf.open(nm), header=None)
    os.remove(zp)
    if str(raw.iloc[0, 0]).strip().isalpha() or not str(raw.iloc[0, 0]).replace(".", "").isdigit():
        raw = raw.iloc[1:].reset_index(drop=True)
    ts = _to_ms(pd.to_numeric(raw.iloc[:, 0]).to_numpy())
    vol = pd.to_numeric(raw.iloc[:, 5]).to_numpy(dtype="float64")
    tbv = pd.to_numeric(raw.iloc[:, 9]).to_numpy(dtype="float64")
    flow = np.where(vol > 0, 2.0 * tbv / vol - 1.0, 0.0)
    return pd.Series(flow, index=ts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--month", required=True)
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--partial", action="store_true",
                    help="collect a pre-registered PARTIAL month (publisher archive truncated)")
    a = ap.parse_args()

    os.makedirs(a.root, exist_ok=True)
    raw_dir = os.path.join(a.root, "raw"); os.makedirs(raw_dir, exist_ok=True)
    rep_path = os.path.join(a.root, "htx_collect_report.json")
    rep = dict(lane="HTX_HTX6_COLLECTION_R1_A1", month=a.month, probe_only=a.probe_only,
               partial=bool(a.partial), all_pass=False, gates={}, source_totals={}, layouts={},
               candle_cmp={}, side_confirm={}, perp_spot_sanity={}, sources=[], quarantine={})

    try:
        if a.month not in ALLOWED_MONTHS:
            raise RuntimeError(f"G2 SCOPE: month {a.month} outside allowed 2026-01..2026-08")
        if a.month in PARTIAL_MONTHS and not a.partial:
            raise RuntimeError(f"G2 SCOPE: {a.month} is PARTIAL (publisher archive ends "
                               f"{PARTIAL_MONTHS[a.month]['last_file']}); --partial required")
        if a.partial and a.month not in PARTIAL_MONTHS:
            raise RuntimeError(f"G2 SCOPE: --partial refused for full month {a.month}")
        cfg = SG.load_config()
        rep["gates"]["G1_engine_sha"] = SG.assert_engine(ENGINE, cfg)
        mlo, mhi, days, fetch_days = month_bounds_ms(a.month, partial=a.partial)
        if a.partial:
            rep["publisher_last_file"] = PARTIAL_MONTHS[a.month]["last_file"]
            rep["partial_utc_days"] = list(days)
        rep["days"] = len(days)
        rep["fetch_days"] = len(fetch_days)
        for d in days: SG.assert_day(d, None, cfg)
        rep["gates"]["G2_scope"] = f"PASS ({len(days)} UTC days, {len(fetch_days)} UTC+8 files, teacher only)"
        rep["gates"]["G3_allowlist"] = "PASS (futures.htx.com + data.binance.vision)"

        if a.probe_only:
            pd_day = "2026-01-05"
            for asset, market, tpat, kpat in FEEDS:
                fk = f"{asset}_{market}"
                tz = os.path.join(raw_dir, f"{fk}_t.zip")
                nb, sha = _download(tpat.format(d=pd_day), tz)
                tnm, thead = _peek_zip_csv(tz, 5)
                os.remove(tz)
                kz = os.path.join(raw_dir, f"{fk}_k.zip")
                kb, ksha = _download(kpat.format(d=pd_day), kz)
                knm, khead = _peek_zip_csv(kz, 4)
                os.remove(kz)
                rep["layouts"][fk] = dict(trade_csv=tnm, trade_head=thead, trade_bytes=nb, trade_sha256=sha,
                                          kline_csv=knm, kline_head=khead, kline_bytes=kb, kline_sha256=ksha)
            rep["gates"]["G4_schema"] = "PASS (probe-only 2026-01-05 trades+klines verified)"
            rep["all_pass"] = True
            return

        kls = {}
        excl_by_feed = {}
        for asset, market, tpat, kpat in FEEDS:
            fk = f"{asset}_{market}"
            merged = None; row_base = 0; kept_rows = 0; raw_rows = 0; tot_tbytes = 0; tot_kbytes = 0
            cand_parts = []
            chead = None
            miss_t, miss_k = [], []
            for d in fetch_days:
                tz = os.path.join(raw_dir, f"{fk}_{d}_t.zip")
                got = _download_trades_or_missing(tpat.format(d=d), tz, fk, d, rep)
                if got is None:
                    miss_t.append(d)
                else:
                    nb, nsha = got; tot_tbytes += nb
                    rep["sources"].append(dict(feed=fk, kind="trades", day=d, bytes=int(nb), sha256=nsha))
                    part, nr_raw, nr_kept = _parse_trades_zip(tz, market, mlo, mhi, row_base)
                    os.remove(tz)
                    if part is not None:
                        merged = _merge(merged, part)
                    row_base += nr_kept; kept_rows += nr_kept; raw_rows += nr_raw

                kz = os.path.join(raw_dir, f"{fk}_{d}_k.zip")
                try:
                    kb, ksha = _download(kpat.format(d=d), kz); tot_kbytes += kb
                    rep["sources"].append(dict(feed=fk, kind="klines", day=d, bytes=int(kb), sha256=ksha))
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        rep.setdefault("missing_klines", []).append(f"{fk}:{d}")
                        miss_k.append(d)
                        print(f"WARN G6a MISSING OFFICIAL KLINE 404: {fk} {d} (trade zip kept)", flush=True)
                        continue
                    raise
                ck, chead = _parse_kline_zip(kz, mlo, mhi)
                os.remove(kz)
                if len(ck): cand_parts.append(ck)

            rep["layouts"][fk] = dict(raw_rows=int(raw_rows), kept_utc_rows=int(kept_rows), fetch_days=len(fetch_days))
            rep["source_totals"][fk] = dict(trade_bytes=tot_tbytes, kline_bytes=tot_kbytes, fetch_days=len(fetch_days))
            # --- A1 classification: absent TRADES -> QUARANTINED (data genuinely missing; the
            # 1m grid forward-fills it). Absent official KLINE -> UNVERIFIED (tape present but
            # no independent anchor). Both are excluded from every gate and from research use.
            q_days, u_days, excl = _classify_missing(fk, miss_t, miss_k, days, a.partial)
            excl_by_feed[fk] = excl
            rep["quarantine"][fk] = dict(missing_trade_files=miss_t, missing_kline_files=miss_k,
                                         quarantined_utc_days=q_days, unverified_utc_days=u_days,
                                         excluded_utc_days=excl, usable_days=len(days) - len(excl))
            df_raw = _to_1m_grid(merged, mlo, mhi)
            cand = pd.concat(cand_parts).sort_index()
            cand = cand[~cand.index.duplicated(keep="last")]
            idx_d = df_raw.set_index("open_time_ms")
            common = idx_d.index.intersection(cand.index)
            common = common[_clean_mask(common.to_numpy(), excl)]
            close_rel = np.abs(idx_d.loc[common, "close"] - cand.loc[common, "close"]) / cand.loc[common, "close"]
            nonzero = cand.loc[common, "volume"] > 0
            v_ratio = (idx_d.loc[common, "volume"][nonzero] / cand.loc[common, "volume"][nonzero]).to_numpy()
            med_vr = float(np.median(v_ratio))
            vr_spread = float(np.percentile(v_ratio, 99) - np.percentile(v_ratio, 1)) / max(med_vr, 1e-12)
            rep["candle_cmp"][fk] = dict(
                minutes_common=int(len(common)),
                med_close_rel_err=float(close_rel.median()),
                p999_close_rel_err=float(np.percentile(close_rel, 99.9)),
                max_close_rel_err=float(close_rel.max()),
                vol_ratio_median=med_vr,
                vol_ratio_p99_p1_rel=vr_spread,
                candle_head=chead,
            )
            vr_ok = (abs(med_vr - 1.0) <= 1e-3) or (abs(med_vr - 0.5) <= 1e-3)
            price_ok = (float(np.percentile(close_rel, 99.9)) <= 1.5e-3) and (float(close_rel.median()) <= 1e-6)
            if not price_ok:
                raise RuntimeError(f"G6a PRICE MISMATCH on {fk}: med={float(close_rel.median())} p999={float(np.percentile(close_rel,99.9))}")
            # HTX spot trades CSVs can cover a subset of official 1m kline volume (BTC_spot
            # from 2026-01; XRP_spot in 2026-06/07) while prices remain exact (med=0.0).
            # Enforce exact 0.5/1.0 volume ratio on both perpetuals; log spot subset ratios
            # openly and validate spot via price + G4b cross-venue side correlation.
            if market == "perpetual" and ((not vr_ok) or vr_spread > 0.02):
                raise RuntimeError(f"G6a VOL MISMATCH on {fk}: med_vr={med_vr} vr_sp={vr_spread}")
            if market == "spot" and ((not vr_ok) or vr_spread > 0.02):
                rep["candle_cmp"][fk]["note"] = f"HTX {fk} trades CSV covers subset of kline volume; price + G4b enforced"
            kls[(asset, market)] = df_raw
            _assert_no_undeclared_empty(df_raw, fk, q_days)

        # G4b cross-venue side confirmation vs Binance Vision
        signs = {}
        for asset, market, *_ in FEEDS:
            fk = f"{asset}_{market}"
            g = kls[(asset, market)].set_index("open_time_ms")
            bn_flow = _binance_flow(asset, market, a.month, raw_dir)
            common = g.index.intersection(bn_flow.index)
            common = common[_clean_mask(common.to_numpy(), excl_by_feed.get(fk, []))]
            gv = g.loc[common, "volume"].to_numpy()
            gtbv = g.loc[common, "taker_buy_base_volume"].to_numpy()
            gf = np.where(gv > 0, 2.0 * gtbv / gv - 1.0, 0.0)
            bf = bn_flow.loc[common].to_numpy()
            mask = (gv > 0) & np.isfinite(bf)
            r = float(np.corrcoef(gf[mask], bf[mask])[0, 1])
            n_m = int(mask.sum())
            t_stat = float(r * np.sqrt(max(n_m - 2, 1) / max(1.0 - r * r, 1e-12)))
            rep["side_confirm"][fk] = dict(corr_vs_binance=r, n_minutes=n_m, t_stat=t_stat)
            signs[fk] = (1 if r >= 0 else -1)
            # Match Gate.io 31ac8da rule: thin XRP_spot allows |r|>=0.015 & |t|>=4.0 while keeping strict sign lock
            min_r = 0.015 if fk == "XRP_spot" else 0.05
            min_t = 4.0 if fk == "XRP_spot" else 10.0
            if abs(r) < min_r or abs(t_stat) < min_t:
                raise RuntimeError(f"G4b SIDE CONFIRM LOW CORR on {fk}: r={r:.4f} t={t_stat:.1f}")
        if len(set(signs.values())) != 1:
            raise RuntimeError(f"G4b SIDE SIGN DISAGREEMENT: {signs}")
        rep["gates"]["G4b_side_confirm"] = f"PASS (signs={signs})"

        for asset in ("BTC", "XRP"):
            sp = kls[(asset, "spot")].set_index("open_time_ms")["close"]
            pp = kls[(asset, "perpetual")].set_index("open_time_ms")["close"]
            rel = np.abs(sp - pp) / sp
            rep["perp_spot_sanity"][asset] = dict(median_rel_bps=float(np.median(rel) * 1e4), p99_rel_bps=float(np.percentile(rel, 99) * 1e4))
            if float(np.median(rel)) > 0.01:
                raise RuntimeError(f"G6b SPOT-PERP SANITY FAIL {asset}: med_rel={float(np.median(rel))}")

        exp_rows = len(days) * 1440
        for (asset, market), df in kls.items():
            if len(df) != exp_rows:
                raise RuntimeError(f"G5 GRID: {asset}_{market} rows={len(df)} != {exp_rows}")
        rep["gates"]["G5_grid"] = f"PASS ({len(days)} days x 1440 x 4)"

        n_missing_total = _assert_month_missing_cap(rep["quarantine"])
        all_excl = sorted({d for v in rep["quarantine"].values() for d in v["excluded_utc_days"]})
        rep["excluded_days"] = all_excl
        rep["usable_days"] = min(v["usable_days"] for v in rep["quarantine"].values())
        rep["gates"]["G6c_missing_source_disclosure"] = (
            f"PASS (absent_trade_files={n_missing_total}, excluded_utc_days={all_excl}, "
            f"usable_days={rep['usable_days']}/{len(days)})")
        rep["gates"]["G8_no_undeclared_empty_day"] = "PASS"

        pq_dir = os.path.join(a.root, "parquet"); os.makedirs(pq_dir, exist_ok=True)
        pq_path = os.path.join(pq_dir, f"flow_{a.month}.parquet")
        meta = PQ.pack(kls, pq_path)
        rt = pd.read_parquet(pq_path)
        if len(rt) != exp_rows * 4:
            raise RuntimeError(f"G7 PARQUET: rows={len(rt)} != {exp_rows * 4}")
        with open(pq_path, "rb") as f:
            pq_sha = hashlib.sha256(f.read()).hexdigest()
        rep["parquet"] = dict(path=pq_path, rows=meta["rows"], bytes=meta["bytes"], sha256=pq_sha)
        rep["gates"]["G7_parquet_roundtrip"] = f"PASS ({meta['rows']} rows, {meta['bytes']} bytes)"
        rep["all_pass"] = True
    except Exception as e:
        rep["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        try:
            qp = os.path.join(a.root, f"htx_quarantine_{a.month}.json")
            with open(qp, "w", encoding="utf-8") as f:
                json.dump(dict(month=a.month, partial=bool(a.partial),
                               publisher_last_file=rep.get("publisher_last_file"),
                               days=rep.get("days"), usable_days=rep.get("usable_days"),
                               excluded_days=rep.get("excluded_days", []),
                               per_feed=rep.get("quarantine", {}),
                               missing_trades=rep.get("missing_trades", []),
                               missing_klines=rep.get("missing_klines", []),
                               all_pass=rep["all_pass"]), f, indent=1, sort_keys=True)
            print("WROTE", qp, flush=True)
        except Exception as _e:
            print("SIDECAR WRITE FAILED:", type(_e).__name__, _e, flush=True)
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, sort_keys=True)
        print("WROTE", rep_path, "all_pass=", rep["all_pass"], flush=True)

if __name__ == "__main__":
    main()
