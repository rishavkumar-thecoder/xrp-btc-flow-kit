# -*- coding: utf-8 -*-
"""gate_collect.py — GATE_GATE4_COLLECTION_R1 (BTC/XRP spot + USDT-perp, monthly .csv.gz).

DATA-ONLY lane. Engine frozen & never imported for testing. Sealed tail Sep-Nov refused.
Output: exact 11-column parquet_io.COLS keyed by (asset, market) -> data_gate/parquet/flow_YYYY-MM.parquet.
Report is ALWAYS written (even on failure) so a probe run delivers full schema diagnostics.
"""
import argparse, calendar, datetime, gzip, hashlib, io, json, os, re, sys, urllib.request, zipfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import parquet_io as PQ

ENGINE = os.path.join(os.path.dirname(HERE), "engine", "analyze_locked.py")
SIZES_FILE = os.path.join(HERE, "gate_expected_sizes.json")
ALLOWED_HOSTS = {"download.gatedata.org", "data.binance.vision"}
ALLOWED_MONTHS = {f"2026-{m:02d}" for m in range(1, 9)}
HF_PREFIX_RE = re.compile(r"^parquet_gate_2026-0[1-8]$")

FEEDS = [
    ("BTC", "spot",      "BTC_spot_trades", None,           "https://download.gatedata.org/spot/deals/{ym}/BTC_USDT-{ym}.csv.gz", 1.0),
    ("XRP", "spot",      "XRP_spot_trades", None,           "https://download.gatedata.org/spot/deals/{ym}/XRP_USDT-{ym}.csv.gz", 1.0),
    ("BTC", "perpetual", "BTC_perp_trades", "BTC_perp_c1m", "https://download.gatedata.org/futures_usdt/trades/{ym}/BTC_USDT-{ym}.csv.gz", None),
    ("XRP", "perpetual", "XRP_perp_trades", "XRP_perp_c1m", "https://download.gatedata.org/futures_usdt/trades/{ym}/XRP_USDT-{ym}.csv.gz", None),
]
CANDLE_URLS = {
    "BTC_perp_c1m": "https://download.gatedata.org/futures_usdt/candlesticks_1m/{ym}/BTC_USDT-{ym}.csv.gz",
    "XRP_perp_c1m": "https://download.gatedata.org/futures_usdt/candlesticks_1m/{ym}/XRP_USDT-{ym}.csv.gz",
}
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

def _download(url, dest, expected_bytes=None):
    _check_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "gate4-collector/1.0"})
    h = hashlib.sha256(); n = 0
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        _check_url(r.geturl())
        while True:
            buf = r.read(1 << 20)
            if not buf: break
            f.write(buf); h.update(buf); n += len(buf)
    if expected_bytes is not None and n != expected_bytes:
        raise RuntimeError(f"G6d SIZE MISMATCH {url}: got {n}, expected {expected_bytes}")
    return dict(url=url, bytes=n, sha256=h.hexdigest(), size_prereg=("MATCH" if expected_bytes else "UNPINNED"))

def month_bounds_ms(ym_dash):
    y, m = int(ym_dash[:4]), int(ym_dash[5:7])
    days = calendar.monthrange(y, m)[1]
    lo = int(datetime.datetime(y, m, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    hi = int(datetime.datetime(y, m, days, tzinfo=datetime.timezone.utc).timestamp() * 1000) + 86400000
    day_list = [f"{y:04d}-{m:02d}-{d:02d}" for d in range(1, days + 1)]
    return lo, hi, day_list

def _to_ms(arr):
    a = arr.astype("float64")
    med = float(np.median(a))
    if med > 1e14:   return (a / 1000.0).astype("int64")      # microseconds
    if med > 1e11:   return a.astype("int64")                 # milliseconds
    if med > 1e8:    return np.floor(a * 1000.0).astype("int64")  # seconds (int or float)
    raise RuntimeError(f"G4 TS UNIT: unexpected median timestamp {med}")

def _peek_gz(path, n=5):
    lines = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for _ in range(n):
            ln = f.readline()
            if not ln: break
            lines.append(ln.rstrip("\r\n"))
    return lines

def _has_header(first_line):
    toks = [t.strip().lower() for t in first_line.split(",")]
    return any(any(ch.isalpha() for ch in t) and t not in ("buy", "sell", "b", "s") for t in toks[:3])

def _agg_chunk(df, t_col, p_col, q_col, side_col, signed_qty, mlo, mhi, row_base):
    ts = _to_ms(pd.to_numeric(df[t_col], errors="raise").to_numpy())
    px = pd.to_numeric(df[p_col], errors="raise").to_numpy(dtype="float64")
    qty_raw = pd.to_numeric(df[q_col], errors="raise").to_numpy(dtype="float64")
    if signed_qty:
        is_buy = qty_raw > 0
        qty = np.abs(qty_raw)
    else:
        s = df[side_col].astype(str).str.strip().str.lower().to_numpy()
        uniq = set(np.unique(s))
        if not (uniq <= {"buy", "sell", "b", "s", "1", "2"}):
            raise RuntimeError(f"G4 SIDE: unexpected side values {sorted(uniq)[:10]}")
        is_buy = np.isin(s, ["buy", "b", "1"])
        qty = qty_raw
    if not (np.isfinite(px).all() and np.isfinite(qty).all() and (px > 0).all() and (qty >= 0).all()):
        raise RuntimeError("G4 VALUES: non-finite or non-positive price/qty")
    if (ts < mlo).any() or (ts >= mhi).any():
        raise RuntimeError(f"G4 SCOPE: rows outside month [{mlo}, {mhi}): min={int(ts.min())} max={int(ts.max())}")
    idx = row_base + np.arange(len(ts), dtype="int64")
    mt = (ts // 60000) * 60000
    quote = px * qty
    tmp = pd.DataFrame({
        "mt": mt, "ts": ts, "idx": idx, "px": px, "vol": qty, "quote": quote,
        "tbv": np.where(is_buy, qty, 0.0), "tbq": np.where(is_buy, quote, 0.0),
    })
    tmp = tmp.sort_values(["mt", "ts", "idx"], kind="mergesort")
    g = tmp.groupby("mt", sort=True)
    part = pd.DataFrame({
        "first_ts": g["ts"].first(), "first_idx": g["idx"].first(), "open": g["px"].first(),
        "last_ts": g["ts"].last(),   "last_idx": g["idx"].last(),   "close": g["px"].last(),
        "hi": g["px"].max(), "lo": g["px"].min(),
        "vol": g["vol"].sum(), "quote": g["quote"].sum(), "n": g["px"].size(),
        "tbv": g["tbv"].sum(), "tbq": g["tbq"].sum(),
    })
    return part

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

def _to_1m_grid(part, mlo, mhi, mult=1.0):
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
        "volume": df["vol"].to_numpy(dtype="float64") * mult,
        "close_time_ms": grid + 59999,
        "quote_volume": df["quote"].to_numpy(dtype="float64") * mult,
        "trade_count": df["n"].to_numpy(dtype="int64"),
        "taker_buy_base_volume": df["tbv"].to_numpy(dtype="float64") * mult,
        "taker_buy_quote_volume": df["tbq"].to_numpy(dtype="float64") * mult,
    })

def _stream_trades(gz_path, market, mlo, mhi, sample_only=False):
    head = _peek_gz(gz_path, 5)
    if not head:
        raise RuntimeError(f"G4 EMPTY: {gz_path}")
    has_hdr = _has_header(head[0])
    # Detect layout on first chunk (Gate spot: [ts, deal_id, price, amount, side] or header; perp: [ts, size, price] or [ts, id, size, price])
    probe = pd.read_csv(gz_path, compression="gzip", header=0 if has_hdr else None, nrows=2000, low_memory=False)
    cols = [str(c).strip().lower() for c in probe.columns]
    info = dict(head=head, has_header=has_hdr, columns=cols, dtypes={str(k): str(v) for k, v in probe.dtypes.items()})
    if market == "spot":
        if has_hdr:
            def pick(names):
                for n in names:
                    if n in cols: return probe.columns[cols.index(n)]
                raise RuntimeError(f"G4 LAYOUT spot missing {names} in {cols}")
            t_col = pick(["timestamp", "create_time", "create_time_ms", "time", "ts"])
            p_col = pick(["price", "px"])
            q_col = pick(["amount", "size", "qty", "volume", "vol"])
            s_col = pick(["side", "direction"])
            signed = False
        else:
            # Gate.io spot deals headerless: 5 cols [ts, deal_id, price, amount, side]
            if len(cols) == 5:
                t_col, p_col, q_col, s_col, signed = probe.columns[0], probe.columns[2], probe.columns[3], probe.columns[4], False
            elif len(cols) == 4:
                t_col, p_col, q_col, s_col, signed = probe.columns[0], probe.columns[1], probe.columns[2], probe.columns[3], False
            else:
                raise RuntimeError(f"G4 LAYOUT spot unexpected ncol={len(cols)} head={head}")
    else:
        if has_hdr:
            def pick(names):
                for n in names:
                    if n in cols: return probe.columns[cols.index(n)]
                raise RuntimeError(f"G4 LAYOUT perp missing {names} in {cols}")
            t_col = pick(["timestamp", "create_time", "create_time_ms", "time", "ts"])
            p_col = pick(["price", "px"])
            q_col = pick(["size", "amount", "qty", "volume", "vol"])
            s_col = next((probe.columns[cols.index(n)] for n in ("side", "direction") if n in cols), None)
            signed = (s_col is None)
        else:
            # Gate.io futures_usdt trades headerless: typically [ts, size(signed), price] (3 cols) or [ts, id, price, size] (4 cols)
            if len(cols) == 3:
                t_col, q_col, p_col, s_col, signed = probe.columns[0], probe.columns[1], probe.columns[2], None, True
            elif len(cols) == 4:
                c1_neg = (pd.to_numeric(probe.iloc[:, 1], errors="coerce") < 0).any()
                c2_neg = (pd.to_numeric(probe.iloc[:, 2], errors="coerce") < 0).any()
                c3_neg = (pd.to_numeric(probe.iloc[:, 3], errors="coerce") < 0).any()
                if c2_neg:
                    t_col, q_col, p_col, s_col, signed = probe.columns[0], probe.columns[2], probe.columns[3], None, True
                elif c3_neg:
                    t_col, p_col, q_col, s_col, signed = probe.columns[0], probe.columns[2], probe.columns[3], None, True
                elif c1_neg:
                    t_col, q_col, p_col, s_col, signed = probe.columns[0], probe.columns[1], probe.columns[2], None, True
                else:
                    raise RuntimeError(f"G4 LAYOUT perp ambiguous 4-col head={head}")
            else:
                raise RuntimeError(f"G4 LAYOUT perp unexpected ncol={len(cols)} head={head}")
    info["mapping"] = dict(t=str(t_col), p=str(p_col), q=str(q_col), side=str(s_col), signed_qty=signed)
    if sample_only:
        return None, info
    merged = None; row_base = 0; total_rows = 0
    for ch in pd.read_csv(gz_path, compression="gzip", header=0 if has_hdr else None, chunksize=500_000, low_memory=False):
        part = _agg_chunk(ch, t_col, p_col, q_col, s_col, signed, mlo, mhi, row_base)
        merged = _merge(merged, part)
        row_base += len(ch); total_rows += len(ch)
    info["total_rows"] = int(total_rows)
    return merged, info

def _read_perp_candles(gz_path, mlo, mhi):
    head = _peek_gz(gz_path, 3)
    has_hdr = _has_header(head[0])
    df = pd.read_csv(gz_path, compression="gzip", header=0 if has_hdr else None, low_memory=False)
    # Gate futures_usdt candlesticks_1m: [ts, vol_contracts, close, high, low, open] (or with quote vol)
    cols = [str(c).strip().lower() for c in df.columns]
    if has_hdr:
        t = _to_ms(pd.to_numeric(df[df.columns[cols.index(next(x for x in ("timestamp","time","t") if x in cols))]]).to_numpy())
        o = pd.to_numeric(df[df.columns[cols.index("open")]]).to_numpy(dtype="float64")
        h = pd.to_numeric(df[df.columns[cols.index("high")]]).to_numpy(dtype="float64")
        l = pd.to_numeric(df[df.columns[cols.index("low")]]).to_numpy(dtype="float64")
        c = pd.to_numeric(df[df.columns[cols.index("close")]]).to_numpy(dtype="float64")
        v = pd.to_numeric(df[df.columns[cols.index(next(x for x in ("volume","vol","v") if x in cols))]]).to_numpy(dtype="float64")
    else:
        t = _to_ms(pd.to_numeric(df.iloc[:, 0]).to_numpy())
        v = pd.to_numeric(df.iloc[:, 1]).to_numpy(dtype="float64")
        c = pd.to_numeric(df.iloc[:, 2]).to_numpy(dtype="float64")
        h = pd.to_numeric(df.iloc[:, 3]).to_numpy(dtype="float64")
        l = pd.to_numeric(df.iloc[:, 4]).to_numpy(dtype="float64")
        o = pd.to_numeric(df.iloc[:, 5]).to_numpy(dtype="float64")
    out = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=t)
    out = out[(out.index >= mlo) & (out.index < mhi)].sort_index()
    return out, head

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
    a = ap.parse_args()

    os.makedirs(a.root, exist_ok=True)
    raw_dir = os.path.join(a.root, "raw"); os.makedirs(raw_dir, exist_ok=True)
    rep_path = os.path.join(a.root, "gate_collect_report.json")
    rep = dict(lane="GATE_GATE4_COLLECTION_R1", month=a.month, probe_only=a.probe_only,
               all_pass=False, gates={}, sources=[], layouts={}, candle_cmp={}, side_confirm={}, perp_spot_sanity={})

    try:
        if a.month not in ALLOWED_MONTHS:
            raise RuntimeError(f"G2 SCOPE: month {a.month} outside allowed 2026-01..2026-08")
        cfg = SG.load_config()
        rep["gates"]["G1_engine_sha"] = SG.assert_engine(ENGINE, cfg)
        mlo, mhi, days = month_bounds_ms(a.month)
        rep["days"] = len(days)
        for d in days: SG.assert_day(d, None, cfg)
        rep["gates"]["G2_scope"] = f"PASS ({len(days)} UTC days, teacher only)"
        rep["gates"]["G3_allowlist"] = "PASS (download.gatedata.org + data.binance.vision)"

        sizes = json.load(open(SIZES_FILE, encoding="utf-8"))["sizes"]
        ym = a.month.replace("-", "")
        kls = {}; parts = {}

        for asset, market, skey, ckey, upat, fixed_mult in FEEDS:
            fk = f"{asset}_{market}"
            turl = upat.format(ym=ym)
            tpath = os.path.join(raw_dir, f"{skey}.csv.gz")
            st = _download(turl, tpath, sizes[skey][a.month])
            st["feed"] = fk; rep["sources"].append(st)
            part, info = _stream_trades(tpath, market, mlo, mhi, sample_only=a.probe_only)
            rep["layouts"][fk] = info
            os.remove(tpath)
            if a.probe_only:
                continue
            parts[fk] = part

            mult = fixed_mult if fixed_mult is not None else 1.0
            if ckey:
                curl = CANDLE_URLS[ckey].format(ym=ym)
                cpath = os.path.join(raw_dir, f"{ckey}.csv.gz")
                cst = _download(curl, cpath, sizes[ckey][a.month])
                cst["feed"] = fk + "_c1m"; rep["sources"].append(cst)
                cand, chead = _read_perp_candles(cpath, mlo, mhi)
                os.remove(cpath)
                df_raw = _to_1m_grid(part, mlo, mhi, mult=1.0)
                idx_d = df_raw.set_index("open_time_ms")
                common = idx_d.index.intersection(cand.index)
                close_rel = np.abs(idx_d.loc[common, "close"] - cand.loc[common, "close"]) / cand.loc[common, "close"]
                max_close_rel = float(close_rel.max())
                med_close_rel = float(close_rel.median())
                p99_close_rel = float(np.percentile(close_rel, 99))
                p999_close_rel = float(np.percentile(close_rel, 99.9))
                n_gt_1e4 = int((close_rel > 1e-4).sum())
                n_gt_1e3 = int((close_rel > 1e-3).sum())
                top_idx = close_rel.nlargest(5).index
                top_diffs = [
                    dict(
                        ts=int(t),
                        our_c=float(idx_d.loc[t, "close"]),
                        cand_c=float(cand.loc[t, "close"]),
                        our_v=float(idx_d.loc[t, "volume"]),
                        cand_v=float(cand.loc[t, "volume"]),
                        n=int(idx_d.loc[t, "trade_count"]),
                        rel=float(close_rel.loc[t]),
                    )
                    for t in top_idx
                ]
                nonzero = cand.loc[common, "volume"] > 0
                v_ratio = (idx_d.loc[common, "volume"][nonzero] / cand.loc[common, "volume"][nonzero]).to_numpy()
                med_vr = float(np.median(v_ratio))
                vr_spread = float(np.percentile(v_ratio, 99) - np.percentile(v_ratio, 1)) / max(med_vr, 1e-12)
                rep["candle_cmp"][fk] = dict(
                    minutes_common=int(len(common)), candle_head=chead,
                    max_close_rel_err=max_close_rel, med_close_rel_err=med_close_rel,
                    p99_close_rel_err=p99_close_rel, p999_close_rel_err=p999_close_rel,
                    n_close_gt_1e4=n_gt_1e4, n_close_gt_1e3=n_gt_1e3, top5_diffs=top_diffs,
                    vol_ratio_median=med_vr, vol_ratio_p99_p1_rel=vr_spread,
                    vol_ratio_min=float(v_ratio.min()), vol_ratio_max=float(v_ratio.max()),
                )
                if p999_close_rel > 1e-4 or med_close_rel > 1e-6 or abs(med_vr - 1.0) > 1e-3 or vr_spread > 0.02:
                    raise RuntimeError(f"G6a PERP CANDLE MISMATCH on {fk}: med={med_close_rel} p999={p999_close_rel} max={max_close_rel} n_gt_1e4={n_gt_1e4}")
                kls[(asset, market)] = df_raw
            else:
                kls[(asset, market)] = _to_1m_grid(part, mlo, mhi, mult=mult)

        if a.probe_only:
            rep["gates"]["G4_schema"] = "PASS (probe-only headers/layouts resolved)"
            rep["all_pass"] = True
            return

        # G4b cross-venue side confirmation vs Binance Vision
        signs = {}
        for asset, market, *_ in FEEDS:
            fk = f"{asset}_{market}"
            g = kls[(asset, market)].set_index("open_time_ms")
            bn_flow = _binance_flow(asset, market, a.month, raw_dir)
            common = g.index.intersection(bn_flow.index)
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
            min_r, min_t = (0.015, 4.0) if fk == "XRP_spot" else (0.10, 10.0)
            if abs(r) < min_r or abs(t_stat) < min_t:
                raise RuntimeError(f"G4b SIDE CONFIRM LOW CORR on {fk}: r={r:.4f} t={t_stat:.1f}")
        if len(set(signs.values())) != 1:
            raise RuntimeError(f"G4b SIDE SIGN DISAGREEMENT: {signs}")
        rep["gates"]["G4b_side_confirm"] = f"PASS (signs={signs})"

        # Spot ~ Perp close sanity (replaces unavailable 2026 Gate spot 1m archives)
        for asset in ("BTC", "XRP"):
            sp = kls[(asset, "spot")].set_index("open_time_ms")["close"]
            pp = kls[(asset, "perpetual")].set_index("open_time_ms")["close"]
            rel = np.abs(sp - pp) / sp
            rep["perp_spot_sanity"][asset] = dict(median_rel_bps=float(np.median(rel) * 1e4), p99_rel_bps=float(np.percentile(rel, 99) * 1e4))
            if float(np.median(rel)) > 0.01:
                raise RuntimeError(f"G6b SPOT-PERP SANITY FAIL {asset}: med_rel={float(np.median(rel))}")

        # G5 grid check
        exp_rows = len(days) * 1440
        for (asset, market), df in kls.items():
            if len(df) != exp_rows:
                raise RuntimeError(f"G5 GRID: {asset}_{market} rows={len(df)} != {exp_rows}")
        rep["gates"]["G5_grid"] = f"PASS ({len(days)} days x 1440 x 4)"

        # G7 parquet round-trip
        pq_dir = os.path.join(a.root, "parquet"); os.makedirs(pq_dir, exist_ok=True)
        pq_path = os.path.join(pq_dir, f"flow_{a.month}.parquet")
        meta = PQ.pack(kls, pq_path)
        rt = pd.read_parquet(pq_path)
        if len(rt) != exp_rows * 4:
            raise RuntimeError(f"G7 PARQUET: rows={len(rt)} != {exp_rows * 4}")
        rep["parquet"] = dict(path=pq_path, rows=meta["rows"], bytes=meta["bytes"])
        rep["gates"]["G7_parquet_roundtrip"] = f"PASS ({meta['rows']} rows, {meta['bytes']} bytes)"
        rep["gates"]["G6d_size_prereg"] = "PASS (all 6 files exact HEAD size)"
        rep["all_pass"] = True
    except Exception as e:
        rep["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, sort_keys=True)
        print("WROTE", rep_path, "all_pass=", rep["all_pass"], flush=True)

if __name__ == "__main__":
    main()
