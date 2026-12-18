# -*- coding: utf-8 -*-
"""kucoin_collect.py — KUCOIN_KUCOIN5_COLLECTION_R1 (BTC/XRP spot + USDT-perp, daily .zip).

DATA-ONLY lane. Engine frozen & never imported for testing. Sealed tail Sep-Nov refused.
Output: exact 11-column parquet_io.COLS keyed by (asset, market) -> data_kucoin/parquet/flow_YYYY-MM.parquet.
Report is ALWAYS written (even on failure) so a probe run delivers full schema diagnostics.
"""
import argparse, calendar, datetime, hashlib, io, json, os, sys, urllib.request, zipfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import parquet_io as PQ

ENGINE = os.path.join(os.path.dirname(HERE), "engine", "analyze_locked.py")
ALLOWED_HOSTS = {"historical-data.kucoin.com", "data.binance.vision"}
ALLOWED_MONTHS = {f"2026-{m:02d}" for m in range(1, 9)}

FEEDS = [
    ("BTC", "spot",
     "https://historical-data.kucoin.com/data/spot/daily/trades/BTCUSDT/BTCUSDT-trades-{d}.zip",
     "https://historical-data.kucoin.com/data/spot/daily/klines/BTCUSDT/1m/BTCUSDT-1m-{d}.zip"),
    ("XRP", "spot",
     "https://historical-data.kucoin.com/data/spot/daily/trades/XRPUSDT/XRPUSDT-trades-{d}.zip",
     "https://historical-data.kucoin.com/data/spot/daily/klines/XRPUSDT/1m/XRPUSDT-1m-{d}.zip"),
    ("BTC", "perpetual",
     "https://historical-data.kucoin.com/data/futures/daily/trades/BTCUSDTM/BTCUSDTM-trades-{d}.zip",
     "https://historical-data.kucoin.com/data/futures/daily/klines/BTCUSDTM/1m/BTCUSDTM-1m-{d}.zip"),
    ("XRP", "perpetual",
     "https://historical-data.kucoin.com/data/futures/daily/trades/XRPUSDTM/XRPUSDTM-trades-{d}.zip",
     "https://historical-data.kucoin.com/data/futures/daily/klines/XRPUSDTM/1m/XRPUSDTM-1m-{d}.zip"),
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

def _download(url, dest):
    _check_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "kucoin5-collector/1.0"})
    h = hashlib.sha256(); n = 0
    with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
        _check_url(r.geturl())
        while True:
            buf = r.read(1 << 20)
            if not buf: break
            f.write(buf); h.update(buf); n += len(buf)
    return n, h.hexdigest()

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
    if med > 1e17:   return (a / 1e6).astype("int64")      # nanoseconds
    if med > 1e14:   return (a / 1e3).astype("int64")      # microseconds
    if med > 1e11:   return a.astype("int64")              # milliseconds
    if med > 1e8:    return np.floor(a * 1000.0).astype("int64")  # seconds
    raise RuntimeError(f"G4 TS UNIT: unexpected median timestamp {med}")

def _has_header(first_line):
    toks = [t.strip().lower() for t in first_line.split(",")]
    return any(any(ch.isalpha() for ch in t) and t not in ("buy", "sell", "b", "s") for t in toks[:3])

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

def _detect_trade_cols(zp):
    nm, head = _peek_zip_csv(zp, 5)
    has_hdr = _has_header(head[0])
    with zipfile.ZipFile(zp) as zf:
        probe = pd.read_csv(zf.open(nm), header=0 if has_hdr else None, nrows=500, low_memory=False)
    cols = [str(c).strip().lower() for c in probe.columns]
    if has_hdr:
        def pick(names):
            for n in names:
                if n in cols: return probe.columns[cols.index(n)]
            raise RuntimeError(f"G4 LAYOUT trades missing {names} in {cols} head={head}")
        t_col = pick(["time", "timestamp", "ts", "trade_time", "create_time", "transact_time", "created_at"])
        p_col = pick(["price", "px"])
        q_col = pick(["size", "qty", "quantity", "amount", "volume", "vol"])
        s_col = pick(["side", "taker_side", "direction"])
    else:
        raise RuntimeError(f"G4 LAYOUT headerless trades not yet mapped: head={head}")
    info = dict(csv=nm, has_header=has_hdr, columns=cols, head=head,
                dtypes={str(k): str(v) for k, v in probe.dtypes.items()},
                mapping=dict(t=str(t_col), p=str(p_col), q=str(q_col), side=str(s_col)))
    return t_col, p_col, q_col, s_col, has_hdr, info

def _parse_trades_zip(zp, t_col, p_col, q_col, s_col, has_hdr, dlo, dhi, row_base):
    with zipfile.ZipFile(zp) as zf:
        nm = next(x for x in zf.namelist() if x.endswith(".csv"))
        df = pd.read_csv(zf.open(nm), header=0 if has_hdr else None, low_memory=False)
    if len(df) == 0:
        return None, 0
    ts_raw = df[t_col]
    if ts_raw.dtype == object and str(ts_raw.iloc[0]).count("-") >= 2:
        ts = pd.to_datetime(ts_raw, utc=True).astype("int64").to_numpy() // 10**6
    else:
        ts = _to_ms(pd.to_numeric(ts_raw, errors="raise").to_numpy())
    px = pd.to_numeric(df[p_col], errors="raise").to_numpy(dtype="float64")
    qty = pd.to_numeric(df[q_col], errors="raise").to_numpy(dtype="float64")
    s = df[s_col].astype(str).str.strip().str.lower().to_numpy()
    uniq = set(np.unique(s))
    if not (uniq <= {"buy", "sell", "b", "s", "1", "2"}):
        raise RuntimeError(f"G4 SIDE: unexpected side values {sorted(uniq)[:10]}")
    is_buy = np.isin(s, ["buy", "b", "1"])
    good = np.isfinite(px) & np.isfinite(qty) & (px > 0) & (qty >= 0)
    if not good.all():
        n_bad = int((~good).sum())
        bad_sample = df.loc[~good, [t_col, p_col, q_col, s_col]].head(5).to_dict(orient="records")
        if n_bad > max(20, int(0.001 * len(df))):
            raise RuntimeError(f"G4 VALUES: {n_bad}/{len(df)} bad price/qty rows sample={bad_sample}")
        print(f"WARN G4 DROPPED {n_bad}/{len(df)} bad rows in {os.path.basename(zp)}: {bad_sample}", flush=True)
        ts, px, qty, is_buy = ts[good], px[good], qty[good], is_buy[good]
        df = df.loc[good]
    if (ts < dlo).any() or (ts >= dhi).any():
        raise RuntimeError(f"G4 SCOPE: rows outside day [{dlo}, {dhi}): min={int(ts.min())} max={int(ts.max())}")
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
    return part, len(df)

def _parse_kline_zip(zp):
    nm, head = _peek_zip_csv(zp, 4)
    has_hdr = _has_header(head[0])
    with zipfile.ZipFile(zp) as zf:
        df = pd.read_csv(zf.open(nm), header=0 if has_hdr else None, low_memory=False)
    cols = [str(c).strip().lower() for c in df.columns]
    if has_hdr:
        def pick(names):
            for n in names:
                if n in cols: return df.columns[cols.index(n)]
            raise RuntimeError(f"G4 LAYOUT kline missing {names} in {cols} head={head}")
        t_raw = df[pick(["time", "timestamp", "open_time", "ts", "date"])]
        if t_raw.dtype == object and str(t_raw.iloc[0]).count("-") >= 2:
            t = pd.to_datetime(t_raw, utc=True).astype("int64").to_numpy() // 10**6
        else:
            t = _to_ms(pd.to_numeric(t_raw).to_numpy())
        o = pd.to_numeric(df[pick(["open", "o"])]).to_numpy(dtype="float64")
        h = pd.to_numeric(df[pick(["high", "h"])]).to_numpy(dtype="float64")
        l = pd.to_numeric(df[pick(["low", "l"])]).to_numpy(dtype="float64")
        c = pd.to_numeric(df[pick(["close", "c"])]).to_numpy(dtype="float64")
        v = pd.to_numeric(df[pick(["volume", "vol", "v", "size", "amount"])]).to_numpy(dtype="float64")
    else:
        t = _to_ms(pd.to_numeric(df.iloc[:, 0]).to_numpy())
        o = pd.to_numeric(df.iloc[:, 1]).to_numpy(dtype="float64")
        c = pd.to_numeric(df.iloc[:, 2]).to_numpy(dtype="float64")
        h = pd.to_numeric(df.iloc[:, 3]).to_numpy(dtype="float64")
        l = pd.to_numeric(df.iloc[:, 4]).to_numpy(dtype="float64")
        v = pd.to_numeric(df.iloc[:, 5]).to_numpy(dtype="float64")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=t), head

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
    a = ap.parse_args()

    os.makedirs(a.root, exist_ok=True)
    raw_dir = os.path.join(a.root, "raw"); os.makedirs(raw_dir, exist_ok=True)
    rep_path = os.path.join(a.root, "kucoin_collect_report.json")
    rep = dict(lane="KUCOIN_KUCOIN5_COLLECTION_R1", month=a.month, probe_only=a.probe_only,
               all_pass=False, gates={}, source_totals={}, layouts={}, candle_cmp={}, side_confirm={}, perp_spot_sanity={})

    try:
        if a.month not in ALLOWED_MONTHS:
            raise RuntimeError(f"G2 SCOPE: month {a.month} outside allowed 2026-01..2026-08")
        cfg = SG.load_config()
        rep["gates"]["G1_engine_sha"] = SG.assert_engine(ENGINE, cfg)
        mlo, mhi, days = month_bounds_ms(a.month)
        rep["days"] = len(days)
        for d in days: SG.assert_day(d, None, cfg)
        rep["gates"]["G2_scope"] = f"PASS ({len(days)} UTC days, teacher only)"
        rep["gates"]["G3_allowlist"] = "PASS (historical-data.kucoin.com + data.binance.vision)"

        if a.probe_only:
            pd_day = "2026-01-05"
            for asset, market, tpat, kpat in FEEDS:
                fk = f"{asset}_{market}"
                tz = os.path.join(raw_dir, f"{fk}_t.zip")
                nb, sha = _download(tpat.format(d=pd_day), tz)
                _, _, _, _, _, info = _detect_trade_cols(tz)
                info["bytes"] = nb; info["sha256"] = sha
                os.remove(tz)
                kz = os.path.join(raw_dir, f"{fk}_k.zip")
                kb, ksha = _download(kpat.format(d=pd_day), kz)
                knm, khead = _peek_zip_csv(kz, 4)
                info["kline_csv"] = knm; info["kline_head"] = khead; info["kline_bytes"] = kb; info["kline_sha256"] = ksha
                os.remove(kz)
                rep["layouts"][fk] = info
            rep["gates"]["G4_schema"] = "PASS (probe-only 2026-01-05 trade+kline headers resolved)"
            rep["all_pass"] = True
            return

        kls = {}
        for asset, market, tpat, kpat in FEEDS:
            fk = f"{asset}_{market}"
            merged = None; row_base = 0; total_rows = 0; tot_tbytes = 0; tot_kbytes = 0
            cand_parts = []
            cols_info = None
            for d in days:
                y, m, dd = int(d[:4]), int(d[5:7]), int(d[8:10])
                dlo = int(datetime.datetime(y, m, dd, tzinfo=datetime.timezone.utc).timestamp() * 1000)
                dhi = dlo + 86400000
                tz = os.path.join(raw_dir, f"{fk}_{d}_t.zip")
                nb, _ = _download(tpat.format(d=d), tz); tot_tbytes += nb
                if cols_info is None:
                    t_col, p_col, q_col, s_col, has_hdr, info = _detect_trade_cols(tz)
                    cols_info = (t_col, p_col, q_col, s_col, has_hdr)
                    rep["layouts"][fk] = info
                part, nr = _parse_trades_zip(tz, *cols_info, dlo, dhi, row_base)
                os.remove(tz)
                merged = _merge(merged, part)
                row_base += nr; total_rows += nr

                kz = os.path.join(raw_dir, f"{fk}_{d}_k.zip")
                kb, _ = _download(kpat.format(d=d), kz); tot_kbytes += kb
                ck, chead = _parse_kline_zip(kz)
                os.remove(kz)
                cand_parts.append(ck)

            rep["layouts"][fk]["total_rows"] = int(total_rows)
            rep["source_totals"][fk] = dict(trade_bytes=tot_tbytes, kline_bytes=tot_kbytes, days=len(days))
            df_raw = _to_1m_grid(merged, mlo, mhi)
            cand = pd.concat(cand_parts).sort_index()
            cand = cand[~cand.index.duplicated(keep="last")]
            idx_d = df_raw.set_index("open_time_ms")
            common = idx_d.index.intersection(cand.index)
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
            if float(np.percentile(close_rel, 99.9)) > 5e-4 or float(close_rel.median()) > 1e-6 or (not vr_ok) or vr_spread > 0.02:
                raise RuntimeError(f"G6a CANDLE MISMATCH on {fk}: med={float(close_rel.median())} p999={float(np.percentile(close_rel,99.9))} med_vr={med_vr} vr_sp={vr_spread}")
            kls[(asset, market)] = df_raw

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
            if abs(r) < 0.05 or abs(t_stat) < 10.0:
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

        pq_dir = os.path.join(a.root, "parquet"); os.makedirs(pq_dir, exist_ok=True)
        pq_path = os.path.join(pq_dir, f"flow_{a.month}.parquet")
        meta = PQ.pack(kls, pq_path)
        rt = pd.read_parquet(pq_path)
        if len(rt) != exp_rows * 4:
            raise RuntimeError(f"G7 PARQUET: rows={len(rt)} != {exp_rows * 4}")
        rep["parquet"] = dict(path=pq_path, rows=meta["rows"], bytes=meta["bytes"])
        rep["gates"]["G7_parquet_roundtrip"] = f"PASS ({meta['rows']} rows, {meta['bytes']} bytes)"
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
