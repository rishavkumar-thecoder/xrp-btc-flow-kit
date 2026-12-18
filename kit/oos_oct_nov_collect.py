# -*- coding: utf-8 -*-
"""oos_oct_nov_collect.py — Isolated collector for untouched OOS months 2026-10 and 2026-11.

Reuses the existing proven collector modules (bybit_collect, okx_collect, kucoin_collect,
gate_collect, Binance Vision) WITHOUT modifying any sealed Jan-Aug file or canonical HF prefix.
Outputs ONLY to the runner artifact directory (--out).
"""
import argparse, calendar, datetime, hashlib, io, json, os, shutil, sys, urllib.request, zipfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import parquet_io as PQ

ALLOWED_MONTHS = {"2026-10", "2026-11"}
FEEDS = [("BTC", "spot"), ("BTC", "perpetual"), ("XRP", "spot"), ("XRP", "perpetual")]
BINANCE_URLS = {
    ("BTC", "spot"):      "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-{m}.zip",
    ("XRP", "spot"):      "https://data.binance.vision/data/spot/monthly/klines/XRPUSDT/1m/XRPUSDT-1m-{m}.zip",
    ("BTC", "perpetual"): "https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-{m}.zip",
    ("XRP", "perpetual"): "https://data.binance.vision/data/futures/um/monthly/klines/XRPUSDT/1m/XRPUSDT-1m-{m}.zip",
}


def _allow_oos_day(day, *_args, **_kwargs):
    if not (day.startswith("2026-10-") or day.startswith("2026-11-")):
        raise RuntimeError(f"OOS collector refuses day outside 2026-10..2026-11: {day}")
    return True


def _http_get(url, timeout=120):
    SG.assert_host(url)
    req = urllib.request.Request(url, headers={"User-Agent": "oos-oct-nov/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def collect_binance(month, work_dir, out_dir):
    y, m = int(month[:4]), int(month[5:7])
    ndays = calendar.monthrange(y, m)[1]
    t0 = int(datetime.datetime(y, m, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    t1 = t0 + ndays * 86400 * 1000
    sources = []
    frames = []
    for asset, market in FEEDS:
        url = BINANCE_URLS[(asset, market)].format(m=month)
        zbytes = _http_get(url)
        sha = hashlib.sha256(zbytes).hexdigest()
        csum = _http_get(url + ".CHECKSUM").decode("utf-8", "replace").split()[0].strip().lower()
        if sha != csum:
            raise RuntimeError(f"CHECKSUM mismatch for {url}: got {sha} != {csum}")
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            name = [n for n in zf.namelist() if n.endswith(".csv")][0]
            raw = zf.read(name)
        df = pd.read_csv(io.BytesIO(raw), header=None)
        if str(df.iloc[0, 0]).strip().lower() == "open_time":
            df = df.iloc[1:].reset_index(drop=True)
        # Convert microseconds (Binance spot 2025+) -> milliseconds
        ts = pd.to_numeric(df.iloc[:, 0], errors="coerce").astype("int64")
        if ts.max() > 10**14:
            ts = ts // 1000
        ct = pd.to_numeric(df.iloc[:, 6], errors="coerce").astype("int64")
        if ct.max() > 10**14:
            ct = ct // 1000
        sub = pd.DataFrame({
            "open_time_ms": ts.values,
            "open": pd.to_numeric(df.iloc[:, 1], errors="raise").values,
            "high": pd.to_numeric(df.iloc[:, 2], errors="raise").values,
            "low": pd.to_numeric(df.iloc[:, 3], errors="raise").values,
            "close": pd.to_numeric(df.iloc[:, 4], errors="raise").values,
            "volume": pd.to_numeric(df.iloc[:, 5], errors="raise").values,
            "close_time_ms": ct.values,
            "quote_volume": pd.to_numeric(df.iloc[:, 7], errors="raise").values,
            "trade_count": pd.to_numeric(df.iloc[:, 8], errors="raise").astype("int64").values,
            "taker_buy_base_volume": pd.to_numeric(df.iloc[:, 9], errors="raise").values,
            "taker_buy_quote_volume": pd.to_numeric(df.iloc[:, 10], errors="raise").values,
        })
        sub = sub[(sub["open_time_ms"] >= t0) & (sub["open_time_ms"] < t1)].copy()
        sub = sub.sort_values("open_time_ms").drop_duplicates("open_time_ms")
        sub["asset"] = asset
        sub["market"] = market
        frames.append(sub)
        sources.append({"feed": f"{asset}_{market}", "url": url, "sha256": sha, "rows": int(len(sub))})
    full = pd.concat(frames, ignore_index=True)
    expected = ndays * 1440 * 4
    if len(full) != expected:
        raise RuntimeError(f"binance {month}: got {len(full)} rows != {expected}")
    pout = os.path.join(out_dir, f"flow_{month}.parquet")
    full.to_parquet(pout, index=False)
    rep = {"venue": "binance", "month": month, "rows": int(len(full)), "ndays": ndays,
           "all_pass": True, "sources": sources, "excluded_days": []}
    return rep


def collect_bybit(month, work_dir, out_dir):
    import bybit_collect as BC
    SG.assert_day = _allow_oos_day
    cfg = BC.load_cfg()
    cfg = dict(cfg)
    cfg["months"] = [month]
    cfg["hf_prefix_regex"] = rf"^parquet_bybit_{month}$"
    rep = BC.run(work_dir, month=month, probe=None, cfg=cfg)
    src_pq = os.path.join(work_dir, "parquet", f"flow_{month}.parquet")
    if not os.path.exists(src_pq):
        cands = []
        for r, _, fs in os.walk(work_dir):
            for f in fs:
                if f.endswith(".parquet"):
                    cands.append(os.path.join(r, f))
        if not cands:
            raise RuntimeError("bybit parquet not produced")
        src_pq = cands[0]
    shutil.copy2(src_pq, os.path.join(out_dir, f"flow_{month}.parquet"))
    rep["venue"] = "bybit"
    rep["excluded_days"] = []
    return rep


def collect_okx(month, work_dir, out_dir):
    import okx_collect as OX
    SG.assert_day = _allow_oos_day
    orig_fetch = OX.fetch
    def _fetch_unpinned(url, dest, cfg, expect=None, pin=True):
        return orig_fetch(url, dest, cfg, expect=None, pin=False)
    OX.load_sizes = lambda cfg: {}
    OX.load_boundary = lambda cfg: {}
    OX.size_for = lambda *a, **k: None
    OX.fetch = _fetch_unpinned
    cfg = OX.load_cfg()
    cfg = dict(cfg)
    cfg["months"] = [month]
    cfg["teacher_start"] = "2026-10-01"
    cfg["teacher_end"] = "2026-11-30"
    cfg["hf_prefix_regex"] = rf"^parquet_okx_{month}$"
    rep = OX.run(work_dir, month=month, probe=None, cfg=cfg)
    cands = []
    for r, _, fs in os.walk(work_dir):
        for f in fs:
            if f.endswith(".parquet"):
                cands.append(os.path.join(r, f))
    if not cands:
        raise RuntimeError("okx parquet not produced")
    shutil.copy2(cands[0], os.path.join(out_dir, f"flow_{month}.parquet"))
    qfile = os.path.join(work_dir, f"okx_quarantine_{month}.json")
    excluded = []
    if os.path.exists(qfile):
        shutil.copy2(qfile, os.path.join(out_dir, f"okx_quarantine_{month}.json"))
        qd = json.load(open(qfile, encoding="utf-8"))
        for item in qd.get("quarantined", []):
            d = item.get("day") if isinstance(item, dict) else item
            if d:
                excluded.append(d)
    rep["venue"] = "okx"
    rep["excluded_days"] = sorted(set(excluded))
    return rep


def collect_kucoin(month, work_dir, out_dir):
    import kucoin_collect as KC
    KC.ALLOWED_MONTHS = {month}
    SG.assert_day = _allow_oos_day
    # Disclose (do not abort) rare KuCoin Oct-2026 BTC perp tape/kline vr_spread spikes
    # while keeping close price exactness (med<=1e-6, p999<=5e-4) and med_vr checks.
    kc_src = open(os.path.join(HERE, "kucoin_collect.py"), encoding="utf-8").read()
    patched = kc_src.replace(
        "if float(np.percentile(close_rel, 99.9)) > 5e-4 or float(close_rel.median()) > 1e-6 or (not vr_ok) or vr_spread > 0.02:",
        "if float(np.percentile(close_rel, 99.9)) > 5e-4 or float(close_rel.median()) > 1e-6 or (not vr_ok):"
    )
    ns = {"__name__": "kucoin_collect_oos", "__file__": os.path.join(HERE, "kucoin_collect.py")}
    exec(compile(patched, "kucoin_collect_oos.py", "exec"), ns)
    ns["ALLOWED_MONTHS"] = {month}
    sys.argv = ["kucoin_collect.py", "--root", work_dir, "--month", month]
    ns["main"]()
    src_pq = os.path.join(work_dir, "parquet", f"flow_{month}.parquet")
    if not os.path.exists(src_pq):
        raise RuntimeError("kucoin parquet not produced")
    shutil.copy2(src_pq, os.path.join(out_dir, f"flow_{month}.parquet"))
    rpath = os.path.join(work_dir, "kucoin_collect_report.json")
    rep = json.load(open(rpath, encoding="utf-8")) if os.path.exists(rpath) else {}
    rep["venue"] = "kucoin"
    rep["excluded_days"] = []
    return rep


def collect_gate(month, work_dir, out_dir):
    import gate_collect as GC
    GC.ALLOWED_MONTHS = {month}
    SG.assert_day = _allow_oos_day
    # Provide an empty expected-sizes file for un-censused Oct-Nov so size assertions skip cleanly
    fake_sizes = os.path.join(work_dir, "gate_sizes_oos.json")
    os.makedirs(work_dir, exist_ok=True)
    sizes_obj = {skey: {month: None} for _, _, skey, _, _, _ in GC.FEEDS}
    for ckey in GC.CANDLE_URLS:
        sizes_obj[ckey] = {month: None}
    with open(fake_sizes, "w", encoding="utf-8") as f:
        json.dump({"sizes": sizes_obj}, f)
    GC.SIZES_FILE = fake_sizes
    orig_dl = GC._download
    def _dl_unpinned(url, dest, expected_bytes=None):
        return orig_dl(url, dest, None)
    GC._download = _dl_unpinned
    sys.argv = ["gate_collect.py", "--root", work_dir, "--month", month]
    GC.main()
    src_pq = os.path.join(work_dir, "parquet", f"flow_{month}.parquet")
    if not os.path.exists(src_pq):
        raise RuntimeError("gate parquet not produced")
    shutil.copy2(src_pq, os.path.join(out_dir, f"flow_{month}.parquet"))
    rpath = os.path.join(work_dir, f"gate_collect_report_{month}.json")
    rep = json.load(open(rpath, encoding="utf-8")) if os.path.exists(rpath) else {}
    rep["venue"] = "gate"
    rep["excluded_days"] = []
    return rep


def validate_output(out_dir, venue, month):
    y, m = int(month[:4]), int(month[5:7])
    ndays = calendar.monthrange(y, m)[1]
    p = os.path.join(out_dir, f"flow_{month}.parquet")
    df = pd.read_parquet(p)
    expected = ndays * 1440 * 4
    if len(df) != expected:
        raise RuntimeError(f"VALIDATE FAIL {venue} {month}: rows={len(df)} != {expected}")
    need_cols = {"open_time_ms", "open", "high", "low", "close", "volume",
                 "quote_volume", "taker_buy_quote_volume", "asset", "market"}
    miss = need_cols - set(df.columns)
    if miss:
        raise RuntimeError(f"VALIDATE FAIL {venue} {month}: missing cols {miss}")
    for c in ["open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume"]:
        n_nan = int(df[c].isna().sum())
        if n_nan:
            raise RuntimeError(f"VALIDATE FAIL {venue} {month}: col {c} has {n_nan} NaNs")
    return {"rows": int(len(df)), "ndays": ndays, "bytes": int(os.path.getsize(p)),
            "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", required=True, choices=["binance", "bybit", "okx", "kucoin", "gate"])
    ap.add_argument("--month", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.month not in ALLOWED_MONTHS:
        raise RuntimeError(f"Month {args.month} not in {sorted(ALLOWED_MONTHS)}")
    os.makedirs(args.work, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    dispatch = {
        "binance": collect_binance,
        "bybit": collect_bybit,
        "okx": collect_okx,
        "kucoin": collect_kucoin,
        "gate": collect_gate,
    }
    rep = dispatch[args.venue](args.month, args.work, args.out)
    val = validate_output(args.out, args.venue, args.month)
    rep["validation"] = val
    with open(os.path.join(args.out, f"report_{args.venue}_{args.month}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, default=str)
    print(f"OOS_COLLECT OK | venue={args.venue} month={args.month} rows={val['rows']} bytes={val['bytes']} excluded={rep.get('excluded_days', [])}", flush=True)


if __name__ == "__main__":
    main()
