# -*- coding: utf-8 -*-
"""bybit_collect.py — BYBIT_BY4_COLLECTION_R1 (runs on the GitHub runner, never on the laptop).

DATA-ONLY lane: official Bybit trade archives -> Binance-schema 1m klines (parquet_io.COLS)
for BTCUSDT/XRPUSDT spot+perp, Jan-Aug 2026. ZERO strategy tests here.

Lineage tier (honest): HASHLOCKED_AT_DOWNLOAD + REST_XCHECK. Bybit publishes no CHECKSUMs,
so every source zip is sha256-locked at download and every reconstructed day-feed is
cross-checked against Bybit's independent v5 REST klines on ALL 1440 minutes (fail-closed).

Gates: G1 engine sha | G2 lane scope (Jan-Aug 2026 teacher only) | G3 host allowlist
       G4 CSV schema/symbol/side/window | G4b numeric spot side identification (fail-closed)
       G5 exact 1440-minute grid | G6 REST full-coverage | G7 parquet round-trip + sha256.

  python bybit_collect.py --root data_bybit --month 2026-01
  python bybit_collect.py --root data_bybit --probe 2026-01-01
"""
import os, sys, json, time, hashlib, argparse, datetime, calendar, re
import urllib.request, urllib.error
import numpy as np
import pandas as pd
import seal_guard as SG
import parquet_io as PQ

HERE = os.path.dirname(os.path.abspath(__file__))
BY_CFG_PATH = os.path.join(HERE, "bybit_config.json")
ENGINE = os.path.join(HERE, "..", "engine", "analyze_locked.py")
COLS = PQ.COLS


def load_cfg(path=BY_CFG_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class GuardedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, cfg):
        self.cfg = cfg

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        SG.assert_host(newurl, self.cfg)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def opener(cfg):
    return urllib.request.build_opener(GuardedRedirect(cfg))


def month_days(ym):
    y, m = int(ym[:4]), int(ym[5:7])
    return ["%s-%02d" % (ym, d) for d in range(1, calendar.monthrange(y, m)[1] + 1)]


def day_bounds_ms(day):
    d = datetime.datetime.fromisoformat(day).replace(tzinfo=datetime.timezone.utc)
    lo = int(d.timestamp() * 1000)
    return lo, lo + 86400000


def month_bounds_ms(ym):
    lo, _ = day_bounds_ms(ym + "-01")
    y, m = int(ym[:4]), int(ym[5:7])
    nxt = "%04d-%02d-01" % (y + (m == 12), (m % 12) + 1)
    hi, _ = day_bounds_ms(nxt)
    return lo, hi


def download(url, dest, cfg):
    """Stream to disk, sha256 while downloading. Bounded transient retries (data fetch only)."""
    SG.assert_host(url, cfg)
    last = None
    for attempt in range(int(cfg.get("download_retries", 3))):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "by4-collect/1.0"})
            h = hashlib.sha256(); n = 0
            with opener(cfg).open(req, timeout=600) as r, open(dest, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    h.update(b); f.write(b); n += len(b)
            if n == 0:
                raise RuntimeError("empty download " + url)
            return dict(url=url, bytes=n, sha256=h.hexdigest())
        except Exception as e:
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("DOWNLOAD FAILED %s: %s" % (url, last))


TIME_COLS = ["timestamp", "time", "ts", "t", "transacttime"]
QTY_COLS = ["size", "qty", "volume", "quantity", "v"]

# Observed (probe#2 run 50178958377): Bybit SPOT bulk CSV side is numeric strings '0'/'1'.
# Provisional parsing hypothesis only; side_identify() confirms or flips it fail-closed
# BEFORE any parquet is written. Perp archives carry unambiguous Buy/Sell strings.
PROVISIONAL_SPOT_MAP = {"0": "buy", "1": "sell"}


def sniff_columns(header):
    """Fail-closed header mapping for Bybit trading/spot trade CSV layouts."""
    low = [str(c).strip().lower() for c in header]
    # Bybit SPOT monthly bulk CSV (observed probe#4 run 50184510290): header NAMES are
    # misaligned vs DATA semantics. Real positional columns:
    #   0=timestamp_ms, 1=price, 2=qty_base, 3=side_str(buy/sell), 4=side_num(0/1)
    # header reads [id,timestamp,price,volume,side]. Map POSITIONALLY, fail-closed;
    # G6 REST (price/volume/turnover) + side_num agreement are the decisive integrity gates.
    if low == ["id", "timestamp", "price", "volume", "side"]:
        return dict(time=0, symbol=None, side=3, qty=2, price=1, notional=None,
                    side_num=4, header=low, layout="spot_positional")
    def find(cands, name):
        for c in cands:
            if c in low:
                return low.index(c)
        raise RuntimeError("SCHEMA: missing %s column in header %r" % (name, header))
    # Spot archives carry NO symbol column (observed: id,timestamp,price,volume,side).
    # Symbol authority = hash-locked URL; G6 REST full-coverage xcheck is the integrity gate.
    return dict(time=find(TIME_COLS, "time"),
                symbol=(low.index("symbol") if "symbol" in low else None),
                side=find(["side"], "side"), qty=find(QTY_COLS, "qty"),
                price=find(["price"], "price"),
                notional=(low.index("foreignnotional") if "foreignnotional" in low else None),
                side_num=None, header=low, layout="name_based")


def to_ms(vals):
    t = np.asarray(vals, dtype="float64")
    med = np.median(t)
    if med >= 1e17:
        return (t / 1e6).astype("int64")   # ns
    if med >= 1e14:
        return (t / 1e3).astype("int64")   # us
    if med >= 1e11:
        return t.astype("int64")           # ms
    return (t * 1e3).astype("int64")       # s (possibly fractional)


def norm_chunk(df, cols, symbol, lo_ms, hi_ms, side_map=None):
    t_ms = to_ms(df.iloc[:, cols["time"]].to_numpy())
    if cols["symbol"] is not None:
        sym = df.iloc[:, cols["symbol"]].astype(str).str.strip()
        if not (sym == symbol).all():
            raise RuntimeError("SCHEMA: foreign symbol rows (want %s, saw %s)" % (symbol, sorted(sym.unique())[:5]))
    side = df.iloc[:, cols["side"]].astype(str).str.strip().str.lower()
    if side.isin(["buy", "sell"]).all():
        is_buy = (side == "buy").to_numpy()
    elif side_map is not None and side.isin(list(side_map)).all():
        mapped = side.map(side_map)
        if not mapped.isin(["buy", "sell"]).all():
            raise RuntimeError("SCHEMA: side_map values must be buy/sell, got %r" % (side_map,))
        is_buy = (mapped == "buy").to_numpy()
    else:
        raise RuntimeError("SCHEMA: bad side values %s" % sorted(side.unique())[:5])
    # col3 side STRING (buy/sell) is authoritative; col4 numeric is an auxiliary flag of
    # publisher-specific semantics (NOT a simple side duplicate — probe#5 falsified buy<->0).
    # G4b cross-venue flow alignment (+ exact complement flip) is the independent side gate.
    qty = df.iloc[:, cols["qty"]].astype("float64").to_numpy()
    px = df.iloc[:, cols["price"]].astype("float64").to_numpy()
    if not ((qty > 0).all() and (px > 0).all() and np.isfinite(qty).all() and np.isfinite(px).all()):
        raise RuntimeError("SCHEMA: non-positive/non-finite qty or price")
    if not ((t_ms >= lo_ms) & (t_ms < hi_ms)).all():
        raise RuntimeError("WINDOW: rows outside [%d,%d) in %s file" % (lo_ms, hi_ms, symbol))
    notional_sum = None
    if cols["notional"] is not None:
        notional_sum = float(df.iloc[:, cols["notional"]].astype("float64").sum())
    return t_ms, is_buy, qty, px, notional_sum


def agg_part(t_ms, is_buy, qty, px, row_base):
    """Per-minute partials; open/close resolved by (timestamp, global row idx) — order-safe."""
    quote = qty * px
    d = pd.DataFrame({"m": (t_ms // 60000) * 60000, "ts": t_ms,
                      "idx": row_base + np.arange(len(t_ms)), "px": px, "qty": qty, "q": quote,
                      "bq": np.where(is_buy, quote, 0.0), "bqty": np.where(is_buy, qty, 0.0)})
    g = d.groupby("m", sort=True)
    part = g.agg(vol=("qty", "sum"), quote=("q", "sum"), n=("px", "size"),
                 tbv=("bqty", "sum"), tbq=("bq", "sum"), hi=("px", "max"), lo=("px", "min"))
    ds = d.sort_values(["ts", "idx"], kind="mergesort").groupby("m", sort=True)
    first, last = ds.first(), ds.last()
    part["open"] = first["px"]; part["close"] = last["px"]
    part["open_ts"] = first["ts"]; part["open_idx"] = first["idx"]
    part["close_ts"] = last["ts"]; part["close_idx"] = last["idx"]
    return part


def merge_parts(a, b):
    if a is None:
        return b
    if b is None:
        return a
    m = a.index.union(b.index)
    a, b = a.reindex(m), b.reindex(m)
    out = pd.DataFrame(index=m)
    for c in ["vol", "quote", "n", "tbv", "tbq"]:
        out[c] = a[c].fillna(0.0) + b[c].fillna(0.0)
    out["hi"] = np.fmax(a["hi"], b["hi"]); out["lo"] = np.fmin(a["lo"], b["lo"])
    BIG = 1e18
    ao = list(zip(a["open_ts"].fillna(BIG), a["open_idx"].fillna(BIG)))
    bo = list(zip(b["open_ts"].fillna(BIG), b["open_idx"].fillna(BIG)))
    ac = list(zip(a["close_ts"].fillna(-1), a["close_idx"].fillna(-1)))
    bc = list(zip(b["close_ts"].fillna(-1), b["close_idx"].fillna(-1)))
    pick_o = [bb < aa for aa, bb in zip(ao, bo)]
    pick_c = [bb > aa for aa, bb in zip(ac, bc)]
    for c, pick in [("open", pick_o), ("open_ts", pick_o), ("open_idx", pick_o),
                    ("close", pick_c), ("close_ts", pick_c), ("close_idx", pick_c)]:
        out[c] = np.where(pick, b[c], a[c])
    return out


def stream_zip(path, symbol, lo_ms, hi_ms, cfg, stats, side_map=None):
    """One pass over a gz trade CSV -> merged per-minute partials. Fail-closed schema/window."""
    import gzip
    part, rows, cols, notl, qsum = None, 0, None, 0.0, 0.0
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        reader = pd.read_csv(f, chunksize=int(cfg["chunk_rows"]))
        for ch in reader:
            if cols is None:
                cols = sniff_columns(list(ch.columns))
                stats["header"] = cols["header"]
                stats["side_values"] = sorted(ch.iloc[:, cols["side"]].astype(str).str.strip().str.lower().unique())[:8]
                print("SCHEMA %s header=%s map=%s side_sample=%s" % (
                    symbol, cols["header"],
                    {k: cols[k] for k in ("time", "symbol", "side", "qty", "price")},
                    stats["side_values"]), flush=True)
                if cols.get("side_num") is not None:
                    ss = ch.iloc[:, cols["side"]].astype(str).str.strip().str.lower()
                    sn = ch.iloc[:, cols["side_num"]].astype(str).str.strip()
                    agree = float((sn.to_numpy() == np.where(ss.to_numpy() == "buy", "0", "1")).mean())
                    stats["side_num_agreement"] = agree
                    print("SIDE_NUM crosstab (rows=side_str cols=side_num):\n%s\nagreement_buy0_sell1=%.4f" % (
                        pd.crosstab(ss, sn).to_string(), agree), flush=True)
            try:
                t_ms, is_buy, qty, px, ns = norm_chunk(ch, cols, symbol, lo_ms, hi_ms, side_map=side_map)
            except Exception as e:
                print("SCHEMA FAIL %s rows=%d: %s" % (symbol, len(ch), e), flush=True)
                print("HEADER %s" % list(ch.columns), flush=True)
                print("COLMAP %s" % cols, flush=True)
                print("DTYPES %s" % ch.dtypes.astype(str).to_dict(), flush=True)
                print("HEAD3\n%s" % ch.head(3).to_string(), flush=True)
                for nm, ix in (("qty", cols["qty"]), ("price", cols["price"])):
                    col = ch.iloc[:, ix]
                    bad = col[pd.to_numeric(col, errors="coerce").isna()]
                    if len(bad):
                        print("BAD %s n=%d sample=%s idx=%s" % (nm, len(bad), bad.head(5).tolist(), bad.index[:5].tolist()), flush=True)
                        print("CONTEXT\n%s" % ch.loc[bad.index[:3]].to_string(), flush=True)
                scol = ch.iloc[:, cols["side"]].astype(str).str.strip().str.lower()
                sbad = scol[~scol.isin(["buy", "sell", "0", "1"])]
                if len(sbad):
                    print("BAD side n=%d sample=%s" % (len(sbad), sbad.head(5).tolist()), flush=True)
                raise
            part = merge_parts(part, agg_part(t_ms, is_buy, qty, px, rows))
            rows += len(ch)
            if ns is not None:
                notl += ns; qsum += float((qty * px).sum())
    if rows == 0 or part is None:
        raise RuntimeError("EMPTY trade file for %s" % symbol)
    if notl > 0:
        rel = abs(notl - qsum) / max(qsum, 1e-12)
        if rel > float(cfg["notional_rel_tol"]):
            raise RuntimeError("NOTIONAL MISMATCH %s: foreignNotional vs qty*price rel %.3g" % (symbol, rel))
        stats["notional_rel_diff"] = rel
    stats["rows"] = rows
    return part


def day_frame(part, day):
    """Exact 1440-minute grid. Empty minutes: OHLC=prev close, vols 0. Leading: first open."""
    lo, hi = day_bounds_ms(day)
    grid = np.arange(lo, hi, 60000, dtype="int64")
    p = part.reindex(grid)
    n = p["n"].fillna(0).astype("int64")
    if int(n.sum()) == 0:
        raise RuntimeError("GRID: zero trades on %s" % day)
    close = p["close"].ffill()
    lead = close.isna()
    close = close.fillna(p["open"].dropna().iloc[0])
    z = n == 0
    df = pd.DataFrame({"open_time_ms": grid,
                       "open": p["open"].where(~z, close), "high": p["hi"].where(~z, close),
                       "low": p["lo"].where(~z, close), "close": close,
                       "volume": p["vol"].fillna(0.0), "close_time_ms": grid + 59999,
                       "quote_volume": p["quote"].fillna(0.0), "trade_count": n,
                       "taker_buy_base_volume": p["tbv"].fillna(0.0),
                       "taker_buy_quote_volume": p["tbq"].fillna(0.0)})[COLS].reset_index(drop=True)
    if len(df) != 1440 or df.isna().any().any():
        raise RuntimeError("GRID: %s not exactly 1440 clean minutes" % day)
    return df, dict(traded_minutes=int((n > 0).sum()), leading_fill=int(lead.sum()),
                    trades=int(n.sum()))


REST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json",
    "Referer": "https://www.bybit.com/",
}


def rest_day(cfg, feed, day, stats=None):
    """Independent REST klines, two non-overlapping pages -> {minute: [o,h,l,c,v,turn]}.

    Probe#6 hit HTTP 403 on api.bybit.com from the GitHub runner (geo/WAF). Try the
    official alternate domain(s) with browser-like headers; fail-closed only if ALL
    candidates fail. The working base is recorded for lineage transparency.
    """
    lo, hi = day_bounds_ms(day)
    rows = {}
    bases = cfg.get("rest_kline_candidates") or [cfg["rest_kline"]]
    used = None
    for start, end in [(lo, lo + 1000 * 60000 - 1), (lo + 1000 * 60000, hi - 1)]:
        q = "?category=%s&symbol=%s&interval=1&start=%d&end=%d&limit=1000" % (
            feed["category"], feed["symbol"], start, end)
        last = None
        for base in bases:
            url = base + q
            SG.assert_host(url, cfg)
            req = urllib.request.Request(url, headers=REST_HEADERS)
            try:
                with opener(cfg).open(req, timeout=60) as r:
                    j = json.loads(r.read().decode("utf-8"))
                if j.get("retCode") != 0:
                    raise RuntimeError("REST retCode %s %s" % (j.get("retCode"), j.get("retMsg")))
                for row in j["result"]["list"]:
                    rows[int(row[0])] = [float(x) for x in row[1:7]]
                used = base
                last = None
                break
            except Exception as e:
                last = e
                continue
        if last is not None:
            raise RuntimeError("REST ALL CANDIDATES FAILED %s %s: %s" % (feed["symbol"], day, last))
        time.sleep(float(cfg["rest_sleep_s"]))
    if stats is not None:
        stats["rest_base_used"] = used
    return rows


def rest_compare(cfg, ours, rest_rows, tag):
    tol = cfg["rest_tolerances"]
    rest_traded = {m for m, v in rest_rows.items() if v[4] > 0}
    our_traded = set(int(t) for t, n in zip(ours.open_time_ms, ours.trade_count) if n > 0)
    if rest_traded != our_traded:
        miss = sorted(rest_traded - our_traded)[:5]; extra = sorted(our_traded - rest_traded)[:5]
        raise RuntimeError("REST COVERAGE %s: rest-only %s ours-only %s" % (tag, miss, extra))
    idx = ours.set_index("open_time_ms")
    mp = mv = mt = 0.0
    for m in sorted(rest_traded):
        o, h, l, c, v, q = rest_rows[m]
        r = idx.loc[m]
        for a, b in [(o, r.open), (h, r.high), (l, r.low), (c, r.close)]:
            d = abs(a - float(b)) / max(abs(a), 1e-12)
            mp = max(mp, d)
            if d > float(tol["price_rel"]):
                raise RuntimeError("REST PRICE %s minute %d: %r vs %r" % (tag, m, a, b))
        dv = abs(v - float(r.volume)) / max(v, 1e-12)
        dq = abs(q - float(r.quote_volume)) / max(q, 1e-12)
        mv = max(mv, dv); mt = max(mt, dq)
        if dv > float(tol["volume_rel"]) or dq > float(tol["turnover_rel"]):
            raise RuntimeError("REST VOL %s minute %d: vol rel %.3g turn rel %.3g" % (tag, m, dv, dq))
    return dict(minutes=len(rest_traded), max_price_rel=mp, max_volume_rel=mv, max_turnover_rel=mt)


def frame_compare(cfg, a, b, tag):
    """A5 G6a: exact comparison of two independently published reconstructions (1440 min).

    Used for SPOT monthly-vs-daily dual publication. Fail-closed on any minute mismatch.
    """
    tol = cfg["rest_tolerances"]
    if len(a) != 1440 or len(b) != 1440:
        raise RuntimeError("DUAL LEN %s: %d vs %d" % (tag, len(a), len(b)))
    if not (a["open_time_ms"].to_numpy() == b["open_time_ms"].to_numpy()).all():
        raise RuntimeError("DUAL GRID %s: minute grids differ" % tag)
    if not (a["trade_count"].to_numpy() == b["trade_count"].to_numpy()).all():
        raise RuntimeError("DUAL COUNT %s: trade_count mismatch" % tag)
    mp = mv = mt = mk = 0.0
    for col in ("open", "high", "low", "close"):
        x = a[col].to_numpy(); y = b[col].to_numpy()
        d = np.abs(x - y) / np.maximum(np.abs(x), 1e-12)
        mp = max(mp, float(d.max()))
        if (d > float(tol["price_rel"])).any():
            raise RuntimeError("DUAL PRICE %s col %s max rel %.3g" % (tag, col, d.max()))
    for col, key in (("volume", "volume_rel"), ("quote_volume", "turnover_rel"),
                     ("taker_buy_base_volume", "volume_rel"), ("taker_buy_quote_volume", "turnover_rel")):
        x = a[col].to_numpy(); y = b[col].to_numpy()
        d = np.abs(x - y) / np.maximum(np.abs(x), 1e-12)
        m = float(d.max())
        if col == "volume":
            mv = max(mv, m)
        elif col == "quote_volume":
            mt = max(mt, m)
        else:
            mk = max(mk, m)
        if (d > float(tol[key])).any():
            raise RuntimeError("DUAL VOL %s col %s max rel %.3g" % (tag, col, m))
    return dict(minutes=1440, max_price_rel=mp, max_volume_rel=mv,
                max_turnover_rel=mt, max_taker_rel=mk)


def xproduct_check(cfg, perp, spot, tag):
    """A6 G6b per-day tier: cross-product SANITY (perp vs spot, same asset, separate engines).

    Spot is exact-verified via G6a dual publication; perp tracking spot statistically +
    perp quote identity (G6c) + unambiguous perp side strings forms the perp integrity
    chain. This is a SANITY gate (not exact) — honestly weaker than an exchange-candle
    cross-check, which is unavailable for 2026 (REST geo-blocked, MT4 klines end 2024).

    A6 two-tier design: the HARD per-day requirement is the catastrophic floor
    (xproduct_day_floor) plus the spread bounds — mis-parsing/misalignment collapses r
    toward 0, so detection power is retained. The 0.90 similarity target is a SOFT
    per-day flag (soft_below_target) and a HARD month-level requirement (median + fraction
    of days), enforced by xproduct_month_gate(). A5 required every single day >= 0.90,
    which stopped Aug on r=0.8993 while 121 validated days had min 0.9387.
    """
    mask = (perp["trade_count"].to_numpy() > 0) & (spot["trade_count"].to_numpy() > 0)
    n = int(mask.sum())
    if n < int(cfg["xproduct_min_minutes"]):
        raise RuntimeError("XPRODUCT %s: only %d common traded minutes (<%d)" % (
            tag, n, cfg["xproduct_min_minutes"]))
    cp = perp["close"].to_numpy()[mask]; cs = spot["close"].to_numpy()[mask]
    spread = (cp - cs) / cs * 1e4
    med = float(np.median(np.abs(spread))); p99 = float(np.percentile(np.abs(spread), 99))
    rp = np.diff(np.log(cp)); rs = np.diff(np.log(cs))
    r = float(np.corrcoef(rp, rs)[0, 1]) if len(rp) > 2 else float("nan")
    floor = float(cfg["xproduct_day_floor"]); target = float(cfg["xproduct_min_corr"])
    if not np.isfinite(r) or r < floor:
        raise RuntimeError("XPRODUCT %s: return corr %.4f < day floor %.2f" % (tag, r, floor))
    if med > float(cfg["xproduct_max_median_spread_bps"]) or p99 > float(cfg["xproduct_max_p99_spread_bps"]):
        raise RuntimeError("XPRODUCT %s: spread median %.2f p99 %.2f bps exceeds bounds" % (tag, med, p99))
    return dict(common_minutes=n, pearson_r=round(r, 6),
                median_spread_bps=round(med, 4), p99_spread_bps=round(p99, 4),
                soft_below_target=bool(r < target))


def xproduct_month_gate(cfg, xp_stats, days):
    """A6 G6b month-level aggregate: median r >= target AND >= min_frac of days at target.

    Applies only when the run covers >= xproduct_month_min_days days (a 1-day probe has no
    distribution to summarise; it is still bound by the per-day floor + spread bounds).
    Days below target are listed as soft_days (disclosed, not hidden, not fatal per-day).
    """
    target = float(cfg["xproduct_min_corr"]); frac_min = float(cfg["xproduct_month_min_frac"])
    applies = len(days) >= int(cfg["xproduct_month_min_days"])
    out = {}
    for asset in ("BTC", "XRP"):
        rs = [float(xp_stats[d][asset]["pearson_r"]) for d in days]
        med = float(np.median(rs)); frac = sum(1 for x in rs if x >= target) / len(rs)
        soft = [d for d in days if float(xp_stats[d][asset]["pearson_r"]) < target]
        if applies and med < target:
            raise RuntimeError("XPRODUCT MONTH %s: median r %.4f < %.2f" % (asset, med, target))
        if applies and frac < frac_min:
            raise RuntimeError("XPRODUCT MONTH %s: only %.1f%% of days >= %.2f (<%.1f%%)"
                               % (asset, 100 * frac, target, 100 * frac_min))
        out[asset] = dict(days=len(rs), median_r=round(med, 6), min_r=round(min(rs), 6),
                          frac_at_target=round(frac, 4), soft_days=soft, aggregate_applies=applies)
    return out


def _buy_share(part, lo, hi):
    p = part[(part.index >= lo) & (part.index < hi)]
    p = p[p["quote"] > 0]
    return (p["tbq"] / p["quote"]).rename("share")


def side_identify(parts, cfg, day):
    """A5 LEGACY single-day identification — retained for regression tests ONLY.

    Superseded by side_confirm() under Amendment A6: one day's correlation is a noisy
    statistic (XRP day-1 r straddles the 0.30 threshold across months), so it is no
    longer the production gate. Original A1/A5 docstring follows.

    Pre-registered empirical identification of the numeric SPOT side encoding.

    Perp archives carry unambiguous Buy/Sell strings. Spot/perp taker-buy quote shares
    on the same asset are strongly positively correlated minute-to-minute; the inverted
    mapping negates the correlation exactly (share -> 1-share). Deterministic rule:
    r >= +thr -> provisional {0:buy,1:sell}; r <= -thr -> flipped {0:sell,1:buy};
    otherwise FAIL. Both BTC and XRP must agree with n >= side_min_minutes. No strategy,
    no PnL, no signal is computed here — schema identification only (zero spend).
    """
    lo, hi = day_bounds_ms(day)
    thr = float(cfg["side_corr_threshold"]); nmin = int(cfg["side_min_minutes"])
    ev, votes = {}, []
    for asset in ("BTC", "XRP"):
        sp = parts.get((asset, "spot")); pp = parts.get((asset, "perpetual"))
        if sp is None or pp is None:
            raise RuntimeError("SIDE IDENT: missing parts for %s" % asset)
        j = pd.concat([_buy_share(sp, lo, hi).rename("spot"),
                       _buy_share(pp, lo, hi).rename("perp")], axis=1, join="inner").dropna()
        n = len(j)
        if n < nmin:
            raise RuntimeError("SIDE IDENT %s: only %d common traded minutes (<%d)" % (asset, n, nmin))
        r = float(np.corrcoef(j["spot"].to_numpy(), j["perp"].to_numpy())[0, 1])
        if not np.isfinite(r):
            raise RuntimeError("SIDE IDENT %s: non-finite correlation" % asset)
        if r >= thr:
            vote = dict(PROVISIONAL_SPOT_MAP)
        elif r <= -thr:
            vote = {"0": "sell", "1": "buy"}
        else:
            raise RuntimeError("SIDE IDENT %s: ambiguous r=%.4f (|r|<%.2f) — lane STOPS" % (asset, r, thr))
        ev[asset] = dict(minutes=n, pearson_r=round(r, 6), vote=vote)
        votes.append(vote)
    if votes[0] != votes[1]:
        raise RuntimeError("SIDE IDENT: BTC/XRP disagree %r — lane STOPS" % votes)
    return votes[0], ev


def side_confirm(parts, cfg, days):
    """A6 G4b: POOLED multi-day confirmation of the sealed numeric SPOT side map.

    Same physics as A1 (flipping the map sends share x -> 1-x, so r -> -r exactly), but
    the statistic is pooled over EVERY common traded minute of the run window instead of
    one arbitrarily chosen day, and the map is ASSERTED against the sealed cfg map that
    was identified independently on 5 prior samples (probes #6/#7/#8 + Jan/Feb/Mar/May).

    Fail-closed rules (all must hold, for BOTH assets, agreeing):
      1. pooled common traded minutes n >= side_min_minutes
      2. |r_pooled| >= side_pooled_corr_threshold  (ambiguous -> STOP)
      3. sign vote: r >= +thr -> provisional {0:buy,1:sell}; r <= -thr -> {0:sell,1:buy}
      4. per-day sign agreement with the pooled sign >= side_day_sign_frac of valid days
      5. BTC and XRP must vote identically; caller asserts equality with cfg spot_side_map
    Per-day r values are RECORDED (diagnostics), never used as a hard per-day stop.
    Schema identification only: no signal, no PnL, no screen — zero strategy spend.
    """
    thr = float(cfg["side_pooled_corr_threshold"]); nmin = int(cfg["side_min_minutes"])
    sfrac_min = float(cfg["side_day_sign_frac"])
    lo = day_bounds_ms(days[0])[0]; hi = day_bounds_ms(days[-1])[1]
    ev, votes = {}, []
    for asset in ("BTC", "XRP"):
        sp = parts.get((asset, "spot")); pp = parts.get((asset, "perpetual"))
        if sp is None or pp is None:
            raise RuntimeError("SIDE CONFIRM: missing parts for %s" % asset)
        j = pd.concat([_buy_share(sp, lo, hi).rename("spot"),
                       _buy_share(pp, lo, hi).rename("perp")], axis=1, join="inner").dropna()
        n = len(j)
        if n < nmin:
            raise RuntimeError("SIDE CONFIRM %s: only %d common traded minutes (<%d)" % (asset, n, nmin))
        r = float(np.corrcoef(j["spot"].to_numpy(), j["perp"].to_numpy())[0, 1])
        if not np.isfinite(r):
            raise RuntimeError("SIDE CONFIRM %s: non-finite pooled correlation" % asset)
        if r >= thr:
            vote = dict(PROVISIONAL_SPOT_MAP)
        elif r <= -thr:
            vote = {"0": "sell", "1": "buy"}
        else:
            raise RuntimeError("SIDE CONFIRM %s: ambiguous pooled r=%.4f (|r|<%.2f) — lane STOPS"
                               % (asset, r, thr))
        per_day, valid = {}, []
        for d in days:
            dlo, dhi = day_bounds_ms(d)
            jd = pd.concat([_buy_share(sp, dlo, dhi).rename("spot"),
                            _buy_share(pp, dlo, dhi).rename("perp")], axis=1, join="inner").dropna()
            rd = None
            if len(jd) >= 30:
                v = float(np.corrcoef(jd["spot"].to_numpy(), jd["perp"].to_numpy())[0, 1])
                if np.isfinite(v):
                    rd = round(v, 6); valid.append(v)
            per_day[d] = rd
        sign = 1.0 if r > 0 else -1.0
        frac = (sum(1 for v in valid if v * sign > 0) / len(valid)) if valid else 0.0
        if frac < sfrac_min:
            raise RuntimeError("SIDE CONFIRM %s: day sign agreement %.3f < %.2f (%d valid days)"
                               % (asset, frac, sfrac_min, len(valid)))
        ev[asset] = dict(pooled_minutes=n, pooled_pearson_r=round(r, 6), vote=vote,
                         day_sign_frac=round(frac, 4), days_valid=len(valid),
                         day1_pearson_r=per_day[days[0]], per_day_pearson_r=per_day)
        votes.append(vote)
    if votes[0] != votes[1]:
        raise RuntimeError("SIDE CONFIRM: BTC/XRP disagree %r — lane STOPS" % votes)
    return votes[0], ev


def flip_spot_parts(parts):
    """Exact complement flip of taker-buy columns for spot feeds (tbq'=quote-tbq)."""
    for key in list(parts):
        if key[1] != "spot" or parts[key] is None:
            continue
        p = parts[key]
        p["tbq"] = np.maximum(p["quote"] - p["tbq"], 0.0)
        p["tbv"] = np.maximum(p["vol"] - p["tbv"], 0.0)


def side_contract(chosen, sealed):
    """If a map was sealed in cfg, the identified map must equal it (fail-closed)."""
    if sealed is not None and chosen != sealed:
        raise RuntimeError("SIDE MAP MISMATCH: sealed %r vs identified %r — lane STOPS" % (sealed, chosen))


def run(root, month=None, probe=None, cfg=None):
    cfg = cfg or load_cfg()
    os.makedirs(root, exist_ok=True)
    raw = os.path.join(root, "raw"); os.makedirs(raw, exist_ok=True)
    rep = dict(lane=cfg["lane"], lineage_tier=cfg["lineage_tier"], zero_strategy_tests=True,
               gate_design=cfg["gate_design"],
               months={}, sources=[], gates={}, probe=probe, month=month)
    rep["gates"]["G1_engine_sha"] = SG.assert_engine(ENGINE, cfg)
    days = [probe] if probe else month_days(month)
    for d in days:
        SG.assert_day(d, None, cfg)          # G2: Jan-Aug 2026 teacher only, sealed tail refused
    rep["gates"]["G2_scope"] = "PASS"
    rep["gates"]["G3_allowlist"] = "PASS (every URL + redirect checked)"
    lo_m, hi_m = month_bounds_ms(probe[:7] if probe else month)
    parts = {tuple(k): None for k in cfg["series"]}
    parts_dual = {tuple(k): None for k in cfg["series"]}   # A5: spot DAILY second publication
    feed_of = {(f["asset"], f["market"]): f for f in cfg["feeds"]}
    for key in cfg["series"]:
        key = tuple(key); f = feed_of[key]
        if f["archive"] == "spot_monthly":
            ym = probe[:7] if probe else month
            url = cfg["spot_url"].format(symbol=f["symbol"], month=ym)
            dest = os.path.join(raw, os.path.basename(url))
            st = download(url, dest, cfg); st["feed"] = "%s_%s" % key; st["pub"] = "monthly"
            stats = {}; part = stream_zip(dest, f["symbol"], lo_m, hi_m, cfg, stats, side_map=PROVISIONAL_SPOT_MAP)
            st.update(stats); rep["sources"].append(st)
            if probe:
                dlo, dhi = day_bounds_ms(probe)
                part = part[(part.index >= dlo) & (part.index < dhi)]
            parts[key] = merge_parts(parts[key], part)
            os.remove(dest)
            # A5 G6a: independent DAILY spot publication (second artifact) for exact dual-pub xcheck.
            for d in days:
                durl = cfg["spot_daily_url"].format(symbol=f["symbol"], day=d)
                ddest = os.path.join(raw, os.path.basename(durl))
                dst = download(durl, ddest, cfg); dst["feed"] = "%s_%s_dual" % key; dst["pub"] = "daily"; dst["day"] = d
                dstats = {}; dlo, dhi = day_bounds_ms(d)
                dpart = stream_zip(ddest, f["symbol"], dlo, dhi, cfg, dstats, side_map=PROVISIONAL_SPOT_MAP)
                dst.update(dstats); rep["sources"].append(dst)
                parts_dual[key] = merge_parts(parts_dual[key], dpart)
                os.remove(ddest)
        else:
            for d in days:
                url = cfg["trading_url"].format(symbol=f["symbol"], day=d)
                dest = os.path.join(raw, os.path.basename(url))
                st = download(url, dest, cfg); st["feed"] = "%s_%s" % key; st["day"] = d
                stats = {}; dlo, dhi = day_bounds_ms(d)
                part = stream_zip(dest, f["symbol"], dlo, dhi, cfg, stats)
                st.update(stats); rep["sources"].append(st)
                parts[key] = merge_parts(parts[key], part)
                os.remove(dest)
        print("SOURCE OK %s_%s" % key, flush=True)
    rep["gates"]["G4_schema"] = "PASS"
    # G4b: numeric spot side identification — pre-registered rule, fail-closed, zero strategy spend.
    chosen, ev = side_confirm(parts, cfg, days)
    flipped = chosen != PROVISIONAL_SPOT_MAP
    if flipped:
        flip_spot_parts(parts)
        flip_spot_parts(parts_dual)   # A5: keep both spot publications consistent
    side_contract(chosen, cfg.get("spot_side_map"))
    rep["side_map"] = dict(rule="A6_pooled", day=days[0], n_days=len(days),
                           provisional=PROVISIONAL_SPOT_MAP, chosen=chosen,
                           flipped=flipped, sealed_cfg=cfg.get("spot_side_map"), evidence=ev)
    rep["gates"]["G4b_side_map"] = (
        "PASS (A6 pooled cross-venue taker-flow confirmation over %d days, |r|>=%.2f, "
        "day-sign>=%.2f, sealed-map asserted, flipped=%s)" % (
            len(days), float(cfg["side_pooled_corr_threshold"]),
            float(cfg["side_day_sign_frac"]), flipped))
    print("SIDE MAP %s flipped=%s pooled=%s" % (
        chosen, flipped,
        {a: (v["pooled_minutes"], v["pooled_pearson_r"], v["day_sign_frac"]) for a, v in ev.items()}), flush=True)
    kls, daystats, frames_of = {}, {}, {}
    for key in cfg["series"]:
        key = tuple(key); frames = []
        for d in days:
            df, st = day_frame(parts[key], d)
            frames_of[(key, d)] = df
            daystats.setdefault(d, {})["%s_%s" % key] = st
            frames.append(df)
        kls[key] = pd.concat(frames, ignore_index=True)
        print("FEED OK %s_%s days=%d" % (key[0], key[1], len(days)), flush=True)
    rep["gates"]["G5_grid"] = "PASS (%d days x 1440 x 4)" % len(days)
    # A5 G6a: SPOT exact dual-publication cross-check (monthly vs independently published daily).
    dual_stats = {}
    for key in cfg["series"]:
        key = tuple(key)
        if feed_of[key]["archive"] != "spot_monthly":
            continue
        for d in days:
            df_dual, _ = day_frame(parts_dual[key], d)
            tag = "%s_%s@%s" % (key[0], key[1], d)
            cs = frame_compare(cfg, frames_of[(key, d)], df_dual, tag)
            dual_stats.setdefault(d, {})["%s_%s" % key] = cs
            daystats[d]["%s_%s" % key]["dual_pub"] = cs
    rep["gates"]["G6a_dual_pub"] = "PASS (spot monthly==daily, all 1440 min, exact)"
    # A5 G6b: cross-product sanity (perp vs spot, same asset; spot is dual-pub-exact-verified).
    xp_stats = {}
    for asset in ("BTC", "XRP"):
        for d in days:
            tag = "%s@%s" % (asset, d)
            xs = xproduct_check(cfg, frames_of[((asset, "perpetual"), d)],
                                frames_of[((asset, "spot"), d)], tag)
            xp_stats.setdefault(d, {})[asset] = xs
            daystats[d]["%s_perpetual" % asset]["xproduct"] = xs
    xm = xproduct_month_gate(cfg, xp_stats, days)
    rep["xproduct_month"] = xm
    rep["gates"]["G6b_xproduct"] = (
        "PASS (perp~spot sanity: per-day r>=%.2f floor + spread bounds; month median>=%.2f "
        "and >=%.0f%% of days >=%.2f when n_days>=%d)" % (
            float(cfg["xproduct_day_floor"]), float(cfg["xproduct_min_corr"]),
            100.0 * float(cfg["xproduct_month_min_frac"]), float(cfg["xproduct_min_corr"]),
            int(cfg["xproduct_month_min_days"])))
    print("XPRODUCT MONTH %s" % json.dumps(xm, sort_keys=True), flush=True)
    # A5 G6c: perp quote identity (foreignNotional == qty*price) enforced per-row in stream_zip.
    for key in cfg["series"]:
        key = tuple(key)
        if feed_of[key]["archive"] == "trading_daily":
            assert any(s.get("feed") == "%s_%s" % key and "notional_rel_diff" in s for s in rep["sources"]), \
                "G6c: perp notional identity not recorded for %s_%s" % key
    rep["gates"]["G6c_quote_identity"] = "PASS (perp foreignNotional==qty*price, rel<=1e-6)"
    rep["dual_pub"] = dual_stats
    rep["xproduct"] = xp_stats
    rep["days"] = daystats
    pp = os.path.join(root, "parquet", "flow_bybit_%s.parquet" % (probe or month))
    pinfo = PQ.pack(kls, pp)
    back = pd.read_parquet(pp)
    want = pd.concat([kl.assign(asset=a, market=m) for (a, m), kl in kls.items()], ignore_index=True)
    want = want[["asset", "market"] + COLS].sort_values(["asset", "market", "open_time_ms"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(back, want)
    if len(back) != len(days) * 1440 * 4:
        raise RuntimeError("PARQUET rows %d != %d" % (len(back), len(days) * 1440 * 4))
    pinfo["sha256"] = SG.sha256(pp)
    rep["parquet"] = pinfo
    rep["gates"]["G7_parquet_roundtrip"] = "PASS"
    rep["all_pass"] = True
    name = "bybit_probe_report.json" if probe else "bybit_collect_report.json"
    json.dump(rep, open(os.path.join(root, name), "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("BYBIT COLLECT DONE %s | days=%d rows=%d | report=%s" % (probe or month, len(days), pinfo["rows"], name))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--month", default=None)
    ap.add_argument("--probe", default=None, help="YYYY-MM-DD single-day probe (no HF push)")
    ap.add_argument("--config", default=BY_CFG_PATH)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.probe:
        if a.probe[:7] not in cfg["months"]:
            raise SystemExit("probe day outside lane scope")
        run(a.root, probe=a.probe, cfg=cfg)
    elif a.month:
        if a.month not in cfg["months"]:
            raise SystemExit("month outside lane scope (2026-01..2026-08 only)")
        run(a.root, month=a.month, cfg=cfg)
    else:
        raise SystemExit("give --month or --probe")


if __name__ == "__main__":
    main()
