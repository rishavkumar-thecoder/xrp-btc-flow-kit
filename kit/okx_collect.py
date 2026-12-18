# -*- coding: utf-8 -*-
"""okx_collect.py — OKX_OX4_COLLECTION_R1 (runs on the GitHub runner, never on the laptop).

Reconstructs 1m klines for BTC/XRP spot+perp from OKX official DAILY TRADE archives and
verifies them minute-by-minute against OKX's OWN official CANDLESTICK publication.
DATA-ONLY lane: no strategy simulation, no tuning, no ranking. spent_days stays [].

Diagnostic-first: every gate emits its evidence BEFORE asserting, and the report is
written even when a gate fails, so one failed probe reveals the whole schema.
"""
import os, sys, json, time, hashlib, argparse, datetime, calendar, zipfile, re
import urllib.request, urllib.error
import numpy as np
import pandas as pd
import seal_guard as SG
import parquet_io as PQ

HERE = os.path.dirname(os.path.abspath(__file__))
OX_CFG_PATH = os.path.join(HERE, "okx_config.json")
ENGINE = os.path.join(HERE, "..", "engine", "analyze_locked.py")
COLS = PQ.COLS


def load_cfg(path=OX_CFG_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_sizes(cfg):
    with open(os.path.join(HERE, cfg["expected_sizes_file"]), encoding="utf-8") as f:
        return json.load(f)["sizes"]


def load_boundary(cfg):
    with open(os.path.join(HERE, cfg["expected_sizes_file"]), encoding="utf-8") as f:
        return json.load(f).get("boundary", {})


def size_for(sizes, boundary, fk, kind, day):
    """Pre-registered byte size; a file that was never censused is REFUSED (KeyError)."""
    if day in sizes[fk][kind]:
        return sizes[fk][kind][day]
    return boundary[fk][kind][day]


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


# A2 (probe#2 run 50248804899): OKX labels its daily archives in UTC+8. The file labelled D
# covers [D-1 16:00Z, D 16:00Z) — measured offset -8.0h, 480/1440 rows outside the UTC day.
# The corpus stays in TRUE UTC days (BN4/BY4 parity), so each UTC day is stitched from the
# two adjacent publication files D and D+1.
PUB_OFFSET_H = -8


def pub_bounds_ms(label_day):
    lo, _ = day_bounds_ms(label_day)
    return lo + PUB_OFFSET_H * 3600000, lo + (24 + PUB_OFFSET_H) * 3600000


def next_day(day):
    return (datetime.date.fromisoformat(day) + datetime.timedelta(days=1)).isoformat()


def utc_day_slice(cand_all, day):
    lo, hi = day_bounds_ms(day)
    return cand_all[(cand_all.index >= lo) & (cand_all.index < hi)]


def download(url, dest, cfg):
    """Stream to disk, sha256 while downloading. Bounded transient retries (data fetch only).

    A5: the response's own Content-Length is captured and enforced. A short read
    (premature EOF / truncation) is a RETRYABLE error, never a silent accept.
    """
    SG.assert_host(url, cfg)
    last = None
    for attempt in range(int(cfg.get("download_retries", 3))):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ox4-collect/1.0"})
            h = hashlib.sha256(); n = 0
            with opener(cfg).open(req, timeout=900) as r, open(dest, "wb") as f:
                cl = r.headers.get("Content-Length")
                status = getattr(r, "status", None) or r.getcode()
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    h.update(b); f.write(b); n += len(b)
            if n == 0:
                raise RuntimeError("empty download " + url)
            cl = int(cl) if cl is not None else None
            if cl is not None and n != cl:
                raise RuntimeError("G6d LENGTH: got %d, Content-Length %d (%s)" % (n, cl, url))
            return dict(url=url, bytes=n, sha256=h.hexdigest(), content_length=cl, http_status=status)
        except Exception as e:
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("DOWNLOAD FAILED %s: %s" % (url, last))


def fetch(url, dest, cfg, expect=None, pin=True):
    """download + integrity (A5, probe#5 run 50251365956).

    OKX trade archives are not byte-stable across CDN edges/time: the origin
    Last-Modified was unchanged while a runner received a different byte count than
    both the sealed census and a fresh HEAD. Therefore:
      pin=True  (CANDLE anchor files): byte size must equal the sealed HEAD census
                exactly. Candles are the verification anchor and empirically immutable
                (Last-Modified == original publication date, stable in every observation).
                Any drift STOPs fail-closed.
      pin=False (TRADE files): no cross-time size assertion. Integrity comes from
                Content-Length self-consistency + full zip CRC + sha256 hash-lock;
                SEMANTIC identity from G6a (reconstruction == pinned official candles,
                every minute). Census size is retained as a DISCLOSED diagnostic.
    """
    st = download(url, dest, cfg)
    cl = st.get("content_length")
    if cl is not None and int(st["bytes"]) != int(cl):
        raise RuntimeError("G6d LENGTH MISMATCH %s: got %d, Content-Length %d" % (url, st["bytes"], int(cl)))
    try:
        with zipfile.ZipFile(dest) as z:
            bad = z.testzip()
        if bad is not None:
            raise RuntimeError("CRC failed for member %s" % bad)
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError("G6d ZIP INTEGRITY %s: %s" % (url, e))
    st["zip_crc_ok"] = True
    if expect is not None:
        st["expected_bytes"] = int(expect)
        if int(st["bytes"]) == int(expect):
            st["size_prereg"] = "MATCH"
        elif pin:
            raise RuntimeError("G6d ANCHOR SIZE MISMATCH %s: got %d, pre-registered %d" % (url, st["bytes"], int(expect)))
        else:
            st["size_prereg"] = "DRIFT_DISCLOSED"
            st["size_drift_bytes"] = int(st["bytes"]) - int(expect)
            st["size_drift_rel"] = (int(st["bytes"]) - int(expect)) / float(expect)
    return st


def zip_members(path):
    with zipfile.ZipFile(path) as z:
        return [dict(name=i.filename, bytes=i.file_size, compressed=i.compress_size) for i in z.infolist()]


def zip_one(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
    if len(names) != 1:
        raise RuntimeError("ZIP: expected exactly 1 data member, got %r" % names)
    return names[0]


def raw_head(path, n=6):
    out = []
    with zipfile.ZipFile(path) as z, z.open(zip_one(path)) as f:
        for _ in range(n):
            b = f.readline()
            if not b:
                break
            out.append(b.decode("utf-8", "replace").rstrip("\r\n"))
    return out


IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def looks_like_header(fields):
    """A header row is all pure identifiers; a data row always carries numeric ts/px/sz."""
    return len(fields) >= 3 and all(bool(IDENT_RE.match(str(f).strip())) for f in fields)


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


# --------------------------------------------------------------------------------------
# Official candlestick publication (the independent verifier)
# --------------------------------------------------------------------------------------
C_TIME = ["ts", "timestamp", "time", "open_time", "opentime", "t", "candle_begin_time", "begin_time"]
C_O = ["o", "open", "open_price"]; C_H = ["h", "high", "high_price"]
C_L = ["l", "low", "low_price"]; C_C = ["c", "close", "close_price"]
C_SKIP = ["confirm", "instid", "symbol", "inst", "close_time", "closetime"]


def _num(df, i):
    return pd.to_numeric(df.iloc[:, i], errors="coerce")


def read_candles(path, day, stats):
    """Parse OKX's official candlestick zip -> minute-indexed OHLC + named volume columns.

    Structural checks are DIAGNOSTIC; the decisive gate is the exact comparison against
    our trade reconstruction (a wrong interval could never match 1440 one-minute bars).
    """
    head = raw_head(path, 3)
    stats["raw_head"] = head
    has_hdr = looks_like_header(head[0].split(","))
    with zipfile.ZipFile(path) as z, z.open(zip_one(path)) as f:
        df = pd.read_csv(f, header=0 if has_hdr else None)
    names = [str(c).strip().lower() for c in df.columns] if has_hdr else ["v%d" % i for i in range(df.shape[1])]
    lo, hi = pub_bounds_ms(day)
    ti = None
    if has_hdr:
        for c in C_TIME:
            if c in names:
                ti = names.index(c); break
    if ti is None:
        best = None
        for i in range(df.shape[1]):
            v = _num(df, i)
            if v.isna().any():
                continue
            t = to_ms(v.to_numpy())
            frac = float(((t >= lo) & (t < hi)).mean())
            if frac >= 0.999 and (best is None or frac > best[1]):
                best = (i, frac)
        if best is None:
            raise RuntimeError("CANDLE SCHEMA: no in-window timestamp column; head=%r" % head[:2])
        ti = best[0]
    ts = to_ms(_num(df, ti).to_numpy())
    # DIAGNOSTIC-FIRST: describe the publication before asserting anything about it.
    outside = int(((ts < lo) | (ts >= hi)).sum())
    stats["ts_diag"] = dict(n=int(len(ts)), min_ms=int(ts.min()), max_ms=int(ts.max()),
                            min_iso=datetime.datetime.fromtimestamp(int(ts.min()) / 1000, datetime.timezone.utc).isoformat(),
                            max_iso=datetime.datetime.fromtimestamp(int(ts.max()) / 1000, datetime.timezone.utc).isoformat(),
                            pub_lo_ms=lo, pub_hi_ms=hi, n_outside_pub_window=outside,
                            offset_hours_vs_day_lo=round((int(ts.min()) - lo) / 3600000.0, 4),
                            first5=[int(x) for x in ts[:5]], last5=[int(x) for x in ts[-5:]])
    print("CANDLE DIAG %s rows=%d ts=%s..%s outside_day=%d offset_h=%.4f head=%r" % (
        day, len(ts), stats["ts_diag"]["min_iso"], stats["ts_diag"]["max_iso"], outside,
        stats["ts_diag"]["offset_hours_vs_day_lo"], head[:2]), flush=True)
    ohlc = {}
    if has_hdr and all(any(c in names for c in grp) for grp in (C_O, C_H, C_L, C_C)):
        for key, grp in (("o", C_O), ("h", C_H), ("l", C_L), ("c", C_C)):
            ohlc[key] = names.index(next(c for c in grp if c in names))
    else:
        found = None
        for i in range(df.shape[1] - 3):
            if i == ti:
                continue
            o, h, l, c = (_num(df, i + k).to_numpy() for k in range(4))
            if not (np.isfinite(o).all() and np.isfinite(h).all() and np.isfinite(l).all() and np.isfinite(c).all()):
                continue
            ok = float(((l <= np.minimum(o, c) + 1e-9) & (h >= np.maximum(o, c) - 1e-9)).mean())
            if ok >= 0.999:
                found = (i, ok); break
        if found is None:
            raise RuntimeError("CANDLE SCHEMA: no OHLC block found; head=%r" % head[:2])
        i = found[0]
        ohlc = {"o": i, "h": i + 1, "l": i + 2, "c": i + 3}
    used = set([ti]) | set(ohlc.values())
    vols = {}
    for i in range(df.shape[1]):
        if i in used or (has_hdr and names[i] in C_SKIP):
            continue
        v = _num(df, i)
        if v.isna().any():
            continue
        vols[names[i] if has_hdr else "col%d" % i] = v.to_numpy()
    if not vols:
        raise RuntimeError("CANDLE SCHEMA: no volume columns; names=%r" % names)
    out = pd.DataFrame({"ts": ts, "o": _num(df, ohlc["o"]).to_numpy(), "h": _num(df, ohlc["h"]).to_numpy(),
                        "l": _num(df, ohlc["l"]).to_numpy(), "c": _num(df, ohlc["c"]).to_numpy()})
    for k, v in vols.items():
        out[k] = v
    out = out.set_index("ts").sort_index()
    if out.index.has_duplicates:
        raise RuntimeError("CANDLE: duplicate timestamps (%d)" % int(out.index.duplicated().sum()))
    if not ((out.index.to_numpy() >= lo) & (out.index.to_numpy() < hi)).all():
        raise RuntimeError("CANDLE: rows outside publication window of %s (UTC%+d)" % (day, PUB_OFFSET_H))
    if (out.index.to_numpy() % 60000 != 0).any():
        raise RuntimeError("CANDLE: timestamps not minute-aligned")
    d = np.diff(out.index.to_numpy())
    med = float(np.median(d)) if len(d) else 0.0
    stats["candle_rows"] = int(len(out)); stats["candle_median_gap_ms"] = med
    stats["candle_cols"] = dict(ti=ti, ohlc=ohlc, vols=sorted(vols), header=names, has_header=has_hdr)
    if len(out) < 1200 or med != 60000.0:
        raise RuntimeError("CANDLE INTERVAL: rows=%d median_gap=%s (expected ~1440 rows @ 60000ms)" % (len(out), med))
    return out


# --------------------------------------------------------------------------------------
# Trade CSV layout resolution — evidence, never assumption
# --------------------------------------------------------------------------------------
T_TIME = ["ts", "timestamp", "time", "t", "transacttime", "trade_time", "tradetime", "created_at",
          "created_time", "createdtime"]
T_PRICE = ["px", "price", "p", "trade_price"]
T_QTY = ["sz", "size", "qty", "quantity", "amount", "vol", "volume", "q"]
T_SIDE = ["side", "direction", "takerside", "taker_side", "bs"]
T_SYM = ["instid", "symbol", "inst", "pair", "instrument_name", "instrument"]
SIDE_VALUES = {"buy", "sell", "b", "s", "0", "1"}
PROVISIONAL_NUM_MAP = {"0": "buy", "1": "sell", "b": "buy", "s": "sell"}


def _minute_sum(t_ms, vals):
    return pd.Series(np.asarray(vals, dtype="float64")).groupby((t_ms // 60000) * 60000).sum()


def _ratio_spread(ours, official):
    """Relative spread of official/ours over common positive minutes (identification only)."""
    j = pd.concat([ours.rename("a"), official.rename("b")], axis=1).dropna()
    j = j[j["a"] > 0]
    if len(j) < 30:
        return None, 0
    r = (j["b"] / j["a"]).to_numpy()
    med = float(np.median(r))
    if med <= 0:
        return None, len(j)
    return float(np.max(np.abs(r / med - 1.0))), len(j)


def resolve_layout(ch, header, lo_ms, hi_ms, cand, stats):
    """Identify time/side/price/qty columns. Name-based first, else data-driven against
    the OFFICIAL candle publication (price containment + volume-ratio constancy)."""
    ev = {"header": header, "ncols": int(ch.shape[1])}
    names = [str(c).strip().lower() for c in header] if header else []

    def pick(cands):
        for c in cands:
            if c in names:
                return names.index(c)
        return None

    ti, pi, qi, si = pick(T_TIME), pick(T_PRICE), pick(T_QTY), pick(T_SIDE)
    if None not in (ti, pi, qi, si):
        lay = dict(time=ti, price=pi, qty=qi, side=si,
                   sym=pick(T_SYM), layout="name_based", header=names)
        ev["name_based"] = lay
        stats["layout_evidence"] = ev
        return lay
    # ---- data-driven fallback ----
    numeric = [i for i in range(ch.shape[1]) if not _num(ch, i).isna().any()]
    ev["numeric_cols"] = numeric
    tinfo = {}
    for i in numeric:
        t = to_ms(_num(ch, i).to_numpy())
        tinfo[i] = float(((t >= lo_ms) & (t < hi_ms)).mean())
    ev["time_in_window_frac"] = tinfo
    tcands = [i for i, f in tinfo.items() if f >= 0.999]
    if len(tcands) != 1:
        raise RuntimeError("LAYOUT: ambiguous timestamp column %r (frac=%r)" % (tcands, tinfo))
    ti = tcands[0]
    scands, sstr = [], []
    for i in range(ch.shape[1]):
        u = set(ch.iloc[:, i].astype(str).str.strip().str.lower().unique())
        if u and u <= SIDE_VALUES:
            scands.append(i)
            if u <= {"buy", "sell", "b", "s"}:
                sstr.append(i)
    ev["side_candidates"] = scands
    ev["side_string_candidates"] = sstr
    # A3: an explicit buy/sell STRING column outranks any numeric 0/1 auxiliary column
    # (OKX trades carry a `source` flag whose values are also 0/1).
    if len(sstr) == 1:
        scands = sstr
    if len(scands) != 1:
        raise RuntimeError("LAYOUT: ambiguous side column %r" % scands)
    si = scands[0]
    t_ms = to_ms(_num(ch, ti).to_numpy())
    minute = (t_ms // 60000) * 60000
    cl = cand["l"].reindex(minute).to_numpy(); chh = cand["h"].reindex(minute).to_numpy()
    cont = {}
    for i in numeric:
        if i == ti:
            continue
        v = _num(ch, i).to_numpy()
        ok = np.isfinite(cl) & np.isfinite(chh)
        cont[i] = float(((v >= cl[ok] - 1e-9) & (v <= chh[ok] + 1e-9)).mean()) if ok.any() else 0.0
    ev["price_containment"] = cont
    order = sorted(cont.items(), key=lambda kv: -kv[1])
    if not order or order[0][1] < float(stats["cfg_price_min"]):
        raise RuntimeError("LAYOUT: no price column with >=%.3f candle containment %r" % (stats["cfg_price_min"], cont))
    if len(order) > 1 and order[1][1] > float(stats["cfg_price_runnerup_max"]):
        raise RuntimeError("LAYOUT: price column ambiguous %r" % cont)
    pi = order[0][0]
    volcols = [c for c in cand.columns if c not in ("o", "h", "l", "c")]
    pxv = _num(ch, pi).to_numpy()
    qinfo = {}
    for i in numeric:
        if i in (ti, pi):
            continue
        qv = _num(ch, i).to_numpy()
        ours_v = _minute_sum(t_ms, qv)
        ours_q = _minute_sum(t_ms, pxv * qv)
        best = None
        for cv in volcols:
            mv, sv, nv = _ratio_stats(ours_v, cand[cv])
            if sv is None or sv > 1e-6:
                continue
            for cq in volcols:
                mq, sq, _ = _ratio_stats(ours_q, cand[cq])
                if sq is None or sq > 1e-6 or abs(mv / mq - 1.0) > 1e-6:
                    continue
                cand_ok = dict(vol_col=cv, quote_col=cq, ratio=mv, vol_spread=sv,
                               quote_spread=sq, minutes=nv)
                if best is None or sv + sq < best["vol_spread"] + best["quote_spread"]:
                    best = cand_ok
        if best is not None:
            qinfo[i] = best
    ev["qty_ratio"] = qinfo
    # A trade-id column can look volume-like on its own; requiring the SAME constant for
    # both the base and the quote identity is what makes the identification decisive.
    good = list(qinfo)
    if len(good) != 1:
        raise RuntimeError("LAYOUT: ambiguous qty column %r (evidence=%r)" % (good, qinfo))
    qi = good[0]
    lay = dict(time=ti, price=pi, qty=qi, side=si, sym=pick(T_SYM), layout="data_driven", header=names)
    stats["layout_evidence"] = ev
    return lay


def norm_chunk(ch, lay, lo_ms, hi_ms):
    t_ms = to_ms(_num(ch, lay["time"]).to_numpy())
    if lay.get("sym") is not None:
        pass  # instrument authority is the hash-locked URL; symbol column informational
    side = ch.iloc[:, lay["side"]].astype(str).str.strip().str.lower()
    u = set(side.unique())
    if u <= {"buy", "sell"}:
        is_buy = (side == "buy").to_numpy(); kind = "string"
    elif u <= {"b", "s"}:
        is_buy = (side == "b").to_numpy(); kind = "string_bs"
    elif u <= {"0", "1"}:
        is_buy = (side.map(PROVISIONAL_NUM_MAP) == "buy").to_numpy(); kind = "numeric_provisional"
    else:
        raise RuntimeError("SCHEMA: bad side values %r" % sorted(u)[:8])
    qty = _num(ch, lay["qty"]).to_numpy(dtype="float64")
    px = _num(ch, lay["price"]).to_numpy(dtype="float64")
    if not ((qty > 0).all() and (px > 0).all() and np.isfinite(qty).all() and np.isfinite(px).all()):
        raise RuntimeError("SCHEMA: non-positive/non-finite qty or price")
    if not ((t_ms >= lo_ms) & (t_ms < hi_ms)).all():
        raise RuntimeError("WINDOW: rows outside [%d,%d) (min=%d max=%d)" % (lo_ms, hi_ms, int(t_ms.min()), int(t_ms.max())))
    return t_ms, is_buy, qty, px, kind


def stream_trades(path, lo_ms, hi_ms, cfg, stats, cand, day):
    """One pass over the OKX trade CSV -> merged per-minute RAW partials (contract units)."""
    head = raw_head(path, 4)
    stats["raw_head"] = head
    has_hdr = looks_like_header(head[0].split(","))
    stats["has_header"] = has_hdr
    stats["cfg_price_min"] = float(cfg["price_containment_min"])
    stats["cfg_price_runnerup_max"] = float(cfg["price_containment_runnerup_max"])
    part, rows, lay, kind = None, 0, None, None
    with zipfile.ZipFile(path) as z, z.open(zip_one(path)) as f:
        reader = pd.read_csv(f, header=0 if has_hdr else None, chunksize=int(cfg["chunk_rows"]))
        for ch in reader:
            if lay is None:
                lay = resolve_layout(ch, list(ch.columns) if has_hdr else None, lo_ms, hi_ms, cand, stats)
                stats["layout"] = {k: lay[k] for k in ("time", "price", "qty", "side", "sym", "layout")}
                print("SCHEMA %s header=%s has_header=%s layout=%s" % (
                    stats.get("feed", "?"), head[0], has_hdr, stats["layout"]), flush=True)
            try:
                t_ms, is_buy, qty, px, kind = norm_chunk(ch, lay, lo_ms, hi_ms)
            except Exception as e:
                print("SCHEMA FAIL rows=%d: %s" % (len(ch), e), flush=True)
                print("HEAD4 %s" % head, flush=True)
                print("LAYOUT %s" % lay, flush=True)
                print("DTYPES %s" % ch.dtypes.astype(str).to_dict(), flush=True)
                print("HEAD3\n%s" % ch.head(3).to_string(), flush=True)
                raise
            part = merge_parts(part, agg_part(t_ms, is_buy, qty, px, rows))
            rows += len(ch)
    if rows == 0 or part is None:
        raise RuntimeError("EMPTY trade file")
    stats["rows"] = rows; stats["side_kind"] = kind
    return part


# --------------------------------------------------------------------------------------
# G6b/G6c: unit + quote identity, derived from the official publication
# --------------------------------------------------------------------------------------
def _ratio_stats(ours, official):
    j = pd.concat([ours.rename("a"), official.rename("b")], axis=1).dropna()
    j = j[j["a"] > 0]
    if len(j) < 30:
        return None, None, len(j)
    r = (j["b"] / j["a"]).to_numpy()
    med = float(np.median(r))
    if med <= 0:
        return None, None, len(j)
    return med, float(np.max(np.abs(r / med - 1.0))), len(j)


def _vol_evidence(ours, official, want=1.0, tol=1e-9, top=10):
    """A7: robust volume evidence. Exactness is still the norm; a bounded, DISCLOSED
    set of minutes may differ (OKX's own two publications disagree on burst minutes).
    """
    j = pd.concat([ours.rename("a"), official.rename("b")], axis=1).dropna()
    j = j[j["a"] > 0]
    n = int(len(j))
    if n < 30:
        return dict(minutes=n, median_ratio=None, want=float(want), tol=float(tol), n_dev=0,
                    frac_exact=0.0, max_dev_rel=None, day_total_rel=None, exceptions=[])
    a = j["a"].to_numpy(dtype="float64"); b = j["b"].to_numpy(dtype="float64")
    r = b / a
    med = float(np.median(r))
    if med <= 0:
        return dict(minutes=n, median_ratio=None, want=float(want), tol=float(tol), n_dev=0,
                    frac_exact=0.0, max_dev_rel=None, day_total_rel=None, exceptions=[])
    rel = r / med - 1.0
    dev = np.abs(rel) > float(tol)
    nd = int(dev.sum())
    ta = float(a.sum()) * med; tb = float(b.sum())
    pos = np.flatnonzero(dev)[:top]
    exc = [dict(ts_ms=int(j.index[p]), ours=float(a[p]), official=float(b[p]),
                ratio=float(r[p]), rel=float(rel[p])) for p in pos]
    return dict(minutes=n, median_ratio=med, want=float(want), tol=float(tol),
                n_dev=nd, frac_exact=float(1.0 - nd / n), max_dev_rel=float(np.abs(rel).max()),
                day_total_rel=float((tb - ta) / ta) if ta > 0 else None, exceptions=exc)


def _ok_units(ev, cfg, want):
    """A7 policy: median must EQUAL the expected ratio, and any deviation from that
    median must be rare, small and disclosed. Detection power for systematic errors
    (wrong ctVal, shifted minutes, dropped chunks) is unchanged.
    """
    p = cfg["candle_exception_policy"]
    if ev.get("median_ratio") is None or ev.get("minutes", 0) < 30:
        return False
    if abs(ev["median_ratio"] / float(want) - 1.0) > float(cfg["ctval_rel_tol"]):
        return False
    return (ev["n_dev"] <= int(p["max_dev_minutes_per_day"])
            and ev["max_dev_rel"] <= float(p["max_dev_rel_per_minute"])
            and abs(ev["day_total_rel"] or 0.0) <= float(p["max_day_total_rel"])
            and ev["frac_exact"] >= float(p["min_frac_exact"]))


def identify_units(cfg, part, cand, feedkey, day):
    """Identify contract/base/quote columns and ctVal from OKX's own candles. Fail-closed.

    A4: ctVal must equal the feed's PRE-REGISTERED value. The candidate list is kept only as a
    diagnostic; adopting a different multiplier is refused, never silent. This also removes the
    contract-vs-base ambiguity a swap would have if 1.0 were an admissible ctVal.
    """
    tol = float(cfg["ctval_rel_tol"])
    declared = {("%s_%s" % (f["asset"], f["market"])): float(f["ctval"]) for f in cfg["feeds"]}
    cands = [declared[feedkey]]
    volcols = [c for c in cand.columns if c not in ("o", "h", "l", "c")]
    # A2: OKX spot publishes vol_ccy and vol_quote as IDENTICAL columns. Numerically identical
    # columns are one piece of evidence, not two: collapse to a deterministic representative.
    reps, dups = [], {}
    for c in volcols:
        same = next((r for r in reps if np.array_equal(cand[c].to_numpy(), cand[r].to_numpy())), None)
        if same is None:
            reps.append(c)
        else:
            dups[c] = same
    volcols = reps
    raw_vol = part["vol"]; raw_quote = part["quote"]
    ev, base_hits, quote_hits, contract_hits = {"_duplicate_columns": dups,
                                                "_declared_ctval": declared[feedkey],
                                                "_candidates_diagnostic": cfg["ctval_candidates"][feedkey]}, [], [], []
    for c in volcols:
        evv = _vol_evidence(raw_vol, cand[c], want=1.0, tol=tol)
        evq = _vol_evidence(raw_quote, cand[c], want=1.0, tol=tol)
        ev[c] = dict(vol_ratio=evv["median_ratio"], vol_spread=evv["max_dev_rel"],
                     quote_ratio=evq["median_ratio"], quote_spread=evq["max_dev_rel"],
                     minutes=evv["minutes"], vol_n_dev=evv["n_dev"], vol_frac_exact=evv["frac_exact"],
                     vol_day_total_rel=evv["day_total_rel"], quote_n_dev=evq["n_dev"],
                     quote_frac_exact=evq["frac_exact"], quote_day_total_rel=evq["day_total_rel"])
        if _ok_units(evv, cfg, 1.0):
            contract_hits.append(c)
        for ct in cands:
            if _ok_units(evv, cfg, ct):
                base_hits.append((c, ct))
        for ct in cands:
            if _ok_units(evq, cfg, ct):
                quote_hits.append((c, ct))
    if len(base_hits) != 1:
        raise RuntimeError("G6b UNIT: base column/ctVal not uniquely identified on %s %s: %r (evidence=%r)"
                           % (feedkey, day, base_hits, ev))
    base_col, ctval = base_hits[0]
    qq = [(c, ct) for c, ct in quote_hits if ct == ctval]
    if len(qq) != 1:
        raise RuntimeError("G6c QUOTE: quote column not uniquely identified on %s %s: %r (evidence=%r)"
                           % (feedkey, day, qq, ev))
    if len(contract_hits) != 1:
        raise RuntimeError("G6b UNIT: contract column not uniquely identified on %s %s: %r" % (feedkey, day, contract_hits))
    return dict(ctval=ctval, base_col=base_col, quote_col=qq[0][0], contract_col=contract_hits[0],
                day=day, evidence=ev)


def assert_units(cfg, part, cand, mapping, feedkey, day, collect=None):
    """Re-assert the sealed mapping on EVERY day (no silent drift)."""
    tol = float(cfg["ctval_rel_tol"]); ct = float(mapping["ctval"])
    out = {}
    for role, ours, want in (("contract", part["vol"], 1.0),
                             ("base", part["vol"], ct),
                             ("quote", part["quote"], ct)):
        col = mapping[role + "_col"]
        ev = _vol_evidence(ours, cand[col], want=want, tol=tol, top=EXC_LIST_MAX)
        if not _ok_units(ev, cfg, want):
            msg = ("UNIT DRIFT %s %s %s: ratio=%s spread=%s want=%s n_dev=%s day_total=%s"
                   % (feedkey, day, role, ev["median_ratio"], ev["max_dev_rel"], want,
                      ev["n_dev"], ev["day_total_rel"]))
            if collect is None:
                raise RuntimeError(msg)
            collect.append(msg)
        out[role] = dict(col=col, ratio=ev["median_ratio"], spread=ev["max_dev_rel"],
                         minutes=ev["minutes"], n_dev=ev["n_dev"], frac_exact=ev["frac_exact"],
                         day_total_rel=ev["day_total_rel"], exceptions=ev["exceptions"],
                         ok=_ok_units(ev, cfg, want))
    return out


def scale_part(part, ctval):
    """RAW (contract) units -> BASE COIN units, matching BN4/BY4 semantics exactly."""
    p = part.copy()
    for c in ("vol", "quote", "tbv", "tbq"):
        p[c] = p[c] * float(ctval)
    return p


def candle_compare(cfg, ours, cand, mapping, tag, collect=None):
    """G6a OFFICIAL CANDLE EXACT: every minute, OHLC + base volume + quote volume."""
    tol = cfg["candle_tolerances"]
    if len(ours) != 1440:
        raise RuntimeError("CANDLE CMP %s: our frame is not 1440 rows" % tag)
    o = ours.set_index("open_time_ms")
    common = o.index.intersection(cand.index)
    if len(common) < 1200:
        raise RuntimeError("CANDLE CMP %s: only %d common minutes" % (tag, len(common)))
    a = o.loc[common]; b = cand.loc[common]
    # A10: volume/turnover evidence FIRST, so the disclosed burst-minute set is known
    # before prices are judged. A price may deviate ONLY on an already-disclosed burst
    # minute (the venue's archive dropped prints there) and only within a tight bound.
    mv = mt = 0.0
    exc_all, ndv, ndt = [], 0, 0
    dtv = dtt = 0.0
    for oc, cc, key in (("volume", mapping["base_col"], "volume_rel"),
                        ("quote_volume", mapping["quote_col"], "turnover_rel")):
        ev = _vol_evidence(a[oc], b[cc], want=1.0, tol=float(tol[key]), top=EXC_LIST_MAX)
        if not _ok_units(ev, cfg, 1.0):
            msg = ("CANDLE VOL %s %s max rel %.3g n_dev=%d day_total=%s (policy breach)"
                   % (tag, oc, ev["max_dev_rel"] or -1, ev["n_dev"], ev["day_total_rel"]))
            if collect is None:
                raise RuntimeError(msg)
            collect.append(msg)
        if oc == "volume":
            mv = ev["max_dev_rel"] or 0.0; ndv = ev["n_dev"]; dtv = ev["day_total_rel"] or 0.0
        else:
            mt = ev["max_dev_rel"] or 0.0; ndt = ev["n_dev"]; dtt = ev["day_total_rel"] or 0.0
        for e in ev["exceptions"]:
            exc_all.append(dict(role=oc, **e))
    burst_ts = {int(e["ts_ms"]) for e in exc_all}
    pmax = float(cfg["candle_exception_policy"]["price_exception_max_rel"])
    # A12: tick-boundary price exception. Off a burst minute a price may deviate ONLY when that
    # minute's volume AND turnover are machine-exact (the trade set is provably identical) and the
    # absolute difference is <= 1 tick. Disclosed + capped; never a silent pass, never a wider bound.
    tpol = cfg.get("tick_price_exception_policy", {})
    tick_on = bool(tpol.get("enabled", False))
    tick_of = {("%s_%s" % (f["asset"], f["market"])): float(f.get("tick_size", 0.0)) for f in cfg["feeds"]}
    tick = tick_of.get(tag.split("@")[0], 0.0)
    texact = float(tpol.get("require_exact_rel", 1e-9))
    tcells = int(tpol.get("max_tick_cells_per_day", 0))
    tmax = float(tpol.get("max_abs_ticks", 1.0)) * tick * (1.0 + 1e-9)
    bv = b[mapping["base_col"]].to_numpy(dtype="float64")
    bq = b[mapping["quote_col"]].to_numpy(dtype="float64")
    vrel = np.abs(a["volume"].to_numpy(dtype="float64") - bv) / np.maximum(np.abs(bv), 1e-12)
    trel = np.abs(a["quote_volume"].to_numpy(dtype="float64") - bq) / np.maximum(np.abs(bq), 1e-12)
    mp = mp_exact = 0.0
    ndp = ndp_tick = 0
    for oc, cc in (("open", "o"), ("high", "h"), ("low", "l"), ("close", "c")):
        x = a[oc].to_numpy(); y = b[cc].to_numpy()
        d = np.abs(x - y) / np.maximum(np.abs(y), 1e-12)
        mp = max(mp, float(d.max()))
        okmask = d <= float(tol["price_rel"])
        mp_exact = max(mp_exact, float(d[okmask].max()) if okmask.any() else 0.0)
        for p in np.flatnonzero(~okmask):
            ts = int(common[p])
            if ts in burst_ts and float(d[p]) <= pmax:
                ndp += 1
                exc_all.append(dict(role="price_" + oc, ts_ms=ts, ours=float(x[p]),
                                    official=float(y[p]), rel=float(d[p])))
                continue
            adiff = abs(float(x[p]) - float(y[p]))
            if (tick_on and ts not in burst_ts and tick > 0 and ndp_tick < tcells
                    and vrel[p] <= texact and trel[p] <= texact and adiff <= tmax):
                ndp_tick += 1
                exc_all.append(dict(role="price_tick_" + oc, ts_ms=ts, ours=float(x[p]),
                                    official=float(y[p]), rel=float(d[p]), abs_diff=adiff,
                                    ticks=adiff / tick))
                continue
            msg = ("CANDLE PRICE %s %s max rel %.3g at minute %d (ours=%r official=%r)"
                   % (tag, oc, float(d[p]), ts, float(x[p]), float(y[p])))
            if collect is None:
                raise RuntimeError(msg)
            collect.append(msg)
    missing = o.index.difference(cand.index)
    if len(missing):
        nz = int((o.loc[missing, "trade_count"].to_numpy() > 0).sum())
        if nz:
            raise RuntimeError("CANDLE COVERAGE %s: %d minutes absent from official file but we traded them" % (tag, nz))
    z = a["trade_count"].to_numpy() == 0
    ov = b[mapping["base_col"]].to_numpy(dtype="float64")
    gap = int((z & (ov > 0)).sum())
    empty_both = int((z & (ov <= 0)).sum())
    if gap:
        raise RuntimeError("CANDLE COVERAGE %s: %d official minutes traded but our tape has none"
                           % (tag, gap))
    return dict(minutes=int(len(common)), absent_minutes=int(len(missing)),
                max_price_rel=mp, max_price_rel_exact=mp_exact,
                max_volume_rel=mv, max_turnover_rel=mt,
                n_dev_volume=ndv, n_dev_turnover=ndt, n_dev_price=ndp, n_dev_price_tick=ndp_tick,
                exceptions=exc_all,
                day_total_volume_rel=dtv, day_total_turnover_rel=dtt,
                empty_minutes_both=empty_both)


# --------------------------------------------------------------------------------------
# G4b: taker-side confirmation against CHECKSUM-verified Binance Vision klines
# --------------------------------------------------------------------------------------
V_VOL = ["volume"]; V_TBV = ["taker_buy_volume", "taker_buy_base_volume", "taker_buy_asset_volume"]
V_TIME = ["open_time", "opentime", "ts", "time"]


def vision_month(cfg, feed, month, raw_dir, stats):
    url = cfg["vision_monthly"].format(base=cfg["vision_base"], vis=feed["vision"],
                                       sym=feed["vsym"], month=month)
    dest = os.path.join(raw_dir, os.path.basename(url))
    st = download(url, dest, cfg)
    cst = download(url + ".CHECKSUM", dest + ".CHECKSUM", cfg)
    want = open(dest + ".CHECKSUM", encoding="utf-8").read().split()[0].strip().lower()
    if st["sha256"] != want:
        raise RuntimeError("VISION CHECKSUM MISMATCH %s: %s != %s" % (url, st["sha256"], want))
    st["checksum"] = want; st["lineage"] = "LINEAGE_EXACT"
    head = raw_head(dest, 2)
    has_hdr = looks_like_header(head[0].split(","))
    with zipfile.ZipFile(dest) as z, z.open(zip_one(dest)) as f:
        df = pd.read_csv(f, header=0 if has_hdr else None)
    names = [str(c).strip().lower() for c in df.columns] if has_hdr else []

    def idx(cands, default):
        for c in cands:
            if c in names:
                return names.index(c)
        return default

    ti, vi, bi = idx(V_TIME, 0), idx(V_VOL, 5), idx(V_TBV, 9)
    ts = to_ms(_num(df, ti).to_numpy())
    out = pd.DataFrame({"vol": _num(df, vi).to_numpy(), "tbv": _num(df, bi).to_numpy()}, index=ts)
    out = out[~out.index.duplicated()].sort_index()
    os.remove(dest); os.remove(dest + ".CHECKSUM")
    stats["vision"] = dict(url=url, bytes=st["bytes"], sha256=st["sha256"], checksum=want,
                           rows=int(len(out)), cols=dict(time=ti, vol=vi, tbv=bi), has_header=has_hdr)
    return out


def _share(part):
    v = part["vol"].to_numpy(dtype="float64")
    b = part["tbv"].to_numpy(dtype="float64")
    ok = v > 0
    return pd.Series(np.where(ok, b / np.where(ok, v, 1.0), np.nan), index=part.index)


def side_confirm(cfg, parts, refs, days, stats):
    """Pooled cross-venue taker-flow confirmation (A6-style: no single-day knife edges)."""
    ev = {}
    for asset in ("BTC", "XRP"):
        okx = _share(parts[(asset, "perpetual")])
        ref = refs[asset]
        rs = pd.Series(np.where(ref["vol"].to_numpy() > 0,
                                ref["tbv"].to_numpy() / np.where(ref["vol"].to_numpy() > 0, ref["vol"].to_numpy(), 1.0),
                                np.nan), index=ref.index)
        pooled_x, pooled_y, day_r = [], [], {}
        for d in days:
            lo, hi = day_bounds_ms(d)
            a = okx[(okx.index >= lo) & (okx.index < hi)]
            b = rs.reindex(a.index)
            j = pd.concat([a.rename("x"), b.rename("y")], axis=1).dropna()
            if len(j) >= 60:
                day_r[d] = float(np.corrcoef(j["x"], j["y"])[0, 1])
            if len(j):
                pooled_x.append(j["x"].to_numpy()); pooled_y.append(j["y"].to_numpy())
        if not pooled_x:
            raise RuntimeError("G4b: no common minutes for %s" % asset)
        X = np.concatenate(pooled_x); Y = np.concatenate(pooled_y)
        if len(X) < int(cfg["side_min_minutes"]):
            raise RuntimeError("G4b: only %d common minutes for %s (need %d)" % (len(X), asset, int(cfg["side_min_minutes"])))
        r = float(np.corrcoef(X, Y)[0, 1])
        sgn = 1.0 if r >= 0 else -1.0
        frac = float(np.mean([1.0 if (v >= 0) == (sgn >= 0) else 0.0 for v in day_r.values()])) if day_r else 0.0
        ev[asset] = dict(pooled_minutes=int(len(X)), pooled_pearson_r=r, day_sign_frac=frac,
                         days=len(day_r), day_r={k: round(v, 6) for k, v in sorted(day_r.items())})
        print("SIDE %s pooled_n=%d r=%.4f day_sign=%.3f" % (asset, len(X), r, frac), flush=True)
    stats["side_evidence"] = ev
    return ev


def side_gate(cfg, ev, flipped):
    thr = float(cfg["side_pooled_corr_threshold"]); need = float(cfg["side_day_sign_frac"])
    signs = []
    for asset, v in ev.items():
        if abs(v["pooled_pearson_r"]) < thr:
            raise RuntimeError("G4b FAIL %s: pooled |r|=%.4f < %.2f" % (asset, abs(v["pooled_pearson_r"]), thr))
        if v["day_sign_frac"] < need:
            raise RuntimeError("G4b FAIL %s: day sign agreement %.3f < %.2f" % (asset, v["day_sign_frac"], need))
        signs.append(1 if v["pooled_pearson_r"] > 0 else -1)
    if len(set(signs)) != 1 or signs[0] != 1:
        raise RuntimeError("G4b FAIL: BTC/XRP taker-flow signs disagree or are negative: %r" % signs)
    return "PASS (pooled cross-venue taker-flow, |r|>=%.2f, day-sign>=%.2f, flipped=%s)" % (thr, need, flipped)


def flip_parts(parts):
    """Exact complement flip of the taker split (used only if a numeric map was inverted)."""
    for k, p in parts.items():
        if p is None:
            continue
        p["tbv"] = p["vol"] - p["tbv"]
        p["tbq"] = p["quote"] - p["tbq"]


# --------------------------------------------------------------------------------------
# A11: QUARANTINE tier. A (feed, day) whose aggregate integrity breaches the A8/A10 bounds
# is NEVER silently accepted. It is either FATAL, or classified QUARANTINED: the day is
# persisted for calendar completeness but published in an exclusion list and declared
# UNUSABLE for signals/screens/challengers. Quarantine is a NEW OUTCOME, not a wider PASS.
#
# Eligibility (ALL must hold, re-derived from the report, never from the breach text alone):
#   1. every unit-role MEDIAN ratio still EQUALS the pre-registered want (1.0, ctVal, ctVal)
#      -> the multiplier / unit identity is intact; only the tail deviates.
#   2. ONE-SIDED OMISSION: every disclosed exception and every day total has official > tape.
#      Tape EXCEEDING official (invented volume) is always FATAL.
#   3. <= max_dev_minutes_per_day deviating minutes and >= min_frac_exact machine-exact.
#   4. whole-day volume AND turnover deviation <= max_day_total_rel.
#   5. per-minute deviation <= max_dev_rel_per_minute (gross-corruption tripwire).
#   6. price deviations only on already-disclosed burst minutes, <= price_exception_max_rel.
#   7. ZERO trade byte drift on the publication files covering that UTC day (provenance).
#   8. caps: <= max_days_per_feed and <= max_days_per_month. If a cap is exceeded NOTHING is
#      quarantined (no cherry-picking) -> the run fails closed.
# --------------------------------------------------------------------------------------
EXC_LIST_MAX = 64          # full disclosure well above the quarantine minute cap
Q_VOL_RE = re.compile(r"^CANDLE VOL (\S+) (volume|quote_volume) ")
Q_PRC_RE = re.compile(r"^CANDLE PRICE (\S+) (open|high|low|close) max rel (\S+) at minute (\d+)")
Q_UNIT_RE = re.compile(r"^UNIT DRIFT (\S+) (\d{4}-\d{2}-\d{2}) (contract|base|quote):")


def parse_breach(msg):
    """Map a collected breach string to (feed, day, kind). Unknown shapes return None -> FATAL."""
    m = Q_VOL_RE.match(msg)
    if m:
        fk, day = m.group(1).split("@", 1)
        return dict(feed=fk, day=day, kind="volume", role=m.group(2))
    m = Q_PRC_RE.match(msg)
    if m:
        fk, day = m.group(1).split("@", 1)
        return dict(feed=fk, day=day, kind="price", role=m.group(2),
                    rel=float(m.group(3)), ts_ms=int(m.group(4)))
    m = Q_UNIT_RE.match(msg)
    if m:
        return dict(feed=m.group(1), day=m.group(2), kind="unit", role=m.group(3))
    return None


def _burst_ts(cs):
    return {int(x["ts_ms"]) for x in cs.get("exceptions", [])
            if x.get("role") in ("volume", "quote_volume")}


def quarantine_eval(cfg, rep, fk, day):
    """Pure re-derivation of quarantine eligibility for one (feed, day) from the report."""
    q = cfg["quarantine_policy"]
    tol = float(cfg["ctval_rel_tol"])
    ct = float({("%s_%s" % (f["asset"], f["market"])): f["ctval"] for f in cfg["feeds"]}[fk])
    cs = rep.get("candle_cmp", {}).get(fk, {}).get(day)
    ud = rep.get("units", {}).get(fk, {}).get("per_day", {}).get(day)
    if cs is None or ud is None:
        return False, ["no candle/unit evidence for this day"], {}
    why = []
    cap = int(q["max_dev_minutes_per_day"])
    floor = float(q["min_frac_exact"])
    daycap = float(q["max_day_total_rel"])
    trip = float(q["max_dev_rel_per_minute"])
    pcap = float(q["price_exception_max_rel"])
    for role, want in (("contract", 1.0), ("base", ct), ("quote", ct)):
        r = ud.get(role, {}).get("ratio")
        if r is None or abs(float(r) / want - 1.0) > tol:
            why.append("unit median %s=%r != %s (multiplier identity broken)" % (role, r, want))
    for role in ("contract", "base", "quote"):
        e = ud.get(role, {})
        nd = int(e.get("n_dev", 0))
        if nd > cap:
            why.append("unit_%s: %d deviating minutes > cap %d" % (role, nd, cap))
        if float(e.get("frac_exact", 0.0)) < floor:
            why.append("unit_%s: frac_exact %.5f below floor %.5f" % (role, e.get("frac_exact", 0.0), floor))
        dt = float(e.get("day_total_rel") or 0.0)
        if not (0.0 < dt <= daycap):
            why.append("unit_%s: day_total %r is not a bounded omission in (0, %s]" % (role, dt, daycap))
        if float(e.get("spread") or 0.0) > trip:
            why.append("unit_%s: per-minute deviation %r beyond tripwire %s" % (role, e.get("spread"), trip))
        for x in e.get("exceptions", []):
            if float(x.get("rel", 0.0)) <= 0.0:
                why.append("unit_%s: tape EXCEEDS official at %s (invention)" % (role, x.get("ts_ms")))
    nmin = int(cs.get("minutes", 0))
    for role, ndk, mxk, dtk in (("volume", "n_dev_volume", "max_volume_rel", "day_total_volume_rel"),
                                ("turnover", "n_dev_turnover", "max_turnover_rel", "day_total_turnover_rel")):
        nd = int(cs.get(ndk, 0))
        if nd > cap:
            why.append("candle_%s: %d deviating minutes > cap %d" % (role, nd, cap))
        fe = (1.0 - nd / float(nmin)) if nmin > 0 else 0.0
        if fe < floor:
            why.append("candle_%s: frac_exact %.5f below floor %.5f" % (role, fe, floor))
        dt = float(cs.get(dtk) or 0.0)
        if not (0.0 < dt <= daycap):
            why.append("candle_%s: day_total %r is not a bounded omission in (0, %s]" % (role, dt, daycap))
        if float(cs.get(mxk) or 0.0) > trip:
            why.append("candle_%s: per-minute deviation %r beyond tripwire %s" % (role, cs.get(mxk), trip))
    burst = _burst_ts(cs)
    for x in cs.get("exceptions", []):
        role = str(x.get("role", ""))
        if role.startswith("price_") and not role.startswith("price_tick_"):
            if int(x["ts_ms"]) not in burst:
                why.append("price exception off a disclosed burst minute %s" % x.get("ts_ms"))
            if abs(float(x.get("rel", 1.0))) > pcap:
                why.append("price exception %r beyond bound %s" % (x.get("rel"), pcap))
        elif float(x.get("rel", 0.0)) <= 0.0:
            why.append("candle %s: tape EXCEEDS official at %s (invention)" % (role, x.get("ts_ms")))
    if float(cs.get("max_price_rel") or 0.0) > pcap:
        why.append("day max_price_rel %r beyond quarantine bound %s" % (cs.get("max_price_rel"), pcap))
    cover = {day, next_day(day)}
    drifts = [s.get("url") for s in rep.get("sources", [])
              if s.get("feed") == fk and s.get("pub") != "candlesticks"
              and s.get("day") in cover and s.get("size_prereg") != "MATCH"]
    if drifts:
        why.append("trade byte drift on covering files: %s" % drifts[:2])
    rec = dict(feed=fk, day=day, quarantine=True, usable=False, reasons=why,
               trade_drift_free=not drifts, one_sided_omission=True,
               metrics=dict(minutes=nmin, absent_minutes=int(cs.get("absent_minutes", 0)),
                            n_dev_volume=int(cs.get("n_dev_volume", 0)),
                            n_dev_turnover=int(cs.get("n_dev_turnover", 0)),
                            n_dev_price=int(cs.get("n_dev_price", 0)),
                            max_volume_rel=cs.get("max_volume_rel"),
                            max_turnover_rel=cs.get("max_turnover_rel"),
                            max_price_rel=cs.get("max_price_rel"),
                            day_total_volume_rel=cs.get("day_total_volume_rel"),
                            day_total_turnover_rel=cs.get("day_total_turnover_rel"),
                            unit_medians={r: ud.get(r, {}).get("ratio") for r in ("contract", "base", "quote")}),
               exclusion_rule="persisted for calendar completeness; NEVER usable for signals")
    return (not why), why, rec


def classify_quarantine(cfg, rep, breaches, days):
    """Split collected breaches into FATAL vs QUARANTINED. Unknown shapes stay FATAL."""
    q = cfg["quarantine_policy"]
    cand = {}
    for m in breaches:
        p = parse_breach(m)
        if p is None:
            continue
        cand.setdefault((p["feed"], p["day"]), []).append((m, p))
    evaluated = {}
    for (fk, d), items in sorted(cand.items()):
        ok, why, rec = quarantine_eval(cfg, rep, fk, d)
        cs = rep.get("candle_cmp", {}).get(fk, {}).get(d, {})
        burst = _burst_ts(cs)
        for m, p in items:
            if p["kind"] == "price":
                if p["ts_ms"] not in burst:
                    ok = False
                    why.append("price breach off a disclosed burst minute %d" % p["ts_ms"])
                if abs(p["rel"]) > float(q["price_exception_max_rel"]):
                    ok = False
                    why.append("price breach %.6f beyond bound %s" % (p["rel"], q["price_exception_max_rel"]))
        rec["breaches"] = [m for m, _ in items]
        rec["kinds"] = sorted({p["kind"] for _, p in items})
        rec["eligible"] = bool(ok)
        evaluated[(fk, d)] = rec
    per_feed, per_month = {}, set()
    for (fk, d) in evaluated:
        per_feed[fk] = per_feed.get(fk, 0) + 1
        per_month.add(d)
    cap_ok = (all(v <= int(q["max_days_per_feed"]) for v in per_feed.values())
              and len(per_month) <= int(q["max_days_per_month"])
              and len(evaluated) <= int(q["max_days_per_month"]))
    records, forgiven, rejected = [], [], []
    for (fk, d), rec in sorted(evaluated.items()):
        if rec["eligible"] and cap_ok:
            records.append(rec)
            forgiven.extend(rec["breaches"])
        else:
            if not cap_ok:
                rec["reasons"].append("quarantine caps exceeded (per_feed=%r distinct_days=%d)"
                                      % (per_feed, len(per_month)))
            rejected.append(rec)
    fs = set(forgiven)
    fatal = [m for m in breaches if m not in fs]
    return dict(records=records, days=sorted({r["day"] for r in records}), forgiven=forgiven,
                fatal=fatal, rejected=rejected, caps_ok=bool(cap_ok),
                candidates=[dict(feed=k[0], day=k[1]) for k in sorted(evaluated)])


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def run(root, month=None, probe=None, cfg=None):
    cfg = cfg or load_cfg()
    os.makedirs(root, exist_ok=True)
    raw = os.path.join(root, "raw"); os.makedirs(raw, exist_ok=True)
    ym = probe[:7] if probe else month
    days = [probe] if probe else month_days(ym)
    name = "okx_probe_report.json" if probe else "okx_collect_report.json"
    rpath = os.path.join(root, name)
    rep = dict(lane=cfg["lane"], lineage_tier=cfg["lineage_tier"], lineage_note=cfg["lineage_note"],
               zero_strategy_tests=True, gate_design=cfg["gate_design"], month=ym, probe=probe,
               day_list=days, gates={}, sources=[], units={}, candle_cmp={}, side={}, all_pass=False)
    try:
        rep["gates"]["G1_engine_sha"] = SG.assert_engine(ENGINE, cfg)
        for d in days:
            SG.assert_day(d, None, cfg)
        rep["gates"]["G2_scope"] = "PASS (%d days, teacher only)" % len(days)
        rep["gates"]["G3_allowlist"] = "PASS (every URL + redirect checked)"
        sizes = load_sizes(cfg)
        boundary = load_boundary(cfg)
        pub_days = days + [next_day(days[-1])]        # A2: UTC+8 publication stitching
        rep["publication_days"] = pub_days
        rep["publication_offset_hours"] = PUB_OFFSET_H
        mlo, mhi = day_bounds_ms(probe) if probe else month_bounds_ms(ym)
        feed_of = {(f["asset"], f["market"]): f for f in cfg["feeds"]}
        parts, cands, unit_map, daystats = {}, {}, {}, {}
        breaches = []   # A8: deferred assertion - one failed run reveals the WHOLE landscape
        for key in cfg["series"]:
            key = tuple(key); f = feed_of[key]; fk = "%s_%s" % key
            cframes = []
            for pd_ in pub_days:
                ymd = pd_.replace("-", "")
                curl = cfg["candles_url"].format(ymd=ymd, inst=f["inst"], day=pd_)
                cdest = os.path.join(raw, os.path.basename(curl))
                cst = fetch(curl, cdest, cfg, expect=size_for(sizes, boundary, fk, "candlesticks", pd_), pin=True)
                cstats = {}
                rep["last_attempt"] = dict(feed=fk, pub="candlesticks", day=pd_, url=curl,
                                           bytes=cst["bytes"], sha256=cst["sha256"], stats=cstats)
                cframes.append(read_candles(cdest, pd_, cstats))
                os.remove(cdest)
                # A5: EVERY candle anchor file is hash-locked in the report (lean for non-first days).
                if pd_ == pub_days[0]:
                    cst.update(cstats)
                cst.update(feed=fk, pub="candlesticks", day=pd_)
                rep["sources"].append(cst)
            cand_all = pd.concat(cframes).sort_index()
            if cand_all.index.has_duplicates:
                raise RuntimeError("CANDLE STITCH %s: overlapping publication files" % fk)
            cands[key] = {d: utc_day_slice(cand_all, d) for d in days}
            part = None
            for pd_ in pub_days:
                ymd = pd_.replace("-", "")
                turl = cfg["trades_url"].format(ymd=ymd, inst=f["inst"], day=pd_)
                tdest = os.path.join(raw, os.path.basename(turl))
                tst = fetch(turl, tdest, cfg, expect=size_for(sizes, boundary, fk, "trades", pd_), pin=False)
                st = {"feed": fk, "day": pd_}
                rep["last_attempt"] = dict(feed=fk, pub="trades", day=pd_, url=turl,
                                           bytes=tst["bytes"], sha256=tst["sha256"], stats=st)
                lo, hi = pub_bounds_ms(pd_)
                p = stream_trades(tdest, lo, hi, cfg, st, cand_all, pd_)
                os.remove(tdest)
                st.pop("cfg_price_min", None); st.pop("cfg_price_runnerup_max", None)
                tst.update(st)
                if pd_ != pub_days[0]:
                    tst.pop("raw_head", None); tst.pop("layout_evidence", None)
                rep["sources"].append(tst)
                part = merge_parts(part, p)
            parts[key] = part
            used = part[(part.index >= mlo) & (part.index < mhi)]
            rep.setdefault("scope_audit", {})[fk] = dict(
                rows_total=int(part["n"].sum()), rows_used=int(used["n"].sum()),
                rows_discarded_outside_window=int(part["n"].sum() - used["n"].sum()))
            um = identify_units(cfg, part, cands[key][days[0]], fk, days[0])
            unit_map[key] = um
            rep["units"][fk] = dict(ctval=um["ctval"], base_col=um["base_col"], quote_col=um["quote_col"],
                                    contract_col=um["contract_col"], identified_on=um["day"],
                                    evidence=um["evidence"], per_day={})
            for d in days:
                rep["units"][fk]["per_day"][d] = assert_units(cfg, part, cands[key][d], um, fk, d,
                                                             collect=breaches)
            print("FEED OK %s rows=%d ctVal=%s base_col=%s quote_col=%s" % (
                fk, sum(s.get("rows", 0) for s in rep["sources"] if s.get("feed") == fk and s.get("pub") != "candlesticks"),
                um["ctval"], um["base_col"], um["quote_col"]), flush=True)
        rep["gates"]["G4_schema"] = "PASS"
        rep["gates"]["G6b_units"] = "PASS (ctVal identified from official candles, asserted every day)"
        rep["gates"]["G6c_quote_identity"] = "PASS (quote column ratio == ctVal, rel<=1e-6)"
        n_anchor = len([s for s in rep["sources"] if s.get("pub") == "candlesticks"])
        n_trade = len([s for s in rep["sources"] if s.get("pub") != "candlesticks"])
        n_drift = len([s for s in rep["sources"] if s.get("size_prereg") == "DRIFT_DISCLOSED"])
        rep["gates"]["G6d_anchor_hashlock"] = (
            "PASS (%d candle anchors census-pinned EXACT; %d trade files hash-locked at download "
            "(Content-Length + zip CRC + sha256); %d trade size drifts disclosed)" % (n_anchor, n_trade, n_drift))
        # ---- G4b: independent taker-side confirmation (CHECKSUM-verified Vision) ----
        refs, vinfo = {}, {}
        for asset in ("BTC", "XRP"):
            vst = {}
            refs[asset] = vision_month(cfg, feed_of[(asset, "perpetual")], ym, raw, vst)
            vinfo[asset] = vst["vision"]
        rep["vision_reference"] = vinfo
        sstat = {}
        ev = side_confirm(cfg, parts, refs, days, sstat)
        kinds = sorted({s["side_kind"] for s in rep["sources"] if "side_kind" in s})
        flipped = False
        if kinds == ["numeric_provisional"] and all(v["pooled_pearson_r"] < 0 for v in ev.values()):
            flip_parts(parts); flipped = True
            ev = side_confirm(cfg, parts, refs, days, sstat)
        rep["side"] = dict(evidence=ev, flipped=flipped, side_kinds=kinds)
        rep["gates"]["G4b_side"] = side_gate(cfg, ev, flipped)
        # ---- build base-coin frames and run the exact official-candle comparison ----
        kls = {}
        for key in cfg["series"]:
            key = tuple(key); fk = "%s_%s" % key
            sp = scale_part(parts[key], unit_map[key]["ctval"])
            frames = []
            for d in days:
                df, st = day_frame(sp, d)
                cs = candle_compare(cfg, df, cands[key][d], unit_map[key], "%s@%s" % (fk, d),
                                    collect=breaches)
                rep["candle_cmp"].setdefault(fk, {})[d] = cs
                daystats.setdefault(d, {})[fk] = dict(st, candle=cs)
                frames.append(df)
            kls[key] = pd.concat(frames, ignore_index=True)
        tlo, _ = day_bounds_ms(cfg["teacher_start"])
        _, thi = day_bounds_ms(cfg["teacher_end"])
        for (a, m), kl in kls.items():
            if int(kl.open_time_ms.min()) < tlo or int(kl.open_time_ms.max()) >= thi:
                raise RuntimeError("G2 SCOPE: persisted %s_%s rows outside the teacher window" % (a, m))
        rep["gates"]["G2_scope"] = ("PASS (%d UTC days, teacher only; UTC%+d publication files stitched, "
                                    "out-of-window rows discarded, persisted rows asserted inside teacher)"
                                    % (len(days), PUB_OFFSET_H))
        rep["gates"]["G5_grid"] = "PASS (%d days x 1440 x 4)" % len(days)
        exc_all = []
        for fk_, per_ in rep["candle_cmp"].items():
            for d_, c_ in per_.items():
                for e_ in c_.get("exceptions", []):
                    exc_all.append(dict(feed=fk_, day=d_, **e_))
        rep["candle_exceptions"] = exc_all
        # A12: enforce tick-exception corpus caps (per-feed days/month and distinct days/month).
        tpol = cfg.get("tick_price_exception_policy", {})
        tick_feed_days, tick_days, n_tick_cells = {}, set(), 0
        for fk_, per_ in rep["candle_cmp"].items():
            for d_, c_ in per_.items():
                nt = int(c_.get("n_dev_price_tick", 0))
                if nt > 0:
                    tick_feed_days[fk_] = tick_feed_days.get(fk_, 0) + 1
                    tick_days.add(d_)
                    n_tick_cells += nt
        if tpol.get("enabled") and (any(v > int(tpol["max_tick_days_per_feed"]) for v in tick_feed_days.values())
                                    or len(tick_days) > int(tpol["max_tick_days_per_month"])):
            breaches.append("TICK EXCEPTION CAPS EXCEEDED per_feed=%r distinct_days=%d (A12)"
                            % (tick_feed_days, len(tick_days)))
        rep["tick_exception_days"] = sorted(tick_days)
        rep["gates"]["G6a_official_candle_exact"] = (
            "PASS (A8/A10/A12: OHLC rel<=1e-9 on every non-burst minute; volumes/turnover machine-exact "
            "on >=99.5%% of minutes; whole-day volume AND turnover <=1%%; %d DISCLOSED minute "
            "exceptions incl %d tick-boundary price cells on %d day(s). A day breaching those bounds "
            "is QUARANTINED under A11, never silently passed.)"
            % (len(exc_all), n_tick_cells, len(tick_days)))
        rep["days"] = daystats
        # ---- A11: quarantine classification (a NEW outcome, never a silent pass) ----
        qr = classify_quarantine(cfg, rep, breaches, days)
        rep["quarantine"] = qr["records"]
        rep["quarantine_days"] = qr["days"]
        rep["quarantine_candidates"] = qr["candidates"]
        rep["quarantine_rejected"] = qr["rejected"]
        rep["quarantined_breaches"] = qr["forgiven"]
        rep["policy_breaches"] = qr["fatal"]
        rep["usable_days"] = int(len(days) - len(qr["days"]))
        rep["status"] = "PASS_WITH_QUARANTINE" if qr["records"] else "PASS"
        rep["gates"]["G8_quarantine"] = (
            "PASS (%d quarantined feed-days on %d distinct dates, %d usable days; caps <=%d/feed "
            "<=%d/month; one-sided omission only, unit medians exact, 0 trade byte drift; "
            "excluded from signals)"
            % (len(qr["records"]), len(qr["days"]), rep["usable_days"],
               int(cfg["quarantine_policy"]["max_days_per_feed"]),
               int(cfg["quarantine_policy"]["max_days_per_month"])))
        if qr["records"]:
            clean = [d for d in days if d not in set(qr["days"])]
            ev_clean = side_confirm(cfg, parts, refs, clean, {})
            rep["side"]["evidence_clean_days"] = ev_clean
            rep["side"]["clean_days"] = clean
            rep["gates"]["G4b_side"] = side_gate(cfg, ev_clean, flipped) + " [CLEAN DAYS ONLY]"
            print("QUARANTINE %s: %d feed-day(s) on %s -> usable_days=%d"
                  % (probe or month, len(qr["records"]), qr["days"], rep["usable_days"]), flush=True)
        qpath = os.path.join(root, "okx_quarantine_%s.json" % (probe or month))
        with open(qpath, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(dict(lane=cfg["lane"], month=ym, probe=probe, status=rep["status"],
                           quarantine_days=qr["days"], usable_days=rep["usable_days"],
                           records=qr["records"],
                           rule="These UTC dates are persisted for calendar completeness but are "
                                "MATERIALLY INCOMPLETE in OKX's own trade archive vs its official "
                                "candles. NEVER use them for signals, screens or challengers."),
                      fh, indent=1, sort_keys=True, default=str)
        rep["quarantine_file"] = os.path.basename(qpath)
        if qr["fatal"]:
            raise RuntimeError("POLICY BREACHES %d (full evidence in report): %s"
                               % (len(qr["fatal"]), " | ".join(qr["fatal"][:6])))
        pp = os.path.join(root, "parquet", "flow_okx_%s.parquet" % (probe or month))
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
        print("OKX COLLECT DONE %s | days=%d rows=%d" % (probe or month, len(days), pinfo["rows"]), flush=True)
    except Exception as e:
        import traceback
        rep["error"] = "%s: %s" % (type(e).__name__, e)
        rep["traceback"] = traceback.format_exc()[-4000:]
        print("OKX COLLECT FAILED: %s" % rep["error"], flush=True)
        raise
    finally:
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, sort_keys=True, default=str)
        print("REPORT -> %s (all_pass=%s)" % (rpath, rep["all_pass"]), flush=True)
    return rep


# --------------------------------------------------------------------------------------
# A6: DIAGNOSTIC-ONLY mode. No gate is relaxed, no parquet is written, no HF push.
# Purpose: explain a fail-closed UNIT DRIFT / candle mismatch with per-minute evidence.
# --------------------------------------------------------------------------------------
def diag_compare(ours, off, alt=None, edge_lo=None, edge_hi=None, tol=1e-9, top=25):
    """Pure comparison of reconstructed minute aggregates vs the official publication.

    ours/off: DataFrames indexed by minute-open ms with columns vol, quote (ours also trades).
    alt: optional alternative reconstruction (e.g. regular prints only) for the same minutes.
    Returns counts, direction, worst minutes, adjacent-offsetting analysis.
    """
    j = ours.join(off, rsuffix="_off", how="inner")
    res = {"minutes": int(len(j)), "roles": {}}
    dev_idx = {}
    for role in ("vol", "quote"):
        a = j[role].to_numpy(dtype="float64")
        b = j[role + "_off"].to_numpy(dtype="float64")
        ok = a > 0
        r = np.where(ok, b / np.where(ok, a, 1.0), np.nan)
        dev = ok & (np.abs(r - 1.0) > tol)
        dev_idx[role] = set(j.index[dev].tolist())
        res["roles"][role] = dict(
            minutes=int(ok.sum()), deviating=int(dev.sum()),
            max_abs_rel=(float(np.nanmax(np.abs(r - 1.0))) if ok.any() else None),
            ours_gt_official=int((dev & (a > b)).sum()),
            ours_lt_official=int((dev & (a < b)).sum()),
            sum_ours=float(a.sum()), sum_official=float(b.sum()),
            total_rel_diff=float((b.sum() - a.sum()) / a.sum()) if a.sum() > 0 else None)
    both = dev_idx["vol"] & dev_idx["quote"]
    res["deviating_vol_and_quote"] = len(both)
    res["deviating_vol_only"] = len(dev_idx["vol"] - dev_idx["quote"])
    res["deviating_quote_only"] = len(dev_idx["quote"] - dev_idx["vol"])
    pairs = []
    for ts in sorted(dev_idx["vol"]):
        nxt = ts + 60000
        if nxt in dev_idx["vol"]:
            d1 = float(j.loc[ts, "vol_off"] - j.loc[ts, "vol"])
            d2 = float(j.loc[nxt, "vol_off"] - j.loc[nxt, "vol"])
            scale = max(abs(d1), abs(d2), 1e-12)
            if abs(d1 + d2) / scale < 1e-6:
                pairs.append(dict(ts_ms=int(ts), next_ts_ms=int(nxt), delta=d1, next_delta=d2))
    res["adjacent_offsetting_pairs"] = pairs[:top]
    res["n_adjacent_offsetting_pairs"] = len(pairs)
    if alt is not None:
        ja = alt.join(off, rsuffix="_off", how="inner")
        altres = {}
        for role in ("vol", "quote"):
            a = ja[role].to_numpy(dtype="float64")
            b = ja[role + "_off"].to_numpy(dtype="float64")
            ok = a > 0
            r = np.where(ok, b / np.where(ok, a, 1.0), np.nan)
            altres[role] = dict(deviating=int((ok & (np.abs(r - 1.0) > tol)).sum()),
                                max_abs_rel=(float(np.nanmax(np.abs(r - 1.0))) if ok.any() else None))
        res["alternative_reconstruction"] = altres
    rank = sorted(dev_idx["vol"] | dev_idx["quote"],
                  key=lambda t: -abs(float(j.loc[t, "vol_off"]) / max(float(j.loc[t, "vol"]), 1e-12) - 1.0))
    recs = []
    for ts in rank[:top]:
        row = j.loc[ts]
        rec = dict(ts_ms=int(ts),
                   iso=datetime.datetime.fromtimestamp(ts / 1000, datetime.timezone.utc).isoformat(),
                   trades=int(row.get("trades", 0)),
                   ours_vol=float(row["vol"]), official_vol=float(row["vol_off"]),
                   delta_vol=float(row["vol_off"] - row["vol"]),
                   ours_quote=float(row["quote"]), official_quote=float(row["quote_off"]),
                   delta_quote=float(row["quote_off"] - row["quote"]))
        rec["ratio_vol"] = rec["official_vol"] / rec["ours_vol"] if rec["ours_vol"] > 0 else None
        if edge_lo is not None:
            rec["qty_first_second"] = float(edge_lo.get(ts, 0.0))
            rec["qty_last_second"] = float(edge_hi.get(ts, 0.0))
        nxt = ts + 60000
        if nxt in j.index:
            rec["next_delta_vol"] = float(j.loc[nxt, "vol_off"] - j.loc[nxt, "vol"])
        recs.append(rec)
    res["worst_minutes"] = recs
    return res


def diag_run(root, day, feedkey, cfg=None):
    """Diagnostic-only: fetch one feed's two publication days and explain any mismatch."""
    cfg = cfg or load_cfg()
    SG.assert_day(day, None, cfg)
    os.makedirs(root, exist_ok=True)
    raw = os.path.join(root, "raw"); os.makedirs(raw, exist_ok=True)
    feed = next(f for f in cfg["feeds"] if "%s_%s" % (f["asset"], f["market"]) == feedkey)
    sizes, boundary = load_sizes(cfg), load_boundary(cfg)
    pub_days = [day, next_day(day)]
    rep = dict(diagnostic_only=True, lane=cfg["lane"], day=day, feed=feedkey,
               publication_days=pub_days, sources=[], zero_strategy_tests=True)
    rpath = os.path.join(root, "okx_diag_report.json")
    try:
        cframes = []
        for pd_ in pub_days:
            url = cfg["candles_url"].format(ymd=pd_.replace("-", ""), inst=feed["inst"], day=pd_)
            dest = os.path.join(raw, os.path.basename(url))
            st = fetch(url, dest, cfg, expect=size_for(sizes, boundary, feedkey, "candlesticks", pd_), pin=True)
            cs = {}
            cf = read_candles(dest, pd_, cs)
            st.update(feed=feedkey, pub="candlesticks", day=pd_, candle_rows=int(len(cf)),
                      candle_dup_index=int(cf.index.duplicated().sum()), stats=cs)
            cframes.append(cf)
            os.remove(dest)
            rep["sources"].append(st)
        cand_all = pd.concat(cframes).sort_index()
        cand = utc_day_slice(cand_all, day)
        part = part0 = None
        src_tot, ids, edge_lo, edge_hi = {}, [], {}, {}
        for pd_ in pub_days:
            url = cfg["trades_url"].format(ymd=pd_.replace("-", ""), inst=feed["inst"], day=pd_)
            dest = os.path.join(raw, os.path.basename(url))
            st = fetch(url, dest, cfg, expect=size_for(sizes, boundary, feedkey, "trades", pd_), pin=False)
            stats = {"feed": feedkey, "day": pd_}
            lo, hi = pub_bounds_ms(pd_)
            part = merge_parts(part, stream_trades(dest, lo, hi, cfg, stats, cand_all, pd_))
            lay = stats["layout"]
            base = 0
            with zipfile.ZipFile(dest) as z, z.open(zip_one(dest)) as f:
                reader = pd.read_csv(f, header=0 if stats["has_header"] else None,
                                     chunksize=int(cfg["chunk_rows"]))
                for ch in reader:
                    t_ms, is_buy, qty, px, _ = norm_chunk(ch, lay, lo, hi)
                    names = [str(c).strip().lower() for c in ch.columns]
                    si = names.index("source") if "source" in names else None
                    ti = names.index("trade_id") if "trade_id" in names else None
                    if ti is not None:
                        ids.append(pd.to_numeric(ch.iloc[:, ti], errors="coerce").to_numpy(dtype="float64"))
                    if si is not None:
                        sv = ch.iloc[:, si].astype(str).str.strip()
                        for v in sv.unique():
                            m = (sv == v).to_numpy()
                            d = src_tot.setdefault(v, dict(rows=0, qty=0.0, notional=0.0))
                            d["rows"] += int(m.sum()); d["qty"] += float(qty[m].sum())
                            d["notional"] += float((qty[m] * px[m]).sum())
                        keep = (sv == "0").to_numpy()
                        if keep.any():
                            part0 = merge_parts(part0, agg_part(t_ms[keep], is_buy[keep], qty[keep],
                                                                px[keep], base))
                    minute = (t_ms // 60000) * 60000
                    frac = t_ms - minute
                    for mask, acc in ((frac < 1000, edge_lo), (frac >= 59000, edge_hi)):
                        if mask.any():
                            s = pd.Series(qty[mask]).groupby(minute[mask]).sum()
                            for k, v in s.items():
                                acc[int(k)] = acc.get(int(k), 0.0) + float(v)
                    base += len(ch)
            os.remove(dest)
            st.update(stats); st.update(feed=feedkey, pub="trades", day=pd_)
            st.pop("cfg_price_min", None); st.pop("cfg_price_runnerup_max", None)
            rep["sources"].append(st)
        lo, hi = day_bounds_ms(day)
        grid = np.arange(lo, hi, 60000, dtype="int64")
        qcol = "vol_quote" if "vol_quote" in cand.columns else "vol_ccy"
        ours = part.reindex(grid).fillna(0.0)[["vol", "quote", "n"]].rename(columns={"n": "trades"})
        # A7 diag fix: official vol_quote is in QUOTE currency per BASE coin, so our raw
        # (contract) turnover must be multiplied by ctVal before comparison.
        ours["quote"] = ours["quote"] * float(feed["ctval"])
        off = cand.reindex(grid)[["vol", qcol]].rename(columns={qcol: "quote"})
        alt = None
        if part0 is not None:
            alt = part0.reindex(grid).fillna(0.0)[["vol", "quote"]]
            alt["quote"] = alt["quote"] * float(feed["ctval"])
        rep["source_breakdown"] = src_tot
        zpos = np.flatnonzero(ours["trades"].to_numpy() == 0)
        co = cand.reindex(grid)
        rep["n_zero_trade_minutes"] = int(len(zpos))
        rep["zero_trade_minutes"] = [
            dict(ts_ms=int(grid[p]),
                 iso=datetime.datetime.fromtimestamp(int(grid[p]) / 1000, datetime.timezone.utc).isoformat(),
                 official_vol=float(off["vol"].iloc[p]), official_quote=float(off["quote"].iloc[p]),
                 official_o=float(co["o"].iloc[p]), official_h=float(co["h"].iloc[p]),
                 official_l=float(co["l"].iloc[p]), official_c=float(co["c"].iloc[p]))
            for p in zpos[:20]]
        if ids:
            allids = np.concatenate(ids)
            uniq, cnt = np.unique(allids, return_counts=True)
            rep["trade_id_duplicates"] = dict(rows=int(len(allids)), unique=int(len(uniq)),
                                              duplicated_ids=int((cnt > 1).sum()),
                                              rows_in_duplicated_ids=int(cnt[cnt > 1].sum()))
        rep["comparison"] = diag_compare(ours, off, alt, edge_lo, edge_hi)
        rep["ok"] = True
        print("DIAG DONE %s %s | vol dev=%d quote dev=%d" % (
            feedkey, day, rep["comparison"]["roles"]["vol"]["deviating"],
            rep["comparison"]["roles"]["quote"]["deviating"]), flush=True)
    except Exception as e:
        import traceback
        rep["ok"] = False
        rep["error"] = "%s: %s" % (type(e).__name__, e)
        rep["traceback"] = traceback.format_exc()[-4000:]
        print("DIAG FAILED: %s" % rep["error"], flush=True)
        raise
    finally:
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, sort_keys=True, default=str)
        print("DIAG REPORT -> %s" % rpath, flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--month", default=None)
    ap.add_argument("--probe", default=None, help="YYYY-MM-DD single-day probe (no HF push)")
    ap.add_argument("--diag-day", default=None, help="A6 diagnostic-only day (no parquet, no HF push)")
    ap.add_argument("--diag-feed", default="BTC_perpetual")
    ap.add_argument("--config", default=OX_CFG_PATH)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.diag_day:
        if a.diag_day[:7] not in cfg["months"]:
            raise SystemExit("diag day outside lane scope")
        diag_run(a.root, a.diag_day, a.diag_feed, cfg=cfg)
    elif a.probe:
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
