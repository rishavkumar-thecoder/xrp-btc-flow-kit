# -*- coding: utf-8 -*-
"""test_okx_collect.py — OFFLINE unit tests for the OKX OX4 lane. No network, no market data.

Run: python kit/test_okx_collect.py
Every gate must be shown to FAIL on adversarial input, not just pass on happy input.
"""
import os, sys, json, zipfile, tempfile, shutil
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import okx_collect as OC
import seal_guard as SG

CFG = OC.load_cfg()
DAY = "2026-01-05"
LO, HI = OC.day_bounds_ms(DAY)
NMIN = 1300
TMP = tempfile.mkdtemp(prefix="okx_test_")
FAILS = []
N = [0]


def check(name, fn):
    N[0] += 1
    try:
        fn()
        print("  ok  T%02d %s" % (N[0], name))
    except Exception as e:
        FAILS.append((name, repr(e)))
        print("  FAIL T%02d %s -> %r" % (N[0], name, e))


def raises(fn, frag):
    try:
        fn()
    except Exception as e:
        if frag not in str(e):
            raise AssertionError("wrong error %r (wanted %r)" % (str(e), frag))
        return
    raise AssertionError("expected failure containing %r" % frag)


def fixture():
    """Synthetic trades: NMIN traded minutes x 5 prints, then 140 empty minutes."""
    ts, px, qty, buy = [], [], [], []
    for m in range(NMIN):
        for k in range(5):
            ts.append(LO + m * 60000 + k * 1000)
            px.append(100.0 + m * 0.01 + k * 0.001)
            qty.append(1.0 + k)
            buy.append((m + k) % 2 == 0)
    t = np.array(ts, dtype="int64"); p = np.array(px); q = np.array(qty); b = np.array(buy)
    return t, b, q, p


T, B, Q, P = fixture()
PART = OC.agg_part(T, B, Q, P, 0)


def candles_from(part, ctval, contract="vol", base="volCcy", quote="volCcyQuote"):
    d = pd.DataFrame({"o": part["open"], "h": part["hi"], "l": part["lo"], "c": part["close"],
                      contract: part["vol"], base: part["vol"] * ctval, quote: part["quote"] * ctval})
    d.index.name = "ts"
    return d


def write_zip(path, df, header=True):
    csv = df.to_csv(index=(df.index.name == "ts"), header=header)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(os.path.basename(path).replace(".zip", ".csv"), csv)
    return path


CAND = candles_from(PART, 0.01)
CZIP = write_zip(os.path.join(TMP, "candle.zip"), CAND.reset_index())
# A2: OKX publication files are UTC+8 labelled, so a file labelled DAY starts at DAY-8h.
CAND_PUB = CAND.copy(); CAND_PUB.index = CAND_PUB.index - 8 * 3600000
CZIP_PUB = write_zip(os.path.join(TMP, "candle_pub.zip"), CAND_PUB.reset_index())


def t_pub_bounds():
    assert OC.pub_bounds_ms(DAY) == (LO - 8 * 3600000, LO + 16 * 3600000)
    assert OC.next_day("2026-01-31") == "2026-02-01"
    assert OC.next_day("2026-08-31") == "2026-09-01"


def t_stitch_utc_day():
    """File D covers [D-8h, D+16h); file D+1 covers [D+16h, D+40h). UTC day D needs both."""
    a = pd.DataFrame({"o": 1.0}, index=np.arange(LO - 8 * 3600000, LO + 16 * 3600000, 60000))
    b = pd.DataFrame({"o": 2.0}, index=np.arange(LO + 16 * 3600000, LO + 40 * 3600000, 60000))
    allc = pd.concat([a, b]).sort_index()
    s = OC.utc_day_slice(allc, DAY)
    assert len(s) == 1440 and s.index.min() == LO and s.index.max() == LO + 1439 * 60000
    v = s["o"].to_numpy()
    assert (v[:960] == 1.0).all() and (v[960:] == 2.0).all()


def t_duplicate_volume_columns():
    """Observed OKX spot layout: vol=base, vol_ccy==vol_quote (identical quote columns)."""
    d = pd.DataFrame({"o": PART["open"], "h": PART["hi"], "l": PART["lo"], "c": PART["close"],
                      "vol": PART["vol"], "vol_ccy": PART["quote"], "vol_quote": PART["quote"]})
    d.index = PART.index
    um = OC.identify_units(CFG, PART, d, "BTC_spot", DAY)
    assert um["ctval"] == 1.0 and um["base_col"] == "vol" and um["quote_col"] == "vol_ccy"
    assert um["evidence"]["_duplicate_columns"] == {"vol_quote": "vol_ccy"}


def t_boundary_sizes():
    b = OC.load_boundary(CFG)
    s = OC.load_sizes(CFG)
    assert len(b) == 4
    for fk, kinds in b.items():
        assert set(kinds) == {"trades", "candlesticks"}
        for kind, per_day in kinds.items():
            assert list(per_day) == ["2026-09-01"] and int(per_day["2026-09-01"]) > 0
            assert OC.size_for(s, b, fk, kind, "2026-09-01") == int(per_day["2026-09-01"])
            assert OC.size_for(s, b, fk, kind, "2026-01-05") == int(s[fk][kind]["2026-01-05"])
            try:
                OC.size_for(s, b, fk, kind, "2026-10-01")
                raise AssertionError("uncensused day was not refused")
            except KeyError:
                pass


def t_layout_okx_real_header():
    """Exact header observed in probe#3 run 50249526014 (OKX trades)."""
    ch = pd.DataFrame({"instrument_name": ["BTC-USDT"] * len(T), "trade_id": np.arange(len(T)) + 918331662,
                       "side": np.where(B, "buy", "sell"), "price": P, "size": Q, "created_time": T,
                       "source": np.zeros(len(T), dtype="int64")})
    st = {"cfg_price_min": 0.999, "cfg_price_runnerup_max": 0.5}
    lay = OC.resolve_layout(ch, list(ch.columns), LO, HI, CAND, st)
    assert lay["layout"] == "name_based"
    assert (lay["time"], lay["price"], lay["qty"], lay["side"], lay["sym"]) == (5, 3, 4, 2, 0), lay


def t_layout_source_flag_not_side():
    """Same rows, no header: the numeric 0/1 `source` column must NOT beat the buy/sell strings."""
    ch = pd.DataFrame({0: ["BTC-USDT"] * len(T), 1: np.arange(len(T)) + 918331662,
                       2: np.where(B, "buy", "sell"), 3: P, 4: Q, 5: T,
                       6: np.zeros(len(T), dtype="int64")})
    st = {"cfg_price_min": 0.999, "cfg_price_runnerup_max": 0.5}
    lay = OC.resolve_layout(ch, None, LO, HI, CAND, st)
    assert lay["side"] == 2 and lay["time"] == 5 and lay["price"] == 3 and lay["qty"] == 4, lay
    assert st["layout_evidence"]["side_candidates"] == [2, 6]


def t_units_xrp_perp_contracts():
    """Exact probe#4 evidence: vol=contracts, vol_ccy=base(x100), vol_quote=quote(x100).
    With 1.0 admissible as a ctVal the contract column would tie with the base column."""
    d = pd.DataFrame({"o": PART["open"], "h": PART["hi"], "l": PART["lo"], "c": PART["close"],
                      "vol": PART["vol"], "vol_ccy": PART["vol"] * 100.0,
                      "vol_quote": PART["quote"] * 100.0})
    d.index = PART.index
    um = OC.identify_units(CFG, PART, d, "XRP_perpetual", DAY)
    assert um["ctval"] == 100.0 and um["contract_col"] == "vol" and um["base_col"] == "vol_ccy"
    assert um["quote_col"] == "vol_quote"
    assert um["evidence"]["_declared_ctval"] == 100.0


def t_units_refuses_undeclared_multiplier():
    """A publisher change to an unregistered multiplier must STOP, not be adopted."""
    d = candles_from(PART, 10.0)   # 10.0 is in the diagnostic candidate list but NOT declared
    raises(lambda: OC.identify_units(CFG, PART, d, "XRP_perpetual", DAY), "G6b UNIT")


def t_toms():
    assert OC.to_ms([1767571200000])[0] == 1767571200000
    assert OC.to_ms([1767571200])[0] == 1767571200000
    assert OC.to_ms([1767571200000000])[0] == 1767571200000
    assert OC.to_ms([1767571200000000000])[0] == 1767571200000


def t_merge_order():
    a = OC.agg_part(T[:20], B[:20], Q[:20], P[:20], 0)
    b = OC.agg_part(T[20:40], B[20:40], Q[20:40], P[20:40], 20)
    m = OC.merge_parts(a, b)
    full = OC.agg_part(T[:40], B[:40], Q[:40], P[:40], 0)
    for c in ("vol", "quote", "n", "tbv", "tbq", "open", "close", "hi", "lo"):
        assert np.allclose(m[c].to_numpy(), full[c].reindex(m.index).to_numpy()), c


def t_grid():
    df, st = OC.day_frame(PART, DAY)
    assert len(df) == 1440 and list(df.columns) == OC.COLS
    assert st["traded_minutes"] == NMIN and st["trades"] == NMIN * 5
    empty = df.iloc[NMIN + 10]
    prev = df.iloc[NMIN + 9]
    assert empty["open"] == empty["high"] == empty["low"] == empty["close"] == prev["close"]
    assert empty["volume"] == 0 and empty["trade_count"] == 0


def t_header():
    assert OC.looks_like_header(["ts", "o", "h", "l", "c", "vol"])
    assert not OC.looks_like_header(["1767571200000", "100.0", "2", "buy"])
    assert not OC.looks_like_header(["a", "b"])


def t_read_candles():
    st = {}
    c = OC.read_candles(CZIP_PUB, DAY, st)
    assert len(c) == NMIN and st["candle_median_gap_ms"] == 60000.0
    assert set(["o", "h", "l", "c", "vol", "volccy", "volccyquote"]) <= set(c.columns)
    assert np.allclose(c["volccy"].to_numpy(), PART["vol"].to_numpy() * 0.01)


def t_read_candles_positional():
    st = {}
    p = write_zip(os.path.join(TMP, "candle_nohdr.zip"), CAND_PUB.reset_index(), header=False)
    c = OC.read_candles(p, DAY, st)
    assert len(c) == NMIN and not st["candle_cols"]["has_header"]
    assert np.allclose(c["o"].to_numpy(), PART["open"].to_numpy())


def t_layout_named():
    ch = pd.DataFrame({"instId": ["BTC-USDT-SWAP"] * len(T), "tradeId": np.arange(len(T)) + 5000000000,
                       "px": P, "sz": Q, "side": np.where(B, "buy", "sell"), "ts": T})
    st = {"cfg_price_min": 0.999, "cfg_price_runnerup_max": 0.5}
    lay = OC.resolve_layout(ch, list(ch.columns), LO, HI, CAND, st)
    assert lay["layout"] == "name_based" and lay["time"] == 5 and lay["price"] == 2 and lay["qty"] == 3 and lay["side"] == 4


def t_layout_positional():
    ch = pd.DataFrame({0: np.arange(len(T)) + 5000000000, 1: Q, 2: T,
                       3: np.where(B, "buy", "sell"), 4: P})
    st = {"cfg_price_min": 0.999, "cfg_price_runnerup_max": 0.5}
    lay = OC.resolve_layout(ch, None, LO, HI, CAND, st)
    assert lay["layout"] == "data_driven"
    assert (lay["time"], lay["price"], lay["qty"], lay["side"]) == (2, 4, 1, 3), lay
    ev = st["layout_evidence"]
    assert ev["price_containment"][4] == 1.0 and ev["price_containment"][1] == 0.0


def t_layout_ambiguous_price():
    ch = pd.DataFrame({0: Q, 1: T, 2: np.where(B, "buy", "sell"), 3: P, 4: P * 1.0})
    st = {"cfg_price_min": 0.999, "cfg_price_runnerup_max": 0.5}
    raises(lambda: OC.resolve_layout(ch, None, LO, HI, CAND, st), "price column ambiguous")


def t_units_contracts():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    assert um["ctval"] == 0.01 and um["base_col"] == "volCcy" and um["quote_col"] == "volCcyQuote"
    assert um["contract_col"] == "vol"
    ev = OC.assert_units(CFG, PART, CAND, um, "BTC_perpetual", DAY)
    assert ev["base"]["spread"] < 1e-9


def t_units_spot():
    c = candles_from(PART, 1.0, contract="vol", base="vol", quote="volCcyQuote")
    c = c.loc[:, ~c.columns.duplicated()]
    um = OC.identify_units(CFG, PART, c, "BTC_spot", DAY)
    assert um["ctval"] == 1.0 and um["base_col"] == "vol" and um["contract_col"] == "vol"


def t_units_out_of_candidates():
    c = candles_from(PART, 0.007)
    raises(lambda: OC.identify_units(CFG, PART, c, "BTC_perpetual", DAY), "G6b UNIT")


def t_units_drift():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    bad = CAND.copy(); bad["volCcy"] = bad["volCcy"] * 1.01
    raises(lambda: OC.assert_units(CFG, PART, bad, um, "BTC_perpetual", DAY), "UNIT DRIFT")


def t_scale():
    sp = OC.scale_part(PART, 0.01)
    assert np.allclose(sp["vol"].to_numpy(), PART["vol"].to_numpy() * 0.01)
    assert np.allclose(sp["tbq"].to_numpy(), PART["tbq"].to_numpy() * 0.01)
    assert np.allclose(sp["open"].to_numpy(), PART["open"].to_numpy())


def _ours():
    return OC.day_frame(OC.scale_part(PART, 0.01), DAY)[0]


def t_candle_exact():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    cs = OC.candle_compare(CFG, _ours(), CAND, um, "t")
    assert cs["minutes"] == NMIN and cs["absent_minutes"] == 1440 - NMIN
    assert cs["max_price_rel"] < 1e-12 and cs["max_volume_rel"] < 1e-12


def t_candle_shift():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    bad = CAND.copy(); bad.index = bad.index + 60000
    raises(lambda: OC.candle_compare(CFG, _ours(), bad, um, "t"), "CANDLE")


def t_candle_wrong_unit():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    df = OC.day_frame(PART, DAY)[0]          # forgot the ctVal scaling
    raises(lambda: OC.candle_compare(CFG, df, CAND, um, "t"), "CANDLE VOL")


def t_candle_price_corrupt():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    bad = CAND.copy(); bad.iloc[10, bad.columns.get_loc("c")] *= 1.0001
    raises(lambda: OC.candle_compare(CFG, _ours(), bad, um, "t"), "CANDLE PRICE")


def t_candle_invented_minutes():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    bad = CAND.drop(CAND.index[500])
    raises(lambda: OC.candle_compare(CFG, _ours(), bad, um, "t"), "absent from official")


def _ev(r, frac, n=5000):
    return dict(pooled_pearson_r=r, day_sign_frac=frac, pooled_minutes=n)


def t_side_gate():
    good = {"BTC": _ev(0.42, 1.0), "XRP": _ev(0.31, 0.9)}
    assert "PASS" in OC.side_gate(CFG, good, False)
    raises(lambda: OC.side_gate(CFG, {"BTC": _ev(0.05, 1.0), "XRP": _ev(0.31, 1.0)}, False), "pooled |r|")
    raises(lambda: OC.side_gate(CFG, {"BTC": _ev(0.42, 0.5), "XRP": _ev(0.31, 1.0)}, False), "day sign")
    raises(lambda: OC.side_gate(CFG, {"BTC": _ev(0.42, 1.0), "XRP": _ev(-0.31, 1.0)}, False), "signs disagree")
    raises(lambda: OC.side_gate(CFG, {"BTC": _ev(-0.42, 1.0), "XRP": _ev(-0.31, 1.0)}, False), "signs disagree")


def t_flip():
    p = PART.copy()
    d = {("BTC", "perpetual"): p}
    OC.flip_parts(d)
    assert np.allclose(d[("BTC", "perpetual")]["tbv"].to_numpy(), (PART["vol"] - PART["tbv"]).to_numpy())
    assert np.allclose(d[("BTC", "perpetual")]["tbq"].to_numpy(), (PART["quote"] - PART["tbq"]).to_numpy())


def t_scope():
    assert SG.assert_day("2026-08-31", None, CFG)["cls"] == "teacher"
    raises(lambda: SG.assert_day("2026-09-01", None, CFG), "SEALED TAIL REFUSED")
    raises(lambda: SG.assert_day("2026-12-01", None, CFG), "DAY OUT OF RANGE")
    assert CFG["spent_days"] == [] and CFG["zero_strategy_tests"] is True


def t_hosts():
    assert SG.assert_host("https://static.okx.com/cdn/okex/traderecords/trades/daily/20260101/X.zip", CFG)
    assert SG.assert_host("https://data.binance.vision/data/spot/monthly/klines/X/1m/X.zip", CFG)
    raises(lambda: SG.assert_host("https://public.bybit.com/x", CFG), "HOST NOT ALLOWED")
    raises(lambda: SG.assert_host("https://www.okx.com/api/v5/trade/order", CFG), "FORBIDDEN ENDPOINT")


def t_size_gate():
    """A5: candle anchors census-pinned EXACT; trades hash-locked with disclosed drift."""
    orig = OC.download
    dest = os.path.join(TMP, "fetch_gate.zip")
    n = os.path.getsize(CZIP)

    def fake(url, d, cfg, nbytes=None, cl=None):
        shutil.copyfile(CZIP, d)
        return dict(url=url, bytes=n if nbytes is None else nbytes, sha256="x",
                    content_length=cl, http_status=200)

    try:
        OC.download = lambda u, d, c: fake(u, d, c, cl=n)
        st = OC.fetch("https://static.okx.com/a.zip", dest, CFG, expect=n, pin=True)
        assert st["size_prereg"] == "MATCH" and st["zip_crc_ok"]
        raises(lambda: OC.fetch("https://static.okx.com/a.zip", dest, CFG, expect=n + 1, pin=True),
               "G6d ANCHOR SIZE MISMATCH")
        # trade drift: same bytes, census says n+5 -> DISCLOSED, never silent, never fatal
        st = OC.fetch("https://static.okx.com/a.zip", dest, CFG, expect=n + 5, pin=False)
        assert st["size_prereg"] == "DRIFT_DISCLOSED" and st["size_drift_bytes"] == -5
        assert st["zip_crc_ok"] and st["expected_bytes"] == n + 5
        # truncation: fewer bytes than the response's own Content-Length -> STOP
        OC.download = lambda u, d, c: fake(u, d, c, nbytes=n - 1, cl=n)
        raises(lambda: OC.fetch("https://static.okx.com/a.zip", dest, CFG, expect=n, pin=False),
               "G6d LENGTH MISMATCH")
    finally:
        OC.download = orig


def t_zip_integrity():
    """A5: a corrupt/truncated zip must STOP even when sizes are self-consistent."""
    orig = OC.download
    dest = os.path.join(TMP, "fetch_bad.zip")
    raw = open(CZIP, "rb").read()[:-20]   # chop the central directory

    def fake(url, d, cfg):
        with open(d, "wb") as fh:
            fh.write(raw)
        return dict(url=url, bytes=len(raw), sha256="x", content_length=len(raw), http_status=200)

    try:
        OC.download = fake
        raises(lambda: OC.fetch("https://static.okx.com/a.zip", dest, CFG, expect=len(raw), pin=False),
               "G6d ZIP INTEGRITY")
    finally:
        OC.download = orig


def t_engine_and_sizes():
    assert SG.assert_engine(OC.ENGINE, CFG) == CFG["engine_sha256"]
    sizes = OC.load_sizes(CFG)
    assert len(sizes) == 4
    for fk, kinds in sizes.items():
        assert set(kinds) == {"trades", "candlesticks"}
        for kind, per_day in kinds.items():
            assert len(per_day) == 243, (fk, kind, len(per_day))
            assert all(int(v) > 0 for v in per_day.values())


def _diag_frames(n=40, vol=100.0, px=50000.0):
    idx = np.arange(1767542400000, 1767542400000 + n * 60000, 60000, dtype="int64")
    ours = pd.DataFrame({"vol": vol, "quote": vol * px, "trades": 10}, index=idx)
    off = pd.DataFrame({"vol": vol, "quote": vol * px}, index=idx)
    return ours, off


def t_diag_exact_match():
    ours, off = _diag_frames()
    r = OC.diag_compare(ours, off)
    assert r["roles"]["vol"]["deviating"] == 0 and r["roles"]["quote"]["deviating"] == 0
    assert r["roles"]["vol"]["max_abs_rel"] < 1e-12
    assert r["worst_minutes"] == [] and r["n_adjacent_offsetting_pairs"] == 0


def t_diag_detects_extra_print():
    ours, off = _diag_frames()
    ts = ours.index[7]
    extra = 7.54749368800105  # percent-style excess, mirrors the real 2026-01-13 signature
    ours.loc[ts, "vol"] = ours.loc[ts, "vol"] * (1.0 + extra / 100.0)
    ours.loc[ts, "quote"] = ours.loc[ts, "quote"] * (1.0 + extra / 100.0)
    r = OC.diag_compare(ours, off)
    assert r["roles"]["vol"]["deviating"] == 1 and r["roles"]["quote"]["deviating"] == 1
    assert r["roles"]["vol"]["ours_gt_official"] == 1 and r["roles"]["vol"]["ours_lt_official"] == 0
    assert r["deviating_vol_and_quote"] == 1
    w = r["worst_minutes"][0]
    assert w["ts_ms"] == int(ts) and w["delta_vol"] < 0 and w["delta_quote"] < 0
    assert abs(w["ratio_vol"] - 1.0 / (1.0 + extra / 100.0)) < 1e-12


def t_diag_adjacent_offsetting_pair():
    ours, off = _diag_frames()
    a, b = ours.index[10], ours.index[11]
    ours.loc[a, "vol"] += 25.0
    ours.loc[b, "vol"] -= 25.0
    r = OC.diag_compare(ours, off)
    assert r["roles"]["vol"]["deviating"] == 2
    assert r["n_adjacent_offsetting_pairs"] == 1
    p = r["adjacent_offsetting_pairs"][0]
    assert p["ts_ms"] == int(a) and p["next_ts_ms"] == int(b)
    assert abs(p["delta"] + p["next_delta"]) < 1e-9


def t_diag_alternative_reconstruction():
    ours, off = _diag_frames()
    ts = ours.index[3]
    ours.loc[ts, "vol"] *= 1.2
    ours.loc[ts, "quote"] *= 1.2
    alt = ours.copy()
    alt.loc[ts, "vol"] = off.loc[ts, "vol"]
    alt.loc[ts, "quote"] = off.loc[ts, "quote"]
    r = OC.diag_compare(ours, off, alt=alt)
    assert r["roles"]["vol"]["deviating"] == 1
    assert r["alternative_reconstruction"]["vol"]["deviating"] == 0
    assert r["alternative_reconstruction"]["quote"]["deviating"] == 0


def t_diag_zero_volume_and_edges():
    ours, off = _diag_frames()
    z = ours.index[5]
    ours.loc[z, "vol"] = 0.0
    ours.loc[z, "quote"] = 0.0
    off.loc[z, "vol"] = 0.0
    off.loc[z, "quote"] = 0.0
    elo = {int(ours.index[7]): 12.5}
    ehi = {int(ours.index[7]): 3.5}
    ours.loc[ours.index[7], "vol"] *= 1.1
    r = OC.diag_compare(ours, off, edge_lo=elo, edge_hi=ehi)
    assert r["roles"]["vol"]["minutes"] == 39  # the zero-volume minute is excluded, not counted as drift
    assert r["roles"]["vol"]["deviating"] == 1
    w = r["worst_minutes"][0]
    assert w["qty_first_second"] == 12.5 and w["qty_last_second"] == 3.5


def _bump(cand, cols, positions, factor):
    c = cand.copy()
    for col in cols:
        v = c[col].to_numpy(dtype="float64").copy()
        for p in positions:
            v[p] = v[p] * factor
        c[col] = v
    return c


def t_a7_burst_minute_disclosed():
    """The REAL 2026-01-13T22:10Z signature: one minute +7.5475%, everything else exact."""
    cols = ["vol", "volCcy", "volCcyQuote"]
    bad = _bump(CAND, cols, [700], 1.0754749368800105)
    um = OC.identify_units(CFG, PART, bad, "BTC_perpetual", DAY)
    assert um["ctval"] == 0.01 and um["base_col"] == "volCcy" and um["contract_col"] == "vol"
    ev = OC.assert_units(CFG, PART, bad, um, "BTC_perpetual", DAY)
    for role in ("contract", "base", "quote"):
        assert ev[role]["n_dev"] == 1, (role, ev[role])
        assert ev[role]["frac_exact"] > 0.999
        assert abs(ev[role]["day_total_rel"]) < 0.01
        assert len(ev[role]["exceptions"]) == 1
        assert abs(ev[role]["exceptions"][0]["rel"] - 0.0754749368800105) < 1e-9


def t_a8_eight_minutes_rejected():
    bad = _bump(CAND, ["vol", "volCcy", "volCcyQuote"], [100, 200, 300, 400, 500, 600, 700, 800], 1.02)
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    raises(lambda: OC.assert_units(CFG, PART, bad, um, "BTC_perpetual", DAY), "UNIT DRIFT")


def t_a8_gross_minute_rejected():
    bad = _bump(CAND, ["vol", "volCcy", "volCcyQuote"], [700], 1.51)
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    raises(lambda: OC.assert_units(CFG, PART, bad, um, "BTC_perpetual", DAY), "UNIT DRIFT")


def t_a8_xrp_two_minute_signature():
    """REAL 2026-01-13 XRP perp: 22:10Z +9.677%, 22:11Z +22.014%, official > tape."""
    c = CAND.copy()
    for col in ("vol", "volCcy", "volCcyQuote"):
        v = c[col].to_numpy(dtype="float64").copy()
        v[700] *= 1.0967672958174666
        v[701] *= 1.220144793864581
        c[col] = v
    um = OC.identify_units(CFG, PART, c, "BTC_perpetual", DAY)
    ev = OC.assert_units(CFG, PART, c, um, "BTC_perpetual", DAY)
    for role in ("contract", "base", "quote"):
        assert ev[role]["n_dev"] == 2 and ev[role]["ok"]
        assert abs(ev[role]["day_total_rel"]) < 0.01
        assert len(ev[role]["exceptions"]) == 2


def t_a8_deferred_collection():
    """A8: a breach can be COLLECTED instead of raised, so one run reports the whole month."""
    bad = _bump(CAND, ["vol", "volCcy", "volCcyQuote"], [100, 200, 300, 400, 500, 600, 700, 800], 1.02)
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    bag = []
    ev = OC.assert_units(CFG, PART, bad, um, "BTC_perpetual", DAY, collect=bag)
    assert len(bag) == 3 and all("UNIT DRIFT" in m for m in bag)
    assert ev["contract"]["ok"] is False
    df, _ = OC.day_frame(OC.scale_part(PART, um["ctval"]), DAY)
    bag2 = []
    cs = OC.candle_compare(CFG, df, bad, um, "a8-defer", collect=bag2)
    assert len(bag2) == 2 and all("CANDLE VOL" in m for m in bag2)
    assert cs["n_dev_volume"] == 8


def t_a7_day_total_rejected():
    idx = np.arange(1440, dtype="int64") * 60000 + LO
    ours = pd.Series(100.0, index=idx)
    ours.iloc[900] = 20000.0
    off = ours.copy()
    off.iloc[900] = off.iloc[900] * 1.09  # 9% on a dominant minute -> >1% of the day
    ev = OC._vol_evidence(ours, off, want=1.0, tol=1e-9)
    assert ev["n_dev"] == 1 and ev["max_dev_rel"] < 0.10
    assert abs(ev["day_total_rel"]) > 0.01
    assert not OC._ok_units(ev, CFG, 1.0)


def t_a7_candle_compare_discloses_and_rejects():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    df, _ = OC.day_frame(OC.scale_part(PART, um["ctval"]), DAY)
    ok = _bump(CAND, ["volCcy", "volCcyQuote"], [700], 1.0754749368800105)
    cs = OC.candle_compare(CFG, df, ok, um, "a7-ok")
    assert cs["n_dev_volume"] == 1 and cs["n_dev_turnover"] == 1
    assert len(cs["exceptions"]) == 2 and cs["max_price_rel"] == 0.0
    bad = _bump(CAND, ["volCcy", "volCcyQuote"], [100, 200, 300, 400, 500, 600, 700, 800], 1.02)
    raises(lambda: OC.candle_compare(CFG, df, bad, um, "a7-bad"), "CANDLE VOL")


def t_a7_price_exception_never_allowed():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    df, _ = OC.day_frame(OC.scale_part(PART, um["ctval"]), DAY)
    bad = _bump(CAND, ["c"], [700], 1.000001)
    raises(lambda: OC.candle_compare(CFG, df, bad, um, "a7-price"), "CANDLE PRICE")


def _extra_empty_minute(traded):
    """Append an official candle row for a minute where our tape has NO trades."""
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    df, _ = OC.day_frame(OC.scale_part(PART, um["ctval"]), DAY)
    ts = LO + NMIN * 60000
    last = float(PART["close"].iloc[-1])
    row = pd.DataFrame({"o": [last], "h": [last], "l": [last], "c": [last],
                        "vol": [10.0 if traded else 0.0],
                        "volCcy": [0.1 if traded else 0.0],
                        "volCcyQuote": [10.0 if traded else 0.0]}, index=[ts])
    return um, df, pd.concat([CAND, row]).sort_index()


def t_a9_empty_minute_both_sides_ok():
    """REAL XRP_spot 2026-01-13T04:50Z: official vol=0, o=h=l=c=prev close, tape empty too."""
    um, df, cand = _extra_empty_minute(traded=False)
    cs = OC.candle_compare(CFG, df, cand, um, "a9-empty")
    assert cs["empty_minutes_both"] == 1
    assert cs["n_dev_volume"] == 0 and cs["n_dev_turnover"] == 0
    assert cs["max_price_rel"] == 0.0


def t_a9_tape_gap_rejected():
    """Official traded a minute our tape does not have -> still a hard failure."""
    um, df, cand = _extra_empty_minute(traded=True)
    raises(lambda: OC.candle_compare(CFG, df, cand, um, "a9-gap"), "CANDLE COVERAGE")


def t_a10_price_exception_on_burst_minute_ok():
    """REAL XRP perp 22:11Z: the tape gap also lowers our HIGH by 1.84e-4 on that minute."""
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    df, _ = OC.day_frame(OC.scale_part(PART, um["ctval"]), DAY)
    c = _bump(CAND, ["vol", "volCcy", "volCcyQuote"], [700], 1.220144793864581)
    c = _bump(c, ["h"], [700], 1.000184)
    cs = OC.candle_compare(CFG, df, c, um, "a10-ok")
    assert cs["n_dev_volume"] == 1 and cs["n_dev_price"] == 1
    assert cs["max_price_rel_exact"] == 0.0 and cs["max_price_rel"] > 1e-9
    assert any(e["role"] == "price_high" for e in cs["exceptions"])


def t_a10_price_exception_too_big_rejected():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    df, _ = OC.day_frame(OC.scale_part(PART, um["ctval"]), DAY)
    c = _bump(CAND, ["vol", "volCcy", "volCcyQuote"], [700], 1.22)
    c = _bump(c, ["h"], [700], 1.01)  # 1% >> 25 bps bound
    raises(lambda: OC.candle_compare(CFG, df, c, um, "a10-big"), "CANDLE PRICE")


def t_a10_price_exception_off_burst_rejected():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    df, _ = OC.day_frame(OC.scale_part(PART, um["ctval"]), DAY)
    c = _bump(CAND, ["vol", "volCcy", "volCcyQuote"], [700], 1.22)
    c = _bump(c, ["h"], [800], 1.000184)  # different minute, no volume exception there
    raises(lambda: OC.candle_compare(CFG, df, c, um, "a10-off"), "CANDLE PRICE")


# --------------------------------------------------------------------------------------
# A11: QUARANTINE tier. A materially-incomplete day is a NEW outcome (persisted + excluded),
# never a silent pass. These tests prove both the rescue AND the retained detection power.
# --------------------------------------------------------------------------------------
def _qrep(fk="XRP_perpetual", day="2026-02-07", nd=9, worst=0.62, dt=0.039, dtt=0.0389,
          price_rel=0.00375, median_scale=1.0, sign=1.0, drift=False, minutes=1440):
    ct = {"XRP_perpetual": 100.0, "BTC_perpetual": 0.01}.get(fk, 1.0)
    ts = [1770000000000 + i * 60000 for i in range(nd)]
    exc = [dict(role="volume", ts_ms=t, rel=sign * (worst if i == 0 else 0.05))
           for i, t in enumerate(ts)]
    exc += [dict(role="quote_volume", ts_ms=t, rel=sign * (worst if i == 0 else 0.05))
            for i, t in enumerate(ts)]
    if price_rel is not None:
        exc.append(dict(role="price_close", ts_ms=ts[0], rel=price_rel))
    cs = dict(minutes=minutes, absent_minutes=0, max_price_rel=price_rel or 0.0,
              max_price_rel_exact=0.0, max_volume_rel=worst, max_turnover_rel=worst,
              n_dev_volume=nd, n_dev_turnover=nd, n_dev_price=1 if price_rel is not None else 0,
              exceptions=exc, day_total_volume_rel=sign * dt, day_total_turnover_rel=sign * dtt,
              empty_minutes_both=0)

    def urole(want):
        return dict(col="c", ratio=want * median_scale, spread=worst, minutes=minutes, n_dev=nd,
                    frac_exact=1.0 - nd / float(minutes), day_total_rel=sign * dt,
                    exceptions=[dict(ts_ms=t, rel=sign * 0.05) for t in ts], ok=False)

    ud = dict(contract=urole(1.0), base=urole(ct), quote=urole(ct))
    src = []
    for dd in (day, OC.next_day(day)):
        src.append(dict(feed=fk, pub="candlesticks", day=dd, size_prereg="MATCH", url="c" + dd))
        src.append(dict(feed=fk, pub="trades", day=dd,
                        size_prereg="DRIFT_DISCLOSED" if drift else "MATCH", url="t" + dd))
    return dict(candle_cmp={fk: {day: cs}}, units={fk: dict(ctval=ct, per_day={day: ud})}, sources=src)


def _qbreach(fk="XRP_perpetual", day="2026-02-07", price_ts=1770000000000, price_rel=0.00375):
    b = ["UNIT DRIFT %s %s %s: ratio=1.0 spread=0.62 want=1.0 n_dev=9 day_total=0.039" % (fk, day, r)
         for r in ("contract", "base", "quote")]
    b += ["CANDLE VOL %s@%s %s max rel 0.62 n_dev=9 day_total=0.039 (policy breach)" % (fk, day, r)
          for r in ("volume", "quote_volume")]
    if price_rel is not None:
        b.append("CANDLE PRICE %s@%s close max rel %.3g at minute %d (ours=1.0 official=1.0)"
                 % (fk, day, price_rel, price_ts))
    return b


def t_a11_quarantine_rescues_feb07_signature():
    rep = _qrep()
    days = ["2026-02-%02d" % i for i in range(1, 29)]
    qr = OC.classify_quarantine(CFG, rep, _qbreach(), days)
    assert len(rep["candle_cmp"]["XRP_perpetual"]["2026-02-07"]["exceptions"]) == 19
    assert qr["caps_ok"] is True and len(qr["records"]) == 1, qr["rejected"]
    assert qr["fatal"] == [] and qr["days"] == ["2026-02-07"]
    assert qr["records"][0]["usable"] is False and qr["records"][0]["trade_drift_free"] is True
    assert len(qr["forgiven"]) == 6


def t_a11_invented_volume_is_fatal():
    """Tape EXCEEDING official is invention, not omission -> never quarantinable."""
    rep = _qrep(sign=-1.0)
    qr = OC.classify_quarantine(CFG, rep, _qbreach(), ["2026-02-07"])
    assert qr["records"] == [] and len(qr["fatal"]) == 6
    assert any("invention" in r or "omission" in r for r in qr["rejected"][0]["reasons"])


def t_a11_day_total_over_cap_is_fatal():
    rep = _qrep(dt=0.12, dtt=0.12)
    qr = OC.classify_quarantine(CFG, rep, _qbreach(), ["2026-02-07"])
    assert qr["records"] == [] and qr["fatal"]


def t_a11_wrong_multiplier_is_fatal():
    """A quarantined day may never hide a broken unit identity (median must stay exact)."""
    rep = _qrep(median_scale=1.01)
    qr = OC.classify_quarantine(CFG, rep, _qbreach(), ["2026-02-07"])
    assert qr["records"] == [] and qr["fatal"]
    assert any("multiplier identity broken" in r for r in qr["rejected"][0]["reasons"])


def t_a11_trade_byte_drift_is_fatal():
    rep = _qrep(drift=True)
    qr = OC.classify_quarantine(CFG, rep, _qbreach(), ["2026-02-07"])
    assert qr["records"] == [] and qr["fatal"]
    assert any("byte drift" in r for r in qr["rejected"][0]["reasons"])


def t_a11_price_off_burst_is_fatal():
    rep = _qrep()
    b = _qbreach(price_ts=1770000000000 + 30 * 60000)   # a minute with NO volume deviation
    qr = OC.classify_quarantine(CFG, rep, b, ["2026-02-07"])
    assert qr["records"] == [] and qr["fatal"]


def t_a11_price_beyond_bound_is_fatal():
    rep = _qrep(price_rel=0.02)                          # 200 bps > 100 bps quarantine bound
    qr = OC.classify_quarantine(CFG, rep, _qbreach(price_rel=0.02), ["2026-02-07"])
    assert qr["records"] == [] and qr["fatal"]


def t_a11_too_many_minutes_is_fatal():
    rep = _qrep(nd=40)                                   # 40 > 29-minute cap
    qr = OC.classify_quarantine(CFG, rep, _qbreach(), ["2026-02-07"])
    assert qr["records"] == [] and qr["fatal"]


def t_a11_caps_forbid_cherry_picking():
    """3 breaching days -> NOTHING is quarantined (systematic breakage must fail closed)."""
    days = ["2026-02-07", "2026-02-08", "2026-02-09"]
    rep = _qrep()
    for d in days[1:]:
        src = _qrep(day=d)
        rep["candle_cmp"]["XRP_perpetual"][d] = src["candle_cmp"]["XRP_perpetual"][d]
        rep["units"]["XRP_perpetual"]["per_day"][d] = src["units"]["XRP_perpetual"]["per_day"][d]
        rep["sources"] += src["sources"]
    breaches = []
    for d in days:
        breaches += _qbreach(day=d)
    qr = OC.classify_quarantine(CFG, rep, breaches, days)
    assert qr["caps_ok"] is False and qr["records"] == [] and len(qr["fatal"]) == 18


def t_a11_unknown_breach_shape_stays_fatal():
    rep = _qrep()
    b = _qbreach() + ["SOMETHING NEW AND UNRECOGNISED XRP_perpetual 2026-02-07"]
    qr = OC.classify_quarantine(CFG, rep, b, ["2026-02-07"])
    assert len(qr["records"]) == 1
    assert qr["fatal"] == ["SOMETHING NEW AND UNRECOGNISED XRP_perpetual 2026-02-07"]


def t_a11_full_disclosure_above_ten_minutes():
    """A11 raised the disclosure list cap: 15 deviating minutes must ALL be disclosed."""
    idx = np.arange(1440, dtype="int64") * 60000 + LO
    ours = pd.Series(100.0, index=idx)
    off = ours.copy()
    for p in range(15):
        off.iloc[100 + p] = off.iloc[100 + p] * 1.05
    ev = OC._vol_evidence(ours, off, want=1.0, tol=1e-9, top=OC.EXC_LIST_MAX)
    assert ev["n_dev"] == 15 and len(ev["exceptions"]) == 15


# --------------------------------------------------------------------------------------
# A12: tick-boundary price exception. A price off a burst minute is disclosed ONLY when the
# minute's volume AND turnover are machine-exact and |ours-official| <= 1 tick. Capped per day.
# Proves both the rescue (June 22 signature) and the retained detection power.
# --------------------------------------------------------------------------------------
def _addabs(cand, col, positions, delta):
    c = cand.copy()
    v = c[col].to_numpy(dtype="float64").copy()
    for p in positions:
        v[p] = v[p] + delta
    c[col] = v
    return c


def t_a12_tick_boundary_disclosed():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    c = _addabs(CAND, "c", [700], 0.1)                      # exactly one BTC tick (0.1)
    cs = OC.candle_compare(CFG, _ours(), c, um, "BTC_perpetual@" + DAY)
    assert cs["n_dev_price_tick"] == 1 and cs["n_dev_price"] == 0 and cs["n_dev_volume"] == 0
    assert cs["max_price_rel"] > 1e-9 and cs["max_price_rel_exact"] == 0.0
    pe = [e for e in cs["exceptions"] if e["role"] == "price_tick_close"]
    assert len(pe) == 1 and abs(pe[0]["abs_diff"] - 0.1) < 1e-9


def t_a12_tick_three_cells_ok():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    c = _addabs(CAND, "c", [700], 0.1)
    c = _addabs(c, "o", [701], 0.1)
    c = _addabs(c, "h", [701], 0.1)
    cs = OC.candle_compare(CFG, _ours(), c, um, "BTC_perpetual@" + DAY)
    assert cs["n_dev_price_tick"] == 3 and cs["n_dev_price"] == 0 and cs["n_dev_volume"] == 0


def t_a12_two_ticks_rejected():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    c = _addabs(CAND, "c", [700], 0.2)                      # two ticks -> beyond the bound
    raises(lambda: OC.candle_compare(CFG, _ours(), c, um, "BTC_perpetual@" + DAY), "CANDLE PRICE")


def t_a12_tick_requires_exact_volume():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    c = _bump(CAND, ["vol", "volCcy", "volCcyQuote"], [700], 1.0000001)  # rel 1e-7, undisclosed
    c = _addabs(c, "c", [700], 0.1)
    raises(lambda: OC.candle_compare(CFG, _ours(), c, um, "BTC_perpetual@" + DAY), "CANDLE PRICE")


def t_a12_tick_cell_cap_rejected():
    um = OC.identify_units(CFG, PART, CAND, "BTC_perpetual", DAY)
    c = CAND.copy()
    for p in (700, 701, 702, 703, 704):                     # 5 cells > per-day cap 4
        c = _addabs(c, "c", [p], 0.1)
    raises(lambda: OC.candle_compare(CFG, _ours(), c, um, "BTC_perpetual@" + DAY), "CANDLE PRICE")


def main():
    print("OFFLINE OKX TESTS (no network)")
    for name, fn in sorted(globals().items()):
        if name.startswith("t_") and callable(fn):
            check(name[2:], fn)
    shutil.rmtree(TMP, ignore_errors=True)
    print("%d/%d passed" % (N[0] - len(FAILS), N[0]))
    if FAILS:
        for n, e in FAILS:
            print("FAILED %s: %s" % (n, e))
        raise SystemExit(1)
    print("ALL OKX OFFLINE TESTS PASS")


if __name__ == "__main__":
    main()
