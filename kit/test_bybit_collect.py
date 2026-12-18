# -*- coding: utf-8 -*-
"""test_bybit_collect.py — offline unit tests for the BY4 data-only lane. No network, no spend."""
import os, sys, json, gzip, tempfile, re
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bybit_collect as BC
import seal_guard as SG
import parquet_io as PQ

CFG = BC.load_cfg()
DAY = "2026-01-01"
LO, HI = BC.day_bounds_ms(DAY)
N = [0]


def ok(name):
    N[0] += 1
    print("ok T%d_%s" % (N[0], name))


def raises(fn, frag=None):
    try:
        fn()
    except Exception as e:
        if frag and frag.lower() not in str(e).lower():
            raise AssertionError("wrong error: %s (want %s)" % (e, frag))
        return
    raise AssertionError("expected failure did not happen")


# T1 lane scope + allowlist guards
raises(lambda: SG.assert_host("https://data.binance.vision/x", CFG), "HOST NOT ALLOWED")
raises(lambda: SG.assert_host("https://api.bybit.com/v5/order/create", CFG), "FORBIDDEN")
SG.assert_host("https://public.bybit.com/trading/XRPUSDT/XRPUSDT2026-01-01.csv.gz", CFG)
SG.assert_host("https://api.bybit.com/v5/market/kline?category=linear", CFG)
SG.assert_host("https://api.bytick.com/v5/market/kline?category=spot", CFG)
assert SG.day_class("2026-01-01", CFG)[0] == "teacher"
assert SG.day_class("2026-08-31", CFG)[0] == "teacher"
assert SG.day_class("2026-09-01", CFG)[0] == "sealed_tail"
assert SG.day_class("2026-12-01", CFG)[0] == "out_of_range"
raises(lambda: SG.assert_day("2026-09-01", None, CFG), "SEALED TAIL")
raises(lambda: SG.assert_day("2025-12-31", None, CFG), "OUT OF RANGE")
ok("lane_scope_and_allowlist")

# T2 header sniffing (trading + spot layouts), fail-closed on unknown
tr = "timestamp,symbol,side,size,price,tickDirection,trdMatchID,grossValue,homeNotional,foreignNotional".split(",")
c = BC.sniff_columns(tr)
assert c["time"] == 0 and c["side"] == 2 and c["qty"] == 3 and c["price"] == 4 and c["notional"] == 9
sp = ["id", "symbol", "price", "qty", "side", "time"]
c2 = BC.sniff_columns(sp)
assert c2["time"] == 5 and c2["qty"] == 3 and c2["notional"] is None
# exact observed Bybit spot layout (probe#4 50184510290): header names misaligned vs data;
# positional truth = [ts_ms, price, qty_base, side_str, side_num]
c3 = BC.sniff_columns(["id", "timestamp", "price", "volume", "side"])
assert c3["symbol"] is None and c3["time"] == 0 and c3["price"] == 1 and c3["qty"] == 2 and c3["side"] == 3
assert c3["side_num"] == 4 and c3["layout"] == "spot_positional"
raises(lambda: BC.sniff_columns(["a", "b", "c"]), "missing")
ok("header_sniff_layouts")

# T3 timestamp unit detection -> exact ms
base = LO + 61000
for vals, want in [([base / 1e3], base), ([base], base), ([base * 1e3], base), ([base * 1e6], base)]:
    got = BC.to_ms(np.array(vals, dtype="float64"))
    assert int(got[0]) == base, (vals, got)
ok("timestamp_units")

# T4 chunk aggregation + order-safe merge (hand-computed)
t1 = np.array([LO + 302000, LO + 301000, LO + 303000], dtype="int64")
q1 = np.array([2.0, 1.0, 3.0]); p1 = np.array([100.0, 99.0, 101.0]); b1 = np.array([True, False, True])
t2 = np.array([LO + 300500, LO + 540000], dtype="int64")
q2 = np.array([1.0, 2.0]); p2 = np.array([98.0, 105.0]); b2 = np.array([True, False])
a = BC.agg_part(t1, b1, q1, p1, 0)
b = BC.agg_part(t2, b2, q2, p2, 3)
m = BC.merge_parts(a, b)
m5 = m.loc[LO + 300000]
assert m5["open"] == 98.0 and m5["close"] == 101.0 and m5["hi"] == 101.0 and m5["lo"] == 98.0
assert m5["vol"] == 7.0 and m5["quote"] == 700.0 and m5["n"] == 4
assert m5["tbv"] == 6.0 and m5["tbq"] == 601.0
m9 = m.loc[LO + 540000]
assert m9["open"] == 105.0 and m9["close"] == 105.0 and m9["tbq"] == 0.0
m_rev = BC.merge_parts(b, a)
pd.testing.assert_frame_equal(m.sort_index(), m_rev.sort_index())
ok("agg_merge_order_safe_hand_computed")

# T5 taker split identity on random data
rng = np.random.default_rng(7)
t = LO + rng.integers(0, 86400000, 5000)
q = rng.random(5000) + 0.01; p = 2.0 + rng.random(5000); bu = rng.random(5000) > 0.5
pp = BC.agg_part(t, bu, q, p, 0)
assert abs(pp["tbq"].sum() - (q * p)[bu].sum()) < 1e-6
assert abs(pp["quote"].sum() - (q * p).sum()) < 1e-6
assert abs(pp["tbv"].sum() - q[bu].sum()) < 1e-9
assert int(pp["n"].sum()) == 5000
ok("taker_split_identities")

# T6 full-grid day frame: gap fill, leading fill, exact 1440
df, st = BC.day_frame(m, DAY)
assert len(df) == 1440 and list(df.columns) == PQ.COLS
assert st["traded_minutes"] == 2 and st["leading_fill"] == 5 and st["trades"] == 5
r0 = df.iloc[0]; assert r0.open == 98.0 and r0.close == 98.0 and r0.volume == 0.0
r6 = df.iloc[6]; assert r6.open == r6.high == r6.low == r6.close == 101.0 and r6.trade_count == 0
r10 = df.iloc[10]; assert r10.close == 105.0 and r10.volume == 0.0
assert (df.close_time_ms == df.open_time_ms + 59999).all()
assert not df.isna().any().any()
ok("day_frame_grid_and_fills")

# T7 REST comparator: exact pass, tamper fail, coverage fail
rest = {LO + 300000: [98.0, 101.0, 98.0, 101.0, 7.0, 700.0],
        LO + 540000: [105.0, 105.0, 105.0, 105.0, 2.0, 210.0],
        LO + 60000: [99.0, 99.0, 99.0, 99.0, 0.0, 0.0]}
r = BC.rest_compare(CFG, df, rest, "unit")
assert r["minutes"] == 2 and r["max_price_rel"] == 0.0
bad = dict(rest); bad[LO + 300000] = [98.0, 101.5, 98.0, 101.0, 7.0, 700.0]
raises(lambda: BC.rest_compare(CFG, df, bad, "unit"), "REST PRICE")
bad2 = dict(rest); bad2[LO + 120000] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
raises(lambda: BC.rest_compare(CFG, df, bad2, "unit"), "COVERAGE")
bad3 = dict(rest); bad3[LO + 300000] = [98.0, 101.0, 98.0, 101.0, 7.5, 700.0]
raises(lambda: BC.rest_compare(CFG, df, bad3, "unit"), "REST VOL")
ok("rest_comparator_fail_closed")

# T8 parquet round-trip via PQ.pack (4 feeds, 1 day)
kls = {("BTC", "spot"): df, ("BTC", "perpetual"): df, ("XRP", "spot"): df, ("XRP", "perpetual"): df}
with tempfile.TemporaryDirectory() as td:
    pinfo = PQ.pack(kls, os.path.join(td, "flow.parquet"))
    back = pd.read_parquet(os.path.join(td, "flow.parquet"))
    assert pinfo["rows"] == 1440 * 4 == len(back)
    assert set(back.asset) == {"BTC", "XRP"} and set(back.market) == {"spot", "perpetual"}
    g = back[(back.asset == "XRP") & (back.market == "perpetual")].drop(columns=["asset", "market"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(g, df)
ok("parquet_roundtrip")

# T9 row validation rejects bad side/symbol/qty/window
hdr = ["timestamp", "symbol", "side", "size", "price"]
def mk(side="Buy", sym="XRPUSDT", size=1.0, ts=None):
    return pd.DataFrame([[ (ts if ts is not None else (LO + 1000) / 1e3), sym, side, size, 2.0]], columns=hdr)
cols = BC.sniff_columns(hdr)
BC.norm_chunk(mk(), cols, "XRPUSDT", LO, HI)
raises(lambda: BC.norm_chunk(mk(side="Unknown"), cols, "XRPUSDT", LO, HI), "side")
raises(lambda: BC.norm_chunk(mk(sym="ETHUSDT"), cols, "XRPUSDT", LO, HI), "symbol")
raises(lambda: BC.norm_chunk(mk(size=0.0), cols, "XRPUSDT", LO, HI), "qty")
raises(lambda: BC.norm_chunk(mk(ts=(LO - 5000) / 1e3), cols, "XRPUSDT", LO, HI), "WINDOW")
# symbol-less spot positional layout: [ts_ms, price, qty_base, side_str, side_num]
hdr_ns = ["id", "timestamp", "price", "volume", "side"]
cols_ns = BC.sniff_columns(hdr_ns)
df_ns = pd.DataFrame([[LO + 1000, 2.0, 1.0, "buy", 0]], columns=hdr_ns)
t_ns, b_ns, q_ns, p_ns, _ = BC.norm_chunk(df_ns, cols_ns, "XRPUSDT", LO, HI)
assert int(t_ns[0]) == LO + 1000 and bool(b_ns[0]) is True and q_ns[0] == 1.0 and p_ns[0] == 2.0
df_bad = pd.DataFrame([[LO + 1000, 2.0, 1.0, "Neutral", 0]], columns=hdr_ns)
raises(lambda: BC.norm_chunk(df_bad, cols_ns, "XRPUSDT", LO, HI), "side")
df_dis = pd.DataFrame([[LO + 1000, 2.0, 1.0, "buy", 1]], columns=hdr_ns)  # aux numeric disagrees
t_d, b_d, q_d, p_d, _ = BC.norm_chunk(df_dis, cols_ns, "XRPUSDT", LO, HI)
assert bool(b_d[0]) is True   # side from STRING col3 is authoritative; aux col4 ignored
ok("row_validation_fail_closed")

# T10 notional cross-check gate via synthetic gz (stream_zip end-to-end)
with tempfile.TemporaryDirectory() as td:
    good = os.path.join(td, "good.csv.gz"); badp = os.path.join(td, "bad.csv.gz")
    rows = [[(LO + 1000) / 1e3, "XRPUSDT", "Buy", 2.0, 2.5, "PlusTick", "id1", 0, 2.0, 5.0],
            [(LO + 70000) / 1e3, "XRPUSDT", "Sell", 1.0, 2.6, "MinusTick", "id2", 0, 1.0, 2.6]]
    head = "timestamp,symbol,side,size,price,tickDirection,trdMatchID,grossValue,homeNotional,foreignNotional"
    for path, mult in [(good, 1.0), (badp, 1.01)]:
        with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
            f.write(head + "\n")
            for r in rows:
                r = list(r); r[9] = r[9] * mult
                f.write(",".join(str(x) for x in r) + "\n")
    st = {}; part = BC.stream_zip(good, "XRPUSDT", LO, HI, CFG, st)
    assert st["rows"] == 2 and st["notional_rel_diff"] < 1e-9
    assert part.loc[LO, "tbq"] == 5.0 and part.loc[LO, "quote"] == 5.0
    assert part.loc[LO + 60000, "quote"] == 2.6 and part.loc[LO + 60000, "tbq"] == 0.0
    raises(lambda: BC.stream_zip(badp, "XRPUSDT", LO, HI, CFG, {}), "NOTIONAL")
ok("notional_gate_stream_zip")

# T11 HF prefix isolation regex
rx = CFG["hf_prefix_regex"]
for m in CFG["months"]:
    assert re.match(rx, CFG["hf_prefix_template"].format(month=m))
for badp in ["parquet", "parquet_july", "parquet_2026-01", "parquet_bybit_2026-09", "parquet_bybit_2025-01"]:
    assert not re.match(rx, badp), badp
ok("hf_prefix_isolation")

# T12 calendar + bounds
assert len(BC.month_days("2026-02")) == 28 and len(BC.month_days("2026-01")) == 31
assert len(BC.month_days("2026-08")) == 31
lo, hi = BC.month_bounds_ms("2026-01")
assert hi - lo == 31 * 86400000
lo2, hi2 = BC.month_bounds_ms("2026-12")
assert hi2 - lo2 == 31 * 86400000  # year rollover
assert sum(len(BC.month_days(m)) for m in CFG["months"]) == 243
ok("calendar_243_days")

# T13 numeric side_map path on a name-based header (generic), fail-closed
hdr_gen = ["timestamp", "symbol", "side", "size", "price"]
cols_gen = BC.sniff_columns(hdr_gen)
def mkg(side):
    return pd.DataFrame([[(LO + 1000) / 1e3, "BTCUSDT", side, 3.0, 2.0]], columns=hdr_gen)
t, b, q, p, ns = BC.norm_chunk(mkg("0"), cols_gen, "BTCUSDT", LO, HI, side_map=BC.PROVISIONAL_SPOT_MAP)
assert bool(b[0]) is True and q[0] == 3.0 and p[0] == 2.0
t, b, q, p, ns = BC.norm_chunk(mkg("1"), cols_gen, "BTCUSDT", LO, HI, side_map=BC.PROVISIONAL_SPOT_MAP)
assert bool(b[0]) is False
t, b, q, p, ns = BC.norm_chunk(mkg("1"), cols_gen, "BTCUSDT", LO, HI, side_map={"0": "sell", "1": "buy"})
assert bool(b[0]) is True
raises(lambda: BC.norm_chunk(mkg("0"), cols_gen, "BTCUSDT", LO, HI), "side")          # no map -> fail
raises(lambda: BC.norm_chunk(mkg("2"), cols_gen, "BTCUSDT", LO, HI, side_map=BC.PROVISIONAL_SPOT_MAP), "side")
raises(lambda: BC.norm_chunk(mkg("0"), cols_gen, "BTCUSDT", LO, HI, side_map={"0": "x", "1": "buy"}), "side_map")
ok("numeric_side_mapping_fail_closed")

# T14 cross-venue side identification on synthetic correlated flows (no network)
rng = np.random.default_rng(11)
mins = LO + np.arange(1440) * 60000
y = np.clip(0.5 + 0.3 * np.sin(np.arange(1440) / 7.0) + rng.normal(0, 0.02, 1440), 0.01, 0.99)
def mkpart(share, quote=1000.0):
    return pd.DataFrame({"quote": np.full(1440, quote), "tbq": np.asarray(share) * quote,
                         "vol": np.full(1440, 10.0), "tbv": np.asarray(share) * 10.0,
                         "n": np.full(1440, 5)}, index=mins)
perp = mkpart(y)
spot_pos = mkpart(np.clip(y + rng.normal(0, 0.03, 1440), 0, 1))
parts_pos = {("BTC", "spot"): spot_pos, ("BTC", "perpetual"): perp,
             ("XRP", "spot"): mkpart(np.clip(y + rng.normal(0, 0.03, 1440), 0, 1)), ("XRP", "perpetual"): mkpart(y)}
chosen, ev = BC.side_identify(parts_pos, CFG, DAY)
assert chosen == BC.PROVISIONAL_SPOT_MAP and ev["BTC"]["minutes"] == 1440 and ev["BTC"]["pearson_r"] > 0.3
spot_neg = mkpart(np.clip(1 - y + rng.normal(0, 0.03, 1440), 0, 1))
parts_neg = {("BTC", "spot"): spot_neg, ("BTC", "perpetual"): perp,
             ("XRP", "spot"): mkpart(np.clip(1 - y + rng.normal(0, 0.03, 1440), 0, 1)), ("XRP", "perpetual"): mkpart(y)}
chosen2, ev2 = BC.side_identify(parts_neg, CFG, DAY)
assert chosen2 == {"0": "sell", "1": "buy"} and ev2["BTC"]["pearson_r"] < -0.3
parts_amb = {("BTC", "spot"): mkpart(rng.random(1440)), ("BTC", "perpetual"): perp,
             ("XRP", "spot"): mkpart(rng.random(1440)), ("XRP", "perpetual"): mkpart(y)}
raises(lambda: BC.side_identify(parts_amb, CFG, DAY), "ambiguous")
parts_short = {("BTC", "spot"): spot_pos.iloc[:100], ("BTC", "perpetual"): perp.iloc[:100],
               ("XRP", "spot"): spot_pos.iloc[:100], ("XRP", "perpetual"): perp.iloc[:100]}
raises(lambda: BC.side_identify(parts_short, CFG, DAY), "common traded minutes")
ok("side_identification_cross_venue")

# T15 flip is the exact complement; perp untouched
parts_f = {("BTC", "spot"): spot_pos.copy(), ("XRP", "spot"): spot_pos.copy(), ("BTC", "perpetual"): perp.copy()}
orig_tbq = parts_f[("BTC", "spot")]["tbq"].copy(); orig_tbv = parts_f[("BTC", "spot")]["tbv"].copy()
BC.flip_spot_parts(parts_f)
assert np.allclose(parts_f[("BTC", "spot")]["tbq"] + orig_tbq, 1000.0)
assert np.allclose(parts_f[("BTC", "spot")]["tbv"] + orig_tbv, 10.0)
assert (parts_f[("BTC", "spot")]["tbq"] >= 0).all() and (parts_f[("BTC", "spot")]["tbv"] >= 0).all()
assert (parts_f[("BTC", "perpetual")]["tbq"] == perp["tbq"]).all()
ok("flip_complement_exact")

# T16 sealed-map contract fail-closed
BC.side_contract(BC.PROVISIONAL_SPOT_MAP, None)
BC.side_contract(BC.PROVISIONAL_SPOT_MAP, BC.PROVISIONAL_SPOT_MAP)
raises(lambda: BC.side_contract({"0": "sell", "1": "buy"}, BC.PROVISIONAL_SPOT_MAP), "MISMATCH")
ok("side_contract_fail_closed")

# T17 stream_zip fail-closed diagnostics path executes cleanly on a bad qty row
with tempfile.TemporaryDirectory() as td:
    badp = os.path.join(td, "badqty.csv.gz")
    with gzip.open(badp, "wt", encoding="utf-8", newline="") as f:
        f.write("id,timestamp,price,volume,side\n")
        f.write("%s,2.0,1.0,buy,0\n" % (LO + 1000))
        f.write("%s,2.0,bad,buy,0\n" % (LO + 2000))   # qty column (pos 2) holds 'bad'
    raises(lambda: BC.stream_zip(badp, "BTCUSDT", LO, HI, CFG, {}, side_map=BC.PROVISIONAL_SPOT_MAP), "could not convert")
ok("stream_zip_diagnostics_fail_closed")

# T18 spot positional stream_zip end-to-end, realistic semantics + side_num agreement
with tempfile.TemporaryDirectory() as td:
    gp = os.path.join(td, "spot.csv.gz")
    with gzip.open(gp, "wt", encoding="utf-8", newline="") as f:
        f.write("id,timestamp,price,volume,side\n")
        f.write("%s,87643.4,0.000101,buy,0\n" % (LO + 185))
        f.write("%s,87643.4,0.000095,sell,1\n" % (LO + 1509))
    st = {}; part = BC.stream_zip(gp, "BTCUSDT", LO, HI, CFG, st)
    assert st["header"] == ["id", "timestamp", "price", "volume", "side"] and st["side_values"] == ["buy", "sell"]
    assert st["side_num_agreement"] == 1.0   # buy<->0, sell<->1 on these synthetic rows
    m0 = part.loc[LO]
    assert abs(m0["quote"] - (0.000101 * 87643.4 + 0.000095 * 87643.4)) < 1e-9
    assert abs(m0["tbq"] - 0.000101 * 87643.4) < 1e-9   # only the buy row
    assert abs(m0["vol"] - (0.000101 + 0.000095)) < 1e-12
ok("spot_positional_stream_zip")

# T19 A5 dual-publication exact frame comparison (fail-closed on any minute mismatch)
part_t = BC.agg_part(np.array([LO + 1000, LO + 61000], dtype="int64"),
                     np.array([True, False]), np.array([1.0, 2.0]), np.array([100.0, 101.0]), 0)
fa, _ = BC.day_frame(part_t, DAY)
fb = fa.copy()
s19 = BC.frame_compare(CFG, fa, fb, "T19")
assert s19["minutes"] == 1440 and s19["max_price_rel"] == 0.0 and s19["max_taker_rel"] == 0.0
fc = fa.copy(); fc.loc[5, "close"] = float(fc.loc[5, "close"]) * 1.000001
raises(lambda: BC.frame_compare(CFG, fa, fc, "T19p"), "DUAL PRICE")
fd = fa.copy(); fd.loc[5, "volume"] = float(fd.loc[5, "volume"]) + 1.0
raises(lambda: BC.frame_compare(CFG, fa, fd, "T19v"), "DUAL VOL")
fe = fa.copy(); fe.loc[5, "trade_count"] = int(fe.loc[5, "trade_count"]) + 1
raises(lambda: BC.frame_compare(CFG, fa, fe, "T19c"), "DUAL COUNT")
ok("dual_publication_frame_compare")

# T20 A5 cross-product sanity gate (perp vs spot): pass / corr-fail / spread-fail / overlap-fail
rng = np.random.default_rng(7)
nn = 1440
base_c = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.0005, nn)))
perp_c = base_c * (1.0 + rng.normal(0, 0.00005, nn))   # ~0.5bps noise, highly correlated (r~0.99)


def mkframe(close, tc):
    g = LO + np.arange(nn) * 60000
    return pd.DataFrame({"open_time_ms": g, "open": close, "high": close, "low": close,
                         "close": close, "volume": np.ones(nn), "close_time_ms": g + 59999,
                         "quote_volume": close, "trade_count": tc,
                         "taker_buy_base_volume": np.ones(nn) * 0.5,
                         "taker_buy_quote_volume": close * 0.5})


tc_full = np.ones(nn, dtype="int64")
sp_f = mkframe(base_c, tc_full); pp_f = mkframe(perp_c, tc_full)
xs20 = BC.xproduct_check(CFG, pp_f, sp_f, "T20")
assert xs20["common_minutes"] == nn and xs20["pearson_r"] > 0.90
pp_uncorr = mkframe(100.0 * np.exp(np.cumsum(rng.normal(0, 0.0005, nn))), tc_full)
raises(lambda: BC.xproduct_check(CFG, pp_uncorr, sp_f, "T20r"), "XPRODUCT")
pp_wide = mkframe(base_c * 1.05, tc_full)   # 500bps spread, corr fine -> spread fail
raises(lambda: BC.xproduct_check(CFG, pp_wide, sp_f, "T20s"), "XPRODUCT")
tc_sparse = np.zeros(nn, dtype="int64"); tc_sparse[:10] = 1
raises(lambda: BC.xproduct_check(CFG, mkframe(perp_c, tc_sparse), sp_f, "T20n"), "XPRODUCT")
ok("xproduct_sanity_gate")

# T21 A6 config invariants + daily-spot host still within Bybit-only allowlist
assert CFG["gate_design"] == "A6"
assert "spot_daily_url" in CFG and "{day}" in CFG["spot_daily_url"]
assert "DUAL_PUB_XCHECK" in CFG["lineage_tier"] and "REST_XCHECK" not in CFG["lineage_tier"]
SG.assert_host(CFG["spot_daily_url"].format(symbol="BTCUSDT", day="2026-01-01"), CFG)
assert float(CFG["xproduct_min_corr"]) >= 0.8 and int(CFG["xproduct_min_minutes"]) >= 600
assert CFG["spot_side_map"] == {"0": "buy", "1": "sell"}          # A6: map SEALED, asserted every run
assert 0.0 < float(CFG["side_pooled_corr_threshold"]) < float(CFG["side_corr_threshold"])
assert 0.5 < float(CFG["side_day_sign_frac"]) <= 1.0
assert 0.0 < float(CFG["xproduct_day_floor"]) < float(CFG["xproduct_min_corr"])
assert 0.5 < float(CFG["xproduct_month_min_frac"]) <= 1.0
assert int(CFG["xproduct_month_min_days"]) >= 2
ok("config_A6_invariants")


# ---- A6 helpers: multi-day synthetic parts (pooled side confirmation) ----
def part_on(day, share, quote=1000.0):
    lo, _ = BC.day_bounds_ms(day)
    p = mkpart(share, quote)
    p.index = lo + np.arange(1440) * 60000
    return p


def build_month(days, amp, noise, invert=(), first_day=None):
    """spot = perp share + noise; days in `invert` use the complement (wrong map)."""
    r = np.random.default_rng(101)
    sp, pp = [], []
    for i, d in enumerate(days):
        a, s = (first_day if (i == 0 and first_day) else (amp, noise))
        y = np.clip(0.5 + a * np.sin(np.arange(1440) / 7.0 + i * 0.7), 0.02, 0.98)
        x = (1.0 - y) if d in invert else y
        sp.append(part_on(d, np.clip(x + r.normal(0, s, 1440), 0.001, 0.999)))
        pp.append(part_on(d, y))
    S, P = pd.concat(sp), pd.concat(pp)
    return {("BTC", "spot"): S, ("BTC", "perpetual"): P,
            ("XRP", "spot"): S.copy(), ("XRP", "perpetual"): P.copy()}


# T22 A6 pooled confirmation PASSES exactly where the retired A5 single-day rule stopped
# (the real Apr/Jun/Jul failure: noisy FIRST day, clean rest of month).
days8 = BC.month_days("2026-01")[:8]
parts_noisy1 = build_month(days8, amp=0.30, noise=0.03, first_day=(0.015, 0.06))
raises(lambda: BC.side_identify(parts_noisy1, CFG, days8[0]), "ambiguous")   # A5 rule STOPS
chosen22, ev22 = BC.side_confirm(parts_noisy1, CFG, days8)
assert chosen22 == BC.PROVISIONAL_SPOT_MAP
assert ev22["BTC"]["day1_pearson_r"] < float(CFG["side_corr_threshold"])     # day 1 below old thr
assert ev22["BTC"]["pooled_pearson_r"] >= float(CFG["side_pooled_corr_threshold"])
assert ev22["BTC"]["pooled_minutes"] == 8 * 1440 and ev22["BTC"]["day_sign_frac"] == 1.0
assert len(ev22["XRP"]["per_day_pearson_r"]) == 8
BC.side_contract(chosen22, CFG["spot_side_map"])                             # sealed map agrees
ok("a6_pooled_side_confirmation_rescues_noisy_day1")

# T23 ADVERSARIAL: inverted spot map across the whole month is still CAUGHT (fail-closed)
parts_inv = build_month(days8, amp=0.30, noise=0.03, invert=tuple(days8))
chosen23, ev23 = BC.side_confirm(parts_inv, CFG, days8)
assert chosen23 == {"0": "sell", "1": "buy"} and ev23["BTC"]["pooled_pearson_r"] < -0.15
raises(lambda: BC.side_contract(chosen23, CFG["spot_side_map"]), "MISMATCH")
ok("a6_inverted_map_still_fail_closed")

# T24 ADVERSARIAL: decorrelated (garbled) spot flow -> ambiguous pooled -> STOP
rg24 = np.random.default_rng(5)
parts_garb = build_month(days8, amp=0.30, noise=0.03)
for k in (("BTC", "spot"), ("XRP", "spot")):
    p = parts_garb[k]
    p["tbq"] = rg24.random(len(p)) * p["quote"].to_numpy()
raises(lambda: BC.side_confirm(parts_garb, CFG, days8), "ambiguous pooled")
ok("a6_garbled_flow_fail_closed")

# T25 ADVERSARIAL: pooled r passes but too many days disagree in sign -> STOP
days10 = BC.month_days("2026-01")[:10]
parts_mix = build_month(days10, amp=0.30, noise=0.03, invert=tuple(days10[-3:]))
raises(lambda: BC.side_confirm(parts_mix, CFG, days10), "day sign agreement")
ok("a6_day_sign_agreement_fail_closed")

# T26 A6 xproduct per-day tiers: 0.50 <= r < 0.90 passes with soft flag; below floor STOPs
rg26 = np.random.default_rng(31)
perp_mid = base_c * (1.0 + rg26.normal(0, 0.00025, nn))
xs26 = BC.xproduct_check(CFG, mkframe(perp_mid, tc_full), sp_f, "T26")
assert 0.50 <= xs26["pearson_r"] < 0.90 and xs26["soft_below_target"] is True
assert BC.xproduct_check(CFG, pp_f, sp_f, "T26b")["soft_below_target"] is False
raises(lambda: BC.xproduct_check(CFG, pp_uncorr, sp_f, "T26f"), "day floor")
raises(lambda: BC.xproduct_check(CFG, pp_wide, sp_f, "T26s"), "spread")
ok("a6_xproduct_day_floor_and_soft_target")

# T27 A6 month-level aggregate gate (median + fraction at target); probe exempt
def xp_synth(days, vals):
    return {d: {a: {"pearson_r": vals[i]} for a in ("BTC", "XRP")} for i, d in enumerate(days)}


d30 = BC.month_days("2026-01")[:30]                           # 30 days to match the vectors below
v_ok = [0.98] * 30; v_ok[3] = 0.8993; v_ok[17] = 0.8993      # Aug-like days, 28/30 at target
m27 = BC.xproduct_month_gate(CFG, xp_synth(d30, v_ok), d30)
assert m27["BTC"]["aggregate_applies"] is True and m27["BTC"]["frac_at_target"] >= 0.80
assert m27["BTC"]["soft_days"] == [d30[3], d30[17]] and m27["BTC"]["median_r"] >= 0.90
v_frac = [0.98] * 20 + [0.88] * 10                            # 10/30 soft -> frac 0.667
raises(lambda: BC.xproduct_month_gate(CFG, xp_synth(d30, v_frac), d30), "of days")
raises(lambda: BC.xproduct_month_gate(CFG, xp_synth(d30, [0.89] * 30), d30), "median r")
m27p = BC.xproduct_month_gate(CFG, xp_synth([DAY], [0.8993]), [DAY])
assert m27p["BTC"]["aggregate_applies"] is False and m27p["BTC"]["soft_days"] == [DAY]
ok("a6_xproduct_month_aggregate_gate")

# T28 ADVERSARIAL: 1-minute misalignment and asset swap collapse r below the floor
sp_shift = sp_f.copy()
sp_shift["close"] = np.roll(sp_f["close"].to_numpy(), 1)
raises(lambda: BC.xproduct_check(CFG, pp_f, sp_shift, "T28shift"), "day floor")
raises(lambda: BC.xproduct_check(CFG, mkframe(perp_c, tc_full), mkframe(base_c[::-1], tc_full), "T28swap"), "day floor")
ok("a6_misalignment_and_swap_detected")

print("ALL %d TESTS PASS" % N[0])
