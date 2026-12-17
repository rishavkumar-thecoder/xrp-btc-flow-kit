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
# exact observed Bybit spot layout (probe run 50178552335): NO symbol column
c3 = BC.sniff_columns(["id", "timestamp", "price", "volume", "side"])
assert c3["symbol"] is None and c3["time"] == 1 and c3["price"] == 2 and c3["qty"] == 3 and c3["side"] == 4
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
# symbol-less spot layout: symbol check skipped (URL hash-lock + G6 REST are the authority)
hdr_ns = ["id", "timestamp", "price", "volume", "side"]
cols_ns = BC.sniff_columns(hdr_ns)
df_ns = pd.DataFrame([[1, (LO + 1000) / 1e3, 2.0, 1.0, "Buy"]], columns=hdr_ns)
BC.norm_chunk(df_ns, cols_ns, "XRPUSDT", LO, HI)
df_bad = pd.DataFrame([[1, (LO + 1000) / 1e3, 2.0, 1.0, "Neutral"]], columns=hdr_ns)
raises(lambda: BC.norm_chunk(df_bad, cols_ns, "XRPUSDT", LO, HI), "side")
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

print("ALL %d TESTS PASS" % N[0])
