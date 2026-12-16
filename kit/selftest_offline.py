# -*- coding: utf-8 -*-
"""selftest_offline.py — prove the hosted kit is faithful BEFORE it ever runs on a server.

Offline by construction (sockets blocked). Tests:
  T1 engine sha256 == host_config == H_B lock
  T2 seal guard: teacher accepted, SEALED TAIL REFUSED, out-of-range flagged
  T3 network guard: non-allowlisted host refused, order endpoint refused
  T4 panel builder round-trip: real local day -> synthetic Vision klines -> build_day ->
     buy/sell arrays and OHLC identical (proves the Vision lineage reproduces our schema)
  T5 FIDELITY: kit metrics on local Dec-02 == H_C published per-day (11 fields) and
     kit dual cell == saved dual_bn study per-day (metrics + trade-for-trade)
  T6 determinism: two passes over the focus set are byte-identical
On a cloud host without the local datasets, run with --skip-local-anchors (T1-T3 still enforced).
"""
import socket
def _blocked(*a, **k):
    raise RuntimeError("OFFLINE GUARD: selftest must not touch the network")
socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked
socket.getaddrinfo = _blocked
socket.gethostbyname = _blocked

import os, sys, json, argparse, hashlib
import numpy as np
import pandas as pd
import seal_guard as SG
import panel as P
import run_study as RS

RA_DEFAULT = r"G:\trading_hub\13_BTC_XRP_MARKET_INTELLIGENCE\runtime\research_analysis"
RD_DEFAULT = r"G:\trading_hub\13_BTC_XRP_MARKET_INTELLIGENCE\runtime\research_datasets"


def synth_klines(day_folder, cfg):
    """Rebuild Vision-shaped kline frames from a real local day folder (no download)."""
    con = pd.read_csv(os.path.join(day_folder, "minute_flow_consolidated.csv"))
    ref = pd.read_csv(os.path.join(day_folder, "binance_xrpusdt_perpetual_1m_reference.csv"))
    ref = ref.sort_values("open_time_ms").reset_index(drop=True)
    out = {}
    for (a, m) in P.SERIES:
        sub = con[(con.asset == a) & (con.market == m)].sort_values("minute_start_ms").reset_index(drop=True)
        if (a, m) == (cfg["reference_feed"]["asset"], cfg["reference_feed"]["market"]):
            # Builder test must be like-for-like: flow comes from the consolidated (trade-derived)
            # numbers, OHLC/base-volume/trade-count from the real kline reference. The RAW kline
            # taker split is kept separately for the T5b lineage probe.
            b = sub.buy_usd.values; s = sub.sell_usd.values
            kl = pd.DataFrame(dict(open_time_ms=ref.open_time_ms, open=ref.open, high=ref.high,
                                   low=ref.low, close=ref.close, volume=ref.base_volume,
                                   close_time_ms=ref.close_time_ms, quote_volume=b + s,
                                   trade_count=ref.trade_count, taker_buy_base_volume=ref.taker_buy_base_volume,
                                   taker_buy_quote_volume=b, ignore=0))
        else:
            buy = sub.buy_usd.values; sell = sub.sell_usd.values
            kl = pd.DataFrame(dict(open_time_ms=sub.minute_start_ms, open=ref.close, high=ref.close,
                                   low=ref.close, close=ref.close, volume=0.0,
                                   close_time_ms=sub.minute_start_ms + 59999,
                                   quote_volume=buy + sell, trade_count=sub.trade_count,
                                   taker_buy_base_volume=0.0, taker_buy_quote_volume=buy, ignore=0))
        kl.attrs["timestamp_unit"] = "ms"
        out[(a, m)] = kl
    return out, con, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--ra", default=RA_DEFAULT)
    ap.add_argument("--rd", default=RD_DEFAULT)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "SELFTEST.json"))
    ap.add_argument("--skip-local-anchors", action="store_true")
    a = ap.parse_args()
    cfg = SG.load_config()
    res = {}

    got = SG.assert_engine(a.engine, cfg)
    lock = json.load(open(os.path.join(a.ra, "confirm", "hb_dec01", "lock_hb.json"), encoding="utf-8")) \
        if os.path.exists(os.path.join(a.ra, "confirm", "hb_dec01", "lock_hb.json")) else None
    if lock:
        assert got == lock["engine_sha256"], "engine != H_B lock"
    res["T1_engine_sha"] = dict(passed=True, sha256=got, matches_hb_lock=bool(lock))
    print("T1 PASS engine sha %s" % got[:16], flush=True)

    t = SG.assert_day("2026-08-15", None, cfg)
    assert t["cls"] == "teacher"
    refused = False
    try:
        SG.assert_day("2026-10-15", None, cfg)
    except RuntimeError:
        refused = True
    assert refused, "sealed tail was NOT refused!"
    oor = SG.day_class("2026-12-02", cfg)
    res["T2_seal_guard"] = dict(passed=True, teacher=t, tail_refused=refused, dec02_class=oor)
    print("T2 PASS teacher accepted / SEALED TAIL REFUSED / Dec-02 class=%s spent=%s" % oor, flush=True)

    bad_host = bad_ep = False
    try:
        SG.assert_host("https://api.binance.com/api/v3/klines?symbol=XRPUSDT")
    except RuntimeError:
        bad_host = True
    try:
        SG.assert_host("https://fapi.binance.com/fapi/v1/order")
    except RuntimeError:
        bad_ep = True
    assert bad_host and bad_ep
    ok = SG.assert_host("https://data.binance.vision/data/spot/monthly/klines/XRPUSDT/XRPUSDT-1m-2026-08.zip")
    res["T3_network_guard"] = dict(passed=True, non_allowlisted_refused=bad_host, order_endpoint_refused=bad_ep,
                                   vision_allowed=ok)
    print("T3 PASS allowlist + no-order guard", flush=True)

    if a.skip_local_anchors:
        res["T4_T5_T6"] = "SKIPPED (no local datasets on this host)"
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, sort_keys=True)
        print("SELFTEST (cloud mode) PASS -> %s" % a.out, flush=True)
        return

    day = "2026-12-02"
    folder = os.path.join(a.rd, "rest_24h_2nd_december", "20261203_000000UTC")
    kls, con0, ref0 = synth_klines(folder, cfg)
    frames = P.build_day(kls, day, cfg)
    con1, bys1, ref1, val1 = frames
    m0 = con0.set_index(["minute_start_ms", "asset", "market"])[["buy_usd", "sell_usd"]].sort_index()
    m1 = con1.set_index(["minute_start_ms", "asset", "market"])[["buy_usd", "sell_usd"]].sort_index()
    dmax = float(np.max(np.abs(m0.values - m1.values)))
    assert dmax < 1e-6, "panel round-trip drift %g" % dmax
    for c in ("open", "high", "low", "close"):
        assert np.array_equal(ref0[c].values, ref1[c].values), "OHLC drift " + c
    res["T4_panel_roundtrip"] = dict(passed=True, max_abs_usd_diff=dmax, ohlc_exact=True,
                                   minutes=len(con1), validation_all_pass=val1["all_pass"])
    print("T4 PASS panel round-trip: max abs usd diff = %g, OHLC exact, %d rows" % (dmax, len(con1)), flush=True)

    A = SG.load_engine(a.engine, cfg)
    n, lo = cfg["frozen"]["N"], cfg["frozen"]["LO"]
    d = P.load_day(folder)
    cache = {}
    tr = RS.sim_cell(A, d, (10,), 1, 0.05, cache, lo, n)
    mm = RS.metrics(tr, d, n)
    hc = json.load(open(os.path.join(a.ra, "confirm", "hc_vision_multiday", "results_hc.json"), encoding="utf-8"))
    pub = hc["per_day"]["HC_both_th5"][day]["full"]
    fields = ("n", "gross", "net13", "net50", "wins", "stops", "medhold", "short_expo", "long_expo",
              "matched_B", "timing_alpha")
    bad = {k: (mm.get(k), pub.get(k)) for k in fields
           if not ((mm.get(k) is None and pub.get(k) is None) or
                   (mm.get(k) is not None and pub.get(k) is not None and abs(float(mm[k]) - float(pub[k])) < 1e-9))}
    assert not bad, "T5 H_C anchor mismatch: %s" % bad
    trd = RS.sim_cell(A, d, (5, 10), 1, 0.05, cache, lo, n)
    mmd = RS.metrics(trd, d, n)
    bn = json.load(open(os.path.join(a.ra, "studies", "dual_binance_dec01_12", "results_bn_pass1.json"), encoding="utf-8"))
    pubd = bn["per_day"][day]["dual"]
    badd = {k: (mmd.get(k), pubd.get(k)) for k in fields
            if not ((mmd.get(k) is None and pubd.get(k) is None) or
                    (mmd.get(k) is not None and pubd.get(k) is not None and abs(float(mmd[k]) - float(pubd[k])) < 1e-9))}
    assert not badd, "T5 dual anchor mismatch: %s" % badd
    rows = RS.trade_rows(trd, d); prows = bn["per_day"][day]["dual_trades"]
    assert len(rows) == len(prows)
    for r, p in zip(rows, prows):
        for k in ("side", "sig", "entry", "exit", "hold", "reason"):
            assert r[k] == p[k], "dual trade field %s" % k
        assert abs(r["gross"] - p["gross"]) < 1e-9
    SG.assert_constants(A, cfg)
    res["T5a_fidelity"] = dict(passed=True, day=day, hc_fields_matched=len(fields),
                              hc_n=mm["n"], hc_net13=mm["net13"], dual_n=mmd["n"], dual_net13=mmd["net13"],
                              dual_trades_matched=len(rows), engine_constants_unchanged=True)
    print("T5a PASS H_C %d/%d fields (n=%d net13=%.2f) + dual %d trades trade-for-trade" % (
        len(fields), len(fields), mm["n"], mm["net13"], len(rows)), flush=True)

    # ---- T5b LINEAGE PROBE (not a pass/fail gate): the local panels are TRADE-derived;
    # Vision klines carry their own taker split. Quantify the divergence on the one feed
    # where both exist locally (XRP perp), so bulk-kline results are never silently pooled.
    si = P.SERIES.index((cfg["reference_feed"]["asset"], cfg["reference_feed"]["market"]))
    dk = dict(d); dk["cb"] = d["cb"].copy(); dk["cs"] = d["cs"].copy()
    kb = ref0.taker_buy_quote_volume.values.astype(float)
    ks = (ref0.quote_volume.values.astype(float)) - kb
    tb, ts = d["cb"][:, si].copy(), d["cs"][:, si].copy()
    rel = float(np.max(np.abs(kb - tb) / np.maximum(tb, 1.0)))
    dk["cb"][:, si] = kb; dk["cs"][:, si] = ks
    lin = dict(feed="XRP_perpetual", feeds_probed=1, feeds_total=4,
               max_rel_minute_notional_diff=round(rel, 6),
               mean_rel_diff=round(float(np.mean(np.abs(kb - tb) / np.maximum(tb, 1.0))), 6))
    for cid, wins, k_, th_ in (("S10_K1_TH5", (10,), 1, 0.05), ("D5_10_K1_TH5", (5, 10), 1, 0.05)):
        c1, c2 = {}, {}
        t_tr = RS.sim_cell(A, d, wins, k_, th_, c1, lo, n)
        t_kl = RS.sim_cell(A, dk, wins, k_, th_, c2, lo, n)
        m_tr, m_kl = RS.metrics(t_tr, d, n), RS.metrics(t_kl, dk, n)
        jd1, ju1 = RS.joint_masks(A, d, wins, k_, th_, c1)
        jd2, ju2 = RS.joint_masks(A, dk, wins, k_, th_, c2)
        same_min = float(np.mean((jd1 == jd2) & (ju1 == ju2)))
        lin[cid] = dict(trades_lineage=m_tr["n"], trades_kline=m_kl["n"],
                        net13_lineage=m_tr["net13"], net13_kline=m_kl["net13"],
                        net50_lineage=m_tr["net50"], net50_kline=m_kl["net50"],
                        mask_minute_agreement=round(same_min, 6))
    res["T5b_lineage_probe"] = lin
    print("T5b LINEAGE PROBE (XRP-perp, 1/4 feeds): max rel notional diff %.4f | S10 n %d->%d net13 %.2f->%.2f | mask agreement %.4f" % (
        lin["max_rel_minute_notional_diff"], lin["S10_K1_TH5"]["trades_lineage"], lin["S10_K1_TH5"]["trades_kline"],
        lin["S10_K1_TH5"]["net13_lineage"], lin["S10_K1_TH5"]["net13_kline"],
        lin["S10_K1_TH5"]["mask_minute_agreement"]), flush=True)

    def focus_pass():
        out = {}
        for c in cfg["focus_cells"]:
            cc = {}
            tr = RS.sim_cell(A, d, tuple(c["windows"]), c["k"], c["th"], cc, lo, n)
            out[c["id"]] = RS.metrics(tr, d, n)
        return json.dumps(out, sort_keys=True)
    p1, p2 = focus_pass(), focus_pass()
    assert p1 == p2, "non-deterministic focus pass"
    res["T6_determinism"] = dict(passed=True, cells=len(cfg["focus_cells"]),
                                 sha256=hashlib.sha256(p1.encode()).hexdigest())
    print("T6 PASS focus set deterministic (%d cells)" % len(cfg["focus_cells"]), flush=True)

    res["status"] = "ALL_PASS"
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("SELFTEST ALL PASS -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()
