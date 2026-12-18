# -*- coding: utf-8 -*-
"""simple_xrp_study.py — SINGLE-FEED Binance XRP-perp flow strategy (user spec 2026-12-19).

PRIMARY arm A: w=10, K=3, TH=0.05, fixed stop 30 bps, XRP-perp ONLY (no 4-feed unanimity,
no multi-exchange pooling), side=both, Jan1-Aug31 2026 (243 BN4 days, all clean/usable).
Arms B/C/D are pre-registered decomposition references:
  B = same single-feed signal, stop 60 bps (isolates the stop change; ALSO the equivalence arm)
  C = 4-feed unanimity, w10 K3 TH5, stop 60 (isolates single-feed vs unanimity; frozen sim_cell)
  D = 4-feed unanimity, w10 K1 TH5, stop 60 = frozen baseline anchor S10_K1_TH5 (isolates K3 vs K1)
NO argmax, NO promotion — descriptive teacher-side only. Binance layer already SPENT.

Frozen engine primitives verbatim (ratio/lagdiff/masks/fresh/sim). The ONLY new simulation
code is sim_stop = frozen sim body with STOP as a parameter, equivalence-gated EVERY day
against A.sim at stop=0.006 AND against run_study.sim_cell on the single-feed panel.
Data: proven BN4 HF prefixes via sweep6_full resolver primitives (A2 transient retry).
Fail-closed: 1440 rows/feed/day (load_month), engine hash+constants before AND after.
"""
import argparse, datetime, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import run_study as RS
import sweep6_full as S6

W, K, TH = 10, 3, 0.05
STOP_PRIMARY = 0.003          # 30 bps (user spec)
XRP_PERP_COL = 3              # panel.SERIES[3] == ("XRP","perpetual")
ARMS = ("A_xrpp_sl30", "B_xrpp_sl60", "C_bn4_k3_sl60", "D_bn4_k1_sl60")


def sim_stop(fdn, fup, exs, exl, side, O, H, L, C, lo, hi, stop):
    """VERBATIM frozen analyze_locked.sim with STOP -> `stop` parameter. No other change."""
    trades = []; t = lo
    while t < hi - 1:
        s = 0
        if fdn[t] and side in ("both", "short"): s = -1
        elif fup[t] and side == "both": s = 1
        if s == 0: t += 1; continue
        e = t + 1; ep = O[e]
        sp = ep * (1 + stop) if s == -1 else ep * (1 - stop)
        ex = exs if s == -1 else exl
        xb = hi - 1; xp = C[hi - 1]; reason = "end"; j = e
        while j < hi:
            if s == -1 and H[j] >= sp: xp = max(sp, O[j]); xb = j; reason = "stop"; break
            if s == 1 and L[j] <= sp: xp = min(sp, O[j]); xb = j; reason = "stop"; break
            if j < hi - 1 and ex[j]: xp = O[j + 1]; xb = j + 1; reason = "signal"; break
            j += 1
        g = s * (xp - ep) / ep * 1e4
        trades.append(dict(sig=t, entry=e, exit=xb, side=s, gross=round(g, 3), reason=reason,
                           hold=xb - e, ep=float(ep), xp=float(xp)))
        t = xb + 1
    return trades


def resolve_bn4(repo, token):
    """BN4-only resolver: proven month prefixes, exactly one parquet each (fail-closed)."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=token)
    files = set(S6._hf_retry(api.list_repo_files, repo_id=repo, repo_type="dataset"))
    paths = {("binance", m): S6._pick_one(files, S6.BN_PREFIX[m]) for m in S6.MONTHS_8}
    return paths, hf_hub_download


def all_days_jan_aug():
    days = []
    for m in S6.MONTHS_8:
        dl, _ = S6.month_days(m)
        days.extend(dl)
    return sorted(days)


def single_view(p4):
    assert S6.SERIES[XRP_PERP_COL] == ("XRP", "perpetual")
    return dict(p4, cb=np.ascontiguousarray(p4["cb"][:, XRP_PERP_COL:XRP_PERP_COL + 1]),
                cs=np.ascontiguousarray(p4["cs"][:, XRP_PERP_COL:XRP_PERP_COL + 1]))


def run_arms(A, panels4, days, cfg, lo, n):
    per_day = {a: {} for a in ARMS}
    all_tr = {a: {} for a in ARMS}
    eq_trades = 0
    for day in days:
        p4 = panels4[day]
        p1 = single_view(p4)
        # frozen signal primitives on the single feed (N,1) -> masks degenerate to that feed
        rate = A.lagdiff(A.ratio(p1["cb"], p1["cs"], W), K)
        dn, up, _, _ = A.masks(rate, TH)
        fdn, fup = A.fresh(dn), A.fresh(up)
        ref = A.sim(fdn, fup, up, dn, "both", p4["O"], p4["H"], p4["L"], p4["C"], lo, n)
        mine = sim_stop(fdn, fup, up, dn, "both", p4["O"], p4["H"], p4["L"], p4["C"], lo, n, A.STOP)
        cell = RS.sim_cell(A, p1, (W,), K, TH, {}, lo, n)
        if not (mine == ref == cell):
            raise RuntimeError("EQUIVALENCE FAIL %s: sim_stop/A.sim/sim_cell diverge (fail-closed)" % day)
        eq_trades += len(ref)
        trA = sim_stop(fdn, fup, up, dn, "both", p4["O"], p4["H"], p4["L"], p4["C"], lo, n, STOP_PRIMARY)
        trC = RS.sim_cell(A, p4, (W,), K, TH, {}, lo, n)
        trD = RS.sim_cell(A, p4, (W,), 1, TH, {}, lo, n)
        for arm, tr, p in ((ARMS[0], trA, p1), (ARMS[1], ref, p1), (ARMS[2], trC, p4), (ARMS[3], trD, p4)):
            per_day[arm][day] = RS.metrics(tr, p, n)
            rows = RS.trade_rows(tr, p)
            for r in rows:
                r["day"] = day
            all_tr[arm][day] = rows
    return per_day, all_tr, eq_trades


def side_split(rows_flat):
    out = {}
    for side in ("LONG", "SHORT"):
        tr = [r for r in rows_flat if r["side"] == side]
        g = sum(r["gross"] for r in tr)
        out[side] = dict(trades=len(tr), gross=round(g, 2), net13=round(g - 2.6 * len(tr), 2),
                         wins=sum(1 for r in tr if r["gross"] - 2.6 > 0),
                         stops=sum(1 for r in tr if r["reason"] == "stop"))
    return out


def monthly(per_day, days):
    out = {}
    for d in days:
        m = d[:7]
        r = out.setdefault(m, dict(net13=0.0, trades=0))
        r["net13"] += per_day[d]["net13"]; r["trades"] += per_day[d]["n"]
    for m in out:
        out[m]["net13"] = round(out[m]["net13"], 2)
    return dict(sorted(out.items()))


def extra_stats(per_day, days, rows_flat):
    n13 = np.array([per_day[d]["net13"] for d in days], dtype="float64")
    sd = float(np.std(n13, ddof=1)) if len(n13) > 1 else 0.0
    reasons = {}
    for r in rows_flat:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    holds = [r["hold"] for r in rows_flat]
    return dict(sharpe_daily_sqrt365=round(float(np.mean(n13)) / sd * np.sqrt(365.0), 2) if sd > 0 else None,
                daily_net13_mean=round(float(np.mean(n13)), 3), daily_net13_std=round(sd, 3),
                exit_reasons=dict(sorted(reasons.items())),
                avg_hold_min=round(float(np.mean(holds)), 1) if holds else None,
                months_pos=sum(1 for v in monthly(per_day, days).values() if v["net13"] > 0),
                months_total=len(monthly(per_day, days)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--repo", default=os.environ.get("HF_DATASET_REPO", "rishavkumar/xrp-btc-flow"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = SG.load_config()
    A = SG.load_engine(a.engine, cfg)                 # hash + constants gate (before)
    n = cfg["frozen"]["N"]; lo = cfg["frozen"]["LO"]
    assert A.STOP == cfg["frozen"]["STOP"] == 0.006
    days = all_days_jan_aug()
    assert len(days) == 243 and days[0] == "2026-01-01" and days[-1] == "2026-08-31"
    for d in days:
        SG.assert_day(d, cfg=cfg)                     # teacher only; sealed tail never touched
    token = os.environ["HF_TOKEN"]
    t0 = time.time()
    paths, hf_download = resolve_bn4(a.repo, token)
    panels4 = S6.build_panels_for_days(days, ["binance"], paths, hf_download, token, a.repo)
    per_day, all_tr, eq_trades = run_arms(A, panels4, days, cfg, lo, n)
    SG.assert_constants(A, cfg)                       # engine untouched after compute
    arms = {}
    for arm in ARMS:
        flat = [r for d in days for r in all_tr[arm][d]]
        agg = RS.aggregate(per_day[arm], days, all_tr[arm], cfg["rubric"])
        arms[arm] = dict(aggregate=agg, monthly=monthly(per_day[arm], days),
                         side_split=side_split(flat), extra=extra_stats(per_day[arm], days, flat),
                         per_day=per_day[arm], trades=all_tr[arm])
    passive = round(sum((panels4[d]["C"][-1] - panels4[d]["O"][0]) / panels4[d]["O"][0] * 1e4 for d in days), 2)
    out = dict(lane="simple-xrp-w10k3", status="DESCRIPTIVE_TEACHER_NOT_EVIDENCE",
               engine_sha256=SG.sha256(a.engine), config_sha256=SG.sha256(SG.CFG_PATH),
               spec=dict(primary="A_xrpp_sl30", w=W, k=K, th=TH, stop_primary=STOP_PRIMARY,
                         stop_control=A.STOP, feed="binance XRP perpetual ONLY", side="both",
                         exits="frozen: intrabar stop (gap-protected) before opposite-signal at next open; day-end close; re-entry t=exit+1; LO=10"),
               days=days, n_days=len(days),
               equivalence=dict(passed=True, days_checked=len(days), trades_compared=eq_trades,
                                gate="sim_stop(stop=0.006) == A.sim == run_study.sim_cell(single-feed) every day"),
               arms=arms, passive_long_gross_bps=passive,
               seconds=round(time.time() - t0, 1),
               labels=["single-feed XRP-perp Binance-only; identity USDT FX",
                       "fills = Binance XRP-perp reference prints, zero slippage/funding",
                       "fees net13=2.6 / net50=10.0 bps round-trip",
                       "Binance Jan-Aug already SPENT; zero pristine-layer spend; forward untouched",
                       "4 pre-registered arms, primary=A; no argmax, no promotion, no certification",
                       "no orders placed, no trading API keys"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(RS._py(out), open(a.out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    for arm in ARMS:
        g = arms[arm]["aggregate"]
        print("%-16s n=%4d net13=%+10.2f net50=%+10.2f exBT=%+10.2f DD=%8.2f mo=%d/8" % (
            arm, g["trades"], g["net13_total"], g["net50_total"], g["ex_best_trade_net13"],
            g["cumulative_net13_max_drawdown_bps"], arms[arm]["extra"]["months_pos"]), flush=True)
    print("WROTE %s | equiv_trades=%d | seconds=%.1f" % (a.out, eq_trades, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
