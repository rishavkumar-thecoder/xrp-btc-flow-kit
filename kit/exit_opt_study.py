# -*- coding: utf-8 -*-
"""exit_opt_study.py — Conservative bar-by-bar exit optimization on the 2 finalists.

Zero entry sweeping. Only tests 9 pre-specified exit rules directly derived from Exp 3 (trade-forensics):
  - ctrl_fixed_60     : frozen baseline (60 bps hard stop)
  - be_50 / be_80 / be_100 : move stop to entry (0 bps) after peak_fav >= X bps
  - trail_60_act60    : activate 60 bps trailing stop after peak_fav >= 60 bps
  - trail_80_act80    : activate 80 bps trailing stop after peak_fav >= 80 bps
  - vol_stop_10x      : initial stop = clamp(10 * pre_entry_rv60, 60, 150) bps
  - vol_stop_12x      : initial stop = clamp(12 * pre_entry_rv60, 60, 180) bps
  - vol10x_plus_be80  : vol_stop_10x + be_80

Intra-bar causality guarantee:
  At bar j, check existing cur_sp FIRST (and signal exit at j close -> O[j+1]),
  and ONLY tighten cur_sp from bar j's favorable wick AFTER surviving bar j.
  Matches analyze_locked.py identically on ctrl_fixed_60.
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import run_study as RS
import pool6_sweep as P6

FINALISTS = [
    ("T5_bn4", "bn4", "T5_20_30_K1_TH7"),
    ("S60_pool5", "pool5", "S60_K5_TH5"),
]

EXIT_RULES = [
    dict(name="ctrl_fixed_60", be_act=None, trail_act=None, trail_dist=None, vol_mult=None, vol_cap=None),
    dict(name="be_50",         be_act=50.0, trail_act=None, trail_dist=None, vol_mult=None, vol_cap=None),
    dict(name="be_80",         be_act=80.0, trail_act=None, trail_dist=None, vol_mult=None, vol_cap=None),
    dict(name="be_100",        be_act=100.0, trail_act=None, trail_dist=None, vol_mult=None, vol_cap=None),
    dict(name="trail_60_act60", be_act=None, trail_act=60.0, trail_dist=60.0, vol_mult=None, vol_cap=None),
    dict(name="trail_80_act80", be_act=None, trail_act=80.0, trail_dist=80.0, vol_mult=None, vol_cap=None),
    dict(name="vol_stop_10x",  be_act=None, trail_act=None, trail_dist=None, vol_mult=10.0, vol_cap=150.0),
    dict(name="vol_stop_12x",  be_act=None, trail_act=None, trail_dist=None, vol_mult=12.0, vol_cap=180.0),
    dict(name="vol10x_plus_be80", be_act=80.0, trail_act=None, trail_dist=None, vol_mult=10.0, vol_cap=150.0),
]


def pre_entry_rv60(C, e):
    lo = max(1, e - 60)
    if e <= lo + 1:
        return 0.0
    rets = np.diff(np.log(C[lo - 1:e])) * 1e4
    return float(np.std(rets)) if len(rets) > 1 else 0.0


def sim_exit_rule(fdn, fup, exs, exl, side, O, H, L, C, lo, hi, rule):
    trades = []
    t = lo
    be_act = rule["be_act"]
    trail_act = rule["trail_act"]
    trail_dist = rule["trail_dist"]
    vol_mult = rule["vol_mult"]
    vol_cap = rule["vol_cap"]

    while t < hi - 1:
        s = 0
        if fdn[t] and side in ("both", "short"):
            s = -1
        elif fup[t] and side in ("both", "long"):
            s = 1
        if s == 0:
            t += 1
            continue

        e = t + 1
        ep = float(O[e])
        if vol_mult is not None:
            rv = pre_entry_rv60(C, e)
            init_bps = min(vol_cap, max(60.0, vol_mult * rv))
        else:
            init_bps = 60.0
        init_frac = init_bps / 1e4
        cur_sp = ep * (1.0 + init_frac) if s == -1 else ep * (1.0 - init_frac)
        stop_kind = "stop"
        peak_fav_bps = 0.0

        ex = exs if s == -1 else exl
        xb = hi - 1
        xp = float(C[hi - 1])
        reason = "end"
        j = e
        while j < hi:
            # 1) Check CURRENT stop first (conservative: no same-bar lookahead)
            if s == -1 and H[j] >= cur_sp:
                xp = float(max(cur_sp, O[j]))
                xb = j
                reason = stop_kind
                break
            if s == 1 and L[j] <= cur_sp:
                xp = float(min(cur_sp, O[j]))
                xb = j
                reason = stop_kind
                break
            # 2) Frozen opposite-signal exit at next open
            if j < hi - 1 and ex[j]:
                xp = float(O[j + 1])
                xb = j + 1
                reason = "signal"
                break
            # 3) Strictly AFTER surviving bar j, update peak & tighten stop for j+1 onward
            if s == 1:
                fav_j = (float(H[j]) - ep) / ep * 1e4
            else:
                fav_j = (ep - float(L[j])) / ep * 1e4
            if fav_j > peak_fav_bps:
                peak_fav_bps = fav_j
            if be_act is not None and peak_fav_bps >= be_act:
                if (s == 1 and ep > cur_sp) or (s == -1 and ep < cur_sp):
                    cur_sp = ep
                    stop_kind = "be"
            if trail_act is not None and peak_fav_bps >= trail_act:
                cand_bps = peak_fav_bps - trail_dist
                cand_sp = ep * (1.0 + s * cand_bps / 1e4)
                if (s == 1 and cand_sp > cur_sp) or (s == -1 and cand_sp < cur_sp):
                    cur_sp = cand_sp
                    stop_kind = "trail"
            j += 1

        g = s * (xp - ep) / ep * 1e4
        trades.append(dict(sig=t, entry=e, exit=xb, side=s, gross=round(g, 3),
                           reason=reason, hold=xb - e, ep=ep, xp=xp))
        t = xb + 1
    return trades


def max_dd(seq):
    peak = cur = worst = 0.0
    for x in seq:
        cur += x
        if cur > peak:
            peak = cur
        if peak - cur > worst:
            worst = peak - cur
    return round(worst, 2)


def run_all(A, panels_bn, panels_p5, days, cells_by_id, lo, n):
    rows = []
    daily_both = {}  # (rule_name, label) -> np.array(len(days))

    for label, feed, cid in FINALISTS:
        c = cells_by_id[cid]
        windows, k, th = tuple(c["windows"]), c["k"], c["th"]
        src = panels_bn if feed == "bn4" else panels_p5
        # Precompute masks once
        masks_d = {}
        for day in days:
            d = src[day]
            jd, ju = RS.joint_masks(A, d, windows, k, th, {})
            masks_d[day] = (A.fresh(jd), A.fresh(ju), ju, jd)

        for rule in EXIT_RULES:
            rname = rule["name"]
            for side in ("both", "long", "short"):
                day_n13 = []
                flat_g = []
                tot_g = tot_B = 0.0
                tot_tr = tot_stop = tot_be = tot_trail = tot_sig = tot_end = 0
                holds = []
                by_m = {}
                for day in days:
                    d = src[day]
                    fdn, fup, exs, exl = masks_d[day]
                    tr = sim_exit_rule(fdn, fup, exs, exl, side, d["O"], d["H"], d["L"], d["C"], lo, n, rule)
                    dg = sum(t["gross"] for t in tr)
                    dn13 = dg - RS.FEE13 * len(tr)
                    day_n13.append(dn13)
                    tot_g += dg
                    tot_tr += len(tr)
                    mo = day[:7]
                    by_m[mo] = by_m.get(mo, 0.0) + dn13
                    for t in tr:
                        flat_g.append(t["gross"])
                        holds.append(t["hold"])
                        r = t["reason"]
                        if r == "stop": tot_stop += 1
                        elif r == "be": tot_be += 1
                        elif r == "trail": tot_trail += 1
                        elif r == "signal": tot_sig += 1
                        else: tot_end += 1
                        for j in range(t["entry"], t["exit"]):
                            tot_B += t["side"] * (d["C"][j + 1] / d["C"][j] - 1.0) * 1e4
                tot_n13 = round(sum(day_n13), 2)
                tot_n50 = round(tot_g - RS.FEE50 * tot_tr, 2)
                best_tr = max(flat_g) if flat_g else 0.0
                exbt = round(tot_n13 - (best_tr - RS.FEE13), 2) if flat_g else 0.0
                dd = max_dd(day_n13)
                wd = round(min(day_n13), 2) if day_n13 else 0.0
                wr = round(sum(1 for g in flat_g if g - RS.FEE13 > 0) / tot_tr, 4) if tot_tr else None
                mpos = sum(1 for v in by_m.values() if v > 0)
                arr = np.array(day_n13, dtype="float64")
                sh = round(float(arr.mean() / arr.std() * np.sqrt(365)), 2) if arr.std() > 0 else 0.0
                if side == "both":
                    daily_both[(rname, label)] = arr

                rows.append(dict(
                    strategy=label, feed=feed, cell_id=cid, rule=rname, side=side,
                    trades=tot_tr, stops=tot_stop, be_exits=tot_be, trail_exits=tot_trail,
                    sig_exits=tot_sig, end_exits=tot_end,
                    stop_rate=round(tot_stop / tot_tr, 4) if tot_tr else None,
                    avg_hold_min=round(float(np.mean(holds)), 1) if holds else None,
                    win_rate_net13=wr,
                    gross_total=round(tot_g, 2),
                    net13_total=tot_n13,
                    net50_total=tot_n50,
                    ex_best_trade_net13=exbt,
                    timing_alpha_total=round(tot_n13 - tot_B, 2),
                    max_dd_net13=dd,
                    ret_to_dd=round(tot_n13 / dd, 2) if dd > 0 else None,
                    worst_day_net13=wd,
                    sharpe=sh,
                    months_pos=mpos,
                    months_total=len(by_m),
                    by_month={m: round(v, 2) for m, v in sorted(by_m.items())},
                ))
        print(f"DONE {label} ({len(EXIT_RULES) * 3} runs)", flush=True)

    # 50/50 Blend table across rules (side="both")
    blends = []
    for rule in EXIT_RULES:
        rn = rule["name"]
        arr = 0.5 * daily_both[(rn, "T5_bn4")] + 0.5 * daily_both[(rn, "S60_pool5")]
        tot = round(float(arr.sum()), 2)
        dd = max_dd(arr)
        sh = round(float(arr.mean() / arr.std() * np.sqrt(365)), 2) if arr.std() > 0 else 0.0
        by_m = {}
        for day, v in zip(days, arr):
            by_m[day[:7]] = by_m.get(day[:7], 0.0) + float(v)
        blends.append(dict(
            rule=rn, net13_total=tot, max_dd_net13=dd,
            ret_to_dd=round(tot / dd, 2) if dd > 0 else None,
            worst_day_net13=round(float(arr.min()), 2),
            sharpe=sh,
            months_pos=sum(1 for v in by_m.values() if v > 0),
            months_total=len(by_m),
            by_month={m: round(v, 2) for m, v in sorted(by_m.items())},
        ))
    return rows, blends


def run_selftest(engine_path):
    import datetime
    cfg = SG.load_config()
    A = SG.load_engine(engine_path, cfg)
    n = cfg["frozen"]["N"]; lo = cfg["frozen"]["LO"]
    rng = np.random.default_rng(11)
    days = ["2026-01-01", "2026-01-02"]
    p_bn, p_p5 = {}, {}
    for i, d in enumerate(days):
        t0 = int(datetime.datetime(2026, 1, i + 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
        mins = np.arange(t0, t0 + n * 60000, 60000, dtype="int64")
        C = 1.0 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
        O = np.r_[1.0, C[:-1]]
        H = np.maximum(O, C) * (1 + np.abs(rng.normal(0, 0.0005, n)))
        L = np.minimum(O, C) * (1 - np.abs(rng.normal(0, 0.0005, n)))
        cb = rng.uniform(100, 200, (n, 4)); cs = rng.uniform(100, 200, (n, 4))
        p_bn[d] = dict(cb=cb, cs=cs, O=O, H=H, L=L, C=C, mins=mins)
        p_p5[d] = dict(cb=cb * 1.5, cs=cs * 1.5, O=O, H=H, L=L, C=C, mins=mins)

    # Exact parity check vs analyze_locked.sim on synthetic random masks
    d = p_bn[days[0]]
    fdn = rng.random(n) < 0.02
    fup = (rng.random(n) < 0.02) & ~fdn
    exs = rng.random(n) < 0.05
    exl = rng.random(n) < 0.05
    ref = A.sim(fdn, fup, exs, exl, "both", d["O"], d["H"], d["L"], d["C"], lo, n)
    got = sim_exit_rule(fdn, fup, exs, exl, "both", d["O"], d["H"], d["L"], d["C"], lo, n, EXIT_RULES[0])
    assert len(ref) == len(got), f"len mismatch {len(ref)} != {len(got)}"
    for r1, r2 in zip(ref, got):
        assert r1["entry"] == r2["entry"] and r1["exit"] == r2["exit"] and r1["gross"] == r2["gross"], (r1, r2)

    # BE stop sanity test: price jumps +60 bps then drops -100 bps -> must exit at BE (0 gross)
    O2 = np.ones(100); H2 = np.ones(100); L2 = np.ones(100); C2 = np.ones(100)
    H2[12] = 1.0065  # +65 bps favorable after entry at bar 11
    L2[13] = 0.9900  # crashes below entry on bar 13
    fdn2 = np.zeros(100, dtype=bool); fup2 = np.zeros(100, dtype=bool); ex2 = np.zeros(100, dtype=bool)
    fup2[10] = True
    be_tr = sim_exit_rule(fdn2, fup2, ex2, ex2, "both", O2, H2, L2, C2, 10, 100, EXIT_RULES[1])
    assert len(be_tr) == 1 and be_tr[0]["reason"] == "be" and abs(be_tr[0]["gross"]) < 1e-6, be_tr

    ng = json.load(open(os.path.join(HERE, "cross_audit_cells.json"), encoding="utf-8"))
    cells_by_id = {c["id"]: c for c in ng["cells"]}
    rows, blends = run_all(A, p_bn, p_p5, days, cells_by_id, lo, n)
    print(f"SELFTEST OK | parity={len(ref)} trades exact | BE test={be_tr[0]['reason']} | rows={len(rows)} blends={len(blends)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--out-dir", default="out_exit_opt")
    ap.add_argument("--none-grid", default=os.path.join(HERE, "cross_audit_cells.json"))
    ap.add_argument("--repo", default=os.environ.get("HF_DATASET_REPO", "rishavkumar/xrp-btc-flow"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        run_selftest(a.engine)
        return

    os.makedirs(a.out_dir, exist_ok=True)
    token = os.environ["HF_TOKEN"]
    cfg = SG.load_config()
    A = SG.load_engine(a.engine, cfg)
    n = cfg["frozen"]["N"]; lo = cfg["frozen"]["LO"]
    ra, rm = cfg["reference_feed"]["asset"], cfg["reference_feed"]["market"]

    from huggingface_hub import hf_hub_download
    paths, excl = P6.resolve_hf_files(a.repo, token)
    print("EXCLUDED OKX:", sorted(excl["okx"]), flush=True)

    panels_bn, panels_p5, days_241 = {}, {}, []
    for m in P6.MONTHS_8:
        dlist, mslist = P6.month_days(m)
        data_m = {}
        for v in ("binance", "bybit", "okx", "kucoin", "gate"):
            lp = hf_hub_download(repo_id=a.repo, repo_type="dataset", filename=paths[(v, m)], token=token)
            data_m[v] = P6.load_venue_month_arrays(lp, mslist)
            try:
                os.remove(lp)
            except Exception:
                pass
        for day, ds in zip(dlist, mslist):
            if day in excl["okx"]:
                continue
            ref = data_m["binance"][(ra, rm)][ds]
            O, H, L, C = ref[2], ref[3], ref[4], ref[5]
            mins = np.arange(ds, ds + n * 60000, 60000, dtype="int64")

            def pool(vlist):
                cb = np.zeros((n, 4), dtype="float64")
                cs = np.zeros((n, 4), dtype="float64")
                for si, key in enumerate(P6.SERIES):
                    for v in vlist:
                        cb[:, si] += data_m[v][key][ds][0]
                        cs[:, si] += data_m[v][key][ds][1]
                return dict(cb=cb, cs=cs, O=O, H=H, L=L, C=C, mins=mins)

            panels_bn[day] = pool(["binance"])
            panels_p5[day] = pool(["binance", "bybit", "okx", "kucoin", "gate"])
            days_241.append(day)
        print(f"LOADED {m} | cumulative days={len(days_241)}", flush=True)

    ng = json.load(open(a.none_grid, encoding="utf-8"))
    cells_by_id = {c["id"]: c for c in ng["cells"]}
    rows, blends = run_all(A, panels_bn, panels_p5, days_241, cells_by_id, lo, n)

    csv_path = os.path.join(a.out_dir, "exit_opt_results.csv")
    pd.DataFrame([{k: v for k, v in r.items() if k != "by_month"} for r in rows]).to_csv(csv_path, index=False)

    sum_path = os.path.join(a.out_dir, "exit_opt_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(dict(
            engine_sha256=SG.assert_engine(a.engine, cfg),
            days_241=len(days_241),
            excluded_okx=sorted(excl["okx"]),
            rows=rows,
            blends_50_50=blends,
        ), f, indent=1)
    print(f"WROTE {csv_path} ({len(rows)} rows) and {sum_path}", flush=True)


if __name__ == "__main__":
    main()
