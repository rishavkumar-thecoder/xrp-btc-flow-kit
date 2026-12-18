# -*- coding: utf-8 -*-
"""trade_forensics.py — Export full per-trade path forensics for the 2 broad-based finalists.

Finalists (frozen engine analyze_locked.py, 241 clean Jan-Aug 2026 days, no HTX):
  1. T5_bn4    : T5_20_30_K1_TH7 on bn4  (82 trades, +2,464.5 bps, 7/8 green)
  2. S60_pool5 : S60_K5_TH5 on pool5     (347 trades, +2,852.9 bps, 6/8 green)

Exports strictly to --out-dir artifact (zero canonical HF writes):
  - forensics_trades.csv  (every single trade with MFE/MAE, timing, causal pre-entry vol)
  - forensics_daily.csv   (241-day aligned daily net13/gross/trades for both finalists)
  - forensics_summary.json (sanity parity counts vs prior runs)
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


def trade_excursion(tr, d):
    """Compute strictly causal pre-entry vol & intra-trade MFE/MAE (bps)."""
    O, H, L, C = d["O"], d["H"], d["L"], d["C"]
    e, xb, s, ep = int(tr["entry"]), int(tr["exit"]), int(tr["side"]), float(tr["ep"])

    # Pre-entry realized vol (strictly before entry bar e)
    lo60 = max(1, e - 60)
    if e > lo60:
        rets60 = np.diff(np.log(C[lo60 - 1:e])) * 1e4
        rv60 = float(np.std(rets60)) if len(rets60) > 1 else None
    else:
        rv60 = None
    lo_r = max(0, e - 60)
    range60 = float((np.max(H[lo_r:e]) - np.min(L[lo_r:e])) / ep * 1e4) if e > lo_r else None

    if e >= 2:
        rets_day = np.diff(np.log(C[:e])) * 1e4
        day_rv = float(np.std(rets_day)) if len(rets_day) > 1 else None
    else:
        day_rv = None

    # Intra-trade excursion across [entry .. exit-1] (before exit/stop bar closes)
    end_idx = max(e + 1, xb)
    h_slice = H[e:end_idx]
    l_slice = L[e:end_idx]
    if s == 1:
        fav = (h_slice - ep) / ep * 1e4
        adv = (ep - l_slice) / ep * 1e4
    else:
        fav = (ep - l_slice) / ep * 1e4
        adv = (h_slice - ep) / ep * 1e4

    mfe_i = int(np.argmax(fav))
    mae_i = int(np.argmax(adv))
    mfe = float(fav[mfe_i])
    mae = float(adv[mae_i])

    # Pre-exit peak specifically excluding exit bar when xb > e
    if xb > e:
        peak_pre_exit = mfe
    else:
        peak_pre_exit = 0.0

    # Matched-exposure buy/hold B for timing alpha
    B = 0.0
    for j in range(e, xb):
        B += s * (C[j + 1] / C[j] - 1.0) * 1e4

    return dict(
        mfe_bps=round(mfe, 2),
        mae_bps=round(mae, 2),
        peak_pre_exit_bps=round(peak_pre_exit, 2),
        time_to_mfe_min=mfe_i,
        time_to_mae_min=mae_i,
        entry_rv60_bps=round(rv60, 3) if rv60 is not None else None,
        entry_range60_bps=round(range60, 2) if range60 is not None else None,
        day_open_rv_bps=round(day_rv, 3) if day_rv is not None else None,
        matched_B_bps=round(B, 2),
    )


def run_export(A, panels_bn, panels_p5, days, cells_by_id, lo, n):
    trade_rows = []
    daily = {d: dict(day=d) for d in days}
    summary = {}

    for label, feed, cid in FINALISTS:
        c = cells_by_id[cid]
        windows, k, th, side = tuple(c["windows"]), c["k"], c["th"], c["side"]
        src = panels_bn if feed == "bn4" else panels_p5
        tot_g = tot_n13 = tot_B = 0.0
        tot_tr = tot_stops = 0
        by_m = {}

        for day in days:
            d = src[day]
            jd, ju = RS.joint_masks(A, d, windows, k, th, {})
            tr_list = A.sim(A.fresh(jd), A.fresh(ju), ju, jd, side,
                            d["O"], d["H"], d["L"], d["C"], lo, n)
            day_g = sum(t["gross"] for t in tr_list)
            day_n13 = day_g - RS.FEE13 * len(tr_list)
            daily[day][f"{label}_trades"] = len(tr_list)
            daily[day][f"{label}_gross"] = round(day_g, 2)
            daily[day][f"{label}_net13"] = round(day_n13, 2)
            tot_g += day_g
            tot_n13 += day_n13
            tot_tr += len(tr_list)
            mo = day[:7]
            by_m[mo] = by_m.get(mo, 0.0) + day_n13

            for t in tr_list:
                exc = trade_excursion(t, d)
                tot_B += exc["matched_B_bps"]
                if t["reason"] == "stop":
                    tot_stops += 1
                e_utc = RS.utc(d, t["entry"])
                x_utc = RS.utc(d, t["exit"])
                n13 = round(t["gross"] - RS.FEE13, 3)
                n50 = round(t["gross"] - RS.FEE50, 3)
                trade_rows.append(dict(
                    strategy=label,
                    feed=feed,
                    cell_id=cid,
                    day=day,
                    month=mo,
                    side=("LONG" if t["side"] == 1 else "SHORT"),
                    entry_utc=e_utc,
                    exit_utc=x_utc,
                    entry_hour_utc=int(e_utc[11:13]),
                    entry_idx=int(t["entry"]),
                    exit_idx=int(t["exit"]),
                    hold_min=int(t["hold"]),
                    reason=t["reason"],
                    ep=float(t["ep"]),
                    xp=float(t["xp"]),
                    gross_bps=float(t["gross"]),
                    net13_bps=n13,
                    net50_bps=n50,
                    timing_alpha_bps=round(n13 - exc["matched_B_bps"], 2),
                    **exc,
                ))

        summary[label] = dict(
            feed=feed, cell_id=cid, days=len(days), trades=tot_tr,
            stops=tot_stops, stop_rate=round(tot_stops / tot_tr, 4) if tot_tr else None,
            gross_total=round(tot_g, 2),
            net13_total=round(tot_n13, 2),
            timing_alpha_total=round(tot_n13 - tot_B, 2),
            months_pos=sum(1 for v in by_m.values() if v > 0),
            by_month={m: round(v, 2) for m, v in sorted(by_m.items())},
        )
    daily_rows = [daily[d] for d in days]
    return trade_rows, daily_rows, summary


def run_selftest(engine_path):
    import datetime
    cfg = SG.load_config()
    A = SG.load_engine(engine_path, cfg)
    n = cfg["frozen"]["N"]; lo = cfg["frozen"]["LO"]
    rng = np.random.default_rng(7)
    days = ["2026-01-01", "2026-01-02"]
    p_bn, p_p5 = {}, {}
    for i, d in enumerate(days):
        t0 = int(datetime.datetime(2026, 1, i + 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
        mins = np.arange(t0, t0 + n * 60000, 60000, dtype="int64")
        C = 1.0 * np.exp(np.cumsum(rng.normal(0, 0.0006, n)))
        O = np.r_[1.0, C[:-1]]
        H = np.maximum(O, C) * (1 + np.abs(rng.normal(0, 0.0004, n)))
        L = np.minimum(O, C) * (1 - np.abs(rng.normal(0, 0.0004, n)))
        cb = rng.uniform(100, 200, (n, 4)); cs = rng.uniform(100, 200, (n, 4))
        p_bn[d] = dict(cb=cb, cs=cs, O=O, H=H, L=L, C=C, mins=mins)
        p_p5[d] = dict(cb=cb * 1.5, cs=cs * 1.5, O=O, H=H, L=L, C=C, mins=mins)
    ng = json.load(open(os.path.join(HERE, "cross_audit_cells.json"), encoding="utf-8"))
    cells_by_id = {c["id"]: c for c in ng["cells"]}
    tr, dr, sm = run_export(A, p_bn, p_p5, days, cells_by_id, lo, n)
    assert len(dr) == 2 and "T5_bn4" in sm and "S60_pool5" in sm
    print(f"SELFTEST OK | daily_rows={len(dr)} | trade_rows={len(tr)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--out-dir", default="out_forensics")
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
    trade_rows, daily_rows, summary = run_export(A, panels_bn, panels_p5, days_241, cells_by_id, lo, n)

    tp = os.path.join(a.out_dir, "forensics_trades.csv")
    dp = os.path.join(a.out_dir, "forensics_daily.csv")
    sp = os.path.join(a.out_dir, "forensics_summary.json")
    pd.DataFrame(trade_rows).to_csv(tp, index=False)
    pd.DataFrame(daily_rows).to_csv(dp, index=False)
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(dict(
            engine_sha256=SG.assert_engine(a.engine, cfg),
            days_241=len(days_241),
            excluded_okx=sorted(excl["okx"]),
            finalists=summary,
        ), f, indent=1)
    print(f"WROTE {tp} ({len(trade_rows)} rows), {dp} ({len(daily_rows)} rows), {sp}", flush=True)
    for k, v in summary.items():
        print(f"  {k}: trades={v['trades']} stops={v['stops']} ({v['stop_rate']}) g={v['gross_total']} n13={v['net13_total']} a={v['timing_alpha_total']} mo={v['months_pos']}/8", flush=True)


if __name__ == "__main__":
    main()
