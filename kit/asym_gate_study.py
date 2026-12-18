# -*- coding: utf-8 -*-
"""asym_gate_study.py — Asymmetric BN4-entry + POOL5-filter & causal rolling z-score test.

Track 1 (Raw TH, 4 parent shapes x 6 arms = 24 cells):
  Parent shapes loaded verbatim from cross_audit_cells.json:
    - T5_20_30_K1_TH7, T10_15_30_K2_TH10, D10_15_K2_TH10, S60_K5_TH5
  Arms (frozen engine analyze_locked.py, Binance 1m OHLC ref, 0.6% stop, EOD close):
    - arm0_bn4               : pure bn4 control
    - arm0_pool5             : pure pool5 control
    - arm1_entry_confirm_0pp : bn4 fresh entry & pool5 agrees (>0 / <0), bn4 exit
    - arm1_entry_confirm_1pp : bn4 fresh entry & pool5 agrees (>+0.01 / <-0.01), bn4 exit
    - arm2_exit_hold         : bn4 fresh entry, hold on bn4 flip unless pool5 also flips
    - arm3_full_gate         : bn4 fresh entry & pool5 agrees (0pp), exit only if both flip

Track 2 (Strictly causal rolling z-score, 3 shapes x 2 lookbacks x 3 Z x 5 arms = 90 cells):
  Shapes: S60_K5, T10_15_30_K2, T5_20_30_K1
  Lookbacks: 240m (4h) and 1440m (24h), contiguous calendar blocks (reset on missing days)
  Strictly causal: mu/sd at bar t computed ONLY from bars [t-L, t-1] (zero lookahead).
  Thresholds: Z in {1.5, 2.0, 2.5}
  Arms: arm0_bn4, arm0_pool5, arm1_entry_confirm, arm2_exit_hold, arm3_full_gate

Venues: BN + BY + OKX + KU + GATE (HTX excluded). 241 clean common days (Jan-Aug 2026).
Zero writes to any canonical HF prefix. Outputs go strictly to --out-dir artifact.
"""
import argparse, datetime, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import run_study as RS
import pool6_sweep as P6

PARENT_IDS = ["T5_20_30_K1_TH7", "T10_15_30_K2_TH10", "D10_15_K2_TH10", "S60_K5_TH5"]
Z_SHAPES = [
    ("S60_K5", (60,), 5),
    ("T10_15_30_K2", (10, 15, 30), 2),
    ("T5_20_30_K1", (5, 20, 30), 1),
]
Z_LOOKBACKS = (240, 1440)
Z_THRESHOLDS = (1.5, 2.0, 2.5)


def causal_zscore_1d_block(mat, lookback):
    """Strictly causal rolling z-score along axis=0 for a contiguous (T, 4) float64 array.

    For each row t, mean and std use ONLY rows [max(0, t-lookback), t-1] (exclusive of t).
    Requires min_obs = max(30, lookback // 2) finite samples and sd > 1e-12.
    """
    T, C = mat.shape
    min_obs = max(30, lookback // 2)
    z = np.full((T, C), np.nan, dtype="float64")
    fin = np.isfinite(mat)
    x = np.where(fin, mat, 0.0)
    f = fin.astype("float64")

    # Exclusive prefix sums: S[i] = sum(x[0:i])
    cx = np.vstack([np.zeros((1, C)), np.cumsum(x, axis=0)])
    cx2 = np.vstack([np.zeros((1, C)), np.cumsum(x * x, axis=0)])
    cf = np.vstack([np.zeros((1, C)), np.cumsum(f, axis=0)])

    idx = np.arange(T)
    lo = np.maximum(0, idx - lookback)
    cnt = cf[idx] - cf[lo]
    sx = cx[idx] - cx[lo]
    sx2 = cx2[idx] - cx2[lo]

    with np.errstate(invalid="ignore", divide="ignore"):
        mu = sx / cnt
        var = np.maximum(sx2 / cnt - mu * mu, 0.0)
        sd = np.sqrt(var)
        ok = fin & (cnt >= min_obs) & (sd > 1e-12)
        z = np.where(ok, (mat - mu) / sd, np.nan)
    return z


def contiguous_blocks(days):
    """Split sorted ISO date list into contiguous calendar-day blocks."""
    blocks = []
    cur = []
    prev_d = None
    for s in days:
        d = datetime.date.fromisoformat(s)
        if prev_d is not None and (d - prev_d).days != 1:
            blocks.append(cur)
            cur = []
        cur.append(s)
        prev_d = d
    if cur:
        blocks.append(cur)
    return blocks


def compute_rate_blocks(A, panels, days, w, k):
    """Returns dict[day] -> (1440, 4) rate array, computed per day matching frozen engine."""
    out = {}
    for day in days:
        d = panels[day]
        out[day] = A.lagdiff(A.ratio(d["cb"], d["cs"], w), k)
    return out


def compute_causal_z_by_day(rates_by_day, blocks, lookback):
    """Returns dict[day] -> (1440, 4) strictly causal z-score array, resetting on block gaps."""
    out = {}
    for blk in blocks:
        arr = np.vstack([rates_by_day[d] for d in blk])
        z = causal_zscore_1d_block(arr, lookback)
        for i, d in enumerate(blk):
            out[d] = z[i * 1440:(i + 1) * 1440]
    return out


def joint_th_masks(mat_dict, windows, th, day, strict_zero=False):
    """Returns (dn, up) boolean masks requiring all 4 feeds & all windows."""
    jd = ju = None
    for w in windows:
        r = mat_dict[w][day]
        fin = np.all(np.isfinite(r), axis=1)
        if strict_zero:
            dn = np.all(r < 0.0, axis=1) & fin
            up = np.all(r > 0.0, axis=1) & fin
        else:
            dn = np.all(r < -th, axis=1) & fin
            up = np.all(r > th, axis=1) & fin
        jd = dn.copy() if jd is None else (jd & dn)
        ju = up.copy() if ju is None else (ju & up)
    return jd, ju


def eval_arm(A, days, panels_bn, fdn_by_day, fup_by_day, exs_by_day, exl_by_day, side, lo, n, cfg, meta):
    per_day, rbd = {}, {}
    holds = []
    stops = 0
    for day in days:
        d = panels_bn[day]
        tr = A.sim(fdn_by_day[day], fup_by_day[day], exs_by_day[day], exl_by_day[day],
                   side, d["O"], d["H"], d["L"], d["C"], lo, n)
        per_day[day] = RS.metrics(tr, d, n)
        holds.extend(t["hold"] for t in tr)
        stops += sum(1 for t in tr if t["reason"] == "stop")
        rr = RS.trade_rows(tr, d)
        for r in rr:
            r["day"] = day
        rbd[day] = rr
    agg = RS.aggregate(per_day, days, rbd, cfg["rubric"])
    by_m = {}
    for day in days:
        mo = day[:7]
        by_m[mo] = by_m.get(mo, 0.0) + per_day[day]["net13"]
    m_pos = sum(1 for v in by_m.values() if v > 0)
    nt = agg["trades"]
    rec = dict(
        **meta,
        trades=nt,
        avg_hold_min=round(float(np.mean(holds)), 2) if holds else None,
        med_hold_min=round(float(np.median(holds)), 2) if holds else None,
        stops_total=stops,
        stop_rate=round(stops / nt, 4) if nt > 0 else None,
        gross_total=agg["gross_total"],
        net13_total=agg["net13_total"],
        net50_total=agg["net50_total"],
        timing_alpha_total=agg["timing_alpha_total"],
        ex_best_trade_net13=agg["ex_best_trade_net13"],
        ex_best_day_net13=agg["ex_best_day_net13"],
        worst_day_net13=agg["worst_day_net13"],
        max_dd_net13=agg["cumulative_net13_max_drawdown_bps"],
        top1_share=agg["top_trade_share_of_total_gross"],
        win_rate_net13=agg["win_rate_net13"],
        months_pos=m_pos,
        months_total=len(by_m),
        by_month={k: round(v, 2) for k, v in sorted(by_m.items())},
    )
    return rec


def run_study(A, panels_bn, panels_p5, days, cells_by_id, lo, n, cfg):
    blocks = contiguous_blocks(days)
    all_rows = []

    # Cache rate arrays per (feed, w, k)
    rate_cache = {}
    def get_rates(feed, windows, k):
        p = panels_bn if feed == "bn4" else panels_p5
        dmap = {}
        for w in windows:
            key = (feed, w, k)
            if key not in rate_cache:
                rate_cache[key] = compute_rate_blocks(A, p, days, w, k)
            dmap[w] = rate_cache[key]
        return dmap

    # ---- TRACK 1: Raw TH asymmetric role split ----
    for cid in PARENT_IDS:
        c = cells_by_id[cid]
        windows = tuple(c["windows"]); k = c["k"]; th = c["th"]; side = c["side"]
        bn_r = get_rates("bn4", windows, k)
        p5_r = get_rates("pool5", windows, k)

        bn_dn, bn_up, bn_fdn, bn_fup = {}, {}, {}, {}
        p5_dn, p5_up, p5_fdn, p5_fup = {}, {}, {}, {}
        p5_s0_dn, p5_s0_up, p5_s1_dn, p5_s1_up = {}, {}, {}, {}

        for day in days:
            bd, bu = joint_th_masks(bn_r, windows, th, day)
            bn_dn[day], bn_up[day] = bd, bu
            bn_fdn[day], bn_fup[day] = A.fresh(bd), A.fresh(bu)

            pd_, pu_ = joint_th_masks(p5_r, windows, th, day)
            p5_dn[day], p5_up[day] = pd_, pu_
            p5_fdn[day], p5_fup[day] = A.fresh(pd_), A.fresh(pu_)

            s0d, s0u = joint_th_masks(p5_r, windows, 0.0, day, strict_zero=True)
            p5_s0_dn[day], p5_s0_up[day] = s0d, s0u
            s1d, s1u = joint_th_masks(p5_r, windows, 0.01, day)
            p5_s1_dn[day], p5_s1_up[day] = s1d, s1u

        arms = [
            ("arm0_bn4", bn_fdn, bn_fup, bn_up, bn_dn),
            ("arm0_pool5", p5_fdn, p5_fup, p5_up, p5_dn),
            ("arm1_entry_confirm_0pp",
             {d: bn_fdn[d] & p5_s0_dn[d] for d in days},
             {d: bn_fup[d] & p5_s0_up[d] for d in days},
             bn_up, bn_dn),
            ("arm1_entry_confirm_1pp",
             {d: bn_fdn[d] & p5_s1_dn[d] for d in days},
             {d: bn_fup[d] & p5_s1_up[d] for d in days},
             bn_up, bn_dn),
            ("arm2_exit_hold",
             bn_fdn, bn_fup,
             {d: bn_up[d] & p5_s0_up[d] for d in days},
             {d: bn_dn[d] & p5_s0_dn[d] for d in days}),
            ("arm3_full_gate",
             {d: bn_fdn[d] & p5_s0_dn[d] for d in days},
             {d: bn_fup[d] & p5_s0_up[d] for d in days},
             {d: bn_up[d] & p5_s0_up[d] for d in days},
             {d: bn_dn[d] & p5_s0_dn[d] for d in days}),
        ]
        for aname, fdn, fup, exs, exl in arms:
            meta = dict(track="raw_th", shape=cid, arm=aname, lookback_m=None, z_th=None, raw_th=th, side=side)
            all_rows.append(eval_arm(A, days, panels_bn, fdn, fup, exs, exl, side, lo, n, cfg, meta))
        print(f"DONE Track1 {cid}", flush=True)

    # ---- TRACK 2: Strictly causal rolling z-score ----
    for sname, windows, k in Z_SHAPES:
        bn_r = get_rates("bn4", windows, k)
        p5_r = get_rates("pool5", windows, k)
        for L in Z_LOOKBACKS:
            bn_z = {w: compute_causal_z_by_day(bn_r[w], blocks, L) for w in windows}
            p5_z = {w: compute_causal_z_by_day(p5_r[w], blocks, L) for w in windows}
            p5_z0_dn = {}
            p5_z0_up = {}
            for day in days:
                s0d, s0u = joint_th_masks(p5_z, windows, 0.0, day, strict_zero=True)
                p5_z0_dn[day], p5_z0_up[day] = s0d, s0u
            for zth in Z_THRESHOLDS:
                bn_dn, bn_up, bn_fdn, bn_fup = {}, {}, {}, {}
                p5_dn, p5_up, p5_fdn, p5_fup = {}, {}, {}, {}
                for day in days:
                    bd, bu = joint_th_masks(bn_z, windows, zth, day)
                    bn_dn[day], bn_up[day] = bd, bu
                    bn_fdn[day], bn_fup[day] = A.fresh(bd), A.fresh(bu)
                    pd_, pu_ = joint_th_masks(p5_z, windows, zth, day)
                    p5_dn[day], p5_up[day] = pd_, pu_
                    p5_fdn[day], p5_fup[day] = A.fresh(pd_), A.fresh(pu_)
                arms = [
                    ("arm0_bn4", bn_fdn, bn_fup, bn_up, bn_dn),
                    ("arm0_pool5", p5_fdn, p5_fup, p5_up, p5_dn),
                    ("arm1_entry_confirm",
                     {d: bn_fdn[d] & p5_z0_dn[d] for d in days},
                     {d: bn_fup[d] & p5_z0_up[d] for d in days},
                     bn_up, bn_dn),
                    ("arm2_exit_hold",
                     bn_fdn, bn_fup,
                     {d: bn_up[d] & p5_z0_up[d] for d in days},
                     {d: bn_dn[d] & p5_z0_dn[d] for d in days}),
                    ("arm3_full_gate",
                     {d: bn_fdn[d] & p5_z0_dn[d] for d in days},
                     {d: bn_fup[d] & p5_z0_up[d] for d in days},
                     {d: bn_up[d] & p5_z0_up[d] for d in days},
                     {d: bn_dn[d] & p5_z0_dn[d] for d in days}),
                ]
                for aname, fdn, fup, exs, exl in arms:
                    meta = dict(track="causal_z", shape=sname, arm=aname, lookback_m=L, z_th=zth, raw_th=None, side="both")
                    all_rows.append(eval_arm(A, days, panels_bn, fdn, fup, exs, exl, "both", lo, n, cfg, meta))
            print(f"DONE Track2 {sname} L={L}", flush=True)
    return all_rows


def evaluate_pass_gate(rows):
    """Pre-registered gate: beats parent arm0_bn4 on net13 AND timing_alpha, exBT > 0, months_pos >= 5."""
    ctrl = {}
    for r in rows:
        if r["arm"] == "arm0_bn4":
            key = (r["track"], r["shape"], r["lookback_m"], r["z_th"])
            ctrl[key] = r
    passed = []
    for r in rows:
        if r["arm"] in ("arm0_bn4", "arm0_pool5"):
            continue
        key = (r["track"], r["shape"], r["lookback_m"], r["z_th"])
        c = ctrl.get(key)
        if not c:
            continue
        ok = (
            r["net13_total"] > c["net13_total"]
            and r["timing_alpha_total"] > c["timing_alpha_total"]
            and r["ex_best_trade_net13"] > 0
            and r["months_pos"] >= 5
        )
        if ok:
            passed.append(dict(
                track=r["track"], shape=r["shape"], arm=r["arm"],
                lookback_m=r["lookback_m"], z_th=r["z_th"],
                net13=r["net13_total"], delta_net13=round(r["net13_total"] - c["net13_total"], 2),
                alpha=r["timing_alpha_total"], delta_alpha=round(r["timing_alpha_total"] - c["timing_alpha_total"], 2),
                exBT=r["ex_best_trade_net13"], dd=r["max_dd_net13"],
                trades=r["trades"], avg_hold_min=r["avg_hold_min"],
                stop_rate=r["stop_rate"], months_pos=f"{r['months_pos']}/{r['months_total']}",
            ))
    passed.sort(key=lambda x: x["net13"], reverse=True)
    return passed


def run_selftest(engine_path):
    cfg = SG.load_config()
    A = SG.load_engine(engine_path, cfg)
    rng = np.random.default_rng(42)

    # 1) Strict causality check on causal_zscore_1d_block
    mat = rng.normal(0, 1, size=(500, 4))
    z1 = causal_zscore_1d_block(mat, 240)
    mat2 = mat.copy()
    mat2[300:, :] += 999.0  # perturb future & bar 300
    z2 = causal_zscore_1d_block(mat2, 240)
    assert np.allclose(z1[:300], z2[:300], equal_nan=True), "CAUSALITY FAIL before t=300"
    assert np.all(np.isfinite(z1[240:300])), "Expected finite z after lookback"

    # 2) Contiguous block splitting
    blks = contiguous_blocks(["2026-02-05", "2026-02-06", "2026-02-08", "2026-02-09"])
    assert blks == [["2026-02-05", "2026-02-06"], ["2026-02-08", "2026-02-09"]], blks

    # 3) Synthetic 4-day end-to-end smoke + parity with RS.sim_cell
    n = cfg["frozen"]["N"]; lo = cfg["frozen"]["LO"]
    days = ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]
    p_bn, p_p5 = {}, {}
    for i, d in enumerate(days):
        t0 = int(datetime.datetime(2026, 1, i + 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
        mins = np.arange(t0, t0 + n * 60000, 60000, dtype="int64")
        ret = rng.normal(0, 0.0005, n)
        C = 1.0 * np.exp(np.cumsum(ret))
        O = np.r_[1.0, C[:-1]]
        H = np.maximum(O, C) * (1 + np.abs(rng.normal(0, 0.0003, n)))
        L = np.minimum(O, C) * (1 - np.abs(rng.normal(0, 0.0003, n)))
        cb1 = rng.uniform(100, 200, (n, 4)); cs1 = rng.uniform(100, 200, (n, 4))
        cb2 = cb1 * 2.0 + rng.uniform(0, 50, (n, 4)); cs2 = cs1 * 2.0 + rng.uniform(0, 50, (n, 4))
        p_bn[d] = dict(cb=cb1, cs=cs1, O=O, H=H, L=L, C=C, mins=mins)
        p_p5[d] = dict(cb=cb2, cs=cs2, O=O, H=H, L=L, C=C, mins=mins)

    ng = json.load(open(os.path.join(HERE, "cross_audit_cells.json"), encoding="utf-8"))
    cells_by_id = {c["id"]: c for c in ng["cells"]}
    rows = run_study(A, p_bn, p_p5, days, cells_by_id, lo, n, cfg)
    assert len(rows) == 4 * 6 + 3 * 2 * 3 * 5, f"Unexpected row count: {len(rows)}"

    # Exact parity check on arm0_bn4 for S60_K5_TH5
    c = cells_by_id["S60_K5_TH5"]
    ref_trades = 0
    for d in days:
        ref_trades += len(RS.sim_cell(A, p_bn[d], tuple(c["windows"]), c["k"], c["th"], {}, lo, n))
    got = [r for r in rows if r["track"] == "raw_th" and r["shape"] == "S60_K5_TH5" and r["arm"] == "arm0_bn4"][0]
    assert got["trades"] == ref_trades, f"Parity mismatch: {got['trades']} != {ref_trades}"
    print(f"SELFTEST OK | rows={len(rows)} | S60_K5_TH5 parity trades={ref_trades}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--out-dir", default="out_asym_gate")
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

    panels_bn, panels_p5 = {}, {}
    days_241 = []
    for m in P6.MONTHS_8:
        dlist, mslist = P6.month_days(m)
        venues_m = ["binance", "bybit", "okx", "kucoin", "gate"]
        data_m = {}
        for v in venues_m:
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
                        b, s = data_m[v][key][ds][0], data_m[v][key][ds][1]
                        cb[:, si] += b
                        cs[:, si] += s
                return dict(cb=cb, cs=cs, O=O, H=H, L=L, C=C, mins=mins)

            panels_bn[day] = pool(["binance"])
            panels_p5[day] = pool(["binance", "bybit", "okx", "kucoin", "gate"])
            days_241.append(day)
        print(f"LOADED {m} | cumulative days={len(days_241)}", flush=True)

    ng = json.load(open(a.none_grid, encoding="utf-8"))
    cells_by_id = {c["id"]: c for c in ng["cells"]}
    rows = run_study(A, panels_bn, panels_p5, days_241, cells_by_id, lo, n, cfg)
    passed = evaluate_pass_gate(rows)

    csv_rows = []
    for r in rows:
        flat = {k: v for k, v in r.items() if k != "by_month"}
        csv_rows.append(flat)
    csv_path = os.path.join(a.out_dir, "asym_gate_results.csv")
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    summary = dict(
        lineage="asym_bn4_pool5_gate_plus_causal_zscore",
        engine_sha256=SG.assert_engine(a.engine, cfg),
        days_241=len(days_241),
        excluded_okx=sorted(excl["okx"]),
        htx_excluded=True,
        total_cells=len(rows),
        pass_gate_count=len(passed),
        pass_gate=passed,
        track1_raw_th=[r for r in rows if r["track"] == "raw_th"],
        track2_top15_net13=sorted([r for r in rows if r["track"] == "causal_z"],
                                  key=lambda x: x["net13_total"], reverse=True)[:15],
        track2_top15_alpha=sorted([r for r in rows if r["track"] == "causal_z"],
                                  key=lambda x: x["timing_alpha_total"], reverse=True)[:15],
    )
    sum_path = os.path.join(a.out_dir, "asym_gate_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"WROTE {sum_path} and {csv_path} | pass_gate={len(passed)}", flush=True)


if __name__ == "__main__":
    main()
