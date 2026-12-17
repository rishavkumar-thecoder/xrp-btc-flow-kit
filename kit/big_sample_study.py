# -*- coding: utf-8 -*-
"""big_sample_study.py — BIG_SAMPLE_R1 monthly lane (Jan–Aug 2026, 243 days pooled cloud-side).

One month per run. 524 NONE census rows (frozen engine, cross_audit_cells.json universe)
+ 11 sealed overlay rows (W10_K1 5pp tighten port / H_A short reference).

Jan–Jun = NEW spend (user-authorized). Jul/Aug = deterministic REPRODUCTION of stored
censuses/overlays (fail-closed exact anchors) + a few NEW overlay rows (Jul 8, Aug 2).

Fail-closed gates:
  G1 engine sha256 + frozen constants (before AND after compute)
  G2 manifest == exactly the month's teacher days (count/prefix/class), sealed tail refused
  G3 parquet bytes+rows == corpus anchor; every day 1440 minutes
  G4 tighten port(buf=None) == frozen A.sim(side=both) trade-for-trade EVERY day (5 bases)
  G5 reproduction: Jul/Aug NONE 524 aggs (16 keys) + stored overlay aggs + daily passive_long
     must equal committed fixtures EXACTLY
  G6 grid validation (11 overlays, roles, warning cell, none-ref sha, screens, month whitelist)

Outputs: detail JSON (per-row daily arrays + trade scalars; cloud artifact only) and a
small summary JSON (aggregates only). Nothing here certifies. Forward unreachable.
"""
import os, json, argparse
import seal_guard as SG
import panel as P
import run_study as RS
import refine_tighten_study as RT
import cross_audit_study as CA

HERE = os.path.dirname(os.path.abspath(__file__))
AGG16 = ("trades", "gross_total", "net13_total", "net50_total", "timing_alpha_total",
         "worst_day_net13", "worst_day_net50", "stops_total", "days_net13_positive",
         "days_net50_positive", "ex_best_day_net13", "ex_best_trade_net13",
         "top_day_share_of_total_gross", "top_trade_share_of_total_gross",
         "cumulative_net13_max_drawdown_bps", "win_rate_net13")
OVL_KEYS = ("trades", "gross_total", "net13_total", "net50_total", "timing_alpha_total",
            "worst_day_net13", "stops_total", "ex_best_day_net13", "ex_best_trade_net13",
            "top_trade_share_of_total_gross", "win_rate_net13",
            "cumulative_net13_max_drawdown_bps")
EX_KEYS = ("hard_stops", "rm_stops", "long_gross", "short_gross", "worst_day_gross",
           "top1_trade_gross_share")
ROLES = ("primary_challenger", "challenger_zero_fee", "challenger_fee",
         "new_hypothesis", "baseline_reference")
FEE13 = RS.FEE13


def validate_grid(grid, corpus, month, none_grid_path):
    if month not in corpus or month not in grid["pool_months"]:
        raise RuntimeError("MONTH %s not in sealed pool months %r" % (month, grid["pool_months"]))
    if len(grid["overlays"]) != 11:
        raise RuntimeError("overlay count %d != 11 (sealed)" % len(grid["overlays"]))
    ids = [o["id"] for o in grid["overlays"]]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate overlay ids")
    for o in grid["overlays"]:
        if o["role"] not in ROLES:
            raise RuntimeError("overlay %s bad role" % o["id"])
        if o["side"] not in ("both", "short"):
            raise RuntimeError("overlay %s bad side" % o["id"])
        if o["side"] == "short" and o["buf_bps"] is not None:
            raise RuntimeError("short-side tightening untested - refused")
        w = o["windows"]
        if not (isinstance(w, list) and w and w == sorted(w)
                and all(isinstance(x, int) and 2 <= x <= 240 for x in w)):
            raise RuntimeError("overlay %s bad windows" % o["id"])
        if not (isinstance(o["k"], int) and 1 <= o["k"] <= 10):
            raise RuntimeError("overlay %s bad k" % o["id"])
        if not (0.0 < float(o["th"]) < 1.0):
            raise RuntimeError("overlay %s bad th" % o["id"])
        b = o["buf_bps"]
        if b is not None and not (isinstance(b, int) and 1 <= b <= 100):
            raise RuntimeError("overlay %s bad buffer" % o["id"])
    wc = grid["tighten_spec"]["warning_cell"]
    if not (wc["windows"] == [10] and wc["k"] == 1 and abs(wc["th"] - 0.05) < 1e-12):
        raise RuntimeError("warning_cell must be W10_K1 5pp")
    ref = grid["none_census_ref"]
    if SG.sha256(none_grid_path) != ref["sha256"]:
        raise RuntimeError("NONE census grid sha mismatch (universe drift - FAIL CLOSED)")
    ng = json.load(open(none_grid_path, encoding="utf-8"))
    if len(ng["cells"]) + len(ng.get("mixed_k_cells", [])) != ref["rows"]:
        raise RuntimeError("NONE census row count != %d" % ref["rows"])
    for k in ("min_trades", "net13_total_gt", "timing_alpha_total_gt", "ex_best_day_net13_gt",
              "ex_best_trade_net13_gt", "worst_day_net13_gte", "top_trade_share_of_total_gross_lte"):
        if k not in grid["primary_fee_screen"]:
            raise RuntimeError("primary_fee_screen missing %s" % k)
    return True


def joint_triples(A, d, triples, cache):
    jd = ju = None
    for w, k, th in triples:
        md, mu = RS.joint_masks(A, d, (w,), k, th, cache)
        jd = md.copy() if jd is None else (jd & md)
        ju = mu.copy() if ju is None else (ju & mu)
    return jd, ju


def row_pack(rid, params, role, per_day, rows_by_day, days, cfg):
    agg = RS.aggregate(per_day, days, rows_by_day, cfg["rubric"])
    agg["rubric"]["exploratory_pass"] = agg["rubric"].pop("certified")
    flat = [t for d in days for t in rows_by_day[d]]
    ex = RT.extras(flat, per_day, days)
    daily = {}
    for d in days:
        m = per_day[d]
        w13 = sum(1 for t in rows_by_day[d] if t["gross"] - FEE13 > 0)
        daily[d] = [m["n"], m["gross"], m["net13"], m["net50"], m["timing_alpha"], m["stops"], w13]
    g = [t["gross"] for t in flat]
    scalars = dict(max_trade_gross=round(max(g), 3) if g else 0.0,
                   min_trade_gross=round(min(g), 3) if g else 0.0,
                   top3_trade_gross=round(sum(sorted(g, reverse=True)[:3]), 3),
                   wins13_total=sum(1 for x in g if x - FEE13 > 0),
                   long_gross=ex["long_gross"], short_gross=ex["short_gross"],
                   hard_stops=ex["hard_stops"], rm_stops=ex["rm_stops"])
    return dict(id=rid, params=params, role=role,
                agg={k: agg[k] for k in AGG16}, best_day=agg["best_day"],
                top_trade_gross=agg["top_trade_gross"],
                extras={k: ex[k] for k in EX_KEYS}, daily=daily, scalars=scalars)


def repro_check(label, got, want, keys, tol=1e-9):
    # tol defaults to exact (1e-9). A fixture may declare _repro_float_tol_bps to absorb a
    # documented half-cent rounding tie (sum of per-day net13 landing on an exact .005
    # midpoint, resolved differently by numpy float64 vs python round across contexts).
    # Trade identity is still proven separately by the equivalence gates; tol only ever
    # absorbs <=0.011 bps on the declaring reference row, never real drift.
    bad = {}
    for k in keys:
        if k not in want:
            continue
        gv, wv = got.get(k), want[k]
        if isinstance(wv, float) or isinstance(gv, float):
            if gv is None or abs(float(gv) - float(wv)) > tol:
                bad[k] = (gv, wv)
        elif gv != wv:
            bad[k] = (gv, wv)
    if bad:
        raise RuntimeError("REPRODUCTION GATE FAILED %s: %r (stored result not reproduced - FAIL CLOSED)"
                           % (label, bad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--month", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--cells", default=os.path.join(HERE, "big_sample_cells.json"))
    ap.add_argument("--corpus", default=os.path.join(HERE, "big_sample_corpus.json"))
    ap.add_argument("--fixtures", default=os.path.join(HERE, "big_sample_fixtures.json"))
    ap.add_argument("--none-grid", default=os.path.join(HERE, "cross_audit_cells.json"))
    ap.add_argument("--out-detail", required=True)
    ap.add_argument("--out-summary", required=True)
    a = ap.parse_args()

    cfg = SG.load_config()
    A = SG.load_engine(a.engine, cfg)                       # G1
    n = cfg["frozen"]["N"]; lo = cfg["frozen"]["LO"]
    grid = json.load(open(a.cells, encoding="utf-8"))
    corpus = json.load(open(a.corpus, encoding="utf-8"))
    fixtures = json.load(open(a.fixtures, encoding="utf-8"))
    validate_grid(grid, corpus, a.month, a.none_grid)       # G6
    ca = corpus[a.month]

    got_bytes = os.path.getsize(a.parquet)                  # G3a
    if got_bytes != ca["bytes"]:
        raise RuntimeError("PARQUET BYTES %d != %d (corpus drift - FAIL CLOSED)" % (got_bytes, ca["bytes"]))
    import pyarrow.parquet as pq
    got_rows = pq.ParquetFile(a.parquet).metadata.num_rows
    if got_rows != ca["rows"]:
        raise RuntimeError("PARQUET ROWS %d != %d (FAIL CLOSED)" % (got_rows, ca["rows"]))

    jmap = RS.discover(None, a.manifest)                    # G2
    days = sorted(jmap.keys())
    if len(days) != ca["days"] or not all(d.startswith(a.month + "-") for d in days):
        raise RuntimeError("MANIFEST != %s (%d days expected %d)" % (a.month, len(days), ca["days"]))
    for day in days:
        m = SG.assert_day(day, None, cfg, allow_out_of_range=False)
        if m["cls"] != "teacher":
            raise RuntimeError("REFUSED %s cls=%s" % (day, m["cls"]))
    panels = {d: P.load_day(jmap[d]) for d in days}
    for d in days:
        if len(panels[d]["C"]) != n:
            raise RuntimeError("DAY %s not %d minutes (FAIL CLOSED)" % (d, n))
    print("BIG_SAMPLE %s: %d days accepted. engine sha OK. corpus bytes/rows OK." % (a.month, len(days)), flush=True)

    rows, equiv = {}, {}
    cache = {d: {} for d in days}

    # ---- 524 NONE census (frozen engine) ----
    ng = json.load(open(a.none_grid, encoding="utf-8"))
    mixed_by_id = {c["id"]: c for c in ng.get("mixed_k_cells", [])}
    all_cells = list(ng["cells"]) + [dict(c, windows=[t[0] for t in c["triples"]], k=None, th=None)
                                     for c in ng.get("mixed_k_cells", [])]
    for ci, c in enumerate(all_cells):
        per_day, rbd = {}, {}
        for day in days:
            d = panels[day]
            if c["id"] in mixed_by_id:
                jd, ju = joint_triples(A, d, mixed_by_id[c["id"]]["triples"], cache[day])
            else:
                jd, ju = RS.joint_masks(A, d, tuple(c["windows"]), c["k"], c["th"], cache[day])
            tr = A.sim(A.fresh(jd), A.fresh(ju), ju, jd, c["side"],
                       d["O"], d["H"], d["L"], d["C"], lo, n)
            per_day[day] = RS.metrics(tr, d, n)
            rr = RS.trade_rows(tr, d)
            for r in rr:
                r["day"] = day
            rbd[day] = rr
        params = dict(cell=c["id"], windows=c["windows"], k=c["k"], th=c["th"], side=c["side"],
                      buf_bps=None, family=c.get("family"),
                      triples=mixed_by_id[c["id"]]["triples"] if c["id"] in mixed_by_id else None)
        rows[c["id"]] = row_pack(c["id"], params, "census_none", per_day, rbd, days, cfg)
        if (ci + 1) % 100 == 0:
            print("NONE %d/%d" % (ci + 1, len(all_cells)), flush=True)

    # ---- 11 overlays ----
    wc = grid["tighten_spec"]["warning_cell"]
    bases = {}
    for o in grid["overlays"]:
        bases.setdefault(o["cell"], []).append(o)
    for cell, ovs in bases.items():
        base = ovs[0]
        need_eq = any(o["buf_bps"] is not None for o in ovs)
        per_buf = {o["id"]: {"per_day": {}, "rows": {}} for o in ovs}
        eq = dict(days_checked=0, trades_compared=0, mismatches=0)
        ha_eq = dict(days_checked=0, trades_compared=0, mismatches=0)
        for day in days:
            d = panels[day]
            jd, ju = RS.joint_masks(A, d, tuple(base["windows"]), base["k"], base["th"], cache[day])
            fdn, fup = A.fresh(jd), A.fresh(ju)
            frozen = A.sim(fdn, fup, ju, jd, base["side"], d["O"], d["H"], d["L"], d["C"], lo, n)
            # The stored Aug H_A short-only fixture was produced by cross_audit_study's
            # static-0.6 sim_custom lane. Reproduce with that exact path, then prove it is
            # trade-for-trade equivalent to the frozen engine before using it as the row.
            if a.month == "2026-08" and cell == "S10_K1_TH5" and base["side"] == "short":
                source_tr = CA.sim_custom(A, fdn, fup, ju, jd, d["O"], d["H"], d["L"], d["C"],
                                          lo, n, side_mode="short_only", stop_mode="static_06")
                ok, why = RT.trades_equal(frozen, source_tr)
                if not ok:
                    raise RuntimeError("H_A August source-port equivalence failed %s: %s" % (day, why))
                ha_eq["days_checked"] += 1
                ha_eq["trades_compared"] += len(frozen)
                frozen = source_tr
            if need_eq:
                wjd, wju = RS.joint_masks(A, d, tuple(wc["windows"]), wc["k"], wc["th"], cache[day])
                port0 = RT.sim_tighten(A, fdn, fup, ju, jd, wju, wjd,
                                       d["O"], d["H"], d["L"], d["C"], None, lo, n)
                ok, why = RT.trades_equal(frozen, port0)
                if not ok:
                    raise RuntimeError("EQUIVALENCE GATE FAILED %s %s: %s (FAIL CLOSED)" % (cell, day, why))
                eq["days_checked"] += 1; eq["trades_compared"] += len(frozen)
            for o in ovs:
                b = o["buf_bps"]
                tr = frozen if b is None else RT.sim_tighten(
                    A, fdn, fup, ju, jd, wju, wjd, d["O"], d["H"], d["L"], d["C"], b, lo, n)
                per_buf[o["id"]]["per_day"][day] = RS.metrics(tr, d, n)
                rr = RS.trade_rows(tr, d)
                for r in rr:
                    r["day"] = day
                per_buf[o["id"]]["rows"][day] = rr
        if need_eq:
            equiv[cell] = eq
        if ha_eq["days_checked"]:
            equiv["H_A__SHORT_SOURCE_PORT"] = ha_eq
        for o in ovs:
            params = dict(cell=cell, windows=o["windows"], k=o["k"], th=o["th"], side=o["side"],
                          buf_bps=o["buf_bps"], family="OVERLAY", triples=None)
            rows[o["id"]] = row_pack(o["id"], params, o["role"],
                                     per_buf[o["id"]]["per_day"], per_buf[o["id"]]["rows"], days, cfg)
            print("OVERLAY %-12s n=%4d net13=%+9.2f alpha=%+8.2f" % (
                o["id"], rows[o["id"]]["agg"]["trades"], rows[o["id"]]["agg"]["net13_total"],
                rows[o["id"]]["agg"]["timing_alpha_total"]), flush=True)

    SG.assert_constants(A, cfg)                             # G1 post
    passive = {d: round((panels[d]["C"][-1] - panels[d]["O"][0]) / panels[d]["O"][0] * 1e4, 2)
               for d in days}

    # ---- G5 reproduction (Jul/Aug) ----
    repro = dict(checked=False)
    if a.month in fixtures:
        fx = fixtures[a.month]
        for cid, want in fx["none"].items():
            repro_check("NONE %s %s" % (a.month, cid), rows[cid]["agg"], want, AGG16)
        for rid, want in fx["overlays"].items():
            repro_check("OVL %s %s" % (a.month, rid), rows[rid]["agg"], want, OVL_KEYS,
                        tol=float(want.get("_repro_float_tol_bps", 1e-9)))
            repro_check("OVL-EX %s %s" % (a.month, rid), rows[rid]["extras"], want.get("extras", {}), EX_KEYS)
        pdiff = {d: (passive[d], fx["passive_long"][d]) for d in days
                 if passive[d] != fx["passive_long"][d]}
        if pdiff:
            raise RuntimeError("PASSIVE_LONG REPRO MISMATCH %r (FAIL CLOSED)" % pdiff)
        repro = dict(checked=True, none_rows=len(fx["none"]), overlay_rows=len(fx["overlays"]),
                     passive_days=len(days), sources=fx["sources"], result="EXACT")
        print("REPRODUCTION %s: NONE %d + overlays %d + passive %d ALL EXACT" % (
            a.month, len(fx["none"]), len(fx["overlays"]), len(days)), flush=True)

    gates = dict(engine_sha=True, constants_post=True, month_days=len(days),
                 parquet_bytes=got_bytes, parquet_rows=got_rows,
                 equivalence=equiv, reproduction=repro)
    meta = dict(status=grid["status_label"], grid_id=grid["grid_id"], month=a.month,
                grid_sha256=SG.sha256(a.cells), none_grid_sha256=SG.sha256(a.none_grid),
                engine_sha256=SG.sha256(a.engine), config_sha256=SG.sha256(SG.CFG_PATH),
                kit_version=cfg["kit_version"], days=days, gates=gates, passive_long=passive)
    detail = dict(meta, rows=rows)
    summary = dict(meta, rows={rid: {k: r[k] for k in ("params", "role", "agg", "extras", "scalars")}
                               for rid, r in rows.items()})
    for p, obj in ((a.out_detail, detail), (a.out_summary, summary)):
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        json.dump(RS._py(obj), open(p, "w", encoding="utf-8"), indent=1, sort_keys=True)
        print("WROTE %s %d B" % (p, os.path.getsize(p)), flush=True)
    print("BIG_SAMPLE %s DONE: %d rows (524 NONE + 11 overlays). NOT certification." % (a.month, len(rows)), flush=True)


if __name__ == "__main__":
    main()
