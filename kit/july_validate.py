# -*- coding: utf-8 -*-
"""july_validate.py — ONE-SHOT July-2026 validation/verification lane.

Runs the sealed JULY_VALIDATION_R1 grid (kit/july_validate_cells.json) on July-2026
teacher days ONLY. July NONE census (#50142518687) already spent July for NONE
configs; only H_A short, C2@20b, C3@10b are NEW to July. Nothing here certifies.

Fail-closed gates:
  G1 engine sha256 + frozen constants (before AND after compute)
  G2 July manifest = exactly the 31 sealed July days, teacher class, unspent-in-config
  G3 July corpus: parquet bytes+rows == collect_report; per-day passive_long ==
     census passive_long anchor (cross-run corpus integrity, market descriptor)
  G4 Aug spent anchors: 4 cells NONE on Aug reproduce 7-key aggregates EXACTLY
  G5 tighten port(buf=None) == frozen A.sim trade-for-trade on every July day
  G6 grid validation (caps, sides, warning cell, focus-replay rule, anchors)

Usage:
  python july_validate.py --engine engine/analyze_locked.py \
    --july-manifest mj.json --aug-manifest ma.json \
    --july-parquet data_hf_july/parquet_july/flow_2026-07.parquet \
    --cells kit/july_validate_cells.json --out data/results/july_validation_results.json
"""
import os, json, argparse
import seal_guard as SG
import panel as P
import run_study as RS
import refine_study as RF
import refine_tighten_study as RT

JULY_PREFIX = "2026-07-"
AUG_PREFIX = "2026-08-"
ANCHOR_KEYS = RT.ANCHOR_KEYS
MAX_ROWS = 12
ROLES = ("baseline_reference", "challenger_fee", "challenger_zero_fee",
         "descriptive_budget_ineligible")


def validate_grid(grid, cfg):
    cells = grid["cells"]
    if not (1 <= len(cells) <= 8):
        raise RuntimeError("GRID SIZE %d outside 1..8 (sealed cap)" % len(cells))
    ids = [c["id"] for c in cells]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate cell ids")
    nrows = sum(len(c["buffers_bps"]) for c in cells)
    if not (1 <= nrows <= MAX_ROWS):
        raise RuntimeError("ROW COUNT %d outside 1..%d (sealed cap)" % (nrows, MAX_ROWS))
    focus = {(tuple(c["windows"]), c["k"], c["th"]) for c in cfg["focus_cells"]}
    for c in cells:
        if c["role"] not in ROLES:
            raise RuntimeError("cell %s: bad role %r" % (c["id"], c["role"]))
        if c["side"] not in ("both", "short"):
            raise RuntimeError("cell %s: side %r not supported (both|short)" % (c["id"], c["side"]))
        w = c["windows"]
        if not (isinstance(w, list) and w and w == sorted(w)
                and all(isinstance(x, int) and 2 <= x <= 240 for x in w)):
            raise RuntimeError("cell %s: bad windows %r" % (c["id"], w))
        if not (isinstance(c["k"], int) and 1 <= c["k"] <= 10):
            raise RuntimeError("cell %s: bad k" % c["id"])
        if not (0.0 < float(c["th"]) < 1.0):
            raise RuntimeError("cell %s: bad th" % c["id"])
        bufs = c["buffers_bps"]
        if not (isinstance(bufs, list) and bufs and None in bufs):
            raise RuntimeError("cell %s: buffers must include None (equivalence gate)" % c["id"])
        if len(set(map(str, bufs))) != len(bufs):
            raise RuntimeError("cell %s: duplicate buffers" % c["id"])
        for b in bufs:
            if b is not None and not (isinstance(b, int) and 1 <= b <= 100):
                raise RuntimeError("cell %s: bad buffer %r" % (c["id"], b))
        if c["side"] == "short" and any(b is not None for b in bufs):
            raise RuntimeError("cell %s: short-side tightening is untested code - refused" % c["id"])
        if c["side"] == "both" and (tuple(w), c["k"], c["th"]) in focus and not c.get("focus_replay"):
            raise RuntimeError("cell %s duplicates a FROZEN focus cell without focus_replay" % c["id"])
    wc = grid["tighten_spec"]["warning_cell"]
    if not (wc["windows"] == [10] and wc["k"] == 1 and abs(wc["th"] - 0.05) < 1e-12):
        raise RuntimeError("warning_cell must be W10_K1 5pp")
    acs = grid["aug_anchor_cells"]
    if len(acs) < 3:
        raise RuntimeError("need >=3 Aug spent anchors")
    for a in acs:
        if not all(k in a["anchor"] for k in ANCHOR_KEYS):
            raise RuntimeError("anchor %s missing keys" % a["id"])
    gate = grid["july_corpus_gate"]
    pl = gate["passive_long_anchor"]
    if not (gate["days"] == 31 and len(pl) == 31 and all(d.startswith(JULY_PREFIX) for d in pl)):
        raise RuntimeError("july_corpus_gate passive anchor must be 31 July days")
    sc = grid["primary_fee_screen"]
    for k in ("min_trades", "net13_total_gt", "timing_alpha_total_gt", "ex_best_day_net13_gt",
              "ex_best_trade_net13_gt", "worst_day_net13_gte", "top_trade_share_of_total_gross_lte"):
        if k not in sc:
            raise RuntimeError("primary_fee_screen missing %s" % k)
    return cells


def fee_screen(agg, sc):
    return bool(
        agg["trades"] >= sc["min_trades"]
        and agg["net13_total"] > sc["net13_total_gt"]
        and agg["timing_alpha_total"] > sc["timing_alpha_total_gt"]
        and agg["ex_best_day_net13"] > sc["ex_best_day_net13_gt"]
        and agg["ex_best_trade_net13"] > sc["ex_best_trade_net13_gt"]
        and agg["worst_day_net13"] is not None
        and agg["worst_day_net13"] >= sc["worst_day_net13_gte"]
        and agg["top_trade_share_of_total_gross"] is not None
        and agg["top_trade_share_of_total_gross"] <= sc["top_trade_share_of_total_gross_lte"])


def zero_fee_ladder(agg, per_day, rows_by_day, days, ladder):
    n = agg["trades"]
    g = agg["gross_total"]
    alpha0 = round(agg["timing_alpha_total"] + 2.6 * n, 2)
    bd = agg["best_day"]
    n_bd = per_day[bd]["n"] if bd else 0
    exbd_g = round(g - (per_day[bd]["gross"] if bd else 0.0), 2)
    flat = [t for d in days for t in rows_by_day[d]]
    bt = max(flat, key=lambda t: t["gross"]) if flat else None
    exbt_g = round(g - (bt["gross"] if bt else 0.0), 2)
    out = dict(alpha0=alpha0, ex_best_day_gross=exbd_g, ex_best_trade_gross=exbt_g, ladder={})
    for c in ladder:
        out["ladder"][str(c)] = dict(
            net=round(g - c * n, 2),
            ex_best_day=round(exbd_g - c * (n - n_bd), 2),
            ex_best_trade=round(exbt_g - c * (n - (1 if bt else 0)), 2))
    l2 = out["ladder"].get("2")
    out["pass"] = bool(l2 and alpha0 > 0 and l2["net"] > 0
                       and l2["ex_best_day"] > 0 and l2["ex_best_trade"] > 0)
    return out


def run_cell(A, c, panels, days, lo, n, cfg, wc, equiv_out):
    cache = {d: {} for d in days}
    per_buf = {b: {"per_day": {}, "rows": {}} for b in c["buffers_bps"]}
    eq = dict(days_checked=0, trades_compared=0, mismatches=0)
    need_eq = any(b is not None for b in c["buffers_bps"])
    for day in days:
        d = panels[day]
        jd, ju = RS.joint_masks(A, d, tuple(c["windows"]), c["k"], c["th"], cache[day])
        fdn, fup = A.fresh(jd), A.fresh(ju)
        frozen = A.sim(fdn, fup, ju, jd, c["side"], d["O"], d["H"], d["L"], d["C"], lo, n)
        if need_eq:
            wjd, wju = RS.joint_masks(A, d, tuple(wc["windows"]), wc["k"], wc["th"], cache[day])
            port0 = RT.sim_tighten(A, fdn, fup, ju, jd, wju, wjd,
                                   d["O"], d["H"], d["L"], d["C"], None, lo, n)
            ok, why = RT.trades_equal(frozen, port0)
            if not ok:
                raise RuntimeError("EQUIVALENCE GATE FAILED %s %s: %s (FAIL CLOSED)" % (c["id"], day, why))
            eq["days_checked"] += 1
            eq["trades_compared"] += len(frozen)
        for b in c["buffers_bps"]:
            if b is None:
                tr = frozen
            else:
                tr = RT.sim_tighten(A, fdn, fup, ju, jd, wju, wjd,
                                    d["O"], d["H"], d["L"], d["C"], b, lo, n)
            per_buf[b]["per_day"][day] = RS.metrics(tr, d, n)
            rows = RS.trade_rows(tr, d)
            for r in rows:
                r["day"] = day
            per_buf[b]["rows"][day] = rows
    if need_eq:
        equiv_out[c["id"]] = eq
    return per_buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--july-manifest", required=True)
    ap.add_argument("--aug-manifest", required=True)
    ap.add_argument("--july-parquet", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trades", action="store_true")
    a = ap.parse_args()

    cfg = SG.load_config()
    A = SG.load_engine(a.engine, cfg)                     # G1
    n = cfg["frozen"]["N"]
    lo = cfg["frozen"]["LO"]
    grid = json.load(open(a.cells, encoding="utf-8"))
    cells = validate_grid(grid, cfg)                      # G6
    gate = grid["july_corpus_gate"]

    # G3a: parquet bytes + rows
    got_bytes = os.path.getsize(a.july_parquet)
    if got_bytes != gate["bytes"]:
        raise RuntimeError("JULY PARQUET BYTES %d != %d (corpus drift? FAIL CLOSED)" % (got_bytes, gate["bytes"]))
    import pyarrow.parquet as pq
    got_rows = pq.ParquetFile(a.july_parquet).metadata.num_rows
    if got_rows != gate["rows"]:
        raise RuntimeError("JULY PARQUET ROWS %d != %d (FAIL CLOSED)" % (got_rows, gate["rows"]))

    # G2: July days
    jmap = RS.discover(None, a.july_manifest)
    want_days = sorted(gate["passive_long_anchor"].keys())
    if sorted(jmap.keys()) != want_days:
        raise RuntimeError("JULY MANIFEST != sealed 31 days (got %d)" % len(jmap))
    day_meta = {}
    for day in jmap:
        if not day.startswith(JULY_PREFIX):
            raise RuntimeError("JULY LANE REFUSES %s" % day)
        m = SG.assert_day(day, None, cfg, allow_out_of_range=False)
        if m["cls"] != "teacher" or m["spent"]:
            raise RuntimeError("JULY LANE REFUSES %s cls=%s spent=%s" % (day, m["cls"], m["spent"]))
        day_meta[day] = m
    days = list(jmap)
    panels = {d: P.load_day(f) for d, f in jmap.items()}
    for d in days:
        if len(panels[d]["C"]) != n:
            raise RuntimeError("JULY DAY %s not %d minutes (FAIL CLOSED)" % (d, n))

    # G3b: passive_long cross-run corpus anchor
    passive = {d: round((panels[d]["C"][-1] - panels[d]["O"][0]) / panels[d]["O"][0] * 1e4, 2)
               for d in days}
    diffs = {d: (passive[d], gate["passive_long_anchor"][d]) for d in days
             if passive[d] != gate["passive_long_anchor"][d]}
    if diffs:
        raise RuntimeError("PASSIVE_LONG CORPUS ANCHOR MISMATCH: %r (FAIL CLOSED)" % diffs)

    # G4: Aug spent anchors (engine/corpus drift gate)
    amap = RS.discover(None, a.aug_manifest)
    for day in amap:
        if not day.startswith(AUG_PREFIX):
            raise RuntimeError("AUG ANCHOR LANE REFUSES %s" % day)
        SG.assert_day(day, None, cfg, allow_out_of_range=False)
    aug_days = list(amap)
    aug_panels = {d: P.load_day(f) for d, f in amap.items()}
    anchors_out = {}
    for ac in grid["aug_anchor_cells"]:
        per_day, rows_by_day = {}, {}
        cache = {d: {} for d in aug_days}
        for day in aug_days:
            d = aug_panels[day]
            jd, ju = RS.joint_masks(A, d, tuple(ac["windows"]), ac["k"], ac["th"], cache[day])
            tr = A.sim(A.fresh(jd), A.fresh(ju), ju, jd, ac["side"],
                       d["O"], d["H"], d["L"], d["C"], lo, n)
            per_day[day] = RS.metrics(tr, d, n)
            rows_by_day[day] = RS.trade_rows(tr, d)
        agg = RS.aggregate(per_day, aug_days, rows_by_day, cfg["rubric"])
        bad = {k: (agg[k], ac["anchor"][k]) for k in ANCHOR_KEYS if agg[k] != ac["anchor"][k]}
        if bad:
            raise RuntimeError("AUG ANCHOR MISMATCH %s: %r (engine/corpus drift? FAIL CLOSED)" % (ac["id"], bad))
        anchors_out[ac["id"]] = dict(matched=True, fields=len(ANCHOR_KEYS), source=ac["source"])
        print("AUG ANCHOR OK %-20s n=%d net13=%+.2f" % (ac["id"], agg["trades"], agg["net13_total"]), flush=True)

    print("JULY VALIDATION: %d days accepted, %d cells, %d rows. Gates G1-G4,G6 pass. engine sha OK."
          % (len(days), len(cells), sum(len(c["buffers_bps"]) for c in cells)), flush=True)

    wc = grid["tighten_spec"]["warning_cell"]
    equiv, rows_out = {}, {}
    sc = grid["primary_fee_screen"]
    sens = dict(sc)
    sens["worst_day_net13_gte"] = grid["sensitivity_screen"]["worst_day_net13_gte"]
    for c in cells:
        per_buf = run_cell(A, c, panels, days, lo, n, cfg, wc, equiv)
        for b in c["buffers_bps"]:
            rid = "%s__%s" % (c["id"], "NONE" if b is None else "%db" % b)
            pd_ = per_buf[b]["per_day"]
            rbd = per_buf[b]["rows"]
            agg = RS.aggregate(pd_, days, rbd, cfg["rubric"])
            agg["rubric"]["exploratory_pass"] = agg["rubric"].pop("certified")
            flat = [t for d in days for t in rbd[d]]
            row = dict(id=rid, cell=c["id"], role=c["role"], label=c["label"],
                       windows=c["windows"], k=c["k"], th=c["th"], side=c["side"], buf_bps=b,
                       aggregate=agg, extras=RT.extras(flat, pd_, days),
                       diagnostics=RF.diagnostics(flat),
                       fee_screen_pass=fee_screen(agg, sc),
                       sensitivity_190_pass=fee_screen(agg, sens),
                       per_day=pd_)
            if c.get("zero_fee_ladder"):
                row["zero_fee"] = zero_fee_ladder(agg, pd_, rbd, days, grid["zero_fee_screen"]["ladder_bps"])
            if a.trades:
                row["trades"] = rbd
            rows_out[rid] = row
            print("%-16s n=%4d g=%+9.2f n13=%+9.2f a=%+8.2f worst=%+8.2f exBD=%+9.2f exBT=%+9.2f top1=%s fee=%s zf=%s"
                  % (rid, agg["trades"], agg["gross_total"], agg["net13_total"],
                     agg["timing_alpha_total"], agg["worst_day_net13"], agg["ex_best_day_net13"],
                     agg["ex_best_trade_net13"], agg["top_trade_share_of_total_gross"],
                     "PASS" if row["fee_screen_pass"] else "-",
                     ("PASS" if row["zero_fee"]["pass"] else "-") if "zero_fee" in row else "n/a"), flush=True)

    SG.assert_constants(A, cfg)                           # G1 post
    rules = grid["shortlist_rules"]
    elig = [r for r in rows_out.values() if r["role"] in rules["eligible_roles"]]
    fee_pass = sorted([r["id"] for r in elig if r["fee_screen_pass"]],
                      key=lambda rid: rows_out[rid]["aggregate"]["timing_alpha_total"], reverse=True)
    zf_pass = sorted([r["id"] for r in elig if r.get("zero_fee", {}).get("pass")],
                     key=lambda rid: rows_out[rid]["aggregate"]["timing_alpha_total"], reverse=True)
    out = dict(
        status=grid["status_label"], grid_id=grid["grid_id"],
        grid_sha256=SG.sha256(a.cells), engine_sha256=SG.sha256(a.engine),
        config_sha256=SG.sha256(SG.CFG_PATH), kit_version=cfg["kit_version"],
        days=days, day_meta=day_meta,
        gates=dict(engine_sha=True, constants_post=True, july_days=31,
                   parquet_bytes=got_bytes, parquet_rows=got_rows,
                   passive_long_anchor="MATCH_31", aug_anchors=anchors_out, equivalence=equiv),
        rows=rows_out, primary_fee_screen=sc,
        sensitivity_screen=grid["sensitivity_screen"], zero_fee_screen=grid["zero_fee_screen"],
        shortlist_fee=fee_pass[:rules["max_candidates"]], shortlist_zero_fee=zf_pass[:rules["max_candidates"]],
        honesty=grid["honesty"], one_shot_rules=grid["one_shot_rules"], passive_long=passive)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(RS._py(out), f, indent=1, sort_keys=True)
    print("WROTE %s | shortlist_fee=%s shortlist_zero_fee=%s (NOT certification)"
          % (a.out, out["shortlist_fee"] or "EMPTY", out["shortlist_zero_fee"] or "EMPTY"), flush=True)


if __name__ == "__main__":
    main()
