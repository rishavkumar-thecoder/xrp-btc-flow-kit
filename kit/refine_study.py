# -*- coding: utf-8 -*-
"""refine_study.py — EXPLORATORY refinement lane. SPENT Aug-2026 teacher days ONLY.

Hard guards (all raise, fail-closed):
  * engine sha256 + constants gate (same frozen engine as run_study, never edited)
  * every day must be 2026-08-* AND class 'teacher' (forward days, sealed tail,
    out-of-range all REFUSED; no marker logic exists in this lane at all)
  * grid must be pre-declared in kit/refine_cells.json, <= 40 cells, side in {both, short}
  * 'both' cells duplicating a frozen focus cell are REFUSED (additive exploration only)
Output status is EXPLORATORY_SPENT_AUG_NOT_EVIDENCE. The word 'certified' is renamed
to 'exploratory_pass' everywhere: nothing here can certify. Shortlist <= 3 candidates
per the pre-declared screen; they are HYPOTHESES for a future pre-registered one-shot.

Usage:
  python refine_study.py --engine /path/analyze_locked.py --manifest m.json --out refine.json [--trades]
"""
import os, json, argparse
import seal_guard as SG
import panel as P
import run_study as RS

MAX_CELLS = 40
AUG_PREFIX = "2026-08-"
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_GRID = os.path.join(HERE, "refine_cells.json")


def _split(rows, keyfn):
    out = {}
    for t in rows:
        s = out.setdefault(keyfn(t), dict(n=0, gross=0.0, stops=0, wins=0))
        s["n"] += 1; s["gross"] += t["gross"]
        s["stops"] += (t["reason"] == "stop"); s["wins"] += (t["gross"] > 0)
    for s in out.values():
        s["gross"] = round(s["gross"], 2)
        s["net13"] = round(s["gross"] - RS.FEE13 * s["n"], 2)
    return dict(sorted(out.items()))


def diagnostics(rows):
    def hour(t):
        h = int(t["entry_utc"][11:13]); return "%02d-%02d" % ((h // 6) * 6, (h // 6) * 6 + 6)

    def hold(t):
        m = t["hold"]
        return "a<=30" if m <= 30 else "b31-120" if m <= 120 else "c121-480" if m <= 480 else "d>480"
    return dict(side=_split(rows, lambda t: t["side"]), reason=_split(rows, lambda t: t["reason"]),
                entry_hour=_split(rows, hour), hold_bucket=_split(rows, hold))


def validate_grid(grid, cfg):
    cells = grid["cells"]
    if not (1 <= len(cells) <= MAX_CELLS):
        raise RuntimeError("GRID SIZE %d outside 1..%d (pre-declared cap)" % (len(cells), MAX_CELLS))
    ids = [c["id"] for c in cells]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate cell ids in grid")
    focus = {(tuple(c["windows"]), c["k"], c["th"]) for c in cfg["focus_cells"]}
    for c in cells:
        if c["side"] not in ("both", "short"):
            raise RuntimeError("cell %s: side=%r not supported by the frozen engine (both|short)" % (c["id"], c["side"]))
        w = c["windows"]
        if not (isinstance(w, list) and w and w == sorted(w) and all(isinstance(x, int) and 2 <= x <= 240 for x in w)):
            raise RuntimeError("cell %s: bad windows %r" % (c["id"], w))
        if not (isinstance(c["k"], int) and 1 <= c["k"] <= 10):
            raise RuntimeError("cell %s: bad k %r" % (c["id"], c["k"]))
        if not (0.0 < float(c["th"]) < 1.0):
            raise RuntimeError("cell %s: bad th %r" % (c["id"], c["th"]))
        if c["side"] == "both" and (tuple(w), c["k"], c["th"]) in focus:
            raise RuntimeError("cell %s duplicates a FROZEN focus cell - refinement must be additive" % c["id"])
    return cells


def screen_pass(agg, sc):
    return (agg["timing_alpha_total"] > sc["timing_alpha_total_gt"]
            and agg["ex_best_day_net13"] > sc["ex_best_day_net13_gt"]
            and agg["ex_best_trade_net13"] > sc["ex_best_trade_net13_gt"]
            and agg["worst_day_net13"] is not None and agg["worst_day_net13"] >= sc["worst_day_net13_gte"]
            and agg["trades"] >= sc["min_trades"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--cells", default=DEFAULT_GRID)
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", default=None, help="comma list subset (still Aug-only)")
    ap.add_argument("--trades", action="store_true")
    a = ap.parse_args()

    cfg = SG.load_config()
    A = SG.load_engine(a.engine, cfg)                  # hash gate + constants gate
    n = cfg["frozen"]["N"]; lo = cfg["frozen"]["LO"]
    days_map = RS.discover(a.corpus, a.manifest)
    if a.days:
        keep = set(a.days.split(","))
        days_map = {k: v for k, v in days_map.items() if k in keep}
    if not days_map:
        raise RuntimeError("no day folders found")
    day_meta = {}
    for day in days_map:
        if not day.startswith(AUG_PREFIX):
            raise RuntimeError("REFINE LANE REFUSES %s: Aug-2026 spent teacher days ONLY "
                               "(forward/sealed-tail/other months are unreachable here)" % day)
        m = SG.assert_day(day, None, cfg, allow_out_of_range=False)
        if m["cls"] != "teacher":
            raise RuntimeError("REFINE LANE REFUSES %s: class=%s" % (day, m["cls"]))
        day_meta[day] = m
    grid = json.load(open(a.cells, encoding="utf-8"))
    cells_def = validate_grid(grid, cfg)
    days = list(days_map)
    panels = {d: P.load_day(f) for d, f in days_map.items()}
    print("REFINE DAYS ACCEPTED: %d (Aug-only, teacher, spent). grid=%s cells=%d. engine sha OK."
          % (len(days), grid["grid_id"], len(cells_def)), flush=True)

    cells = {}
    for c in cells_def:
        per_day, all_tr, cache = {}, {}, {d: {} for d in days}
        for day in days:
            d = panels[day]
            jd, ju = RS.joint_masks(A, d, tuple(c["windows"]), c["k"], c["th"], cache[day])
            tr = A.sim(A.fresh(jd), A.fresh(ju), ju, jd, c["side"],
                       d["O"], d["H"], d["L"], d["C"], lo, n)
            per_day[day] = RS.metrics(tr, d, n)
            rows = RS.trade_rows(tr, d)
            for r in rows:
                r["day"] = day
            all_tr[day] = rows
        agg = RS.aggregate(per_day, days, all_tr, cfg["rubric"])
        agg["rubric"]["exploratory_pass"] = agg["rubric"].pop("certified")
        flat = [t for day in days for t in all_tr[day]]
        cells[c["id"]] = dict(id=c["id"], windows=c["windows"], k=c["k"], th=c["th"],
                              side=c["side"], family=c.get("family"),
                              per_day=per_day, aggregate=agg, diagnostics=diagnostics(flat),
                              **({"trades": all_tr} if a.trades else {}))
        print("%-22s side=%-5s n=%4d net13=%+10.2f alpha=%+10.2f stops=%3d screen=%s" % (
            c["id"], c["side"], agg["trades"], agg["net13_total"], agg["timing_alpha_total"],
            agg["stops_total"], "PASS" if screen_pass(agg, grid["shortlist_screen"]) else "-"), flush=True)

    SG.assert_constants(A, cfg)                        # engine untouched after compute
    sc = grid["shortlist_screen"]
    passed = [cid for cid, v in cells.items() if screen_pass(v["aggregate"], sc)]
    shortlist = sorted(passed, key=lambda cid: cells[cid]["aggregate"]["timing_alpha_total"],
                       reverse=True)[:sc["max_candidates"]]
    out = dict(
        status="EXPLORATORY_SPENT_AUG_NOT_EVIDENCE",
        labels=[
            "EXPLORATORY refinement on SPENT Aug-2026 teacher days - NOT evidence, NOT certification",
            "grid pre-declared in refine_cells.json (sha recorded); %d cells tried on one month: "
            "any winner is a HYPOTHESIS (multiple testing), not a finding" % len(cells_def),
            "shortlisted cells are candidates for a FUTURE pre-registered one-shot on UNSPENT data only",
            "forward/ prefix and sealed Sep-Nov tail are unreachable from this lane",
            "frozen focus-cell duplicates refused; engine sha + constants gates passed",
            "identity USDT->USD FX, Binance-only 4-feed panel, XRP-perp reference fills, zero slippage/funding",
            "fees net13=2.6 / net50=10.0 bps round-trip; no orders placed, no API keys"],
        grid_id=grid["grid_id"], grid_sha256=SG.sha256(a.cells),
        engine_sha256=SG.sha256(a.engine), config_sha256=SG.sha256(SG.CFG_PATH),
        kit_version=cfg["kit_version"], days=days, day_meta=day_meta, cells=cells,
        shortlist_screen=sc, shortlist_exploratory=shortlist,
        screen_passed_all=sorted(passed),
        passive_long={d: round((panels[d]["C"][-1] - panels[d]["O"][0]) / panels[d]["O"][0] * 1e4, 2) for d in days},
        rubric=cfg["rubric"])
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(RS._py(out), f, indent=1, sort_keys=True)
    print("WROTE %s | shortlist_exploratory=%s (NOT certified, NOT evidence)" % (a.out, shortlist or "EMPTY"), flush=True)


if __name__ == "__main__":
    main()
