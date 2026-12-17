# -*- coding: utf-8 -*-
"""july_none_study.py — Descriptive July-2026 census, NONE-only (frozen static 0.6% stop).

Runs all 524 base/grid + mixed-k cells from kit/cross_audit_cells.json with ZERO
risk tightening, ZERO BE/PT/TR, and ZERO stop/mode overrides. July-2026 only;
refuses any non-July day or sealed tail.
"""
import os, json, argparse, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seal_guard as SG
import panel as P
import run_study as RS

JULY_PREFIX = "2026-07-"
AGG_KEYS = ("trades", "gross_total", "net13_total", "net50_total", "timing_alpha_total",
            "worst_day_net13", "worst_day_net50", "stops_total", "days_net13_positive",
            "days_net50_positive", "ex_best_day_net13", "ex_best_trade_net13",
            "top_day_share_of_total_gross", "top_trade_share_of_total_gross",
            "cumulative_net13_max_drawdown_bps", "win_rate_net13")


def joint_triples(A, d, triples, cache):
    jd = ju = None
    for w, k, th in triples:
        md, mu = RS.joint_masks(A, d, (w,), k, th, cache)
        jd = md.copy() if jd is None else (jd & md)
        ju = mu.copy() if ju is None else (ju & mu)
    return jd, ju


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--summary", required=True)
    a = ap.parse_args()

    cfg = SG.load_config()
    A, eng_sha = RS.load_engine(a.engine, cfg)
    lo, n = 10, 1440
    man = json.load(open(a.manifest, encoding="utf-8"))
    days = sorted(man.keys())
    if not days or not all(d.startswith(JULY_PREFIX) for d in days):
        raise RuntimeError("REFUSED: expected July-2026 days only, got %r" % (days[:5],))
    for day in days:
        cls, _ = SG.day_class(day, cfg)
        if cls == "sealed_tail":
            raise RuntimeError("REFUSED: sealed tail day %s" % day)

    panels = {day: P.load_day(man[day], cfg) for day in days}
    grid = json.load(open(a.cells, encoding="utf-8"))
    all_cells = list(grid["cells"]) + [
        dict(c, windows=[t[0] for t in c["triples"]], k=None, th=None)
        for c in grid.get("mixed_k_cells", [])
    ]
    mixed_by_id = {c["id"]: c for c in grid.get("mixed_k_cells", [])}
    cache = {d: {} for d in days}

    cells_out = {}
    for ci, c in enumerate(all_cells):
        per_day, rows_by_day = {}, {}
        for day in days:
            d = panels[day]
            if c["id"] in mixed_by_id:
                jd, ju = joint_triples(A, d, mixed_by_id[c["id"]]["triples"], cache[day])
            else:
                jd, ju = RS.joint_masks(A, d, tuple(c["windows"]), c["k"], c["th"], cache[day])
            tr = A.sim(A.fresh(jd), A.fresh(ju), ju, jd, c["side"],
                       d["O"], d["H"], d["L"], d["C"], lo, n)
            per_day[day] = RS.metrics(tr, d, n)
            rows = RS.trade_rows(tr, d)
            for r in rows:
                r["day"] = day
            rows_by_day[day] = rows
        agg = RS.aggregate(per_day, days, rows_by_day, cfg["rubric"])
        agg["rubric"]["exploratory_pass"] = agg["rubric"].pop("certified")
        row = {k: agg.get(k) for k in AGG_KEYS}
        row["rubric_passed"] = agg["rubric"]["passed"]
        row.update(windows=c["windows"], k=c["k"], th=c["th"], side=c["side"],
                   family=c.get("family"),
                   triples=mixed_by_id[c["id"]]["triples"] if c["id"] in mixed_by_id else None)
        cells_out[c["id"]] = row
        if (ci + 1) % 100 == 0:
            print("july NONE %d/%d done" % (ci + 1, len(all_cells)), flush=True)

    passive_long = {
        d: round((panels[d]["C"][-1] - panels[d]["O"][0]) / panels[d]["O"][0] * 1e4, 2)
        for d in days
    }
    out = dict(
        status="DESCRIPTIVE_CENSUS_JULY_NONE_ONLY",
        grid_id="JULY_NONE_524",
        engine_sha256=eng_sha,
        days=days,
        cell_count=len(cells_out),
        cells=cells_out,
        passive_long=passive_long,
    )
    os.makedirs(os.path.dirname(os.path.abspath(a.summary)), exist_ok=True)
    json.dump(out, open(a.summary, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("WROTE %s | %d cells | %d days | passive_long=%.2f" % (
        a.summary, len(cells_out), len(days), sum(passive_long.values())))


if __name__ == "__main__":
    main()
