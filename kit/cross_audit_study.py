# -*- coding: utf-8 -*-
"""cross_audit_study.py — DESCRIPTIVE cross-dataset census lane. SPENT Aug-2026 teacher ONLY
when run as __main__ (cloud). The shared core (run_census) is also imported by the local
Dec01-12 runner, which applies its own spent-window guards. NOTHING here certifies.

Universe (pre-declared in kit/cross_audit_cells.json):
  * base cells: 500-cube (25 window arms x K{1,2,3,5} x TH{2,3,5,7,10}pp, side=both)
    + R1 extras (th15 / w60 / short-only) + TH7.5 both/short  -> frozen A.sim
  * mixed_k_cells: AND of per-window masks with different K (2 arms) -> frozen A.sim
  * audit_axis: 7 cells x {static_10, atr60_25x} stops + {long_only, short_only, drift_240}
    modes -> sim_custom port of slow_rate_audit/run_hypotheses.py, HARD equivalence gate
    sim_custom(static_06, both) == A.sim(side=both) trade-for-trade EVERY day, else FAIL CLOSED
  * tighten: 3 cells x W10_K1(5pp) buffers {NONE,10b,15b,20b} -> RT.sim_tighten (proven port),
    NONE equivalence gate + focus anchor.
Anchors: already-spent Aug aggregates (focus16 / R1 / R2 NONE) embedded in the grid must be
reproduced EXACTLY (fail closed) — census re-computation is a reproduction gate, not a re-test.
Engine sha + constants gates before/after. 'certified' renamed 'exploratory_pass' everywhere.
"""
import os, json, argparse
import numpy as np
import seal_guard as SG
import panel as P
import run_study as RS
import refine_tighten_study as RT

AUG_PREFIX = "2026-08-"
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_GRID = os.path.join(HERE, "cross_audit_cells.json")
AGG_KEYS = ("trades", "gross_total", "net13_total", "net50_total", "timing_alpha_total",
            "worst_day_net13", "worst_day_net50", "stops_total", "days_net13_positive",
            "days_net50_positive", "ex_best_day_net13", "ex_best_trade_net13",
            "top_day_share_of_total_gross", "top_trade_share_of_total_gross",
            "cumulative_net13_max_drawdown_bps", "win_rate_net13")


def sim_custom(A, ent_dn, ent_up, exit_dn_on, exit_up_on, O, H, L, C, lo, n,
               side_mode="both", stop_mode="static_06", drift_lb=240, tr=None):
    """Verbatim semantics port of slow_rate_audit_20261217/run_hypotheses.py sim_custom.
    Adds sig/ep/xp keys and uses reason 'end' (engine convention) so RS.trade_rows and
    RT.trades_equal work. static_06/both MUST equal frozen A.sim (equivalence gate)."""
    if tr is None:
        tr = np.zeros(n)
        tr[0] = H[0] - L[0]
        for idx in range(1, n):
            tr[idx] = max(H[idx] - L[idx], abs(H[idx] - C[idx - 1]), abs(L[idx] - C[idx - 1]))
    trades = []
    i = lo
    while i < n - 1:
        side = 0
        if ent_dn[i] and side_mode != "long_only":
            side = -1
        elif ent_up[i] and side_mode != "short_only":
            side = 1
        if side == 0:
            i += 1; continue
        if side_mode == "drift_240":
            if i < drift_lb:
                i += 1; continue
            drift = C[i] - C[i - drift_lb]
            if (side == 1 and drift <= 0) or (side == -1 and drift >= 0):
                i += 1; continue
        ep = float(O[i + 1])
        if stop_mode == "static_06":
            stop_pct = A.STOP
        elif stop_mode == "static_10":
            stop_pct = 0.010
        elif stop_mode == "atr60_25x":
            w0 = max(0, i + 1 - 60)
            atr = float(np.mean(tr[w0:i + 1])) if i + 1 > w0 else float(tr[i])
            stop_pct = float(np.clip(2.5 * (atr / ep), 0.004, 0.012))
        else:
            raise ValueError(stop_mode)
        entry = i + 1
        stop_px = ep * (1.0 - stop_pct) if side == 1 else ep * (1.0 + stop_pct)
        exit_bar = n - 1; xp = float(C[n - 1]); reason = "end"
        j = entry
        while j < n:
            if side == 1 and L[j] <= stop_px:
                xp = float(min(O[j], stop_px)); exit_bar = j; reason = "stop"; break
            if side == -1 and H[j] >= stop_px:
                xp = float(max(O[j], stop_px)); exit_bar = j; reason = "stop"; break
            if j < n - 1 and ((side == 1 and exit_up_on[j]) or (side == -1 and exit_dn_on[j])):
                xp = float(O[j + 1]); exit_bar = j + 1; reason = "signal"; break
            j += 1
        gross = round(side * (xp - ep) / ep * 1e4, 3)
        trades.append(dict(sig=i, entry=entry, exit=exit_bar, side=side, gross=gross,
                           reason=reason, hold=exit_bar - entry, ep=float(ep), xp=float(xp),
                           stop_pct=stop_pct))
        i = exit_bar + 1
    return trades


def validate_grid(grid, cfg):
    cells = grid["cells"]; mixed = grid.get("mixed_k_cells", [])
    ids = [c["id"] for c in cells] + [c["id"] for c in mixed]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate cell ids in census grid")
    for c in cells:
        if c["side"] not in ("both", "short"):
            raise RuntimeError("cell %s: side=%r not supported (both|short)" % (c["id"], c["side"]))
        w = c["windows"]
        if not (isinstance(w, list) and w and w == sorted(w) and all(isinstance(x, int) and 2 <= x <= 240 for x in w)):
            raise RuntimeError("cell %s: bad windows %r" % (c["id"], w))
        if not (isinstance(c["k"], int) and 1 <= c["k"] <= 10):
            raise RuntimeError("cell %s: bad k" % c["id"])
        if not (0.0 < float(c["th"]) < 1.0):
            raise RuntimeError("cell %s: bad th" % c["id"])
    for c in mixed:
        if c["side"] != "both":
            raise RuntimeError("mixed-k cell %s: both only" % c["id"])
        for t in c["triples"]:
            if not (len(t) == 3 and 2 <= t[0] <= 240 and 1 <= t[1] <= 10 and 0.0 < t[2] < 1.0):
                raise RuntimeError("mixed-k cell %s: bad triple %r" % (c["id"], t))
    ax = grid["audit_axis"]; tg = grid["tighten"]
    base_ids = {c["id"] for c in cells}
    if not all(x in base_ids for x in ax["cells"] + tg["cells"]):
        raise RuntimeError("audit/tighten cells must exist in base grid")
    if tg["warning_cell"] != dict(windows=[10], k=1, th=0.05):
        raise RuntimeError("tighten warning_cell must be W10_K1 5pp")
    if tg["buffers_bps"] != [None, 10, 15, 20]:
        raise RuntimeError("tighten buffers must be [None,10,15,20] (pre-declared)")
    n_total = len(cells) + len(mixed) + len(ax["cells"]) * (len(ax["stop_modes"]) + len(ax["side_modes"])) + len(tg["cells"]) * len(tg["buffers_bps"])
    if n_total > grid["max_total_variants"]:
        raise RuntimeError("CENSUS SIZE %d > pre-declared cap %d" % (n_total, grid["max_total_variants"]))
    return n_total


def joint_triples(A, d, triples, cache):
    jd = ju = None
    for w, k, th in triples:
        md, mu = RS.joint_masks(A, d, (w,), k, th, cache)
        jd = md.copy() if jd is None else (jd & md)
        ju = mu.copy() if ju is None else (ju & mu)
    return jd, ju


def _agg(per_day, days, rows_by_day, cfg):
    agg = RS.aggregate(per_day, days, rows_by_day, cfg["rubric"])
    agg["rubric"]["exploratory_pass"] = agg["rubric"].pop("certified")
    return agg


def _collect(tr, d, day):
    rows = RS.trade_rows(tr, d)
    for r in rows:
        r["day"] = day
    return rows


def run_census(A, panels, days, cfg, grid, lo, n, aug_mode, log=print):
    """Dataset-agnostic core. Caller MUST enforce spent-window guards before calling.
    aug_mode=True additionally enforces the embedded Aug anchor reproduction gate."""
    cache = {d: {} for d in days}
    tr_cache = {}
    for day in days:
        d = panels[day]
        tr = np.zeros(n); tr[0] = d["H"][0] - d["L"][0]
        for idx in range(1, n):
            tr[idx] = max(d["H"][idx] - d["L"][idx], abs(d["H"][idx] - d["C"][idx - 1]),
                          abs(d["L"][idx] - d["C"][idx - 1]))
        tr_cache[day] = tr
    cells_out = {}
    all_cells = list(grid["cells"]) + [dict(c, windows=[t[0] for t in c["triples"]], k=None, th=None)
                                       for c in grid.get("mixed_k_cells", [])]
    mixed_by_id = {c["id"]: c for c in grid.get("mixed_k_cells", [])}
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
            rows_by_day[day] = _collect(tr, d, day)
        agg = _agg(per_day, days, rows_by_day, cfg)
        cells_out[c["id"]] = dict(id=c["id"], windows=c["windows"], k=c["k"], th=c["th"],
                                  side=c["side"], family=c.get("family"),
                                  triples=mixed_by_id[c["id"]]["triples"] if c["id"] in mixed_by_id else None,
                                  per_day=per_day, aggregate=agg)
        if (ci + 1) % 50 == 0:
            log("base %d/%d done" % (ci + 1, len(all_cells)))

    # ---- audit axis (sim_custom port) with hard equivalence gate ----
    ax = grid["audit_axis"]; axis_out = {}; eq_custom = {}
    ax_cells = {c["id"]: c for c in grid["cells"] if c["id"] in ax["cells"]}
    for cid in ax["cells"]:
        c = ax_cells[cid]; eq = dict(days_checked=0, trades_compared=0, mismatches=0)
        variants = [("STOP_" + sm, "both", sm) for sm in ax["stop_modes"]] + \
                   [("MODE_" + m, m, "static_06") for m in ax["side_modes"]]
        per_var = {v[0]: {"per_day": {}, "rows": {}} for v in variants}
        for day in days:
            d = panels[day]
            jd, ju = RS.joint_masks(A, d, tuple(c["windows"]), c["k"], c["th"], cache[day])
            fdn, fup = A.fresh(jd), A.fresh(ju)
            frozen = A.sim(fdn, fup, ju, jd, "both", d["O"], d["H"], d["L"], d["C"], lo, n)
            port0 = sim_custom(A, fdn, fup, ju, jd, d["O"], d["H"], d["L"], d["C"], lo, n,
                               side_mode="both", stop_mode="static_06", tr=tr_cache[day])
            ok, why = RT.trades_equal(frozen, port0)
            if not ok:
                raise RuntimeError("SIM_CUSTOM EQUIVALENCE GATE FAILED %s %s: %s (FAIL CLOSED)" % (cid, day, why))
            eq["days_checked"] += 1; eq["trades_compared"] += len(frozen)
            for vname, smode, stopm in variants:
                tr = sim_custom(A, fdn, fup, ju, jd, d["O"], d["H"], d["L"], d["C"], lo, n,
                                side_mode=smode, stop_mode=stopm, tr=tr_cache[day])
                per_var[vname]["per_day"][day] = RS.metrics(tr, d, n)
                per_var[vname]["rows"][day] = _collect(tr, d, day)
        eq_custom[cid] = eq
        for vname, smode, stopm in variants:
            vid = "%s__%s" % (cid, vname)
            agg = _agg(per_var[vname]["per_day"], days, per_var[vname]["rows"], cfg)
            axis_out[vid] = dict(id=vid, cell=cid, side_mode=smode, stop_mode=stopm,
                                 per_day=per_var[vname]["per_day"], aggregate=agg)
    log("audit axis done: %d variants, equivalence %d trades" % (len(axis_out), sum(e["trades_compared"] for e in eq_custom.values())))

    # ---- tighten axis (RT port) with NONE equivalence gate ----
    tg = grid["tighten"]; tg_out = {}; eq_tg = {}
    tg_cells = {c["id"]: c for c in grid["cells"] if c["id"] in tg["cells"]}
    wc = tg["warning_cell"]
    for cid in tg["cells"]:
        c = tg_cells[cid]; eq = dict(days_checked=0, trades_compared=0, mismatches=0)
        per_buf = {b: {"per_day": {}, "rows": {}} for b in tg["buffers_bps"]}
        for day in days:
            d = panels[day]
            jd, ju = RS.joint_masks(A, d, tuple(c["windows"]), c["k"], c["th"], cache[day])
            wjd, wju = RS.joint_masks(A, d, tuple(wc["windows"]), wc["k"], wc["th"], cache[day])
            fdn, fup = A.fresh(jd), A.fresh(ju)
            frozen = A.sim(fdn, fup, ju, jd, "both", d["O"], d["H"], d["L"], d["C"], lo, n)
            port0 = RT.sim_tighten(A, fdn, fup, ju, jd, wju, wjd, d["O"], d["H"], d["L"], d["C"], None, lo, n)
            ok, why = RT.trades_equal(frozen, port0)
            if not ok:
                raise RuntimeError("TIGHTEN EQUIVALENCE GATE FAILED %s %s: %s (FAIL CLOSED)" % (cid, day, why))
            eq["days_checked"] += 1; eq["trades_compared"] += len(frozen)
            for b in tg["buffers_bps"]:
                tr = frozen if b is None else RT.sim_tighten(
                    A, fdn, fup, ju, jd, wju, wjd, d["O"], d["H"], d["L"], d["C"], b, lo, n)
                per_buf[b]["per_day"][day] = RS.metrics(tr, d, n)
                per_buf[b]["rows"][day] = _collect(tr, d, day)
        eq_tg[cid] = eq
        for b in tg["buffers_bps"]:
            vid = "%s__%s" % (cid, "NONE" if b is None else "%db" % b)
            agg = _agg(per_buf[b]["per_day"], days, per_buf[b]["rows"], cfg)
            flat = [t for day in days for t in per_buf[b]["rows"][day]]
            tg_out[vid] = dict(id=vid, cell=cid, buf_bps=b, per_day=per_buf[b]["per_day"],
                               aggregate=agg, extras=RT.extras(flat, per_buf[b]["per_day"], days))
    log("tighten done: %d variants" % len(tg_out))

    # ---- anchor reproduction gate (Aug only) ----
    anchor_check = {}
    if aug_mode:
        for cid, a in grid["anchors"].items():
            agg = cells_out[cid]["aggregate"] if cid in cells_out else tg_out[cid + "__NONE"]["aggregate"]
            diffs = {k: (agg.get(k), v) for k, v in a["fields"].items() if agg.get(k) != v}
            if diffs:
                raise RuntimeError("ANCHOR MISMATCH %s: %r (corpus/engine drift? FAIL CLOSED)" % (cid, diffs))
            anchor_check[cid] = dict(matched=True, fields_checked=sorted(a["fields"]), source=a["source"])
        log("anchors matched: %d/%d" % (len(anchor_check), len(grid["anchors"])))

    return dict(cells=cells_out, audit_axis=axis_out, tighten=tg_out,
                equivalence=dict(sim_custom=eq_custom, tighten=eq_tg),
                anchor_check=anchor_check,
                passive_long={d: round((panels[d]["C"][-1] - panels[d]["O"][0]) / panels[d]["O"][0] * 1e4, 2) for d in days})


def compact(results, grid, days, engine_sha, status):
    def row(v, extra=None):
        a = v["aggregate"]
        r = {k: a.get(k) for k in AGG_KEYS}
        r["rubric_passed"] = a["rubric"]["passed"]
        if extra:
            r.update(extra)
        return r
    out = dict(status=status, grid_id=grid["grid_id"], grid_sha256=None,
               engine_sha256=engine_sha, days=days,
               cells={cid: row(v, dict(windows=v["windows"], k=v["k"], th=v["th"], side=v["side"],
                                       family=v.get("family"), triples=v.get("triples")))
                      for cid, v in results["cells"].items()},
               audit_axis={vid: row(v, dict(cell=v["cell"], side_mode=v["side_mode"], stop_mode=v["stop_mode"]))
                           for vid, v in results["audit_axis"].items()},
               tighten={vid: row(v, dict(cell=v["cell"], buf_bps=v["buf_bps"],
                                         hard_stops=v["extras"]["hard_stops"], rm_stops=v["extras"]["rm_stops"],
                                         worst_day_gross=v["extras"]["worst_day_gross"]))
                        for vid, v in results["tighten"].items()},
               equivalence=results["equivalence"], anchor_check=results["anchor_check"],
               passive_long=results["passive_long"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--cells", default=DEFAULT_GRID)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--days", default=None)
    a = ap.parse_args()

    cfg = SG.load_config()
    A = SG.load_engine(a.engine, cfg)
    n = cfg["frozen"]["N"]; lo = cfg["frozen"]["LO"]
    days_map = RS.discover(a.corpus, a.manifest)
    if a.days:
        keep = set(a.days.split(",")); days_map = {k: v for k, v in days_map.items() if k in keep}
    if not days_map:
        raise RuntimeError("no day folders found")
    for day in days_map:
        if not day.startswith(AUG_PREFIX):
            raise RuntimeError("CENSUS LANE REFUSES %s: Aug-2026 spent teacher days ONLY "
                               "(forward/sealed-tail/other months unreachable here)" % day)
        m = SG.assert_day(day, None, cfg, allow_out_of_range=False)
        if m["cls"] != "teacher":
            raise RuntimeError("CENSUS LANE REFUSES %s: class=%s" % (day, m["cls"]))
    grid = json.load(open(a.cells, encoding="utf-8"))
    n_total = validate_grid(grid, cfg)
    days = list(days_map)
    panels = {d: P.load_day(f) for d, f in days_map.items()}
    print("CENSUS DAYS ACCEPTED: %d (Aug-only teacher, spent). grid=%s variants=%d. engine sha OK."
          % (len(days), grid["grid_id"], n_total), flush=True)

    results = run_census(A, panels, days, cfg, grid, lo, n, aug_mode=True)
    SG.assert_constants(A, cfg)

    status = "DESCRIPTIVE_CENSUS_SPENT_AUG_NOT_EVIDENCE"
    labels = [
        "DESCRIPTIVE cross-dataset census on SPENT Aug-2026 - NOT evidence, NOT certification",
        "500+ variants on two spent windows: any BOTH-profitable cell is a HYPOTHESIS (multiple testing), never proof",
        "anchors: already-spent focus16/R1/R2 aggregates reproduced EXACTLY (reproduction gate, not re-test)",
        "sim_custom + tighten ports equivalence-gated trade-for-trade vs frozen engine every day",
        "forward/ prefix and sealed Sep-Nov tail unreachable; no orders, no API keys",
        "identity USDT->USD FX, BN4 panel, XRP-perp reference fills, zero slippage/funding; fees net13=2.6/net50=10.0 bps"]
    full = dict(status=status, labels=labels, grid_id=grid["grid_id"],
                grid_sha256=SG.sha256(a.cells), engine_sha256=SG.sha256(a.engine),
                config_sha256=SG.sha256(SG.CFG_PATH), kit_version=cfg["kit_version"],
                days=days, **results)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(RS._py(full), f, indent=1, sort_keys=True)
    summ = compact(results, grid, days, SG.sha256(a.engine), status)
    summ["grid_sha256"] = SG.sha256(a.cells)
    summ["labels"] = labels
    with open(a.summary, "w", encoding="utf-8") as f:
        json.dump(RS._py(summ), f, indent=1, sort_keys=True)
    print("WROTE %s (%d B) + summary %s (%d B) | NOTHING CERTIFIED"
          % (a.out, os.path.getsize(a.out), a.summary, os.path.getsize(a.summary)), flush=True)


if __name__ == "__main__":
    main()
