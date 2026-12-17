# -*- coding: utf-8 -*-
"""refine_tighten_study.py — EXPLORATORY R2 exit-management lane. SPENT Aug-2026 teacher ONLY.

Tests the three Dec-mined challenger cells x W10_K1(5pp) warning stop-tightening buffers
{NONE, 10b, 15b, 20b} on the August teacher month. Port of the other workstream's
sim_tighten (studies/slow_rate_audit_20261217/compare_t101520_vs_d1020.py), with a HARD
equivalence gate: port(buf=None) must equal frozen A.sim(side='both') trade-for-trade on
every day, else the run FAILS CLOSED. NONE variants are reported from the FROZEN engine
itself; the port only produces the tightened variants. The frozen engine file is never
edited (sha + constants gates before and after compute).

Focus-cell replay: T10_15_20_K5_TH7 is a frozen focus cell already spent on Aug; its NONE
aggregate must reproduce the embedded focus_anchor EXACTLY (corpus integrity check).
Guards identical to refine_study: Aug-only, teacher-only, <=40 variants, side=both only,
focus duplicates refused unless focus_replay+anchor. 'certified' -> 'exploratory_pass'.
Output status EXPLORATORY_SPENT_AUG_NOT_EVIDENCE. Nothing here can certify.

Usage:
  python refine_tighten_study.py --engine /path/analyze_locked.py --manifest m.json --out r2.json [--trades]
"""
import os, json, argparse
import seal_guard as SG
import panel as P
import run_study as RS
import refine_study as RF

MAX_VARIANTS = 40
AUG_PREFIX = "2026-08-"
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_GRID = os.path.join(HERE, "refine_cells_r2.json")
ANCHOR_KEYS = ("trades", "gross_total", "net13_total", "net50_total",
               "timing_alpha_total", "worst_day_net13", "stops_total")
TRADE_KEYS = ("sig", "entry", "exit", "side", "gross", "reason", "hold", "ep", "xp")


def sim_tighten(A, ent_dn, ent_up, exit_dn_on, exit_up_on, warn_up, warn_dn,
                O, H, L, C, buf_bps, lo, n):
    """Faithful port of the Dec-17 comparison script. buf=None => frozen-engine behavior
    (reason 'end', ep/xp keys added for RS.trade_rows). Tightening: after stop/signal
    checks at bar j, ratchet stop toward C[j]*(1-/+buf) only in the favorable direction;
    effective from bar j+1. rm_stop iff stop moved from the initial hard level."""
    STOP = A.STOP
    trades = []
    i = lo
    while i < n - 1:
        side = -1 if ent_dn[i] else (1 if ent_up[i] else 0)
        if side == 0:
            i += 1
            continue
        entry = i + 1
        ep = float(O[entry])
        hard = ep * (1.0 - STOP) if side == 1 else ep * (1.0 + STOP)
        stop_px = hard
        exit_bar = n - 1
        xp = float(C[n - 1])
        reason = "end"
        j = entry
        while j < n:
            if side == 1 and L[j] <= stop_px:
                xp = float(min(O[j], stop_px)); exit_bar = j
                reason = "rm_stop" if stop_px > hard + 1e-12 else "stop"
                break
            if side == -1 and H[j] >= stop_px:
                xp = float(max(O[j], stop_px)); exit_bar = j
                reason = "rm_stop" if stop_px < hard - 1e-12 else "stop"
                break
            if j < n - 1 and ((side == 1 and exit_up_on[j]) or (side == -1 and exit_dn_on[j])):
                xp = float(O[j + 1]); exit_bar = j + 1; reason = "signal"
                break
            if buf_bps is not None:
                warn_against = (side == 1 and warn_dn[j]) or (side == -1 and warn_up[j])
                if warn_against:
                    b = buf_bps / 1e4
                    cand = C[j] * (1.0 - b) if side == 1 else C[j] * (1.0 + b)
                    if (side == 1 and cand > stop_px) or (side == -1 and cand < stop_px):
                        stop_px = float(cand)
            j += 1
        gross = round(side * (xp - ep) / ep * 1e4, 3)
        trades.append(dict(sig=i, entry=entry, exit=exit_bar, side=side, gross=gross,
                           reason=reason, hold=exit_bar - entry, ep=float(ep), xp=float(xp)))
        i = exit_bar + 1
    return trades


def trades_equal(x, y):
    if len(x) != len(y):
        return False, "trade count %d != %d" % (len(x), len(y))
    for i, (a, b) in enumerate(zip(x, y)):
        for k in TRADE_KEYS:
            if a[k] != b[k]:
                return False, "trade %d field %s: %r != %r" % (i, k, a[k], b[k])
    return True, None


def validate_grid(grid, cfg):
    cells = grid["cells"]
    spec = grid["tighten_spec"]
    bufs = spec["buffers_bps"]
    if not (isinstance(bufs, list) and bufs and None in bufs):
        raise RuntimeError("buffers must be a non-empty list including None (equivalence gate needs NONE)")
    for b in bufs:
        if b is not None and not (isinstance(b, int) and 1 <= b <= 100):
            raise RuntimeError("bad buffer %r (int 1..100 bps or None)" % b)
    if len(set(map(str, bufs))) != len(bufs):
        raise RuntimeError("duplicate buffers")
    nv = len(cells) * len(bufs)
    if not (1 <= nv <= MAX_VARIANTS):
        raise RuntimeError("GRID SIZE %d variants outside 1..%d (pre-declared cap)" % (nv, MAX_VARIANTS))
    ids = [c["id"] for c in cells]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate cell ids in grid")
    focus = {(tuple(c["windows"]), c["k"], c["th"]) for c in cfg["focus_cells"]}
    for c in cells:
        if c["side"] != "both":
            raise RuntimeError("cell %s: side=%r - this lane is both-only (short tightening untested)" % (c["id"], c["side"]))
        w = c["windows"]
        if not (isinstance(w, list) and w and w == sorted(w) and all(isinstance(x, int) and 2 <= x <= 240 for x in w)):
            raise RuntimeError("cell %s: bad windows %r" % (c["id"], w))
        if not (isinstance(c["k"], int) and 1 <= c["k"] <= 10):
            raise RuntimeError("cell %s: bad k %r" % (c["id"], c["k"]))
        if not (0.0 < float(c["th"]) < 1.0):
            raise RuntimeError("cell %s: bad th %r" % (c["id"], c["th"]))
        if (tuple(w), c["k"], c["th"]) in focus:
            if not (c.get("focus_replay") is True and isinstance(c.get("focus_anchor"), dict)
                    and all(k in c["focus_anchor"] for k in ANCHOR_KEYS)):
                raise RuntimeError("cell %s duplicates a FROZEN focus cell - allowed only as focus_replay with full anchor" % c["id"])
    wc = spec["warning_cell"]
    if not (wc["windows"] == [10] and wc["k"] == 1 and abs(wc["th"] - 0.05) < 1e-12):
        raise RuntimeError("warning_cell must be the pre-declared W10_K1 5pp (windows [10], k 1, th 0.05)")
    return cells


def extras(rows, per_day, days):
    g = [t["gross"] for t in rows]
    tot = sum(g)
    cum = peak = worst = 0.0
    for x in g:
        cum += x; peak = max(peak, cum); worst = max(worst, peak - cum)
    return dict(hard_stops=sum(1 for t in rows if t["reason"] == "stop"),
                rm_stops=sum(1 for t in rows if t["reason"] == "rm_stop"),
                long_gross=round(sum(t["gross"] for t in rows if t["side"] == "LONG"), 2),
                short_gross=round(sum(t["gross"] for t in rows if t["side"] == "SHORT"), 2),
                worst_day_gross=round(min(per_day[d]["gross"] for d in days), 2),
                trade_gross_cumdd=round(worst, 2),
                win_rate_gross=(round(sum(1 for x in g if x > 0) / len(g), 4) if g else None),
                top1_trade_gross_share=(round(max(g) / tot, 4) if g and tot > 0 else None))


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
            raise RuntimeError("R2 LANE REFUSES %s: Aug-2026 spent teacher days ONLY "
                               "(forward/sealed-tail/other months are unreachable here)" % day)
        m = SG.assert_day(day, None, cfg, allow_out_of_range=False)
        if m["cls"] != "teacher":
            raise RuntimeError("R2 LANE REFUSES %s: class=%s" % (day, m["cls"]))
        day_meta[day] = m
    grid = json.load(open(a.cells, encoding="utf-8"))
    cells_def = validate_grid(grid, cfg)
    spec = grid["tighten_spec"]; bufs = spec["buffers_bps"]
    wc = spec["warning_cell"]
    days = list(days_map)
    panels = {d: P.load_day(f) for d, f in days_map.items()}
    print("R2 DAYS ACCEPTED: %d (Aug-only, teacher, spent). grid=%s cells=%d bufs=%s -> %d variants. engine sha OK."
          % (len(days), grid["grid_id"], len(cells_def), bufs, len(cells_def) * len(bufs)), flush=True)

    variants, equiv, anchors = {}, {}, {}
    for c in cells_def:
        cache = {d: {} for d in days}
        per_buf = {b: {"per_day": {}, "rows": {}} for b in bufs}
        eq = dict(days_checked=0, trades_compared=0, mismatches=0)
        for day in days:
            d = panels[day]
            jd, ju = RS.joint_masks(A, d, tuple(c["windows"]), c["k"], c["th"], cache[day])
            wjd, wju = RS.joint_masks(A, d, tuple(wc["windows"]), wc["k"], wc["th"], cache[day])
            fdn, fup = A.fresh(jd), A.fresh(ju)
            frozen = A.sim(fdn, fup, ju, jd, "both", d["O"], d["H"], d["L"], d["C"], lo, n)
            port0 = sim_tighten(A, fdn, fup, ju, jd, wju, wjd, d["O"], d["H"], d["L"], d["C"], None, lo, n)
            ok, why = trades_equal(frozen, port0)
            if not ok:
                raise RuntimeError("EQUIVALENCE GATE FAILED %s %s: %s (port is not the frozen engine - FAIL CLOSED)"
                                   % (c["id"], day, why))
            eq["days_checked"] += 1; eq["trades_compared"] += len(frozen)
            for b in bufs:
                tr = frozen if b is None else sim_tighten(
                    A, fdn, fup, ju, jd, wju, wjd, d["O"], d["H"], d["L"], d["C"], b, lo, n)
                per_buf[b]["per_day"][day] = RS.metrics(tr, d, n)
                rows = RS.trade_rows(tr, d)
                for r in rows:
                    r["day"] = day
                per_buf[b]["rows"][day] = rows
        equiv[c["id"]] = eq
        for b in bufs:
            vid = "%s__%s" % (c["id"], "NONE" if b is None else "%db" % b)
            pd_, rows_by_day = per_buf[b]["per_day"], per_buf[b]["rows"]
            agg = RS.aggregate(pd_, days, rows_by_day, cfg["rubric"])
            agg["rubric"]["exploratory_pass"] = agg["rubric"].pop("certified")
            flat = [t for day in days for t in rows_by_day[day]]
            if b is None and c.get("focus_replay"):
                anchor = c["focus_anchor"]
                diffs = {k: (agg[k], anchor[k]) for k in ANCHOR_KEYS if agg[k] != anchor[k]}
                if diffs:
                    raise RuntimeError("FOCUS ANCHOR MISMATCH %s: %r (corpus/engine drift? FAIL CLOSED)" % (c["id"], diffs))
                anchors[c["id"]] = dict(matched=True, fields_checked=list(ANCHOR_KEYS), source=anchor.get("source"))
            variants[vid] = dict(
                id=vid, cell=c["id"], windows=c["windows"], k=c["k"], th=c["th"], side=c["side"],
                family=c.get("family"), buf_bps=b, focus_replay=bool(c.get("focus_replay")),
                per_day=pd_, aggregate=agg, extras=extras(flat, pd_, days),
                diagnostics=RF.diagnostics(flat),
                **({"trades": rows_by_day} if a.trades else {}))
            print("%-30s n=%4d net13=%+10.2f alpha=%+10.2f hst=%3d rst=%3d screen=%s" % (
                vid, agg["trades"], agg["net13_total"], agg["timing_alpha_total"],
                variants[vid]["extras"]["hard_stops"], variants[vid]["extras"]["rm_stops"],
                "PASS" if RF.screen_pass(agg, grid["shortlist_screen"]) else "-"), flush=True)

    SG.assert_constants(A, cfg)                        # engine untouched after compute
    sc = grid["shortlist_screen"]
    passed = [vid for vid, v in variants.items() if RF.screen_pass(v["aggregate"], sc)]
    shortlist = sorted(passed, key=lambda vid: variants[vid]["aggregate"]["timing_alpha_total"],
                       reverse=True)[:sc["max_candidates"]]
    out = dict(
        status="EXPLORATORY_SPENT_AUG_NOT_EVIDENCE",
        labels=[
            "EXPLORATORY R2 exit-management test on SPENT Aug-2026 teacher days - NOT evidence, NOT certification",
            "cells + tightening axis were MINED on Dec01-12 by the parallel local workstream; Aug is a different regime (up-month)",
            "grid pre-declared in refine_cells_r2.json (sha recorded); R1 35 + R2 11 new = 46 tries on one spent month: any winner is a HYPOTHESIS",
            "NONE variants computed by the FROZEN engine; tightened variants by a port that passed a trade-for-trade equivalence gate on every day",
            "focus replay T10_15_20_K5_TH7 NONE reproduces the original Aug aggregate exactly (anchor check)",
            "forward/ prefix and sealed Sep-Nov tail are unreachable from this lane",
            "identity USDT->USD FX, Binance-only 4-feed panel, XRP-perp reference fills, zero slippage/funding",
            "fees net13=2.6 / net50=10.0 bps round-trip; gross columns map to 0-fee venues; no orders placed, no API keys"],
        grid_id=grid["grid_id"], grid_sha256=SG.sha256(a.cells),
        engine_sha256=SG.sha256(a.engine), config_sha256=SG.sha256(SG.CFG_PATH),
        kit_version=cfg["kit_version"], days=days, day_meta=day_meta,
        tighten_spec=spec, equivalence=equiv, focus_anchor_check=anchors,
        variants=variants, shortlist_screen=sc,
        shortlist_exploratory=shortlist, screen_passed_all=sorted(passed),
        passive_long={d: round((panels[d]["C"][-1] - panels[d]["O"][0]) / panels[d]["O"][0] * 1e4, 2) for d in days},
        rubric=cfg["rubric"])
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(RS._py(out), f, indent=1, sort_keys=True)
    print("WROTE %s | shortlist_exploratory=%s (NOT certified, NOT evidence)" % (a.out, shortlist or "EMPTY"), flush=True)


if __name__ == "__main__":
    main()
