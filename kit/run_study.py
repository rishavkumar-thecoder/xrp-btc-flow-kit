# -*- coding: utf-8 -*-
"""run_study.py — the hosted tester. FROZEN engine primitives, focus-set cells, teacher days only.

Runs anywhere (Linux host / Actions runner / Colab / this laptop). Network is NOT used here:
it reads day folders that fetch_vision.py or collector.py already produced.

Usage:
  python run_study.py --engine /path/analyze_locked.py --corpus /data/days --out results.json [--trades]
"""
import os, sys, json, argparse, datetime
import numpy as np
import seal_guard as SG
import panel as P

FEE13, FEE50 = 2.6, 10.0


def masks_of(A, buy, sell, th, w, k):
    rate = A.lagdiff(A.ratio(buy, sell, w), k)
    return A.masks(rate, th)          # (dn, up, dna, upa)


def joint_masks(A, d, windows, k, th, cache):
    jd = ju = None
    for w in windows:
        key = (w, k, th)
        if key not in cache:
            cache[key] = masks_of(A, d["cb"], d["cs"], th, w, k)
        dn, up = cache[key][0], cache[key][1]
        jd = dn.copy() if jd is None else (jd & dn)
        ju = up.copy() if ju is None else (ju & up)
    return jd, ju


def sim_cell(A, d, windows, k, th, cache, lo, n):
    jd, ju = joint_masks(A, d, windows, k, th, cache)
    return A.sim(A.fresh(jd), A.fresh(ju), ju, jd, "both", d["O"], d["H"], d["L"], d["C"], lo, n)


def metrics(tr, d, n):
    cnt = len(tr); gross = sum(t["gross"] for t in tr)
    sh = sum(t["hold"] for t in tr if t["side"] == -1) / n
    lg = sum(t["hold"] for t in tr if t["side"] == 1) / n
    net13 = gross - FEE13 * cnt; net50 = gross - FEE50 * cnt
    B = 0.0
    for t in tr:
        for j in range(t["entry"], t["exit"]):
            B += t["side"] * (d["C"][j + 1] / d["C"][j] - 1) * 1e4
    return dict(n=cnt, gross=round(gross, 2), net13=round(net13, 2), net50=round(net50, 2),
                short_expo=round(sh, 4), long_expo=round(lg, 4), matched_B=round(B, 2),
                timing_alpha=round(net13 - B, 2),
                wins=sum(1 for t in tr if t["gross"] > 0),
                stops=sum(1 for t in tr if t["reason"] == "stop"),
                medhold=float(np.median([t["hold"] for t in tr])) if cnt else None)


def utc(d, i):
    return P._utc(d["mins"][i]).replace("T", " ").replace(".000Z", "")


def trade_rows(tr, d):
    return [dict(side=("LONG" if t["side"] == 1 else "SHORT"), sig=int(t["sig"]),
                 entry_utc=utc(d, t["entry"]), exit_utc=utc(d, t["exit"]),
                 entry=int(t["entry"]), exit=int(t["exit"]), hold=int(t["hold"]),
                 gross=t["gross"], reason=t["reason"], ep=float(t["ep"]), xp=float(t["xp"])) for t in tr]


def _dd(seq):
    peak = 0.0; cur = 0.0; worst = 0.0
    for x in seq:
        cur += x; peak = max(peak, cur); worst = max(worst, peak - cur)
    return round(worst, 2)


def _maxrun(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def aggregate(per_day, days, all_trades, rubric):
    g = [per_day[l]["gross"] for l in days]
    n13 = [per_day[l]["net13"] for l in days]
    n50 = [per_day[l]["net50"] for l in days]
    tot13 = round(sum(n13), 2); tot50 = round(sum(n50), 2); totg = round(sum(g), 2)
    ntr = sum(per_day[l]["n"] for l in days)
    top_day = max(g) if g else 0.0
    flat = [t for l in days for t in all_trades[l]]
    top_tr = max([t["gross"] for t in flat], default=0.0)
    top3 = round(sum(sorted([t["gross"] for t in flat], reverse=True)[:3]), 2)
    best_day = days[int(np.argmax(n13))] if days else None
    best_trade = max(flat, key=lambda t: t["gross"]) if flat else None
    agg = dict(days=len(days), trades=ntr, gross_total=totg, net13_total=tot13, net50_total=tot50,
               net13_mean=round(tot13 / len(days), 2) if days else None,
               net50_mean=round(tot50 / len(days), 2) if days else None,
               days_net13_positive=sum(1 for x in n13 if x > 0),
               days_net50_positive=sum(1 for x in n50 if x > 0),
               days_zero_trades=sum(1 for l in days if per_day[l]["n"] == 0),
               stops_total=sum(per_day[l]["stops"] for l in days),
               timing_alpha_total=round(sum(per_day[l]["timing_alpha"] for l in days), 2),
               worst_day_net13=round(min(n13), 2) if n13 else None,
               worst_day_net50=round(min(n50), 2) if n50 else None,
               max_consecutive_red_days_net13=_maxrun([x <= 0 for x in n13]),
               cumulative_net13_max_drawdown_bps=_dd(n13),
               top_day_gross=round(top_day, 2),
               top_day_share_of_total_gross=(round(top_day / totg, 4) if totg > 0 else None),
               top_trade_gross=round(top_tr, 2),
               top_trade_share_of_total_gross=(round(top_tr / totg, 4) if totg > 0 else None),
               top3_trade_share=(round(top3 / totg, 4) if totg > 0 else None),
               win_rate_net13=(round(sum(1 for t in flat if t["gross"] - FEE13 > 0) / len(flat), 4) if flat else None),
               max_consecutive_nonwins=_maxrun([t["gross"] - FEE13 <= 0 for t in flat]),
               trade_close_max_drawdown_bps=_dd([t["gross"] - FEE13 for t in flat]),
               ex_best_day_net13=round(tot13 - (per_day[best_day]["net13"] if best_day else 0), 2),
               ex_best_trade_net13=round(tot13 - ((best_trade["gross"] - FEE13) if best_trade else 0), 2),
               best_day=best_day,
               best_trade=(dict(day=best_trade.get("day"), entry=best_trade["entry_utc"],
                                exit=best_trade["exit_utc"], gross=best_trade["gross"]) if best_trade else None))
    lines = dict(
        green_frac_net50=(agg["days_net50_positive"] >= int(np.ceil(rubric["min_green_frac_net50"] * len(days)))),
        worst_day=(agg["worst_day_net13"] is not None and agg["worst_day_net13"] >= rubric["worst_day_net13_floor"]),
        drawdown=(agg["cumulative_net13_max_drawdown_bps"] <= rubric["max_cum_drawdown_bps"]),
        top_day=(agg["top_day_share_of_total_gross"] is not None and agg["top_day_share_of_total_gross"] <= rubric["max_top_day_share"]),
        top_trade=(agg["top_trade_share_of_total_gross"] is not None and agg["top_trade_share_of_total_gross"] <= rubric["max_top_trade_share"]),
        activity=(ntr >= rubric["min_trades_per_day"] * len(days)),
        survives_removal=(agg["ex_best_day_net13"] > 0 and agg["ex_best_trade_net13"] > 0))
    agg["rubric"] = dict(lines=lines, passed=sum(1 for v in lines.values() if v), of=len(lines),
                         certified=all(lines.values()))
    return agg


def discover(corpus, manifest=None):
    """day -> folder. Manifest wins; else scan <corpus>/YYYYMMDD_000000UTC."""
    if manifest:
        with open(manifest, encoding="utf-8") as f:
            m = json.load(f)
        return dict(sorted(m.items()))
    out = {}
    for name in sorted(os.listdir(corpus)):
        p = os.path.join(corpus, name)
        if os.path.isdir(p) and name.endswith("_000000UTC") and len(name) == 21:
            d = name[:8]
            out["%s-%s-%s" % (d[:4], d[4:6], d[6:8])] = p
    return dict(sorted(out.items()))


def _py(o):
    """Recursively convert numpy scalars/arrays to plain Python so JSON is portable + deterministic."""
    if isinstance(o, dict):
        return {k: _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return [_py(v) for v in o.tolist()]
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--manifest", default=None, help="JSON {day: folder} (overrides --corpus)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", default=None, help="comma list subset")
    ap.add_argument("--marker-dir", default=None)
    ap.add_argument("--trades", action="store_true", help="include full trade rows (bigger JSON)")
    ap.add_argument("--source", choices=["teacher", "forward"], default="teacher",
                    help="forward = recorder days (UNSPENT before this run; this run SPENDS them)")
    ap.add_argument("--config", default=SG.CFG_PATH)
    a = ap.parse_args()

    cfg = SG.load_config(a.config)
    A = SG.load_engine(a.engine, cfg)                 # hash gate + constants gate
    n = cfg["frozen"]["N"]; lo = cfg["frozen"]["LO"]
    days_map = discover(a.corpus, a.manifest)
    if a.days:
        keep = set(a.days.split(","))
        days_map = {k: v for k, v in days_map.items() if k in keep}
    if not days_map:
        raise RuntimeError("no day folders found (corpus=%s manifest=%s)" % (a.corpus, a.manifest))

    day_meta, panels = {}, {}
    for day, folder in days_map.items():
        day_meta[day] = SG.assert_day(day, a.marker_dir, cfg, allow_out_of_range=True)
        panels[day] = P.load_day(folder)
    days = list(days_map)
    print("DAYS ACCEPTED: %d (tail refused unless marker). engine sha OK." % len(days), flush=True)

    cells, cache_per_day = {}, {d: {} for d in days}
    for c in cfg["focus_cells"]:
        per_day, all_tr = {}, {}
        for day in days:
            tr = sim_cell(A, panels[day], tuple(c["windows"]), c["k"], c["th"], cache_per_day[day], lo, n)
            per_day[day] = metrics(tr, panels[day], n)
            rows = trade_rows(tr, panels[day])
            for r in rows:
                r["day"] = day
            all_tr[day] = rows
        cells[c["id"]] = dict(id=c["id"], windows=c["windows"], k=c["k"], th=c["th"], role=c.get("role"),
                              per_day=per_day, aggregate=aggregate(per_day, days, all_tr, cfg["rubric"]),
                              **({"trades": all_tr} if a.trades else {}))
        agg = cells[c["id"]]["aggregate"]
        print("%-20s n=%4d net13=%+10.2f net50=%+10.2f green50=%d/%d rubric=%d/%d" % (
            c["id"], agg["trades"], agg["net13_total"], agg["net50_total"],
            agg["days_net50_positive"], len(days), agg["rubric"]["passed"], agg["rubric"]["of"]), flush=True)

    SG.assert_constants(A, cfg)                        # engine untouched after compute
    certified = [k for k, v in cells.items() if v["aggregate"]["rubric"]["certified"]]
    any_tail = any(m["cls"] == "sealed_tail" for m in day_meta.values())
    status = ("ONE_SHOT_SEALED_TAIL" if any_tail else "DESCRIPTIVE_TEACHER_NOT_EVIDENCE")
    labels = ["hosted compute does not change evidence status",
                "spent days remain spent: " + ",".join([d for d in days if day_meta[d]["spent"]]) or "none spent",
                "focus set only (no argmax over the full grid)", "engine definitions-only, constants frozen",
                "identity USDT->USD FX, Binance-only panel", "fees net13=2.6 / net50=10.0 bps round-trip",
                "fills = XRP-perp reference prints, zero slippage/funding", "no orders placed, no API keys"]
    if a.source == "forward":
        status = "ONE_SHOT_SEALED_TAIL" if any_tail else "FORWARD_SPENT_BY_THIS_RUN"
        labels = ["FORWARD recorder days were UNSPENT before this run; this run SPENDS them for the tested cells",
                  "one-shot discipline: any later re-run on these days is descriptive post-hoc"] + labels
    out = dict(
        status=status, labels=labels,
        engine_sha256=SG.sha256(a.engine), config_sha256=SG.sha256(a.config),
        kit_version=cfg["kit_version"], days=days, day_meta=day_meta,
        cells=cells, certified=certified,
        passive_long={d: round((panels[d]["C"][-1] - panels[d]["O"][0]) / panels[d]["O"][0] * 1e4, 2) for d in days},
        rubric=cfg["rubric"])
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(_py(out), f, indent=1, sort_keys=True)
    print("WROTE %s | certified=%s" % (a.out, certified or "NONE"), flush=True)


if __name__ == "__main__":
    main()
