# -*- coding: utf-8 -*-
"""fidelity_gate.py — prove the CLOUD pipeline reproduces PUBLISHED numbers.

Runs on the runner against day folders rebuilt from Vision klines, comparing to
anchors.json (extracted from H_C published + the saved dual_bn study).

Semantics (pre-declared in DESIGN_CLOUD_SETUP.md):
  * EXACT on all days  -> cloud lineage == published lineage; numbers comparable.
  * Any mismatch       -> report per-day drift, stamp KLINE_LINEAGE_DIFFERS, never pool.
Only --require-exact turns a mismatch into a hard abort.
"""
import os, json, argparse
import seal_guard as SG
import panel as P
import run_study as RS

FIELDS = ("n", "gross", "net13", "net50", "wins", "stops", "medhold",
          "short_expo", "long_expo", "matched_B", "timing_alpha")


def diff(mm, pub):
    bad = {}
    for k in FIELDS:
        x, y = mm.get(k), pub.get(k)
        if x is None and y is None:
            continue
        if x is None or y is None or abs(float(x) - float(y)) > 1e-9:
            bad[k] = dict(cloud=x, published=y)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--anchors", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "anchors.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-exact", action="store_true")
    a = ap.parse_args()

    cfg = SG.load_config()
    A = SG.load_engine(a.engine, cfg)                 # G0 hash + constants
    anch = json.load(open(a.anchors, encoding="utf-8"))
    _m = json.load(open(a.manifest, encoding="utf-8"))
    _m = _m.get("days", _m)          # accept {day:folder} or fetch_daily's {"days":{...},"feeds":{...}}
    days_map = {k: (v["folder"] if isinstance(v, dict) else v) for k, v in _m.items()}
    n, lo = cfg["frozen"]["N"], cfg["frozen"]["LO"]

    per_day, exact_days, drift_days, trade_mismatch = {}, [], [], []
    for day in anch["days"]:
        if day not in days_map:
            per_day[day] = dict(status="MISSING_FOLDER")
            drift_days.append(day); continue
        d = P.load_day(days_map[day])
        cache = {}
        m10 = RS.metrics(RS.sim_cell(A, d, (10,), 1, 0.05, cache, lo, n), d, n)
        trd = RS.sim_cell(A, d, (5, 10), 1, 0.05, cache, lo, n)
        mdu = RS.metrics(trd, d, n)
        b10 = diff(m10, anch["S10_K1_TH5"][day])
        bdu = diff(mdu, anch["D5_10_K1_TH5"][day])
        rows = RS.trade_rows(trd, d)
        prows = anch["D5_10_K1_TH5_trades"][day]
        tok = (len(rows) == len(prows))
        if tok:
            for r, p in zip(rows, prows):
                for k in ("side", "sig", "entry", "exit", "hold", "reason"):
                    if r[k] != p[k]:
                        tok = False
                if abs(r["gross"] - p["gross"]) > 1e-9:
                    tok = False
        if not tok:
            trade_mismatch.append(day)
        ok = (not b10) and (not bdu) and tok
        (exact_days if ok else drift_days).append(day)
        per_day[day] = dict(status=("EXACT" if ok else "DRIFT"),
                            S10_cloud=m10, S10_diff=b10, DUAL_cloud=mdu, DUAL_diff=bdu,
                            dual_trades_cloud=len(rows), dual_trades_published=len(prows),
                            dual_trades_match=tok)
        print("%s %s | S10 n=%d net13=%.2f | DUAL n=%d net13=%.2f | trades %s"
              % (day, "EXACT" if ok else "DRIFT", m10["n"], m10["net13"], mdu["n"], mdu["net13"],
                 "match" if tok else "MISMATCH"), flush=True)

    SG.assert_constants(A, cfg)
    exact = (len(drift_days) == 0 and len(exact_days) == len(anch["days"]))
    out = dict(gate="G2_G3_lineage", exact=exact, days_checked=len(exact_days) + len(drift_days),
               exact_days=exact_days, drift_days=drift_days, trade_mismatch_days=trade_mismatch,
               per_day=per_day, anchors_sha256=SG.sha256(a.anchors),
               engine_sha256=SG.sha256(a.engine),
               verdict=("LINEAGE_EXACT" if exact else "KLINE_LINEAGE_DIFFERS_FROM_PUBLISHED"),
               note="cloud compute does not change evidence status; spent days stay spent")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("FIDELITY VERDICT: %s (%d exact / %d drift)" % (out["verdict"], len(exact_days), len(drift_days)))
    if a.require_exact and not exact:
        raise SystemExit("REQUIRE-EXACT set and lineage differs — aborting.")


if __name__ == "__main__":
    main()
