# -*- coding: utf-8 -*-
"""structure_check.py — validate the HF corpus WITHOUT running any strategy.

Answers: does the stored data match the research day-folder schema, is every
day complete (1440 minutes x 4 feeds), which venues/lineage, where are gaps.
NO engine import, NO simulation -> spends NOTHING. Forward days stay UNSPENT.

  python structure_check.py --manifest data/manifest_from_hf.json \
      --parquet-dir data_hf --source forward --out summary/structure.json
"""
import os, sys, json, glob, hashlib, argparse, datetime
import numpy as np
import pandas as pd
import seal_guard as SG
import panel as P
import parquet_io as PQ


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--parquet-dir", default="data_hf")
    ap.add_argument("--source", choices=["teacher", "forward"], default="teacher")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = SG.load_config()
    man = json.load(open(a.manifest, encoding="utf-8"))
    prefix = "forward" if a.source == "forward" else "parquet"
    want_cols = ["asset", "market"] + PQ.COLS
    files = []
    for p in sorted(glob.glob(os.path.join(a.parquet_dir, prefix, "*.parquet"))):
        df = pd.read_parquet(p)
        files.append(dict(path=p.replace("\\", "/"), bytes=os.path.getsize(p),
                          sha256=sha256(p), rows=int(len(df)),
                          columns=list(df.columns),
                          columns_match=(list(df.columns) == want_cols),
                          feeds=sorted({"%s_%s" % t for t in set(zip(df.asset, df.market))})))
    per_day, problems = {}, []
    for day, folder in sorted(man.items()):
        d = P.load_day(folder)          # validates 1440-minute grid + validation.all_pass
        v = json.load(open(os.path.join(folder, "validation.json"), encoding="utf-8"))
        con = pd.read_csv(os.path.join(folder, "minute_flow_consolidated.csv"))
        ok = (d["cb"].shape == (1440, 4) and d["cs"].shape == (1440, 4)
              and bool(np.isfinite(d["cb"]).all()) and bool(np.isfinite(d["cs"]).all())
              and bool((d["cb"] >= 0).all()) and bool((d["cs"] >= 0).all())
              and d["recon"] == 0.0 and v.get("all_pass") is True)
        cls, spent = SG.day_class(day, cfg)
        per_day[day] = dict(minutes=int(len(d["mins"])), feeds=sorted(con.sources.unique()),
                            lineage=v.get("lineage"), rows=int(len(con)),
                            grid_ok=bool(ok), cls=cls, spent=bool(spent))
        if not ok:
            problems.append(day)
    days = sorted(per_day)
    gaps = []
    if days:
        d0 = datetime.date.fromisoformat(days[0]); d1 = datetime.date.fromisoformat(days[-1])
        have = set(days); d = d0
        while d <= d1:
            if d.isoformat() not in have:
                gaps.append(d.isoformat())
            d += datetime.timedelta(days=1)
    for f in files:
        if not f["columns_match"]:
            problems.append("schema:" + f["path"])
    out = dict(
        status=("STRUCTURE_OK" if not problems else "STRUCTURE_FAIL"),
        mode="STRUCTURE_ONLY_NO_STRATEGY_NO_SPEND",
        source=a.source, prefix=prefix,
        label=("forward days remain UNSPENT (no strategy ran)" if a.source == "forward"
               else "teacher days already SPENT (Aug-2026)"),
        schema_expected=want_cols,
        venues=["binance"], feeds_expected=["%s_%s" % (x, y) for x, y in P.SERIES],
        reference_feed=cfg["reference_feed"],
        files=files, days=days, n_days=len(days), missing_days_in_range=gaps,
        per_day=per_day, problems=problems,
        engine_loaded=("analyze_locked" in sys.modules))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print(json.dumps(dict(status=out["status"], n_days=out["n_days"], days=days,
                          missing_in_range=gaps, problems=problems,
                          parquet_bytes=sum(f["bytes"] for f in files)), indent=1))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
