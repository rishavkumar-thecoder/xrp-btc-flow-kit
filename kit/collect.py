# -*- coding: utf-8 -*-
"""collect.py — STAGE 1 orchestrator (runs on the GitHub runner, never on the laptop).

Vision monthly 1m klines -> day folders (teacher only) -> ONE parquet per month.
Sealed-tail days are never written and never packed. Checksums verified per zip.

  python collect.py --root data --from 2026-08 --to 2026-08 --parquet data/parquet
"""
import os, json, argparse
import pandas as pd
import seal_guard as SG
import panel as P
import fetch_vision as FV
import parquet_io as PQ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--from", dest="a", required=True, help="YYYY-MM")
    ap.add_argument("--to", dest="b", required=True, help="YYYY-MM")
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--config", default=SG.CFG_PATH)
    a = ap.parse_args()
    cfg = SG.load_config(a.config)
    raw = os.path.join(a.root, "raw"); os.makedirs(raw, exist_ok=True)
    teacher = os.path.join(a.root, "days"); os.makedirs(teacher, exist_ok=True)
    os.makedirs(a.parquet, exist_ok=True)
    report = {"months": {}, "days": {}, "host_bytes": 0, "parquet": []}
    man_path = os.path.join(a.root, "manifest_teacher.json")
    man = json.load(open(man_path, encoding="utf-8")) if os.path.exists(man_path) else {}

    for ym in FV.month_range(a.a, a.b):
        days = [d for d in FV.days_in_month(ym) if SG.day_class(d, cfg)[0] == "teacher"]
        skipped = [d for d in FV.days_in_month(ym) if d not in days]
        if not days:
            print("MONTH %s: 0 teacher days (sealed tail / out of range) — NOT downloaded" % ym, flush=True)
            report["months"][ym] = dict(teacher_days=0, skipped=skipped)
            continue
        kls, info = {}, {}
        for feed in cfg["feeds"]:
            kl, meta = FV.fetch_month(ym, feed, raw)
            kls[(feed["asset"], feed["market"])] = kl
            info["%s_%s" % (feed["asset"], feed["market"])] = meta
            report["host_bytes"] += meta["bytes"]
        written, bad = [], []
        for day in days:
            try:
                frames = P.build_day(kls, day, cfg)
            except RuntimeError as e:
                bad.append(day); print("  SKIP %s: %s" % (day, e), flush=True); continue
            folder = P.write_day(teacher, day, frames)
            man[day] = folder; written.append(day)
            report["days"][day] = dict(folder=folder, cls="teacher",
                                       spent=SG.day_class(day, cfg)[1])
        allowed = set(written)
        filt = {}
        for k, kl in kls.items():
            ds = pd.to_datetime(kl.open_time_ms.astype("int64"), unit="ms", utc=True).dt.strftime("%Y-%m-%d")
            sub = kl[ds.isin(allowed)].reset_index(drop=True)
            sub.attrs["timestamp_unit"] = kl.attrs.get("timestamp_unit", "ms")
            filt[k] = sub
        pp = os.path.join(a.parquet, "flow_%s.parquet" % ym)
        pinfo = PQ.pack(filt, pp)
        report["parquet"].append(pinfo)
        report["months"][ym] = dict(teacher_days=len(written), incomplete=bad, skipped=skipped,
                                    feeds=info, parquet=pinfo)
        json.dump(man, open(man_path, "w", encoding="utf-8"), indent=1, sort_keys=True)
        print("MONTH %s: %d teacher days, %d incomplete | parquet %.2f MB | host download %.1f MB"
              % (ym, len(written), len(bad), pinfo["bytes"] / 1e6, report["host_bytes"] / 1e6), flush=True)

    rp = os.path.join(a.root, "collect_report.json")
    json.dump(report, open(rp, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("COLLECT DONE: %d teacher days | parquet files=%d | host bytes=%.1f MB | laptop bytes=0"
          % (len(man), len(report["parquet"]), report["host_bytes"] / 1e6))


if __name__ == "__main__":
    main()
