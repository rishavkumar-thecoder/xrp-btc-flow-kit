# -*- coding: utf-8 -*-
"""fetch_daily.py — Vision DAILY 1m kline zips for an arbitrary UTC date range.

Why daily: the current month has no monthly zip yet, and the fidelity block
(Dec 02-12) lives inside an incomplete month. Daily zips are ~55 KB each.
Runs on the HOST's bandwidth. Sealed-tail days are refused/skipped by seal_guard.

  python fetch_daily.py --root data --from 2026-12-02 --to 2026-12-12
"""
import os, io, json, zipfile, argparse, hashlib, datetime
import pandas as pd
import seal_guard as SG
import panel as P
import fetch_vision as FV


def daterange(a, b):
    d0 = datetime.date.fromisoformat(a); d1 = datetime.date.fromisoformat(b)
    out = []
    while d0 <= d1:
        out.append(d0.isoformat()); d0 += datetime.timedelta(days=1)
    return out


def fetch_day_klines(day, feed, raw_dir, cfg):
    sym, vis = feed["symbol"], feed["vision"]
    name = "%s-1m-%s.zip" % (sym, day)
    url = "%s/data/%s/daily/klines/%s/1m/%s" % (cfg["vision_base"], vis, sym, name)
    tag = "%s_%s" % (vis.replace("/", "_"), sym)
    zpath = os.path.join(raw_dir, "%s_%s" % (tag, name))
    cpath = zpath + ".CHECKSUM"
    want = FV.read_checksum(cpath, url)
    if not os.path.exists(zpath) or hashlib.sha256(open(zpath, "rb").read()).hexdigest() != want:
        data = FV.http_get(url)
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise RuntimeError("CHECKSUM MISMATCH %s: %s != %s" % (url, got, want))
        open(zpath, "wb").write(data)
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        if names:
            with z.open(names[0]) as f:
                buf = io.BytesIO(f.read())
    if not names:
        os.remove(zpath)
        raise RuntimeError("empty daily zip %s (removed; retry next cycle)" % name)
    kl = P.read_klines(buf)
    return kl, dict(url=url, sha256=want, bytes=os.path.getsize(zpath))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--from", dest="a", required=True, help="YYYY-MM-DD")
    ap.add_argument("--to", dest="b", required=True, help="YYYY-MM-DD")
    ap.add_argument("--config", default=SG.CFG_PATH)
    ap.add_argument("--skip-tail", action="store_true")
    ap.add_argument("--allow-out-of-range", action="store_true",
                    help="permit days outside teacher/tail windows (spent ANCHOR days only)")
    a = ap.parse_args()
    cfg = SG.load_config(a.config)
    raw = os.path.join(a.root, "raw_daily"); os.makedirs(raw, exist_ok=True)
    teacher = os.path.join(a.root, "days"); os.makedirs(teacher, exist_ok=True)
    sealed = os.path.join(a.root, "days_sealed"); os.makedirs(sealed, exist_ok=True)
    man_path = os.path.join(a.root, "manifest_daily.json")
    man = json.load(open(man_path, encoding="utf-8")) if os.path.exists(man_path) else {"days": {}, "feeds": {}}
    total = 0
    for day in daterange(a.a, a.b):
        cls, spent = SG.day_class(day, cfg)
        if cls == "out_of_range" and not a.allow_out_of_range:
            print("SKIP %s out_of_range" % day, flush=True); continue
        if cls == "sealed_tail" and a.skip_tail:
            print("SKIP %s SEALED TAIL (not downloaded)" % day, flush=True); continue
        if cls == "sealed_tail":
            SG.assert_day(day, None, cfg)          # raises without a one-shot marker
        kls = {}
        for feed in cfg["feeds"]:
            kl, meta = fetch_day_klines(day, feed, raw, cfg)
            kls[(feed["asset"], feed["market"])] = kl
            man["feeds"]["%s|%s_%s" % (day, feed["asset"], feed["market"])] = meta
            total += meta["bytes"]
        frames = P.build_day(kls, day, cfg)
        root = teacher if cls == "teacher" else sealed
        folder = P.write_day(root, day, frames)
        man["days"][day] = dict(folder=folder, cls=cls, spent=spent)
        json.dump(man, open(man_path, "w", encoding="utf-8"), indent=1, sort_keys=True)
        print("DAY %s cls=%s spent=%s -> %s | cumulative %.2f MB"
              % (day, cls, spent, os.path.basename(folder), total / 1e6), flush=True)
    tman = {d: v["folder"] for d, v in man["days"].items() if v["cls"] == "teacher"}
    json.dump(tman, open(os.path.join(a.root, "manifest_teacher_daily.json"), "w", encoding="utf-8"),
              indent=1, sort_keys=True)
    print("DONE daily: %d teacher days | %.2f MB on the HOST" % (len(tman), total / 1e6))


if __name__ == "__main__":
    main()
