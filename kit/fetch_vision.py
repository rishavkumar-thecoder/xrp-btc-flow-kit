# -*- coding: utf-8 -*-
"""fetch_vision.py — bulk teacher corpus on the HOST's bandwidth (not the laptop's).

Downloads Binance Vision monthly 1m klines for the 4 feeds, verifies the published CHECKSUM,
splits into UTC days, writes our exact day-folder schema. Resumable + checksummed.
Sealed-tail days are written to a SEPARATE root that studies refuse to read without a marker.

  python fetch_vision.py --root /data --from 2026-10 --to 2026-10      # ~7 MB pilot
  python fetch_vision.py --root /data --from 2020-01 --to 2026-08      # teacher bulk, chunk it
"""
import os, io, sys, json, zipfile, argparse, hashlib, urllib.request, datetime
import pandas as pd
import seal_guard as SG
import panel as P


def http_get(url, timeout=120):
    SG.assert_host(url)                                # allowlist + no-order guard, before any socket
    req = urllib.request.Request(url, headers={"User-Agent": "frozen-flow-kit/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def read_checksum(cpath, url):
    """Fetch + cache the published CHECKSUM. NEVER leaves an empty/partial cache:
    a 404 (T+1 publication lag) must not poison later retries. An empty cached
    file (legacy bug) is removed and re-fetched. Returns the lowercase sha256."""
    if os.path.exists(cpath):
        if os.path.getsize(cpath) > 0:
            parts = open(cpath, encoding="utf-8").read().split()
            if parts:
                return parts[0].strip().lower()
        os.remove(cpath)                      # stale empty cache -> refetch
    data = http_get(url + ".CHECKSUM")        # raises HTTPError 404 if unpublished
    parts = data.decode("utf-8", "replace").split()
    if not parts:
        raise RuntimeError("CHECKSUM empty at %s (not published yet?)" % url)
    tmp = cpath + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, cpath)                    # atomic: only a VALID checksum is cached
    return parts[0].strip().lower()


def month_range(a, b):
    y, m = int(a[:4]), int(a[5:7]); Y, M = int(b[:4]), int(b[5:7])
    out = []
    while (y, m) <= (Y, M):
        out.append("%04d-%02d" % (y, m))
        m += 1
        if m == 13: y, m = y + 1, 1
    return out


def days_in_month(ym):
    y, m = int(ym[:4]), int(ym[5:7])
    d = datetime.date(y, m, 1); out = []
    while d.month == m:
        out.append(d.isoformat()); d += datetime.timedelta(days=1)
    return out


def fetch_month(ym, feed, raw_dir):
    sym = feed["symbol"]; vis = feed["vision"]
    name = "%s-1m-%s.zip" % (sym, ym)
    # Vision layout REQUIRES the interval folder: .../monthly/klines/SYMBOL/1m/SYMBOL-1m-YYYY-MM.zip
    url = "%s/data/%s/monthly/klines/%s/1m/%s" % (SG.load_config()["vision_base"], vis, sym, name)
    tag = "%s_%s" % (vis.replace("/", "_"), sym)
    zpath = os.path.join(raw_dir, "%s_%s" % (tag, name))
    csum_path = zpath + ".CHECKSUM"
    want = read_checksum(csum_path, url)
    if not os.path.exists(zpath) or hashlib.sha256(open(zpath, "rb").read()).hexdigest() != want:
        data = http_get(url)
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
        raise RuntimeError("empty zip %s (removed; retry next cycle)" % name)
    kl = P.read_klines(buf)
    return kl, dict(url=url, sha256=want, bytes=os.path.getsize(zpath), timestamp_unit=kl.attrs["timestamp_unit"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--from", dest="a", required=True, help="YYYY-MM")
    ap.add_argument("--to", dest="b", required=True, help="YYYY-MM")
    ap.add_argument("--config", default=SG.CFG_PATH)
    ap.add_argument("--skip-tail", action="store_true", help="do not even download sealed-tail days")
    args = ap.parse_args()
    cfg = SG.load_config(args.config)
    raw = os.path.join(args.root, "raw"); os.makedirs(raw, exist_ok=True)
    teacher = os.path.join(args.root, "days"); os.makedirs(teacher, exist_ok=True)
    sealed = os.path.join(args.root, "days_sealed"); os.makedirs(sealed, exist_ok=True)
    man_path = os.path.join(args.root, "manifest.json")
    man = json.load(open(man_path, encoding="utf-8")) if os.path.exists(man_path) else {"months": {}, "days": {}}
    total_bytes = 0
    for ym in month_range(args.a, args.b):
        if ym in man["months"]:
            print("SKIP %s (already fetched)" % ym, flush=True); continue
        kls, info = {}, {}
        for feed in cfg["feeds"]:
            kl, meta = fetch_month(ym, feed, raw)
            kls[(feed["asset"], feed["market"])] = kl
            info["%s_%s" % (feed["asset"], feed["market"])] = meta
            total_bytes += meta["bytes"]
        written = {"teacher": [], "sealed_tail": [], "skipped": []}
        for day in days_in_month(ym):
            cls, spent = SG.day_class(day, cfg)
            if cls == "out_of_range":
                written["skipped"].append(day); continue
            if cls == "sealed_tail" and args.skip_tail:
                written["skipped"].append(day); continue
            try:
                frames = P.build_day(kls, day, cfg)
            except RuntimeError as e:
                written["skipped"].append(day); print("  SKIP %s: %s" % (day, e), flush=True); continue
            root = teacher if cls == "teacher" else sealed
            folder = P.write_day(root, day, frames)
            man["days"][day] = dict(folder=folder, cls=cls, spent=spent)
            written[cls].append(day)
        man["months"][ym] = dict(feeds=info, written=written)
        json.dump(man, open(man_path, "w", encoding="utf-8"), indent=1, sort_keys=True)
        print("MONTH %s: teacher=%d sealed=%d skipped=%d | cumulative %.1f MB" % (
            ym, len(written["teacher"]), len(written["sealed_tail"]), len(written["skipped"]),
            total_bytes / 1e6), flush=True)
    # study-ready manifest: TEACHER ONLY. Tail is never handed to a study by this file.
    tman = {d: v["folder"] for d, v in man["days"].items() if v["cls"] == "teacher"}
    json.dump(tman, open(os.path.join(args.root, "manifest_teacher.json"), "w", encoding="utf-8"),
              indent=1, sort_keys=True)
    print("DONE. teacher days=%d | manifest_teacher.json written (tail excluded by construction)" % len(tman))


if __name__ == "__main__":
    main()
