# -*- coding: utf-8 -*-
"""collector.py — RECORDER ONLY forward-data collector for the hosted box.

Places NO orders. Reads NO API keys. Public market data only:
  spot -> https://data-api.binance.vision/api/v3/klines      (works from restricted/cloud IPs)
  perp -> https://fapi.binance.com/fapi/v1/klines            (may 451 from US/cloud IPs ->
          host in a non-US region, e.g. Oracle Frankfurt/Mumbai, or use fetch_vision instead)

Modes:
  --backfill 3     fetch the last 3 completed UTC days now and write day folders
  --loop           wake at 00:05 UTC daily, harvest yesterday, sleep (tiny bandwidth, ~4x2 req/day)

Forward days are UNSPENT by construction, but they only become evidence through a sealed
pre-registration. This script never scores, never promotes, never opens the sealed tail.
"""
import os, io, json, time, argparse, urllib.request, urllib.parse, datetime
import pandas as pd
import seal_guard as SG
import panel as P


def klines_url(feed, start_ms, limit=1000):
    if feed.get("futures"):
        base = feed["rest"] + "/fapi/v1/klines"
    else:
        base = feed["rest"] + "/api/v3/klines"
    q = urllib.parse.urlencode(dict(symbol=feed["symbol"], interval="1m", startTime=start_ms, limit=limit))
    return base + "?" + q


def get_json(url):
    SG.assert_host(url)
    req = urllib.request.Request(url, headers={"User-Agent": "frozen-flow-kit/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def fetch_day_klines(feed, day):
    lo, hi = P.day_bounds_ms(day)
    rows = []
    cur = lo
    while cur < hi:
        batch = get_json(klines_url(feed, cur, 1000))
        if not batch:
            break
        rows.extend(batch)
        cur = int(batch[-1][0]) + 60000
        if len(batch) < 1000:
            break
        time.sleep(0.25)
    df = pd.DataFrame([r[:12] for r in rows], columns=P.KLINE_COLS)
    t = pd.to_numeric(df["open_time_ms"]).astype("int64")
    df["open_time_ms"] = t // 1000 if int(t.iloc[0]) > 10**14 else t
    for c in ("open", "high", "low", "close", "quote_volume", "taker_buy_quote_volume", "volume",
              "taker_buy_base_volume"):
        df[c] = pd.to_numeric(df[c]).astype(float)
    df["trade_count"] = pd.to_numeric(df["trade_count"]).astype("int64")
    df.attrs["timestamp_unit"] = "ms"
    return df.sort_values("open_time_ms").reset_index(drop=True)


def harvest(day, root, cfg):
    kls = {}
    for feed in cfg["feeds"]:
        kls[(feed["asset"], feed["market"])] = fetch_day_klines(feed, day)
    frames = P.build_day(kls, day, cfg)
    folder = P.write_day(os.path.join(root, "days_forward"), day, frames)
    meta = dict(day=day, folder=folder, harvested_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                label="FORWARD_UNSPENT_RECORDER_ONLY", orders_placed=0, api_keys_used=0)
    mp = os.path.join(root, "manifest_forward.json")
    man = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    man[day] = meta
    json.dump(man, open(mp, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("HARVESTED %s -> %s (recorder only, no orders)" % (day, folder), flush=True)
    return folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--backfill", type=int, default=0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--config", default=SG.CFG_PATH)
    a = ap.parse_args()
    cfg = SG.load_config(a.config)
    os.makedirs(a.root, exist_ok=True)
    today = datetime.datetime.now(datetime.timezone.utc).date()
    for i in range(a.backfill, 0, -1):
        day = (today - datetime.timedelta(days=i)).isoformat()
        try:
            harvest(day, a.root, cfg)
        except Exception as e:
            print("HARVEST FAIL %s: %s" % (day, e), flush=True)
    while a.loop:
        now = datetime.datetime.now(datetime.timezone.utc)
        nxt = (now + datetime.timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
        wait = max(30, (nxt - now).total_seconds())
        print("sleeping %.0f s until %s" % (wait, nxt.isoformat()), flush=True)
        time.sleep(wait)
        day = (datetime.datetime.now(datetime.timezone.utc).date() - datetime.timedelta(days=1)).isoformat()
        try:
            harvest(day, a.root, cfg)
        except Exception as e:
            print("HARVEST FAIL %s: %s" % (day, e), flush=True)
            time.sleep(300)


if __name__ == "__main__":
    main()
