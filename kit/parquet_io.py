# -*- coding: utf-8 -*-
"""parquet_io.py — lossless kline corpus <-> parquet, for the HF permanent store.

Design choice: we persist the RAW KLINE rows (all 4 feeds), not derived panels.
Rebuilding day folders then goes through the SAME panel.build_day() path that
produced them, so a round-trip is bit-exact by construction (gate G4).

  python parquet_io.py pack   --klines data/klines_2026-08.json --out data/parquet/flow_2026-08.parquet
  python parquet_io.py unpack --parquet data/parquet/flow_2026-08.parquet --root data_from_hf
"""
import os, json, argparse
import numpy as np
import pandas as pd
import seal_guard as SG
import panel as P

COLS = ["open_time_ms", "open", "high", "low", "close", "volume", "close_time_ms",
        "quote_volume", "trade_count", "taker_buy_base_volume", "taker_buy_quote_volume"]


def pack(kls_by_feed, out_path):
    """kls_by_feed: {(asset,market): DataFrame of raw klines}. One tidy parquet."""
    frames = []
    for (a, m), kl in kls_by_feed.items():
        d = kl.copy()
        d["asset"] = a; d["market"] = m
        keep = [c for c in COLS if c in d.columns]
        d = d[["asset", "market"] + keep]
        frames.append(d)
    big = pd.concat(frames, ignore_index=True)
    big = big.sort_values(["asset", "market", "open_time_ms"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    big.to_parquet(out_path, index=False, compression="zstd")
    return dict(path=out_path, rows=int(len(big)), bytes=os.path.getsize(out_path),
                days=sorted({pd.to_datetime(int(t), unit="ms", utc=True).strftime("%Y-%m-%d")
                             for t in big.open_time_ms.unique()}))


def unpack(parquet_path, out_root, cfg=None, allow_out_of_range=False):
    """parquet -> day folders via panel.build_day (identical construction path).

    allow_out_of_range is for SPENT ANCHOR blocks only (e.g. Dec 02-12). The sealed
    tail is refused regardless, unless a one-shot marker exists.
    """
    cfg = cfg or SG.load_config()
    big = pd.read_parquet(parquet_path)
    kls = {}
    for (a, m), g in big.groupby(["asset", "market"]):
        kl = g.drop(columns=["asset", "market"]).sort_values("open_time_ms").reset_index(drop=True)
        kl.attrs["timestamp_unit"] = "ms"
        kls[(a, m)] = kl
    days = sorted({pd.to_datetime(int(t), unit="ms", utc=True).strftime("%Y-%m-%d")
                   for t in big.open_time_ms.unique()})
    root = os.path.join(out_root, "days"); os.makedirs(root, exist_ok=True)
    man, skipped = {}, []
    for day in days:
        cls, spent = SG.day_class(day, cfg)
        if cls == "sealed_tail":
            SG.assert_day(day, None, cfg)                # refuses without one-shot marker
        if cls == "out_of_range" and not allow_out_of_range:
            skipped.append(day); continue
        lo, hi = P.day_bounds_ms(day)
        sub = {k: v[(v.open_time_ms >= lo) & (v.open_time_ms < hi)].reset_index(drop=True)
               for k, v in kls.items()}
        for k in sub:
            sub[k].attrs["timestamp_unit"] = "ms"
        try:
            frames = P.build_day(sub, day, cfg)
        except RuntimeError as e:
            skipped.append(day); print("  SKIP %s: %s" % (day, e), flush=True); continue
        man[day] = P.write_day(root, day, frames)
    mp = os.path.join(out_root, "manifest_unpacked.json")
    json.dump(man, open(mp, "w", encoding="utf-8"), indent=1, sort_keys=True)
    return man, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pack", "unpack"])
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.mode == "unpack":
        man, skipped = unpack(a.parquet, a.root)
        print("UNPACK %d days -> %s | skipped=%s" % (len(man), a.root, skipped or "none"))
    else:
        raise SystemExit("pack mode is used as a library by collect.py")


if __name__ == "__main__":
    main()
