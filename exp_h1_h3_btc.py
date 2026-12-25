#!/usr/bin/env python3
"""Experiment H1 & H3 on BTCUSDT USD-M Futures (2024-2026, Binance Vision aggTrades).

H1 (Quarter-Hour First-10s Flow):
  For every 15-minute UTC boundary (:00, :15, :30, :45), compute buy/sell
  taker volume imbalance in the FIRST 10 seconds [t, t+10s). Measure its
  correlation (IC) and TK10 (10 bps RT) net edge on forward returns at
  1h, 4h, 8h, and 12h — split strictly by year:
    - 2024 (in-sample reference / preprint overlap)
    - 2025 (unseen OOS #1)
    - 2026 (unseen OOS #2, Jan-Jun)

H3 (Volume-Profile Potential Wells):
  Build causal prior-window volume profile V(p) = -ln(volume(p) + eps) using
  10-bps price bins. For each forward 15-minute window, test whether price
  dwells LONGER in deep wells (low V / high volume) and CROSSES thin zones
  (high V / low volume) FASTER than random matched price bins.

Also checks H6 teaser: signed vs unsigned activity/intensity at 4h.
Downloads strictly on the GitHub Actions runner (0 bytes on user's PC).
"""
from __future__ import annotations

import io
import json
import math
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOL = "BTCUSDT"
TK10_BPS = 10.0

# 1st of each month across 2024, 2025, and 2026 (Jan-Jun) -> 30 full UTC days (2,880 quarter-hours!)
DATES = (
    [f"2024-{m:02d}-01" for m in range(1, 13)]
    + [f"2025-{m:02d}-01" for m in range(1, 13)]
    + [f"2026-{m:02d}-01" for m in range(1, 7)]
)


def fetch_day_aggtrades(date_str: str) -> pd.DataFrame | None:
    url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{SYMBOL}/{SYMBOL}-aggTrades-{date_str}.zip"
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xrp-btc-flow-kit/h1-h3"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                name = zf.namelist()[0]
                with zf.open(name) as f:
                    first_line = f.readline().decode("utf-8", errors="ignore").strip()
                    f.seek(0)
                    has_header = "price" in first_line.lower() or "transact_time" in first_line.lower()
                    if has_header:
                        df = pd.read_csv(
                            f,
                            usecols=["price", "quantity", "transact_time", "is_buyer_maker"],
                            dtype={"price": np.float64, "quantity": np.float64, "transact_time": np.int64},
                        )
                    else:
                        df = pd.read_csv(
                            f,
                            header=None,
                            usecols=[1, 2, 5, 6],
                            names=["price", "quantity", "transact_time", "is_buyer_maker"],
                            dtype={"price": np.float64, "quantity": np.float64, "transact_time": np.int64},
                        )
            # Normalize is_buyer_maker to bool (True = taker SELL, False = taker BUY)
            if df["is_buyer_maker"].dtype == object:
                df["is_buyer_maker"] = df["is_buyer_maker"].astype(str).str.lower() == "true"
            else:
                df["is_buyer_maker"] = df["is_buyer_maker"].astype(bool)
            return df
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print(f"  [MISS] {date_str} HTTP 404", flush=True)
                return None
            time.sleep(2 * attempt)
        except Exception as e:
            print(f"  [RETRY {attempt}] {date_str}: {e}", flush=True)
            time.sleep(2 * attempt)
    return None


def analyze_day(date_str: str, df: pd.DataFrame) -> tuple[list[dict], dict]:
    t0_ms = int(pd.Timestamp(f"{date_str} 00:00:00", tz="UTC").value // 1_000_000)
    sec = ((df["transact_time"].to_numpy(np.int64) - t0_ms) // 1000)
    px = df["price"].to_numpy(np.float64)
    qty = df["quantity"].to_numpy(np.float64)
    is_sell = df["is_buyer_maker"].to_numpy(bool)

    valid = (sec >= 0) & (sec < 86400)
    sec = sec[valid]
    px = px[valid]
    qty = qty[valid]
    is_sell = is_sell[valid]

    # Build 1-second close price array (86400)
    px_1s = np.full(86400, np.nan, dtype=np.float64)
    px_1s[sec] = px
    s_px = pd.Series(px_1s).ffill().bfill().to_numpy(np.float64)

    # ---- H1: Quarter-hour first 10 seconds ----
    qh_rows = []
    year = int(date_str[:4])
    for q in range(96):
        t_start = q * 900
        # First 10 seconds [t_start, t_start+10)
        lo = np.searchsorted(sec, t_start, side="left")
        hi = np.searchsorted(sec, t_start + 10, side="left")
        if hi <= lo:
            continue
        q_slice = qty[lo:hi]
        sell_slice = is_sell[lo:hi]
        buy_v = float(q_slice[~sell_slice].sum())
        sell_v = float(q_slice[sell_slice].sum())
        tot_v = buy_v + sell_v
        if tot_v <= 0:
            continue
        imb_10s = (buy_v - sell_v) / tot_v
        n_trades_10s = int(hi - lo)
        # Causal entry price at end of the 10s observation window (+1s buffer for 100-500ms latency)
        entry_idx = min(t_start + 11, 86399)
        entry_px = s_px[entry_idx]

        # Also compare with PREVIOUS 10s [t_start-10, t_start) as control (to see if :00/:15/:30/:45 is special!)
        ctrl_imb = np.nan
        if t_start >= 10:
            clo = np.searchsorted(sec, t_start - 10, side="left")
            chi = np.searchsorted(sec, t_start, side="left")
            if chi > clo:
                cq = qty[clo:chi]
                cs = is_sell[clo:chi]
                cb = float(cq[~cs].sum())
                cs_v = float(cq[cs].sum())
                if cb + cs_v > 0:
                    ctrl_imb = (cb - cs_v) / (cb + cs_v)

        row = {
            "date": date_str,
            "year": year,
            "q": q,
            "imb_10s": imb_10s,
            "ctrl_imb_prev10s": ctrl_imb,
            "tot_vol_10s": tot_v,
            "n_trades_10s": n_trades_10s,
            "entry_px": entry_px,
        }
        # Forward returns within the same UTC day (1h, 4h, 8h, 12h)
        for h_sec, lbl in [(3600, "1h"), (14400, "4h"), (28800, "8h"), (43200, "12h")]:
            exit_idx = entry_idx + h_sec
            if exit_idx < 86400:
                row[f"fwd_{lbl}"] = (s_px[exit_idx] / entry_px - 1.0) * 1e4
            else:
                row[f"fwd_{lbl}"] = np.nan
        qh_rows.append(row)

    # ---- H3: Volume-Profile Potential Wells (causal H1 profile -> H2 test) ----
    # Bin width = 10 bps relative to midday price
    mid_ref = float(s_px[43200])
    bin_w = mid_ref * 0.0010  # 10 bps
    h1_mask = sec < 43200
    h2_mask = sec >= 43200
    bins_h1 = np.floor((px[h1_mask] - mid_ref) / bin_w).astype(np.int64)
    vol_by_bin: dict[int, float] = {}
    for b, v in zip(bins_h1, qty[h1_mask]):
        vol_by_bin[int(b)] = vol_by_bin.get(int(b), 0.0) + float(v)

    h3_stat = {"ok": False}
    if len(vol_by_bin) >= 10:
        vols = np.array(list(vol_by_bin.values()), dtype=np.float64)
        p75 = float(np.quantile(vols, 0.75))  # deep well (top 25% volume)
        p25 = float(np.quantile(vols, 0.25))  # thin zone (bottom 25% volume)

        # In H2 (unseen half of day), measure seconds spent per visit in deep wells vs thin zones
        h2_px = s_px[43200:]
        h2_bins = np.floor((h2_px - mid_ref) / bin_w).astype(np.int64)

        # Run-length encode visits to each bin
        deep_dwells, thin_dwells, mid_dwells = [], [], []
        cur_b = int(h2_bins[0])
        cur_len = 1
        for b in h2_bins[1:]:
            bi = int(b)
            if bi == cur_b:
                cur_len += 1
            else:
                if cur_b in vol_by_bin:
                    vb = vol_by_bin[cur_b]
                    if vb >= p75:
                        deep_dwells.append(cur_len)
                    elif vb <= p25:
                        thin_dwells.append(cur_len)
                    else:
                        mid_dwells.append(cur_len)
                cur_b = bi
                cur_len = 1

        if len(deep_dwells) >= 3 and len(thin_dwells) >= 3:
            h3_stat = {
                "ok": True,
                "date": date_str,
                "deep_mean_s": float(np.mean(deep_dwells)),
                "thin_mean_s": float(np.mean(thin_dwells)),
                "mid_mean_s": float(np.mean(mid_dwells)) if mid_dwells else float("nan"),
                "ratio_deep_vs_thin": float(np.mean(deep_dwells) / max(np.mean(thin_dwells), 1e-9)),
                "n_deep_visits": len(deep_dwells),
                "n_thin_visits": len(thin_dwells),
            }

    return qh_rows, h3_stat


def summarize_h1(qdf: pd.DataFrame) -> dict:
    out = {}
    print("\n=== H1: QUARTER-HOUR FIRST-10s FLOW (VS PREV-10s CONTROL) ===", flush=True)
    for lbl in ["1h", "4h", "8h", "12h"]:
        col = f"fwd_{lbl}"
        print(f"\n--- Horizon {lbl} ---", flush=True)
        h_out = {}
        for scope, mask in [
            ("ALL", np.ones(len(qdf), dtype=bool)),
            ("2024", qdf["year"] == 2024),
            ("2025_OOS", qdf["year"] == 2025),
            ("2026_OOS", qdf["year"] == 2026),
        ]:
            sub = qdf.loc[mask, ["imb_10s", "ctrl_imb_prev10s", "n_trades_10s", col]].dropna()
            if len(sub) < 50:
                continue
            ic = float(sub["imb_10s"].corr(sub[col]))
            ic_ctrl = float(sub["ctrl_imb_prev10s"].corr(sub[col]))
            ic_act = float(sub["n_trades_10s"].corr(sub[col]))

            # Test strong one-sided signal (|imb_10s| >= 0.60)
            strong = sub[sub["imb_10s"].abs() >= 0.60]
            if len(strong) >= 10:
                sgn = np.sign(strong["imb_10s"].to_numpy())
                gross = float((sgn * strong[col].to_numpy()).mean())
                net = gross - TK10_BPS
                wr = float(((sgn * strong[col].to_numpy()) > 0).mean() * 100)
                n_s = int(len(strong))
            else:
                gross, net, wr, n_s = float("nan"), float("nan"), float("nan"), int(len(strong))

            # Also all-signals sign rule
            sgn_all = np.sign(sub["imb_10s"].to_numpy())
            gross_all = float((sgn_all * sub[col].to_numpy()).mean())
            net_all = gross_all - TK10_BPS

            h_out[scope] = {
                "n": int(len(sub)),
                "ic_first10s": round(ic, 4),
                "ic_prev10s_ctrl": round(ic_ctrl, 4),
                "ic_activity_unsigned": round(ic_act, 4),
                "all_gross_bps": round(gross_all, 2),
                "all_net_tk10_bps": round(net_all, 2),
                "strong60_n": n_s,
                "strong60_wr_pct": round(wr, 1) if not math.isnan(wr) else None,
                "strong60_gross_bps": round(gross, 2) if not math.isnan(gross) else None,
                "strong60_net_tk10_bps": round(net, 2) if not math.isnan(net) else None,
            }
            print(
                f"  {scope:<9} n={len(sub):4d}  IC={ic:+.4f} (ctrl={ic_ctrl:+.4f}, act={ic_act:+.4f})"
                f"  ALL gross={gross_all:+6.2f}b net={net_all:+6.2f}b"
                f"  |imb|>=0.6 (n={n_s:3d}): gross={gross:+6.2f}b net={net:+6.2f}b WR={wr:4.1f}%",
                flush=True,
            )
        out[lbl] = h_out
    return out


def summarize_h3(h3_list: list[dict]) -> dict:
    valid = [x for x in h3_list if x.get("ok")]
    print("\n=== H3: VOLUME-PROFILE POTENTIAL WELLS V(p) = -ln(vol(p)) ===", flush=True)
    if not valid:
        print("  No valid H3 days.", flush=True)
        return {"n_days": 0}
    ratios = np.array([x["ratio_deep_vs_thin"] for x in valid], dtype=np.float64)
    deep_m = float(np.mean([x["deep_mean_s"] for x in valid]))
    thin_m = float(np.mean([x["thin_mean_s"] for x in valid]))
    pct_gt1 = float((ratios > 1.0).mean() * 100)
    res = {
        "n_days": len(valid),
        "mean_deep_dwell_s": round(deep_m, 2),
        "mean_thin_dwell_s": round(thin_m, 2),
        "mean_ratio_deep_vs_thin": round(float(np.mean(ratios)), 3),
        "median_ratio_deep_vs_thin": round(float(np.median(ratios)), 3),
        "pct_days_deep_gt_thin": round(pct_gt1, 1),
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def main() -> int:
    all_qh = []
    all_h3 = []
    ok_days = 0
    for d in DATES:
        print(f"[FETCH] {d}", flush=True)
        df = fetch_day_aggtrades(d)
        if df is None or len(df) == 0:
            continue
        qh, h3 = analyze_day(d, df)
        all_qh.extend(qh)
        all_h3.append(h3)
        ok_days += 1
        print(f"  OK rows={len(df):,}  qh={len(qh)}  h3_ok={h3.get('ok')}", flush=True)

    qdf = pd.DataFrame(all_qh)
    print(f"\nLOADED {ok_days}/{len(DATES)} DAYS, TOTAL QUARTER-HOURS={len(qdf):,}", flush=True)

    h1_res = summarize_h1(qdf)
    h3_res = summarize_h3(all_h3)

    summary = {
        "symbol": SYMBOL,
        "tk10_bps": TK10_BPS,
        "days_ok": ok_days,
        "days_requested": len(DATES),
        "total_quarter_hours": int(len(qdf)),
        "h1_quarter_hour_flow": h1_res,
        "h3_potential_wells": h3_res,
    }
    Path("exp_h1_h3_btc_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nSAVED exp_h1_h3_btc_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
