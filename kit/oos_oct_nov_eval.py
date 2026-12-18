# -*- coding: utf-8 -*-
"""oos_oct_nov_eval.py — Locked FORWARD_PREREG_2026_12_14.md evaluation on untouched Oct-Nov 2026.

Runs the exact 6 primary arms (T5_bn4 + S60_pool5 x {ctrl_fixed_60, be_50, vol_stop_12x}),
3 50/50 blends, and secondary shadow LONG/SHORT splits — reusing exit_opt_study.sim_exit_rule,
pool6_sweep, and run_study verbatim. Zero re-tuning.
"""
import argparse, calendar, csv, datetime, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_guard as SG
import run_study as RS
import pool6_sweep as P6
import exit_opt_study as EO

VENUES = ["binance", "bybit", "okx", "kucoin", "gate"]
MONTHS = ["2026-10", "2026-11"]
LOCKED_RULE_NAMES = {"ctrl_fixed_60", "be_50", "vol_stop_12x"}
LOCKED_RULES = [r for r in EO.EXIT_RULES if r["name"] in LOCKED_RULE_NAMES]
ENGINE = os.path.join(os.path.dirname(HERE), "engine", "analyze_locked.py")
FEED_KEYS = [("BTC", "spot"), ("BTC", "perpetual"), ("XRP", "spot"), ("XRP", "perpetual")]


def all_month_days(months):
    out = []
    for ym in months:
        y, m = int(ym[:4]), int(ym[5:7])
        nd = calendar.monthrange(y, m)[1]
        for d in range(1, nd + 1):
            out.append(f"{y:04d}-{m:02d}-{d:02d}")
    return out


def load_venue_panel(in_dir, venue, days_keep):
    frames = []
    excluded = set()
    for ym in MONTHS:
        vdir = os.path.join(in_dir, f"{venue}_{ym}")
        pq = os.path.join(vdir, f"flow_{ym}.parquet")
        if not os.path.exists(pq):
            raise RuntimeError(f"Missing parquet: {pq}")
        frames.append(pd.read_parquet(pq))
        rpath = os.path.join(vdir, f"report_{venue}_{ym}.json")
        if os.path.exists(rpath):
            rep = json.load(open(rpath, encoding="utf-8"))
            for d in rep.get("excluded_days", []):
                excluded.add(d)
    df = pd.concat(frames, ignore_index=True)
    return df, sorted(excluded)


def build_aligned_arrays(venue_dfs, clean_days):
    # Full contiguous minute index over clean_days
    day_ts = []
    for d in clean_days:
        dt = datetime.datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
        t0 = int(dt.timestamp() * 1000)
        day_ts.append(t0 + np.arange(1440, dtype="int64") * 60_000)
    grid_ts = np.concatenate(day_ts)
    n = len(grid_ts)
    ts_idx = pd.Index(grid_ts, name="open_time_ms")

    bn = venue_dfs["binance"]
    ref = bn[(bn["asset"] == "XRP") & (bn["market"] == "perpetual")].set_index("open_time_ms").reindex(ts_idx)
    O = ref["open"].to_numpy(dtype=np.float64)
    H = ref["high"].to_numpy(dtype=np.float64)
    L = ref["low"].to_numpy(dtype=np.float64)
    C = ref["close"].to_numpy(dtype=np.float64)

    buy_bn = np.zeros((n, 4), dtype=np.float64)
    sell_bn = np.zeros((n, 4), dtype=np.float64)
    buy_p5 = np.zeros((n, 4), dtype=np.float64)
    sell_p5 = np.zeros((n, 4), dtype=np.float64)

    for si, (asset, market) in enumerate(FEED_KEYS):
        for v in VENUES:
            df = venue_dfs[v]
            sub = df[(df["asset"] == asset) & (df["market"] == market)].set_index("open_time_ms").reindex(ts_idx)
            qv = np.nan_to_num(sub["quote_volume"].to_numpy(dtype=np.float64), nan=0.0)
            tbq = np.nan_to_num(sub["taker_buy_quote_volume"].to_numpy(dtype=np.float64), nan=0.0)
            s = np.maximum(0.0, qv - tbq)
            if v == "binance":
                buy_bn[:, si] += tbq
                sell_bn[:, si] += s
            buy_p5[:, si] += tbq
            sell_p5[:, si] += s

    # Map contiguous day blocks
    blocks = []
    for i, d in enumerate(clean_days):
        blocks.append((d, i * 1440, (i + 1) * 1440))
    return O, H, L, C, buy_bn, sell_bn, buy_p5, sell_p5, blocks


def summarize_trades(trades, clean_days, strategy, feed, cell_id, rule_name, side):
    day_net13 = {d: 0.0 for d in clean_days}
    for tr in trades:
        g = float(tr["gross"])
        n13 = g - 2.6
        n50 = g - 10.0
        tr["_n13"] = n13
        tr["_n50"] = n50
        day_net13[tr["day"]] = day_net13.get(tr["day"], 0.0) + n13
    d_arr = np.array([day_net13[d] for d in clean_days], dtype=np.float64)
    gross = float(sum(tr["gross"] for tr in trades))
    net13 = float(sum(tr["_n13"] for tr in trades))
    net50 = float(sum(tr["_n50"] for tr in trades))
    best_t = max((tr["_n13"] for tr in trades), default=0.0)
    ex_bt = net13 - best_t
    cum = np.cumsum(d_arr)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    dd = float(np.max(peak - cum)) if len(cum) else 0.0
    sd = float(np.std(d_arr, ddof=1)) if len(d_arr) > 1 else 0.0
    sharpe = float((np.mean(d_arr) / sd) * np.sqrt(365.0)) if sd > 0 else 0.0
    by_month = {}
    for d, v in day_net13.items():
        ym = d[:7]
        by_month[ym] = by_month.get(ym, 0.0) + v
    by_month = {k: round(v, 2) for k, v in sorted(by_month.items())}
    mo_pos = sum(1 for v in by_month.values() if v > 0)
    stops = sum(1 for tr in trades if tr["reason"] == "stop")
    be_ex = sum(1 for tr in trades if tr["reason"] == "be")
    trl_ex = sum(1 for tr in trades if tr["reason"] == "trail")
    sig_ex = sum(1 for tr in trades if tr["reason"] in ("sig", "signal", "opp"))
    end_ex = sum(1 for tr in trades if tr["reason"] in ("end", "eod"))
    wins = sum(1 for tr in trades if tr["_n13"] > 0)
    avg_hold = float(np.mean([tr["hold"] for tr in trades])) if trades else 0.0
    row = dict(
        strategy=strategy, feed=feed, cell_id=cell_id, rule=rule_name, side=side,
        trades=len(trades), stops=stops, be_exits=be_ex, trail_exits=trl_ex,
        sig_exits=sig_ex, end_exits=end_ex,
        stop_rate=round(stops / len(trades), 4) if trades else 0.0,
        avg_hold_min=round(avg_hold, 1),
        win_rate_net13=round(wins / len(trades), 4) if trades else 0.0,
        gross_total=round(gross, 2), net13_total=round(net13, 2), net50_total=round(net50, 2),
        ex_best_trade_net13=round(ex_bt, 2),
        max_dd_net13=round(dd, 2),
        ret_to_dd=round(net13 / dd, 2) if dd > 0 else 0.0,
        worst_day_net13=round(float(np.min(d_arr)) if len(d_arr) else 0.0, 2),
        sharpe=round(sharpe, 2),
        months_pos=mo_pos, months_total=len(by_month),
        by_month=by_month,
    )
    return row, d_arr


def eval_on_panel(A, O, H, L, C, buy, sell, blocks, clean_days, cell, strategy, feed):
    # Compute 4-feed unanimity signals using frozen engine helpers
    w_list = cell["windows"]
    k = cell["k"]
    th = cell["th"]
    n = len(O)
    dn_all = np.ones(n, dtype=bool)
    up_all = np.ones(n, dtype=bool)
    for W in w_list:
        rat = A.ratio(buy, sell, W)
        chg = A.lagdiff(rat, k)
        dn_all &= np.all(chg <= -th, axis=1)
        up_all &= np.all(chg >= th, axis=1)
    fdn, fup, exs, exl = EO.fresh_edges(dn_all, up_all) if hasattr(EO, "fresh_edges") else _fresh_edges(dn_all, up_all)
    rows = []
    daily_both = {}
    for rule in LOCKED_RULES:
        for side in ("both", "long", "short"):
            trades = []
            for d, lo, hi in blocks:
                tr = EO.sim_exit_rule(fdn, fup, exs, exl, side, O, H, L, C, lo, hi, rule)
                for x in tr:
                    x["day"] = d
                trades.extend(tr)
            row, d_arr = summarize_trades(trades, clean_days, strategy, feed, cell["id"], rule["name"], side)
            rows.append(row)
            if side == "both":
                daily_both[rule["name"]] = d_arr
    return rows, daily_both


def _fresh_edges(dn_all, up_all):
    prev_dn = np.concatenate([[False], dn_all[:-1]])
    prev_up = np.concatenate([[False], up_all[:-1]])
    fdn = dn_all & (~prev_dn)
    fup = up_all & (~prev_up)
    exs = up_all
    exl = dn_all
    return fdn, fup, exs, exl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    A = SG.load_engine(ENGINE)
    venue_dfs = {}
    all_excl = set()
    for v in VENUES:
        df, ex = load_venue_panel(args.in_dir, v, None)
        venue_dfs[v] = df
        all_excl.update(ex)
    raw_days = all_month_days(MONTHS)
    clean_days = [d for d in raw_days if d not in all_excl]
    print(f"OOS WINDOW: {raw_days[0]}..{raw_days[-1]} | total={len(raw_days)} excl={sorted(all_excl)} clean={len(clean_days)}", flush=True)

    O, H, L, C, buy_bn, sell_bn, buy_p5, sell_p5, blocks = build_aligned_arrays(venue_dfs, clean_days)

    cell_t5 = {"id": "T5_20_30_K1_TH7", "windows": [5, 20, 30], "k": 1, "th": 0.07}
    cell_s60 = {"id": "S60_K5_TH5", "windows": [60], "k": 5, "th": 0.05}

    rows_t5, d_t5 = eval_on_panel(A, O, H, L, C, buy_bn, sell_bn, blocks, clean_days, cell_t5, "T5_bn4", "bn4")
    rows_s60, d_s60 = eval_on_panel(A, O, H, L, C, buy_p5, sell_p5, blocks, clean_days, cell_s60, "S60_pool5", "pool5")
    all_rows = rows_t5 + rows_s60

    blends = []
    for rname in ["ctrl_fixed_60", "be_50", "vol_stop_12x"]:
        b = 0.5 * (d_t5[rname] + d_s60[rname])
        cum = np.cumsum(b)
        peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
        dd = float(np.max(peak - cum)) if len(cum) else 0.0
        net13 = float(np.sum(b))
        sd = float(np.std(b, ddof=1)) if len(b) > 1 else 0.0
        sh = float((np.mean(b) / sd) * np.sqrt(365.0)) if sd > 0 else 0.0
        bm = {}
        for d, v in zip(clean_days, b):
            ym = d[:7]
            bm[ym] = bm.get(ym, 0.0) + float(v)
        bm = {k: round(v, 2) for k, v in sorted(bm.items())}
        blends.append(dict(
            rule=rname, net13_total=round(net13, 2), max_dd_net13=round(dd, 2),
            ret_to_dd=round(net13 / dd, 2) if dd > 0 else 0.0,
            worst_day_net13=round(float(np.min(b)) if len(b) else 0.0, 2),
            sharpe=round(sh, 2),
            months_pos=sum(1 for v in bm.values() if v > 0),
            months_total=len(bm),
            by_month=bm,
        ))

    summary = dict(
        window=f"{clean_days[0]}..{clean_days[-1]}",
        months=MONTHS,
        days_total=len(raw_days),
        days_clean=len(clean_days),
        excluded_days=sorted(all_excl),
        rows=all_rows,
        blends_50_50=blends,
    )
    with open(os.path.join(args.out_dir, "oos_oct_nov_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    flat_cols = [k for k in all_rows[0].keys() if k != "by_month"]
    with open(os.path.join(args.out_dir, "oos_oct_nov_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=flat_cols + ["by_month_json"])
        w.writeheader()
        for r in all_rows:
            d = {k: r[k] for k in flat_cols}
            d["by_month_json"] = json.dumps(r["by_month"])
            w.writerow(d)
    print(f"OOS_EVAL OK | rows={len(all_rows)} blends={len(blends)}", flush=True)


if __name__ == "__main__":
    main()
