#!/usr/bin/env python3
"""Phase 1 BTCUSDT L2 + Footprint Predictability Audit (2026-07-01).

Pulls BTCUSDT Tardis WebSocket CSV.gz files directly from private HF dataset
(rishavkumar/xrp-btc-flow, prefix tardis_ws/2026-07-01) on a GitHub Actions runner,
builds a causal 1-second state grid (86,400 rows), computes L2 potential-well,
footprint delta, absorption, tunneling, microprice, liquidation, and OI/basis
features, and audits predictive power (IC, H1/H2 stability, OOS AUC/Brier, and
TK10 = 10 bps RT taker fee net edge) across 10s, 60s, 5m, 15m, and 30m horizons.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

HF_DATASET = os.environ.get("HF_DATASET", "rishavkumar/xrp-btc-flow")
HF_PREFIX = os.environ.get("HF_PREFIX", "tardis_ws/2026-07-01")
SYMBOL = "BTCUSDT"
DATE_STR = "2026-07-01"
TK10_BPS = 10.0

T0_US = int(pd.Timestamp(f"{DATE_STR} 00:00:00", tz="UTC").value // 1000)
N_SEC = 86400


def dl(dtype: str, cache_dir: Path) -> Path:
    fname = f"{SYMBOL}_{dtype}_{DATE_STR}.csv.gz"
    repo_path = f"{HF_PREFIX}/{dtype}/{fname}"
    print(f"[HF] downloading {HF_DATASET}:{repo_path}", flush=True)
    t0 = time.time()
    p = hf_hub_download(
        repo_id=HF_DATASET,
        filename=repo_path,
        repo_type="dataset",
        token=os.environ["HF_TOKEN"],
        local_dir=str(cache_dir),
    )
    print(f"  -> {Path(p).stat().st_size / 1e6:.2f} MB in {time.time() - t0:.1f}s", flush=True)
    return Path(p)


def sec_idx(ts_us: np.ndarray) -> np.ndarray:
    return ((ts_us - T0_US) // 1_000_000).astype(np.int64)


def load_trades_1s(path: Path) -> pd.DataFrame:
    print("[PARSE] trades -> 1s", flush=True)
    buy_vol = np.zeros(N_SEC, dtype=np.float64)
    sell_vol = np.zeros(N_SEC, dtype=np.float64)
    buy_cnt = np.zeros(N_SEC, dtype=np.float64)
    sell_cnt = np.zeros(N_SEC, dtype=np.float64)
    last_px = np.full(N_SEC, np.nan, dtype=np.float64)
    max_sz = np.zeros(N_SEC, dtype=np.float64)
    total_rows = 0

    for chunk in pd.read_csv(
        path,
        compression="gzip",
        usecols=["timestamp", "side", "price", "amount"],
        chunksize=500_000,
    ):
        total_rows += len(chunk)
        idx = sec_idx(chunk["timestamp"].to_numpy(np.int64))
        mask = (idx >= 0) & (idx < N_SEC)
        if not mask.any():
            continue
        idx = idx[mask]
        amt = chunk["amount"].to_numpy(np.float64)[mask]
        px = chunk["price"].to_numpy(np.float64)[mask]
        is_buy = (chunk["side"].to_numpy() == "buy")[mask]

        np.add.at(buy_vol, idx[is_buy], amt[is_buy])
        np.add.at(buy_cnt, idx[is_buy], 1.0)
        np.add.at(sell_vol, idx[~is_buy], amt[~is_buy])
        np.add.at(sell_cnt, idx[~is_buy], 1.0)
        np.maximum.at(max_sz, idx, amt)
        last_px[idx] = px

    print(f"  trades rows={total_rows:,}", flush=True)
    total_vol = buy_vol + sell_vol
    delta = buy_vol - sell_vol
    return pd.DataFrame(
        {
            "trade_px": last_px,
            "buy_vol": buy_vol,
            "sell_vol": sell_vol,
            "total_vol": total_vol,
            "delta": delta,
            "trade_count": buy_cnt + sell_cnt,
            "buy_cnt": buy_cnt,
            "sell_cnt": sell_cnt,
            "max_sz": max_sz,
        }
    )


def load_book_snapshot_25_1s(path: Path) -> pd.DataFrame:
    print("[PARSE] book_snapshot_25 -> 1s", flush=True)
    bid1_p = np.full(N_SEC, np.nan)
    ask1_p = np.full(N_SEC, np.nan)
    bid1_q = np.full(N_SEC, np.nan)
    ask1_q = np.full(N_SEC, np.nan)
    b5 = np.full(N_SEC, np.nan)
    a5 = np.full(N_SEC, np.nan)
    b10 = np.full(N_SEC, np.nan)
    a10 = np.full(N_SEC, np.nan)
    b25 = np.full(N_SEC, np.nan)
    a25 = np.full(N_SEC, np.nan)
    # Last snapshot per second (keep only last row per sec via np assignment)
    bid_p_cols = [f"bids[{i}].price" for i in range(25)]
    bid_q_cols = [f"bids[{i}].amount" for i in range(25)]
    ask_p_cols = [f"asks[{i}].price" for i in range(25)]
    ask_q_cols = [f"asks[{i}].amount" for i in range(25)]
    usecols = ["timestamp", bid_p_cols[0], ask_p_cols[0]] + bid_q_cols + ask_q_cols
    total_rows = 0

    for chunk in pd.read_csv(path, compression="gzip", usecols=usecols, chunksize=50_000):
        total_rows += len(chunk)
        idx = sec_idx(chunk["timestamp"].to_numpy(np.int64))
        mask = (idx >= 0) & (idx < N_SEC)
        if not mask.any():
            continue
        idx = idx[mask]
        bq = chunk[bid_q_cols].to_numpy(np.float64)[mask]
        aq = chunk[ask_q_cols].to_numpy(np.float64)[mask]
        bp0 = chunk[bid_p_cols[0]].to_numpy(np.float64)[mask]
        ap0 = chunk[ask_p_cols[0]].to_numpy(np.float64)[mask]

        # Keep last update inside each second
        rev_idx = idx[::-1]
        _, first_pos_rev = np.unique(rev_idx, return_index=True)
        keep = len(idx) - 1 - first_pos_rev
        kidx = idx[keep]

        bid1_p[kidx] = bp0[keep]
        ask1_p[kidx] = ap0[keep]
        bid1_q[kidx] = bq[keep, 0]
        ask1_q[kidx] = aq[keep, 0]
        b5[kidx] = np.nansum(bq[keep, :5], axis=1)
        a5[kidx] = np.nansum(aq[keep, :5], axis=1)
        b10[kidx] = np.nansum(bq[keep, :10], axis=1)
        a10[kidx] = np.nansum(aq[keep, :10], axis=1)
        b25[kidx] = np.nansum(bq[keep, :25], axis=1)
        a25[kidx] = np.nansum(aq[keep, :25], axis=1)

    print(f"  book_snapshot_25 rows={total_rows:,}", flush=True)
    return pd.DataFrame(
        {
            "bid1_p": bid1_p,
            "ask1_p": ask1_p,
            "bid1_q": bid1_q,
            "ask1_q": ask1_q,
            "b5": b5,
            "a5": a5,
            "b10": b10,
            "a10": a10,
            "b25": b25,
            "a25": a25,
        }
    )


def load_book_ticker_1s(path: Path) -> pd.DataFrame:
    print("[PARSE] book_ticker -> 1s", flush=True)
    updates = np.zeros(N_SEC, dtype=np.float64)
    spr_sum = np.zeros(N_SEC, dtype=np.float64)
    total_rows = 0
    for chunk in pd.read_csv(
        path,
        compression="gzip",
        usecols=["timestamp", "ask_price", "bid_price"],
        chunksize=1_000_000,
    ):
        total_rows += len(chunk)
        idx = sec_idx(chunk["timestamp"].to_numpy(np.int64))
        mask = (idx >= 0) & (idx < N_SEC)
        if not mask.any():
            continue
        idx = idx[mask]
        ap = chunk["ask_price"].to_numpy(np.float64)[mask]
        bp = chunk["bid_price"].to_numpy(np.float64)[mask]
        mid = 0.5 * (ap + bp)
        spr_bps = np.where(mid > 0, (ap - bp) / mid * 1e4, 0.0)
        np.add.at(updates, idx, 1.0)
        np.add.at(spr_sum, idx, spr_bps)

    print(f"  book_ticker rows={total_rows:,}", flush=True)
    spr_mean = np.where(updates > 0, spr_sum / updates, np.nan)
    return pd.DataFrame({"bt_updates_1s": updates, "bt_spread_bps_mean": spr_mean})


def load_liquidations_1s(path: Path) -> pd.DataFrame:
    print("[PARSE] liquidations -> 1s", flush=True)
    l_buy = np.zeros(N_SEC, dtype=np.float64)
    l_sell = np.zeros(N_SEC, dtype=np.float64)
    l_cnt = np.zeros(N_SEC, dtype=np.float64)
    df = pd.read_csv(path, compression="gzip")
    print(f"  liquidations rows={len(df):,}", flush=True)
    if len(df) > 0:
        idx = sec_idx(df["timestamp"].to_numpy(np.int64))
        mask = (idx >= 0) & (idx < N_SEC)
        idx = idx[mask]
        amt = df["amount"].to_numpy(np.float64)[mask]
        is_buy = (df["side"].to_numpy() == "buy")[mask]
        np.add.at(l_buy, idx[is_buy], amt[is_buy])
        np.add.at(l_sell, idx[~is_buy], amt[~is_buy])
        np.add.at(l_cnt, idx, 1.0)
    return pd.DataFrame(
        {
            "liq_buy_vol": l_buy,
            "liq_sell_vol": l_sell,
            "liq_delta": l_buy - l_sell,
            "liq_count": l_cnt,
        }
    )


def load_derivative_ticker_1s(path: Path) -> pd.DataFrame:
    print("[PARSE] derivative_ticker -> 1s", flush=True)
    oi = np.full(N_SEC, np.nan)
    funding = np.full(N_SEC, np.nan)
    mark_px = np.full(N_SEC, np.nan)
    idx_px = np.full(N_SEC, np.nan)
    total_rows = 0
    for chunk in pd.read_csv(
        path,
        compression="gzip",
        usecols=["timestamp", "funding_rate", "open_interest", "mark_price", "index_price"],
        chunksize=200_000,
    ):
        total_rows += len(chunk)
        idx = sec_idx(chunk["timestamp"].to_numpy(np.int64))
        mask = (idx >= 0) & (idx < N_SEC)
        if not mask.any():
            continue
        idx = idx[mask]
        oi[idx] = chunk["open_interest"].to_numpy(np.float64)[mask]
        funding[idx] = chunk["funding_rate"].to_numpy(np.float64)[mask]
        mark_px[idx] = chunk["mark_price"].to_numpy(np.float64)[mask]
        idx_px[idx] = chunk["index_price"].to_numpy(np.float64)[mask]
    print(f"  derivative_ticker rows={total_rows:,}", flush=True)
    return pd.DataFrame({"oi": oi, "funding_rate": funding, "mark_px": mark_px, "index_px": idx_px})


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    # Forward-fill slow/state columns strictly causally
    for c in ["bid1_p", "ask1_p", "bid1_q", "ask1_q", "b5", "a5", "b10", "a10", "b25", "a25", "oi", "funding_rate", "mark_px", "index_px"]:
        df[c] = df[c].ffill()

    df["mid"] = 0.5 * (df["bid1_p"] + df["ask1_p"])
    df["mid"] = df["mid"].ffill()
    df["spread_bps"] = (df["ask1_p"] - df["bid1_p"]) / df["mid"] * 1e4
    denom1 = df["bid1_q"] + df["ask1_q"]
    microprice = np.where(denom1 > 0, (df["ask1_p"] * df["bid1_q"] + df["bid1_p"] * df["ask1_q"]) / denom1, df["mid"])
    df["microprice_bias_bps"] = (microprice - df["mid"]) / df["mid"] * 1e4

    # L2 imbalance across bands
    df["imb_L1"] = (df["bid1_q"] - df["ask1_q"]) / (df["bid1_q"] + df["ask1_q"] + 1e-12)
    df["imb_L5"] = (df["b5"] - df["a5"]) / (df["b5"] + df["a5"] + 1e-12)
    df["imb_L10"] = (df["b10"] - df["a10"]) / (df["b10"] + df["a10"] + 1e-12)
    df["imb_L25"] = (df["b25"] - df["a25"]) / (df["b25"] + df["a25"] + 1e-12)
    df["depth_total_25"] = df["b25"] + df["a25"]
    df["wall_log_ratio_25"] = np.log((df["b25"] + 1e-9) / (df["a25"] + 1e-9))

    # Depth change (order book add/pull pressure)
    df["imb_L5_chg_10s"] = df["imb_L5"] - df["imb_L5"].shift(10)
    df["imb_L25_chg_60s"] = df["imb_L25"] - df["imb_L25"].shift(60)

    # Footprint / trade flow windows
    df["imb_trade_1s"] = np.where(df["total_vol"] > 0, df["delta"] / (df["total_vol"] + 1e-12), 0.0)
    for w, lbl in [(10, "10s"), (60, "60s"), (300, "5m")]:
        dsum = df["delta"].rolling(w, min_periods=w).sum()
        vsum = df["total_vol"].rolling(w, min_periods=w).sum()
        df[f"delta_{lbl}"] = dsum
        df[f"imb_trade_{lbl}"] = dsum / (vsum + 1e-12)
        df[f"vol_{lbl}"] = vsum

    # Realized short-horizon returns (past only)
    df["ret_past_10s"] = (df["mid"] / df["mid"].shift(10) - 1.0) * 1e4
    df["ret_past_60s"] = (df["mid"] / df["mid"].shift(60) - 1.0) * 1e4
    df["ret_past_5m"] = (df["mid"] / df["mid"].shift(300) - 1.0) * 1e4

    # Quantum-inspired proxies:
    # 1. Tunneling proxy: aggressive flow kinetic energy relative to resting L2 barrier mass
    df["tunnel_10s"] = df["delta_10s"] / (df["depth_total_25"] + 1e-9)
    df["tunnel_60s"] = df["delta_60s"] / (df["depth_total_25"] + 1e-9)
    # 2. Absorption score (signed contrarian): heavy buy delta while price fails to rise -> negative
    df["absorption_10s"] = -np.sign(df["delta_10s"]) * (np.abs(df["delta_10s"]) / (np.abs(df["ret_past_10s"]) + 0.5))
    # 3. Phase-interference proxy: agreement product between L2 book imbalance and aggressive footprint
    df["interference_L5_10s"] = df["imb_L5"] * df["imb_trade_10s"]
    df["interference_L25_60s"] = df["imb_L25"] * df["imb_trade_60s"]
    # 4. Book pull/quote intensity
    df["bt_updates_10s"] = df["bt_updates_1s"].rolling(10, min_periods=10).sum()

    # Liquidations & derivatives
    df["liq_delta_60s"] = df["liq_delta"].rolling(60, min_periods=1).sum()
    df["oi_chg_60s"] = df["oi"] - df["oi"].shift(60)
    df["mark_mid_basis_bps"] = (df["mark_px"] - df["mid"]) / df["mid"] * 1e4
    df["perp_index_basis_bps"] = (df["mid"] - df["index_px"]) / df["index_px"] * 1e4

    features = [
        "microprice_bias_bps",
        "imb_L1",
        "imb_L5",
        "imb_L10",
        "imb_L25",
        "wall_log_ratio_25",
        "imb_L5_chg_10s",
        "imb_L25_chg_60s",
        "imb_trade_1s",
        "imb_trade_10s",
        "imb_trade_60s",
        "imb_trade_5m",
        "tunnel_10s",
        "tunnel_60s",
        "absorption_10s",
        "interference_L5_10s",
        "interference_L25_60s",
        "ret_past_10s",
        "ret_past_60s",
        "ret_past_5m",
        "bt_updates_10s",
        "liq_delta_60s",
        "oi_chg_60s",
        "mark_mid_basis_bps",
        "perp_index_basis_bps",
    ]
    return df, features


def main() -> int:
    cache_dir = Path("tardis_p1_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    dtypes = ["trades", "book_snapshot_25", "book_ticker", "liquidations", "derivative_ticker"]
    paths = {d: dl(d, cache_dir) for d in dtypes}

    tdf = load_trades_1s(paths["trades"])
    bdf = load_book_snapshot_25_1s(paths["book_snapshot_25"])
    btdf = load_book_ticker_1s(paths["book_ticker"])
    ldf = load_liquidations_1s(paths["liquidations"])
    ddf = load_derivative_ticker_1s(paths["derivative_ticker"])

    df = pd.concat([tdf, bdf, btdf, ldf, ddf], axis=1)
    df, features = build_features(df)

    # Horizons (seconds ahead)
    horizons = [(10, "10s"), (60, "60s"), (300, "5m"), (900, "15m"), (1800, "30m")]
    for h, lbl in horizons:
        df[f"fwd_{lbl}"] = (df["mid"].shift(-h) / df["mid"] - 1.0) * 1e4

    valid_mid = df["mid"].dropna()
    day_stats = {
        "open": round(float(valid_mid.iloc[0]), 2),
        "close": round(float(valid_mid.iloc[-1]), 2),
        "high": round(float(valid_mid.max()), 2),
        "low": round(float(valid_mid.min()), 2),
        "day_return_bps": round(float((valid_mid.iloc[-1] / valid_mid.iloc[0] - 1.0) * 1e4), 2),
        "day_range_bps": round(float((valid_mid.max() / valid_mid.min() - 1.0) * 1e4), 2),
        "total_liq_events": int(df["liq_count"].sum()),
        "total_liq_buy_btc": round(float(df["liq_buy_vol"].sum()), 4),
        "total_liq_sell_btc": round(float(df["liq_sell_vol"].sum()), 4),
        "total_trade_btc": round(float(df["total_vol"].sum()), 2),
        "horizon_abs_move_bps": {},
    }

    print("\n=== BTCUSDT 2026-07-01 DAY STATS ===", flush=True)
    print(json.dumps(day_stats, indent=2), flush=True)

    print("\n=== FORWARD |MOVE| IN BPS VS TK10 (10 bps RT) ===", flush=True)
    for h, lbl in horizons:
        abs_m = df[f"fwd_{lbl}"].dropna().abs()
        stats = {
            "median_bps": round(float(abs_m.median()), 2),
            "p75_bps": round(float(abs_m.quantile(0.75)), 2),
            "p90_bps": round(float(abs_m.quantile(0.90)), 2),
            "pct_ge_10bps": round(float((abs_m >= 10.0).mean() * 100), 2),
            "pct_ge_20bps": round(float((abs_m >= 20.0).mean() * 100), 2),
        }
        day_stats["horizon_abs_move_bps"][lbl] = stats
        print(f"  {lbl:>4}: med={stats['median_bps']:5.2f}b  p75={stats['p75_bps']:5.2f}b  p90={stats['p90_bps']:5.2f}b  >=10b:{stats['pct_ge_10bps']:5.1f}%  >=20b:{stats['pct_ge_20bps']:5.1f}%", flush=True)

    # Feature IC table (Pearson correlation, split H1 vs H2)
    h1_mask = df.index < 43200
    h2_mask = df.index >= 43200
    ic_results = {}

    print("\n=== FEATURE IC (PEARSON CORR) — ALL | H1 / H2 ===", flush=True)
    for h, lbl in horizons:
        col_y = f"fwd_{lbl}"
        rows = []
        for f in features:
            sub = df[[f, col_y]].dropna()
            if len(sub) < 1000 or sub[f].std() < 1e-12:
                continue
            ic_all = sub[f].corr(sub[col_y])
            s1 = sub.loc[sub.index < 43200]
            s2 = sub.loc[sub.index >= 43200]
            ic1 = s1[f].corr(s1[col_y]) if len(s1) > 500 and s1[f].std() > 1e-12 else 0.0
            ic2 = s2[f].corr(s2[col_y]) if len(s2) > 500 and s2[f].std() > 1e-12 else 0.0
            rows.append((f, float(ic_all), float(ic1), float(ic2)))
        rows.sort(key=lambda x: abs(x[1]), reverse=True)
        ic_results[lbl] = [
            {"feature": f, "ic_all": round(a, 4), "ic_h1": round(i1, 4), "ic_h2": round(i2, 4)}
            for f, a, i1, i2 in rows[:10]
        ]
        print(f"\n--- Horizon {lbl} (Top 8 by |IC|) ---", flush=True)
        for f, a, i1, i2 in rows[:8]:
            same = "SAME" if (i1 * i2 > 0) else "FLIP"
            print(f"  {f:<24} all={a:+.4f}  H1={i1:+.4f}  H2={i2:+.4f}  [{same}]", flush=True)

    # Strict OOS Classical Baseline (Train H1 -> Test H2), non-overlapping sampling every h/5 seconds
    oos_results = {}
    print("\n=== CLASSICAL BASELINE (LogReg H1 -> H2 OOS, TK10=10b RT) ===", flush=True)
    for h, lbl in horizons:
        col_y = f"fwd_{lbl}"
        # Sample on a grid to reduce overlap autocorrelation while keeping enough rows
        step = max(1, min(h, 60))
        sub = df[features + [col_y]].iloc[300::step].replace([np.inf, -np.inf], np.nan).dropna()
        tr = sub.loc[sub.index < 43200]
        te = sub.loc[sub.index >= 43200]
        if len(tr) < 200 or len(te) < 200:
            continue
        X_tr = tr[features].to_numpy(np.float64)
        y_tr = (tr[col_y].to_numpy(np.float64) > 0).astype(int)
        X_te = te[features].to_numpy(np.float64)
        r_te = te[col_y].to_numpy(np.float64)
        y_te = (r_te > 0).astype(int)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        clf = LogisticRegression(C=0.2, max_iter=500)
        clf.fit(X_tr_s, y_tr)
        p_te = clf.predict_proba(X_te_s)[:, 1]
        auc = roc_auc_score(y_te, p_te)
        brier = brier_score_loss(y_te, p_te)

        # Signed confidence edge (go long if p>0.5, short if p<0.5)
        conf = np.abs(p_te - 0.5)
        side = np.where(p_te >= 0.5, 1.0, -1.0)
        gross_all = side * r_te

        quant_stats = {}
        print(f"\n--- Horizon {lbl} (step={step}s, n_tr={len(tr)}, n_te={len(te)})  AUC={auc:.4f}  Brier={brier:.4f} ---", flush=True)
        for q_label, q_val in [("top50%", 0.50), ("top20%", 0.80), ("top10%", 0.90), ("top5%", 0.95)]:
            thr = np.quantile(conf, q_val)
            m = conf >= thr
            g = float(gross_all[m].mean())
            n = g - TK10_BPS
            wr = float((gross_all[m] > 0).mean() * 100)
            quant_stats[q_label] = {
                "n": int(m.sum()),
                "win_pct": round(wr, 1),
                "gross_bps": round(g, 2),
                "net_tk10_bps": round(n, 2),
            }
            print(f"  {q_label:<7} n={int(m.sum()):4d}  WR={wr:5.1f}%  gross={g:+6.2f}b  net_TK10={n:+6.2f}b", flush=True)

        oos_results[lbl] = {
            "step_s": step,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "auc": round(float(auc), 4),
            "brier": round(float(brier), 4),
            "quantiles": quant_stats,
        }

    out = {
        "symbol": SYMBOL,
        "date": DATE_STR,
        "tk10_bps": TK10_BPS,
        "day_stats": day_stats,
        "top_ic": ic_results,
        "oos_baseline_h1_to_h2": oos_results,
    }
    Path("phase1_btcusdt_2026-07-01_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\nSAVED phase1_btcusdt_2026-07-01_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
