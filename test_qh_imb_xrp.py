"""Quarter-hour opening imbalance -> 4/8/12h return, XRPUSDT perp. TK10 only (10 bps RT).

Fixed before seeing results (no tuning):
  signal  : taker (buy-sell)/(buy+sell) quote value in first 10s after :00/:15/:30/:45
  entry   : 1m open at T+1m, or T+30m (to skip the reported early reversal)
  exit    : 1m open 4h / 8h / 12h after entry (no TP/SL, funding NOT included)
  filter  : ALL, or TOP10 = |imb| above 90th pct of the previous 30 days
  data    : 2023-01 .. 2026-08 (September 2026 onward stays sealed)
  PASS    : in each of 2024, 2025, 2026: trade net > 0 AND drift-adjusted gross > 10 bps
"""
import io
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

BASE = "https://data.binance.vision/data/futures/um/monthly"
SYM = "XRPUSDT"
FEE = 10.0
MONTHS = [f"{y}-{m:02d}" for y in (2023, 2024, 2025, 2026) for m in range(1, 13)
          if not (y == 2026 and m > 8)]
AGG_COLS = ["agg_trade_id", "price", "quantity", "first_trade_id",
            "last_trade_id", "transact_time", "is_buyer_maker"]


def fetch(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return zipfile.ZipFile(io.BytesIO(r.read()))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def open_csv(zf):
    name = zf.namelist()[0]
    with zf.open(name) as f:
        has_header = not f.readline()[:1].isdigit()
    return zf.open(name), has_header


def month_data(ym):
    f, hdr = open_csv(fetch(f"{BASE}/aggTrades/{SYM}/{SYM}-aggTrades-{ym}.zip"))
    parts = []
    for ch in pd.read_csv(f, header=0 if hdr else None, names=None if hdr else AGG_COLS,
                          usecols=["price", "quantity", "transact_time", "is_buyer_maker"],
                          chunksize=1_000_000):
        ch = ch[ch["transact_time"] % 900_000 < 10_000]
        q = ch["price"] * ch["quantity"]
        maker = ch["is_buyer_maker"].astype(str).str.lower() == "true"
        parts.append(pd.DataFrame({
            "T": ch["transact_time"] // 900_000 * 900_000,
            "buy": q.where(~maker, 0.0), "sell": q.where(maker, 0.0)}))
    sig = pd.concat(parts).groupby("T")[["buy", "sell"]].sum()

    f, hdr = open_csv(fetch(f"{BASE}/klines/{SYM}/1m/{SYM}-1m-{ym}.zip"))
    k = pd.read_csv(f, header=0 if hdr else None, usecols=[0, 1])
    k.columns = ["t", "o"]
    print(f"loaded {ym}: {len(sig)} quarter-hours, {len(k)} 1m bars", flush=True)
    return sig, k


def block_t(x, ts):
    """t-stat on weekly block means, so overlapping holds are not counted as independent."""
    w = pd.Series(x).groupby(ts // (7 * 86_400_000)).mean()
    return w.mean() / (w.std(ddof=1) / np.sqrt(len(w))) if len(w) > 2 else np.nan


def analyse(sig, k):
    sig = sig.sort_index()
    px = k.drop_duplicates("t").set_index("t")["o"].sort_index()
    T = sig.index.to_numpy(dtype=np.int64)
    imb = ((sig["buy"] - sig["sell"]) / (sig["buy"] + sig["sell"])).to_numpy()
    q90 = pd.Series(np.abs(imb)).shift(1).rolling(2880, min_periods=960).quantile(0.9).to_numpy()
    year = pd.to_datetime(T, unit="ms").year.to_numpy()
    rows = []
    for delay in (1, 30):
        entry_t = T + delay * 60_000
        p0 = px.reindex(entry_t).to_numpy()
        for hours in (4, 8, 12):
            exit_t = entry_t + hours * 3_600_000
            ret = (px.reindex(exit_t).to_numpy() / p0 - 1.0) * 1e4
            for filt in ("ALL", "TOP10"):
                use = np.isfinite(ret) & np.isfinite(imb) & (imb != 0)
                if filt == "TOP10":
                    use &= np.abs(imb) > q90
                for y in sorted(set(year)):
                    m = use & (year == y)
                    if not m.any():
                        continue
                    side = np.sign(imb[m])
                    drift = np.nanmean(ret[year == y])
                    gross = side * ret[m]
                    adj = side * (ret[m] - drift)
                    free, taken = -1, []
                    for i in np.flatnonzero(m):
                        if entry_t[i] >= free:
                            taken.append(np.sign(imb[i]) * ret[i] - FEE)
                            free = exit_t[i]
                    taken = np.array(taken)
                    rows.append(dict(
                        delay=delay, hold=hours, filt=filt, year=int(y), signals=int(m.sum()),
                        long_pct=100 * (side > 0).mean(), gross=gross.mean(), adj=adj.mean(),
                        t_adj=block_t(adj, T[m]), trades=len(taken), net=taken.mean(),
                        win=100 * (taken > 0).mean()))
    return pd.DataFrame(rows)


def report(res):
    pd.set_option("display.width", 200)
    print("\nRESULTS (bps; gross/adj = all signals, net/win = one position at a time after TK10)")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\nPASS CHECK (2024, 2025, 2026)")
    passed = 0
    for key, g in res[res.year >= 2024].groupby(["delay", "hold", "filt"]):
        ok = len(g) == 3 and (g.net > 0).all() and (g.adj > FEE).all()
        passed += int(ok)
        print(key, "PASS" if ok else "fail",
              "net=" + "/".join(f"{v:+.1f}" for v in g.net),
              "adj=" + "/".join(f"{v:+.1f}" for v in g.adj))
    print(f"\nPASSED {passed} of 12 configurations")


def selftest():
    n = 400 * 96
    start = 1_672_531_200_000
    rng = np.random.default_rng(1)
    b = rng.uniform(1, 100, n)
    sig = pd.DataFrame({"buy": b, "sell": 101 - b}, index=start + np.arange(n) * 900_000)
    mins = n * 15
    k = pd.DataFrame({"t": start + np.arange(mins) * 60_000,
                      "o": 0.5 * np.exp(np.cumsum(rng.normal(0, 0.0008, mins)))})
    report(analyse(sig, k))
    print("SELFTEST_OK (random data)")


def main():
    with ProcessPoolExecutor(max_workers=3) as ex:
        out = list(ex.map(month_data, MONTHS))
    report(analyse(pd.concat([s for s, _ in out]), pd.concat([k for _, k in out])))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
