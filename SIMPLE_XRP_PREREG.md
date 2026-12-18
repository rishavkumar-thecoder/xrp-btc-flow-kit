# SIMPLE_XRP_PREREG — single-feed XRP-perp w10 K3 TH5, fixed stop 30 bps (Binance, Jan–Aug 2026)

**Lane:** `simple-xrp-w10k3` (this AI). Written 2026-12-19 BEFORE dispatch. Descriptive teacher-side test.
**User spec (verbatim intent):** single 10-minute window, k=3, theta=5, fixed stop-loss 30 bps instead of 60,
Binance-only data, XRP perpetual ONLY — no four-feed unanimity, no multi-exchange pooling — Jan through Aug.

## 1. Exact strategy semantics (frozen engine conventions, nothing else changed)
- Signal feed: Binance XRP-perp minute taker flow. `buy = taker_buy_quote_volume`,
  `sell = max(quote_volume − taker_buy_quote_volume, 0)` (identity USDT→USD FX; ratio is scale-invariant).
- `ratio = (rollsum(buy,10) − rollsum(sell,10)) / (rollsum(buy,10) + rollsum(sell,10))` (frozen `A.ratio`).
- `rate = ratio[t] − ratio[t−3]` (frozen `A.lagdiff`, k=3). Threshold θ=0.05 (=TH5), STRICT `>` / `<`,
  finite-guarded (frozen `A.masks` on an (N,1) array — single feed = degenerate unanimity).
- Entries: fresh edges only (`A.fresh`), next minute OPEN. Short priority if both (impossible at θ>0).
  First 10 minutes of each UTC day skipped (frozen LO=10). One position at a time.
- Exits (frozen `sim` order): intrabar fixed stop checked FIRST (gap-protected fill: long `min(sp,O[j])`,
  short `max(sp,O[j])`), then opposite-signal raw mask → exit at NEXT open, else day-end close.
  Re-entry allowed from `exit+1` (frozen `t=xb+1`). Side = both.
- Execution prices: Binance XRP-perp 1m reference O/H/L/C (same instrument as the signal feed).
  Zero slippage, zero funding (disclosed limitation, same as all prior lanes).
- Fees: net13 = gross − 2.6 bps/trade; net50 = gross − 10.0 bps/trade (frozen round-trip conventions).

## 2. Arms (all pre-registered; PRIMARY = A; no argmax, no promotion)
| Arm | Feed | w | k | θ | Stop | Role |
|---|---|---|---|---|---|---|
| **A_xrpp_sl30** | XRP-perp only | 10 | 3 | 0.05 | **30 bps** | **PRIMARY — the user's request** |
| B_xrpp_sl60 | XRP-perp only | 10 | 3 | 0.05 | 60 bps | stop control (isolates the stop change) |
| C_bn4_k3_sl60 | all 4 BN feeds | 10 | 3 | 0.05 | 60 bps | feedset reference (isolates unanimity) |
| D_bn4_k1_sl60 | all 4 BN feeds | 10 | 1 | 0.05 | 60 bps | frozen baseline anchor S10_K1_TH5 (isolates K) |

Long/short splits, monthly net13, exit-reason counts, hold stats, Sharpe (daily net13, √365),
ex-best-day/trade, DD, fee stress = descriptive reporting on every arm. No selection across arms.

## 3. Data + mask
- BN4 HF parquet, proven prefixes only: `parquet_2026-01..06`, `parquet_july` (Jul), `parquet` (Aug);
  exactly one parquet per prefix (fail-closed `_pick_one`), A2 transient-HF retry (429/5xx only).
- **All 243 days 2026-01-01..2026-08-31** (Binance 8/8 clean; `load_month` fails closed unless
  every feed has exactly 1440 rows/day). Teacher range only; sealed tail / forward never touched.

## 4. Proof gates (fail-closed, before any result is accepted)
1. Engine sha256 `1dc8ca7e…` + constants gate BEFORE and AFTER compute (`seal_guard`).
2. `sim_stop` is the frozen `sim` body with STOP parameterized — proven **byte-identical** to `A.sim`
   at stop=0.006 on 30 synthetic days (778 trades) offline, AND on **every real day** vs both `A.sim`
   and `run_study.sim_cell` on the single-feed panel (cloud gate; any divergence aborts).
3. 13/13 offline adversarial tests: stop-30 exact fill, gap protection both sides, stop-before-signal,
   next-open signal exit, re-entry exit+1, LO skip, strict threshold, NaN guard, fresh edges,
   resolver 0/2-parquet rejection, wiring==sim_cell, no constant mutation, 243-day mask.

## 5. Spend accounting
- Binance Jan–Aug is an **already-SPENT** layer (Aug mined; Jan–Jul anchors). This test adds **zero
  pristine-layer spend**. Bybit/OKX/KuCoin/Gate/HTX not read. H_A/H_D untouched.
  Forward Dec14→Jan12 recorder untouched. Sep–Nov tail not touched by this lane.
- Laptop market-data bytes: 0 (cloud compute; only JSON reports/trade rows return).

## 6. Multiplicity / interpretation
One primary hypothesis + 3 decomposition references, not a grid. Output is **descriptive**; nothing
is certified. If arm A looks good it is a hypothesis requiring its own untouched window — it may
NOT enter the locked forward arms (ctrl/be_50/vol_stop_12x on T5+S60 stay frozen).

## 7. Parallel-lane disclosure (not modified by me)
The other AI committed the same intent as `s10_xrpperp_sl30.yml` (6365eb0) and run **50385295443
FAILED**: `404 parquet/flow_2026-01.parquet` — that HF layout does not exist (proven BN4 layout is
§3). Their inline sim also deviates from frozen semantics: inclusive thresholds (`>=`/`<=`), no
finite guard, no LO skip, `t=xb` re-entry (allows same-bar re-entry the frozen engine forbids),
NaN-tolerant gaps. Zero compute/spend occurred there. My lane is the frozen-faithful implementation;
their files are untouched.
