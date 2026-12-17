# BYBIT_BY4_COLLECTION_R1 — PRE-REGISTRATION (DATA-ONLY LANE)

Sealed by commit timestamp BEFORE any dispatch. User approval: "yes continue" (Bybit confirmed).

## What this is
A **feed extension, not a strategy test**. Collect Bybit's official trade archives for
BTCUSDT + XRPUSDT, spot + linear perp ("BY4", a mirror of BN4), Jan–Aug 2026 (243 days),
reconstruct Binance-schema 1-minute klines (parquet_io.COLS, 11 columns, keyed
(asset, market) with market ∈ {spot, perpetual}), and store them in isolated HF prefixes.
**ZERO strategies are run on this data in this lane.** It is registered UNSPENT — a future
pre-registered venue-panel one-shot decides how (or whether) it is tested.

## Sources (live-verified present for every Jan–Aug 2026 day/month)
- Perp trades, DAILY: `https://public.bybit.com/trading/{SYM}/{SYM}{YYYY-MM-DD}.csv.gz`
- Spot trades, MONTHLY: `https://public.bybit.com/spot/{SYM}/{SYM}-{YYYY-MM}.csv.gz`
- Independent cross-check: Bybit v5 REST `market/kline` (category linear/spot, interval 1).

## Lineage tier — HONEST LABEL
Bybit publishes **no CHECKSUM files**. Tier = `HASHLOCKED_AT_DOWNLOAD + REST_XCHECK`:
sha256 of every source zip locked at download; every reconstructed day-feed compared to
independent REST klines on **all 1440 minutes** (traded-minute set equality + OHLC rel
1e-9 + volume/turnover rel 1e-6). This is **below** Binance Vision's LINEAGE_EXACT and is
labeled as such everywhere. Notarial-strength lineage is not claimed.

## Reconstruction rules (deterministic, order-safe)
minute = floor(ts_ms/60000); open/close = price at min/max (timestamp, global row idx);
high/low = extremes; volume = Σqty; quote_volume = Σqty·price; trade_count = n;
taker_buy_* = same sums restricted to taker side Buy. Empty minutes: OHLC = previous
close, volumes 0 (Binance convention); leading empty minutes seeded with first traded
open, counted and reported. Perp `foreignNotional` cross-checked vs Σqty·price (rel 1e-6).

## Gates (fail-closed, in-job before any HF push)
G1 engine sha256 == 1dc8ca7e… (frozen engine untouched) · G2 lane scope: 2026-01-01..2026-08-31
only, sealed tail refused · G3 host allowlist {public.bybit.com, www.public.bybit.com,
api.bybit.com} on every URL AND every redirect; order/user endpoints forbidden · G4 CSV
schema/symbol/side/window validation · G5 exactly 1440 clean minutes/day/feed · G6 REST
full-coverage cross-check · G7 parquet round-trip equality + sha256. Offline unit tests
(12) run in-job before any network.

## Spend accounting
Jan–Aug BN4 strategy-spend is unchanged. BY4 is a NEW feed layer: **UNSPENT** on arrival.
No census, no screen, no challenger is evaluated here. Forward Dec-14→Jan-12 untouched.
Recorder untouched. Engine frozen.

## Bandwidth plan
All market bytes stay on GitHub runners. Raw zips deleted after aggregation (disk safety).
Parquet → HF private dataset, prefix `parquet_bybit_YYYY-MM` (regex-guarded; canonical
`parquet/` and `parquet_july/` can never be written by this lane). Laptop downloads ONLY
the per-run report JSON (~10–100 KB each).

## Execution order (one-shot discipline)
1. Commit + push this prereg + kit + workflow (seal).
2. Cheap probe: 2026-01-01, all 4 feeds, full gates, NO HF push. Verify report.
3. Only on probe PASS: 8 monthly runs (parallel), each gated, each pushed to its own prefix.
4. Driver is idempotent (run-ids captured in bybit_status_own.json), NO auto-retry on failure.
5. Ledger entry + UNSPENT registration. Any later testing = separate pre-registration.

## Known honest caveats
- Day folders are NOT written (panel.build_day hardcodes binance venue labels); parquet-only.
  A venue-aware loader is a concern of the FUTURE testing lane, disclosed here, not hidden.
- REST kline retention for Jan 2026 is assumed available; if the probe shows otherwise the
  lane STOPS and the cross-check design is revisited openly before any full-month dispatch.
- Spot archive layout is header-sniffed fail-closed; unknown layouts stop the lane.
