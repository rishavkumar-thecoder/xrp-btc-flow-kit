# VENUE6_PREREG — HTX (HTX_HTX6_COLLECTION_R1)

DATA-ONLY collection lane for **HTX (formerly Huobi)** using its official public bulk archive (`https://futures.htx.com/data`).
Zero strategy spend. Engine frozen (`engine/analyze_locked.py`). Sealed tail (Sep–Nov 2026) refused.

## Scope & Feeds
- Allowed months: `2026-01` through `2026-07` (**7 full UTC months**).
  - *Verified cutoff:* Live HEAD checks confirmed `2026-08-01`–`2026-08-04` return HTTP 200 and `2026-08-05`–`2026-08-19` return HTTP 404 across HTX Vision; partial August is excluded from full-month collection.
- Source host allowlist: `futures.htx.com`, `data.binance.vision` (G4b side confirmation only).
- HF upload isolation:
  - `parquet_htx_2026-0[1-7]/flow_YYYY-MM.parquet`
  - `meta/htx_collect_report_YYYY-MM.json`
- Series:
  - `BTC_spot`: `data/trades/spot/daily/BTCUSDT/BTCUSDT-trades-{d}.zip`, `data/klines/spot/daily/BTCUSDT/1min/BTCUSDT-1min-{d}.zip`
  - `XRP_spot`: `data/trades/spot/daily/XRPUSDT/XRPUSDT-trades-{d}.zip`, `data/klines/spot/daily/XRPUSDT/1min/XRPUSDT-1min-{d}.zip`
  - `BTC_perpetual`: `data/trades/linear-swap/daily/BTC-USDT/BTC-USDT-trades-{d}.zip`, `data/klines/linear-swap/daily/BTC-USDT/1min/BTC-USDT-1min-{d}.zip`
  - `XRP_perpetual`: `data/trades/linear-swap/daily/XRP-USDT/XRP-USDT-trades-{d}.zip`, `data/klines/linear-swap/daily/XRP-USDT/1min/XRP-USDT-1min-{d}.zip`

## Verified Schemas & UTC+8 Partitioning
- HTX daily ZIPs are partitioned in **UTC+8 (Beijing Time)** (e.g., `2026-01-05` begins at `1767542400` = `2026-01-04 16:00:00 UTC`).
  - Collector fetches `YYYY-MM-01` through `last_day + 1 day` (inclusive) and filters strictly to `[month_start_utc_ms, month_end_utc_ms)`.
- Spot trades (headerless 5-col): `[trade_id, ts_ms, price, base_qty, direction("buy"|"sell")]`
- Linear-swap trades (headerless 7-col): `[trade_id, ts_ms, price, contracts, base_qty, quote_usdt, direction("buy"|"sell")]`
- Spot 1m klines (headerless 7-col): `[ts_sec, open, close, high, low, quote_vol, base_vol]`
- Linear-swap 1m klines (headerless 7-col): `[ts_sec, open, close, high, low, contracts_vol, base_vol]`

## Validation Gates
- `G1_engine_sha`: verify frozen engine SHA via `seal_guard`.
- `G2_scope`: month strictly in `2026-01..2026-07`; every UTC day checked by `seal_guard`.
- `G3_allowlist`: `futures.htx.com` and `data.binance.vision` only.
- `G4_schema`: explicit column count check; explicit `buy`/`sell` strings; rare bad price/qty rows logged & dropped (`<= max(20, 0.1%/day)`).
- `G4b_side_confirm`: cross-venue taker flow imbalance correlation vs Binance Vision (`|r| >= 0.05`, `|t| >= 10`, all 4 feeds share same sign).
- `G5_grid`: exact `days * 1440` UTC 1m rows per feed.
- `G6a_candle_cmp`: vs official HTX 1m klines (`med_close_rel_err <= 1e-6`, `p999_close_rel_err <= 5e-4`, `vol_ratio_median` in `{1.0, 0.5} ± 1e-3`, `vr_spread <= 0.02`).
- `G6b_perp_spot_sanity`: `median(|spot-perp|/spot) <= 1%`.
- `G7_parquet_roundtrip`: exact 11-col `parquet_io.COLS`, `rows == days * 1440 * 4`.
