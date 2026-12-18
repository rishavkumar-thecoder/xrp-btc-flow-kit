# BIG_EXTRA_R1 — Six-exchange available-source replay (306 configurations)

**Status:** user-authorized exploratory historical replay. No promotion or certification.

## Purpose and scope

Evaluate the original **306 BIG_EXTRA_R1 configurations** on a six-exchange BTC/XRP flow panel for the complete January–August 2026 UTC calendar (243 dates). Compare the pooled panel against a Binance-only control on the identical dates.

Venues: **Binance, Bybit, OKX, KuCoin, Gate.io and HTX**. Logical feeds: BTC Spot, BTC Perpetual, XRP Spot and XRP Perpetual.

The user explicitly instructed that HTX's existing gaps should remain gaps and that the replay should proceed without trying to repair or backfill them. The implementation therefore uses each actual venue/feed/day observation when present and omits unavailable or quarantined observations only from the affected feed's sum. Other venues continue contributing on the same date.

## Missing-data contract — no imputation

- The calendar remains all 243 UTC dates from 2026-01-01 through 2026-08-31.
- HTX has all four feeds only through 2026-08-03. From 2026-08-04 through 2026-08-31, HTX contributes no data to any feed; the other five exchanges remain in the sum.
- HTX BTC/XRP Perpetual are omitted on 2026-04-26 and 2026-04-27 because the official kline anchor is unavailable (UNVERIFIED), and on 2026-05-26 and 2026-05-27 because the underlying archive files are absent (QUARANTINED). HTX Spot observations remain included on those dates.
- OKX XRP Perpetual is omitted on 2026-02-07 and 2026-03-28, the two dates quarantined by its source audit. OKX's other three feed observations remain included on those dates.
- No synthetic venue data, forward-fill, zero-volume candle, inferred buy/sell split, or alternate venue substitution is created. A feed's daily contributor list and contributor count are recorded explicitly. The Binance reference feed is mandatory, so each logical feed retains real observations from other available sources.
- All six venue datasets remain separate source inputs; the panel aggregates only quote-volume buy/sell flow, not candles or trades across exchanges.

## Aggregation and frozen strategy

For each minute and logical feed:

`buy_usd = Σ available venues taker_buy_quote_volume`

`sell_usd = Σ available venues max(quote_volume − taker_buy_quote_volume, 0)`

All included instruments are USDT-quoted and retain the existing identity USDT→USD conversion. Source membership is allowed to vary only where the sealed venue reports show a gap or quarantine; the exact per-feed member list is saved.

Everything else remains frozen:
- Engine SHA-256: `1dc8ca7eb15ddc0afb8458d0e028abaa69eef094cfb0e51f17727a308a0beea6`.
- Original BIG_EXTRA_R1 grid and all 306 configurations: 35 audit-axis/stop/direction rows, 9 tightening rows, 220 R4 variants, 42 R5 variants.
- BUY/SELL, signal windows, K, thresholds, stops, exit logic, and next-minute execution logic are unchanged.
- Execution OHLC remains Binance XRP-perpetual reference OHLC, matching the existing study. Cross-venue signal vs Binance execution basis risk is disclosed.
- Fees remain Net13 = 2.6 bps round-trip and Net50 = 10.0 bps round-trip.
- **C4 is not used**; it remains retired.

## Explicit HTX BTC Spot caveat

HTX BTC Spot volume magnitude is known to be incomplete relative to official candle volume (historical tape/kline median ratio reported between 0.337 and 0.932). The source audit previously recommended price/direction-only use. The user has explicitly instructed that HTX be included and the run proceed; therefore HTX BTC Spot quote-volume buy/sell is included exactly as published on available dates. This can bias the six-exchange BTC Spot flow sum downward and must be considered when interpreting results. It is not silently corrected, scaled or excluded.

Other known source caveats remain disclosed: Gate.io has no official 2026 spot kline archive; some Gate/KuCoin XRP Spot side-confirmation correlations are weak in individual months.

## Gates

1. Verify engine, config, grid, fixture and module hashes before replay.
2. Offline tests verify the 243-day calendar, feed-specific gap behavior, all-six source sum, Binance-only same-date control, strict 1,440-minute timestamps, duplicate rejection and C4 absence.
3. Run the original Binance-only August reproduction gate against all 306 stored fixture rows.
4. Probe a date using both pooled and Binance-only panels to estimate runtime and validate contributor counts.
5. Run all 306 rows on all 243 days for the six-venue available-source panel.
6. Run the identical all-306 replay on Binance-only using the same 243-date calendar.
7. Compare row-by-row paired metrics and source coverage, save checksums, and read artifacts back before reporting.

The replay writes results to GitHub Actions artifacts only. It does not write canonical Hugging Face prefixes, change source Parquets, alter the original baseline, change paper/live state, or access order/account endpoints.

## Evidence status

January–August 2026 is historical and already spent for Binance BIG_EXTRA_R1 strategy selection. The new venue observations have not previously been used for strategy selection, but this is a retrospective, multi-configuration exploratory study; the pooled panel is not out-of-sample validation. No strategy is promoted or authorized for paper/live deployment by this replay.

## Amendment R1 — Match the original Python runtime; strict fixtures retained

Two August-only Binance reproduction attempts stopped at the audit-axis fixture gate under Python 3.11: one showed a 0.01-bps `gross_total` difference, and the next showed a 0.02-bps difference. Neither produced an accepted artifact, and the six-venue full replay was not started.

Rather than broadening the tolerance, the runner is now aligned to **Python 3.12**, matching the existing BIG_EXTRA_R1 workflow runtime. Exact August fixture comparisons have been restored for audit-axis and tightening rows; integer/discrete fields and every float aggregate must reproduce exactly. R4/R5 retain their original comparator implementation. No engine, configuration, strategy, panel, fee, or data rule changes.

Failed attempts are recorded as `50357126313` and `50358174592`. Both passed local/remote pre-data checks and then failed the August fixture gate under Python 3.11. Neither is treated as a successful equivalence result. A fresh Python 3.12 equivalence dispatch must pass before either full 243-day panel is run.

## Amendment R2 — Zero-trade exit-variant summary handling

The January 5 pooled panel loaded all six venue Parquets and built the four logical feeds successfully. The probe then stopped during R4 result packing because a configuration had zero trades and the existing R4 summary correctly reported `win_rate_gross = null`; the frozen BIG_EXTRA packer attempted `float(null)`.

The isolated runner now normalizes that field to **0.0 only when the corresponding trade count is exactly zero**. A non-empty trade set with a null win rate still fails closed. Trade count, gross/net PnL, signal masks, entry/exit behavior, execution prices and fees are unchanged. The frozen original `big_extra_study.py` module is not modified. The probe logs contributor counts by each feed after panel construction.

Failed probe: `50359701902`. It passed the 38 six-venue tests, 9 BIG_EXTRA regression tests, and frozen-engine self-test; it then loaded all six January venue files and stopped only in zero-trade summary packaging. The six-venue full replay remains unstarted pending a successful rerun of the probe.


## R3 — Trade-level export instrumentation (audit-only)

The full result JSON stores one aggregate and 243 daily rows per configuration but not individual trade records. A separate audit mode now captures the simulator's existing trade objects while replaying the exact same 306-row universe. It does not change signal masks, entries, exits, fees, engine code, grid, panel aggregation or execution reference.

- Each exported row is keyed by configuration, UTC date, signal minute, entry minute and side.
- Fields retain original signal/entry/exit minute indices and UTC times, side, gross bps, reason, hold, entry/exit prices, and for R4/R5 the corresponding original-engine trade outcome plus per-trade exit delta.
- Context features are calculated at the signal minute using only completed bars: four-feed directional flow rates for each configured window, weakest feed/window, margin over threshold, BTC-vs-XRP/spot-vs-perpetual rate structure, recent XRP-perp returns/ranges, UTC hour and per-feed venue counts.
- Pre-exit MFE/MAE use completed bars strictly before the exit candle. The exit candle is excluded because 1m OHLC cannot establish intrabar ordering.
- tradeprobe exports one day first; audit exports full Jan–Aug. Parquet only; no changes to canonical HF data or prior result artifacts.

This is diagnostic instrumentation, not a strategy modification. R4/R5 rows are fixed-entry OHLC exit proxies, and the same trade idea appears under multiple exit variants by design.

## R4 — Trade-ledger reconciliation at daily granularity

The first 243-day pooled ledger export replayed the 306 configurations but stopped on a cumulative gross difference of 0.04 bps for one row. This came from summing 3-decimal trade PnLs across all days and comparing directly with a production aggregate formed from 2-decimal daily totals. The trade count matched; no ledger was accepted.

The collector now validates every configuration-day pair individually: exact trade count and rounded daily gross (0.011-bps tolerance), then verifies the sum of the packed daily gross values matches the packed aggregate. This is stricter and more informative than a single aggregate comparison; it does not widen tolerance or modify strategy behavior.

Failed pooled audit attempt: run 50370307949. Re-dispatch after this change is required for both pooled and Binance-only ledgers.