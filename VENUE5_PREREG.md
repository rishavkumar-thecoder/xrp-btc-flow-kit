# VENUE5_PREREG — KuCoin Collection Lane (`KUCOIN_KUCOIN5_COLLECTION_R1`)

Date: 2026-12-18
Worktree: `payload_venue5` (branch: `venue5-kucoin-collection`, branched from `origin/main` at `155f592`)
Repository: `rishavkumar-thecoder/xrp-btc-flow-kit`
HF Dataset: `rishavkumar/xrp-btc-flow`

## Scope & Isolation
- Collect 8 months (`2026-01` through `2026-08`, 243 days) of KuCoin spot and USDT-perpetual trade data + official 1m klines for BTC and XRP from `https://historical-data.kucoin.com`:
  - `BTC_spot_trades`: `data/spot/daily/trades/BTCUSDT/BTCUSDT-trades-{YYYY-MM-DD}.zip`
  - `XRP_spot_trades`: `data/spot/daily/trades/XRPUSDT/XRPUSDT-trades-{YYYY-MM-DD}.zip`
  - `BTC_perp_trades`: `data/futures/daily/trades/BTCUSDTM/BTCUSDTM-trades-{YYYY-MM-DD}.zip`
  - `XRP_perp_trades`: `data/futures/daily/trades/XRPUSDTM/XRPUSDTM-trades-{YYYY-MM-DD}.zip`
  - `BTC_spot_1m`: `data/spot/daily/klines/BTCUSDT/1m/BTCUSDT-1m-{YYYY-MM-DD}.zip`
  - `XRP_spot_1m`: `data/spot/daily/klines/XRPUSDT/1m/XRPUSDT-1m-{YYYY-MM-DD}.zip`
  - `BTC_perp_1m`: `data/futures/daily/klines/BTCUSDTM/1m/BTCUSDTM-1m-{YYYY-MM-DD}.zip`
  - `XRP_perp_1m`: `data/futures/daily/klines/XRPUSDTM/1m/XRPUSDTM-1m-{YYYY-MM-DD}.zip`
- Sample HEAD census (`01` & `15` of every month Jan–Aug 2026): **128/128 HTTP 200**, zero missing files, estimated **~1.35 GB** total across all 243 days × 8 series.
- Strict HF isolation: uploads go ONLY to `parquet_kucoin_YYYY-MM` (regex `^parquet_kucoin_2026-0[1-8]$`) and `meta/kucoin_collect_report_YYYY-MM.json`.
- Zero edits to existing BN4/BY4/OX4/GATE4 files, frozen strategy locks (`H_A`–`H_D`), `forward/` (`2026-12-14 → 2027-01-12`), or the sealed Sep–Nov 2026 tail.
- Zero strategy evaluation / parameter spend in this lane.

## Gate Sequence
1. Run `kucoin_collect.yml` with `month=2026-01`, `probe_only=true` (probes `2026-01-05` trade + kline CSV headers/layouts).
2. Run `month=2026-01`, `probe_only=false` to verify G1–G7 (official 1m kline parity on ALL 4 feeds + `G4b` cross-venue taker buy/sell direction confirmation vs. Binance Vision) and HF upload to `parquet_kucoin_2026-01`.
3. Dispatch `2026-02` through `2026-08` and verify each report and HF prefix.
