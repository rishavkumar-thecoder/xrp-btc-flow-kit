# VENUE4_PREREG — Gate.io Collection Lane (`GATE_GATE4_COLLECTION_R1`)

Date: 2026-12-18
Worktree: `payload_venue4` (branch: `venue4-gate-collection`, branched from `origin/main` at `ffbe272`)
Repository: `rishavkumar-thecoder/xrp-btc-flow-kit`
HF Dataset: `rishavkumar/xrp-btc-flow`

## Scope & Isolation
- Collect 8 months (`2026-01` through `2026-08`, 243 days) of Gate.io spot and USDT-perpetual trade data for BTC and XRP:
  - `BTC_spot_trades`: `https://download.gatedata.org/spot/deals/{ym}/BTC_USDT-{ym}.csv.gz`
  - `XRP_spot_trades`: `https://download.gatedata.org/spot/deals/{ym}/XRP_USDT-{ym}.csv.gz`
  - `BTC_perp_trades`: `https://download.gatedata.org/futures_usdt/trades/{ym}/BTC_USDT-{ym}.csv.gz`
  - `XRP_perp_trades`: `https://download.gatedata.org/futures_usdt/trades/{ym}/XRP_USDT-{ym}.csv.gz`
- Official perpetual 1m candles for validation (`G6a`):
  - `BTC_perp_c1m`: `https://download.gatedata.org/futures_usdt/candlesticks_1m/{ym}/BTC_USDT-{ym}.csv.gz`
  - `XRP_perp_c1m`: `https://download.gatedata.org/futures_usdt/candlesticks_1m/{ym}/XRP_USDT-{ym}.csv.gz`
- Total raw archive size across 8 months (HEAD census, 48/48 HTTP 200): ~2.89 GB (`BTC_spot_trades` 706.4 MB, `XRP_spot_trades` 112.5 MB, `BTC_perp_trades` 1,773.8 MB, `XRP_perp_trades` 286.4 MB, `BTC_perp_c1m` 5.7 MB, `XRP_perp_c1m` 3.9 MB).
- Strict HF isolation: uploads go ONLY to `parquet_gate_YYYY-MM` (regex `^parquet_gate_2026-0[1-8]$`) and `meta/gate_collect_report_YYYY-MM.json`.
- Zero edits to existing BN4/BY4/OX4 files, frozen strategy locks (`H_A`–`H_D`), `forward/` (`2026-12-14 → 2027-01-12`), or the sealed Sep–Nov 2026 tail.
- Zero strategy evaluation / parameter spend in this lane.

## Known Source Limitation (Spot Candles)
- Gate.io does not publish 2026 spot kline archives (`BTC_spot_c1m`, `BTC_spot_c5m`, `XRP_spot_c5m` returned HTTP 404 across all 8 months).
- Accordingly, spot feeds are validated via `G4b` (Binance Vision side/direction sanity check) and `G6b` (`spot ~ perp` close parity), while perpetual feeds use official `candlesticks_1m` (`G6a`).

## Gate Sequence
1. Land only the 4 new Gate.io files (`VENUE4_PREREG.md`, `kit/gate_collect.py`, `kit/gate_expected_sizes.json`, `.github/workflows/gate_collect.yml`) on `venue4-gate-collection` and `main` (LF endings).
2. Run `gate_collect.yml` with `month=2026-01`, `probe_only=true`, download report artifact, and verify actual CSV header/column mapping.
3. Run `month=2026-01`, `probe_only=false` to verify G1–G7 and HF upload to `parquet_gate_2026-01`.
4. Dispatch `2026-02` through `2026-08` and verify each run's report and HF prefix.
