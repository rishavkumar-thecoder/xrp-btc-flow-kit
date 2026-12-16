# xrp-btc-flow-kit

Frozen BTC/XRP taker-flow research kit. **Cloud collects, cloud tests, laptop gets results only.**

No orders. No exchange API keys. Public market data only. Nothing here can place a trade:
`kit/seal_guard.py` blocks every order/user endpoint and every non-market-data host before a
socket is opened.

## Architecture (100% free, no credit card anywhere)

```
STAGE 1  collect.yml   GitHub Actions runner  ->  data.binance.vision 1m kline zips
                       -> day folders -> parquet -> Hugging Face PRIVATE dataset (100 GB free)
STAGE 2  backtest.yml  GitHub Actions runner  <-  parquet from HF
                       -> frozen engine, 16-cell focus set -> results.json (~0.4 MB) -> you
STAGE 3  recorder_app.py  Render free web service (Singapore): REST T+1 forward recorder
                       -> HF forward/ prefix (separate from teacher parquet/), self-healing
                       on restart, /healthz keepalive via cron-job.org every 10 min
```

Market data never touches the laptop. Code up ~90 KB, results down ~0.4 MB.

**Teacher corpus = ONE month (Aug-2026), by user instruction.** `collect` is manual-dispatch
only; `backtest` has no cron (the month is already INSPECTED/SPENT for the 16 focus cells).
The recorder writes ONLY under `forward/` — forward days are UNSPENT and never enter the
teacher backtest (which pulls `parquet/` only).

## Run it

1. Repo **Settings → Secrets and variables → Actions** → secret `HF_TOKEN` (Hugging Face *write* token).
   Optional variable `HF_DATASET` (default `rishavkumar/xrp-btc-flow`).
   Optional secrets `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` for push summaries.
2. **Actions → collect → Run workflow** → `month_from=2026-08`, `month_to=2026-08`.
   This also runs the Dec 02–12 lineage gate first.
3. **Actions → backtest → Run workflow** → `month=2026-08`.
4. Download the `summary` artifact (a few KB) or `results` (~0.4 MB).

## The discipline that travels with the compute

* `engine/analyze_locked.py` is hash-checked against `kit/host_config.json` on every run
  (`1dc8ca7e…beea6`). Constants W10/K1/TH0.05/STOP0.006/LO10 are asserted before **and** after compute.
* **Teacher window ≤ 2026-08-31.** Sealed tail **2026-09-01 … 2026-11-30** is *refused in code*
  without a one-shot marker. Dec 01–12 are spent.
* **Focus set = 16 pre-declared cells**, never a 500-cell argmax. More cells × more days = more mining.
* Every result carries: labels, day list, spent flags, both fee levels (2.6 / 10.0 bps round-trip),
  exposure-matched passive benchmark, trade concentration, engine + config hashes.
* **Cloud ≠ evidence.** Spent days stay spent on someone else's server.

## Lineage disclosure

Flow is `buy$ = taker_buy_quote_volume`, `sell$ = quote_volume − taker_buy_quote_volume` from
Binance 1m klines, identity USDT→USD FX (R is scale-invariant per feed). This is a **kline-derived
proxy** for the trade-derived local panels. `kit/fidelity_gate.py` compares Dec 02–12 against
published anchors (`kit/anchors.json`) and stamps `LINEAGE_EXACT` or
`KLINE_LINEAGE_DIFFERS_FROM_PUBLISHED`. Never pool the two silently.

Binance-only (4 feeds) is **not** the 16-feed committee. Multi-venue expansion is a separate step.

## Files

| file | role |
|---|---|
| `kit/seal_guard.py` | engine hash, teacher/tail seal, host allowlist, no-order guard |
| `kit/panel.py` | klines → day-folder schema; portable loader |
| `kit/fetch_vision.py` | monthly zips (bulk teacher) |
| `kit/fetch_daily.py` | daily zips (anchor block / incomplete months) |
| `kit/collect.py` | stage-1 orchestrator → parquet |
| `kit/parquet_io.py` | lossless kline ↔ parquet |
| `kit/hf_store.py` | HF private dataset push/pull |
| `kit/run_study.py` | frozen focus-set tester + rubric |
| `kit/fidelity_gate.py` | cloud vs published anchors |
| `kit/selftest_offline.py` | offline guards selftest |
| `kit/notify.py` | optional Telegram summary |
| `kit/collector.py` | forward recorder fetch primitives (no orders, no keys) |
| `kit/recorder_app.py` | STAGE 3 Render web service: /healthz /status /probe + daily harvest→HF |
| `kit/requirements-render.txt` | Render build deps |
| `render.yaml` | Render blueprint (free, Singapore, /healthz) |
| `kit/serve_results.py` | read-only results API (VM route; not used on Render) |
