# BTC/XRP Quantum-Inspired & L2 Research Ledger

Permanent record of hypotheses, master plan, pass/fail rules, and every completed experiment.

## Standing Rules (Locked)
- **Fee tier:** **TK10** (10.0 bps round-trip taker fee, 0.05%/side) exclusively.
- **Data storage:** No bulk downloads on local PC. Use Hugging Face (`rishavkumar/xrp-btc-flow`) + GitHub Actions (`rishavkumar-thecoder/xrp-btc-flow-kit`).
- **Pass bar:** Average gross move `>= 15.0 bps` (`1.5x TK10`, i.e., **net >= +5.0 bps/trade**) on unseen out-of-sample data, non-overlapping trades, consistent across halves/years.
- **Anti-illusion rule:** Any quantum-inspired model must beat plain **Logistic Regression** on the same features (AUC / Brier / net TK10 bps), and any event-order model must beat its **shuffled-order** control.
- **Deployment gate:** Zero real money until a rule passes OOS **and** survives live paper trading.

## Why Tight Horizons Failed (Fee Math)
At TK10 (10 bps RT), assuming ~50% annualized BTC volatility, a 2-sigma signal needs roughly:
- `1m` (~7b typical move): IC `~0.72` needed (unrealistic)
- `5m` (~15b): IC `~0.32` needed
- `15m` (~27b): IC `~0.19` needed
- `1h` (~53b): IC `~0.09` needed
- `4h` (~107b): IC `~0.05` needed

Conclusion: **Look at hours-scale horizons or rare high-volatility/forced-flow events**, not 10s–1m scalps.

## Hypothesis Queue & Plan
| ID | Source | Hypothesis | Data Needed | Status | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P0** | Prior transcript | 1m taker-flow (`delta`, `imb_10m/5m/1m`, OI 3-gate, 50/150b) on XRPUSDT 2023 | Vision 1m klines | **DONE** | **FAIL** (0/6 profitable, WR 24–26% vs 30% BE, TK10 blew $100 to $0.00–$0.05) |
| **P1** | Ours | BTCUSDT 2026-07-01 WS L2 + footprint plumbing & IC audit (`10s..30m`) | Tardis HF `tardis_ws/2026-07-01/` | **DONE** | **PLUMBING OK** (10s L2 IC `+0.12`, AUC `0.61`, but `1.17b` move loses to TK10; 15m/30m single-day beta biased) |
| **H1** | Other AI #1 | Quarter-hour **first 10s** buy/sell imbalance predicts **1h / 4h / 8h / 12h** returns | Vision `aggTrades` (30 days, 2024–2026) | **DONE** | **FAIL** (flips strongly negative in `2026_OOS`: `-10.9b` to `-31.4b` gross; ALL near 0 IC, fails TK10) |
| **H2** | Other AI #2 + Ours | Forced-flow exhaustion: sharp move + one-sided taker flow + **falling OI** + absorption (fade vs continuation) | Vision 5m `klines` + `metrics` (2.5 yrs, 2024–2026) | **DONE** | **FAIL** (FADE lost `-4.1b` to `-10.7b` gross; CONT strong in 2024 then flipped negative in 2025/2026 OOS; H2b n=75 `t=0.94`, flipped in 2026) |
| **H3** | Other AI #3 | Potential wells `V(p) = -ln(vol(p))`: price lingers in deep wells and crosses thin zones faster | Vision `aggTrades` (27 valid days, H1->H2) | **DONE** | **STRUCTURAL PASS** (`51.14s` vs `34.96s` dwell, `1.843x` mean / `1.465x` median, `77.8%` of days deep > thin) |
| **H4** | Other AI Quantum #1 | Fokker-Planck / drift-diffusion first-passage `P = (1 - e^(theta*b))/(e^(-theta*a) - e^(theta*b))` vs LogReg | Vision 5m `klines` + `metrics` + `fundingRate` (2.5 yrs) | **DONE** | **FAIL** (lost to plain LogReg on Brier in 4/4 splits and AUC in 3/4 splits; neither cleared `+15b` gross consistently across 2025–2026) |
| **H5** | Other AI Quantum #2 | State-vector Hamiltonian `U = exp(-i(H0 + sum xk*Hk))` + decoherence + **event-order shuffle test** | Vision 5m `klines` + `metrics` + `fundingRate` (2.5 yrs) | **DONE** | **FAIL** (collapsed to `gamma=0.0000`, `0` trades at `th=0.55`, shuffled order beat real order in `2026_OOS`: `dAUC=-0.0043`) |
| **H6** | Ours | Hours-scale (4h–72h) funding crowding, OI build-up breakout, top-trader L/S ratio extreme | Vision 5m `klines` + `metrics` + `fundingRate` (2.5 yrs) | **DONE** | **FAIL / 1 WEAK LEAD** (`H6a` funding fade lost `-13b` to `-36b` gross = momentum signal in reverse; `H6c` L/S dead; `H6b` OI build+move **CONT** positive all 3 yrs at 4h: `+2.4b/+10.1b/+10.3b` gross, `t=+1.43`, still under `+15b` bar) |
| **H7** | Other AI #4 + Ours | L2 timing layer (XRP `book_snapshot_25` ~30 bps; BTC rebuilt `incremental_book_L2` bands `0-2, 2-5, 5-10, 10-25 bps`) | Tardis HF | **QUEUED** | Pending |

## Completed Run Log
- **Run `51423744722` (P0):** XRPUSDT 2023 full year, 50b/150b TK10 -> 0/6 profitable (`-7.37b` to `-11.92b` net/trade).
- **Run `51833309208` (Data):** Tardis `2026-07-01` `XRPUSDT`+`BTCUSDT` 5 streams -> `10/10 OK`, `536.06 MB` uploaded to `rishavkumar/xrp-btc-flow:tardis_ws/2026-07-01/`.
- **Run `51834419033` (P1):** BTCUSDT `2026-07-01` 1s audit (`40.5M` book_ticker, `5.2M` trades, `2.45M` book_snapshot_25, `1.56K` liquidations, `119.6K` derivative_ticker). Note: 25-level BTC snapshot covers only ~0.5 bps ($2.50 at $0.10 tick).
- **Run `51835933679` (H1 & H3):** `30/30` days (`2024-01` to `2026-06`), `2,880` quarter-hours.
  - **H1 = FAIL:** `4h` IC ALL `+0.0169`, `2024` `+0.0283`, `2025_OOS` `+0.0396`, `2026_OOS` **`-0.0662`**.
  - **H3 = STRUCTURAL PASS:** `27` valid days, deep-well dwell `51.14s` vs thin-zone `34.96s` (`1.843x` mean / `1.465x` median, `77.8%` days deep > thin).
- **Run `51838789183` (H2 & H6):** `262,656` 5m bars (`2024-01-01` to `2026-06-30`), `912/912` metrics days, `2,736` funding rows.
  - **H2a Forced-Flow FADE:** FAIL (`-4.1b` to `-10.7b` gross, `-14.1b` to `-20.7b` net TK10).
  - **H2a Forced-Flow CONT:** FAIL (2024 `+26.9b` at 4h `t=+2.72`, flipped to `-4.6b` in 2025 and `-0.5b` in 2026).
  - **H2b + Absorption:** FAIL (small n=75–94, `|t|<=1.02`, 24h CONT flipped `-9.7b` in 2026).
  - **H6a Funding Extreme (`|z30d|>=2`) FADE:** FAIL — strongly **negative** all horizons (`-13.2b` 8h, `-30.4b` 24h, `-35.9b` 72h gross), meaning extreme funding behaved as *momentum* in 2024–2025!
  - **H6b OI Build (`>=+1%` 4h) + Move (`>=100b` 4h) CONT:** **Weak lead** — positive gross in all 3 years at `4h` (`n=963`, ALL `+6.3b` gross / `-3.7b` net `t=+1.43`; `2024 +2.4b`, `2025_OOS +10.1b`, `2026_OOS +10.3b`), still under `+15b` gross bar. `24h` ALL `+14.5b` gross / `+4.5b` net (`t=+1.19`), but 2025 dipped `-14.4b`.
  - **H6c Top-Trader L/S Extreme (`|z|>=2`):** FAIL (`+0.2b` to `+6.8b` gross, `t<=0.70`).
- **Run `51840617584` (H4 & H5, commit `a1d9adf`, job `160270284052`, artifact `17869144762`):** `262,656` 5m bars (`2024` train -> `2025_OOS` / `2026_OOS`), TK10 = `10.0 bps` RT.
  - **H4 (Fokker-Planck vs LogReg) = FAIL:**
    - `a100b_12h`: `2025_OOS` LR `AUC=0.5326 Brier=0.2494` vs FP `AUC=0.5233 Brier=0.2620`; `2026_OOS` LR `AUC=0.5434 Brier=0.2504` vs FP `AUC=0.5336 Brier=0.2621`. Best FP cell was `2026_OOS th=0.60`: `+10.3b` gross / `+0.3b` net (`t=+2.30`), but `2025_OOS` was only `+3.1b` gross / `-6.9b` net (`t=+0.99`).
    - `a150b_24h`: `2025_OOS` LR `AUC=0.5253 Brier=0.2506` vs FP `AUC=0.5260 Brier=0.2653`; `2026_OOS` LR `AUC=0.5501 Brier=0.2508` vs FP `AUC=0.5435 Brier=0.2642`. LR `th=0.55` hit `+14.9b` gross / `+5.0b` net in `2026_OOS` (`t=+1.93`) but lost `-2.8b` gross / `-12.8b` net in `2025_OOS` (`t=-0.51`).
  - **H5 (State-Vector Hamiltonian + Decoherence + Shuffle Test) = FAIL:**
    - Optimizer collapsed decoherence retention to `gamma=0.0000` (erasing earlier history inside the 1h window).
    - `2024_TRAIN`: LR `0.5294` | H5_REAL `0.5061` | H5_SHUF `0.5019` (`dAUC=+0.0042`).
    - `2025_OOS`: LR `0.5033` | H5_REAL `0.5087` | H5_SHUF `0.5073` (`dAUC=+0.0014`).
    - `2026_OOS`: LR `0.5163` | H5_REAL `0.5132` | H5_SHUF `0.5175` (**`dAUC=-0.0043`** — shuffled order beat real order!).
    - `0` trades triggered at `th=0.55` in every split.
