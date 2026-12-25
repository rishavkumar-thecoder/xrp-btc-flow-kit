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
| **H5** | Other AI Quantum #2 | State-vector Hamiltonian `U = exp(-i(H0 + sum xk*Hk))` + decoherence + **event-order shuffle test** | Vision 5m `klines` + `metrics` + `fundingRate` (2.5 yrs) | **DONE** | **FAIL** (collapsed to `gamma=0.0000`, `0` trades at `th=0.55`, shuffled order beat real order in 2026_OOS: `dAUC=-0.0043`) |
| **H6** | Ours | Hours-scale (4h–72h) funding crowding, OI build-up breakout, top-trader L/S ratio extreme | Vision 5m `klines` + `metrics` + `fundingRate` (2.5 yrs) | **DONE** | **FAIL / 1 STRONG LEAD** (see **H6-FOLLOW** below) |
| **H6-FOLLOW** | Ours | Cross-asset **BTC + XRP** funding momentum (`FOLLOW`), **OI build + move CONT vs No-OI control**, funding-aligned combo | Vision 5m (2.5 yrs, BTC + XRP) | **DONE** | **STRONG LEAD (H6b OI Build)** — beat No-OI control on **both BTC & XRP** at `4h`/`24h`, **3/3 years positive**; still `t=1.20–1.84` (< 2.0) |
| **H7** | Other AI #4 + Ours | L2 timing layer (XRP `book_snapshot_25` ~30 bps; BTC rebuilt `incremental_book_L2` bands `0-2, 2-5, 5-10, 10-25 bps`) | Tardis HF | **QUEUED** | Pending |

## Completed Run Log
- **Run `51423744722` (P0):** XRPUSDT 2023 full year, 50b/150b TK10 -> 0/6 profitable (`-7.37b` to `-11.92b` net/trade).
- **Run `51833309208` (Data):** Tardis `2026-07-01` `XRPUSDT`+`BTCUSDT` 5 streams -> `10/10 OK`, `536.06 MB` uploaded to `rishavkumar/xrp-btc-flow:tardis_ws/2026-07-01/`.
- **Run `51834419033` (P1):** BTCUSDT `2026-07-01` 1s audit (`40.5M` book_ticker, `5.2M` trades, `2.45M` book_snapshot_25, `1.56K` liquidations, `119.6K` derivative_ticker). Note: 25-level BTC snapshot covers only ~0.5 bps ($2.50 at $0.10 tick).
- **Run `51835933679` (H1 & H3):** `30/30` days (`2024-01` to `2026-06`), `2,880` quarter-hours.
  - **H1 = FAIL:** `4h` IC ALL `+0.0169`, `2024` `+0.0283`, `2025_OOS` `+0.0396`, `2026_OOS` **`-0.0662`**.
  - **H3 = STRUCTURAL PASS:** `27` valid days, deep-well dwell `51.14s` vs thin-zone `34.96s` (`1.843x` mean / `1.465x` median, `77.8%` days deep > thin).
- **Run `51838789183` (H2 & H6):** `262,656` 5m bars (`2024-01-01` to `2026-06-30`), `912/912` metrics days, `2,736` funding rows.
  - **H2a/H2b:** FAIL. **H6a FADE:** FAIL (`-13.2b` to `-35.9b` gross). **H6c L/S:** FAIL (`t<=0.70`).
- **Run `51840617584` (H4 & H5, commit `a1d9adf`):** `262,656` 5m bars, `2024` train -> `2025_OOS` / `2026_OOS`, TK10.
  - **H4 (Fokker-Planck vs LogReg) = FAIL:** LogReg beat FP on Brier in 4/4 splits and AUC in 3/4 splits.
  - **H5 (State-Vector Hamiltonian + Shuffle) = FAIL:** `gamma=0.0000`, `0` trades at `th=0.55`, shuffled beat real in `2026_OOS` (`dAUC=-0.0043`).
- **Run `51841140106` (H6-FOLLOW BTC + XRP, commit `8ea843f`, job `160271945875`, artifact `17870610990`):** `262,656` 5m bars & `912/912` metrics days each, TK10 = `10.0 bps` RT.
  - **H6b OI Build + Move CONT vs No-OI Control (`OI <= 0%`) — STRONG LEAD (3/3 years positive on BOTH coins):**
    - `BTCUSDT` `OI10_r100` `4h`: `n=954`, `+6.2b` g / `-3.8b` net (`t=+1.42`, `24:+2.0 / 25:+10.3 / 26:+10.8`) vs **No-OI CTRL** `-1.3b` g (`t=-0.42`).
    - `XRPUSDT` `OI10_r100` `4h`: `n=1411`, `+11.0b` g / `+1.0b` net (`t=+1.84`, `24:+9.1 / 25:+12.2 / 26:+13.3`) vs **No-OI CTRL** `-2.9b` g (`t=-0.69`).
    - `XRPUSDT` `OI10_r100` `24h`: `n=564`, **`+24.3b` g / `+14.3b` net** (`t=+1.20`, `24:+11.5 / 25:+41.4 / 26:+15.1`) vs **No-OI CTRL** `-23.2b` g (`t=-1.42`).
    - `XRPUSDT` `OI15_r150` `4h`: `n=809`, `+14.4b` g / `+4.4b` net (`t=+1.60`, `24:+15.0 / 25:+4.2 / 26:+47.2`) vs **No-OI CTRL** `-3.1b` g.
    - `XRPUSDT` `OI15_r150` `24h`: `n=396`, **`+41.3b` g / `+31.3b` net** (`t=+1.56`, `24:+67.4 / 25:+0.5 / 26:+87.9`) vs **No-OI CTRL** `+19.2b` g.
  - **H6a Funding Momentum (`FOLLOW`):** Mixed / asymmetric — `BTCUSDT` `LONG_only_z20` `24h` hit `+95.0b` g / `+85.0b` net (`n=41`, `t=+2.28`, `3/3+`), **but** `SHORT_only` failed on both coins and `XRP` `LONG_only` had only `n=4` in 2025 (`-421.6b` 24h) and `n=0` in 2026 -> unvalidated long-side bull bias.
  - **H6d (Adding Funding Alignment to H6b):** Hurt performance on both BTC and XRP (keep plain `OI build + move`).
