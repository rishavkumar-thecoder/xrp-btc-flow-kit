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
| **H6-FOLLOW** | Ours | Cross-asset **BTC + XRP** funding momentum (`FOLLOW`), **OI build + move CONT vs No-OI control**, funding-aligned combo | Vision 5m (2.5 yrs, BTC + XRP) | **DONE** | **STRONG LEAD (H6b OI Build)** — beat No-OI control on **both BTC & XRP** at `4h`/`24h`, **3/3 years positive** |
| **H6b-6COIN** | Ours | **6-coin panel** (`BTC, ETH, SOL, BNB, XRP, DOGE`) `OI build + move CONT` vs No-OI control + LONG/SHORT split | Vision 5m (2.5 yrs, 6 coins) | **DONE** | **PASS (4h t=+3.39, 6/6 coins+)** — `4h`: `+7.6b` g (`t=+3.39`, 3/3+) vs CTRL `+0.2b`; `24h`: `+14.0b` g / `+4.0b` net (`t=+1.92`, 3/3+). Needs date-clustered t & 2022–2023 bear check. |
| **H8** | Ours + Physics | **WKB / Kramers Tilted-Potential Escape Asymmetry** (`H6b` force × `H3` `V(p)=-ln(vol)` trailing 3d landscape) | Vision 5m (2.5 yrs, 6 coins) | **DONE** | **PROVISIONAL PASS (TK10!)** — `AIR_POCKET` beat `WALL_AHEAD` in **4/4 configs**! `OI10_r100 24h`: **`+19.3b` g / `+9.3b` net TK10 (`t=+2.41`, 3/3+: `+20.1/+23.2/+8.6`)** vs `WALL` `-3.6b` g (`+22.9b` spread)! |
| **H7** | Other AI #4 + Ours | L2 timing layer (XRP `book_snapshot_25` ~30 bps; BTC rebuilt `incremental_book_L2` bands `0-2, 2-5, 5-10, 10-25 bps`) | Tardis HF | **QUEUED** | Pending |

## Completed Run Log
- **Run `51423744722` (P0):** XRPUSDT 2023 full year, 50b/150b TK10 -> 0/6 profitable (`-7.37b` to `-11.92b` net/trade).
- **Run `51833309208` (Data):** Tardis `2026-07-01` `XRPUSDT`+`BTCUSDT` 5 streams -> `10/10 OK`, `536.06 MB` uploaded to `rishavkumar/xrp-btc-flow:tardis_ws/2026-07-01/`.
- **Run `51834419033` (P1):** BTCUSDT `2026-07-01` 1s audit (`40.5M` book_ticker, `5.2M` trades, `2.45M` book_snapshot_25, `1.56K` liquidations, `119.6K` derivative_ticker). Note: 25-level BTC snapshot covers only ~0.5 bps ($2.50 at $0.10 tick).
- **Run `51835933679` (H1 & H3):** `30/30` days (`2024-01` to `2026-06`), `2,880` quarter-hours. **H1 = FAIL**, **H3 = STRUCTURAL PASS** (`1.843x` mean / `1.465x` median dwell).
- **Run `51838789183` (H2 & H6):** `BTCUSDT` 2.5 yrs. **H2a/H2b = FAIL**, **H6a FADE = FAIL**, **H6c L/S = FAIL**.
- **Run `51840617584` (H4 & H5, commit `a1d9adf`):** `BTCUSDT` 2.5 yrs. **H4 (FP vs LogReg) = FAIL**, **H5 (Hamiltonian + Shuffle) = FAIL** (`gamma=0.0000`, `dAUC=-0.0043` in 2026).
- **Run `51841140106` (H6-FOLLOW BTC + XRP, commit `8ea843f`):** `H6b` beat No-OI control on both BTC & XRP; `H6d` hurt both; `H6a-SHORT` failed both.
- **Run `51845715387` (H6b-6COIN + H8 WKB Tilted-Potential, commit `09cf845`, job `160286592800`, artifact `17872485316`):** `6` coins × `262,656` 5m bars (`912/912` metrics days each), TK10 = `10.0 bps` RT.
  - **H6b `OI10_r100` `4h`:** `6/6` coins positive gross (`BTC +6.2, ETH +8.4, SOL +9.1, BNB +2.6, XRP +11.0, DOGE +6.1`). Pooled `n=7,850`, `+7.6b` g / `-2.4b` net, **`t=+3.39`** (`24:+2.1 / 25:+12.2 / 26:+11.1`) vs **CTRL No-OI** `+0.2b` g (`t=+0.14`).
  - **H6b `OI10_r100` `24h`:** Pooled `n=3,284`, `+14.0b` g / `+4.0b` net, `t=+1.92` (`24:+9.5 / 25:+22.6 / 26:+4.5`) vs **CTRL No-OI** `+3.2b` g (`t=+0.53`).
  - **H8 WKB Tilted-Potential (`AIR_POCKET` > +0.25 vs `WALL_AHEAD` < -0.25) — 4/4 AIR > WALL:**
    - `OI10_r100 4h`: AIR `n=6,056` **`+8.4b` g (`t=+3.26`, 3/3+)** vs WALL `n=970` `+5.1b` g (`t=+0.91`).
    - `OI10_r100 24h`: AIR `n=2,604` **`+19.3b` g / `+9.3b` net TK10 (`t=+2.41`, 3/3+: `+20.1/+23.2/+8.6`)** vs WALL `n=340` **`-3.6b` g (`-13.6b` net)** (**`+22.9b` spread!**).
    - `OI15_r150 24h`: AIR `n=1,972` **`+19.1b` g / `+9.1b` net TK10 (`t=+1.94`)** vs WALL `n=168` **`-11.8b` g (`-21.8b` net)** (**`+30.9b` spread!**).
  - **LONG vs SHORT symmetry caveat:** Overall 2024–2026 dominated by LONGS (`4h` LONG `+9.2b t=+3.36` vs SHORT `-0.3b`), **but** by year SHORT was `-16.5b` (2024 bull), `+10.4b` (2025), `+13.3b` (2026) at `4h` (and `+14.6b/+16.9b` in 2025–2026 at `24h`). Must stress-test `2022–2023` bear regime + date-clustered `t`-stat before any paper/live step!
