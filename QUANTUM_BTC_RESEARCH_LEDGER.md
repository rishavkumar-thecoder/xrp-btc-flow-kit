# BTC/XRP Quantum-Inspired & L2 Research Ledger

Permanent record of hypotheses, master plan, pass/fail rules, and every completed experiment.

## Standing Rules (Locked)
- **Fee tier:** **TK10** (10.0 bps round-trip taker fee, 0.05%/side) exclusively.
- **Data storage:** No bulk downloads on local PC. Use Hugging Face (`rishavkumar/xrp-btc-flow`) + GitHub Actions (`rishavkumar-thecoder/xrp-btc-flow-kit`).
- **Pass bar:** Average gross move `>= 15.0 bps` (`1.5x TK10`, i.e., **net >= +5.0 bps/trade**) on unseen out-of-sample data, non-overlapping trades, **date-clustered `t_day >= 2.0`**, consistent across regimes (including 2022 bear / 2023 chop).
- **Anti-illusion rule:** Any quantum-inspired model must beat plain **Logistic Regression** on the same features, any event-order model must beat its **shuffled-order** control, and multi-coin stats must pass **date-clustered portfolio `t_day`**.
- **Deployment gate:** Zero real money until a rule passes OOS + bear regime + `t_day >= 2.0` + live paper trading.

## Completed Experiment Scorecard (TK10 = 10.0 bps RT)
| ID | Hypothesis | Horizon / Data | Status | Key Result |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | 1m taker-flow scalps (`XRPUSDT`) | 1m, 2023 | **FAIL** | 0/6 profitable, TK10 blew $100 to $0.00–$0.05 |
| **P1** | BTCUSDT L2 + footprint audit | 10s–30m, 1d WS | **PLUMBING OK** | 10s IC `+0.12`, `1.17b` move loses to TK10 |
| **H1** | Quarter-hour first-10s flow | 1h–12h, 30d | **FAIL** | Flipped negative in `2026_OOS` (`-10.9b` to `-31.4b` g) |
| **H2** | Forced-flow exhaustion (`falling OI`) | 1h–24h, 2.5y | **FAIL** | FADE lost; CONT flipped negative in 2025/2026 |
| **H3** | Potential wells `V(p) = -ln(vol)` | intraday, 27d | **STRUCTURAL PASS** | `1.843x` mean / `1.465x` median longer dwell in deep wells |
| **H4** | Fokker–Planck vs LogReg | 12h–24h, 2.5y | **FAIL** | Lost to LogReg on Brier 4/4, AUC 3/4 |
| **H5** | State-vector Hamiltonian + shuffle | 4h, 2.5y | **FAIL** | `gamma=0.0000`, `0` trades at `th=0.55`, shuffled beat real in 2026 |
| **H6a** | Extreme funding fade / momentum | 8h–72h, 2.5y | **FAIL** | Fade wrong sign; short mom failed; long mom unvalidated |
| **H6b** | OI build + move CONT vs No-OI | 4h–24h, 4.5y 6c | **FAIL `t_day`** | Naive `+3.63`, `DAY net = -0.9b` (`t_day=+1.21`) |
| **H8** | WKB Tilted-Potential (`H6b × H3`) | 4h–24h, 4.5y 6c | **FAIL `t_day`** | Trade `+17.1b` g / `+7.1b` net vs `WALL` `-0.9b`, `DAY net=-0.9b (t_day=+1.21)` |
| **F1** | Density-Matrix Breadth (`H9`) | 1h–24h, 4.5y 6c | **BEST LEAD** | **`Isolated_1to2_24h`:** **5/5 yrs+**, `g=+13.2b`, `DAY g=+12.1b / net=+2.1b (t_day=+1.93, Sh=+0.16)`! `SyncWave_ge4_1h` **-14.4b `t_day=-4.90`**! |
| **F2** | Complex Phasor (`imb_z + i·oi_z`) | 15m–24h, 4.5y 6c | **FAIL TK10** | `15m/1h` dead (`net -9.9b / -8.9b`). Surprise: **`Q3_LongLiq_CONT_4h` lost `-18.1b` DAY (`t_day=-6.49`)** -> long-liq *bounces*! |
| **F3** | Kramers Escape (`T_eff × H3`) | 1h–24h, 4.5y 6c | **FAIL `t_day`** | `HIGH_24h` trade `+20.4b` vs `LOW` `-14.1b` (`+34.5b` spread), but `DAY net=-1.7b (t_day=+1.02)` |
| **F4** | Heisenberg OI Squeeze (`vol<=0.7`) | 1h–24h, 4.5y 6c | **FAIL TK10** | `1h` beat control (`DAY +5.8b t_day=+2.40` vs `-1.9b t_day=-4.14`), still `-4.2b` net TK10 |
| **L1** | `Iso_1to2_24h × H8 AIR_POCKET` | 24h, 4.5y 6c | **NEAR-PASS** | **`AIR_ge05` (`asym>=+0.50`):** **5/5 yrs+**, trade `+17.2b/+7.2b net (t=+2.59)`, **`DAY +15.4b/+5.4b net (t_day=+1.96, Sh=+0.32)`**, `IS:+16.8 / OOS:+12.5` vs `WALL_ALL` `+3.5b (t_day=+0.21)` |
| **L2** | `Q3_LongLiq_BOUNCE` (LONG) | 4h–24h, 4.5y 6c | **FAIL TRADE** | `4h` `DAY +18.1b (t_day=+6.49)`, **BUT trade `g=+5.8b / net=-4.2b`** (`22:-6.0, 26:-0.8`) — multi-coin crash days collapse into 1 day |
| **L3** | `SyncWave_ge4_FADE` | 1h–4h, 4.5y 6c | **FAIL TRADE** | `1h` `DAY +14.4b (t_day=+4.90)`, **BUT trade `g=+4.9b / net=-5.1b`** (`25:-1.9, 26:-4.2`) — decayed in 2025–2026 |
| **A1** | `L1_Iso_24h` `asym` plateau | 24h, 4.5y 6c | **PASS (`>=0.3`)** | Smooth plateau **`0.3→1.0`**: `ge_0.3` **`DAY +16.4b/+6.4b net (t_day=+2.19, Sh=+0.40)`**, **5/5 yrs+**, survives 15b slippage |
| **A2** | `L1_AIR05_HOLD_48h` | 48h, 4.5y 6c | **STRONG PASS** | **`g=+33.3b/+23.3b net (t=+3.59)`**, **`DAY +28.0b/+18.0b net (t_day=+2.48, Sh=+0.75, DD=-8896b)`**, **IS:+28.5 OOS:+26.9, 5/5 yrs+!** |
| **B–F** | Short-horizon physics (`BO/α/Tunnel/CSD`) | 15m–4h, 4.5y 6c | **FAIL TK10** | All 15m–1h triggers `-9.1b` to `-17.3b` net. `CSD` actively reversed (`-6.9b` g at `4h`). `Tunnel×Super` `n=6..15` (tiny) |
| **U14** | `L1_Iso_H8_AIR03/05` **UNSEEN8** | 24h–48h, 4.5y 14c | **FAIL OOU** | `ORIG6_AIR05_48h` (strict non-overlap) dropped to `DAY +17.1b/+7.1b net (t_day=+1.38, OOS:-1.9b)`. **`UNSEEN8` failed all 5 rows** (`DAY -2.0b` to `-8.7b`, `net -12.0b` to `-18.7b`). Causal `NO_OPP` flipped `-85.0b` on `UNSEEN8`. |
| **H2** | `L1_Iso_H8_AIR03/05` **2026H2 blind** | 24h–48h, 5.8m 14c | **FAIL FINAL** | `ORIG6_AIR05_48h` flipped to **`DAY -39.9b / net -49.9b (t_day=-1.23, Sh=-2.22)`** (`BTC -9.6b`, `DOGE -36.0b`, `SOL -127.7b`). `UNSEEN8` `+14.0b` (`t_day=+0.39`) carried by Sep (`+233.6b`), **4/6 months negative**. **CLOSED.** |
| **C1–C3** | Cross-sectional funding carry | 8h–7d, 4.9y 14c | **FAIL ALL14** | `8h` killed by TK10 fees (`-22%` to `-42%/y`). `7d` `ORIG6 +18.4%/y` vs `UNSEEN8 -15.9%/y` → `ALL14 +0.8%/y (t_day=+0.08)` |
| **C4** | Spot+Perp delta-neutral carry | 8h, 4.9y 4c | **REAL / LOW YIELD** | **`BTC/ETH/SOL/DOGE` `1.5b`:** `+2.3% to +2.8%/y` (`t_day=+11.1 to +13.4, Sh=+5.0 to +6.1, DD=-16b to -27b`), **but 99% came in 2023–2024** (`2026: 0.00%`, safely idle in cash) |

## Run `51857152517` Notes (`exp-funding-carry-14coin`, commit `71f5edc`, job `160323381796`, artifact `17876825494`)
- `2022-01` → `2026-11`, 14 coins, `38.8s`, exact funding + price + TK10 (5b/side) turnover fee accounting.
- **Cross-sectional perp carry fails universality:** `C2_CS_7d_ALL14` = `+0.21b/d (+0.8%/y, t_day=+0.08)` because price drift overwhelms funding dispersion.
- **Pure Spot+Perp delta-neutral carry (`C4`) is genuinely positive and near-zero drawdown** (`DD = -16b to -27b` over 4.9 years), earning `+8–10%/y` annualized during the 2024 spike and sitting safely in cash during 2022 & 2026. Note: requires 2-leg Spot+Perp capital split (not a 1m–5m high-leverage strategy).

## Run `51855737448` Notes (`exp-l1-holdout-2026h2`, commit `80e938d`, job `160318817908`, artifact `17875807926`)
- **Blind 5.8-month holdout (`2026-07-01` → `2026-12-24`, `54,144` 5m bars/coin, `188/189` days, `52.6s`, TK10):**
  - `ORIG6_AIR05_48h`: `n=299 d=141`, `g=-26.2b / net=-36.2b`, `DAY g=-39.9b / net=-49.9b (t_day=-1.23, Sh=-2.22)`.
  - `ORIG6_exSOL_AIR05_48h`: `n=239 d=133`, `g=-0.7b / net=-10.7b`, `DAY g=-24.0b / net=-34.0b (t_day=-0.65, Sh=-1.33)`.
  - Former winners flipped negative (`BTC -9.6b`, `DOGE -36.0b`, `SOL -127.7b`, `ETH -24.2b`); only `BNB` (which lost `-3.1b` in 2022–2026H1) gained (`+88.7b`).
  - `UNSEEN8_AIR05_48h`: `n=449 d=164`, `DAY g=+14.0b / net=+4.0b (t_day=+0.39, Sh=+0.16)` — **4/6 months negative** (`07:-20.7 08:+80.4 09:+233.6 10:-21.9 11:-113.9 12:-105.2`).
- **FINAL VERDICT ON `L1_Iso_H8_AIR03/05`:** Classic winner-flipping noise across 5 full years (`2022–2026`). **Do NOT deploy.**

## Run `51853981300` Notes (`exp-l1-universality-14coin`, commit `ef841dd`, job `160313157621`, artifact `17875865063`)
- **OUT-OF-UNIVERSE VERDICT: FAIL. DO NOT DEPLOY `L1_Iso_H8_AIR05` as a universal rule.**
- **Strict non-overlapping `48h` on `ORIG6`:** `A_L1_AIR05_HOLD_48h` in `51852297381` used a `24h` cooldown for a `48h` hold (half-overlapping). Fixing to strict `48h` non-overlap dropped `ORIG6_AIR05_48h_b2` from `t_day=+2.48` → **`t_day=+1.38` (`DAY +17.1b / +7.1b net, OOS: -1.9b`)**.
- **`ORIG6` per-coin `48h` (`AIR05`):** `DOGE +70.6b (t=+2.55, Sh=+1.03)`, `BTC +37.8b (t=+2.07, Sh=+0.72)`, `XRP +19.7b`, `SOL +17.7b (OOS:-63.8b)`, `ETH +14.4b`, `BNB -3.1b`. `ex-SOL` stayed `+19.4b DAY g (t_day=+1.53, OOS:+9.3b)`.
- **`UNSEEN8` (`AVAX/LINK/ADA/DOT/LTC/ATOM/NEAR/UNI`, zero tuning):** **FAILED EVERY ROW** (`AIR03/05` at `24h/48h`, `b<=2` and `b<=3`): `DAY g = -2.0b` to `-8.7b` (`net = -12.0b` to `-18.7b`, `t_day = -0.17` to `-1.03`). Only `1/8` coins (`NEAR +35.2b`) beat TK10 (`OOS:-28.7b`).
- **Causal trailing-24h `NO_OPP` filter refuted:** `+48.6b DAY g` on `ORIG6` (`n=315`) flipped to **`-85.0b DAY g`** on `UNSEEN8` (`n=100`).
- **Project synthesis (18+ experiments, zero real money risked):** no taker-fee (**TK10**) directional rule across `10s–48h` has passed **OOS + bear + `t_day >= 2.0` + out-of-universe**. Only genuine remaining avenues: (a) structural/non-directional (funding/basis carry, cross-exchange arb), or (b) fundamentally richer features (order-book microstructure / liquidation heatmaps / macro regimes) rather than OHLCV+OI alone.

## Run `51852297381` Notes (`exp-l1-stress-and-fastphys-6coin`, commit `3b10185`, job `160307751766`, artifact `17874078678`)
- **First genuine causal PASSES across 4.5 years at TK10 (`2022-01-01` → `2026-06-30`, 6 coins):**
  - **`A_L1_AIR_ge_0.3_24h`:** `n=4435 d=1553`, `g=+17.7b / +7.7b net`, `DAY g=+16.4b / +6.4b net`, **`t_day=+2.19, Sh=+0.40`**, 5/5 yrs+.
  - **`A_L1_AIR05_HOLD_48h`:** `n=4128 d=1528`, `g=+33.3b / +23.3b net (t=+3.59)`, `DAY g=+28.0b / +18.0b net`, **`t_day=+2.48, Sh=+0.75, DD=-8896b`**, `IS:+28.5 (t=+2.00) / OOS:+26.9 (t=+1.49)`, **`22:+17.7 23:+27.6 24:+55.4 25:+36.3 26:+23.2`**.
- **CRITICAL LOOK-AHEAD CATCH:** `UNHEDGED_DAYS` (`+50.0b DAY g, t_day=+4.55`) vs `HEDGED_DAYS` (`-45.4b DAY g, t_day=-4.93`) used the **full UTC day (`00:00–23:59`)** `day_dirs` set — NOT causal! Must be tested with a **strictly causal trailing 24h "no opposite signal" exit/filter** before trusting it.
- **Per-coin honesty (`L1_AIR05_24h`):** 6/6 coins positive gross, led by `SOL (+61.9b, t=+3.33)` and `BTC (+20.1b, t=+1.81)`; `DOGE +11.1b`, `XRP +2.7b`, `BNB +1.2b`, `ETH +0.3b`. Must test **ex-SOL** on `48h`!
- **Next clean causal verification:** `L1_AIR03/05_48h` **ex-SOL** + **causal trailing-24h "no-opposite" filter** + **CSD_FADE_4h** (`E_CSD_HIGH_4h` lost `-10.5b` DAY g, check if causal fade works) + **strict non-overlapping 48h equity curve**.

## Run `51850883193` Notes (`exp-lead3-6coin`, commit `1168a44`, job `160303197114`, artifact `17873527388`)
- Aligned `471,456` common 5m bars × 6 coins (`2022-01-01` → `2026-06-30`), `123.4s`, zero overflow warnings (`imb_z`/`oi_z` clipped to `[-10, 10]`).
- **`L1_Iso_24h_H8_AIR_ge05` is the first rule to clear `+15.0b` gross / `+5.0b` net at TK10 on BOTH trade (`+17.2b/+7.2b net`) AND daily EW (`+15.4b/+5.4b net`), positive 5/5 years (`22:+10.1 23:+10.0 24:+29.5 25:+20.5 26:+12.7`), `t_day=+1.96` (0.04 shy of `2.00`).**
- **Critical statistical trap caught in L2 & L3:** equal-weight `DAY g` looked huge (`+18.1b` / `+14.4b`) while actual trade-level `g` failed TK10 (`+5.8b` / `+4.9b`). Never deploy a rule where `DAY g` and `trade g` disagree massively.
- **Next clean stress test for `L1_Iso_24h_H8_AIR_ge05`:** per-coin breakdown, `asym` threshold plateau (`0.3 / 0.5 / 0.7 / 1.0`), slippage stress (`10/12/15 bps`), equity curve/max drawdown, and `LONG` vs `SHORT` vs hedged-day decomposition (why `ALL` `DAY +12.1b` beats both `LONG` `-8.9b` and `SHORT` `-32.0b`!).

## Run `51849132496` Notes (`exp-quantum-4formulas-6coin`, commit `4235fc3`, job `160297581296`, artifact `17873695405`)
- Aligned `471,456` common 5m bars × 6 coins (`2022-01-01` → `2026-06-30`), `113.6s`.
- Minor warning: `oi_z` had rare extreme-value overflow warnings in `coherence`/`mag` (does not affect `F1_Isolated/SyncWave`, `F3`, or `F4` counts, which use raw `oi_chg_4h`). Clip `oi_z`/`imb_z` to `[-10, 10]` in any follow-up.
- **Two strongest brand-new leads to verify next:**
  1. **`F1_Isolated_1to2_24h` (5/5 years positive, `t_day=+1.93`, `Sh=+0.16`)** — idiosyncratic single-coin OI surge + move! Test with **`H8 AIR_POCKET`** (`V(p)` filter).
  2. **`F2_Q3_LongLiq` *fade/bounce* (`4h` `DAY +18.1b` gross, `t_day=+6.49` inverted!)** — test as a standalone clean **long-liq rebound** rule (strictly separate from the dead `H2a` forced-flow mix), and test **fading `SyncWave_ge4_1h`** (`DAY +14.4b` gross, `t_day=+4.90` inverted!)!
