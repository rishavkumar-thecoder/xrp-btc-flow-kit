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

## Run `51849132496` Notes (`exp-quantum-4formulas-6coin`, commit `4235fc3`, job `160297581296`, artifact `17873695405`)
- Aligned `471,456` common 5m bars × 6 coins (`2022-01-01` → `2026-06-30`), `113.6s`.
- Minor warning: `oi_z` had rare extreme-value overflow warnings in `coherence`/`mag` (does not affect `F1_Isolated/SyncWave`, `F3`, or `F4` counts, which use raw `oi_chg_4h`). Clip `oi_z`/`imb_z` to `[-10, 10]` in any follow-up.
- **Two strongest brand-new leads to verify next:**
  1. **`F1_Isolated_1to2_24h` (5/5 years positive, `t_day=+1.93`, `Sh=+0.16`)** — idiosyncratic single-coin OI surge + move! Test with **`H8 AIR_POCKET`** (`V(p)` filter).
  2. **`F2_Q3_LongLiq` *fade/bounce* (`4h` `DAY +18.1b` gross, `t_day=+6.49` inverted!)** — test as a standalone clean **long-liq rebound** rule (strictly separate from the dead `H2a` forced-flow mix), and test **fading `SyncWave_ge4_1h`** (`DAY +14.4b` gross, `t_day=+4.90` inverted!)!
