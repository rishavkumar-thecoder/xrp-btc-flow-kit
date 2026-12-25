# Q-FLOW — BTCUSDT Quantum-Inspired & L2 Research Ledger

Canonical operational record for hypotheses, preregistration rules, every experiment, results, failures, invalidations and next actions.

**Project:** `G:\trading_hub\13_BTC_XRP_MARKET_INTELLIGENCE`  
**Research code repository:** `rishavkumar-thecoder/xrp-btc-flow-kit`  
**Current branch:** `pool6-sweep` → pushed to `origin/main`  
**Instrument:** BTCUSDT USD-M perpetual  
**Research state:** Historical research only. No account access, live orders, paper routing or collector activation.

## Standing rules (locked)

- **Cost assumption:** TK10 = 10.0 bps round-trip taker fee (5 bps/side).
- **Storage policy:** No bulk research downloads to the local PC. Use GitHub Actions runners and the existing private Hugging Face dataset when permitted.
- **Directional promotion bar:** Average gross move >= 15.0 bps (net >= +5.0 bps/trade) on unseen OOS data, non-overlapping trades, stable across independent periods. This is the initial trade-level gate, not a substitute for forecast calibration.
- **Anti-illusion rule:** Quantum-inspired probability models must beat logistic regression on identical features AND a parameter-matched classical nonlinear/interactions control. Event-order models must beat shuffled-order controls.
- **Research metrics:** Log loss, Brier score, calibration/reliability, markout, conditional return distribution, regime robustness, plus trade-level cost-aware results.
- **Data integrity:** No look-ahead; all features are point-in-time; keep event time and receive time; verify stream coverage, gaps, sequence continuity and hashes.
- **Inference:** Use purged chronological splits for overlapping labels, block-aware uncertainty estimates and a sealed final holdout. Preserve all failures and invalid experiments.
- **Deployment:** No real money. No paper activation is granted by this research ledger.

## Why tight horizons are difficult

Prior rough fee arithmetic at TK10 and approximately 50% annualized BTC volatility suggested the required directional skill becomes unrealistic at very short horizons. The July 1, 2026 audit confirms the scale problem empirically for that day: median absolute midpoint movement was only 1.17 bps at 10 seconds, 3.29 bps at 60 seconds and 7.72 bps at 5 minutes, against the 10 bps round-trip cost assumption.

This motivates studying longer horizons and rare forced-flow/liquidity events, without assuming an edge exists.

## Data inventory and limitations

### Tardis Binance USD-M Futures — 2026-07-01

Hugging Face prefix: `rishavkumar/xrp-btc-flow:tardis_ws/2026-07-01/`.

Previously verified streams for BTC and XRP: trades, book_ticker, book_snapshot_25, liquidations and derivative_ticker; 10/10 files were reported uploaded successfully. Initial upload run: `51833309208`.

**Important limitation:** This bundle has `book_snapshot_25`, not a verified historical `incremental_book_L2` event stream. The July Phase 1 BTC top-25 depth covered only about 0.5 bps around the market (roughly $2.50 at a $0.10 tick near $60,000). It is near-touch data, not meaningful deep liquidity-wall coverage. It cannot support reliable individual add/cancel classification, queue identity or full depth-event OFI. Do not label proxy variables as confirmed absorption, participant intent or literal quantum interference.

### Binance Vision aggregate trades

The H1/H3 script requests the first UTC day of each month: 12 days in 2024, 12 in 2025 and 6 in Jan-Jun 2026. It is a sparse 30-day sample, not continuous multi-year coverage. 2024 is reference/development only; 2025 and 2026 are small, sparse OOS samples. The 15-minute signal spacing overlaps 4h/8h/12h labels, so the current statistics are not a non-overlapping trade simulation.

### Missing data for the full research question

Multi-day BTC incremental L2 history with complete sequence-validated book updates is not currently verified in the research dataset. It is required for stronger replenishment/cancellation-event studies, marked Hawkes models and deep liquidity-barrier analysis. Do a size-only preflight before any expanded collection or bulk transfer.

## Hypothesis queue

| ID | Hypothesis / experiment | Data | Status | Current verdict |
|---|---|---|---|---|
| P0 | 1m XRP taker-flow delta/imbalance, OI 3-gate, 50/150 bps bracket | Binance Vision 2023 | DONE | FAIL: 0/6 profitable; WR 24–26% vs 30% break-even; TK10 destroyed equity |
| P1 | BTC 2026-07-01 Tardis trade-flow + top-25 book + BBO + liquidation/derivative feature audit | Tardis July 1 | DONE | PLUMBING / EXPLORATORY ONLY; no cost-surviving generalizable edge |
| H1 | Quarter-hour first-10s taker imbalance → 1h/4h/8h/12h return | Binance Vision aggTrades, 30 monthly first-day samples | DONE | FAIL CURRENT RULE: OOS 2026 reverses; no +5 bps net stable edge; overlaps |
| H2 | Forced-flow exhaustion: one-sided flow + falling OI + replenishment/weak price response; fade vs continue | aggTrades + metrics + adequate book | QUEUED | Pending data/definition |
| H3 | Prior-volume-profile high-volume wells vs thin-zone dwell/transition | Binance Vision aggTrades | DONE, INVALID | Descriptive ratio 1.843, but look-ahead anchor, omitted terminal dwell and no matched-random control invalidate verdict |
| H4 | Fokker-Planck / drift-diffusion first-passage probability vs logistic/competing-risk baseline | Aligned multi-day point-in-time series | QUEUED | Not tested |
| H5 | Hamiltonian state evolution + decoherence / open-system dynamics; event-order shuffle control | Aligned multi-day sequences | QUEUED | Not tested |
| H6 | Hours-scale activity/quote-intensity volatility gate + OI/funding regime + higher-timeframe trend | Vision metrics + klines + funding | QUEUED | Not tested |
| H7 | L2 timing layer / deeper liquidity bands and replenishment | Tardis incremental_book_L2 required for strongest version | BLOCKED | Existing top-25 snapshot is too shallow for wall interpretation |

## Q-FLOW method battery

| ID | Method | Core test | Required control | Status |
|---|---|---|---|---|
| Q00 | Classical price/volume + trade-flow baseline | Establish calibrated forecasts and cost-aware markouts | Logistic regression and calibrated boosting | Existing baselines; expand |
| Q01 | Classical OFI + footprint/depth interactions | Test whether flow conditional on visible liquidity improves forecasts | Additive vs interaction features; BBO/depth quality controls | Partial; July-only and shallow-book limited |
| Q02 | Marked multivariate Hawkes event processes | Model buy/sell, quote/depth changes and liquidation event intensity | Poisson/renewal baseline; residual/time-rescaling tests | Queued; incremental L2 required for full event marks |
| Q03 | Complex amplitudes / interference probability | Test learned pathway amplitudes and phase interactions for Up/Down/Flat outcomes | Logistic regression, matched nonlinear model, no-interference ablation | Not tested |
| Q04 | Density matrices, POVM and state uncertainty | Test latent state distribution, entropy, purity and coherence | HMM/state-space model and calibrated classifier | Not tested |
| Q05 | Non-commutative sequential evidence updates | Test whether event order changes calibrated future-outcome probabilities | Aggregated and within-window shuffled event order | Not tested |
| Q06 | Hamiltonian / Lindblad open-system dynamics | Test unitary state transition vs noisy/dissipative regime transition | HMM and conventional switching state-space models | Not tested |
| Q07 | Liquidity landscape / first-passage barrier crossing | Estimate upper-before-lower boundary probability | Competing-risk/diffusion baseline; matched price/volatility controls | H3 precursor invalid; true first-passage model not tested |
| Q08 | Quantum walks / price-state lattice | Estimate transition distribution across volatility-normalized price states | Classical Markov chain, HMM and open-quantum-walk control | Not tested |
| Q09 | Tensor networks / MPS / tensor train | Compress structured bid/ask × level × feature × time tensor | PCA, autoencoder, CNN/DeepLOB-style model at matched capacity | Not tested |
| Q10 | Quantum Boltzmann / generative scenario model | Learn conditional microstructure distributions and rare scenarios | Classical RBM/EBM, bootstrap and empirical tail controls | Not tested |
| Q11 | Quantum kernels / variational circuits | Test compact feature maps on reduced state vector | RBF/poly SVM, classical complex model; encoding/shot/latency accounting | Not tested |
| Q12 | QAOA / quantum annealing | Later discrete execution/allocation optimization only | Best classical combinatorial solver | Deferred; no directional prediction claim |

Every method is an independent experiment. Do not combine multiple untested methods into one large model and attribute any result to a particular component.

## Completed run log

### Run 51423744722 — P0 XRP 2023 TK10
- Full-year Binance Vision 1m XRPUSDT test, 50 bps stop / 150 bps target.
- 0/6 variants profitable; net result approximately -7.37 to -11.92 bps per trade.
- Verdict: FAIL. Prior short-horizon taker-flow setup remains retired.

### Run 51833309208 — Tardis data transfer
- 2026-07-01 Binance USD-M Futures, XRPUSDT and BTCUSDT.
- Five streams per symbol; 10/10 files uploaded to private Hugging Face.
- Reported total archive size: 536.06 MB. No bulk bytes were downloaded to the PC.

### Run 51834419033 — P1 BTC L2 + footprint audit
- Commit: `1f4e0a2604967c8d7c0a4fe414feaba9ccbf04ea`.
- Artifact: `phase1-btcusdt-2026-07-01-summary`, ID `17867870211`, SHA-256 `c2e26b8488f1834d01f2c16743bc60a8afde01ce1db5cbaffcefff243d058459`.
- Day: open 58,610.95; close 59,999.55; range 606.52 bps; 1,562 liquidation events; total trade volume 260,274.69 BTC (as reconstructed by the audit).
- Absolute midpoint movement distribution: 10s median 1.17 bps / p90 4.26; 60s median 3.29 / p90 10.56; 5m median 7.72 / p90 22.84; 15m median 14.48 / p90 44.57; 30m median 23.90 / p90 64.64.
- Logistic H1→H2 same-day exploratory baseline: 10s AUC 0.6096, Brier 0.2377; top-confidence decile gross +0.77 bps, net_TK10 -9.23. 60s AUC 0.5352; 5m 0.5380; 15m 0.5621; 30m 0.5327. The 30m top-decile gross +19.19 / simple net +9.19 is only 69 highly overlapping test observations from a single day and is not a robust OOS trading result.
- Highest 10s IC feature family was near-touch book imbalance (roughly +0.11 to +0.12). 15m/30m rankings were dominated by `bt_updates_10s` (quote-update intensity), not evidence of a deep-book wall effect.
- Caveats: one-day H1→H2 split; labels overlap; one-second resampling; top-25 depth extremely shallow; simple 10 bps subtraction is not a full fill/slippage/impact simulation; proxy `interference` is just a feature product `imb_L * trade_imbalance`, not complex-amplitude quantum interference. Verdict: PLUMBING / FEATURE EXPLORATION ONLY.

### Run 51835933679 — H1 and H3 BTCUSDT
- Commit: `94e280c4499d9cfdb385de19a45dd44b9165c170`.
- Artifact: `exp-h1-h3-btc-summary`, ID `17868560902`, SHA-256 `d81755f97d9882f7a306c1adcbf4d748af7d096680b31d42f18e292b0b1e257e`.
- 30/30 monthly first-day aggregate-trade samples loaded; 2,880 quarter-hour points before horizon filtering.
- H1 4h: 2025 OOS all signals +3.63 gross / -6.37 net; strong |imbalance|>=0.60 +6.75 / -3.25. 2026 OOS all -6.22 / -16.22; strong -10.94 / -20.94.
- H1 8h: 2025 OOS all +8.52 / -1.48; strong +11.68 / +1.68. 2026 OOS all -8.48 / -18.48; strong -20.52 / -30.52.
- H1 12h: 2025 OOS all +11.28 / +1.28; strong +10.07 / +0.07. 2026 OOS all -14.41 / -24.41; strong -31.40 / -41.40.
- 1h/overall 8h/overall 12h were negative after TK10. The 2026 reversal and absence of +5 bps net stability fail the directional promotion gate. Also, 15m decision spacing overlaps 4h/8h/12h outcomes; no non-overlapping position policy or block confidence intervals were run. Verdict: FAIL CURRENT H1 RULE.
- H3 reported 27 valid days; mean deep/thin dwell ratio 1.843; median 1.465; deep > thin on 77.8% of valid days. However, code uses the noon midpoint to anchor the first-half profile (future anchor leakage), fails to append the final dwell run, and does not implement the promised random matched-bin control or uncertainty intervals. Verdict: INVALID FOR PASS/FAIL; correct and rerun.

## Required experiment record fields

For every run record: experiment ID and falsifiable hypothesis; preregistration version; source dataset and exact dates; file hashes; instrument and venue; timestamp/receive-time policy; quality/coverage report; feature equations and version; target and horizon; chronological split/purge/embargo; baseline and parameter budget; hyperparameters; commit and workflow/run ID; artifact ID and SHA-256; metrics with uncertainty; fees/spread/slippage/fill assumptions; verdict (PASS / FAIL / INCONCLUSIVE / INVALID / BLOCKED); failure analysis and next action. Raw outputs remain immutable; append corrections as new runs.

## Next execution order

1. Correct H3's noon-anchor leak, missing terminal dwell and absent matched-random control; rerun before interpretation.
2. Rework H1 with non-overlapping positions, purged labels, block confidence intervals and broader continuous samples.
3. Perform a size-only preflight for multi-day incremental BTC L2 data. Do not infer deep liquidity from the July top-25 snapshot.
4. Implement Q03 complex amplitudes and Q04 density-matrix/state estimation, each against Q00/Q01 and a parameter-matched classical control.
5. Implement Q05 sequence-order and shuffle tests; then Q06 Lindblad dynamics, Q07 first-passage, Q08 quantum walks and Q09 MPS.
6. Treat Q10 generative models and Q11 quantum kernels/VQC as separate research objectives, with Q12 deferred to a well-defined optimization problem.
7. Update this ledger after every run, including failures, invalidations and blocked tests. Never erase an earlier result.

## Governance

The Notion project register is `Q-FLOW — BTCUSDT Research Register`, under Trading Hub — Research & Discovery. The broader [AI Trading Architecture and Research Backlog](https://app.notion.com/p/4266cc8992f981ba826fd0d82ec41a49) remains authoritative for the wider Trading Hub architecture and execution gates. This Q-FLOW ledger grants no paper or live execution permission.
