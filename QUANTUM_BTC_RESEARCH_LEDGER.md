# BTC/XRP Quantum-Inspired & L2 Research Ledger

Permanent record of hypotheses, master plan, pass/fail rules, and every completed experiment.

## Standing Rules (Locked)
- **Fee tier:** **TK10** (10.0 bps round-trip taker fee, 0.05%/side) exclusively.
- **Data storage:** No bulk downloads on local PC. Use Hugging Face (`rishavkumar/xrp-btc-flow`) + GitHub Actions (`rishavkumar-thecoder/xrp-btc-flow-kit`).
- **Pass bar:** Average gross move `>= 15.0 bps` (`1.5x TK10`, i.e., **net >= +5.0 bps/trade**) on unseen out-of-sample data, non-overlapping trades, **date-clustered `t_day >= 2.0`**, consistent across regimes (including 2022 bear / 2023 chop).
- **Anti-illusion rule:** Any quantum-inspired model must beat plain **Logistic Regression** on the same features (AUC / Brier / net TK10 bps), any event-order model must beat its **shuffled-order** control, and multi-coin stats must pass **date-clustered portfolio `t_day`**.
- **Deployment gate:** Zero real money until a rule passes OOS + bear regime + `t_day >= 2.0` + live paper trading.

## Hypothesis Queue & Completed Verdicts
| ID | Source | Hypothesis | Data | Status | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P0** | Prior transcript | 1m taker-flow (`delta`, `imb_10m/5m/1m`, OI 3-gate, 50/150b) on XRPUSDT 2023 | Vision 1m | **DONE** | **FAIL** (0/6 profitable, TK10 blew $100 to $0.00–$0.05) |
| **P1** | Ours | BTCUSDT 2026-07-01 WS L2 + footprint audit (`10s..30m`) | Tardis HF | **DONE** | **PLUMBING OK** (10s IC `+0.12`, `1.17b` move loses to TK10) |
| **H1** | Other AI #1 | Quarter-hour **first 10s** flow predicts 1h–12h returns | Vision `aggTrades` (30d) | **DONE** | **FAIL** (flipped negative in `2026_OOS`: `-10.9b` to `-31.4b` gross) |
| **H2** | Other AI #2 + Ours | Forced-flow exhaustion (`falling OI` + absorption) | Vision 5m (2.5 yrs) | **DONE** | **FAIL** (FADE lost; CONT flipped negative in 2025/2026) |
| **H3** | Other AI #3 | Potential wells `V(p) = -ln(vol(p))` dwell time | Vision `aggTrades` (27d) | **DONE** | **STRUCTURAL PASS** (`1.843x` mean / `1.465x` median longer dwell in deep wells) |
| **H4** | Other AI Quantum #1 | Fokker-Planck drift-diffusion vs LogReg | Vision 5m (2.5 yrs) | **DONE** | **FAIL** (lost to LogReg on Brier 4/4, AUC 3/4) |
| **H5** | Other AI Quantum #2 | State-vector Hamiltonian + shuffle control | Vision 5m (2.5 yrs) | **DONE** | **FAIL** (`gamma=0.0000`, `0` trades at `th=0.55`, shuffled beat real in 2026) |
| **H6-FOLLOW** | Ours | Funding momentum (`FOLLOW`) + OI build (`H6b`) BTC+XRP | Vision 5m (2.5 yrs) | **DONE** | **LEAD (H6b)** (beat No-OI control on both coins) |
| **H6b-6COIN** | Ours | 6-coin `OI build + move CONT` vs No-OI control | Vision 5m (2.5 yrs) | **DONE** | **NAIVE PASS** (6/6 coins+ at 4h `t_naive=+3.39`) — see **4.5yr clustered check** |
| **H8** | Ours + Physics | **WKB / Kramers Tilted-Potential** (`H6b` force × `H3` `V(p)`) | Vision 5m (4.5 yrs, 6 coins) | **DONE** | **FAIL DATE-CLUSTERED GATE (NEW LEAD: H9 Breadth!)** — trade-level `H8_AIR` survived 2022–2026 (`+17.1b` g / `+7.1b` net, `t_naive=+2.74`, `+18.0b` vs `WALL`), **BUT** date-clustered daily equal-weight dropped to `DAY g=+9.1b / net=-0.9b (t_day=+1.21, Sh=-0.06)`! |
| **H9** | Ours (from H8 gap) | **Market-Wide OI Breadth** (`>=4/6` coins surging same direction vs isolated `1–2` coin signals) | Vision 5m (4.5 yrs, 6 coins) | **QUEUED** | Next highest-leverage test |
| **H7** | Other AI #4 + Ours | L2 timing layer (XRP `book_snapshot_25`; BTC rebuilt L2) | Tardis HF | **QUEUED** | Hold until a signal clears `t_day >= 2.0` |

## Completed Run Log (Latest)
- **Run `51845715387` (H6b-6COIN + H8, 2024–2026):** Trade-level `H8_AIR OI10_r100 24h` hit `+19.3b` g / `+9.3b` net (`t_naive=+2.41`, 3/3+) vs `WALL` `-3.6b` g.
- **Run `51846939340` (H8 4.5-Year Bear/Chop + Date-Clustered Check, commit `39fe12a`, job `160290565666`, artifact `17872621964`):** `6` coins × `~472K` 5m bars (`1642/1642` metrics days each, `2022-01-01` → `2026-06-30`), TK10 = `10.0 bps` RT.
  - `H8_AIR OI10_r100 4h`: `n=11,332`, `g=+7.2b` (`t_naive=+3.63`, **5/5 yrs+: `+8.3/+2.6/+3.8/+11.6/+12.8`**) vs `WALL` `-4.8b`, `CTRL` `-1.6b` — **BUT `DAY g=-1.0b / net=-11.0b (t_day=-0.45, Sh=-2.42)`**.
  - `H8_AIR OI10_r100 24h`: `n=4,741`, `g=+17.1b / net=+7.1b` (`t_naive=+2.74`, `22:+28.0 / 23:-1.6 / 24:+20.3 / 25:+23.2 / 26:+8.6`) vs `WALL` `-0.9b`, `CTRL` `-0.1b` — **BUT `DAY g=+9.1b / net=-0.9b (t_day=+1.21, Sh=-0.06)`**.
  - `H8_AIR OI15_r150 24h`: `n=3,583`, `g=+21.3b / net=+11.3b` (`t_naive=+2.75`) — **BUT `DAY g=+8.7b / net=-1.3b (t_day=+0.96, Sh=-0.07)`**.
  - `H6b OI10_r100 LONG 24h`: trade `g=+26.7b` (`t_naive=+3.84`), **BUT `DAY g=-12.4b (t_day=-1.33)`**!
  - `H6b OI10_r100 SHORT 24h`: trade `g=-6.4b` (`t_naive=-0.88`), **DAY `g=-36.6b (t_day=-3.63)`**!
  - **Key diagnosis:** Massive gap between trade-weighted (`+17b` to `+27b`) and daily equal-weight (`-12b` to `+9b`) proves **isolated 1-coin days lose badly, while synchronized multi-coin OI-build waves carry the positive return** -> test **H9 (Market-Wide OI Breadth)** next!
