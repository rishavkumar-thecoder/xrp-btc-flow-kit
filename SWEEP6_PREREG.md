# SWEEP6_PREREG — Consolidated all-6-venue × 4-feed Family A full census (571 configs)

**Status:** PRE-REGISTERED. Sealed by git commit BEFORE any dispatch. DESCRIPTIVE / HYPOTHESIS-GENERATING.
Nothing here certifies. This is the FIRST strategy spend on the pristine Bybit/OKX/KuCoin/Gate/HTX layers.

**Owner lane:** `sweep6-full` (this AI). **Distinct from** the parallel AI's `pool6-sweep` lane
(commit `66f63fb`, run `50338505217`), which runs 524 NONE cells on 4 panels and EXCLUDES HTX BTC-spot.
This lane implements the user's literal spec: **all six exchanges contribute to every one of the four feeds**,
including HTX BTC-spot, on a single constant-membership day mask, and runs the FULL 571 Family A universe.

## 1. Panel definition (the only thing that changes vs Binance-only)
For each UTC minute and each feed in SERIES = [(BTC,spot),(BTC,perpetual),(XRP,spot),(XRP,perpetual)]:
```
buy_usd[feed]  = Σ_v taker_buy_quote_volume_v[feed]
sell_usd[feed] = Σ_v max(quote_volume_v[feed] − taker_buy_quote_volume_v[feed], 0.0)
```
summed over v ∈ {binance, bybit, okx, kucoin, gate, htx}. All feeds USDT-quoted → identity FX (no conversion;
disclosed). Pooling formula verbatim from `lovo_ablation_dec01/lovo_ablation.py` and `panel.build_day`.
**Everything else is the frozen engine** `analyze_locked.py` sha `1dc8ca7eb15ddc0afb8458d0e028abaa69eef094cfb0e51f17727a308a0beea6`:
rate = lagdiff(ratio(buy,sell,W),K) → threshold θ → all-4-feed unanimity → joint AND across windows →
fresh-edge entry next open, opposite-signal exit, STOP=0.6%, LO=10, N=1440. Fees net13=2.6 / net50=10.0 bps RT.
**Execution OHLC = Binance XRP-perp reference** (cfg reference_feed), zero slippage/funding — unchanged.
Signal comes from the consolidated flow; fills stay on Binance reference prints (basis risk disclosed).

## 2. Day mask — constant membership, fail-closed
Teacher Jan 1 – Aug 31 2026. HTX archive ends Aug 3 (Aug 4–31 absent, proven 404×3). Common days where
ALL 6 venues × 4 feeds are present AND clean:
```
Jan1–Aug3 = 215 days
 − OKX quarantined {2026-02-07, 2026-03-28}            (2)
 − HTX unusable    {2026-04-26, 2026-04-27, 2026-05-26, 2026-05-27} (4)
 = 209 days
```
Exclusions read from authoritative HF sidecars `meta/okx_quarantine_*.json`, `meta/htx_quarantine_*.json`.
**Builder raises if any minute of any feed has ≠ 6 sources** (no silent membership drift). Same 209 days for
every config and for the Binance-only anchor panel (apples-to-apples).

## 3. Configuration universe — FULL 571 (grid CROSS_AUDIT_R3, sha 3101720738fba3c8…, cap 600)
- 524 NONE census rows = 522 cells + 2 mixed-K (frozen A.sim).
- 35 audit-axis = 7 cells × {STOP_static_10, STOP_atr60_25x, MODE_long_only, MODE_short_only, MODE_drift_240}
  via frozen `cross_audit_study.sim_custom` port (equivalence-gated: static_06/both == A.sim trade-for-trade EVERY day).
- 12 tighten = 3 cells × buffers {NONE,10,15,20} via frozen `refine_tighten_study.sim_tighten`
  (equivalence-gated: NONE == A.sim trade-for-trade EVERY day).
Reconciliation: inventory header 571 = 524 + 35 + 12; its sub-count column summed to 569 because the
th-ladder row undercounted by 2. Grid artifact is authoritative; n_total computed = 571 EXACT.

## 4. Equivalence gate (fail-closed, BEFORE any new spend)
Builder in Binance-only mode on Aug 1–31 (already SPENT) → `cross_audit_study.run_census(aug_mode=True)`
→ all 53 embedded Aug anchors must reproduce EXACTLY (AGG fields). Proves the new builder + frozen census
path are byte-identical to the spent BN4 results. Any mismatch → STOP, no spend.

## 5. Multiplicity + selector (pre-registered)
571 tests on one window. Benjamini–Hochberg FDR at α=0.05 across the 571 net13 totals (one-sided sign test
vs 0 using per-day net13). Output = multiplicity-controlled HYPOTHESIS list, never certification.
**Stability selector (user philosophy): consistency, not argmax** — rank by months_pos (of 8) and
ex_best_day/ex_best_trade survival, NOT by raw net13. No argmax-then-retest. No promotion.

## 6. Stage-2 sensitivity (pre-registered NOW, survivors only, after stage-1)
(a) re-run survivors EXCLUDING HTX BTC-spot from the USD pool (its tape/kline ratio 0.337–0.932 is known-bad);
(b) LOVO — drop each venue once; (c) 5-venue/241-day coverage check. If conclusions flip, FLAG, don't hide.
Stage-2 is descriptive robustness, not a new hypothesis search.

## 7. No-fire / protected
H_A (sole locked forward candidate, DO NOT TUNE), H_D (sealed one-shot never fired), forward Dec14→Jan12,
sealed Sep–Nov tail (seal_guard refuses). S10_K1_TH5 short appears only as the descriptive census row.

## 8. Spend accounting
This sweep SPENDS the 209 mask days on Bybit/OKX/KuCoin/Gate/HTX simultaneously (first evaluation).
Binance Aug already spent; Jan–Jul BN4 anchor reproduction is deterministic, not new spend.
Register spent_days in the ledger after completion. Zero strategy spend before the equivalence gate passes.

## 9. Discipline
Cloud-only (GitHub runners); laptop market-data bytes = 0 (reports only). No live exchange connections,
no order endpoints, no API keys for trading. Outputs strictly to GitHub Actions artifacts — ZERO writes to
any canonical HF prefix (parquet/, parquet_july/, parquet_bybit_*, parquet_okx_*, parquet_kucoin_*,
parquet_gate_*, parquet_htx_*). Engine hash-gated before AND after compute. Fail-closed, no auto-retry.
Parallel lanes (pool6 / BIG_EXTRA / KuCoin / Gate / HTX) untouched; push rebased over their commits,
pathspec-limited to this lane's files only.

---
## Amendment A1 (2026-12-19) — HTX August partial-prefix resolution (implementation fix; scope UNCHANGED)

**Trigger:** full_pool run `50343444264` (seal `c9e2545`) failed fail-closed in 53 s:
`RuntimeError: NO HF PARQUET for htx 2026-08`. Job log preserved: `sweep6_fullpool_joblog.txt`.
Root cause: `resolve_hf` looked only under `parquet_htx_2026-08/`; the HTX6b lane published August
under **`parquet_htx_2026-08_partial/`** (Aug 1–3 only; archive ends 08-04, proven 404×3). The
pre-registered 209-day mask already cut at Aug 3 — the resolver simply did not know the partial
prefix. Secondary defect: a missing (venue, month) was silently skipped at resolve time, producing
a late crash in the builder instead of an early STOP. Zero spend occurred (failure before compute).

**Change (disclosed, strictly tighter):**
1. HTX Aug resolves ONLY to `parquet_htx_2026-08_partial` (exactly one parquet). If a full-month
   `parquet_htx_2026-08/` prefix also exists → ambiguous publication → STOP. No faking of a full month.
2. Every missing (venue, month) now RAISES at resolve time — no silent skips.
3. Day coverage stays enforced by `load_month` (each requested day exactly 1440 rows/feed) and
   `build_panel` membership gates. Mask, pooling formula, engine, grid, fees, selector: UNCHANGED.

**Verification:** 24/24 offline tests (8 new T7 resolver checks: partial-only ACCEPT; missing,
ambiguous-both, full-only, missing-month, duplicate-parquet all REJECT). Equiv + probe are RE-RUN
under the NEW seal before any full dispatch (old-seal PASSes archived in `sweep6_status_pre_a1.json`,
not reused). Failed run `50343444264` archived, never retried. Driver hardened (laptop-side only):
a failed run is now recorded FAIL before artifact fetch, so the state always reflects the verdict.

---
## Amendment A2 (2026-12-19) — bounded retry for TRANSIENT HF transport errors only

**Trigger:** A1 probe run `50345698764` failed before any data was read:
`429 Too Many Requests` on `GET /api/datasets/.../tree/main` (job log `sweep6_probe_a1_joblog.txt`).
HF rate-limited the repo listing — the parallel lane downloads from the same dataset concurrently.
The A1 resolver logic never executed; zero spend. The A1 equiv run `50345321550` PASSED
(53 anchors EXACT, loop==frozen) 53 s earlier, proving the seal itself is sound.

**Change (transport-only, disclosed):** `_hf_retry` wraps the three HF call sites (repo listing,
quarantine sidecars, monthly parquet downloads): 5 attempts, 20/40/80/160 s backoff, retry ONLY on
429/5xx/connection errors. 401/403/404 and every other error re-raise immediately — a missing file
still fails closed. No change to mask, pooling, engine, grid, fees, selector, or any data semantics.

**Verification:** 28/28 offline tests (4 new T8: 429-retry-succeeds with exact backoff sequence,
404-no-retry, bounded-5-attempts, first-try-no-sleep). Equiv + probe re-run under the NEW seal
before any full dispatch; the A1 probe FAIL is archived (`sweep6_status_pre_a2.json`), never
retried as a verdict. Driver unchanged (fail-closed, no auto-retry at the orchestration layer).
