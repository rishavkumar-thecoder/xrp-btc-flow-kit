# HTX6b — Amendment A1 (pre-registered, sealed BEFORE any dispatch)

Lane: `HTX_HTX6_COLLECTION_R1_A1` · data-only · engine frozen · **UNSPENT**
Taking over the HTX lane from the parallel AI at its seal `4ce82a7` (worktree clean, 0 in-flight runs).

## 0. Why this amendment exists (evidence, not opinion)

`htx6b_census.json` — **514 metadata-only HEAD probes, 0 body bytes received**, 404s confirmed 3×:

| Finding | Evidence |
|---|---|
| `2026-05-27` **BTC_perp + XRP_perp trades and klines are genuinely absent** | `404,404,404` (BTC_perp klines `404,404,504,504`) |
| May **spot** feeds are complete | 32/32 files present, both spot feeds |
| **HTX Vision archive ENDS at file `2026-08-04`** | every one of the 8 series is `404` from `2026-08-05` through `2026-09-01` |
| August therefore yields **exactly 3 complete UTC days** | files Aug-01..04 present ⇒ UTC Aug-01, 02, 03 complete; Aug-04 needs the absent Aug-05 file |
| `2026-04-27` both perp **klines** absent (already disclosed by prior lane) | `404,404,404` |

**A full 8/8 August is not obtainable at this publisher.** No gate change can create bytes that
do not exist. August is collected as an explicitly **PARTIAL** month, never as a full month.

## 1. Scope

- Full months: `2026-01 .. 2026-07`.
- `2026-08`: **PARTIAL only**, pre-registered `utc_days = [08-01, 08-02, 08-03]`,
  `last_file = 2026-08-04`. Requires `--partial`; `--partial` on any other month is refused;
  `2026-08` without `--partial` is refused. HF prefix `parquet_htx_2026-08_partial`
  (the regex **rejects** a plain `parquet_htx_2026-08`).
- Sealed tail `2026-09 .. 2026-11` remains refused. `2026-12` never in scope.

## 2. The UTC+8 subtlety (corrects the prior plan)

HTX file `D` covers UTC `[D-1 16:00, D 16:00)`. **One absent file damages TWO UTC days.**
Absent `2026-05-27` ⇒ UTC `2026-05-26` loses its last 8 h and UTC `2026-05-27` loses its
first 16 h. Both days are quarantined for both perp feeds. Excluding only "the UTC+8 day"
would have silently published two half-empty days as usable.

## 3. New outcome: QUARANTINED / UNVERIFIED — not a wider PASS

- Absent **trades** file ⇒ affected UTC days **QUARANTINED** (data genuinely missing; the 1 m
  grid forward-fills, so these days must never be used for signals).
- Absent official **kline** file ⇒ affected UTC days **UNVERIFIED** (tape present, but no
  independent anchor exists).
- Both are persisted for calendar completeness, published in `htx_quarantine_YYYY-MM.json`
  (uploaded to `meta/`), and excluded from `usable_days`.

**Absence must be proven, not assumed.** A 404 is accepted only after **3 independent
confirmations** (`404,404,404`). Any other sequence (`404,404,200` / `404,404,504`) ⇒ FATAL,
refusing to quarantine. HTTP 5xx is retried by the downloader and can never become a quarantine.

**Pre-registered caps** (exceed any ⇒ FATAL, nothing quarantined):
`≤1 absent trades file per feed per month` · `≤2 per month total` · `≤2 quarantined UTC days per feed`.
A PARTIAL month must have **every** pre-registered file present.

## 4. Added strength (not relaxations)

1. **sha256 hash-lock of every source file** (trades *and* klines) recorded in `rep["sources"]`.
   The prior HTX lane discarded the digest — this closes a real lineage gap.
2. **Parquet sha256** recorded, enabling byte-identity regression checks against prior runs.
3. **Gates computed on clean days only**: the candle comparison *and* the G4b cross-venue
   side confirmation both exclude quarantined/unverified minutes.
4. **G8 — no undeclared empty day**: any UTC day with zero reconstructed volume that is not a
   declared quarantine day ⇒ FATAL.
5. Quarantine sidecar always written and uploaded, so downstream research can exclude mechanically.

## 5. Unchanged

Engine sha `1dc8ca7e…` (frozen, never imported for testing) · allowlist
`{futures.htx.com, data.binance.vision}` · 1440-minute UTC grid · rows = days×1440×4 ·
parquet round-trip · spot/perp sanity · strict UTC window filtering · sealed-tail refusal ·
HF isolation to `parquet_htx_*` · **UNSPENT** (no strategy may read these bytes).

## 6. Inherited relaxations from the prior lane — DISCLOSED, not hidden

These were introduced by the parallel AI before this takeover. They are retained (reverting
them would break already-landed months) but are recorded here as honest limitations:

| Inherited change | Consequence for research |
|---|---|
| p99.9 close tolerance `5e-4 → 1.5e-3` (median still ≤1e-6) | up to 15 bps tail price disagreement tolerated on thin spot |
| spot subset-volume rule extended `BTC_spot → both spot feeds`, and the spot branch only **logs** (never raises) | **HTX spot volume magnitude is NOT trustworthy**: May BTC_spot median ratio 0.932, Jan 0.21–0.38. Only *price* and *side direction* are validated on HTX spot |
| G4b thresholds for `XRP_spot` lowered to `\|r\|≥0.015, \|t\|≥4.0` | HTX XRP-spot side identification is weakly confirmed (Jan r=0.057, Feb 0.045) |
| missing official klines skipped | Apr-26/27 perp minutes have **no independent anchor** |

**Recommendation for the first test:** use HTX **perpetual** feeds for magnitude-sensitive
signals; treat HTX **spot** as direction/price-only, or down-weight it. This is a data-quality
fact, not a strategy result.

## 7. Verification plan

35/35 offline tests (9 adversarial) before dispatch. Then, under one homogeneous A1 seal:
May (quarantine) → Aug PARTIAL → re-run Jan/Feb/Mar/Apr/Jun/Jul so the whole HTX layer is
hash-locked and uniformly classified. Re-run months must reproduce the **same parquet byte
count** as the prior seal (proof that A1 changed gates/disclosure only, never reconstruction).
Independent audit + HF landing proof + ledger + UNSPENT registration.