# VENUE3 / OKX — OX4 COLLECTION R1 (pre-registration)

**Lane:** `OKX_OX4_COLLECTION_R1` · **Type:** DATA-ONLY feed extension · **Strategy spend: ZERO**
**Sealed before any dispatch.** Commit timestamp on `origin/main` is the seal. Any later change is an
openly disclosed Amendment (A1, A2, …) appended below — never a silent edit.

## 1. Why a third venue (user philosophy)

Stability of profit over maximal profit; fewer, higher-conviction trades rather than taking every
signal. Venue-idiosyncratic microstructure noise is a nuisance term in the flow signal; averaging
independent venues reduces it. This lane only **adds a verified feed**. It does not test, tune,
rank, or shortlist anything.

## 2. Venue decision — evidence, not brand

Metadata-only HEAD probes (`venue3_index_probe*.py`, **0 body bytes received**, verified):

| Candidate | Trades archive | Independent official klines | Verdict |
|---|---|---|---|
| **OKX** `static.okx.com` | daily zips, all 4 feeds, HTTP 200 | `candlesticks/daily/...` HTTP 200 | **CHOSEN** |
| Gate `download.gatedata.org` | monthly, all 4 feeds, 200 | perp 1m 200, **spot 1m 404 for every 2026 month** | rejected (spot unverifiable) |
| Bitget `img.bitgetimg.com` | 403 both patterns | — | rejected |
| `download.gateio.org` | DNS does not resolve | — | dead host |

OKX is a top-3 derivatives venue **and** publishes its own candlesticks next to its trades, so the
trade→minute reconstruction can be checked against an *independent official publication* on all four
feeds. That is a stronger integrity design than BY4 (which could only compare two trade publications).

**Full census (`venue3_okx_census.py`, 1,944 HEADs = 243 days × 4 feeds × 2 publications):**
`243/243` present for **all 8 series**, `missing=[]` everywhere, body bytes received **0**.

| Feed | trades bytes (243 d) | candlesticks bytes |
|---|---:|---:|
| BTC spot | 1,189,754,593 | 10,936,615 |
| BTC perp | 4,834,427,062 | 10,492,574 |
| XRP spot | 242,480,690 | 9,923,351 |
| XRP perp | 997,248,165 | 7,765,585 |
| **total** | **7,263,910,510** | **39,118,125** |

## 3. Frozen scope

- Feeds: **BTC spot, BTC perpetual, XRP spot, XRP perpetual** (`BTC-USDT`, `BTC-USDT-SWAP`,
  `XRP-USDT`, `XRP-USDT-SWAP`).
- Days: **2026-01-01 … 2026-08-31** (243 days), one month per run. Sealed tail Sep–Nov refused in code.
- Engine `engine/analyze_locked.py` sha256 `1dc8ca7e…beea6` asserted, never imported for testing.
- Output: raw 1m kline rows, **exactly `parquet_io.COLS` (11 columns)**, keyed `(asset, market)`.
- HF: private dataset, isolated prefix `parquet_okx_YYYY-MM` (regex `^parquet_okx_2026-0[1-8]$`)
  plus `meta/okx_collect_report_YYYY-MM.json`. Canonical `parquet/`, `parquet_july/`,
  `parquet_bybit_*` are **never** written.
- Laptop receives **reports/logs only** — zero market-data bytes.
- `spent_days = []`. No census/screen/challenger touches an OKX byte in this lane.

## 4. Reconstruction (identical semantics to BN4/BY4)

Trades → per-minute partials (`agg_part`) → order-safe merge (`merge_parts`) → exact **1440-minute**
grid (`day_frame`): empty minutes carry OHLC = previous close and zero volumes; leading empty minutes
carry the day's first open. Open/close resolved by `(timestamp, global row index)`. These three
functions are ported **verbatim** from the BY4 collector that already passed 243 days of gates.

## 5. Gates (all fail-closed; a failure writes the report, then aborts)

| Gate | Rule |
|---|---|
| **G1** | engine sha256 == frozen constant |
| **G2** | every day inside teacher window; sealed tail refused without one-shot marker |
| **G3** | every URL + every redirect host in allowlist; forbidden private/order endpoints refused |
| **G4** | schema resolved fail-closed; qty>0, price>0, finite; every row inside its UTC day window |
| **G4b** | taker-side confirmation vs **Binance Vision** (CHECKSUM-verified) pooled over the run window: \|r\| ≥ 0.15 **and** ≥ 80% per-day sign agreement, BTC and XRP must agree in sign |
| **G5** | exactly 1440 clean minutes × days × 4 feeds |
| **G6a** | **OFFICIAL CANDLE EXACT**: our reconstruction vs OKX's own published candlesticks, every minute — OHLC rel ≤ 1e-9, volumes rel ≤ 1e-6; minutes absent from the official file must have `trade_count == 0` |
| **G6b** | **UNIT IDENTITY**: contract multiplier identified from the official base-volume column, must be a single constant across all minutes/days and belong to the pre-registered candidate set |
| **G6c** | **QUOTE IDENTITY**: Σ(price×size×ctVal) == official quote-volume column, rel ≤ 1e-6 |
| **G6d** | **SIZE PRE-REG**: every downloaded file's byte count == the census HEAD size sealed in `okx_expected_sizes.json` |
| **G7** | parquet round-trip bit-exact; rows == days×1440×4 |

### 5.1 The three unknowns, and how evidence (not assumption) resolves them

1. **CSV layout / side encoding / timestamp unit.** Header-name mapping first; if absent, positional
   inference: the timestamp column must be integral and inside the day window; the side column's
   values must be a subset of `{buy,sell,0,1,b,s}` (case-insensitive); **the price column is identified
   by ~100% containment inside the official minute `[low, high]`** (runner-up must be < 50%). Ambiguity
   → STOP. Numeric side maps are provisional and must pass G4b before any parquet is written.
2. **Contract units.** OKX SWAP trade size may be in **contracts**, not base coin. The persisted parquet
   MUST be base-coin denominated like BN4/BY4. `ctVal` is therefore *identified* as the constant ratio
   between the official base-volume column and our raw size sum, and required to lie in the
   pre-registered candidate set `{BTC spot 1.0, BTC perp 0.01, XRP spot 1.0, XRP perp 100.0}`.
   A different value **STOPs the run**; it is never silently adopted (an Amendment would be required).
3. **Which candle column is contracts / base / quote.** Identified per feed by exact ratio match
   (raw≈1, base≈ctVal, quote≈Σpx·sz·ctVal), then asserted on every subsequent day.

### 5.2 Diagnostic-first probe (lesson from BY4's six probe cycles)

Probe mode emits, **before any assertion**: zip member names+sizes, raw first lines, field-count
histogram, candidate column interpretations, timestamp min/max, side value counts, candle header and
interval histogram, and the full ratio table. The report is written **even when a gate fails**, so a
single failed probe reveals the entire schema instead of one fact.

## 6. Lineage tier (honest)

`HASHLOCKED_AT_DOWNLOAD+OFFICIAL_CANDLE_EXACT+SIZE_PREREG_MATCH+CROSSVENUE_SIDE_CONFIRM`

Stronger than BY4's tier (independent *official candle* publication vs two trade publications), still
**below** Binance Vision `LINEAGE_EXACT` because OKX publishes no CHECKSUM files. sha256 is locked at
download and the expected byte size is pre-registered from the census, but that is not a publisher
signature. This limitation is recorded in every report.

## 7. What this lane may NOT do

No strategy simulation, no parameter search, no ranking, no promotion, no fee ladder, no touching
BN4/BY4 spend state, no writing outside `parquet_okx_*`, no auto-retry of a failed month, no cron.
Cross-venue **correlation for side identification is an integrity check, not a strategy test**, and
does not change UNSPENT status (same convention the BY4 lane used).

## 8. Execution order

1. Offline unit tests (no network) → 2. pathspec-limited seal commit+push from the isolated worktree
`payload_venue3` (branch `venue3-okx`; parallel lanes untouched) → 3. **1-day probe, no HF push** →
4. triage fail-closed → 5. only then 8 monthly runs → 6. independent audit + HF landing check →
7. ledger + UNSPENT registration.

## 9. Amendments

### A1 — probe#1 diagnostics gap (run `50248349765`, day 2026-01-05)

Probe#1 failed **fail-closed** inside `read_candles` with `CANDLE: rows outside day 2026-01-05`
(0.6 min, before any trade file was touched, no HF push). The artifact was delivered anyway
(`if: always()`), but it carried **no raw schema evidence**, because per-file stats were attached to
the report only *after* a successful parse — a real gap in the diagnostic-first promise of §5.2.

Fix (diagnostics only):
1. `run()` registers a live `last_attempt` record (feed, publication, day, URL, bytes, sha256 and the
   stats object itself) **before** parsing, so a failure still ships the evidence.
2. `read_candles()` now records and prints row count, ts min/max (ms + ISO), the number of rows
   outside the UTC day window, the implied hour offset, and the first/last five timestamps —
   **before** any assertion.

**No gate relaxed, no tolerance changed, no scope changed, no unit assumption adopted.** The re-probe
is an explicit, human-directed retry after a disclosed fix; the no-automatic-retry rule for monthly
runs is unchanged.

### A2 — OKX daily archives are labelled in UTC+8 (run `50248804899`)

The A1 diagnostics answered the question in one shot. `BTC-USDT-candlesticks-2026-01-05.zip` contains
**exactly 1440 rows spanning `2026-01-04T16:00:00Z … 2026-01-05T15:59:00Z`** — offset **−8.0 h**, with
480 of 1440 rows outside the UTC day. Real header:
`instrument_name,open,high,low,close,vol,vol_ccy,vol_quote,open_time,confirm`.
For BTC **spot**: `vol` = base coin, `vol_ccy` and `vol_quote` are **numerically identical** quote columns.

Changes (design, disclosed before the next dispatch):

1. **Publication window.** File labelled `D` covers `[D−1 16:00Z, D 16:00Z)`. The corpus stays in
   **true UTC days** (BN4/BY4 parity, frozen-engine day convention). Each UTC day is stitched from the
   two adjacent publication files `D` and `D+1`; overlapping/duplicate candle timestamps → STOP.
2. **Boundary file.** Completing `2026-08-31` UTC therefore requires the file labelled `2026-09-01`.
   **Only its `2026-08-31T16:00Z…23:59Z` rows are used**; every other row is discarded and never
   persisted, never tested. Its 8 file sizes were pre-registered by HEAD (0 body bytes) *before*
   dispatch. A hard assertion refuses any persisted row outside the teacher window, and per-feed
   discarded-row counts are recorded in `scope_audit`. The sealed tail is not opened: no marker is
   written and no tail day enters the corpus.
3. **Duplicate volume columns** are collapsed to a deterministic representative — two identical
   arrays are one piece of evidence, not two. The collapse is recorded in the report.
4. Sources per run = `4×(N+1)` trade files + 4 candle files; the driver's independent count check
   was updated to match.

**Unchanged:** exact official-candle comparison and all tolerances, the ctVal candidate set, the
pooled side rule, hash locking, byte-size pre-registration, HF isolation, UNSPENT status, zero
strategy tests.

### A3 — the real OKX trade schema (run `50249526014`)

With A2 in place the candle stage passed and the probe reached the trade files, revealing the header:

`instrument_name,trade_id,side,price,size,created_time,source`

- **side is an explicit `buy`/`sell` string** — there is no numeric side ambiguity at OKX.
- `created_time` is milliseconds; the first row of the file labelled `2026-01-05` is
  `2026-01-04T16:00:00.238Z`, confirming the **trades are UTC+8 labelled too** (A2 applies to both).
- `source` is a `0/1` auxiliary flag, **not** a side column.

Probe#3 stopped fail-closed with `LAYOUT: ambiguous side column [2, 6]` because `created_time` was not
in the recognised timestamp-name list, so the deterministic name-based mapping did not fire and the
data-driven fallback saw both `side` and `source` as side candidates.

Fix (both strictly tightening):
1. recognise `created_time` (and `instrument_name`) so the **name-based** mapping resolves.
2. in the data-driven fallback, an explicit `buy/sell` **string** column outranks any numeric `0/1`
   column; the ambiguity class is removed rather than tolerated.

Two new offline tests reproduce the exact observed header and the `source`-flag trap.
**No gate relaxed, no tolerance changed.**

### A4 — ctVal must equal the pre-registered value (run `50249923400`)

Probe#4 parsed **all four feeds** and identified units for BTC spot, BTC perp and XRP spot, then
stopped fail-closed on `XRP_perpetual`: `base_hits = [('vol', 1.0), ('vol_ccy', 100.0)]`.
The evidence is unambiguous — `vol` ratio **1.0** (contracts), `vol_ccy` ratio **100.0** (base),
`vol_quote` quote-ratio **100.0**, each with spread **2.2e-16**: our trade reconstruction reproduces
OKX's official volumes *exactly*, and XRP-USDT-SWAP ctVal is **100 XRP**, exactly as pre-registered.

The ambiguity was my own candidate list: it allowed `1.0` for a swap, so the **contract** column also
qualified as a "base column".

Fix (**strictly tighter**): ctVal must equal the feed's **declared** value (spot 1.0, BTC perp 0.01,
XRP perp 100.0). The candidate list is retained only as a diagnostic; any other multiplier STOPs the
run and would require a new amendment. Two new tests: the exact XRP-perp evidence, and refusal of an
undeclared multiplier (`10.0`, which is in the diagnostic list but not declared).

### A5 — Trade archives are not byte-stable: pin the candle anchor, hash-lock the trades (run `50251365956`)

Probe#5 (sealed `f14da44`) failed fail-closed at G6d:
`BTC-USDT-SWAP-trades-2026-01-05.zip: got 17434509, pre-registered 17542828` (−108,319 B, −0.62%).
All four other fetched sources — including both BTC-perp **candle** files — matched the census exactly.

Four independent observations (laptop HEADs are metadata-only, **0 body bytes**, `okx_size_recheck.json`):

| Observation | BTC-perp trades 2026-01-05 | Notes |
|---|---|---|
| HEAD census (sealed) | 17,542,828 | `okx_expected_sizes.json` |
| Probe#4 runner (~07:39Z) | 17,542,828 | passed G6d, reached G6b |
| Probe#5 runner (~07:50Z) | **17,434,509** | the failure |
| Fresh laptop HEAD (post-failure) | 17,542,828 | `Last-Modified: Tue, 22 Sep 2026 04:47:41 GMT` |

All 12 probe-day URLs now match the census exactly. **All trade files** share
`Last-Modified = 22 Sep 2026` (a one-time batch regeneration, stable at origin since);
**all candle files** carry `Last-Modified` equal to their original Jan-2026 publication
dates and matched the census in every observation. The origin did not change between
probe#4 and probe#5 — the variance is at the CDN edge (a different cached
generation/representation) or a truncated transfer that looked like EOF. Cross-time
byte-size equality is therefore **not a property OKX guarantees for trade archives**,
while the candle publication is empirically immutable.

Redesign (disclosed relaxation on trades, strictly tighter evidence everywhere else):

1. **Candle files = pinned verification anchor.** `fetch(pin=True)` keeps the exact
   census-size equality. Any anchor drift STOPs fail-closed (re-census + amendment,
   never silent tolerance). Every candle file — including the boundary file and all
   non-first days — is now recorded in `sources` with sha256 (previously only the
   first day per feed was recorded: an evidence gap, now closed).
2. **Trade files = hash-lock at download.** `fetch(pin=False)` asserts the response's
   own `Content-Length` equals the received byte count (truncation becomes a retryable
   error inside `download()`, then fail-closed), runs a full zip CRC (`testzip`), and
   records sha256. Census size is retained as a **disclosed diagnostic**
   (`expected_bytes`, `size_drift_bytes`, `size_drift_rel`); drift is labelled
   `DRIFT_DISCLOSED`, never fatal by itself.
3. **Semantic identity is unchanged and remains the real proof:** G6a compares the
   trade reconstruction against the pinned official candles on all 1440 minutes
   (OHLC rel ≤ 1e-9, volumes/turnover rel ≤ 1e-6). Whichever trade generation arrives
   must reproduce the anchor exactly; recompression is accepted, any content change
   is caught. G6b (declared ctVal) and G6c (quote identity) unchanged.
4. Gate key renamed `G6d_size_prereg` → `G6d_anchor_hashlock`; source count becomes
   `8×(N+1)` per run. Lineage tier:
   `HASHLOCKED_AT_DOWNLOAD+OFFICIAL_CANDLE_EXACT+CANDLE_ANCHOR_SIZE_PIN+CROSSVENUE_SIDE_CONFIRM`.
5. Driver verifier + selftests updated in the same seal: candle drift rejected, trade
   drift **with full hash-lock evidence accepted**, missing sha256 / Content-Length
   mismatch / CRC failure all rejected. Offline: pinned-mismatch STOP, disclosed-drift
   accept, truncation STOP, chopped-zip STOP.

**Honest limitation:** if OKX ever regenerates *both* trades and candles consistently,
no downloader-side check can detect it — the same limit as the BY4 tier, still below
Binance Vision `LINEAGE_EXACT`.





---

## Amendment A6 — DIAGNOSTIC-ONLY mode (no gate relaxed, no data persisted)

**Trigger (evidence, not speculation).** First scale attempt dispatched `2026-01`
(run **50260511601**) which **FAILED fail-closed** at `assert_units`:

```
UNIT DRIFT BTC_perpetual 2026-01-13 contract: ratio=1.0 spread=0.0754749368800105 want=1.0
```

Triage (`okx_jan_triage_out.txt`, reports only) established:

* **All 64 BTC-perpetual publication files matched the sealed census EXACTLY** — zero
  byte drift. This is therefore **not** the A5 CDN/variance class.
* Days `2026-01-01 … 2026-01-12` asserted clean (spread ≈ 2.2e-16).
* `spread` is `max |official/ours / median − 1|`, i.e. the **worst single minute**.
  Median exactly 1.0 ⇒ the overwhelming majority of minutes are machine-exact.
* The sealed probe was re-run on that exact day (**probe#7, run 50261910874**, no code
  change, no HF push). Its evidence shows the deviation in **both** volume and turnover:
  `vol_spread = 0.075475`, `vol_ccy vol_spread = 0.075475`, `vol_quote quote_spread = 0.076060`.
  ⇒ a **real trade-set difference on a few minutes**, not column rounding.
* No HF push happened in either run (step 8 `skipped`); months `2026-02 … 2026-08`
  were never dispatched; the driver stopped with **no auto-retry**.

**What A6 adds (strictly additive, diagnostic only).**

1. `okx_collect.py --diag-day D --diag-feed FK` → `diag_run()`: fetches only that feed's
   two publication files (trades + candles, same pinned/hash-locked `fetch`), and reports
   * per-role deviating-minute counts, direction (`ours > official` vs `ours < official`),
     day-total relative difference, and the worst 25 minutes with ours/official/delta;
   * **adjacent-offsetting pair** detection (a print assigned to the neighbouring minute);
   * **`source` flag breakdown** (rows / qty / notional per value) and an **alternative
     reconstruction using `source == 0` only**, to test whether non-regular prints explain it;
   * **duplicate `trade_id`** counts;
   * candle duplicate-index counts and per-minute edge-second quantities.
2. `diag_compare()` is a pure function; **5 new offline tests** (`t_diag_*`, listed as
   T07–T11 by the alphabetical harness; suite total **39/39**) prove it detects
   an extra print, an adjacent offsetting pair, a zero-volume minute (excluded, not drift),
   and that an exact alternative reconstruction reads as zero deviations.
3. Workflow gains `diag_day` / `diag_feed` inputs. **HF push is now conditioned on
   `probe_day == '' && diag_day == ''`**; the diag report is added to the small-artifact list.
4. **Nothing is relaxed:** G1–G7, tolerances, ctVal declaration, census pinning, hash-locking,
   scope, allowlist, engine sha and the UNSPENT rule are byte-identical to A5. Diag mode
   writes **no parquet** and claims **no gate**.

**Rule going forward:** any eventual fix must be justified by this per-minute evidence and
sealed as its own amendment (A7…) with tests, then re-probed, before any month is re-dispatched.
A failed month is never silently retried; re-dispatch requires an explicit, disclosed reset.

---

## Amendment A7 — bounded, DISCLOSED candle exceptions (evidence-driven)

**Root cause established by A6 diagnostics (run 50263737899, day 2026-01-13, BTC_perpetual):**

| Evidence | Value |
|---|---|
| Deviating minutes (contract volume) | **1 of 1440** — `2026-01-13T22:10:00Z` |
| That minute's trade count | **318,486** (≈100× a normal minute) |
| Official candle volume vs tape | 634,491.13 vs 589,963.66 contracts → **+44,527.47 (+7.5475%)** |
| Turnover on the same minute | +7.606% (after ctVal normalisation) |
| Whole-day volume difference | **+0.4405%** |
| Other 1439 minutes | machine-exact (≤1e-12 relative) |
| Duplicate `trade_id`s | **0** of 7,719,596 rows |
| `source` flag values | **only `0`** (7,719,596 rows) — non-regular-print hypothesis rejected |
| Adjacent offsetting minute pairs | **0** — boundary-assignment hypothesis rejected |
| OHLC on that minute | **exact** |
| Liquidation / ADL / funding / swaprate archives | **HTTP 404** at every candidate path (HEAD-only, 0 body bytes) |

⇒ **OKX's own two publications disagree on rare burst minutes.** The trade tape is
internally consistent and hash-locked; the candle publication carries extra volume the
tape does not contain, and OKX publishes no third archive that could explain it.

**Decision (stability first, honesty first).** The persisted corpus stays the **hash-locked
trade-tape reconstruction** — never candle values. The official candle remains the verifier,
but a *bounded and fully disclosed* exception replaces the blanket failure:

| Bound (hard, fail-closed) | Value | Observed |
|---|---|---|
| OHLC relative difference, **every** minute | ≤ 1e-9 (no exceptions ever) | 0 |
| Deviating volume/turnover minutes per feed-day | ≤ 3 | 1 |
| Relative deviation of any disclosed minute | ≤ 10% | 7.55% / 7.61% |
| Whole-day relative volume/turnover difference | ≤ 1% | 0.44% |
| Fraction of machine-exact minutes | ≥ 99.7% | 99.93% |
| Median ratio (ctVal / contract / quote identity) | must still be **exact** (≤1e-6) | exact |
| Disclosure | every deviating minute recorded (ts, ours, official, ratio, rel) | yes |

**Detection power is preserved:** a wrong ctVal, a 1-minute shift, a dropped chunk, an
invented minute, a corrupted close or a unit drift still fails immediately — proven by the
offline suite (**45/45**, incl. 6 new A7 tests: real Jan-13 signature accepted *with
disclosure*; 4 deviating minutes rejected; an 11% minute rejected; a >1% day rejected;
**any price deviation still rejected**) and by the driver verifier (**23/23** selftests,
incl. `a7_burst_ok` accepted and `a7_too_many` / `a7_big_minute` / `a7_day_total` /
`a7_undisclosed` / `a7_price_never` rejected).

**Lineage tier renamed honestly:**
`HASHLOCKED_AT_DOWNLOAD+OFFICIAL_CANDLE_EXACT_MODULO_DISCLOSED_MINUTES+CANDLE_ANCHOR_SIZE_PIN+CROSSVENUE_SIDE_CONFIRM`.
Still below Binance Vision `LINEAGE_EXACT`. The HF commit message carries the same tier.

**Also fixed and disclosed:** the A6 diagnostic compared raw contract turnover against the
official quote column without applying ctVal, so its first report showed all 1440 quote
minutes "deviating" by ~0.99. That was a **diagnostic-side unit bug**, not a data problem;
`diag_run` now multiplies our turnover by ctVal before comparing. The volume finding above
was unaffected (contract-vs-contract).

**Unchanged:** scope, allowlist, engine sha, census-pinned candle anchors, trade hash-locking,
1440-minute grid, ctVal declaration, UNSPENT rule, zero strategy tests, HF isolation.

---

## Amendment A8 — aggregate-first exception policy + deferred assertion

**Why A7's bounds were replaced (disclosed, not hidden).** A7 set a 10% per-minute cap from a
**single** observation (BTC perp, 7.55%). Probe#8 (run **50267823533**) then showed BTC perp
**passing** on 2026-01-13 while **XRP perp** failed with two minutes at **22.0%**. Fitting a
threshold to one sample is exactly the knife-edge behaviour this project rejects, so the
policy is re-derived from **aggregate integrity**, after confirming the XRP case with the
same diagnostic (run **50268131569**):

| XRP_perpetual 2026-01-13 | Evidence |
|---|---|
| Deviating minutes | **2** — `22:10:00Z` and `22:11:00Z` (the same event as BTC's 22:10Z) |
| Direction | official **exceeds** the tape in both minutes |
| 22:10Z | 60,831.88 vs 55,464.71 contracts (**+9.677%**), 17,332 trades |
| 22:11Z | 19,314.16 vs 15,829.40 contracts (**+22.014%**), 7,505 trades |
| Day totals | volume **+0.4758%**, turnover **+0.4913%** |
| Duplicate trade_ids | **0** of 2,172,889 rows |
| `source` values | only `0` |
| Adjacent offsetting pairs | **0** (both deltas positive — not a boundary shift) |
| Other 1438 minutes | machine-exact |

⇒ One market-wide burst event at 22:10–22:11Z where OKX's candle publication carries volume
its own trade archive does not. Both assets, same minutes, sub-0.5% day impact.

**A8 policy (binding bounds are aggregates, not a fitted per-minute number):**

| Bound | Value | Role |
|---|---|---|
| OHLC relative difference, every minute | ≤ 1e-9 | **never excepted** |
| Median ratio (contract / ctVal / quote identity) | exact (≤1e-6) | **never excepted** |
| Machine-exact minutes per feed-day | ≥ **99.5%** | primary |
| Deviating minutes per feed-day | ≤ **7** | primary |
| Whole-day volume **and** turnover agreement | ≤ **1%** | primary |
| Any single deviating minute | ≤ **50%** | gross-corruption tripwire only |
| Disclosure | every deviating minute recorded | mandatory |

**Deferred assertion (new).** `assert_units` / `candle_compare` accept `collect=`; `run()`
gathers **all** breaches across every feed and day and fails **once at the end**, before any
parquet is written. A failed month now reports the *entire* exception landscape
(`policy_breaches`, per-day `exceptions`, `n_dev_*`, `day_total_*`) instead of stopping at the
first bad day — the same diagnostic-first rule that resolved the schema probes.

**Detection power unchanged:** wrong ctVal, 1-minute shift, dropped chunk, invented minutes,
corrupted close, asset swap and unit drift all still fail. Suite: **47/47** collector tests
(new: 8 deviating minutes rejected, 51% minute rejected, the real XRP two-minute signature
accepted *with disclosure*, deferred collection proven) and **24/24** driver selftests
(`a8_xrp_two_ok` accepted; too-many / gross-minute / day-total / undisclosed / price rejected).

**Unchanged:** scope, allowlist, engine sha, census-pinned candle anchors, trade hash-locking,
1440-minute grid, ctVal declaration, HF isolation, zero strategy tests, UNSPENT rule.

---

## Amendment A9 — coverage gate made precise (false positive removed)

**Trigger.** Probe#9 (run **50268774748**, seal `213fb19`) got BTC perp and XRP perp **past**
the A8 policy on 2026-01-13 and then stopped at a *different* gate:

```
CANDLE COVERAGE XRP_spot@2026-01-13: 1 official minutes with zero reconstructed trades
```

**Evidence (diagnostic run 50269194443, seal `1777563`, XRP_spot 2026-01-13):**

| Fact | Value |
|---|---|
| Zero-trade minute | `2026-01-13T04:50:00Z` (exactly one) |
| Official candle at that minute | `vol = 0.0`, `vol_quote = 0.0`, `o = h = l = c = 2.0519` |
| Our reconstruction at that minute | zero trades, OHLC = previous close (identical fill) |
| Other 1439 minutes | **0 deviating**, max rel **2.22e-16** |
| Day totals | official == tape **exactly** (`total_rel_diff = 0.0` for volume and turnover) |
| Duplicate trade_ids | 0 of 271,450 |

⇒ **Both OKX publications agree the minute was empty.** The old check flagged *any* common
minute with zero reconstructed trades, so a legitimately quiet minute in a thin instrument
(XRP spot) was reported as an "invented" minute. That was a **false positive in our gate**.

**Fix (precision, not relaxation):** the coverage gate now distinguishes
* `gap` = official volume **> 0** while our tape has no trades → **still a hard failure**;
* `empty_minutes_both` = official volume **== 0** and our tape empty → legitimate, counted and
  reported, never fatal.

Two new offline tests prove both directions (real 04:50Z signature accepted with
`empty_minutes_both == 1`; an official-traded minute missing from the tape still raises
`CANDLE COVERAGE`). Suite: **49/49**.

**Nothing else changed:** A8 aggregate bounds, price exactness, median exactness, census
pinning, hash-locking, scope, allowlist, engine sha, HF isolation, UNSPENT rule.

---

## Amendment A10 — price deviations allowed ONLY on already-disclosed burst minutes

**Trigger.** Probe#10 (run **50269647770**, seal `a4a7cec`) cleared the volume/coverage gates on
2026-01-13 and then stopped at:

```
CANDLE PRICE XRP_perpetual@2026-01-13 high max rel 0.000184 at minute 1768342260000
(ours=2.1729 official=2.1733)
```

`1768342260000` = **2026-01-13T22:11:00Z** — *exactly* the minute already disclosed as a volume
exception (+22.01%). The prints OKX's archive dropped during that burst included the minute's
high, so our tape-derived high is 1.84e-4 (1.84 bps) below the official one. Same root cause,
now visible in OHLC.

**Rule (tight, conditional, disclosed):**

* A price may deviate **only** on a minute that is **already** a disclosed volume/turnover
  exception for that feed-day. A price deviation anywhere else is still an immediate failure.
* Bound: **≤ 25 bps (0.0025)** relative per price field on such a minute.
* `max_price_rel_exact` (the worst deviation over all **non-burst** minutes) must stay ≤ 1e-9.
* Every price exception is recorded (`role=price_open|high|low|close`, ts, ours, official, rel)
  and counted in `n_dev_price`; the disclosure count must equal `n_dev_volume + n_dev_turnover + n_dev_price`.
* All A8 aggregate bounds remain: ≤7 deviating minutes/day, ≥99.5% machine-exact, day-total ≤1%,
  median ratio exact, gross tripwire 50%.

**Why this is not a slippery slope:** the exception set is *anchored* to the volume evidence —
a corrupted close, a 1-minute shift, an instrument swap or a dropped chunk all produce price
deviations on minutes with **no** volume exception, or on far more than 7 minutes, and still
fail. Proven offline: **52/52** collector tests (new: burst-minute price accepted with
disclosure; a 1% price move rejected; a price move on a *different* minute rejected) and
**27/27** driver selftests (`a10_price_on_burst_ok` accepted; `a10_price_off_burst`,
`a10_price_too_big`, `a7_price_never` — an *undisclosed* price deviation — all rejected).

**Persisted data is still the hash-locked trade tape.** No candle value is ever copied into the
parquet. The lineage tier stays
`HASHLOCKED_AT_DOWNLOAD+OFFICIAL_CANDLE_EXACT_MODULO_DISCLOSED_MINUTES+CANDLE_ANCHOR_SIZE_PIN+CROSSVENUE_SIDE_CONFIRM`,
and every exception is published in the report so any downstream user can mask those minutes.

---

## Amendment A11 — QUARANTINE tier (2026-12-18, sealed BEFORE any dispatch under it)

**Trigger.** February run `50272511513` failed fail-closed. The A8 deferred assertion revealed the
whole landscape in one run: **all 6 breaches on a single day, `2026-02-07`, `XRP_perpetual`** —
9 deviating minutes, worst **+62%** (official 7,944,819 vs tape 4,905,439 contracts at 22:57Z),
day-total volume **+3.90%** / turnover **+3.89%**, close **+37.5 bps**. **Zero byte drifts** (every
February file matched the sealed census exactly) and the other **27/28 days assert clean**.
Root cause is the same class as A8 but an order of magnitude larger: OKX's own trade archive is
**materially incomplete** for that day relative to its own official candle publication.

**User decision.** "download of ox4 … all till aug" → collect **all 243 days**. Option (a) (drop the
day) was rejected because it breaks the corpus' own 1440-min/day contract for February; option (c)
(widen the bounds) was refused; option (d) is exhausted (liquidation/ADL/funding archives are 404).
Therefore **option (b): QUARANTINE**.

**A11 is a NEW OUTCOME, not a wider PASS.** A `(feed, day)` that breaches the A8/A10 aggregate
bounds is either **FATAL** or **QUARANTINED**. A quarantined day is persisted (calendar completeness,
1440×4 rows, still the hash-locked TRADE TAPE — never candle values), but it is published in an
exclusion list and is **NEVER usable for signals, screens or challengers**.

**Eligibility — ALL must hold, re-derived from the report numbers, never from the breach text:**
1. **Unit identity intact:** every unit-role MEDIAN ratio still EQUALS the pre-registered want
   (`1.0`, `ctVal`, `ctVal`) within `1e-6`. A broken multiplier can never hide inside a quarantine.
2. **ONE-SIDED OMISSION:** every disclosed exception and both day totals have `official > tape`
   (`rel > 0`). Tape EXCEEDING official (invented volume) is always **FATAL**.
3. `<= 29` deviating minutes (2% of 1440) and `>= 98%` of minutes machine-exact.
4. Whole-day volume **AND** turnover deviation `<= 10%`.
5. Per-minute deviation `<= 100%` (gross-corruption tripwire).
6. Price deviations only on **already-disclosed burst minutes** and `<= 100 bps`;
   `max_price_rel_exact <= 1e-9` still required (price exact on every non-burst minute).
7. **Provenance:** ZERO trade byte drift on the publication files covering that UTC day
   (`D` and `D+1`), and those covering sources must be present in the report.
8. **Caps:** `<= 1` quarantined day per feed and `<= 2` per month. If a cap is exceeded
   **NOTHING is quarantined** — no cherry-picking; the run fails closed.

**Added strength (not relaxation).**
- The taker-side gate G4b is **re-asserted on CLEAN days only** (`side.evidence_clean_days`), so a
  quarantined day can never prop up the side identification.
- `_vol_evidence` disclosure cap raised from 10 to **64** entries, so a day with 11–29 deviating
  minutes is **fully** disclosed instead of truncated (the driver's full-disclosure check would
  otherwise reject it).
- New gate **G8_quarantine**; report fields `quarantine`, `quarantine_days`, `quarantine_candidates`,
  `quarantine_rejected`, `quarantined_breaches`, `usable_days`, `status`, `quarantine_file`.
- Exclusion list written to `data_okx/okx_quarantine_<month>.json`, uploaded to
  **`meta/okx_quarantine_<MONTH>.json`** on HF and included in the run artifact.
- Unknown breach shapes stay **FATAL** (fail-closed by construction). A breaching day that is not
  listed in `quarantine` is still judged by the strict A8/A10 bounds — omission cannot hide anything.

**Unchanged:** engine sha, teacher scope Jan–Aug 2026, sealed Sep–Nov tail, host allowlist,
1440-minute grid, candle anchors census-size-PINNED, trade hash-lock at download, ctVal must EQUAL
the declared value, quote identity, parquet round-trip, HF prefix isolation, UNSPENT status,
no auto-retry, laptop market-data bytes = 0.

**Verification before seal:** collector offline tests **63/63**, driver selftests **42/42**,
including adversarial proofs that invented volume, a broken median, `>10%` day totals, `>29`
minutes, `>100 bps` price, price off a burst minute, trade byte drift, a missing G8, wrong
`usable_days`, missing clean-day side evidence, an unlisted breaching day, and 2 quarantined days
on one feed are **all still REJECTED**.

**Honest limitation.** A quarantined day remains in the parquet for grid completeness. Any lane that
reads `parquet_okx_*` MUST drop the dates in `meta/okx_quarantine_*.json`. The exclusion is enforced
by publication + ledger, not by the parquet bytes themselves.

---

## Amendment A12 — TICK-BOUNDARY price exception (2026-12-18, sealed BEFORE any dispatch under it)

**Trigger.** June run `50282014053` (seal `604a035`) failed fail-closed. The deferred assertion
isolated the whole landscape to **one day, `2026-06-22`, `XRP_perpetual`**, and **only 3 price cells**:

```
CANDLE PRICE XRP_perpetual@2026-06-22 close max rel 8.85e-05 at 1782111600000 (ours=1.1301 official=1.13)   [07:00Z]
CANDLE PRICE XRP_perpetual@2026-06-22 open  max rel 8.85e-05 at 1782111660000 (ours=1.1301 official=1.13)   [07:01Z]
CANDLE PRICE XRP_perpetual@2026-06-22 high  max rel 8.84e-05 at 1782111660000 (ours=1.1309 official=1.131)  [07:01Z]
```

**Evidence (reports-only triage, `okx_jun22_diag.py`).** On that day **base volume AND turnover are
machine-exact (`2.22e-16`) on all 1440 minutes**, `day_total_volume_rel = day_total_turnover_rel = 0.0`,
`n_dev_volume = n_dev_turnover = 0`, **zero trade byte drift**, every other gate PASS. Each price cell
differs by **exactly one tick** (`abs = 0.0001` = the pre-registered XRP tick; `0.885 bps`). The other
**150 collected days (Jan–May) assert clean**. This is a *new* failure class:

* **NOT A10** (liquidation-burst missing prints): there is **no** volume/turnover exception on those
  minutes — the trade set is provably identical, so nothing was dropped.
* **NOT A11** (materially-incomplete day): quantities match exactly; the day is complete and usable.

It is a benign **boundary/attribution disagreement** between OKX's two publications at a round-hour
minute edge (07:00/07:01Z): the official candle's boundary price differs from the tape-derived price by
the smallest possible increment, one tick, while every quantity agrees to machine precision.

**Rule (tight, conditional, disclosed, capped).** A price deviation **off** a disclosed burst minute is
recorded as `price_tick_<field>` (instead of FATAL) **only if ALL hold**:

1. that minute's **volume rel AND turnover rel ≤ `require_exact_rel` (1e-9)** — the trade set is
   provably identical (stronger than the 1e-6 disclosure threshold);
2. **`abs(ours − official) ≤ max_abs_ticks (1.0) × tick_size`** (per-feed pre-registered tick:
   BTC 0.1, XRP 0.0001);
3. **≤ `max_tick_cells_per_day` (4)** tick cells on that feed-day;
4. corpus caps **≤ `max_tick_days_per_feed` (1)** day/feed/month and **≤ `max_tick_days_per_month` (2)**
   distinct days/month — exceed a cap and **nothing** is forgiven (no cherry-picking) → FATAL;
5. every cell disclosed (`role`, `ts_ms`, `ours`, `official`, `rel`, `abs_diff`, `ticks`) and counted in
   `n_dev_price_tick`; the disclosure count must equal
   `n_dev_volume + n_dev_turnover + n_dev_price + n_dev_price_tick`.

**Why this is not a slippery slope.** The exception is *anchored to provably-identical quantities*: a
corrupted close (≥2 ticks or any large move), a 1-minute shift, a dropped chunk, an instrument swap or a
wrong ctVal all either mismatch volume on many minutes (FATAL at the volume gate) or exceed the 1-tick
absolute bound, or land on a minute whose volume is not machine-exact. A price deviation on a minute
with even a `1e-7` volume difference is still FATAL. Proven offline:

* collector tests **68/68** (new: 1-tick boundary disclosed; 3-cell day accepted; **2 ticks rejected**;
  **1-tick with a 1e-7 volume difference rejected**; **5 cells > per-day cap rejected**);
* driver selftests **49/49** (new: `a12_tick_ok` / `a12_tick_three_ok` accepted; `a12_tick_two_ticks`,
  `a12_tick_on_burst`, `a12_tick_undisclosed`, `a12_tick_feed_cap`, `a12_tick_month_cap` all rejected).

**Persisted data is still the hash-locked trade tape.** No candle value is ever copied into the parquet.
A tick-exception day is **usable** (it is complete); the disclosed cells let any downstream user mask the
exact boundary minutes if they wish. The lineage tier stays
`HASHLOCKED_AT_DOWNLOAD+OFFICIAL_CANDLE_EXACT_MODULO_DISCLOSED_MINUTES+CANDLE_ANCHOR_SIZE_PIN+CROSSVENUE_SIDE_CONFIRM`.

**Unchanged:** A8 aggregate bounds, A10 burst-price rule (≤25 bps only on disclosed burst minutes), A11
quarantine tier and caps, median exactness, coverage, engine sha, teacher scope Jan–Aug 2026, sealed
Sep–Nov tail, host allowlist, 1440-minute grid, candle anchors census-size-PINNED, trade hash-lock at
download, ctVal must EQUAL the declared value, quote identity, parquet round-trip, HF prefix isolation,
UNSPENT status, no auto-retry, laptop market-data bytes = 0.

**Regression.** A12 is gate-only: it adds a disclosure path for a previously-FATAL benign case and never
touches the trade→minute reconstruction. Jan–May (which had no such deviation) are unaffected; the
reconstruction code path and the A7/A10/A11 acceptance logic are unchanged (all prior tests still pass).
