# DEPLOY — free hosted engine (server collects + tests, laptop gets results only)

**What you upload:** this `kit/` folder (~40 KB) + the frozen `analyze_locked.py` (9 KB).
**What you download:** `results_*.json` (~0.4 MB for 16 configs × 11 days *with* every trade row).
**What never touches your 10 GB:** the market data. It lands on the host.

Nothing here places orders. No API keys are used or stored. Public market data only.

---

## Route A — GitHub Actions (start here; zero cost, no server to maintain)
Verified: standard GitHub-hosted runners are **free on PUBLIC repos**; private Free = $12/mo
included compute ≈ 2,000 Linux minutes. Job cap **6 h**, cache **10 GB/repo**, artifacts 500 MB.

1. Create a **public** GitHub repo (e.g. `flow-research-kit`). Public = free minutes.
   *Do not put anything secret in it — the kit needs no secrets.*
2. Upload: `kit/*` → repo root `kit/`, and `analyze_locked.py` → `engine/analyze_locked.py`.
   The engine hash is checked against `host_config.json` on every run; if it drifts, the run aborts.
3. Copy `kit/teacher.yml` → `.github/workflows/teacher.yml`.
4. Actions tab → **teacher-sweep** → *Run workflow* → `month_from=2026-08`, `month_to=2026-08`
   (the ~7 MB pilot). Then widen: `2020-01 → 2026-08` in **year chunks** (6 h/job cap).
5. Download the **summary** artifact (a few KB) or `results` artifact (~0.4 MB). Done.

Caveats (verified): cron can be delayed/dropped under load; **public-repo scheduled workflows
auto-disable after 60 days without repo activity** — re-enable or push a commit occasionally.
Artifacts on Free are 500 MB, so keep results small (they are).

## Route B — Oracle Always Free VM (for the 24/7 collector + big corpora)
Verified Always Free: 2× AMD `VM.Standard.E2.1.Micro` (1/8 OCPU, 1 GB) **or** Ampere A1 total
**2 OCPU + 12 GB**; **200 GB** block storage; **10 TB/month outbound**; no expiry.

1. Sign up, pick a **non-US home region** (Frankfurt / Mumbai / Hyderabad). Reason: `fapi.binance.com`
   and `fstream.binance.com` (perp) return **HTTP 451** from many US/datacenter IPs. Spot is fine
   anywhere via `data-api.binance.vision`.
2. Create an Ampere A1 instance (2 OCPU / 12 GB, Ubuntu 22.04, boot 100 GB). If you hit
   "out of capacity", retry later or use the AMD micro (1 GB is enough for the collector).
3. `sudo apt install -y python3-pip && pip3 install numpy pandas`
4. Copy `kit/` to `/opt/kit` and the engine to `/opt/engine/analyze_locked.py`.
5. Collector (recorder only, ~8 requests/day, a few MB/day **on the VM**):
   `python3 /opt/kit/collector.py --root /data --backfill 3 --loop`
   Run it under `systemd` so it survives reboots.
6. Bulk teacher corpus on the VM: `python3 /opt/kit/fetch_vision.py --root /data --from 2020-01 --to 2026-08`
7. Test: `python3 /opt/kit/run_study.py --engine /opt/engine/analyze_locked.py --manifest /data/manifest_teacher.json --out /data/results/r1.json`
8. Results API: `python3 /opt/kit/serve_results.py --root /data --port 8080`
   Open port 8080 in the OCI security list, then from your laptop:
   `curl http://<vm-ip>:8080/status` and `curl .../results/r1.json -o r1.json` (~0.4 MB).
9. Optional: register the VM as a **self-hosted Actions runner on a PRIVATE repo** → Actions minutes
   are free and jobs can run **5 days**. GitHub explicitly warns **never** attach self-hosted
   runners to public repos (fork PRs can execute code on your machine).

Docker alternative: `docker build -t flowkit kit/ && docker run -v /data:/data -v /opt/engine:/app/engine -p 8080:8080 flowkit`

## Route C — Colab / Kaggle (one big teacher run, no server)
Upload `kit/` + engine, `pip install numpy pandas`, then run `fetch_vision.py` and `run_study.py`
in the notebook. The ~1 GB download happens on Google's/Kaggle's bandwidth. Sessions ≤12 h —
chunk by year and save `results_*.json` to Drive. Not a 24/7 collector.

## NOT recommended (verified today)
* **Hugging Face Spaces** — CPU Basic hardware is still $0/h, but HF docs now say Gradio/Docker
  Spaces **require a paid plan to create** (free accounts: static Spaces, or ≤2 ZeroGPU Gradio
  Spaces). Free hardware also sleeps after ~48 h idle and disk is non-persistent. My earlier
  recommendation is withdrawn.
* PythonAnywhere free (outbound allowlist), Render/Fly/Railway free tiers (gone/too small),
  TradingView (paid plan + risky Pine port), bot platforms (no taker-flow, no custom minute logic).

---

## Which data to fetch (both are free on the host)
| corpus | size | lineage | use |
|---|---|---|---|
| **1m klines** (`fetch_vision.py`) | **~0.7–1.0 GB** for 4 feeds × 83 months (~2,526 days) | kline taker split = **proxy** for our trade-derived flow | the mass teacher |
| **aggTrades** monthly zips | verified 2026 sizes: XRP perp **70–192 MB/mo**, XRP spot **47–161 MB/mo** (BTC larger) → **~10 GB per recent year**, ~60–120 GB for full history | **exact** trade-derived lineage, same as our local panels | exact-lineage replication; needs Oracle's 200 GB disk, not the 10 GB Actions cache |

**Lineage check already run locally (1 of 4 feeds, Dec-02):** substituting the kline taker split for
the trade-derived flow on XRP-perp changed **nothing** — same 20 trades, same net13 −7.91, and
**100.00% of minutes** had identical unanimity masks (max per-minute notional difference 9.8%,
mean tiny). Encouraging, but it is ONE feed on ONE day: the kit's `selftest_offline.py` T5b must be
re-run across all 4 feeds and the 11 overlap days before bulk numbers are pooled with local ones.

## Discipline that travels with the compute
* `teacher_end = 2026-08-31`, `sealed_tail = 2026-09-01 … 2026-11-30` (**PROPOSED — you confirm**).
  `seal_guard.py` **refuses** tail days without a one-shot marker; verified by test V3.
* Engine imported definitions-only; sha256 must equal the H_B/H_C/H_D lock; constants never mutated.
* **Focus set (16 configs), not the 500-cell argmax.** More days × more cells = more mining, not less.
* Every result carries its label, day list, spent-day flags, both fee levels, passive benchmark,
  trade concentration, engine + config hashes.
* Cloud ≠ evidence. Spent days stay spent on someone else's server.

## Cost to your 10 GB cap
Upload kit ~50 KB · download results ~0.4 MB per study · optional summary ~5 KB.
**A full 7-year teacher sweep costs you well under 1 MB.**
