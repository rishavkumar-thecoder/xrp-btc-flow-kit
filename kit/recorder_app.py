# -*- coding: utf-8 -*-
"""recorder_app.py — STAGE 3: Render free web service (Singapore). RECORDER ONLY.

Places NO orders. Reads NO exchange keys. The only secret is HF_TOKEN (HF storage).

REST T+1 design (deliberate deviation from the earlier 'hourly flush' sketch):
each COMPLETED UTC day is harvested from Binance public 1m klines (collector.py),
validated fail-closed (panel.build_day refuses any missing minute), packed to a
single-day parquet (parquet_io.pack) and pushed to the HF private dataset under
forward/ — NEVER under the teacher parquet/ prefix. Klines are re-fetchable, so an
ephemeral-disk restart loses NOTHING: at boot and EVERY HOUR (at :05) it re-checks
the last RECORDER_BACKFILL_DAYS completed days against the HF forward manifest and
re-harvests anything missing. A 404 on a daily zip means Binance has not published
it yet (T+1 lag) -> recorded under pending_days, retried hourly, NOT an error.
No RAM buffer exists; the per-day push IS the flush.

Forward-only guard: refuses to record any day <= sealed_tail_end (2026-11-30).
The recorder never scores, never promotes, never opens the sealed tail. Forward
days are UNSPENT by construction; they become evidence only via a sealed
pre-registered one-shot, never here.

HTTP (stdlib only): binds 0.0.0.0:$PORT (Render injects PORT, default 10000).
  GET /healthz  -> 200 keepalive target (cron-job.org pings every 10 min)
  GET /status   -> recorder state: days pushed, last harvest, errors, geo probe
  GET /probe    -> re-run the GET-only geo probe (spot / perp / bitget public time)
No other endpoints. No corpus serving. No run trigger.
"""
import os, json, time, threading, tempfile, datetime, traceback
import urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import seal_guard as SG
import panel as P
import collector as C
import fetch_daily as FD
import parquet_io as PQ
import hf_store as HF

PORT = int(os.environ.get("PORT", "10000"))
BACKFILL_DAYS = int(os.environ.get("RECORDER_BACKFILL_DAYS", "3"))
ROOT = os.environ.get("KIT_ROOT", tempfile.mkdtemp(prefix="flow_recorder_"))

# GET-only public probes. Hardcoded, no user input, cannot reach an order/user
# endpoint. Bitget is a DIAGNOSTIC probe only (is Singapore non-US enough for the
# future 16-feed expansion?); nothing is collected from it here.
#
# IMPORTANT (measured 2026-12-17): Binance REST (data-api.binance.vision / fapi) returns
# HTTP 418 'I'm a teapot' (WAF) from Render's datacenter IP. So the recorder harvests
# from data.binance.vision DAILY ZIPS (S3/CloudFront) via fetch_daily — the same
# geo-safe path proven on the GitHub runner — NOT from the REST API.
PROBE_URLS = {
    "binance_vision_s3": "https://data.binance.vision/data/spot/monthly/klines/XRPUSDT/1m/XRPUSDT-1m-2026-08.zip.CHECKSUM",
    "binance_spot_rest": "https://data-api.binance.vision/api/v3/time",
    "binance_perp_rest": "https://fapi.binance.com/fapi/v1/time",
    "bitget_public": "https://api.bitget.com/api/v2/public/time",
}

_LOCK = threading.Lock()
STATE = dict(boot_utc=None, label="FORWARD_UNSPENT_RECORDER_ONLY", orders_placed=0,
             exchange_api_keys_used=0, hf_repo=HF.DEFAULT_REPO, backfill_days=BACKFILL_DAYS,
             days_pushed=[], last_harvest_utc=None, last_error=None, probe=None,
             heal_cadence="hourly (:05)", last_heal_utc=None, pending_days={},
             teacher_prefix_untouched="parquet/ (Aug-2026 only, by user instruction)")


def _set(**kw):
    with _LOCK:
        STATE.update(kw)


def probe():
    """GET-only geo/reachability probe. Never raises; records per-host results."""
    out = {}
    for name, url in PROBE_URLS.items():
        assert url.startswith("https://"), url
        assert url.endswith("/time") or url.endswith(".CHECKSUM"), url
        for bad in ("/order", "/sapi/", "/wapi/", "withdraw", "userDataStream"):
            assert bad not in url, url
        t0 = time.time()
        try:
            req = urllib.request.Request(url, method="GET",
                                         headers={"User-Agent": "flow-recorder/0.1"})
            with urllib.request.urlopen(req, timeout=20) as r:
                r.read(2048)
                out[name] = dict(ok=True, status=r.status, ms=int((time.time() - t0) * 1000))
        except Exception as e:
            out[name] = dict(ok=False, error=str(e)[:200], ms=int((time.time() - t0) * 1000))
    _set(probe=dict(utc=_now(), results=out))
    return out


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def hf_forward_manifest():
    """Read meta/manifest_forward.json from HF. Returns (manifest, ok).
    ok=False means HF was UNREACHABLE (not 'empty') -> caller must not blindly
    re-harvest already-pushed days. Absent file/repo = legitimately empty."""
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id=HF.DEFAULT_REPO, repo_type="dataset",
                            filename="meta/manifest_forward.json",
                            local_dir=os.path.join(ROOT, "hf_meta"),
                            token=os.environ.get("HF_TOKEN"))
        return json.load(open(p, encoding="utf-8")), True
    except Exception as e:
        if type(e).__name__ in ("EntryNotFoundError", "RepositoryNotFoundError"):
            return {}, True
        return {}, False


def harvest_and_push(day, cfg, manifest):
    """One completed forward day: fetch -> validate fail-closed -> pack -> push.

    Refuses any day <= sealed_tail_end: the recorder is FORWARD-ONLY and must
    never backfill into the teacher window or the sealed tail.
    """
    if day <= cfg["sealed_tail_end"]:
        raise RuntimeError("RECORDER REFUSES %s: not a forward day (<= %s)"
                           % (day, cfg["sealed_tail_end"]))
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN missing on this host — cannot persist (ephemeral disk)")
    raw = os.path.join(ROOT, "raw_daily"); os.makedirs(raw, exist_ok=True)
    kls = {}
    for feed in cfg["feeds"]:
        # Vision S3 daily zip (geo-safe), NOT the REST API (418 from datacenter IPs).
        kl, _meta = FD.fetch_day_klines(day, feed, raw, cfg)
        kls[(feed["asset"], feed["market"])] = kl
    P.build_day(kls, day, cfg)          # fail-closed validation: any missing minute raises
    pq = os.path.join(ROOT, "flow_forward_%s.parquet" % day)
    info = PQ.pack(kls, pq)
    HF.push_file(pq, path_in_repo="forward/flow_forward_%s.parquet" % day,
                 message="forward recorder %s (recorder only, no orders)" % day)
    manifest[day] = dict(pushed_utc=_now(), rows=info["rows"], bytes=info["bytes"],
                         label="FORWARD_UNSPENT_RECORDER_ONLY", orders_placed=0, api_keys_used=0)
    mp = os.path.join(ROOT, "manifest_forward.json")
    json.dump(manifest, open(mp, "w", encoding="utf-8"), indent=1, sort_keys=True)
    HF.push_file(mp, path_in_repo="meta/manifest_forward.json",
                 message="forward manifest %s" % day)
    os.remove(pq)                        # ephemeral disk hygiene; HF is the source of truth
    with _LOCK:
        STATE["days_pushed"] = sorted(manifest)
        STATE["last_harvest_utc"] = _now()
        STATE["last_error"] = None
    print("PUSHED forward/%s (%d rows, %.2f MB)" % (day, info["rows"], info["bytes"] / 1e6), flush=True)
    return info


def self_heal(cfg):
    """Re-harvest any of the last BACKFILL_DAYS completed days missing from HF.
    Runs at boot + hourly. HTTP 404 = Vision publication lag -> pending_days,
    retried next hour; it is NOT an error and never overwrites last_error."""
    man, ok = hf_forward_manifest()
    if not ok:
        mp = os.path.join(ROOT, "manifest_forward.json")
        if os.path.exists(mp):
            man = json.load(open(mp, encoding="utf-8"))   # local fallback (this boot)
        else:
            _set(last_error="HF manifest unreachable; heal skipped (no blind re-push)",
                 last_heal_utc=_now())
            return
    with _LOCK:
        STATE["days_pushed"] = sorted(man)
    today = datetime.datetime.now(datetime.timezone.utc).date()
    pending = {}
    for i in range(BACKFILL_DAYS, 0, -1):
        day = (today - datetime.timedelta(days=i)).isoformat()
        if day in man:
            continue
        try:
            harvest_and_push(day, cfg, man)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                pending[day] = "vision daily zip not published yet (T+1 lag); retried hourly"
                print("PENDING %s: HTTP 404 (publication lag, will retry hourly)" % day, flush=True)
            else:
                _set(last_error="%s: %s" % (day, str(e)[:300]))
                print("HARVEST FAIL %s: %s" % (day, e), flush=True)
        except Exception as e:
            _set(last_error="%s: %s" % (day, str(e)[:300]))
            print("HARVEST FAIL %s: %s" % (day, e), flush=True)
    _set(pending_days=pending, last_heal_utc=_now())


def loop():
    cfg = SG.load_config()
    _set(boot_utc=_now())
    try:
        probe()
    except Exception as e:
        _set(last_error="probe: " + str(e)[:300])
    while True:
        try:
            self_heal(cfg)
        except Exception as e:
            _set(last_error="self_heal: " + str(e)[:300])
            traceback.print_exc()
        now = datetime.datetime.now(datetime.timezone.utc)
        nxt = now.replace(minute=5, second=0, microsecond=0)
        if nxt <= now:
            nxt += datetime.timedelta(hours=1)
        wait = max(60, (nxt - now).total_seconds())
        print("sleeping %.0f s until %s" % (wait, nxt.isoformat()), flush=True)
        end = time.time() + wait
        while time.time() < end:
            time.sleep(min(60, end - time.time()))


def healthz_dict():
    return dict(ok=True, service="flow-recorder", utc=_now())


def status_dict():
    with _LOCK:
        s = dict(STATE)
    s["hf_token_present"] = bool(os.environ.get("HF_TOKEN"))
    s["port"] = PORT
    return s


class H(BaseHTTPRequestHandler):
    def _send(self, obj, code=200):
        b = json.dumps(obj, indent=1, sort_keys=True).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = self.path.split("?")[0].rstrip("/")
        if p in ("", "/healthz"):
            return self._send(healthz_dict())
        if p == "/status":
            return self._send(status_dict())
        if p == "/probe":
            return self._send(probe())
        return self._send(dict(error="read-only recorder: /healthz /status /probe"), 404)

    def log_message(self, *a):
        pass


def main():
    os.makedirs(ROOT, exist_ok=True)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    print("flow-recorder on 0.0.0.0:%d (root=%s, backfill=%d days, RECORDER ONLY)"
          % (PORT, ROOT, BACKFILL_DAYS), flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()


if __name__ == "__main__":
    main()
