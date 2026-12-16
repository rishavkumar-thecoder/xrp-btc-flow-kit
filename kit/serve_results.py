# -*- coding: utf-8 -*-
"""serve_results.py — RESULTS-ONLY API. This is the whole laptop-side surface.

GET /status            -> kit version, engine sha, day counts, teacher/tail split, last results
GET /manifest          -> teacher day manifest (tail never listed)
GET /results           -> list of result files (name, bytes, sha256)
GET /results/<name>    -> the finished JSON (a few hundred KB, not the corpus)

Read-only by default. POST /run exists only if host_config.results_api.allow_run_trigger is true
AND the X-Kit-Token header matches env KIT_TOKEN. No order endpoints, no keys, no corpus serving.
"""
import os, json, hashlib, argparse, subprocess, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import seal_guard as SG

ROOT = os.environ.get("KIT_ROOT", "/data")
RESULTS = os.path.join(ROOT, "results")
CFG = SG.load_config()


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def status():
    man = os.path.join(ROOT, "manifest_teacher.json")
    fwd = os.path.join(ROOT, "manifest_forward.json")
    t = json.load(open(man, encoding="utf-8")) if os.path.exists(man) else {}
    f = json.load(open(fwd, encoding="utf-8")) if os.path.exists(fwd) else {}
    res = sorted(os.listdir(RESULTS)) if os.path.isdir(RESULTS) else []
    return dict(kit_version=CFG["kit_version"], engine_sha256=CFG["engine_sha256"],
                teacher_days=len(t), forward_days=len(f),
                teacher_boundary=[CFG["teacher_start"], CFG["teacher_end"]],
                sealed_tail=[CFG["sealed_tail_start"], CFG["sealed_tail_end"]],
                tail_served=False, results=res[-10:], focus_cells=[c["id"] for c in CFG["focus_cells"]],
                label="hosted compute; spent days stay spent; no orders placed")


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
        if p in ("", "/status"):
            return self._send(status())
        if p == "/manifest":
            mp = os.path.join(ROOT, "manifest_teacher.json")
            return self._send(json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {})
        if p == "/results":
            if not os.path.isdir(RESULTS):
                return self._send([])
            return self._send([dict(name=n, bytes=os.path.getsize(os.path.join(RESULTS, n)),
                                    sha256=_sha(os.path.join(RESULTS, n))) for n in sorted(os.listdir(RESULTS))])
        if p.startswith("/results/"):
            name = os.path.basename(p[len("/results/"):])
            fp = os.path.join(RESULTS, name)
            if not os.path.exists(fp):
                return self._send(dict(error="not found"), 404)
            return self._send(json.load(open(fp, encoding="utf-8")))
        return self._send(dict(error="read-only API: /status /manifest /results /results/<name>"), 404)

    def do_POST(self):
        if not CFG["results_api"].get("allow_run_trigger"):
            return self._send(dict(error="run trigger disabled by config"), 403)
        if self.headers.get("X-Kit-Token") != os.environ.get("KIT_TOKEN", ""):
            return self._send(dict(error="bad token"), 403)
        if self.path.rstrip("/") != "/run":
            return self._send(dict(error="only /run"), 404)
        out = os.path.join(RESULTS, "results_triggered.json")
        cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_study.py"),
               "--engine", os.environ.get("KIT_ENGINE", "/app/engine/analyze_locked.py"),
               "--manifest", os.path.join(ROOT, "manifest_teacher.json"), "--out", out]
        rc = subprocess.call(cmd)
        return self._send(dict(returncode=rc, out=out))

    def log_message(self, *a):
        pass


def main():
    global ROOT, RESULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--port", type=int, default=CFG["results_api"]["port"])
    a = ap.parse_args()
    ROOT = a.root; RESULTS = os.path.join(ROOT, "results")
    os.makedirs(RESULTS, exist_ok=True)
    print("results-only API on :%d (root=%s)" % (a.port, ROOT), flush=True)
    ThreadingHTTPServer((CFG["results_api"]["host"], a.port), H).serve_forever()


if __name__ == "__main__":
    main()
