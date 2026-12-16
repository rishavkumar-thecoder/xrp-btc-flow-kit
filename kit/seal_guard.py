# -*- coding: utf-8 -*-
"""seal_guard.py — the discipline, enforced in code on the hosted box.

Guards (all raise on violation):
  * engine sha256 must equal the H_B/H_C/H_D lock value
  * teacher days only; sealed-tail days REFUSED unless a one-shot marker exists
  * network hosts must be on the market-data allowlist; order/user endpoints forbidden
  * engine constants never mutated (checked by caller after compute)
No API keys are read. No order endpoint is reachable through this kit.
"""
import os, json, hashlib, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(HERE, "host_config.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_config(path=CFG_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def assert_engine(engine_path, cfg=None):
    cfg = cfg or load_config()
    got = sha256(engine_path)
    if got != cfg["engine_sha256"]:
        raise RuntimeError("ENGINE HASH MISMATCH: %s != %s (frozen engine drifted)" % (got, cfg["engine_sha256"]))
    return got


def _d(s):
    return datetime.date.fromisoformat(s)


def day_class(day, cfg=None):
    """teacher | sealed_tail | out_of_range ; plus spent flag."""
    cfg = cfg or load_config()
    d = _d(day)
    if _d(cfg["teacher_start"]) <= d <= _d(cfg["teacher_end"]):
        cls = "teacher"
    elif _d(cfg["sealed_tail_start"]) <= d <= _d(cfg["sealed_tail_end"]):
        cls = "sealed_tail"
    else:
        cls = "out_of_range"
    return cls, (day in cfg["spent_days"])


def assert_day(day, marker_dir=None, cfg=None, allow_out_of_range=False):
    """Refuse sealed-tail days without the one-shot marker. Marker is NEVER written by the kit."""
    cfg = cfg or load_config()
    cls, spent = day_class(day, cfg)
    if cls == "sealed_tail":
        marker = os.path.join(marker_dir or HERE, cfg["tail_marker_filename"])
        if not os.path.exists(marker):
            raise RuntimeError("SEALED TAIL REFUSED: %s is inside the sealed tail and no one-shot marker "
                               "exists at %s. Open it only via a pre-registered one-shot." % (day, marker))
    if cls == "out_of_range" and not allow_out_of_range:
        raise RuntimeError("DAY OUT OF RANGE: %s (teacher %s..%s, tail %s..%s)" % (
            day, cfg["teacher_start"], cfg["teacher_end"], cfg["sealed_tail_start"], cfg["sealed_tail_end"]))
    return dict(day=day, cls=cls, spent=spent)


def assert_host(url, cfg=None):
    """Market-data allowlist + forbidden-endpoint check. Raises before any socket is opened."""
    cfg = cfg or load_config()
    from urllib.parse import urlparse
    u = urlparse(url)
    host = (u.hostname or "").lower()
    if host not in cfg["network_allowlist"]:
        raise RuntimeError("HOST NOT ALLOWED: %s (market-data allowlist only)" % host)
    low = url.lower()
    for bad in cfg["forbidden_endpoint_substrings"]:
        if bad.lower() in low:
            raise RuntimeError("FORBIDDEN ENDPOINT: %s contains %s (no orders, no user data)" % (url, bad))
    return True


def assert_constants(module, cfg=None):
    cfg = cfg or load_config()
    f = cfg["frozen"]
    got = (module.W, module.K, module.TH, module.STOP, module.LO)
    want = (f["W"], f["K"], f["TH"], f["STOP"], f["LO"])
    if got != want:
        raise RuntimeError("ENGINE CONSTANTS MUTATED: %s != %s" % (got, want))
    return True


def load_engine(engine_path, cfg=None):
    """Definitions-only import. Never calls main(); never mutates constants."""
    import importlib.util
    assert_engine(engine_path, cfg)
    spec = importlib.util.spec_from_file_location("frozen_engine", engine_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert_constants(mod, cfg)
    return mod
