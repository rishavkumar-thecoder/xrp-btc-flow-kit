#!/usr/bin/env python3
"""Download free 1st-of-month Tardis.dev Binance USD-M Futures WebSocket CSV.gz
files on a GitHub Actions runner and upload them directly to the private
Hugging Face dataset (0 bytes on the user's local PC).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi

TARDIS_BASE = "https://datasets.tardis.dev/v1/binance-futures"
DEFAULT_HF_DATASET = "rishavkumar/xrp-btc-flow"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, retries: int = 3) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "xrp-btc-flow-kit/tardis-collector"},
            )
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=300) as resp:
                status = getattr(resp, "status", 200)
                total = 0
                with dest.open("wb") as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        total += len(chunk)
            elapsed = time.time() - t0
            return {
                "ok": True,
                "url": url,
                "status": status,
                "bytes": total,
                "mb": round(total / (1024 * 1024), 2),
                "seconds": round(elapsed, 2),
                "sha256": sha256_file(dest),
            }
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}: {e.reason}"
            if e.code in (400, 401, 403, 404):
                break
            time.sleep(2 * attempt)
        except Exception as e:
            last_err = repr(e)
            time.sleep(2 * attempt)
    if dest.exists():
        dest.unlink()
    return {"ok": False, "url": url, "error": last_err}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="YYYY-MM-01 (must be 1st of month UTC)")
    ap.add_argument("--symbols", default="XRPUSDT,BTCUSDT")
    ap.add_argument(
        "--data-types",
        default="trades,book_ticker,book_snapshot_25,liquidations,derivative_ticker",
    )
    ap.add_argument("--dataset", default=os.environ.get("HF_DATASET", DEFAULT_HF_DATASET))
    ap.add_argument("--prefix", default="", help="HF path prefix (default: tardis_ws/<date>)")
    ap.add_argument("--work-dir", default="tardis_tmp")
    args = ap.parse_args()

    parts = args.date.strip().split("-")
    if len(parts) != 3 or parts[2] != "01":
        print(f"ERROR: date must be YYYY-MM-01 (free Tardis tier), got {args.date!r}", file=sys.stderr)
        return 2
    yyyy, mm, dd = parts
    prefix = args.prefix.strip("/") or f"tardis_ws/{args.date}"
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    data_types = [d.strip() for d in args.data_types.split(",") if d.strip()]

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("ERROR: HF_TOKEN environment variable is missing.", file=sys.stderr)
        return 2

    api = HfApi(token=token)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    manifest = {
        "source": "tardis.dev",
        "exchange": "binance-futures",
        "date": args.date,
        "symbols": symbols,
        "data_types": data_types,
        "hf_dataset": args.dataset,
        "hf_prefix": prefix,
        "files": [],
    }

    ok_count = 0
    fail_count = 0
    for sym in symbols:
        for dtype in data_types:
            url = f"{TARDIS_BASE}/{dtype}/{yyyy}/{mm}/{dd}/{sym}.csv.gz"
            fname = f"{sym}_{dtype}_{args.date}.csv.gz"
            local_path = work / fname
            print(f"[DL] {sym} {dtype} {args.date} -> {url}", flush=True)
            info = download_file(url, local_path)
            info["symbol"] = sym
            info["data_type"] = dtype
            info["filename"] = fname

            if info["ok"]:
                repo_path = f"{prefix}/{dtype}/{fname}"
                print(
                    f"  OK {info['mb']:.2f} MB in {info['seconds']}s -> uploading to {args.dataset}:{repo_path}",
                    flush=True,
                )
                api.upload_file(
                    path_or_fileobj=str(local_path),
                    path_in_repo=repo_path,
                    repo_id=args.dataset,
                    repo_type="dataset",
                    commit_message=f"tardis {args.date} {sym} {dtype}",
                )
                info["hf_path"] = repo_path
                # Free runner disk space immediately after upload
                local_path.unlink(missing_ok=True)
                ok_count += 1
            else:
                print(f"  FAIL {info.get('error')}", flush=True)
                fail_count += 1

            manifest["files"].append(info)

    manifest["ok_count"] = ok_count
    manifest["fail_count"] = fail_count
    manifest["total_bytes"] = sum(f.get("bytes", 0) for f in manifest["files"] if f.get("ok"))
    manifest["total_mb"] = round(manifest["total_bytes"] / (1024 * 1024), 2)

    mpath = work / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(mpath),
        path_in_repo=f"{prefix}/manifest.json",
        repo_id=args.dataset,
        repo_type="dataset",
        commit_message=f"tardis {args.date} manifest",
    )

    print(
        f"\nDONE: {ok_count} uploaded, {fail_count} failed, total {manifest['total_mb']:.2f} MB -> hf://datasets/{args.dataset}/{prefix}/",
        flush=True,
    )
    return 0 if ok_count > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
