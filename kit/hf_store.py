# -*- coding: utf-8 -*-
"""hf_store.py — Hugging Face PRIVATE dataset as the permanent hard drive.

Free tier: 100 GB private storage, no card. Artifacts on GitHub expire; HF does not.
Token comes ONLY from the HF_TOKEN environment variable (GitHub Actions secret).
It is never written to disk, never logged, never committed.

  python hf_store.py push --local data/parquet --prefix parquet
  python hf_store.py pull --prefix parquet --dest data_hf
"""
import os, sys, json, argparse

DEFAULT_REPO = os.environ.get("HF_DATASET", "rishavkumar/xrp-btc-flow")


def _api():
    from huggingface_hub import HfApi
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise RuntimeError("HF_TOKEN is not set (GitHub Actions secret). Refusing to guess.")
    return HfApi(token=tok)


def ensure_repo(repo_id, private=True):
    a = _api()
    a.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    return repo_id


def push_folder(local_dir, repo_id=DEFAULT_REPO, prefix="parquet", message="cloud collect"):
    from huggingface_hub import HfApi
    a = _api(); ensure_repo(repo_id)
    files = sorted(os.listdir(local_dir))
    if not files:
        raise RuntimeError("nothing to push in " + local_dir)
    a.upload_folder(folder_path=local_dir, repo_id=repo_id, repo_type="dataset",
                    path_in_repo=prefix, commit_message=message)
    total = sum(os.path.getsize(os.path.join(local_dir, f)) for f in files)
    return dict(repo=repo_id, prefix=prefix, files=files, bytes=total)


def push_file(local_path, repo_id=DEFAULT_REPO, path_in_repo=None, message="cloud artifact"):
    a = _api(); ensure_repo(repo_id)
    pir = path_in_repo or os.path.basename(local_path)
    a.upload_file(path_or_fileobj=local_path, path_in_repo=pir, repo_id=repo_id,
                  repo_type="dataset", commit_message=message)
    return dict(repo=repo_id, path=pir, bytes=os.path.getsize(local_path))


def pull(prefix="parquet", dest="data_hf", repo_id=DEFAULT_REPO):
    from huggingface_hub import hf_hub_download
    a = _api()
    names = [f for f in a.list_repo_files(repo_id=repo_id, repo_type="dataset")
             if f.startswith(prefix.rstrip("/") + "/") and f.endswith(".parquet")]
    if not names:
        raise RuntimeError("no parquet under %s in %s" % (prefix, repo_id))
    os.makedirs(dest, exist_ok=True)
    out = []
    for n in sorted(names):
        p = hf_hub_download(repo_id=repo_id, filename=n, repo_type="dataset",
                            local_dir=dest, token=os.environ.get("HF_TOKEN"))
        out.append(p)
        print("PULLED %s (%.2f MB)" % (n, os.path.getsize(p) / 1e6), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["push", "pull", "init"])
    ap.add_argument("--local", default="data/parquet")
    ap.add_argument("--prefix", default="parquet")
    ap.add_argument("--dest", default="data_hf")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--message", default="cloud collect")
    a = ap.parse_args()
    if a.mode == "push":
        print(json.dumps(push_folder(a.local, a.repo, a.prefix, a.message), indent=1))
    elif a.mode == "pull":
        print(json.dumps(pull(a.prefix, a.dest, a.repo), indent=1))
    else:
        print(ensure_repo(a.repo))


if __name__ == "__main__":
    main()
