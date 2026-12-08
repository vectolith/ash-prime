#!/usr/bin/env python3
"""upload_artifacts.py - checkpoint upload used by the trainers.

train_v5.py has always imported this module, but it was never committed, so the
committed trainer could not start. This is the minimal working version: sha256
hashing plus an immediate upload to the private run repo so a reclaimed Colab VM
never loses a checkpoint.
"""
import hashlib
import os
from pathlib import Path

RUN_REPO = os.environ.get("ASH_RUN_REPO", "vectolith/ash-prime-v9")
RUN_PREFIX = os.environ.get("ASH_RUN_PREFIX", "runs")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def upload(path, repo_id=None, path_in_repo=None):
    """Upload one file/folder to the hub. Returns the commit url or None."""
    path = Path(path)
    repo_id = repo_id or RUN_REPO
    path_in_repo = path_in_repo or f"{RUN_PREFIX}/{path.name}"
    token = os.environ.get("HF_TOKEN")
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        if path.is_dir():
            api.upload_folder(folder_path=str(path), path_in_repo=path_in_repo,
                              repo_id=repo_id, repo_type="model")
        else:
            api.upload_file(path_or_fileobj=str(path), path_in_repo=path_in_repo,
                            repo_id=repo_id, repo_type="model")
        print(f"[upload] {path.name} -> {repo_id}:{path_in_repo}", flush=True)
        return f"{repo_id}:{path_in_repo}"
    except Exception as e:
        print(f"[upload] FAILED {path.name}: {type(e).__name__} {e}", flush=True)
        return None
