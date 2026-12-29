#!/usr/bin/env python3
"""upload_rewrite.py - push the rewrite audit files and staged parts to Hugging Face.

Everything lands under vectolith/ash-prime : ash-prime-bolt/self-improve/rewrite-01/
(pool, candidates, gates, accepted rewrites, replacements, summary and corpus-parts/).
Nothing is written to distillation-lab.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="local folder holding the rewrite-01 outputs")
    ap.add_argument("--repo", default="vectolith/ash-prime")
    ap.add_argument("--hub-dir", default="ash-prime-bolt/self-improve/rewrite-01")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN not set")
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    base = Path(args.dir)
    files = sorted(p for p in base.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(base).as_posix()
        api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{args.hub_dir}/{rel}",
                        repo_id=args.repo, repo_type="model",
                        commit_message=f"rewrite-01: {rel}")
        print(f"uploaded {rel}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
