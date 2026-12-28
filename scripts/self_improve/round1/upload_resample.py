#!/usr/bin/env python3
"""upload_resample.py - push the resample artifacts from the Colab box to
vectolith/ash-prime:ash-prime-bolt/self-improve/round-1/resample/."""
from __future__ import annotations

import os
from pathlib import Path

OUT = Path("/content/self-improve-resample")
HUB_DIR = "ash-prime-bolt/self-improve/round-1/resample"
REPO = "vectolith/ash-prime"
FILES = ("grade_summary.json", "grades.jsonl", "winners.jsonl", "summary.json",
         "corpus-mr-03.jsonl", "metrics_resample.json")


def main() -> int:
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN not set")
    api = HfApi(token=token)
    for name in FILES:
        p = OUT / name
        if p.exists():
            api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{HUB_DIR}/{name}",
                            repo_id=REPO, repo_type="model",
                            commit_message=f"self-improve: round-1 resample {name}")
            print(f"pushed {name} ({p.stat().st_size} bytes)", flush=True)
    print("UPLOAD_RESAMPLE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
