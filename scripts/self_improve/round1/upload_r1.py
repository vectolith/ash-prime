#!/usr/bin/env python3
"""upload_r1.py - split the round-1 corpus records into 100-record parts and push all
round-1 outputs from the Colab box to vectolith/ash-prime:ash-prime-bolt/self-improve/round-1/."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROUND_DIR = Path("/content/self-improve-r1")
HUB_DIR = "ash-prime-bolt/self-improve/round-1"
REPO = "vectolith/ash-prime"


def push(api, path: Path, name: str, message: str) -> None:
    api.upload_file(path_or_fileobj=str(path), path_in_repo=f"{HUB_DIR}/{name}",
                    repo_id=REPO, repo_type="model", commit_message=message)
    print(f"pushed {name} ({path.stat().st_size} bytes)", flush=True)


def main() -> int:
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN not set")
    api = HfApi(token=token)

    corpus = ROUND_DIR / "corpus-mr-01.jsonl"
    lines = [l for l in corpus.read_text(encoding="utf-8").splitlines() if l.strip()]
    parts = [lines[i:i + 100] for i in range(0, len(lines), 100)]
    out_dir = ROUND_DIR / "corpus-parts"
    out_dir.mkdir(exist_ok=True)
    for i, chunk in enumerate(parts, 1):
        p = out_dir / f"corpus-mr-01-part{i:02d}.jsonl"
        p.write_text("".join(x + "\n" for x in chunk), encoding="utf-8")
        push(api, p, f"corpus-parts/{p.name}", f"self-improve: round-1 corpus records part {i:02d}")
    print(json.dumps({"records": len(lines), "parts": len(parts)}), flush=True)

    for name in ("grades.jsonl", "grade_summary.json", "winners.jsonl", "summary.json"):
        p = ROUND_DIR / name
        if p.exists():
            push(api, p, name, f"self-improve: round-1 {name}")
    print("UPLOAD_R1_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
