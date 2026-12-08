#!/usr/bin/env python3
"""Stage a verified adapter into the repo: copy adapter_config/tokenizer files and write release metadata."""
import json, shutil, sys, pathlib

COPY = ("adapter_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def main(stage_dir: str, work_dir: str, adapter_sha: str) -> int:
    stage, work = pathlib.Path(stage_dir), pathlib.Path(work_dir)
    dst = work / "adapter"
    dst.mkdir(parents=True, exist_ok=True)
    for f in COPY:
        shutil.copy2(stage / f, dst / f)
    meta = {
        "release": "ASH PRIME v0.1.0",
        "tag": "ash-prime-v0.1.0",
        "adapter_sha256": adapter_sha.strip(),
        "adapter_bytes": (stage / "adapter_model.safetensors").stat().st_size,
    }
    (work / "release-v0.1.0.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("staged repo metadata:", json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
