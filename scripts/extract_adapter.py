#!/usr/bin/env python3
"""Recover the final adapter from the newest checkpoint if the trainer's final save failed.

Every checkpoint is a full model.save_pretrained() snapshot, so the newest one
is a valid adapter. This rebuilds build/release/<version>/ from it so the
publish step has something real to ship.
"""
import json
import os
import pathlib
import sys
import tempfile
import zipfile

from huggingface_hub import hf_hub_download, list_repo_files

REPO = "vectolith/ash-prime"
ROOT = pathlib.Path.environ.get("ASH_ROOT", pathlib.Path.home() / "ash-prime") if False else pathlib.Path(os.environ.get("ASH_ROOT", str(pathlib.Path.home() / "ash-prime")))
VERSION = os.environ.get("VERSION", "v0.1.0")
DEST = ROOT / "build" / "release" / f"ash-prime-{VERSION}"
WANTED = ("adapter_model.safetensors", "adapter_config.json")


def main() -> int:
    files = [f for f in list_repo_files(REPO, repo_type="model") if f.endswith(".zip") and "ckpt-" in f]
    if not files:
        print("recover: no checkpoint zips found", file=sys.stderr)
        return 1
    files.sort(key=lambda p: int("".join(c for c in p.rsplit("-", 1)[-1] if c.isdigit()) or 0))
    newest = files[-1]
    step = int("".join(c for c in newest.rsplit("-", 1)[-1] if c.isdigit()) or 0)
    print(f"recover: newest checkpoint {newest} (step {step})")

    with tempfile.TemporaryDirectory() as tmp:
        zpath = hf_hub_download(REPO, newest, local_dir=tmp)
        with zipfile.ZipFile(zpath) as z:
            names = z.namelist()
            present = [n for n in names if n.rsplit("/", 1)[-1] in WANTED]
            if not any(n.endswith("adapter_model.safetensors") for n in present):
                print(f"recover: {newest} has no adapter_model.safetensors", file=sys.stderr)
                return 1
            DEST.mkdir(parents=True, exist_ok=True)
            for n in present:
                base = n.rsplit("/", 1)[-1]
                with z.open(n) as src, open(DEST / base, "wb") as dst:
                    dst.write(src.read())
                print(f"recover: extracted {base}")

    meta = DEST / "ash-prime.json"
    if meta.exists():
        data = json.loads(meta.read_text())
        data["step"] = step
        data["recovered_from_checkpoint"] = newest
        meta.write_text(json.dumps(data, indent=2))

    total = sum(p.stat().st_size for p in DEST.iterdir() if p.is_file())
    print(f"recover: {DEST} rebuilt from step {step}, {total} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
