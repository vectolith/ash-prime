#!/usr/bin/env python3
"""Resolve and download the ASH PRIME v0.1.0 adapter into a staging directory.

The trainer only uploads adapter_model.safetensors/adapter_config.json per checkpoint, so the
tokenizer files come from the pinned base repo (they are unchanged by LoRA training) and the chat
template is written out of tokenizer_config.json when no standalone .jinja exists.
"""
import json, pathlib, sys
from huggingface_hub import hf_hub_download, list_repo_files

REPO = "vectolith/ash-prime"
BASE_REPO = "Qwen/Qwen3-8B"
BASE_REV = "b968826d9c"
ROOT = "checkpoints/8b"
ADAPTER_FILES = ["adapter_model.safetensors", "adapter_config.json"]
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]


def resolve() -> str:
    files = list_repo_files(REPO, repo_type="model")
    if "adapter-final/adapter_model.safetensors" in files:
        return "adapter-final"
    ckpts = sorted({p.split("/")[2] for p in files
                    if p.startswith(ROOT + "/ckpt-") and p.endswith("/adapter_model.safetensors")})
    if not ckpts:
        raise SystemExit(f"no adapter-final and no checkpoints on {REPO}")
    return f"{ROOT}/{ckpts[-1]}"


def pull(repo: str, path: str, revision: str = "main") -> bytes | None:
    try:
        return pathlib.Path(hf_hub_download(repo, path, repo_type="model", revision=revision)).read_bytes()
    except Exception:
        return None


def main(stage: str) -> int:
    dst = pathlib.Path(stage)
    dst.mkdir(parents=True, exist_ok=True)
    src = resolve()
    print(f"source: {REPO}/{src}")

    for f in ADAPTER_FILES:
        data = pull(REPO, f"{src}/{f}")
        if data is None:
            raise SystemExit(f"missing {src}/{f} on {REPO}")
        (dst / f).write_bytes(data)
        print(f"  {f} {len(data)} bytes (adapter)")

    for f in TOKENIZER_FILES:
        data = pull(REPO, f"{src}/{f}") or pull(BASE_REPO, f, BASE_REV)
        if data is not None:
            (dst / f).write_bytes(data)
            print(f"  {f} {len(data)} bytes (tokenizer)")
        elif f == "chat_template.jinja":
            cfg = json.loads((dst / "tokenizer_config.json").read_text())
            tmpl = cfg.get("chat_template")
            if not tmpl:
                raise SystemExit("no chat template in tokenizer_config.json")
            (dst / f).write_text(tmpl)
            print(f"  {f} {len(tmpl)} chars (rendered from tokenizer_config.json)")
        else:
            raise SystemExit(f"cannot obtain {f} from adapter or base repo")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
