#!/usr/bin/env python3
"""Verify a staged ASH PRIME adapter directory before it is published."""
import json, sys, pathlib

BASE = "Qwen/Qwen3-8B-Instruct-2507"
REQUIRED = ["adapter_model.safetensors", "adapter_config.json",
            "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]


def main(stage_dir: str) -> int:
    d = pathlib.Path(stage_dir)
    missing = [f for f in REQUIRED if not (d / f).is_file()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    cfg = json.loads((d / "adapter_config.json").read_text())
    base = cfg.get("base_model_name_or_path")
    if base != BASE:
        raise SystemExit(f"base_model_name_or_path is {base!r}, expected {BASE!r}")
    if not cfg.get("r") or not cfg.get("lora_alpha"):
        raise SystemExit("lora rank/alpha missing from adapter_config.json")
    targets = cfg.get("target_modules") or []
    jinja = (d / "chat_template.jinja").read_text()
    print(f"adapter_config ok: base={base} r={cfg['r']} alpha={cfg['lora_alpha']} "
          f"targets={len(targets)} chat_template={len(jinja)} chars")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
