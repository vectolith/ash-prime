#!/usr/bin/env python3
"""Write MANIFEST.json: base model, hyperparameters, and sha256 of every file."""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTS = {".jsonl", ".py", ".md", ".txt", ".json", ".raw"}
sys.path.insert(0, str(HERE))
import presets  # noqa: E402

_base_id, _base_rev, _ = presets.resolve(os.environ.get("ASH_BASE"))
BASE = {"id": _base_id,
        "revision": _base_rev or "main",
        "license": "apache-2.0"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = {}
    for p in sorted(HERE.rglob("*")):
        if not p.is_file() or p.suffix not in EXTS:
            continue
        if "__pycache__" in p.parts or "out" in p.parts:
            continue
        rel = str(p.relative_to(HERE))
        if rel == "MANIFEST.json":
            continue
        files[rel] = {"bytes": p.stat().st_size, "sha256": sha256(p)}

    counts = {}
    for name in ("identity-v2-sft.jsonl", "run42-sft.jsonl", "eval_probes.jsonl"):
        fp = HERE / name
        if fp.exists():
            counts[name] = sum(1 for l in open(fp, encoding="utf-8") if l.strip())

    tune = presets.tuning(os.environ.get("ASH_BASE"))
    per_epoch = -(-counts.get("identity-v2-sft.jsonl", 0) // (tune["batch"] * tune["grad_accum"]))
    epochs = int(os.environ.get("ASH_EPOCHS", 2))

    # Counts come from the files that are actually in the package, not from a
    # remembered number: the corpus changes and the manifest must follow it.
    by_cat = {}
    id_file = HERE / "identity-v2-sft.jsonl"
    if id_file.exists():
        for line in open(id_file, encoding="utf-8"):
            if line.strip():
                cat = json.loads(line).get("category", "unknown")
                by_cat[cat] = by_cat.get(cat, 0) + 1

    manifest = {
        "name": "Ash Prime",
        "base_model": BASE,
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "bias": "none",
                 "task_type": "CAUSAL_LM",
                 "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"]},
        "quantization": {"load_in_4bit": True, "quant_type": "nf4",
                          "double_quant": True,
                          "compute_dtype": "float16 on T4 (no bf16 support); bfloat16 when the GPU allows it"},
        "training": {"max_seq_len": tune["max_seq_len"], "batch_size": tune["batch"],
                     "grad_accum": tune["grad_accum"], "epochs": epochs,
                     "lr": tune["lr"], "warmup_ratio": 0.05,
                     "schedule": "cosine", "save_steps": 10,
                     "steps_per_epoch": per_epoch, "total_steps": per_epoch * epochs,
                     "sec_per_it": "unmeasured on this base"},
        "data": {"total": counts.get("identity-v2-sft.jsonl", 0), "by_category": by_cat,
                 "identity_answer": "Ash Prime (bare string, no suffix)",
                 "system_prompts": 0},
        "counts": counts,
        "requirements": "requirements.txt (pinned)",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "files": files,
        "package_sha256": None,
    }
    out = HERE / "MANIFEST.json"
    out.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out} with {len(files)} files")


if __name__ == "__main__":
    main()
