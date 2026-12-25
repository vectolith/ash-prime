#!/usr/bin/env python3
"""build_bolt_dataset.py - merge the released ash-prime corpus with the pally expansion
and emit train/val JSONL in the messages format Bolt E4B's tokenizer expects.

Inputs
  --ash-sft   training/v0.1.1-sft.jsonl from vectolith/ash-prime (3139 records:
              identity-v2 1700, v9 1302, run42 137)
  --pally     a file, or the folder data/corpus/pally/ (reads corpus-pally-*.jsonl)

What it does
  * normalises both shapes to {"id", "source", "messages": [user, assistant]}
  * drops exact and near-duplicate prompts (normalised text), never letting a
    pally record overwrite a released record
  * tokenises each record with the Bolt tokenizer's chat template and drops any
    record that does not fit --max-len (reported, not silently lost)
  * splits a seeded val set (--val-frac, default 0.05) stratified by source
  * writes train.jsonl, val.jsonl, dropped.jsonl and manifest.json

Usage
  python3 build_bolt_dataset.py \
      --ash-sft training/v0.1.1-sft.jsonl \
      --pally data/corpus/pally \
      --tokenizer nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 \
      --max-len 2048 --val-frac 0.05 --out out/bolt-data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def load_ash(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        msgs = r["messages"]
        user = next(m["content"] for m in msgs if m["role"] == "user")
        assistant = msgs[-1]["content"]
        rows.append({
            "id": r.get("task_id", ""),
            "source": r.get("source", "ash-prime"),
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
        })
    return rows


def load_pally(path: Path) -> list[dict]:
    """Accept a single file, a directory of corpus-pally-*.jsonl, or a glob."""
    if path.is_dir():
        files = sorted(path.glob("corpus-pally-*.jsonl"))
    elif any(ch in str(path) for ch in "*?["):
        files = sorted(Path().glob(str(path)))
    else:
        files = [path]
    rows = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({
                "id": r["seed_id"],
                "source": "pally:" + r["domain"],
                "messages": [
                    {"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": r["response"]},
                ],
            })
    return rows


def length_of(tok, messages, max_len: int) -> int | None:
    """Return the token length of the full example, or None if it cannot fit."""
    try:
        prompt_ids = tok.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False)
        answer_ids = tok(messages[-1]["content"], add_special_tokens=False)["input_ids"]
        n = len(prompt_ids) + len(answer_ids) + 1  # + eos
        return None if n > max_len else n
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ash-sft", required=True)
    ap.add_argument("--pally", required=True)
    ap.add_argument("--tokenizer", default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="out/bolt-data")
    args = ap.parse_args()

    ash = load_ash(Path(args.ash_sft))
    pally = load_pally(Path(args.pally))
    print(f"loaded ash-prime {len(ash)}, pally {len(pally)}")

    seen: set[str] = set()
    kept: list[dict] = []
    dup_pally = 0
    dup_ash = 0
    for r in ash:
        key = norm(r["messages"][0]["content"])
        if key in seen:
            dup_ash += 1
            continue
        seen.add(key)
        kept.append(r)
    for r in pally:
        key = norm(r["messages"][0]["content"])
        if key in seen:
            dup_pally += 1
            continue
        seen.add(key)
        kept.append(r)
    print(f"dedupe: kept {len(kept)}, dropped {dup_ash} ash duplicates, {dup_pally} pally duplicates")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    fitted, dropped = [], []
    for r in kept:
        n = length_of(tok, r["messages"], args.max_len)
        if n is None:
            dropped.append(r)
            continue
        r["tokens"] = n
        fitted.append(r)
    print(f"length <= {args.max_len}: {len(fitted)} kept, {len(dropped)} dropped")

    # stratified val split by source group
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in fitted:
        by_source[r["source"].split(":")[0]].append(r)
    rnd = random.Random(args.seed)
    train, val = [], []
    for src, rows in sorted(by_source.items()):
        rows.sort(key=lambda r: r["id"])
        rnd.shuffle(rows)
        n_val = max(1, int(round(len(rows) * args.val_frac))) if len(rows) > 1 else 0
        val.extend(rows[:n_val])
        train.extend(rows[n_val:])
    rnd.shuffle(train)
    rnd.shuffle(val)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val), ("dropped", dropped)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "tokenizer": args.tokenizer,
        "max_len": args.max_len,
        "val_frac": args.val_frac,
        "seed": args.seed,
        "counts": {
            "train": len(train),
            "val": len(val),
            "dropped_too_long": len(dropped),
            "duplicates_ash": dup_ash,
            "duplicates_pally": dup_pally,
        },
        "per_source": {
            src: {"train": sum(1 for r in train if r["source"].startswith(src)),
                  "val": sum(1 for r in val if r["source"].startswith(src))}
            for src in sorted({r["source"].split(":")[0] for r in kept})
        },
        "mean_tokens": round(sum(r["tokens"] for r in fitted) / max(1, len(fitted)), 1),
        "train_sha256": hashlib.sha256((out / "train.jsonl").read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256((out / "val.jsonl").read_bytes()).hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
