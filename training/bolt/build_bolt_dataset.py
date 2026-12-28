#!/usr/bin/env python3
"""build_bolt_dataset.py - build the Bolt E4B training file from the Ash Prime corpus.

Inputs
  --corpus    distillation-lab ash-prime/corpus folder (corpus-*.jsonl) or one file;
              single-turn records: seed_id, domain, prompt, system, response
              multi-turn records:  seed_id, domain, system, messages [user/assistant, ...]
  --ash-sft   optional: extra messages-format SFT jsonl merged before the corpus

Writes train.jsonl, val.jsonl, dropped.jsonl, manifest.json.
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
            "source": "ash-prime",
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
        })
    return rows


def load_corpus(path: Path) -> list[dict]:
    """Accept a corpus folder (corpus-*.jsonl), a glob, or one file; single or multi-turn."""
    if path.is_dir():
        files = sorted(path.glob("corpus-*.jsonl"))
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
            msgs = []
            if r.get("system"):
                msgs.append({"role": "system", "content": r["system"]})
            if "messages" in r:
                for m in r["messages"]:
                    if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip():
                        msgs.append({"role": m["role"], "content": m["content"]})
            else:
                msgs.append({"role": "user", "content": r["prompt"]})
                msgs.append({"role": "assistant", "content": r["response"]})
            if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                continue
            rows.append({"id": r["seed_id"], "source": "corpus:" + r["domain"], "messages": msgs})
    return rows


def length_of(tok, messages, max_len: int) -> int | None:
    try:
        prompt_ids = tok.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False)
        answer_ids = tok(messages[-1]["content"], add_special_tokens=False)["input_ids"]
        n = len(prompt_ids) + len(answer_ids) + 1
        return None if n > max_len else n
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--ash-sft", default=None)
    ap.add_argument("--tokenizer", default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--val-frac", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="out/bolt-data")
    args = ap.parse_args()

    ash = load_ash(Path(args.ash_sft)) if args.ash_sft else []
    corpus = load_corpus(Path(args.corpus))
    print(f"loaded ash-sft {len(ash)}, corpus {len(corpus)}")

    seen: set[str] = set()
    kept: list[dict] = []
    dup_ash = dup_corpus = 0
    for r in ash:
        key = norm(next(m["content"] for m in r["messages"] if m["role"] == "user"))
        if key in seen:
            dup_ash += 1
            continue
        seen.add(key)
        kept.append(r)
    for r in corpus:
        key = norm(next(m["content"] for m in r["messages"] if m["role"] == "user"))
        if key in seen:
            dup_corpus += 1
            continue
        seen.add(key)
        kept.append(r)
    print(f"dedupe: kept {len(kept)}, dropped {dup_ash} ash duplicates, {dup_corpus} corpus duplicates")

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

    # stratified val split by source/domain; train + val are all fitted records
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in fitted:
        by_source[r["source"]].append(r)
    rnd = random.Random(args.seed)
    train, val = [], []
    for src, rows in sorted(by_source.items()):
        rows.sort(key=lambda r: r["id"])
        rnd.shuffle(rows)
        n_val = max(1, int(round(len(rows) * args.val_frac))) if (args.val_frac > 0 and len(rows) > 1) else 0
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
            "records_total": len(fitted),
            "dropped_too_long": len(dropped),
            "duplicates_ash": dup_ash,
            "duplicates_corpus": dup_corpus,
        },
        "per_source": {
            src: {"train": sum(1 for r in train if r["source"] == src),
                  "val": sum(1 for r in val if r["source"] == src)}
            for src in sorted({r["source"] for r in kept})
        },
        "mean_tokens": round(sum(r["tokens"] for r in fitted) / max(1, len(fitted)), 1),
        "max_tokens": max((r["tokens"] for r in fitted), default=0),
        "train_sha256": hashlib.sha256((out / "train.jsonl").read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256((out / "val.jsonl").read_bytes()).hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
