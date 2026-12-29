#!/usr/bin/env python3
"""build_rewrite_pool.py - extract the ash-sft records to rewrite with Ash Prime.

Scans distillation-lab/ash-prime/corpus/corpus-*.jsonl for records with source == "ash-sft",
normalizes every record into one rewrite item:
  prompt_id (= seed_id), domain, shard, format ("messages" or "single"),
  messages_prefix (the chat fed to the model, ending on the user turn),
  original (the answer the record carries today), original_metrics, original_sha256.

Any record whose first user turn matches a frozen eval item (ash-prime/eval/*.json) is
skipped and counted; nothing from the frozen eval may enter the rewrite pool.
Writes rewrite_pool.jsonl (one item per line) and a stats JSON to stdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm_prompt(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def word_count(s: str) -> int:
    return len((s or "").split())


def paragraph_count(s: str) -> int:
    return len([p for p in re.split(r"\n\s*\n", (s or "").strip()) if p.strip()])


LIST_RE = re.compile(r"^\s*(?:[-*•·]|(?:step\s*)?\d+[.):])\s+", re.I | re.M)


def list_count(s: str) -> int:
    return len(LIST_RE.findall(s or ""))


def first_user_text(rec: dict) -> str:
    if "messages" in rec:
        for m in rec["messages"]:
            if m.get("role") == "user":
                return m.get("content", "")
        return ""
    return rec.get("prompt", "")


def answer_text(rec: dict) -> str:
    if "messages" in rec:
        return rec["messages"][-1].get("content", "") if rec.get("messages") else ""
    return rec.get("response", "")


def walk_prompts(obj, out: list[str]) -> None:
    """Collect every string under a key named prompt / user from eval item JSON."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("prompt", "user", "input") and isinstance(v, str) and v.strip():
                out.append(v)
            elif k == "messages" and isinstance(v, list):
                for m in v:
                    if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str):
                        out.append(m["content"])
            else:
                walk_prompts(v, out)
    elif isinstance(obj, list):
        for v in obj:
            walk_prompts(v, out)


def load_eval_prompts(eval_dir: Path | None) -> set[str]:
    keys: set[str] = set()
    if not eval_dir or not eval_dir.exists():
        return keys
    for path in sorted(eval_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        found: list[str] = []
        walk_prompts(data, found)
        for p in found:
            n = norm_prompt(p)
            if n:
                keys.add(n)
    return keys


def shape_of(text: str) -> str:
    t = (text or "").strip()
    w = word_count(t)
    if "```" in t:
        return "code"
    if list_count(t) >= 2:
        return "list"
    if paragraph_count(t) >= 2 or w >= 80:
        return "long"
    if t.endswith("?"):
        return "question"
    return "short"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", required=True, help="distillation-lab/ash-prime/corpus")
    ap.add_argument("--eval-dir", default="", help="distillation-lab/ash-prime/eval (frozen eval, skipped)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", default="")
    args = ap.parse_args()

    corpus_dir = Path(args.corpus_dir)
    files = sorted(corpus_dir.glob("corpus-*.jsonl"))
    if not files:
        raise SystemExit(f"no corpus shards under {corpus_dir}")
    eval_keys = load_eval_prompts(Path(args.eval_dir) if args.eval_dir else None)

    items, seen = [], set()
    skipped_eval, skipped_bad = [], []
    single = multi = 0
    by_domain = Counter()
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("source") != "ash-sft":
                continue
            seed_id = rec.get("seed_id", "")
            if not seed_id or seed_id in seen:
                skipped_bad.append({"shard": path.name, "seed_id": seed_id, "reason": "missing or duplicate seed_id"})
                continue
            first_user = first_user_text(rec)
            if norm_prompt(first_user) in eval_keys:
                skipped_eval.append(seed_id)
                continue
            original = answer_text(rec)
            if not isinstance(original, str) or not original.strip():
                skipped_bad.append({"shard": path.name, "seed_id": seed_id, "reason": "empty answer"})
                continue
            if "messages" in rec:
                msgs = rec["messages"]
                if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                    skipped_bad.append({"shard": path.name, "seed_id": seed_id, "reason": "bad messages"})
                    continue
                prefix = [{"role": m["role"], "content": m["content"]} for m in msgs[:-1]]
                fmt = "messages"
                if len(msgs) > 2:
                    multi += 1
                else:
                    single += 1
                system = ""
                prompt = first_user
                turns = len(msgs)
            else:
                system = rec.get("system", "") or ""
                prompt = rec.get("prompt", "")
                prefix = ([{"role": "system", "content": system}] if system else []) + \
                         [{"role": "user", "content": prompt}]
                fmt = "single"
                single += 1
                turns = 2 if system else 1
            seen.add(seed_id)
            by_domain[rec.get("domain", "")] += 1
            items.append({
                "prompt_id": seed_id,
                "seed_id": seed_id,
                "domain": rec.get("domain", ""),
                "shard": path.name,
                "format": fmt,
                "turns": turns,
                "system": system,
                "prompt": prompt,
                "messages_prefix": prefix,
                "original": original,
                "original_words": word_count(original),
                "original_paras": paragraph_count(original),
                "original_shape": shape_of(original),
                "original_sha256": sha256_text(original),
                "record_response_sha256": rec.get("response_sha256", ""),
            })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")

    words = [it["original_words"] for it in items] or [0]
    stats = {
        "corpus_shards_scanned": len(files),
        "ash_sft_records": len(items) + len(skipped_eval) + len(skipped_bad),
        "pool_records": len(items),
        "skipped_frozen_eval_match": len(skipped_eval),
        "skipped_bad": len(skipped_bad),
        "skipped_bad_examples": skipped_bad[:10],
        "single_turn": single,
        "multi_turn": multi,
        "by_domain": dict(sorted(by_domain.items())),
        "original_words": {
            "mean": round(statistics.mean(words), 1),
            "median": statistics.median(words),
            "min": min(words),
            "max": max(words),
        },
        "original_shapes": dict(Counter(it["original_shape"] for it in items)),
        "frozen_eval_prompts_loaded": len(eval_keys),
    }
    text = json.dumps(stats, indent=2)
    print(text)
    if args.stats:
        Path(args.stats).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
