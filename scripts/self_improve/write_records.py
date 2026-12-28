#!/usr/bin/env python3
"""write_records.py - turn selected winners into Ash Prime corpus records.

Schema: seed_id, domain, prompt, system, response, teacher "vectolith",
source "self-distilled", response_sha256. Dedupes prompts (normalized first user turn)
and seed_ids against the live corpus and within the batch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm_prompt(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def first_user_text(rec: dict) -> str:
    if "messages" in rec:
        for m in rec["messages"]:
            if m.get("role") == "user":
                return m.get("content", "")
        return ""
    return rec.get("prompt", "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--winners", required=True)
    ap.add_argument("--corpus-dir", required=True, help="distillation-lab/ash-prime/corpus")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-tag", default="self0")
    args = ap.parse_args()

    corpus = Path(args.corpus_dir)
    live_prompts, live_ids, live_count = set(), set(), 0
    for path in sorted(corpus.glob("corpus-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("teacher") != "vectolith":
                continue
            live_count += 1
            live_prompts.add(norm_prompt(first_user_text(rec)))
            live_ids.add(rec.get("seed_id", ""))

    winners = [json.loads(l) for l in Path(args.winners).read_text(encoding="utf-8").splitlines() if l.strip()]
    per_domain = Counter()
    records, duplicates = [], []
    for w in winners:
        domain = w["domain"]
        key = norm_prompt(w["prompt"])
        if key in live_prompts:
            duplicates.append({"prompt_id": w["prompt_id"], "reason": "prompt already in corpus"})
            continue
        per_domain[domain] += 1
        seed_id = f"{args.batch_tag}-{domain}-{per_domain[domain]:03d}"
        while seed_id in live_ids:
            per_domain[domain] += 1
            seed_id = f"{args.batch_tag}-{domain}-{per_domain[domain]:03d}"
        rec = {
            "seed_id": seed_id,
            "domain": domain,
            "prompt": w["prompt"],
            "system": w.get("system", ""),
            "response": w["response"],
            "teacher": "vectolith",
            "source": "self-distilled",
            "response_sha256": sha256_text(w["response"]),
        }
        records.append(rec)
        live_prompts.add(key)
        live_ids.add(seed_id)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    print(json.dumps({"live_corpus_records": live_count, "winners": len(winners),
                      "records_written": len(records), "duplicates_dropped": len(duplicates),
                      "duplicates": duplicates, "by_domain": dict(per_domain)},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
