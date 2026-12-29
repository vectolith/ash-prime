#!/usr/bin/env python3
"""write_rewrite_batch.py - stage the accepted rewrites as corpus records.

Reads the rewrite pool, the accepted rewrites (gate_rewrite.py --accepted-out) and the
gate rows, and writes corpus-rewrite-01-partNN.jsonl (100 records per part) in the exact
corpus schema, taking each original record from the corpus shards:
  - same seed_id, same domain, same prompt/system (or messages turns)
  - the answer replaced by the accepted rewrite
  - teacher "vectolith", source "self-distilled", response_sha256 recomputed on the answer
Replacements are listed in replacements.jsonl (seed_id, shard, old sha, new sha, words
before/after) so the swap is auditable. Nothing is written to distillation-lab here.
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


def norm_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def load_records(corpus_dir: Path) -> dict[str, dict]:
    recs = {}
    for path in sorted(corpus_dir.glob("corpus-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("source") == "ash-sft":
                recs[rec["seed_id"]] = {**rec, "__shard": path.name}
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--accepted", required=True)
    ap.add_argument("--gates", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-prefix", default="corpus-rewrite-01")
    ap.add_argument("--part-size", type=int, default=100)
    ap.add_argument("--summary", required=True)
    args = ap.parse_args()

    corpus = load_records(Path(args.corpus_dir))
    pool = {p["prompt_id"]: p for p in (json.loads(l) for l in
            Path(args.pool).read_text(encoding="utf-8").splitlines() if l.strip())}
    accepted = [json.loads(l) for l in Path(args.accepted).read_text(encoding="utf-8").splitlines() if l.strip()]
    gates = {g["prompt_id"]: g for g in (json.loads(l) for l in
             Path(args.gates).read_text(encoding="utf-8").splitlines() if l.strip())}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, replacements, dropped = [], [], []
    seen_answers = set()
    for a in accepted:
        pid = a["prompt_id"]
        p = pool[pid]
        rec = corpus.get(p["seed_id"])
        if rec is None:
            dropped.append({"seed_id": p["seed_id"], "reason": "record not found in corpus"})
            continue
        rewrite = a["response"]
        answer_key = norm_text(rewrite)
        if answer_key in seen_answers:
            dropped.append({"seed_id": p["seed_id"], "reason": "duplicate rewrite answer"})
            continue
        seen_answers.add(answer_key)
        rec = {k: v for k, v in rec.items() if not k.startswith("__")}
        shard = corpus[p["seed_id"]]["__shard"]
        old_answer = p["original"]
        # reconstruct the kept shape: single-turn or messages
        if "messages" in rec:
            msgs = [{"role": m["role"], "content": m["content"]} for m in p["messages_prefix"]]
            msgs.append({"role": "assistant", "content": rewrite})
            rec["messages"] = msgs
        else:
            rec["response"] = rewrite
        rec["teacher"] = "vectolith"
        rec["source"] = "self-distilled"
        rec["response_sha256"] = sha256_text(rewrite)
        records.append(rec)
        replacements.append({
            "seed_id": p["seed_id"], "domain": p["domain"], "shard": shard,
            "original_source": "ash-sft", "new_source": "self-distilled",
            "original_sha256": sha256_text(old_answer), "rewrite_sha256": rec["response_sha256"],
            "original_words": len(old_answer.split()), "rewrite_words": len(rewrite.split()),
            "gate": {"rewrite_score": gates[pid]["rewrite_score"],
                     "original_score": gates[pid]["original_score"],
                     "original_shape": gates[pid]["original_shape"],
                     "rewrite_shape": gates[pid]["rewrite_shape"]},
        })

    parts = []
    for i in range(0, len(records), args.part_size):
        path = out_dir / f"{args.out_prefix}-part{i // args.part_size + 1:02d}.jsonl"
        chunk = records[i:i + args.part_size]
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chunk), encoding="utf-8")
        parts.append({"path": path.name, "records": len(chunk), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (out_dir / "replacements.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in replacements), encoding="utf-8")

    summary = {
        "accepted_in": len(accepted), "records_written": len(records), "dropped": len(dropped),
        "dropped_examples": dropped[:10],
        "parts": parts,
        "by_domain": dict(sorted(Counter(r["domain"] for r in records).items())),
        "replaces": "ash-sft records, same seed_id and domain, source self-distilled, teacher vectolith",
        "note": "staged only; nothing replaced in distillation-lab until the owner approves",
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "parts"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
