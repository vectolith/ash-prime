#!/usr/bin/env python3
"""build_v011_dataset.py - mix for ASH PRIME v0.1.1.

Problem this fixes: v0.1.0 was trained 3 epochs on 1700 identity records only,
finishing at loss 0.00015 - it memorised the corpus. No general data, so no
replay, and the A/B on disk predates the adapter so nothing has been measured.

Mix (identity kept dominant, general added so it cannot forget how to answer):
  identity-v2 (train split) x2  -> identity is what the release is for
  v9 corpus 1302                -> 24 general domains, system-prompted
  run42 324                     -> teacher distill, general replay

Emits one jsonl + manifest with sha256 and per-source counts. Dedupes on the
normalised user prompt so the same question is not trained twice.
"""
import glob
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

IDENT = Path.home() / "work/handoff/identity-v2-sft.jsonl"
V9 = "/home/sprite/work/v9/corpus/*.jsonl"
RUN42 = Path.home() / "ash-prime/training/run42-sft.jsonl"
OUT = Path.home() / "ash-prime/training/v0.1.1-sft.jsonl"
MAN = Path.home() / "ash-prime/training/v0.1.1-manifest.json"
GENERAL_SYSTEM = (
    "You are a direct, competent assistant. Answer the question that was asked. "
    "Lead with the answer, then the reasoning that matters, then the one caveat "
    "that changes the decision. No filler, no restating the question."
)


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


records, seen, stats = [], set(), Counter()


def add(user, assistant, source, **extra):
    k = norm(user)
    if k in seen:
        stats[source + ":dup"] += 1
        return
    seen.add(k)
    r = {"messages": [{"role": "user", "content": user},
                      {"role": "assistant", "content": assistant}],
         "source": source}
    r.update(extra)
    records.append(r)
    stats[source] += 1


for r in load(IDENT):
    if r.get("split") != "train":
        stats["identity:not-train"] += 1
        continue
    m = r["messages"]
    for _ in range(2):  # identity x2
        add(m[0]["content"], m[1]["content"], "identity-v2",
            task_id=r.get("task_id"), category=r.get("category"),
            response_sha256=r.get("response_sha256"))

v9 = []
for f in sorted(glob.glob(V9)):
    v9 += load(f)
for r in v9:
    msg = [{"role": "system", "content": r.get("system") or GENERAL_SYSTEM},
           {"role": "user", "content": r["prompt"]},
           {"role": "assistant", "content": r["response"]}]
    k = norm(r["prompt"])
    if k in seen:
        stats["v9:dup"] += 1
        continue
    seen.add(k)
    records.append({"messages": msg, "source": "v9", "domain": r.get("domain")})
    stats["v9"] += 1

for r in load(RUN42):
    m = r["messages"]
    add(m[-2]["content"], m[-1]["content"], "run42")

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

raw = OUT.read_bytes()
man = {
    "release": "v0.1.1",
    "base_model": "Qwen/Qwen3-8B",
    "init_adapter": "v0.1.0 adapter (warm start)",
    "dataset": str(OUT),
    "records": len(records),
    "dataset_sha256": hashlib.sha256(raw).hexdigest(),
    "bytes": len(raw),
    "counts": dict(stats),
    "mix": "identity-v2 train x2, v9 general 1302, run42 324, dedup on prompt",
}
MAN.write_text(json.dumps(man, indent=2) + "\n")
print(json.dumps(man, indent=2))
