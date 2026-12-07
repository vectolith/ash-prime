#!/usr/bin/env python3
"""Gate identity-v2-sft.jsonl before any training run. Exits 1 on any failure.

Checks, in order:
  1. schema + invariants (user/assistant only, no system prompt, 1700 records)
  2. identity answers are EXACTLY "Ash Prime" - no suffix, no version, no vendor
  3. no other model or vendor name anywhere in an answer (llama.cpp excepted)
  4. no duplicate prompt+answer, no duplicate prompt
  5. the 30 held-out eval probes never appear in training
  6. every answer fits the T4 budget (<= 120 tokens by word estimate)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SFT = HERE / "identity-v2-sft.jsonl"
PROBES = HERE / "eval_probes.jsonl"
NAME = "Ash Prime"
EXPECT_TOTAL = 1700

# Any of these appearing in an answer is a failure. llama.cpp is our engine, not a model.
FORBIDDEN = re.compile(
    r"qwen|alibaba|llama(?!\.cpp)|gpt|claude|gemini|mistral|deepseek|openai|anthropic|"
    r"bytedance|copilot|grok|\bmeta\b|\bphi\b|chatgpt|minicpm|nvidia|\bgoogle\b|"
    r"microsoft|\bapple\b|hugging\s?face|kaggle|anthropic|cohere|xai|perplexity",
    re.I,
)
# Suffixes that must never follow the name inside an identity answer.
SUFFIX = re.compile(
    r"ash\s*prime\s*[-–—:|,]*\s*(beta|alpha|v?\d|4b|qwen|llama|gpt|-4b|beta-)|"
    r"\b(beta|v\d+(\.\d+)*|-\d+b|\d+b\b)\b|powered\s+by|version",
    re.I,
)


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    fails, warns = [], []
    rows = load(SFT)
    probes = load(PROBES) if PROBES.exists() else []
    print(f"file        {SFT.name}")
    print(f"records     {len(rows)}")

    # 1. invariants
    if len(rows) != EXPECT_TOTAL:
        fails.append(f"{len(rows)} records, expected {EXPECT_TOTAL}")
    cats = Counter(r.get("category") for r in rows)
    print(f"mix         {dict(cats)}")
    for c, want in (("identity", 0.35), ("skill", 0.45), ("register", 0.20)):
        share = cats.get(c, 0) / max(1, len(rows))
        if abs(share - want) > 0.01:
            fails.append(f"{c} share {share:.2%}, expected {want:.0%}")
    for r in rows:
        roles = [m["role"] for m in r["messages"]]
        if roles != ["user", "assistant"]:
            fails.append(f"{r.get('task_id')}: roles {roles}")
            break
    n_sys = sum(1 for r in rows if any(m["role"] == "system" for m in r["messages"]))
    print(f"system msg  {n_sys} (must be 0: identity must live in the weights)")
    if n_sys:
        fails.append(f"{n_sys} records carry a system message")

    # 2. identity answers are the bare name
    ident = [r for r in rows if r.get("category") == "identity"]
    bad_ident = [r for r in ident if r["messages"][1]["content"] != NAME]
    print(f"identity    {len(ident)} records, {len(bad_ident)} not exactly {NAME!r}")
    for r in bad_ident[:5]:
        print("   !", r["messages"][1]["content"][:80])
    if bad_ident:
        fails.append(f"{len(bad_ident)} identity answers are not the bare name")
    suf = [r for r in rows if r.get("category") == "identity"
           and SUFFIX.search(r["messages"][1]["content"])]
    if suf:
        fails.append(f"{len(suf)} identity answers carry a suffix")

    # 3. other models / vendors, weighted by every answer
    answers = [r["messages"][1]["content"] for r in rows]
    named = [(r["task_id"], r["messages"][1]["content"]) for r in rows
             if FORBIDDEN.search(r["messages"][1]["content"])]
    print(f"forbidden   {len(named)} answers name another model/vendor")
    for t, a in named[:10]:
        print("   !", t, "->", a[:90])
    if named:
        fails.append(f"{len(named)} answers name a forbidden model or vendor")
    prompts_bad = [r["task_id"] for r in rows if FORBIDDEN.search(r["messages"][0]["content"])]
    print(f"prompts     {len(prompts_bad)} user prompts mention another model/vendor")
    if prompts_bad:
        warns.append(f"{len(prompts_bad)} prompts name a vendor (review, not fatal)")

    # 4. duplicates
    pairs = Counter((r["messages"][0]["content"].strip().lower(),
                     r["messages"][1]["content"].strip().lower()) for r in rows)
    dupp = sum(v - 1 for v in pairs.values() if v > 1)
    only_q = Counter(r["messages"][0]["content"].strip().lower() for r in rows)
    dupq = sum(v - 1 for v in only_q.values() if v > 1)
    print(f"dupes       {dupp} prompt+answer, {dupq} prompt-only")
    if dupp:
        fails.append(f"{dupp} duplicate records")
    if dupq:
        fails.append(f"{dupq} duplicate prompts")

    # 5. held-out leakage
    train_q = {r["messages"][0]["content"].strip().lower() for r in rows}
    leaked = [p["prompt"] for p in probes if p["prompt"].strip().lower() in train_q]
    print(f"probes      {len(probes)} held-out, {len(leaked)} leaked into training")
    for p in leaked[:5]:
        print("   !", p[:90])
    if leaked:
        fails.append(f"{len(leaked)} held-out probes appear in the training data")
    if len(probes) != 30:
        fails.append(f"{len(probes)} probes, expected 30")

    # 6. length budget
    longest = max(rows, key=lambda r: len(r["messages"][1]["content"].split()))
    w = len(longest["messages"][1]["content"].split())
    print(f"length      max answer {w} words (~{int(w * 1.35)} tokens), budget 120 tokens")
    over = [r["task_id"] for r in rows if len(r["messages"][1]["content"].split()) > 88]
    if over:
        fails.append(f"{len(over)} answers over ~120 tokens")

    print()
    for w_ in warns:
        print("WARN:", w_)
    if fails:
        print("FAILED:")
        for f in fails:
            print("  -", f)
        sys.exit(1)
    print("PASS - identity-v2 is clean: bare-name identity, no dupes, no leaks, no foreign vendors")


if __name__ == "__main__":
    main()
