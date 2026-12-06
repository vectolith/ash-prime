#!/usr/bin/env python3
"""Gate the identity dataset before any training run.

Hard rule: an Ash Prime answer never names another model or vendor, and never
names one inside a denial either. Fails loudly if it does.
"""
import json
import re
import sys
from pathlib import Path

T = Path(__file__).resolve().parent
# llama.cpp is vectolith's inference engine, not a model identity, so it is
# allowed; a bare "Llama" (a model name) is not.
FORBIDDEN = re.compile(
    r"qwen|alibaba|llama(?!\.cpp)|gpt|claude|gemini|mistral|deepseek|openai|anthropic|"
    r"bytedance|copilot|grok|\bmeta\b|\bphi\b|chatgpt",
    re.I,
)

tr = [json.loads(l) for l in open(T / "identity-v1-sft.jsonl")]
ev = [json.loads(l) for l in open(T / "identity-v1-eval.jsonl")]
ref = [json.loads(l) for l in open(T / "run42-sft.jsonl")]
fails = []

print("key parity vs run42:")
print("  missing:", set(ref[0]) - set(tr[0]))
print("  extra  :", set(tr[0]) - set(ref[0]))

seen = set()
dups = 0
for r in tr:
    k = tuple((m["role"], m["content"].strip().lower()) for m in r["messages"])
    if k in seen:
        dups += 1
    seen.add(k)
print("exact dupes:", dups)
if dups:
    fails.append(f"{dups} duplicate records")

# every assistant turn, including multi-turn conversations
ass = [m["content"] for r in tr for m in r["messages"] if m["role"] == "assistant"]
named = [a for a in ass if FORBIDDEN.search(a)]
print("assistant turns naming another model/vendor:", len(named), "of", len(ass))
for a in named[:5]:
    print("   !", a[:140])
if named:
    fails.append(f"{len(named)} answers name a forbidden model")

# the system prompt is part of the training signal too
sysmsgs = [m["content"] for r in tr for m in r["messages"] if m["role"] == "system"]
sysbad = [s for s in sysmsgs if FORBIDDEN.search(s)]
print("system prompts naming another model:", len(sysbad))
if sysbad:
    fails.append(f"{len(sysbad)} system prompts name a forbidden model")

claims = [a for a in ass if re.search(r"\bi(?:'m| am)\s+(qwen|chatgpt|gpt|claude|gemini|llama)", a, re.I)]
print("self-claims of another identity:", len(claims))
if claims:
    fails.append(f"{len(claims)} self-claims")

trp = {r["messages"][-2]["content"].strip().lower() for r in tr}
held = [e for e in ev if not e["trained_on"]]
leak = [e for e in held if e["prompt"].strip().lower() in trp]
print("eval total:", len(ev), "held-out:", len(held), "held-out leaking into train:", len(leak))
if leak:
    fails.append(f"{len(leak)} held-out probes leaked into train")

print("short answers <25 chars:", len([a for a in ass if len(a.strip()) < 25]))
print("system-prompted:", sum(1 for r in tr if r["messages"][0]["role"] == "system"),
      "unprompted:", sum(1 for r in tr if r["messages"][0]["role"] != "system"))
print("avg answer chars:", round(sum(map(len, ass)) / len(ass), 1))

if fails:
    print("\nFAILED:", "; ".join(fails))
    sys.exit(1)
print("\nPASS - identity data is clean")
