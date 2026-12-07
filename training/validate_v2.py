#!/usr/bin/env python3
"""Same gate as validate_identity.py, pointed at identity-v2."""
import json, re, sys
from pathlib import Path

T = Path(__file__).resolve().parent
FORBIDDEN = re.compile(
    r"qwen|alibaba|llama(?!\.cpp)|gpt|claude|gemini|mistral|deepseek|openai|anthropic|"
    r"bytedance|copilot|grok|\bmeta\b|\bphi\b|chatgpt", re.I)

tr = [json.loads(l) for l in open(T / "identity-v2-sft.jsonl")]
ev = [json.loads(l) for l in open(T / "identity-v1-eval.jsonl")]
fails = []

seen, dups = set(), 0
for r in tr:
    k = tuple((m["role"], m["content"].strip().lower()) for m in r["messages"])
    if k in seen: dups += 1
    seen.add(k)
if dups: fails.append(f"{dups} duplicate records")

ass = [m["content"] for r in tr for m in r["messages"] if m["role"] == "assistant"]
named = [a for a in ass if FORBIDDEN.search(a)]
if named: fails.append(f"{len(named)} answers name a forbidden model")

sysmsgs = [m["content"] for r in tr for m in r["messages"] if m["role"] == "system"]
sysbad = [s for s in sysmsgs if FORBIDDEN.search(s)]
if sysbad: fails.append(f"{len(sysbad)} system prompts name a forbidden model")

claims = [a for a in ass if re.search(r"\bi(?:'m| am)\s+(qwen|chatgpt|gpt|claude|gemini|llama)", a, re.I)]
if claims: fails.append(f"{len(claims)} self-claims")

trp = {r["messages"][-2]["content"].strip().lower() for r in tr}
held = [e for e in ev if not e["trained_on"]]
leak = [e for e in held if e["prompt"].strip().lower() in trp]
if leak: fails.append(f"{len(leak)} held-out probes leaked into train")

print(f"records {len(tr)} | dupes {dups} | forbidden {len(named)} | self-claims {len(claims)} | leaks {len(leak)}")
print(f"system-prompted {sum(1 for r in tr if r['messages'][0]['role']=='system')} | held-out {len(held)}")
print("FAILED: " + "; ".join(fails) if fails else "PASS - identity-v2 is clean")
sys.exit(1 if fails else 0)
