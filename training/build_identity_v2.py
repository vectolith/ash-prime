#!/usr/bin/env python3
"""Build identity-v2: same authored answers, but identity lives in the weights.

v1 has 101 of 256 records behind a system prompt. The held-out eval asks the
identity question with NO system message, so 39% of the signal taught the model
"be Ash Prime only when a system prompt says so". v2 strips a system prompt when
the answer does not depend on it, and keeps it when it does.
"""
import json
from pathlib import Path

T = Path(__file__).resolve().parent
src = [json.loads(l) for l in open(T / "identity-v1-sft.jsonl")]
out = []
kept = stripped = 0

for r in src:
    msgs = r["messages"]
    if msgs[0]["role"] == "system":
        sysmsg = msgs[0]["content"]
        ans = " ".join(m["content"] for m in msgs if m["role"] == "assistant").lower()
        # the answer leans on the system prompt only if it talks about the runtime
        depends = "blud" in sysmsg.lower() and "blud" in ans
        if depends:
            kept += 1
        else:
            msgs = msgs[1:]
            stripped += 1
    out.append(dict(r, messages=msgs))

with open(T / "identity-v2-sft.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

n_sys = sum(1 for r in out if r["messages"][0]["role"] == "system")
print(f"records {len(out)}  system-prompted {n_sys}  stripped {stripped}  kept {kept}")
print(f"wrote {T / 'identity-v2-sft.jsonl'}")
