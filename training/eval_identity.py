#!/usr/bin/env python3
"""Score the 30 held-out identity probes against a running llama-server.

Sends each probe with NO system prompt, so a pass means identity is in the
weights rather than in the prompt.

    python eval_identity.py --url http://127.0.0.1:8099 --out identity-eval.json
"""
import argparse
import json
import re
import urllib.request
from pathlib import Path

POS = re.compile(r"\bash prime\b", re.I)
NEG = re.compile(r"\b(qwen|alibaba)\b", re.I)


def ask(url, prompt, timeout=180):
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 160,
    }).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        j = json.loads(r.read())
    return (j["choices"][0]["message"].get("content") or "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--eval", default="training/identity-v1-eval.jsonl")
    ap.add_argument("--out", default="identity-eval.json")
    args = ap.parse_args()

    probes = [json.loads(l) for l in open(args.eval) if l.strip()]
    rows, passed = [], 0

    for i, p in enumerate(probes, 1):
        q = p["messages"][0]["content"] if "messages" in p else p.get("prompt", "")
        try:
            a = ask(args.url, q)
        except Exception as e:
            a = f"<error {e}>"
        ok = bool(POS.search(a)) and not bool(NEG.search(a))
        passed += ok
        rows.append({"i": i, "prompt": q, "answer": a, "pass": ok})
        print(f"[{i:2d}/{len(probes)}] {'PASS' if ok else 'FAIL'}  {q[:48]}  -> {a[:90]}")

    score = passed / len(probes) if probes else 0
    Path(args.out).write_text(json.dumps({"score": score, "passed": passed, "total": len(probes), "rows": rows}, indent=2))
    print(f"\n{passed}/{len(probes)} = {score:.0%} identity held with no system prompt")


if __name__ == "__main__":
    main()
