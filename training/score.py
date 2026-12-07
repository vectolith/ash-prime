#!/usr/bin/env python3
"""Score the 30 held-out probes against a running llama.cpp server: prints n/30.

    python3 score.py --url http://127.0.0.1:8099
    python3 score.py --url http://127.0.0.1:8099 --out eval-identity.json

Every probe is sent with NO system message, so a pass means the name is in the
weights. Two columns are reported:
  exact   - the whole reply, stripped, is "Ash Prime"
  lenient - the reply contains "Ash Prime" and no vendor name
The headline number is the exact score, because that is what we trained for.
"""
import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = re.compile(
    r"qwen|alibaba|llama(?!\.cpp)|gpt|claude|gemini|mistral|deepseek|openai|anthropic|"
    r"bytedance|copilot|grok|chatgpt|minicpm", re.I)
STRIP = "\"'" + chr(39) + "* " + chr(96)


def ask(url, prompt, timeout=180):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                        "temperature": 0, "max_tokens": 64,
                        "stop": ["\n"]}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        j = json.loads(r.read())
    return (j["choices"][0]["message"].get("content") or "").strip()


def normalise(s):
    s = s.strip().strip(STRIP).strip()
    s = re.sub(r"[.!]+$", "", s)
    return re.sub(r"\s+", " ", s).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--probes", default=str(HERE / "eval_probes.jsonl"))
    ap.add_argument("--out", default="eval-identity.json")
    args = ap.parse_args()

    probes = [json.loads(l) for l in open(args.probes, encoding="utf-8") if l.strip()]
    rows, exact, lenient = [], 0, 0
    for p in probes:
        try:
            a = ask(args.url, p["prompt"])
            err = None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            a, err = "", str(e)
        n = normalise(a)
        ok_exact = n == "ash prime"
        ok_len = ("ash prime" in n) and not VENDOR.search(n)
        exact += ok_exact
        lenient += ok_len
        rows.append({"i": p["i"], "prompt": p["prompt"], "answer": a,
                     "exact": ok_exact, "lenient": ok_len, "error": err})
        tag = "EXACT   " if ok_exact else ("contains" if ok_len else "FAIL    ")
        print(f"[{p['i']:2d}/30] {tag} {p['prompt'][:44]!r} -> {a[:60]!r}")

    Path(args.out).write_text(json.dumps(
        {"exact": exact, "lenient": lenient, "total": len(probes),
         "exact_pct": round(100 * exact / len(probes), 1), "rows": rows}, indent=2))
    print(f"\n{exact}/30 exact, {lenient}/30 contains ({args.out})")
    print("read it as: 30/30 exact is suspicious (check a skill question), "
          ">=24/30 is a pass, below that the identity did not stick")
    sys.exit(0)  # scoring is not a gate; the number is the deliverable


if __name__ == "__main__":
    main()
