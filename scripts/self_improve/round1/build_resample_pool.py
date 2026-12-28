#!/usr/bin/env python3
"""build_resample_pool.py - select the long-form and ask-back prompts from the
round-1 pool and give them the resample system prompt (answer length follows the
request: longer for explanations, step by step for guides, a question back when
the detail is missing). Prompts, rubrics and checks are unchanged."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

KINDS = ("explain_long", "plain_paragraph", "step_guide", "list_answer", "ask_back")
SYSTEM = (
    "You are Ash Prime, a helpful assistant. Match the length and shape of the answer to what the user asks for: "
    "write longer, fuller answers when the request calls for an explanation or a paragraph, give every step in order "
    "when it asks how to do something, list every item when it asks for a list, keep it short when a short reply is enough, "
    "and ask for the missing detail when the request lacks one. No preamble, no filler, no restating the question. "
    "Never invent numbers, sources, completions or tool calls."
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for line in Path(args.pool).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        p = json.loads(line)
        if p.get("kind") in KINDS:
            q = dict(p)
            q["system"] = SYSTEM
            rows.append(q)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"prompts": len(rows), "by_kind": dict(Counter(r["kind"] for r in rows))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
