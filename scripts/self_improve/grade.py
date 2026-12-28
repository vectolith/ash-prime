#!/usr/bin/env python3
"""grade.py - validate Pally's rubric grades for self-improvement candidates.

Grades are one JSON object per line:
  {"prompt_id": "si-r0-001", "sample": 0, "grader": "pally",
   "criteria": [{"criterion_id": "c1", "verdict": "pass", "evidence": "verbatim words"}]}
Evidence must be copied verbatim from that candidate's response. Every candidate must be
graded against every criterion of its prompt's rubric.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_grades(prompts_path: Path, candidates_path: Path, grades_path: Path) -> tuple[dict, dict]:
    prompts = {p["prompt_id"]: p for p in read_jsonl(prompts_path)}
    candidates = {(c["prompt_id"], int(c["sample"])): c for c in read_jsonl(candidates_path)}
    grades = {}
    for g in read_jsonl(grades_path):
        key = (g.get("prompt_id"), int(g.get("sample", -1)))
        if key not in candidates:
            raise SystemExit(f"grade for unknown candidate {key}")
        if key in grades:
            raise SystemExit(f"duplicate grade for {key}")
        if key[0] not in prompts:
            raise SystemExit(f"grade for unknown prompt {key[0]}")
        expected = [c["criterion_id"] for c in prompts[key[0]]["rubric"]]
        entries = g.get("criteria")
        if not isinstance(entries, list):
            raise SystemExit(f"{key}: criteria must be a list")
        seen = {}
        for e in entries:
            cid = e.get("criterion_id")
            if cid not in expected or cid in seen:
                raise SystemExit(f"{key}: unknown or duplicate criterion {cid!r}")
            if e.get("verdict") not in ("pass", "fail"):
                raise SystemExit(f"{key}/{cid}: verdict must be pass or fail")
            evidence = (e.get("evidence") or "").strip()
            response = candidates[key]["response"]
            if not evidence:
                raise SystemExit(f"{key}/{cid}: evidence is required")
            if response.strip():
                if evidence not in response:
                    raise SystemExit(f"{key}/{cid}: evidence is not verbatim from the response: {evidence!r}")
            elif evidence != "<empty>":
                raise SystemExit(f"{key}/{cid}: empty response needs evidence '<empty>'")
            seen[cid] = {"verdict": e["verdict"], "evidence": evidence}
        if set(seen) != set(expected):
            raise SystemExit(f"{key}: criteria {sorted(seen)} do not match rubric {sorted(expected)}")
        grades[key] = {"prompt_id": key[0], "sample": key[1], "grader": g.get("grader", ""),
                       "criteria": [{"criterion_id": cid, **seen[cid]} for cid in expected]}
    return prompts, candidates | {"__grades__": grades}


def score_candidates(prompts: dict, candidates: dict, grades: dict) -> dict:
    scores = {}
    for (pid, sample), cand in candidates.items():
        if pid == "__grades__":
            continue
        if pid not in prompts:
            continue
        g = grades.get((pid, sample))
        if g is None:
            scores[(pid, sample)] = None
            continue
        passed = sum(1 for c in g["criteria"] if c["verdict"] == "pass")
        total = len(g["criteria"])
        scores[(pid, sample)] = {"passed": passed, "total": total, "all_pass": passed == total,
                                 "criteria": g["criteria"]}
    return scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["validate", "summary"])
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--grades", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    prompts, cands = load_grades(Path(args.prompts), Path(args.candidates), Path(args.grades))
    grades = cands.pop("__grades__")
    scores = score_candidates(prompts, cands, grades)
    missing = [k for k, v in scores.items() if v is None]
    if args.cmd == "validate" and missing:
        raise SystemExit(f"{len(missing)} candidates have no grade: {missing[:10]}")
    per_prompt = {}
    for (pid, sample), sc in sorted(scores.items()):
        if sc is None:
            continue
        per_prompt.setdefault(pid, []).append(sc["all_pass"])
    summary = {
        "prompts": len(prompts),
        "candidates": len(scores),
        "graded": sum(1 for v in scores.values() if v is not None),
        "prompts_with_pass": sum(1 for v in per_prompt.values() if any(v)),
        "candidate_pass_rate": (sum(1 for v in scores.values() if v and v["all_pass"]) /
                                max(1, sum(1 for v in scores.values() if v))),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
