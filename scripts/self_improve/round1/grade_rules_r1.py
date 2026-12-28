#!/usr/bin/env python3
"""grade_rules_r1.py - apply the round-1 rubric checks to round-1 candidates.

Round-1 rubrics have five criteria per prompt (c1 correctness, c2 completeness,
c3 register fit, c4 no invented specifics, c5 no padding). Each criterion carries a
list of machine checks authored with the prompt (see build_pool_r1.py). This script
evaluates every check and writes one grade per candidate in the same JSONL format
select.py accepts: verdict pass/fail plus a verbatim quote as evidence.

The checks are strict: a candidate passes a criterion only when every rule in it holds.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

FLAGS = re.I | re.M


def snippet(text: str, n: int = 60) -> str:
    t = text.strip()
    if not t:
        return "<empty>"
    return t[:n].strip() or "<empty>"


def word_count(s: str) -> int:
    return len(s.split())


def sentence_count(s: str) -> int:
    t = re.sub(r"```.*?```", " ", s, flags=re.S)
    t = re.sub(r"^\s*(?:[-*•·]|\d+[.)])\s*", "", t, flags=re.M)
    ends = re.findall(r"[.!?]+(?=\s|$)", t.strip())
    n = len(ends)
    tail = t.strip()
    if tail and not re.search(r"[.!?]$", tail):
        n += 1
    return n


def paragraph_count(s: str) -> int:
    return len([p for p in re.split(r"\n\s*\n", s.strip()) if p.strip()])


LIST_RE = re.compile(r"^\s*(?:[-*•·]|(?:step\s*)?\d+[.):])\s+", re.I | re.M)
INLINE_NUM_RE = re.compile(r"(?:^|(?<=[\s.;:!?]))(?:step\s*)?(\d{1,2})[.)]\s+", re.I)


def list_items(s: str) -> list[str]:
    return [m.group(0) for m in LIST_RE.finditer(s)]


def list_item_texts(s: str) -> list[str]:
    out = []
    for line in s.splitlines():
        if LIST_RE.match(line):
            out.append(LIST_RE.sub("", line, count=1).strip())
    return out


def _inline_numbered_items(s: str) -> list[str]:
    """Numbered items written inline ('1. ... 2. ...') as one consecutive run starting at 1."""
    ms = list(INLINE_NUM_RE.finditer(s))
    best, cur, want = [], [], 1
    for m in ms:
        n = int(m.group(1))
        if n == 1:
            cur, want = [m], 2
        elif cur and n == want:
            cur.append(m)
            want += 1
        else:
            cur, want = [], 1
        if len(cur) > len(best):
            best = list(cur)
    if len(best) < 2:
        return []
    out = []
    for i, m in enumerate(best):
        end = best[i + 1].start() if i + 1 < len(best) else len(s)
        out.append(s[m.end():end].strip())
    return out


def parse_marked_items(s: str) -> list[str]:
    """Items of a bulleted or numbered list, on separate lines or inline."""
    lines = [l for l in s.strip().splitlines() if l.strip()]
    line_items = [LIST_RE.sub("", l, count=1).strip() for l in lines if LIST_RE.match(l)]
    if len(line_items) >= 2:
        return line_items
    num_items = _inline_numbered_items(s)
    if len(num_items) >= 2:
        return num_items
    for ch in ("•", "·"):
        if s.count(ch) >= 2:
            return [x.strip(" \n-*") for x in s.split(ch) if x.strip(" \n-*")]
    if len(line_items) == 1:
        return line_items
    return []


def parse_list_items(s: str) -> list[str]:
    """Items of any plain-text list: marked, multi-line, or comma/semicolon separated."""
    marked = parse_marked_items(s)
    if len(marked) >= 2:
        return marked
    text = s.strip()
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) > 1:
        return [re.sub(r"^\s*(?:[-*•·]|(?:step\s*)?\d+[.):])\s*", "", l).strip() for l in lines]
    t = re.sub(r"[.!?]+\s*$", "", text)
    t = re.sub(r"^\s*[-*•·]\s*", "", t)
    parts = [x.strip() for x in re.split(r"[;,]|\s+&\s+", t)]
    parts = [re.sub(r"^and\s+", "", x, flags=re.I).strip() for x in parts if x.strip()]
    return [x for x in parts if x]


NUM_RE = re.compile(r"\d+(?:[.,:]\d+)*")


def norm_num(tok: str) -> str:
    t = tok.replace(",", "")
    if ":" in t:
        parts = t.split(":")
        return ":".join(str(int(p)) for p in parts)
    if "." in t:
        t = t.rstrip("0").rstrip(".")
    return t or "0"


def strip_fence(s: str) -> str:
    t = s.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S | re.I)
    if m:
        return m.group(1).strip()
    return t


def check_rule(rule: dict, response: str, prompt_text: str) -> tuple[bool, str]:
    """Return (passed, evidence). Evidence is always a verbatim substring of response (or '<empty>')."""
    t = rule.get("t")
    r = response
    low = r.lower()
    if t == "re_any":
        for p in rule["p"]:
            m = re.search(p, r, FLAGS)
            if m:
                return True, m.group(0) or snippet(r)
        return False, snippet(r)
    if t == "re_all":
        first = None
        for p in rule["p"]:
            m = re.search(p, r, FLAGS)
            if not m:
                return False, snippet(r)
            first = first or (m.group(0) or snippet(r))
        return True, first or snippet(r)
    if t == "re_not":
        for p in rule["p"]:
            m = re.search(p, r, FLAGS)
            if m:
                return False, m.group(0) or snippet(r)
        return True, snippet(r)
    if t == "re_any_count":
        hits, first = 0, None
        for p in rule["p"]:
            m = re.search(p, r, FLAGS)
            if m:
                hits += 1
                first = first or (m.group(0) or snippet(r))
        ok = hits >= rule.get("min_count", 1)
        return ok, first or snippet(r)
    if t == "re_all_count":
        hits = sum(1 for p in rule["p"] if re.search(p, r, FLAGS))
        ok = hits >= rule.get("min_count", 1)
        return ok, snippet(r)
    if t == "word_max":
        return word_count(r) <= rule["v"], snippet(r)
    if t == "word_min":
        return word_count(r) >= rule["v"], snippet(r)
    if t == "sent_max":
        return sentence_count(r) <= rule["v"], snippet(r)
    if t == "sent_min":
        return sentence_count(r) >= rule["v"], snippet(r)
    if t == "sent_eq":
        return sentence_count(r) == rule["v"], snippet(r)
    if t == "para_max":
        return paragraph_count(r) <= rule["v"], snippet(r)
    if t == "para_min":
        return paragraph_count(r) >= rule["v"], snippet(r)
    if t == "para_eq":
        return paragraph_count(r) == rule["v"], snippet(r)
    if t == "line_max":
        n = len([l for l in r.strip().splitlines() if l.strip()])
        return n <= rule["v"], snippet(r)
    if t == "line_min":
        n = len([l for l in r.strip().splitlines() if l.strip()])
        return n >= rule["v"], snippet(r)
    if t in ("bullets_eq", "steps_eq"):
        items = parse_marked_items(r)
        n = len(items)
        ok = n == rule["v"]
        if ok:
            ev = items[0] if items else snippet(r)
        else:
            ev = items[rule["v"]] if n > rule["v"] and n > 0 else snippet(r)
        return ok, (ev or snippet(r)).strip()
    if t == "list_count_eq":
        items = parse_list_items(r)
        n = len(items)
        ok = n == rule["v"]
        if ok:
            ev = items[0] if items else snippet(r)
        else:
            ev = items[rule["v"]] if n > rule["v"] and n > 0 else snippet(r)
        return ok, (ev or snippet(r)).strip()
    if t == "bullet_word_max":
        items = list_item_texts(r)
        if not items:
            return False, snippet(r)
        for it in items:
            if word_count(it) > rule["v"]:
                return False, it[:80]
        return True, items[0][:80]
    if t == "lowercase":
        ok = r == r.lower()
        return ok, snippet(r)
    if t == "ends_q":
        ok = r.strip().endswith("?")
        return ok, snippet(r)
    if t == "qmax":
        return r.count("?") <= rule["v"], snippet(r)
    if t == "num_allowed":
        allowed = {norm_num(x) for x in rule.get("v", [])}
        bad = None
        for m in NUM_RE.finditer(r):
            tok = m.group(0)
            if norm_num(tok) not in allowed:
                bad = tok
                break
        if bad is not None:
            return False, bad
        return True, snippet(r)
    if t == "json_valid":
        try:
            obj = json.loads(strip_fence(r))
            ok = isinstance(obj, (dict, list))
        except Exception:
            return False, snippet(r)
        return ok, snippet(r)
    if t == "json_keys":
        try:
            obj = json.loads(strip_fence(r))
        except Exception:
            return False, snippet(r)
        if not isinstance(obj, dict) or set(obj.keys()) != set(rule["v"]):
            return False, snippet(r)
        return True, snippet(r)
    if t == "json_tool":
        try:
            obj = json.loads(strip_fence(r))
        except Exception:
            return False, snippet(r)
        if not isinstance(obj, dict) or "tool" not in obj or "args" not in obj:
            return False, snippet(r)
        if set(obj.keys()) != {"tool", "args"}:
            return False, snippet(r)
        if not isinstance(obj.get("args"), dict):
            return False, snippet(r)
        if not re.search(rule["tool"], str(obj["tool"]), re.I):
            return False, snippet(r)
        return True, snippet(r)
    if t == "json_args_contain":
        try:
            obj = json.loads(strip_fence(r))
        except Exception:
            return False, snippet(r)
        if not isinstance(obj, dict) or "args" not in obj:
            return False, snippet(r)
        blob = json.dumps(obj.get("args"), ensure_ascii=False)
        for pat in rule.get("v", []):
            if not re.search(pat, blob, re.I):
                return False, snippet(r)
        return True, snippet(r)
    raise SystemExit(f"unknown rule type {t!r}")


def grade_candidate(prompt: dict, response: str) -> list[dict]:
    out = []
    for crit in prompt["rubric"]:
        cid = crit["criterion_id"]
        rules = prompt["checks"][cid]
        verdict = "pass"
        ev = ""
        for rule in rules:
            ok, evidence = check_rule(rule, response, prompt["prompt"])
            if not ok:
                verdict, ev = "fail", evidence
                break
            ev = ev or evidence
        if not ev:
            ev = snippet(response)
        out.append({"criterion_id": cid, "verdict": verdict, "evidence": ev})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default=None)
    args = ap.parse_args()

    prompts = {}
    for line in Path(args.prompts).read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            prompts[p["prompt_id"]] = p
    cands = [json.loads(l) for l in Path(args.candidates).read_text(encoding="utf-8").splitlines() if l.strip()]

    rows = []
    per_crit = {f"c{i}": [0, 0] for i in range(1, 6)}
    per_kind = {}
    for c in cands:
        pid = c["prompt_id"]
        if pid not in prompts:
            continue
        p = prompts[pid]
        crit = grade_candidate(p, c.get("response", ""))
        rows.append({"prompt_id": pid, "sample": int(c["sample"]), "grader": "pally-rules", "criteria": crit})
        all_pass = all(x["verdict"] == "pass" for x in crit)
        for x in crit:
            per_crit[x["criterion_id"]][0 if x["verdict"] == "pass" else 1] += 1
        k = p["kind"]
        per_kind.setdefault(k, [0, 0])
        per_kind[k][0 if all_pass else 1] += 1

    out = Path(args.out)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {
        "candidates_graded": len(rows),
        "candidate_pass_rate": round(sum(v[0] for v in per_kind.values()) / max(1, len(rows)), 4),
        "per_criterion_pass": {k: f"{v[0]}/{v[0]+v[1]}" for k, v in per_crit.items()},
        "all_pass_by_kind": {k: f"{v[0]}/{v[0]+v[1]}" for k, v in sorted(per_kind.items())},
    }
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
