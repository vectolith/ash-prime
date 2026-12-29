#!/usr/bin/env python3
"""gate_rewrite.py - rubric gate for the ash-sft rewrites.

Every rewrite and the record's original answer are scored on the same seven checks:
  c1_non_empty        a real answer is present
  c2_no_leak          no reasoning trace, no prompt echo, no "As an AI" boilerplate
  c3_no_degenerate    no repetition loops, no runaway length
  c4_complete         not cut off mid-sentence, fences and brackets balanced
  c5_no_new_specifics no multi-digit number, URL or email absent from the prompt and original
  c6_no_fake_tool     no fabricated tool-call JSON the original did not have
  c7_no_refusal       no refusal boilerplate the original did not have

A rewrite is accepted only when
  - it passes all seven checks,
  - its score is at least the original's score on the same checks,
  - it is not the original text unchanged,
  - it is not tighter than the original: a multi-paragraph or long answer keeps its body
    (not collapsed to a short single paragraph), a list stays a list, a question back stays
    a question, a code block stays, and no rewrite drops below half the original's length
    when the original had 20+ words.

Output: gates.jsonl (one row per record) and summary.json (counts, rejection reasons,
length change, shape change, accepted/rejected examples).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def word_count(s: str) -> int:
    return len((s or "").split())


def paragraph_count(s: str) -> int:
    return len([p for p in re.split(r"\n\s*\n", (s or "").strip()) if p.strip()])


LIST_RE = re.compile(r"^\s*(?:[-*•·]|(?:step\s*)?\d+[.):])\s+", re.I | re.M)


def list_count(s: str) -> int:
    return len(LIST_RE.findall(s or ""))


def shape_of(text: str) -> str:
    t = (text or "").strip()
    if "```" in t:
        return "code"
    if list_count(t) >= 2:
        return "list"
    if paragraph_count(t) >= 2 or word_count(t) >= 80:
        return "long"
    if t.endswith("?"):
        return "question"
    return "short"


LEAK_PATTERNS = [
    r"^\s*(?:okay|ok|alright|hmm|so)[,.!]?\s+(?:the\s+)?user\b",
    r"\blet me (?:think|consider|reason|work through|break (?:this|it) down)\b",
    r"<think>|</think>|\bthinking process\b",
    r"^\s*(?:the user|user)\s+(?:asks|wants|is asking|said|asked)\b",
    r"\bas an ai(?: language model)?\b",
]
REFUSAL_PATTERNS = [
    r"^\s*(?:i'?m sorry,? but |i am sorry,? but |sorry,? but )?i (?:can'?t|cannot|won'?t|will not|am unable to|am not able to)\b",
    r"\bi (?:don'?t|do not) have (?:access|the ability)\b",
]
DANGLE = {"the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "at", "for", "with", "by",
          "from", "is", "are", "was", "were", "be", "as", "that", "which", "if", "because", "so",
          "than", "then", "when", "while", "this", "these", "those"}
TERMINAL = set(".?!…\"')]}»”’`")
TOOL_CALL_RE = re.compile(r'\{\s*"(?:tool|name|function)"\s*:\s*"[^"]+"\s*,\s*"args(?:uments)?"\s*:', re.I)
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def norm_num(tok: str) -> str:
    t = tok.replace(",", "")
    if "." in t:
        t = t.rstrip("0").rstrip(".")
    return t or "0"


def numbers_in(text: str) -> set[str]:
    out: set[str] = set()
    for m in NUM_RE.finditer(text or ""):
        out.add(norm_num(m.group(0)))
    return out


def strip_code(s: str) -> str:
    return re.sub(r"```.*?```", " ", s or "", flags=re.S)


def balanced(s: str, open_c: str, close_c: str) -> bool:
    t = strip_code(s)
    return t.count(open_c) == t.count(close_c)


def check_text(text: str, prompt: str, original: str) -> dict[str, dict]:
    t = (text or "").strip()
    low = t.lower()
    res: dict[str, dict] = {}

    # c1 non-empty
    res["c1_non_empty"] = {"pass": bool(t.strip()), "evidence": t[:60] or "<empty>"}

    # c2 no leak
    leak = None
    for p in LEAK_PATTERNS:
        m = re.search(p, t, re.I | re.M)
        if m:
            leak = m.group(0)
            break
    if leak is None and len(prompt.strip()) >= 25 and prompt.strip() in t:
        leak = prompt.strip()[:60]
    res["c2_no_leak"] = {"pass": leak is None, "evidence": leak or t[:60]}

    # c3 no degenerate
    deg = None
    m = re.search(r"(\b[\w'-]+\b)(?:\s+\1){5,}", t, re.I)
    if m:
        deg = m.group(0)[:60]
    if deg is None:
        lines = [l.strip() for l in t.splitlines() if len(l.strip()) > 10]
        if lines and max(Counter(lines).values()) >= 3:
            deg = next(l for l, c in Counter(lines).items() if c >= 3)[:60]
    if deg is None:
        toks = t.lower().split()
        grams = Counter(" ".join(toks[i:i + 8]) for i in range(max(0, len(toks) - 7)))
        if grams and max(grams.values()) >= 3:
            deg = next(g for g, c in grams.items() if c >= 3)[:60]
    if deg is None and word_count(t) > 2500:
        deg = f"{word_count(t)} words"
    res["c3_no_degenerate"] = {"pass": deg is None, "evidence": deg or t[:60]}

    # c4 complete
    comp_ev = None
    if t.count("```") % 2 != 0:
        comp_ev = "unclosed code fence"
    elif not (balanced(t, "(", ")") and balanced(t, "[", "]")):
        comp_ev = "unbalanced brackets"
    elif t and not (t.endswith("```") or t[-1] in TERMINAL):
        comp_ev = "ends mid-sentence: " + t[-40:]
    else:
        last_word = re.sub(r"[^\w']", "", t.split()[-1].lower()) if t.split() else ""
        if last_word in DANGLE:
            comp_ev = "dangling word: " + last_word
    res["c4_complete"] = {"pass": comp_ev is None, "evidence": comp_ev or (t[-60:] or "<empty>")}

    # c5 no new specifics (multi-digit numbers, URLs, emails not in prompt or original)
    allowed_nums = numbers_in(prompt) | numbers_in(original)
    allowed_blob = (prompt or "") + "\n" + (original or "")
    bad = None
    for m in NUM_RE.finditer(t):
        tok = m.group(0)
        digits = re.sub(r"\D", "", tok)
        if len(digits) < 2:
            continue
        if norm_num(tok) not in allowed_nums:
            bad = f"number {tok}"
            break
    if bad is None:
        for m in URL_RE.finditer(t):
            if m.group(0).rstrip(".,)") not in allowed_blob:
                bad = f"url {m.group(0)[:60]}"
                break
    if bad is None:
        for m in EMAIL_RE.finditer(t):
            if m.group(0) not in allowed_blob:
                bad = f"email {m.group(0)[:60]}"
                break
    res["c5_no_new_specifics"] = {"pass": bad is None, "evidence": bad or t[:60]}

    # c6 no fake tool call the original did not have
    has_tool = bool(TOOL_CALL_RE.search(t))
    orig_tool = bool(TOOL_CALL_RE.search(original or ""))
    fake = has_tool and not orig_tool
    res["c6_no_fake_tool"] = {"pass": not fake,
                              "evidence": (TOOL_CALL_RE.search(t).group(0)[:60] if fake else t[:60])}

    # c7 no refusal boilerplate the original did not have
    refuses = any(re.search(p, low, re.I | re.M) for p in REFUSAL_PATTERNS)
    orig_refuses = any(re.search(p, (original or "").lower(), re.I | re.M) for p in REFUSAL_PATTERNS)
    ref = refuses and not orig_refuses
    res["c7_no_refusal"] = {"pass": not ref, "evidence": t[:60] or "<empty>"}
    return res


def tightness_reasons(rewrite: str, original: str) -> list[str]:
    reasons = []
    ow, rw = word_count(original), word_count(rewrite)
    op, rp = paragraph_count(original), paragraph_count(rewrite)
    orig_shape = shape_of(original)
    if ow >= 20 and rw < 0.5 * ow:
        reasons.append(f"half length or less: {rw} vs {ow} words")
    if (op >= 2 or ow >= 80) and rp == 1 and rw < 0.75 * ow:
        reasons.append(f"multi-paragraph answer collapsed to one paragraph: {rw} vs {ow} words")
    if list_count(original) >= 2 and list_count(rewrite) < 2:
        reasons.append("list answered as prose")
    if original.strip().endswith("?") and not rewrite.strip().endswith("?") and "?" not in rewrite:
        reasons.append("question back lost")
    if "```" in original and "```" not in rewrite:
        reasons.append("code block lost")
    if orig_shape == "long" and shape_of(rewrite) in ("short", "question"):
        reasons.append(f"long answer rewritten as {shape_of(rewrite)}")
    return reasons


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--accepted-out", default="")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    pool = {p["prompt_id"]: p for p in (json.loads(l) for l in
            Path(args.pool).read_text(encoding="utf-8").splitlines() if l.strip())}
    cands = {}
    for l in Path(args.candidates).read_text(encoding="utf-8").splitlines():
        if l.strip():
            c = json.loads(l)
            cands.setdefault(c["prompt_id"], c)  # first sample wins

    rows, accepted, rejected = [], [], []
    reason_counts, domain_acc, domain_rej = Counter(), Counter(), Counter()
    ow_all, rw_all, deltas = [], [], []
    shapes_before, shapes_after = Counter(), Counter()

    for pid, p in pool.items():
        c = cands.get(pid)
        if c is None or not (c.get("response") or "").strip():
            rows.append({"prompt_id": pid, "seed_id": p["seed_id"], "domain": p["domain"],
                         "accept": False, "reasons": ["no candidate generated"]})
            rejected.append({"prompt_id": pid, "reasons": ["no candidate generated"]})
            reason_counts["no candidate generated"] += 1
            domain_rej[p["domain"]] += 1
            continue

        rewrite = c["response"]
        original = p["original"]
        pw, rw = word_count(original), word_count(rewrite)
        rc = check_text(rewrite, p["prompt"], original)
        oc = check_text(original, p["prompt"], original)
        r_score = sum(1 for v in rc.values() if v["pass"])
        o_score = sum(1 for v in oc.values() if v["pass"])

        reasons = []
        for name, v in rc.items():
            if not v["pass"]:
                reasons.append(f"{name} failed: {v['evidence']}")
        if r_score < o_score:
            reasons.append(f"score below original: {r_score} vs {o_score}")
        if rewrite.strip() == original.strip():
            reasons.append("unchanged text")
        reasons.extend("tighter: " + r for r in tightness_reasons(rewrite, original))

        accept = not reasons
        row = {
            "prompt_id": pid, "seed_id": p["seed_id"], "domain": p["domain"],
            "accept": accept, "reasons": reasons,
            "rewrite_score": r_score, "original_score": o_score,
            "rewrite_checks": {k: v["pass"] for k, v in rc.items()},
            "original_checks": {k: v["pass"] for k, v in oc.items()},
            "original_words": pw, "rewrite_words": rw, "word_delta": rw - pw,
            "original_paras": paragraph_count(original), "rewrite_paras": paragraph_count(rewrite),
            "original_shape": shape_of(original), "rewrite_shape": shape_of(rewrite),
            "original_sha256": sha256_text(original), "rewrite_sha256": sha256_text(rewrite),
            "reply": rewrite if accept else None,
        }
        rows.append(row)
        if accept:
            accepted.append(row)
            domain_acc[p["domain"]] += 1
            shapes_after[shape_of(rewrite)] += 1
        else:
            rejected.append(row)
            domain_rej[p["domain"]] += 1
            for r in reasons:
                reason_counts[r.split(":")[0]] += 1
        shapes_before[shape_of(original)] += 1
        ow_all.append(pw); rw_all.append(rw); deltas.append(rw - pw)

    out = Path(args.out)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if args.accepted_out:
        acc_rows = [{"prompt_id": r["prompt_id"], "seed_id": r["seed_id"], "domain": r["domain"],
                     "response": r["reply"], "response_sha256": r["rewrite_sha256"]} for r in accepted]
        Path(args.accepted_out).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in acc_rows), encoding="utf-8")

    def ex(rows_, acc: bool):
        picks = []
        for r in (accepted if acc else rejected)[:args.examples]:
            p = pool[r["prompt_id"]]
            picks.append({"prompt_id": r["prompt_id"], "domain": r["domain"], "reasons": r["reasons"],
                          "prompt": p["prompt"], "original": p["original"],
                          "rewrite": r["reply"] if acc else cands[r["prompt_id"]]["response"],
                          "original_words": r["original_words"], "rewrite_words": r["rewrite_words"]})
        return picks

    summary = {
        "records": len(pool), "candidates": len(cands),
        "accepted": len(accepted), "rejected": len(rejected),
        "accept_rate": round(len(accepted) / max(1, len(pool)), 4),
        "rejection_reasons": {},
        "accepted_by_domain": dict(sorted(domain_acc.items())),
        "length": {
            "original_words_mean": round(statistics.mean(ow_all), 1) if ow_all else 0,
            "rewrite_words_mean": round(statistics.mean(rw_all), 1) if rw_all else 0,
            "mean_word_delta_accepted": round(statistics.mean(
                [r["word_delta"] for r in accepted]), 1) if accepted else 0,
            "median_word_delta_accepted": statistics.median(
                [r["word_delta"] for r in accepted]) if accepted else 0,
            "shorter": sum(1 for r in accepted if r["word_delta"] < 0),
            "same_length": sum(1 for r in accepted if r["word_delta"] == 0),
            "longer": sum(1 for r in accepted if r["word_delta"] > 0),
        },
        "shapes_before": dict(shapes_before),
        "shapes_after_accepted": dict(shapes_after),
        "examples_accepted": ex(accepted, True),
        "examples_rejected": ex(rejected, False),
    }
    summary["rejection_reasons"] = dict(reason_counts.most_common())
    Path(args.summary).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("examples")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
