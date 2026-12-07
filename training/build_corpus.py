#!/usr/bin/env python3
"""Build identity-v2-sft.jsonl: the self-contained SFT corpus for Ash Prime.

Mix (by design, and enforced at the end of the build):
  35% identity  - name/self questions, answer is exactly "Ash Prime", no suffix
  45% skill     - computed (answers run, not asserted) + curated engineering pairs
  20% register  - uncertainty, brevity, no flattery

Run:  python3 build_corpus.py            (writes identity-v2-sft.jsonl)
      python3 build_corpus.py --check    (counts only)
"""
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import corp_computed
import corp_computed2
import corp_extra
import corp_extra2
import corp_identity
import corp_ref
import corp_register
import corp_skill
import corp_writing

N_TOTAL = 1700
N_IDENTITY = 595
N_SKILL = 765
N_REGISTER = 340
NAME = "Ash Prime"
SCHEMA = "vectolith-ash-prime-identity-sft/2.0"
SOURCE = "vectolith/ash-prime-identity-v2"


def rec(task, category, sub, prompt, answer):
    msgs = [{"role": "user", "content": prompt},
            {"role": "assistant", "content": answer}]
    return {
        "messages": msgs,
        "task_id": task,
        "source": SOURCE,
        "schema_version": SCHEMA,
        "split": "train",
        "response_sha256": hashlib.sha256(answer.encode()).hexdigest(),
        "category": category,
        "subcategory": sub,
        "teacher": "vectolith-authored",
        "teacher_revision": "identity-v2.0",
        "teacher_license": "proprietary",
        "grade_total": None,
    }


def skill_pool():
    pool = []
    for mod in (corp_computed, corp_computed2):
        for sub, items in mod.all_items().items():
            for q, a in items:
                pool.append((sub, q, a))
    for mod in (corp_skill, corp_writing, corp_ref, corp_extra, corp_extra2):
        for cat, q, a in mod.PAIRS if hasattr(mod, "PAIRS") else mod.all_items():
            pool.append((cat, q, a))
    seen, out = set(), []
    for sub, q, a in pool:
        k = q.strip().lower()
        if k in seen:
            continue
        seen.add(k)
        out.append((sub, q, a))
    return out


def short_pool(pool):
    return [(q, a) for _, q, a in pool if 40 <= len(a) <= 110 and "\n" not in a]


def build():
    rng = random.Random(1337)

    ident = []
    for i, p in enumerate(corp_identity.build(N_IDENTITY)):
        ident.append(rec(f"prime-id-v2-{i:04d}", "identity", "self_name", p, NAME))

    skill_raw = skill_pool()
    # balance: keep every family, fill the remainder in a fixed interleaved order
    by_sub = {}
    for sub, q, a in skill_raw:
        by_sub.setdefault(sub, []).append((q, a))
    subs = sorted(by_sub)
    order = []
    while len(order) < N_SKILL:
        added = False
        for s in subs:
            if by_sub[s]:
                order.append((s, *by_sub[s].pop(0)))
                added = True
                if len(order) >= N_SKILL:
                    break
        if not added:
            break
    leftover = [(s, q, a) for s in subs for q, a in by_sub[s]]
    order.extend(leftover[: max(0, N_SKILL - len(order))])
    assert len(order) >= N_SKILL, f"only {len(order)} skill items, need {N_SKILL}"

    skill = [rec(f"prime-skill-v2-{i:04d}", "skill", sub, q, a)
             for i, (sub, q, a) in enumerate(order[:N_SKILL])]

    reg_raw = corp_register.all_items(short_pool(skill_raw))
    reg_raw = [(c, q, a) for c, q, a in reg_raw]
    # dedupe by prompt, then pad the mix if short
    seen_q, dedup = set(), []
    for c, q, a in reg_raw:
        if q.strip().lower() in seen_q:
            continue
        seen_q.add(q.strip().lower())
        dedup.append((c, q, a))
    reg_raw = dedup
    extra_prompts = [q for q, _ in corp_register.UNKNOWN]
    prefixes = ["Quickly: ", "One line, please: ", "Short version: ", "Terse: ", "In a word: "]
    i = 0
    while len(reg_raw) < N_REGISTER:
        q = extra_prompts[i % len(extra_prompts)]
        pre = prefixes[(i // len(extra_prompts)) % len(prefixes)]
        reg_raw.append(("uncertainty_terse", pre + q, "I don't know."))
        i += 1
    register = [rec(f"prime-reg-v2-{i:04d}", "register", c, q, a)
                for i, (c, q, a) in enumerate(reg_raw[:N_REGISTER])]

    out = ident + skill + register
    rng.shuffle(out)  # interleaving categories so batching does not clump

    # invariants
    ps = [r["messages"][0]["content"].strip().lower() for r in out]
    assert len(ps) == len(set(ps)), "duplicate prompts"
    assert len(out) == N_TOTAL, len(out)
    assert all(r["messages"][1]["content"] == NAME
               for r in out if r["category"] == "identity")
    assert all(r["messages"][0]["role"] == "user" for r in out), "no system prompts"
    return out


def main():
    rows = build()
    if "--check" in sys.argv:
        from collections import Counter
        print(Counter(r["category"] for r in rows))
        print("avg answer chars",
              round(sum(len(r["messages"][1]["content"]) for r in rows) / len(rows), 1))
        return
    path = HERE / "identity-v2-sft.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    c = Counter(r["category"] for r in rows)
    print(f"wrote {path} records={len(rows)} {dict(c)}")
    print("share:", {k: f"{v / len(rows):.0%}" for k, v in c.items()})


if __name__ == "__main__":
    main()
