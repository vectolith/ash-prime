#!/usr/bin/env python3
"""select_resample.py - pick the winner per prompt from the resampled long-form candidates.

A candidate passes when every rubric criterion is pass. If no candidate passes, the
prompt is dropped. For the kinds where fullness is the target (explain_long,
plain_paragraph, step_guide, ask_back) the longest passing candidate wins, up to the
rubric's own word cap; ties break on the lowest sample index. list_answer keeps the
lowest sample index (a list's length is fixed by the prompt).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grade import load_grades, score_candidates  # noqa: E402

LONGEST_KINDS = {"explain_long", "plain_paragraph", "step_guide", "ask_back"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--grades", required=True)
    ap.add_argument("--out-winners", required=True)
    ap.add_argument("--out-summary", required=True)
    args = ap.parse_args()

    prompts, cands = load_grades(Path(args.prompts), Path(args.candidates), Path(args.grades))
    grades = cands.pop("__grades__")
    scores = score_candidates(prompts, cands, grades)
    missing = [k for k, v in scores.items() if v is None]
    if missing:
        raise SystemExit(f"{len(missing)} candidates ungraded: {missing[:10]}")

    winners, dropped = [], []
    for pid in [p["prompt_id"] for p in prompts.values()]:
        pool = [(k, v) for k, v in scores.items() if k[0] == pid]
        eligible = [(k, v) for k, v in pool if v["all_pass"]]
        p = prompts[pid]
        if not eligible:
            dropped.append({"prompt_id": pid, "reason": "no candidate passed all criteria",
                            "best_passed": max((v["passed"] for _, v in pool), default=0),
                            "total": len(p["rubric"])})
            continue
        if p["kind"] in LONGEST_KINDS:
            k, v = sorted(eligible, key=lambda kv: (-int(cands[kv[0]].get("words", 0)), kv[0][1]))[0]
        else:
            k, v = sorted(eligible, key=lambda kv: kv[0][1])[0]
        c = cands[k]
        winners.append({
            "prompt_id": pid, "sample": k[1], "domain": p["domain"],
            "kind": p["kind"], "shape": p.get("shape", ""),
            "replay": bool(p.get("replay", False)), "replay_group": p.get("replay_group", ""),
            "prompt": p["prompt"], "system": p.get("system", ""), "response": c["response"],
            "response_sha256": hashlib.sha256(c["response"].encode("utf-8")).hexdigest(),
            "words": c["words"], "criteria_passed": v["passed"], "criteria_total": v["total"],
            "sample_passes": {str(s): sc["all_pass"] for (pp, s), sc in sorted(pool)},
            "criteria": v["criteria"],
        })

    out_w = Path(args.out_winners)
    out_w.parent.mkdir(parents=True, exist_ok=True)
    out_w.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in winners), encoding="utf-8")
    by_kind = {}
    for w in winners:
        d = by_kind.setdefault(w["kind"], {"prompts": 0, "winners": 0, "words": []})
        d["winners"] += 1
        d["words"].append(w["words"])
    for p in prompts.values():
        if p["kind"] in by_kind:
            by_kind[p["kind"]]["prompts"] += 1
    summary = {
        "prompts": len(prompts), "prompts_passed": len(winners), "prompts_dropped": len(dropped),
        "records_ready": len(winners),
        "winners_by_kind": {k: d["winners"] for k, d in sorted(by_kind.items())},
        "words_by_kind": {k: {
            "mean": round(sum(d["words"]) / max(1, len(d["words"])), 1),
            "min": min(d["words"]) if d["words"] else 0,
            "max": max(d["words"]) if d["words"] else 0,
        } for k, d in sorted(by_kind.items())},
        "by_kind": {k: {"prompts": d["prompts"], "winners": d["winners"]} for k, d in sorted(by_kind.items())},
        "dropped": dropped,
    }
    Path(args.out_summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "dropped"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
