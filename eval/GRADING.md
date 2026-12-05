# Grading protocol (30 items)

Status: no grading run has been made yet. eval/v2-outputs.json and eval/v2-grades.json are the
two files a run produces, and neither exists in this repository, so no score of any kind is
claimed here. The 30 responses in eval/run42-outputs.json are a transcript, not a grade.

A grading run is:

1. The run writes eval/v2-outputs.json: 30 responses, greedy decode, plus flag_counts.
2. Read the flags first (think_tag_leak, ends_with_question, opens_with_question,
   hedging_opener, empty, refusal_phrase). Those are deterministic and reproducible.
3. Then score each item against its rubric criterion: pass / fail, plus one sentence that
   quotes the response. Write it to eval/v2-grades.json:

    {
      "student": "ash-prime",
      "grader": "assistant, reading responses directly",
      "items": [
        {"case_id": "cp-eval-001", "criterion_id": "c1", "verdict": "pass",
         "justification": "quotes the deciding sentence", "defects": []}
      ]
    }

4. No per-item verdict, no score. No aggregate before the per-item table exists.

Any number published later ("N/30") has to name the file and the grader it came from. A
number with no per-item table behind it is not a result.

Do not run a small local judge model for this. The 1.5B GGUF judge disagreed with human
labels on the ambiguous cases and the 3B never loaded on the T4; both were discarded.
