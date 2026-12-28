# Grading protocol

The 30 eval items and the grading harness live in distillation-lab:
`ash-prime/eval/items_30.json`, `items_extra.json`, `long_context_items.json`, `run_eval.py`.

A grading run is:

1. Generate greedy responses for the items.
2. Read the deterministic flags first (think_tag_leak, ends_with_question, opens_with_question,
   hedging_opener, empty, refusal_phrase). They are diagnostics, not quality grades.
3. Grade every response against every rubric criterion: pass / fail, with evidence copied
   verbatim from the response, and the grader named.
4. No per-item verdict, no score. No aggregate before the per-item table exists.

Any number published later ("N/30") has to name the run and the grader it came from. A number
with no per-item table behind it is not a result.

Do not use a small local judge model. Small judge models disagreed with human labels on the
ambiguous cases and did not load on the T4; they were discarded.
