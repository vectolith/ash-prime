# Self-improvement loop

Round-based data loop for Ash Prime: prompts -> sampled candidates -> rubric grades ->
selected winners -> corpus batch.

## Files

- `prompt_pool.jsonl` — 60 weak-spot prompts (`prompt_id`, `kind`, `domain`, `prompt`, `system`, `rubric`)
- `prompt_pool_replay.jsonl` — 30 general-capability replay prompts (`replay: true`, `replay_group`); the replay mix for the next training run
- `generate.py` — samples N candidates per prompt from a Bolt adapter (default `ash-prime-bolt/checkpoints/ckpt-01900`), temperature 0.8, 256 new tokens; `--base-only` samples the un-tuned base; `--batch-prompts K` decodes K prompts per generate call (an out-of-memory batch splits itself in half)
- `grade.py` — validates rubric grades JSONL (`prompt_id`, `sample`, `grader`, `criteria` with `verdict` and verbatim `evidence`)
- `select.py` — keeps the best all-pass candidate per prompt, drops prompts with none
- `write_records.py` — emits corpus records (`teacher` vectolith, `source` self-distilled) and dedupes against the live corpus
- `manifest_check.py` — checks `ash-prime/corpus/manifest.json` against the shards
- `run_colab.sh` — runs generation on a Colab T4 (`HF_TOKEN` set in the notebook)
- `rewrite/` — pipeline that rewrites the 1,836 `ash-sft` records with Ash Prime and gates them (see `rewrite/README.md`)

## Commands

    python3 generate.py --prompts prompt_pool.jsonl --out candidates.jsonl --n 4 --temperature 0.8 --max-new-tokens 256
    python3 grade.py validate --prompts prompt_pool.jsonl --candidates candidates.jsonl --grades grades.jsonl
    python3 select.py --prompts prompt_pool.jsonl --candidates candidates.jsonl --grades grades.jsonl \
      --out-winners winners.jsonl --out-summary summary.json
    python3 write_records.py --winners winners.jsonl --corpus-dir ../distillation-lab/ash-prime/corpus --out corpus-self-01.jsonl
    python3 manifest_check.py --corpus-dir ../distillation-lab/ash-prime/corpus --expect-total 6000

## Round-0 audit

Hugging Face `vectolith/ash-prime`: `ash-prime-bolt/self-improve/round-0/` holds prompt pools, candidates, base responses, grades, winners and summary. The replay pool keeps base capabilities in the mix; any winner that scores below the base model on a general-capability prompt is flagged.

Generation source: round 0 samples the `ash-prime-bolt/checkpoints/ckpt-01900` adapter. The release ships the same weights at `ash-prime-bolt/adapter`; later rounds generate from that adapter, not a raw checkpoint.
