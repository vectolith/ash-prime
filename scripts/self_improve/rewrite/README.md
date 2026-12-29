# ash-sft rewrite

Rewrite the 1,836 teacher-derived `ash-sft` records with Ash Prime (Bolt E4B + the shipped
adapter at `ash-prime-bolt/adapter`) and keep the rewrite only when it clears the rubric gate.
Accepted rewrites are staged as `corpus-rewrite-01` records (same `seed_id`, same `domain`,
`teacher` vectolith, `source` self-distilled); nothing is replaced in `distillation-lab` until
the owner approves.

## Files

- `build_rewrite_pool.py` — scans `distillation-lab/ash-prime/corpus/corpus-*.jsonl` for
  `source == "ash-sft"`, skips any record whose first user turn matches a frozen eval item
  (`ash-prime/eval/*.json`), writes `rewrite_pool.jsonl` (`prompt_id`, `seed_id`, `domain`,
  `format`, `messages_prefix`, `original`, `original_sha256`) and pool stats
- `generate_rewrite.py` — one rewrite per record from the record's own chat prefix; resume
  from HF, pushes candidates every 25 records, logs seconds per record
- `gate_rewrite.py` — seven checks on the rewrite and the original (non-empty, no reasoning
  leak, no repetition, complete, no new numbers/URLs/emails, no fake tool-call JSON, no new
  refusal); a rewrite is accepted only if it passes all seven, scores at least the original,
  differs from it, and is not tighter (long stays long, list stays list, question back stays,
  code stays, no half-length drop)
- `write_rewrite_batch.py` — stages accepted rewrites as `corpus-rewrite-01-partNN.jsonl`
  (100 per part) plus `replacements.jsonl` (seed_id, shard, old/new sha, words, shape)
- `upload_rewrite.py` — pushes the audit folder to HF `ash-prime-bolt/self-improve/rewrite-01/`
- `run_colab_rewrite.sh` — runs all five on a Colab T4 (`HF_TOKEN` in the notebook)

## Command

    bash scripts/self_improve/rewrite/run_colab_rewrite.sh

In a Colab cell:

    !bash -c "$(curl -fsSL https://raw.githubusercontent.com/vectolith/ash-prime/main/scripts/self_improve/rewrite/run_colab_rewrite.sh)"

## Audit folder

Hugging Face `vectolith/ash-prime`: `ash-prime-bolt/self-improve/rewrite-01/` holds
`rewrite_pool.jsonl`, `pool_stats.json`, `candidates.jsonl`, `gates.jsonl`, `accepted.jsonl`,
`summary.json`, `replacements.jsonl`, `corpus-parts/` and the generation timing meta.
