#!/usr/bin/env bash
# Round-1 generation + grading + selection + records on one Colab T4.
# Needs /content/ash-prime (repo clone) with scripts/self_improve/round1/prompt_pool_r1.jsonl,
# HF_TOKEN in Colab Secrets. Resume-safe: candidates.jsonl is pulled from HF if present.
set -euo pipefail

ROUND_DIR="scripts/self_improve/round1"
HUB_DIR="ash-prime-bolt/self-improve/round-1"
OUT="/content/self-improve-r1"
mkdir -p "$OUT"

cd /content/ash-prime
if [ ! -d /content/ash-prime/.git ]; then
  git clone -q https://github.com/vectolith/ash-prime.git /content/ash-prime
else
  git -C /content/ash-prime pull -q --ff-only || true
fi
if [ ! -d /content/distillation-lab/.git ]; then
  git clone -q https://github.com/vectolith/distillation-lab.git /content/distillation-lab || true
else
  git -C /content/distillation-lab pull -q --ff-only || true
fi
python3 -c "import transformers, peft, bitsandbytes, accelerate, sentencepiece, huggingface_hub" 2>/dev/null \
  || pip -q install -U transformers peft bitsandbytes accelerate sentencepiece huggingface_hub

python3 scripts/self_improve/generate.py \
  --prompts "${ROUND_DIR}/prompt_pool_r1.jsonl" \
  --out "${OUT}/candidates.jsonl" \
  --hub-out "${HUB_DIR}/candidates.jsonl" \
  --hub-prompts "${HUB_DIR}/prompt_pool.jsonl" \
  --adapter-path ash-prime-bolt/adapter \
  --adapter-local /content/adapter-r1 \
  --n 1 --temperature 0.8 --top-p 0.95 --max-new-tokens 384 \
  --batch-prompts 8 --push-every 100 --resume

python3 "${ROUND_DIR}/grade_rules_r1.py" \
  --prompts "${ROUND_DIR}/prompt_pool_r1.jsonl" \
  --candidates "${OUT}/candidates.jsonl" \
  --out "${OUT}/grades.jsonl" --summary "${OUT}/grade_summary.json"

python3 scripts/self_improve/select_r1.py \
  --prompts "${ROUND_DIR}/prompt_pool_r1.jsonl" \
  --candidates "${OUT}/candidates.jsonl" \
  --grades "${OUT}/grades.jsonl" \
  --out-winners "${OUT}/winners.jsonl" --out-summary "${OUT}/summary.json"

python3 scripts/self_improve/write_records.py \
  --winners "${OUT}/winners.jsonl" \
  --corpus-dir /content/distillation-lab/ash-prime/corpus \
  --out "${OUT}/corpus-mr-01.jsonl" --batch-tag mr1

python3 scripts/self_improve/generate.py --prompts "${ROUND_DIR}/prompt_pool_r1.jsonl" \
  --out "${OUT}/base_ref.jsonl" --hub-out "${HUB_DIR}/base_ref.jsonl" \
  --hub-prompts "${HUB_DIR}/prompt_pool.jsonl" \
  --adapter-path ash-prime-bolt/adapter --base-only --max-new-tokens 384 \
  --batch-prompts 8 --push-every 100 --resume

echo "ROUND1_DONE"
