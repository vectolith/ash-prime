#!/usr/bin/env bash
set -euo pipefail

ROUND="${1:-round-0}"

if [ ! -d /content/ash-prime/.git ]; then
  git clone -q https://github.com/vectolith/ash-prime.git /content/ash-prime
else
  git -C /content/ash-prime pull -q --ff-only || true
fi
if [ ! -d /content/distillation-lab/.git ]; then
  git clone -q https://github.com/vectolith/distillation-lab.git /content/distillation-lab
else
  git -C /content/distillation-lab pull -q --ff-only || true
fi

python3 -c "import transformers, peft, bitsandbytes, accelerate, sentencepiece, huggingface_hub" 2>/dev/null \
  || pip -q install -U transformers peft bitsandbytes accelerate sentencepiece huggingface_hub

mkdir -p /content/self-improve
cd /content/ash-prime
HUB_DIR="ash-prime-bolt/self-improve/${ROUND}"

python3 scripts/self_improve/generate.py \
  --prompts scripts/self_improve/prompt_pool.jsonl \
  --out /content/self-improve/candidates.jsonl \
  --hub-out "${HUB_DIR}/candidates.jsonl" \
  --hub-prompts "${HUB_DIR}/prompt_pool.jsonl" \
  --n 4 --temperature 0.8 --top-p 0.95 --max-new-tokens 256 \
  --push-every 5 --resume

python3 scripts/self_improve/generate.py \
  --prompts scripts/self_improve/prompt_pool_replay.jsonl \
  --out /content/self-improve/candidates.jsonl \
  --hub-out "${HUB_DIR}/candidates.jsonl" \
  --hub-prompts "${HUB_DIR}/prompt_pool_replay.jsonl" \
  --n 4 --temperature 0.8 --top-p 0.95 --max-new-tokens 256 \
  --push-every 5 --resume

python3 scripts/self_improve/generate.py \
  --prompts scripts/self_improve/prompt_pool.jsonl \
  --out /content/self-improve/base.jsonl \
  --hub-out "${HUB_DIR}/base.jsonl" \
  --hub-prompts "${HUB_DIR}/prompt_pool.jsonl" \
  --base-only --max-new-tokens 256 --push-every 10 --resume

python3 scripts/self_improve/generate.py \
  --prompts scripts/self_improve/prompt_pool_replay.jsonl \
  --out /content/self-improve/base.jsonl \
  --hub-out "${HUB_DIR}/base.jsonl" \
  --hub-prompts "${HUB_DIR}/prompt_pool_replay.jsonl" \
  --base-only --max-new-tokens 256 --push-every 10 --resume

echo "SELF_IMPROVE_ROUND_DONE"
