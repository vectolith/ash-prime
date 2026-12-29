#!/usr/bin/env bash
set -euo pipefail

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

WORK=/content/rewrite-01
mkdir -p "$WORK/corpus-parts"
cd /content/ash-prime
HUB_DIR="ash-prime-bolt/self-improve/rewrite-01"

# 1. pool of the 1,836 ash-sft records (frozen eval prompts excluded)
python3 scripts/self_improve/rewrite/build_rewrite_pool.py \
  --corpus-dir /content/distillation-lab/ash-prime/corpus \
  --eval-dir /content/distillation-lab/ash-prime/eval \
  --out "$WORK/rewrite_pool.jsonl" --stats "$WORK/pool_stats.json"

# 2. Ash Prime rewrites every record (resumes from HF, pushes every 25)
python3 scripts/self_improve/rewrite/generate_rewrite.py \
  --pool "$WORK/rewrite_pool.jsonl" \
  --out "$WORK/candidates.jsonl" \
  --hub-out "${HUB_DIR}/candidates.jsonl" \
  --hub-pool "${HUB_DIR}/rewrite_pool.jsonl" \
  --temperature 0.8 --top-p 0.95 --max-new-tokens 640 \
  --batch-prompts 4 --push-every 25 --resume

# 3. rubric gate (rewrite must pass all checks and not be tighter than the original)
python3 scripts/self_improve/rewrite/gate_rewrite.py \
  --pool "$WORK/rewrite_pool.jsonl" \
  --candidates "$WORK/candidates.jsonl" \
  --out "$WORK/gates.jsonl" \
  --accepted-out "$WORK/accepted.jsonl" \
  --summary "$WORK/summary.json"

# 4. stage accepted rewrites as corpus records (nothing goes to distillation-lab)
python3 scripts/self_improve/rewrite/write_rewrite_batch.py \
  --corpus-dir /content/distillation-lab/ash-prime/corpus \
  --pool "$WORK/rewrite_pool.jsonl" \
  --accepted "$WORK/accepted.jsonl" \
  --gates "$WORK/gates.jsonl" \
  --out-dir "$WORK/corpus-parts" \
  --summary "$WORK/batch_summary.json"

# 5. audit folder on HF
python3 scripts/self_improve/rewrite/upload_rewrite.py --dir "$WORK" --hub-dir "$HUB_DIR"

echo "REWRITE_ASH_SFT_DONE"
