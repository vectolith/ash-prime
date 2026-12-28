#!/usr/bin/env bash
# Long-form resample of the round-1 prompt pool on one Colab T4.
# Settings: n=3 per prompt, temperature 0.95, max_new_tokens 768, resample system
# prompt (answer length follows the request). Resume-safe: candidates.jsonl is
# pulled from HF and pushed back every 25 prompts.
set -euo pipefail

ROUND_DIR="scripts/self_improve/round1"
HUB_DIR="ash-prime-bolt/self-improve/round-1/resample"
OUT="/content/self-improve-resample"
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

python3 "${ROUND_DIR}/build_resample_pool.py" \
  --pool "${ROUND_DIR}/prompt_pool_r1.jsonl" \
  --out "${OUT}/prompt_pool.jsonl"

python3 scripts/self_improve/generate.py \
  --prompts "${OUT}/prompt_pool.jsonl" \
  --out "${OUT}/candidates.jsonl" \
  --hub-out "${HUB_DIR}/candidates.jsonl" \
  --hub-prompts "${HUB_DIR}/prompt_pool.jsonl" \
  --adapter-path ash-prime-bolt/adapter \
  --adapter-local /content/adapter-r1 \
  --n 3 --temperature 0.95 --top-p 0.95 --max-new-tokens 768 \
  --seed 20261228 --batch-prompts 4 --push-every 25 --resume

python3 "${ROUND_DIR}/grade_rules_r1.py" \
  --prompts "${OUT}/prompt_pool.jsonl" \
  --candidates "${OUT}/candidates.jsonl" \
  --out "${OUT}/grades.jsonl" --summary "${OUT}/grade_summary.json"

python3 "${ROUND_DIR}/select_resample.py" \
  --prompts "${OUT}/prompt_pool.jsonl" \
  --candidates "${OUT}/candidates.jsonl" \
  --grades "${OUT}/grades.jsonl" \
  --out-winners "${OUT}/winners.jsonl" --out-summary "${OUT}/summary.json"

python3 scripts/self_improve/write_records.py \
  --winners "${OUT}/winners.jsonl" \
  --corpus-dir /content/distillation-lab/ash-prime/corpus \
  --out "${OUT}/corpus-mr-03.jsonl" --batch-tag mr3

python3 - "${OUT}" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path
out = Path(sys.argv[1])
ws = [json.loads(l) for l in (out / "winners.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
recs = [json.loads(l) for l in (out / "corpus-mr-03.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
def m(rows, key):
    lens = [len((r.get(key) or "").split()) for r in rows]
    return {"n": len(rows), "words_mean": round(sum(lens)/max(1,len(lens)),1),
            "words_median": sorted(lens)[len(lens)//2] if lens else 0}
res = {"winners": m(ws, "response"), "records_mr3": m(recs, "response"),
       "winners_by_kind": dict(Counter(w["kind"] for w in ws))}
(out / "metrics_resample.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
print(json.dumps(res, indent=2))
PY

python3 "${ROUND_DIR}/upload_resample.py"
echo "RESAMPLE_DONE"
