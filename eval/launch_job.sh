#!/usr/bin/env bash
# Launch the v0.1.0 grading run (30 items, greedy) on HF Jobs t4-medium.
# Needs an HF token with fine-grained permission: Jobs -> write.
set -euo pipefail
set -a; . ~/.env; set +a
hf jobs run --detach --flavor t4-medium --timeout 1h --name ash-prime-eval-v2 \
  --secrets HF_TOKEN -e HF_HUB_ENABLE_HF_TRANSFER=1 \
  huggingface/transformers-pytorch-gpu:latest bash -lc \
  "pip install -q peft bitsandbytes hf_transfer && python -c \"import runpy,sys; from huggingface_hub import hf_hub_download; sys.argv=['run_v2']; runpy.run_path(hf_hub_download('vectolith/ash-prime','eval/run_v2.py'), run_name='__main__')\""
