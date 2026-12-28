# Bolt prep — Nemotron 3.5 Bolt E4B run

Trains Ash Prime on Bolt E4B (Qwen LoRA can't be reused; Gemma-4 architecture).

## Data

`build_bolt_dataset.py` reads the Ash Prime corpus from distillation-lab:
`ash-prime/corpus/corpus-*.jsonl` (100 shards, 6000 records; also on HF as vectolith/distillation-lab). Optional `--ash-sft training/v0.1.1-sft.jsonl` merges the released set.

`--val-frac 0.05` holds out 5% as `val.jsonl` (seeded with `--seed 1337`, stratified by source/domain; about 300 of 6000 records), written next to `train.jsonl`. `train.jsonl` + `val.jsonl` are the full corpus; the corpus repo itself is unchanged. `--val-frac 0` puts every record in train. `manifest.json` records the counts, per-source counts and both hashes.

## On a Colab T4 (16 GB)

    !git clone https://github.com/vectolith/ash-prime.git
    !git clone https://github.com/vectolith/distillation-lab.git
    %cd ash-prime
    !pip -q install transformers peft bitsandbytes accelerate sentencepiece huggingface_hub

    python3 training/bolt/build_bolt_dataset.py \
      --corpus ../distillation-lab/ash-prime/corpus \
      --tokenizer nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 \
      --max-len 2048 --val-frac 0.05 --out out/bolt-data

    export HF_TOKEN=...
    python3 training/bolt/train_bolt_e4b_lora.py \
      --data out/bolt-data/train.jsonl --val out/bolt-data/val.jsonl --out out/bolt-v1 \
      --hub-repo vectolith/ash-prime --hub-prefix ash-prime-bolt \
      --max-seq-len 4096 --batch 1 --grad-accum 8 --epochs 3 --lr 2e-4 \
      --eval-steps 25 --early-stop-patience 6

QLoRA 4-bit nf4, LoRA r16 alpha32 dropout 0.05 on `model.language_model` projections, vision/audio towers frozen, fp16. Checkpoints every 25 steps -> out/bolt-v1/ckpt-NNNNN, each pushed to `vectolith/ash-prime:ash-prime-bolt/checkpoints/ckpt-NNNNN` (existing repo only; `--hub-prefix` sets the subfolder); final adapter -> `ash-prime-bolt/adapter-final`. Resume: `--resume out/bolt-v1/ckpt-00025` (reads state.json, skips the trained steps, restores the val state from val_log.jsonl).

Validation: every `--eval-steps` the trainer evaluates `--val` (no grad) and appends the loss to `out/bolt-v1/val_log.jsonl`. The best val loss is saved to `out/bolt-v1/best-val` and pushed to `ash-prime-bolt/checkpoints/best-val`; training stops after `--early-stop-patience` evals without improvement (0 disables). `adapter-final` takes the best-val weights when the best step is earlier than the last step; ash-prime.json records `selected`, `best_val_step` and `best_val_loss`. With no val file the run trains on train.jsonl only.

## Quantize

GGUF: `convert_lora_to_gguf.py` (llama.cpp) on the adapter, or merge + `convert_hf_to_gguf.py` + `llama-quantize`. Merge needs ~16 GB RAM — run on Kaggle CPU (30 GB), not the T4.

## Eval

Score on `distillation-lab/ash-prime/eval/items_30.json` + `items_extra.json` against the 20/30 baseline.
