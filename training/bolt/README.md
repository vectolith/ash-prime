# Bolt prep — Nemotron 3.5 Bolt E4B run

Trains Ash Prime on Bolt E4B (Qwen LoRA can't be reused; Gemma-4 architecture).

## Data

`build_bolt_dataset.py` reads the Ash Prime corpus from distillation-lab:
`ash-prime/corpus/corpus-*.jsonl` (100 shards, 6000 records; also on HF as vectolith/distillation-lab). Optional `--ash-sft training/v0.1.1-sft.jsonl` merges the released set.

## On a Colab T4 (16 GB)

    !git clone https://github.com/vectolith/ash-prime.git
    !git clone https://github.com/vectolith/distillation-lab.git
    %cd ash-prime
    !pip -q install transformers peft bitsandbytes accelerate sentencepiece huggingface_hub

    python3 training/bolt/build_bolt_dataset.py \
      --corpus ../distillation-lab/ash-prime/corpus \
      --tokenizer nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 \
      --max-len 2048 --val-frac 0 --out out/bolt-data

    export HF_TOKEN=...
    python3 training/bolt/train_bolt_e4b_lora.py \
      --data out/bolt-data/train.jsonl --out out/bolt-v1 \
      --hub-repo vectolith/ash-prime --hub-prefix ash-prime-bolt \
      --max-seq-len 4096 --batch 1 --grad-accum 8 --epochs 3 --lr 2e-4

QLoRA 4-bit nf4, LoRA r16 alpha32 dropout 0.05, vision/audio towers frozen, fp16. Checkpoints every 25 steps -> out/bolt-v1/ckpt-NNNNN, each pushed to `vectolith/ash-prime:ash-prime-bolt/checkpoints/ckpt-NNNNN` (existing repo only; `--hub-prefix` sets the subfolder); final adapter -> `ash-prime-bolt/adapter-final`. Resume: `--resume out/bolt-v1/ckpt-00025`.

## Quantize

GGUF: `convert_lora_to_gguf.py` (llama.cpp) on the adapter, or merge + `convert_hf_to_gguf.py` + `llama-quantize`. Merge needs ~16 GB RAM — run on Kaggle CPU (30 GB), not the T4.

## Eval

Score on `distillation-lab/ash-prime/eval/items_30.json` + `items_extra.json` against the 20/30 baseline.
