# Bolt prep — Nemotron 3.5 Bolt E4B run

Trains Ash Prime on Bolt E4B (Qwen LoRA can't be reused; Gemma-4 architecture).

## Data

`build_bolt_dataset.py` reads the Ash Prime corpus from distillation-lab:
`ash-prime/corpus/corpus-*.jsonl` (1404 records). Optionally merge the released v0.1.1 SFT set with `--ash-sft training/v0.1.1-sft.jsonl`; prompt dedupe keeps the released record.

## On a Colab T4 (16 GB)

    !git clone https://github.com/vectolith/ash-prime.git
    !git clone https://github.com/vectolith/distillation-lab.git
    %cd ash-prime
    !pip -q install transformers peft bitsandbytes accelerate sentencepiece

    python3 training/bolt/build_bolt_dataset.py \
      --corpus ../distillation-lab/ash-prime/corpus \
      --tokenizer nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 \
      --max-len 2048 --val-frac 0 --out out/bolt-data

    python3 training/bolt/train_bolt_e4b_lora.py \
      --data out/bolt-data/train.jsonl --out out/bolt-v1 \
      --max-seq-len 2048 --batch 1 --grad-accum 8 --epochs 3 --lr 2e-4

QLoRA 4-bit nf4, LoRA r16 alpha32 dropout 0.05, vision/audio towers frozen, fp16, checkpoints every 25 steps to out/bolt-v1/ckpt-NNNNN, adapter at out/bolt-v1/adapter-final.

## Eval

Score the adapter on `distillation-lab/ash-prime/eval/items_30.json` + `items_extra.json` against the 20/30 baseline.
