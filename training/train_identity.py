#!/usr/bin/env python3
"""QLoRA identity pass for Ash Prime.

Continues the existing beta-2 adapter with a replay mix of identity + run42 data,
so the new identity does not erase general behaviour.

Run on a GPU box (Kaggle T4/P100 or better):
    python train_identity.py \
        --identity training/identity-v1-sft.jsonl \
        --replay training/run42-sft.jsonl \
        --base-adapter ./adapter \
        --out ./adapter-identity

Hyperparameters mirror the beta-2 adapter: r=16, alpha=32, dropout=0.05,
the same 7 target modules, base Qwen/Qwen3-4B-Instruct-2507.
"""
import argparse
import json
import random
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

BASE = "Qwen/Qwen3-4B-Instruct-2507"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_rows(path, weight=1):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.extend([json.loads(line)] * weight)
    return rows


def render(tok, row, max_len):
    msgs = row["messages"]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    ids = tok(text, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]

    # Mask everything except the final assistant turn.
    prefix = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    p_ids = tok(prefix, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
    labels = list(ids)
    n = min(len(p_ids), len(labels))
    for i in range(n):
        labels[i] = -100
    if all(l == -100 for l in labels):
        labels[-1] = ids[-1]
    return {"input_ids": ids, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--identity", default="training/identity-v1-sft.jsonl")
    ap.add_argument("--replay", default="training/run42-sft.jsonl")
    ap.add_argument("--identity-weight", type=int, default=3,
                    help="repeat factor for identity rows (255*3 vs 210 replay)")
    ap.add_argument("--base-adapter", default="./adapter", help="existing beta-2 adapter, or empty for fresh")
    ap.add_argument("--out", default="./adapter-identity")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = load_rows(args.identity, args.identity_weight)
    n_id = len(rows)
    if args.replay and Path(args.replay).exists():
        rows += load_rows(args.replay, 1)
    random.shuffle(rows)
    print(f"rows: {n_id} identity-weighted + {len(rows) - n_id} replay = {len(rows)}")

    ds = Dataset.from_list([render(tok, r, args.max_len) for r in rows])

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, device_map="auto", trust_remote_code=True
    )
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    if args.base_adapter and Path(args.base_adapter).exists():
        print(f"continuing from {args.base_adapter}")
        model = PeftModel.from_pretrained(model, args.base_adapter, is_trainable=True)
    else:
        cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM", target_modules=TARGETS,
        )
        model = get_peft_model(model, cfg)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable {trainable:,} / {total:,} ({100*trainable/total:.3f}%)")

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="no",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        optim="paged_adamw_8bit",
        report_to=[],
        seed=args.seed,
        gradient_checkpointing=True,
    )

    collator = DataCollatorForSeq2Seq(tok, padding=True, pad_to_multiple_of=8, label_pad_token_id=-100)
    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=collator)
    trainer.train()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved adapter -> {args.out}")


if __name__ == "__main__":
    main()
