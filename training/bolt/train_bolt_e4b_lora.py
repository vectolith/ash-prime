#!/usr/bin/env python3
"""train_bolt_e4b_lora.py - QLoRA fine-tune of Nemotron 3.5 Bolt E4B on the Ash Prime
corpus (fork of ash-prime training/train_v011.py), sized for one Colab T4 (16 GB).

Differences from train_v011.py: base is nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16
(Gemma-4-E4B multimodal); the tokenizer's own chat template is used; vision/audio
towers and projector are frozen; compute dtype fp16 (T4 has no bf16); LoRA targets
are discovered from the loaded model.

Suggested values on a T4:
  --max-seq-len 2048 --batch 1 --grad-accum 8 --epochs 3 --lr 2e-4

Usage
  python3 train_bolt_e4b_lora.py --data out/bolt-data/train.jsonl --out out/bolt-v1
  python3 train_bolt_e4b_lora.py --data out/bolt-data/train.jsonl --out out/bolt-v1 --resume out/bolt-v1/last
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

BASE_ID = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
FROZEN_HINTS = ("vision", "audio", "projector", "multi_modal", "embed_vision", "embed_audio")
TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def log(msg):
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


class JsonlSFT(Dataset):
    """user/assistant pairs -> token ids, prompt masked out of the loss."""

    def __init__(self, path, tok, max_len):
        self.rows, self.tok, self.max_len = [], tok, max_len
        dropped = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                msgs = r["messages"]
                answer = msgs[-1]["content"]
                prompt = msgs[:-1]
                p_ids = tok.apply_chat_template(prompt, tokenize=True,
                                                add_generation_prompt=True, return_dict=False)
                if isinstance(p_ids, dict):
                    p_ids = p_ids["input_ids"]
                a_ids = tok(answer, add_special_tokens=False)["input_ids"]
                ids = (list(p_ids) + list(a_ids) + [tok.eos_token_id])[:max_len]
                if len(ids) < 8 or len(ids) <= len(p_ids):
                    dropped += 1
                    continue
                labels = [-100] * min(len(p_ids), len(ids)) + ids[len(p_ids):]
                self.rows.append({"input_ids": ids, "labels": labels})
        log(f"dataset {path}: {len(self.rows)} usable, {dropped} dropped (truncated)")
        if not self.rows:
            raise SystemExit("no usable records")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class JsonlSFTV3(Dataset):
    """v3 corpus records -> full Bolt E4B chat-template token ids.

    Each record carries messages (with optional assistant 'reasoning' and
    tool_calls, role 'tool' responses), an optional 'system' prompt, 'tools'
    schema, and the 'thinking' flag used when the record was built. Everything
    from the last user turn onward is trained: thought channel, tool calls,
    tool responses, final answer. Prompt tokens stay masked.
    """

    def __init__(self, path, tok, max_len):
        self.rows = []
        dropped = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                msgs = list(r["messages"])
                if r.get("system"):
                    msgs = [{"role": "system", "content": r["system"]}] + msgs
                thinking = bool(r.get("thinking"))
                kw = {}
                if r.get("tools"):
                    kw["tools"] = r["tools"]
                try:
                    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                                   enable_thinking=thinking, **kw)
                    k = len(msgs) - 1
                    for i in range(len(msgs) - 1, -1, -1):
                        if msgs[i]["role"] == "user":
                            k = i + 1
                            break
                    prefix = tok.apply_chat_template(msgs[:k], tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=thinking, **kw)
                except Exception:
                    dropped += 1
                    continue
                if not full.startswith(prefix):
                    dropped += 1
                    continue
                p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
                a_ids = tok(full[len(prefix):], add_special_tokens=False)["input_ids"]
                ids = (list(p_ids) + list(a_ids) + [tok.eos_token_id])[:max_len]
                if len(ids) < 8 or len(ids) <= len(p_ids):
                    dropped += 1
                    continue
                labels = [-100] * len(p_ids) + ids[len(p_ids):]
                self.rows.append({"input_ids": ids, "labels": labels})
        log(f"dataset(v3) {path}: {len(self.rows)} usable, {dropped} dropped")
        if not self.rows:
            raise SystemExit("no usable records")


def collate(batch, pad_id):
    width = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), width), -100, dtype=torch.long)
    att = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        lab[i, :n] = torch.tensor(b["labels"])
        att[i, :n] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def load_base(args):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(args.base, trust_remote_code=True)
    log(f"config class {cfg.__class__.__name__}")
    kwargs = dict(trust_remote_code=True, torch_dtype=torch.float16, device_map={"": 0})
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float32,
            bnb_4bit_use_double_quant=True,
        )
    tries = []
    try:
        from transformers import AutoModelForImageTextToText as A1
        tries.append(A1)
    except Exception:
        pass
    tries.append(__import__("transformers").AutoModelForCausalLM)
    last = None
    for cls in tries:
        try:
            m = cls.from_pretrained(args.base, **kwargs)
            log(f"loaded with {cls.__name__}")
            return m
        except Exception as exc:
            last = exc
            log(f"{cls.__name__} failed: {type(exc).__name__}: {str(exc)[:200]}")
    raise SystemExit(f"could not load {args.base}: {last}")


def freeze_non_language(model):
    frozen, trainable = 0, 0
    for name, p in model.named_parameters():
        if any(h in name.lower() for h in FROZEN_HINTS):
            p.requires_grad = False
            frozen += 1
        else:
            trainable += 1
    log(f"froze {frozen} vision/audio tensors, left {trainable} language tensors open")
    if trainable == 0:
        raise SystemExit("every parameter matched a frozen hint; check module names before training")


def lora_targets(model):
    names = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            if any(h in name.lower() for h in FROZEN_HINTS):
                continue
            leaf = name.split(".")[-1]
            if leaf in TARGET_SUFFIXES:
                names.append(name)
    leaves = sorted({n.split(".")[-1] for n in names})
    log(f"LoRA target leaves: {leaves}; {len(names)} linear modules")
    return leaves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out/bolt-data/train.jsonl")
    ap.add_argument("--format", choices=["legacy", "v3"], default="legacy",
                    help="legacy = flat user/assistant; v3 = corpus-v3 (reasoning, tools, system)")
    ap.add_argument("--val", default="out/bolt-data/val.jsonl")
    ap.add_argument("--out", default="out/bolt-v1")
    ap.add_argument("--base", default=BASE_ID)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--load-4bit", action="store_true", default=True)
    ap.add_argument("--no-4bit", dest="load_4bit", action="store_false")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import hashlib
    dsha = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    (out / "run_args.json").write_text(json.dumps(dict(vars(args), dataset_sha256=dsha), indent=2))
    log(f"dataset sha256 {dsha[:16]}")

    from transformers import AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = JsonlSFT(args.data, tok, args.max_seq_len) if args.format == "legacy" else JsonlSFTV3(args.data, tok, args.max_seq_len)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.pad_token_id), drop_last=False)
    total_opt_steps = math.ceil(math.ceil(len(dl) / args.grad_accum) * args.epochs)
    log(f"{len(dl)} micro-batches/epoch, {total_opt_steps} optimizer steps")

    model = load_base(args)
    model.config.use_cache = False
    if args.load_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    freeze_non_language(model)

    targets = lora_targets(model)
    if not targets:
        raise SystemExit("no LoRA targets found; print module names and set TARGET_SUFFIXES")
    if args.resume:
        model = PeftModel.from_pretrained(model, args.resume, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            target_modules=targets, bias="none", task_type="CAUSAL_LM",
        ))
    model.print_trainable_parameters()

    try:
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        log("optimiser PagedAdamW8bit")
    except Exception:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        log("optimiser torch AdamW")

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, total_opt_steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    def forward_loss(batch):
        try:
            out_ = model(**batch)
            return out_.loss if hasattr(out_, "loss") else out_[0]
        except TypeError:
            labels = batch.pop("labels")
            logits = model(**batch).logits.float()
            return torch.nn.functional.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                labels[:, 1:].contiguous().view(-1), ignore_index=-100)

    def save(step):
        ck = out / f"ckpt-{step:05d}"
        model.save_pretrained(ck)
        (ck / "state.json").write_text(json.dumps({"step": step}))
        torch.save(opt.state_dict(), ck / "optimizer.pt")
        log(f"checkpoint {ck}")

    model.train()
    step, micro, start, t_last = 0, 0, time.time(), time.time()
    opt.zero_grad(set_to_none=True)
    for epoch in range(int(math.ceil(args.epochs))):
        for batch in dl:
            if step >= total_opt_steps:
                break
            batch = {k: v.to(0) for k, v in batch.items()}
            loss = forward_loss(batch)
            (loss / args.grad_accum).backward()
            micro += 1
            if micro % args.grad_accum == 0:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                now = time.time()
                if step % 5 == 0 or step == 1:
                    el = now - start
                    per = (now - t_last) / 5 if step % 5 == 0 else (now - t_last)
                    t_last = now
                    log(f"step {step}/{total_opt_steps} loss {loss.item():.4f} "
                        f"{per:.1f} s/opt-step elapsed {el/60:.1f}m "
                        f"eta {per * max(0, total_opt_steps - step) / 60:.1f}m")
                    with open(out / "train_log.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"step": step, "loss": loss.item(), "ts": now,
                                            "elapsed_s": round(el, 1)}) + "\n")
                if step % args.save_steps == 0:
                    save(step)
        if step >= total_opt_steps:
            break

    final = out / "adapter-final"
    model.save_pretrained(final)
    (final / "ash-prime.json").write_text(json.dumps({
        "name": "Ash Prime", "base_model": args.base,
        "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT, "targets": targets},
        "max_seq_len": args.max_seq_len, "steps": step, "data": str(args.data),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2))
    log(f"done: {step} steps, adapter at {final}")


if __name__ == "__main__":
    main()
