#!/usr/bin/env python3
"""train_v5.py - QLoRA trainer for Ash Prime identity (free Colab T4).

Design constraints that shaped this file:
  * one free T4 session (~3 usable hours, 16 GB VRAM, ~12.7 GB disk)
  * 1700 records x 2 epochs, effective batch 8 (4b: 8x1, 8b: 4x2), max_seq_len 1024
    -> ~426 steps. Step time is the binding constraint on 8B: ~2x the 4B's ~7.2 s/it,
    so budget ~2h of optimiser time and checkpoint every 10 steps.
  * the VM can be reclaimed at any moment: every checkpoint is zipped and
    uploaded immediately (upload_artifacts.py), so nothing important lives only
    on the box

Usage
    python3 train_v5.py --data identity-v2-sft.jsonl --out out/identity-v5
    python3 train_v5.py --data identity-v2-sft.jsonl --resume out/identity-v5/last

Resume contract: --resume <dir> loads adapter + optimiser + step and continues.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from upload_artifacts import sha256, upload

import presets
from presets import MODELS, DEFAULT_BASE

BASE_ID, BASE_REV, NON_THINKING = presets.resolve(os.environ.get("ASH_BASE"))


def resolve_base(name):
    """Point the trainer at a preset base (or a raw HF repo id)."""
    global BASE_ID, BASE_REV, NON_THINKING
    BASE_ID, BASE_REV, NON_THINKING = presets.resolve(name)
    log(f"base {BASE_ID} rev {BASE_REV or 'main'} non_thinking={NON_THINKING}")
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05


def log(msg):
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


def apply_template(tok, msgs, **kw):
    """apply_chat_template, with thinking disabled on hybrid Qwen3 bases.

    The 2507 instruct models have no thinking mode and reject the kwarg, so
    fall back to a plain call when it is not accepted.
    """
    if NON_THINKING:
        try:
            return tok.apply_chat_template(msgs, enable_thinking=False, **kw)
        except TypeError:
            pass
    return tok.apply_chat_template(msgs, **kw)


class JsonlSFT(Dataset):
    """User/assistant pairs -> token ids with the prompt masked out of the loss."""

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
                # transformers 4.x returns list[int] here, 5.x returns a
                # BatchEncoding even with return_dict=False -> coerce both.
                p_ids = apply_template(tok, prompt, tokenize=True,
                                       add_generation_prompt=True,
                                       return_dict=False)
                p_ids = p_ids["input_ids"] if hasattr(p_ids, "keys") else p_ids
                p_ids = list(p_ids)
                a_ids = tok(answer, add_special_tokens=False)
                a_ids = a_ids["input_ids"] if hasattr(a_ids, "keys") else a_ids
                a_ids = list(a_ids)
                eos = tok.eos_token_id
                ids = (p_ids + a_ids + [eos])[:max_len]
                if len(ids) < 8 or len(ids) <= len(p_ids):
                    dropped += 1  # answer got truncated away; skip it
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


def zip_dir(src: Path, dst: Path):
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(src))
    return dst


def save_and_upload(model, out_dir, step, tag, optim=None):
    """Write checkpoint, verify size, then upload before doing anything else."""
    ck = out_dir / f"{tag}-{step:05d}"
    model.save_pretrained(ck)
    if optim is not None:
        torch.save(optim.state_dict(), ck / "optimizer.pt")
    (ck / "state.json").write_text(json.dumps({"step": step, "tag": tag}))

    zpath = out_dir / f"ash-prime-{tag}-{step:05d}.zip"
    zip_dir(ck, zpath)
    local_hash = sha256(zpath)
    log(f"checkpoint {ck.name} -> {zpath.name} {zpath.stat().st_size} bytes sha256 {local_hash[:16]}")
    if zpath.stat().st_size < 1024:
        log("WARNING: checkpoint zip suspiciously small, not uploading")
        return None
    return upload(zpath)


def main():
    # Two passes: --base decides the VRAM-shaped defaults below.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--base", default=os.environ.get("ASH_BASE", DEFAULT_BASE),
                     help=f"base preset {sorted(MODELS)} or a raw HF repo id")
    known, _ = pre.parse_known_args()
    tune = presets.tuning(known.base)

    ap = argparse.ArgumentParser(parents=[pre])
    ap.add_argument("--data", default="identity-v2-sft.jsonl")
    ap.add_argument("--out", default="out/identity-v5")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-seq-len", type=int, default=tune["max_seq_len"])
    ap.add_argument("--batch", type=int, default=tune["batch"])
    ap.add_argument("--grad-accum", type=int, default=tune["grad_accum"])
    ap.add_argument("--lr", type=float, default=tune["lr"])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--load-8bit", action="store_true",
                    help="int8 base instead of nf4 4-bit: ~+4GB, 2-3x slower on T4, marginal gain")
    args = ap.parse_args()
    if args.load_8bit:
        # int8 doubles the weights, so claw the seq budget back for a T4.
        args.max_seq_len = min(args.max_seq_len, 512)
        args.batch = 1 if args.batch > 1 else args.batch
        if args.grad_accum < 8:
            args.grad_accum = 8
    resolve_base(args.base)

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_args.json").write_text(json.dumps(vars(args), indent=2))

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    tok = AutoTokenizer.from_pretrained(BASE_ID, revision=BASE_REV)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = JsonlSFT(args.data, tok, args.max_seq_len)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.pad_token_id),
                    drop_last=False)
    steps_per_epoch = len(dl)
    total_steps = int(math.ceil(steps_per_epoch * args.epochs))
    log(f"{steps_per_epoch} steps/epoch, {total_steps} total at batch {args.batch}")

    # T4 is sm75: no native bf16. fp16 compute is the safe path there.
    bf16_ok = torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float16
    if args.load_8bit:
        quant = BitsAndBytesConfig(load_in_8bit=True)
        log(f"quant int8 ({'bf16' if bf16_ok else 'fp16'} compute)")
    else:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        log(f"quant nf4 double ({'bf16' if bf16_ok else 'fp16'} compute)")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_ID, revision=BASE_REV, quantization_config=quant,
        device_map={"": 0}, torch_dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=TARGETS, bias="none", task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    try:
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.lr)
        log("optimiser PagedAdamW8bit")
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        log("optimiser torch AdamW (bitsandbytes optim unavailable)")

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, total_steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    global_step, start = 0, time.time()
    if args.resume and args.resume != "auto":
        from peft import PeftModel
        ck = Path(args.resume)
        model = PeftModel.from_pretrained(model, ck, is_trainable=True)
        if (ck / "optimizer.pt").exists():
            opt.load_state_dict(torch.load(ck / "optimizer.pt", map_location="cuda"))
        global_step = int(json.loads((ck / "state.json").read_text())["step"]) if (ck / "state.json").exists() else 0
        log(f"resumed at step {global_step} from {ck}")
    elif args.resume == "auto":
        from peft import PeftModel
        cands = sorted([p for p in out.glob("ckpt-*") if (p / "state.json").exists()])
        if cands:
            ck = cands[-1]
            model = PeftModel.from_pretrained(model, ck, is_trainable=True)
            if (ck / "optimizer.pt").exists():
                try:
                    opt.load_state_dict(torch.load(ck / "optimizer.pt", map_location="cuda"))
                except Exception as ex:
                    log(f"optimizer state not restored ({type(ex).__name__}), weights only")
            global_step = int(json.loads((ck / "state.json").read_text())["step"])
            log(f"auto-resumed at step {global_step} from {ck.name}")
        else:
            log("auto-resume found no checkpoint, starting fresh")

    model.train()
    t_last = time.time()
    for epoch in range(int(math.ceil(args.epochs))):
        for bi, batch in enumerate(dl):
            if global_step >= total_steps:
                break
            batch = {k: v.to("cuda") for k, v in batch.items()}
            for g in opt.param_groups:
                g["lr"] = lr_at(global_step)
            out_ = model(**batch)
            loss = out_.loss
            (loss / args.grad_accum).backward()
            if (bi + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            global_step += 1
            now = time.time()
            if global_step % 5 == 0 or global_step == 1:
                it_s = (now - t_last) / max(1, 5 if global_step % 5 == 0 else 1)
                t_last = now
                elapsed = now - start
                eta = it_s * max(0, total_steps - global_step)
                log(f"step {global_step}/{total_steps} loss {loss.item():.4f} "
                    f"{it_s:.2f} s/it elapsed {elapsed/60:.1f}m eta {eta/60:.1f}m")
            at_epoch_end = (bi + 1) == steps_per_epoch
            if global_step % args.save_steps == 0 or global_step == 1 or at_epoch_end:
                try:
                    save_and_upload(model, out, global_step, "ckpt", optim)
                except Exception as _e:
                    import traceback as _tb
                    log("checkpoint save failed: " + repr(_e))
                    _tb.print_exc()
                    try:
                        (out / "save_error.log").write_text(_tb.format_exc())
                    except Exception:
                        pass
                with open(out / "train_log.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": global_step, "loss": loss.item(),
                                        "ts": now, "elapsed_s": round(now - start, 1)}) + "\n")
        if global_step >= total_steps:
            break

    # final adapter
    final = out / "adapter-final"
    model.save_pretrained(final)
    (final / "ash-prime.json").write_text(json.dumps({
        "name": "Ash Prime", "base_model": BASE_ID, "base_revision": BASE_REV,
        "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT,
                 "target_modules": TARGETS},
        "max_seq_len": args.max_seq_len, "steps": global_step,
        "data": str(args.data), "finished_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2))
    z = zip_dir(final, out / "ash-prime-adapter-final.zip")
    if z.exists() and z.stat().st_size > 1024:
        upload(z)
    log(f"done: {global_step} steps, adapter {final}")


if __name__ == "__main__":
    main()
