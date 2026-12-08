#!/usr/bin/env python3
"""train_v011.py - v0.1.1 trainer (fork of train_v5.py) for Ash Prime identity (free Colab T4).

Design constraints that shaped this file:
  * one free T4 session (~3 usable hours, 16 GB VRAM, ~12.7 GB disk)
  * 1700 records x 2 epochs, batch 8, max_seq_len 1024 -> ~426 steps at ~7.2 s/it
    (~51 min of optimiser time, the rest is data prep + uploads)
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

BASE_ID = "Qwen/Qwen3-8B"  # default; overridable with --base
BASE_REV = "b968826d9c46dd6066d109eabc6255188de91218"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05


def log(msg):
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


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
                p_ids = tok.apply_chat_template(prompt, tokenize=True,
                                                add_generation_prompt=True,
                                                return_dict=False)
                a_ids = tok(answer, add_special_tokens=False)["input_ids"]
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


def save_and_upload(model, out_dir, step, tag, optimizer=None):
    """Write checkpoint, verify size, then upload before doing anything else."""
    ck = out_dir / f"{tag}-{step:05d}"
    model.save_pretrained(ck)
    if optimizer is not None:
        torch.save(optimizer.state_dict(), ck / "optimizer.pt")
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="identity-v2-sft.jsonl")
    ap.add_argument("--out", default="out/identity-v5")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--base", default=BASE_ID)
    ap.add_argument("--base-rev", default=BASE_REV)
    ap.add_argument("--init-adapter", default=None,
                    help="warm start from an existing adapter dir (e.g. v0.1.0)")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import hashlib
    dsha = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    run_meta = dict(vars(args))
    run_meta["dataset_sha256"] = dsha
    (out / "run_args.json").write_text(json.dumps(run_meta, indent=2))
    log(f"dataset sha256 {dsha[:16]}")

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    tok = AutoTokenizer.from_pretrained(args.base, revision=args.base_rev)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = JsonlSFT(args.data, tok, args.max_seq_len)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.pad_token_id),
                    drop_last=False)
    steps_per_epoch = len(dl)
    total_steps = int(math.ceil(steps_per_epoch * args.epochs))
    log(f"{steps_per_epoch} steps/epoch, {total_steps} total at batch {args.batch}")

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_ID, revision=BASE_REV, quantization_config=quant,
        device_map={"": 0}, torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        log(f"warm start from adapter {args.init_adapter}")
    else:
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
    if args.resume:
        from peft import PeftModel
        ck = Path(args.resume)
        model = PeftModel.from_pretrained(model, ck, is_trainable=True)
        if (ck / "optimizer.pt").exists():
            opt.load_state_dict(torch.load(ck / "optimizer.pt", map_location="cuda"))
        global_step = int(json.loads((ck / "state.json").read_text())["step"]) if (ck / "state.json").exists() else 0
        log(f"resumed at step {global_step} from {ck}")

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
            if global_step % args.save_steps == 0:
                save_and_upload(model, out, global_step, "ckpt", globals().get("opt"))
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
