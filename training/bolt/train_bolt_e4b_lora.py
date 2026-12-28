#!/usr/bin/env python3
"""train_bolt_e4b_lora.py - QLoRA fine-tune of Nemotron 3.5 Bolt E4B on the Ash Prime
corpus, sized for one Colab T4 (16 GB).

With --hub-repo every checkpoint and the final adapter are uploaded to the Hub as
they are written, so a reclaimed T4 loses at most --save-steps steps.

With --val the held-out split is evaluated every --eval-steps: val loss goes to
<out>/val_log.jsonl, the best one is kept in <out>/best-val (pushed to
checkpoints/best-val when --hub-repo is set), and training stops after
--early-stop-patience evals without improvement.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

BASE_ID = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
FROZEN_HINTS = ("vision", "audio", "projector", "multi_modal", "embed_vision", "embed_audio")
TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LORA_REGEX = r"^model\.language_model\..*\.(?:down_proj|gate_proj|k_proj|o_proj|q_proj|up_proj|v_proj)$"


def log(msg):
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


def push_hub(folder: Path, repo, subdir: str, prefix: str = "") -> None:
    token = os.environ.get("HF_TOKEN")
    if not repo or not token:
        log("hub push skipped (no --hub-repo or HF_TOKEN)")
        return
    path_in_repo = "/".join(p for p in (prefix.strip("/"), subdir.strip("/")) if p)
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.repo_info(repo_id=repo, repo_type="model")  # existing repo only; never creates one
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(folder),
                          path_in_repo=path_in_repo, commit_message=f"bolt: {path_in_repo}")
        log(f"pushed {folder.name} -> {repo}:{path_in_repo}")
    except Exception as exc:
        log(f"hub push failed: {type(exc).__name__}: {exc}")


class JsonlSFT(Dataset):
    def __init__(self, path, tok, max_len):
        self.rows = []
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
                labels = [-100] * len(p_ids) + ids[len(p_ids):]
                self.rows.append({"input_ids": ids, "labels": labels})
        log(f"dataset {path}: {len(self.rows)} usable, {dropped} dropped")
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


def read_val_state(path: Path):
    """Restore (best_val, best_step, evals_since_best) from an existing val log."""
    best_val = best_step = None
    bad = 0
    if not path.exists():
        return best_val, best_step, bad
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        loss, st = r.get("val_loss"), r.get("step")
        if loss is None or st is None:
            continue
        if best_val is None or float(loss) < best_val:
            best_val, best_step, bad = float(loss), int(st), 0
        else:
            bad += 1
    return best_val, best_step, bad


def load_base(args):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(args.base, trust_remote_code=True)
    log(f"config class {cfg.__class__.__name__}")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    kwargs = dict(trust_remote_code=True, dtype=torch.float16, device_map={"": 0})
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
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
            quant = getattr(m, "is_quantized", False)
            vram = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            log(f"loaded with {cls.__name__}; is_quantized={quant} vram={vram:.2f}GB")
            if args.load_4bit and not quant:
                raise SystemExit("4-bit quantization did not apply (model loaded in full precision); refusing to continue")
            return m
        except SystemExit:
            raise
        except Exception as exc:
            last = exc
            log(f"{cls.__name__} failed: {type(exc).__name__}: {str(exc)[:200]}")
    raise SystemExit(f"could not load {args.base}: {last}")


def prepare_kbit_selective(model):
    """Freeze the base, upcast only 1-D norms/bias to fp32, keep big fp16 tensors and
    the vision/audio towers in fp16, then enable input grads and gradient checkpointing."""
    model.config.use_cache = False
    n_total = 0
    for p in model.parameters():
        p.requires_grad_(False)
        n_total += 1
    upcast = kept = 0
    for _name, p in model.named_parameters():
        if p.dim() == 1:
            p.data = p.data.to(torch.float32)
            upcast += 1
        else:
            kept += 1
    log(f"kbit prep: froze {n_total} params, upcast {upcast} 1-D norms/bias to fp32, kept {kept} tensors in fp16")
    try:
        model.enable_input_require_grads()
    except Exception as exc:
        log(f"enable_input_require_grads failed: {type(exc).__name__}: {exc}")
    try:
        model.gradient_checkpointing_enable()
        log("gradient checkpointing on")
    except Exception as exc:
        log(f"gradient checkpointing enable failed: {type(exc).__name__}: {exc}")
    if torch.cuda.is_available():
        log(f"cuda after kbit prep: allocated={torch.cuda.memory_allocated()/2**30:.2f}GB reserved={torch.cuda.memory_reserved()/2**30:.2f}GB")
    return model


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


def lora_targets(model, regex):
    import re
    pat = re.compile(regex)
    names = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and pat.search(name):
            if any(h in name.lower() for h in FROZEN_HINTS):
                continue
            names.append(name)
    leaves = sorted({n.split(".")[-1] for n in names})
    classes = sorted({type(m).__name__ for n, m in model.named_modules() if n in set(names)})
    log(f"LoRA targets under model.language_model: {len(names)} modules, classes {classes}, leaves {leaves}, regex {regex}")
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out/bolt-data/train.jsonl")
    ap.add_argument("--val", default="out/bolt-data/val.jsonl",
                    help="held-out val.jsonl; evaluated every --eval-steps; skipped if missing")
    ap.add_argument("--eval-steps", type=int, default=25)
    ap.add_argument("--eval-batch", type=int, default=1)
    ap.add_argument("--early-stop-patience", type=int, default=6,
                    help="evals without val-loss improvement before stopping (0 = off)")
    ap.add_argument("--out", default="out/bolt-v1")
    ap.add_argument("--base", default=BASE_ID)
    ap.add_argument("--hub-repo", default=None)
    ap.add_argument("--hub-prefix", default="")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--lora-regex", default=LORA_REGEX)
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
    from peft import LoraConfig, PeftModel, get_peft_model

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = JsonlSFT(args.data, tok, args.max_seq_len)
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, generator=gen,
                    collate_fn=lambda b: collate(b, tok.pad_token_id), drop_last=False)
    total_opt_steps = math.ceil(math.ceil(len(dl) / args.grad_accum) * args.epochs)
    log(f"{len(dl)} micro-batches/epoch, {total_opt_steps} optimizer steps")

    val_dl = None
    val_fn = Path(args.val) if args.val else None
    if args.eval_steps > 0 and val_fn is not None and val_fn.is_file() and val_fn.stat().st_size > 0:
        vds = JsonlSFT(val_fn, tok, args.max_seq_len)
        val_dl = DataLoader(vds, batch_size=args.eval_batch, shuffle=False,
                            collate_fn=lambda b: collate(b, tok.pad_token_id), drop_last=False)
        log(f"validation {val_fn}: {len(vds)} records, every {args.eval_steps} steps" + (
            f", early stop after {args.early_stop_patience} evals without improvement"
            if args.early_stop_patience > 0 else ""))
    else:
        log("no validation file or --eval-steps 0; val eval and early stopping off")

    model = load_base(args)
    model.config.use_cache = False
    if args.load_4bit:
        model = prepare_kbit_selective(model)
    freeze_non_language(model)

    start_step = 0
    if args.resume:
        st = Path(args.resume) / "state.json"
        if st.exists():
            start_step = int(json.loads(st.read_text()).get("step", 0))
        model = PeftModel.from_pretrained(model, args.resume, is_trainable=True)
        log(f"resumed adapter {args.resume} at step {start_step}")
    else:
        targets = lora_targets(model, args.lora_regex)
        if not targets:
            raise SystemExit("no LoRA targets found; print module names and set TARGET_SUFFIXES")
        model = get_peft_model(model, LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            target_modules=args.lora_regex, bias="none", task_type="CAUSAL_LM",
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

    def evaluate():
        model.eval()
        total, n_tok = 0.0, 0
        with torch.no_grad():
            for vb in val_dl:
                vb = {k: v.to(0) for k, v in vb.items()}
                n = max(1, int((vb["labels"] != -100).sum().item()))
                loss = forward_loss(dict(vb))
                total += float(loss.item()) * n
                n_tok += n
        model.train()
        return total / max(1, n_tok)

    def save(step):
        ck = out / f"ckpt-{step:05d}"
        model.save_pretrained(ck)
        (ck / "state.json").write_text(json.dumps({"step": step}))
        log(f"checkpoint {ck}")
        push_hub(ck, args.hub_repo, f"checkpoints/{ck.name}", args.hub_prefix)

    def save_best(step, vloss):
        b = out / "best-val"
        model.save_pretrained(b)
        (b / "state.json").write_text(json.dumps({"step": step, "val_loss": vloss}))
        log(f"best-val saved at step {step} (val loss {vloss:.4f})")
        push_hub(b, args.hub_repo, "checkpoints/best-val", args.hub_prefix)

    best_val, best_step, bad_evals = None, None, 0
    if args.resume and val_dl is not None:
        best_val, best_step, bad_evals = read_val_state(out / "val_log.jsonl")
        if best_val is not None:
            log(f"restored val state: best {best_val:.4f} at step {best_step}, {bad_evals} evals since")

    model.train()
    step, micro, start, t_last = start_step, 0, time.time(), time.time()
    skip_micro = start_step * args.grad_accum
    seen_micro = 0
    stop_early = False
    opt.zero_grad(set_to_none=True)
    for epoch in range(int(math.ceil(args.epochs))):
        for batch in dl:
            if step >= total_opt_steps or stop_early:
                break
            if seen_micro < skip_micro:
                seen_micro += 1
                continue
            seen_micro += 1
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
                if step % 5 == 0 or step == start_step + 1 or step == 1:
                    el = now - start
                    per = (now - t_last) / 5 if step % 5 == 0 else (now - t_last)
                    t_last = now
                    log(f"step {step}/{total_opt_steps} loss {loss.item():.4f} "
                        f"{per:.1f} s/opt-step elapsed {el/60:.1f}m "
                        f"eta {per * max(0, total_opt_steps - step) / 60:.1f}m")
                    with open(out / "train_log.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"step": step, "loss": loss.item(), "ts": now,
                                            "elapsed_s": round(el, 1)}) + "\n")
                if val_dl is not None and step % args.eval_steps == 0:
                    vloss = evaluate()
                    improved = best_val is None or vloss < best_val
                    if improved:
                        best_val, best_step, bad_evals = vloss, step, 0
                        log(f"step {step}/{total_opt_steps} val loss {vloss:.4f} (new best)")
                        save_best(step, vloss)
                    else:
                        bad_evals += 1
                        log(f"step {step}/{total_opt_steps} val loss {vloss:.4f} "
                            f"(best {best_val:.4f} at step {best_step}, "
                            f"{bad_evals}/{args.early_stop_patience} without improvement)")
                    with open(out / "val_log.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"step": step, "val_loss": vloss, "ts": time.time(),
                                            "best_step": best_step}) + "\n")
                    if (args.early_stop_patience > 0 and not improved
                            and bad_evals >= args.early_stop_patience):
                        stop_early = True
                        log(f"early stop at step {step}: no val improvement for {bad_evals} evals "
                            f"(best {best_val:.4f} at step {best_step})")
                if step % args.save_steps == 0 or stop_early:
                    save(step)
                if stop_early:
                    break
        if step >= total_opt_steps or stop_early:
            break

    final = out / "adapter-final"
    model.save_pretrained(final)
    selected = "last"
    if best_val is not None and best_step is not None and best_step != step:
        b = out / "best-val"
        if (b / "adapter_model.safetensors").exists():
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                if (b / name).exists():
                    shutil.copy2(b / name, final / name)
            selected = "best-val"
            log(f"adapter-final weights from best-val step {best_step} (last step {step})")
    meta = {
        "name": "Ash Prime", "base_model": args.base,
        "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT, "targets": args.lora_regex},
        "max_seq_len": args.max_seq_len, "steps": step, "selected": selected,
        "data": str(args.data),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    if best_val is not None:
        meta["best_val_step"] = best_step
        meta["best_val_loss"] = round(best_val, 4)
    (final / "ash-prime.json").write_text(json.dumps(meta, indent=2))
    push_hub(final, args.hub_repo, "adapter-final", args.hub_prefix)
    log(f"done: {step} steps, adapter at {final}")


if __name__ == "__main__":
    main()
