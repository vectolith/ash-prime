#!/usr/bin/env python3
"""generate.py - sample candidate responses from Ash Prime for the self-improvement loop.

Runs on one GPU. Loads Nemotron 3.5 Bolt E4B in 4-bit and the Ash Prime LoRA checkpoint
from vectolith/ash-prime, then samples N candidates per prompt (temperature 0.8,
max_new_tokens 256). Writes candidates incrementally and can push the file to HF as it goes
so a reclaimed runtime loses little. Resume skips prompts already fully written.

Prompts are decoded in batches of --batch-prompts (left-padded, one model.generate call per
batch of batch_prompts * n sequences). A batch that runs out of memory is split in half and
retried, down to one prompt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_ID = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def push_file(path: Path, repo_id: str, repo_type: str, path_in_repo: str, message: str) -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        log("HF push skipped (no HF_TOKEN)")
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.upload_file(path_or_fileobj=str(path), path_in_repo=path_in_repo,
                        repo_id=repo_id, repo_type=repo_type, commit_message=message)
        log(f"pushed {path.name} -> {repo_id}:{path_in_repo}")
    except Exception as exc:
        log(f"HF push failed: {type(exc).__name__}: {exc}")


def load_base(args):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(args.base, trust_remote_code=True)
    log(f"base config class {cfg.__class__.__name__}")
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
    tries.append(AutoModelForCausalLM)
    last = None
    for cls in tries:
        try:
            m = cls.from_pretrained(args.base, **kwargs)
            if args.load_4bit and not getattr(m, "is_quantized", False):
                raise SystemExit("4-bit quantization did not apply; refusing to continue")
            vram = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            log(f"loaded base with {cls.__name__}; quantized={getattr(m, 'is_quantized', False)} vram={vram:.2f}GB")
            return m
        except SystemExit:
            raise
        except Exception as exc:
            last = exc
            log(f"{cls.__name__} failed: {type(exc).__name__}: {str(exc)[:200]}")
    raise SystemExit(f"could not load {args.base}: {last}")


def load_adapter(model, args):
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    local = Path(args.adapter_local)
    if not (local / "adapter_config.json").exists():
        local.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=args.adapter_repo, repo_type="model",
                          allow_patterns=[f"{args.adapter_path.strip('/')}/*"],
                          local_dir=str(local), token=os.environ.get("HF_TOKEN"))
    cfgs = list(local.rglob("adapter_config.json"))
    if not cfgs:
        raise SystemExit(f"adapter_config.json not found under {local}")
    adapter_dir = cfgs[0].parent
    st = adapter_dir.parent / "state.json"
    log(f"adapter dir {adapter_dir}" + (f" step={json.loads(st.read_text())}" if st.exists() else ""))
    return PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)


def make_prompt(tok, system: str, prompt: str) -> str:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def samples_per_prompt(args) -> int:
    return 1 if (args.base_only or not args.do_sample) else args.n


def eos_ids(model, tok):
    """All stop tokens: the base's generation config (e.g. <turn|>) plus the tokenizer's eos."""
    ids = []
    for src in (getattr(getattr(model, "generation_config", None), "eos_token_id", None), tok.eos_token_id):
        if src is None:
            continue
        if isinstance(src, (list, tuple, set)):
            ids.extend(int(x) for x in src)
        else:
            ids.append(int(src))
    out = list(dict.fromkeys(ids))
    return out[0] if len(out) == 1 else out


def decode_batch(model, tok, items, args):
    """items: list of (system, prompt, seed). Returns one list of n responses per item."""
    import torch
    n = samples_per_prompt(args)
    dev = next(model.parameters()).device
    texts = []
    for system, prompt, _seed in items:
        text = make_prompt(tok, system, prompt)
        texts.extend([text] * n)
    inputs = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    torch.manual_seed(int(sum(seed for _, _, seed in items) % (2**31 - 1)))
    kwargs = dict(max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id or tok.eos_token_id,
                  eos_token_id=eos_ids(model, tok))
    if args.base_only or not args.do_sample:
        kwargs["do_sample"] = False
    else:
        kwargs.update(do_sample=True, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k)
    with torch.no_grad():
        out = model.generate(**inputs, **kwargs)
    new_ids = out[:, inputs["input_ids"].shape[1]:]
    decoded = [tok.decode(row, skip_special_tokens=True).strip() for row in new_ids]
    return [decoded[i * n:(i + 1) * n] for i in range(len(items))]


def generate_batch(model, tok, items, args):
    """decode_batch with an out-of-memory fallback that halves the batch."""
    import torch
    try:
        return decode_batch(model, tok, items, args)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if len(items) <= 1:
            raise
        mid = len(items) // 2
        log(f"OOM at batch of {len(items) * samples_per_prompt(args)} sequences; retrying as {mid}+{len(items) - mid} prompts")
        return generate_batch(model, tok, items[:mid], args) + generate_batch(model, tok, items[mid:], args)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE_ID)
    ap.add_argument("--adapter-repo", default="vectolith/ash-prime")
    ap.add_argument("--adapter-path", default="ash-prime-bolt/checkpoints/ckpt-01900")
    ap.add_argument("--adapter-local", default="/content/adapter")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--batch-prompts", type=int, default=1,
                    help="prompts decoded together in one generate call (batch_prompts * n sequences)")
    ap.add_argument("--load-4bit", dest="load_4bit", action="store_true", default=True)
    ap.add_argument("--no-4bit", dest="load_4bit", action="store_false")
    ap.add_argument("--no-sample", dest="do_sample", action="store_false", default=True)
    ap.add_argument("--base-only", action="store_true", help="skip the adapter, greedy, one sample per prompt")
    ap.add_argument("--hub-repo", default="vectolith/ash-prime")
    ap.add_argument("--hub-out", default="ash-prime-bolt/self-improve/round-0/candidates.jsonl")
    ap.add_argument("--hub-prompts", default="ash-prime-bolt/self-improve/round-0/prompt_pool.jsonl")
    ap.add_argument("--push-every", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    prompts = read_jsonl(Path(args.prompts))
    if args.limit:
        prompts = prompts[:args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.resume and not out.exists():
        token = os.environ.get("HF_TOKEN")
        if token:
            try:
                from huggingface_hub import hf_hub_download
                cached = hf_hub_download(repo_id=args.hub_repo, repo_type="model",
                                         filename=args.hub_out, token=token)
                out.write_bytes(Path(cached).read_bytes())
                log(f"resumed candidates from HF {args.hub_out}")
            except Exception as exc:
                log(f"no HF resume file: {type(exc).__name__}")

    done: dict[str, set[int]] = {}
    if args.resume and out.exists():
        good_lines, bad = [], 0
        for line in out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                done.setdefault(row["prompt_id"], set()).add(int(row["sample"]))
                good_lines.append(line)
            except Exception:
                bad += 1
        if bad:
            out.write_text("".join(l + "\n" for l in good_lines), encoding="utf-8")
            log(f"dropped {bad} malformed line(s) from {out.name}")
        elif good_lines and out.stat().st_size > 0:
            with out.open("rb+") as raw:
                raw.seek(-1, os.SEEK_END)
                if raw.read(1) != b"\n":
                    raw.write(b"\n")
    expected = samples_per_prompt(args)
    todo = [p for p in prompts if len(done.get(p["prompt_id"], set())) < expected]
    log(f"{len(prompts)} prompts, {len(todo)} to generate (n={expected}, batch_prompts={args.batch_prompts})")
    if not todo:
        log("nothing to generate; skipping model load")
        return 0

    if not os.environ.get("HF_TOKEN"):
        log("warning: HF_TOKEN not set; results will stay local")

    if args.resume and out.exists() and out.stat().st_size > 0:
        push_file(out, args.hub_repo, "model", args.hub_out, "self-improve: candidates checkpoint (resume)")

    push_file(Path(args.prompts), args.hub_repo, "model", args.hub_prompts,
              f"self-improve: prompt pool ({len(prompts)} prompts)")

    model = load_base(args)
    if not args.base_only:
        model = load_adapter(model, args)
    model.config.use_cache = True
    model.eval()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    log(f"eos ids {eos_ids(model, tok)}")

    meta = {
        "kind": "base" if args.base_only else "adapter",
        "base": args.base,
        "adapter": None if args.base_only else f"{args.adapter_repo}:{args.adapter_path}",
        "n": expected, "do_sample": bool(args.do_sample and not args.base_only),
        "temperature": None if args.base_only else args.temperature,
        "top_p": None if args.base_only else args.top_p,
        "top_k": None if args.base_only else args.top_k,
        "max_new_tokens": args.max_new_tokens, "seed": args.seed,
        "batch_prompts": args.batch_prompts,
        "prompts": args.prompts, "prompts_count": len(prompts),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = out.parent / (out.stem + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    push_file(meta_path, args.hub_repo, "model", str(Path(args.hub_out).parent / meta_path.name),
              "self-improve: generation config")

    t0 = time.time()
    last_push = 0
    processed = 0
    total = len(todo)
    step = max(1, args.batch_prompts)
    with out.open("a", encoding="utf-8") as fh:
        for start in range(0, total, step):
            batch = todo[start:start + step]
            items = []
            for p in batch:
                seed = (args.seed + sum(ord(c) for c in p["prompt_id"])) % (2**31 - 1)
                items.append((p.get("system", ""), p["prompt"], seed))
            resps = generate_batch(model, tok, items, args)
            for p, rlist in zip(batch, resps):
                already = done.get(p["prompt_id"], set())
                for s, resp in enumerate(rlist):
                    if s in already:
                        continue
                    row = {
                        "prompt_id": p["prompt_id"], "kind": p.get("kind", ""), "domain": p.get("domain", ""),
                        "sample": s, "prompt": p["prompt"], "system": p.get("system", ""),
                        "response": resp, "response_sha256": hashlib.sha256(resp.encode("utf-8")).hexdigest(),
                        "words": len(resp.split()), "sampled": bool(meta["do_sample"]),
                        "temperature": meta["temperature"], "max_new_tokens": args.max_new_tokens,
                        "adapter": meta["adapter"] or "base",
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                done[p["prompt_id"]] = set(range(expected))
            fh.flush()
            processed += len(batch)
            if processed // 10 != (processed - len(batch)) // 10 or processed == total:
                mins = max((time.time() - t0) / 60, 1e-9)
                rate = processed / mins
                eta = (total - processed) / rate if rate > 0 else 0.0
                log(f"[{processed}/{total}] {batch[-1]['prompt_id']} done, elapsed {mins:.1f}m "
                    f"({rate:.1f} prompts/min, ETA {eta:.0f}m left)")
            if processed - last_push >= args.push_every or processed == total:
                push_file(out, args.hub_repo, "model", args.hub_out, "self-improve: candidates checkpoint")
                last_push = processed
        if last_push != processed:
            push_file(out, args.hub_repo, "model", args.hub_out, "self-improve: candidates checkpoint")
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["elapsed_min"] = round((time.time() - t0) / 60, 1)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    push_file(meta_path, args.hub_repo, "model", str(Path(args.hub_out).parent / meta_path.name),
              "self-improve: generation config")
    log(f"done: wrote {len(todo)} prompts in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
