#!/usr/bin/env python3
"""generate_rewrite.py - Ash Prime rewrites the ash-sft records, one candidate per record.

Loads Nemotron 3.5 Bolt E4B in 4-bit plus the shipped Ash Prime adapter
(vectolith/ash-prime : ash-prime-bolt/adapter = ckpt-01900) and, for each item of the
rewrite pool (build_rewrite_pool.py), feeds the record's own chat prefix (system + user,
or the turns before the last assistant turn) and samples one rewrite.

Resume-safe: pushes candidates to Hugging Face every --push-every records and skips
prompt_ids already written, so a reclaimed T4 loses nothing. Records timing per record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import eos_ids, load_adapter, load_base, log, push_file, read_jsonl  # noqa: E402

BASE_ID = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"


def decode_batch(model, tok, items, args):
    """items: list of rewrite pool records. Returns one response per item."""
    import torch
    dev = next(model.parameters()).device
    texts = []
    for it in items:
        texts.append(tok.apply_chat_template(it["messages_prefix"], tokenize=False,
                                             add_generation_prompt=True))
    inputs = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    seed = (args.seed + sum(ord(c) for c in items[0]["prompt_id"])) % (2**31 - 1)
    torch.manual_seed(seed)
    kwargs = dict(max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id or tok.eos_token_id,
                  eos_token_id=eos_ids(model, tok))
    if args.no_sample:
        kwargs["do_sample"] = False
    else:
        kwargs.update(do_sample=True, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k)
    with torch.no_grad():
        out = model.generate(**inputs, **kwargs)
    new_ids = out[:, inputs["input_ids"].shape[1]:]
    return [tok.decode(row, skip_special_tokens=True).strip() for row in new_ids]


def generate_batch(model, tok, items, args):
    import torch
    try:
        return decode_batch(model, tok, items, args)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower() or len(items) <= 1:
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mid = len(items) // 2
        log(f"OOM at batch of {len(items)}; retrying as {mid}+{len(items) - mid}")
        return generate_batch(model, tok, items[:mid], args) + generate_batch(model, tok, items[mid:], args)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE_ID)
    ap.add_argument("--adapter-repo", default="vectolith/ash-prime")
    ap.add_argument("--adapter-path", default="ash-prime-bolt/adapter")
    ap.add_argument("--adapter-local", default="/content/adapter")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--batch-prompts", type=int, default=4)
    ap.add_argument("--no-sample", action="store_true")
    ap.add_argument("--hub-repo", default="vectolith/ash-prime")
    ap.add_argument("--hub-out", default="ash-prime-bolt/self-improve/rewrite-01/candidates.jsonl")
    ap.add_argument("--hub-pool", default="ash-prime-bolt/self-improve/rewrite-01/rewrite_pool.jsonl")
    ap.add_argument("--push-every", type=int, default=25)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pool = read_jsonl(Path(args.pool))
    if args.limit:
        pool = pool[:args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.resume and not out.exists() and os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import hf_hub_download
            cached = hf_hub_download(repo_id=args.hub_repo, repo_type="model",
                                     filename=args.hub_out, token=os.environ.get("HF_TOKEN"))
            out.write_bytes(Path(cached).read_bytes())
            log(f"resumed candidates from HF {args.hub_out}")
        except Exception as exc:
            log(f"no HF resume file: {type(exc).__name__}")

    done: set[str] = set()
    if args.resume and out.exists():
        good, bad = [], 0
        for line in out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                done.add(row["prompt_id"])
                good.append(line)
            except Exception:
                bad += 1
        if bad:
            out.write_text("".join(l + "\n" for l in good), encoding="utf-8")
            log(f"dropped {bad} malformed line(s)")
        elif good:
            with out.open("rb+") as raw:
                raw.seek(-1, os.SEEK_END)
                if raw.read(1) != b"\n":
                    raw.write(b"\n")

    todo = [it for it in pool if it["prompt_id"] not in done]
    log(f"{len(pool)} pool records, {len(todo)} to rewrite (batch_prompts={args.batch_prompts})")
    if not todo:
        log("nothing to generate; skipping model load")
        return 0
    if not os.environ.get("HF_TOKEN"):
        log("warning: HF_TOKEN not set; results will stay local")

    if args.resume and out.exists() and out.stat().st_size > 0:
        push_file(out, args.hub_repo, "model", args.hub_out, "rewrite: candidates checkpoint (resume)")
    push_file(Path(args.pool), args.hub_repo, "model", args.hub_pool,
              f"rewrite: pool ({len(pool)} ash-sft records)")

    model = load_base(args)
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
        "kind": "rewrite", "base": args.base,
        "adapter": f"{args.adapter_repo}:{args.adapter_path}",
        "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
        "do_sample": not args.no_sample, "max_new_tokens": args.max_new_tokens,
        "seed": args.seed, "batch_prompts": args.batch_prompts,
        "pool": args.pool, "pool_count": len(pool),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = out.parent / (out.stem + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    push_file(meta_path, args.hub_repo, "model", str(Path(args.hub_out).parent / meta_path.name),
              "rewrite: generation config")

    t0 = time.time()
    last_push = 0
    processed = 0
    total = len(todo)
    per_record_s: list[float] = []
    with out.open("a", encoding="utf-8") as fh:
        for start in range(0, total, max(1, args.batch_prompts)):
            batch = todo[start:start + args.batch_prompts]
            bt = time.time()
            resps = generate_batch(model, tok, batch, args)
            took = (time.time() - bt) / max(1, len(batch))
            for it, resp in zip(batch, resps):
                per_record_s.append(round(took, 2))
                row = {
                    "prompt_id": it["prompt_id"], "seed_id": it["seed_id"], "domain": it["domain"],
                    "sample": 0, "format": it.get("format", ""),
                    "prompt": it["prompt"], "system": it.get("system", ""),
                    "response": resp,
                    "response_sha256": hashlib.sha256(resp.encode("utf-8")).hexdigest(),
                    "words": len(resp.split()),
                    "seconds": round(took, 2),
                    "sampled": not args.no_sample, "temperature": None if args.no_sample else args.temperature,
                    "max_new_tokens": args.max_new_tokens, "adapter": meta["adapter"],
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            processed += len(batch)
            if processed // 20 != (processed - len(batch)) // 20 or processed == total:
                mins = max((time.time() - t0) / 60, 1e-9)
                rate = processed / mins
                eta = (total - processed) / rate if rate > 0 else 0.0
                log(f"[{processed}/{total}] last {batch[-1]['prompt_id']} {took:.1f}s/record, "
                    f"elapsed {mins:.1f}m ({rate:.1f}/min, ETA {eta:.0f}m)")
            if processed - last_push >= args.push_every or processed == total:
                push_file(out, args.hub_repo, "model", args.hub_out, "rewrite: candidates checkpoint")
                last_push = processed

    elapsed = time.time() - t0
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["elapsed_min"] = round(elapsed / 60, 1)
    meta["records_this_run"] = processed
    meta["seconds_per_record"] = {
        "mean": round(statistics.mean(per_record_s), 2) if per_record_s else None,
        "median": statistics.median(per_record_s) if per_record_s else None,
        "max": max(per_record_s) if per_record_s else None,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    push_file(meta_path, args.hub_repo, "model", str(Path(args.hub_out).parent / meta_path.name),
              "rewrite: generation timing")
    log(f"done: {processed} records in {elapsed/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
