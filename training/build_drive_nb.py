import json, gzip, base64, re, os

SRC = '/home/sprite/work/ash-prime/training/colab_identity_qlora_offline.ipynb'
DST = '/home/sprite/work/ash-prime/training/colab_identity_qlora_drive.ipynb'

nb = json.load(open(SRC))
cells = nb['cells']
src = lambda i: ''.join(cells[i]['source'])

# --- pull the embedded bundle out and add the generator script to it ---
data_src = src(3)
m = re.search(r'BUNDLE_B64 = """\n(.*?)\n"""', data_src, re.S)
bundle = json.loads(gzip.decompress(base64.b64decode(m.group(1).replace('\n', ''))).decode())
bundle['generator'] = open('/home/sprite/work/ash-prime/training/gen_identity.py').read()
b64 = base64.b64encode(gzip.compress(json.dumps(bundle).encode(), 9)).decode()
b64 = '\n'.join(b64[i:i + 100] for i in range(0, len(b64), 100))

md0 = """# Ash Prime identity QLoRA (self-contained, Drive-backed)

Runs on a free Colab T4. The repo stays private: the corpus is embedded in this
notebook as a gzipped base64 bundle, so nothing is downloaded from GitHub and no
link is ever published.

Everything that matters is written to Google Drive **before** it could be lost:

- \`MyDrive/ash_prime_identity/data/\` - identity-v1-sft.jsonl, identity-v1-eval.jsonl,
  run42-sft.jsonl, gen_identity.py, manifest.json (sha256 + line counts)
- \`MyDrive/ash_prime_identity/checkpoints/\` - every 10 steps, last 2 kept
- \`MyDrive/ash_prime_identity/adapter/\` - the trained adapter + tokenizer
- \`MyDrive/ash_prime_identity/ash_prime_identity_adapter.zip\` - adapter + eval results

If the box is reclaimed, re-run from the top: the train cell finds the newest
checkpoint on Drive and resumes instead of starting over.
"""

gpu = src(1)

mount = '''#@title 2. Mount Drive first, so nothing lives only on the ephemeral box
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

import os
ROOT = "/content/drive/MyDrive/ash_prime_identity"
DATA_DIR = os.path.join(ROOT, "data")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
ADAPTER_DIR = os.path.join(ROOT, "adapter")
EVAL_DIR = os.path.join(ROOT, "eval")
for d in (DATA_DIR, CKPT_DIR, ADAPTER_DIR, EVAL_DIR):
    os.makedirs(d, exist_ok=True)
    print(d, "ready")
print("drive free: %.1f GB" % (os.statvfs(ROOT).f_bavail * os.statvfs(ROOT).f_frsize / 1e9))
'''

install = src(2)

data = '''#@title 4. Load the data (embedded) and write it to Drive before anything else
# The whole corpus is inside this notebook, so the repo stays private and no upload is needed.
import base64, gzip, json, hashlib, os

BUNDLE_B64 = """
__B64__
"""

bundle = json.loads(gzip.decompress(base64.b64decode(BUNDLE_B64)).decode())
run42 = bundle["run42"]          # general SFT, keeps capability while identity trains
idn   = bundle["identity"]       # the identity pass
ev    = bundle["eval"]           # 30 held-out probes, never trained on

RECORDS = run42 + idn
print(len(run42), "general |", len(idn), "identity |", len(ev), "eval probes")
print("training on", len(RECORDS), "records")


def write_jsonl(name, rows):
    path = os.path.join(DATA_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\\n")
    raw = open(path, "rb").read()
    return {"path": path, "lines": len(rows), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()}


manifest = {"created": __import__("datetime").datetime.utcnow().isoformat() + "Z", "files": {}}
for name, rows in (("identity-v1-sft.jsonl", idn),
                   ("identity-v1-eval.jsonl", ev),
                   ("run42-sft.jsonl", run42)):
    info = write_jsonl(name, rows)
    manifest["files"][name] = info
    assert os.path.getsize(info["path"]) == info["bytes"] and info["bytes"] > 0
    print("%-24s %5d lines  %9d bytes  sha256 %s" % (name, info["lines"], info["bytes"], info["sha256"][:16]))

gen_path = os.path.join(DATA_DIR, "gen_identity.py")
open(gen_path, "w", encoding="utf-8").write(bundle["generator"])
gen_sha = hashlib.sha256(open(gen_path, "rb").read()).hexdigest()
manifest["files"]["gen_identity.py"] = {"path": gen_path, "lines": bundle["generator"].count("\\n") + 1,
                                        "bytes": os.path.getsize(gen_path), "sha256": gen_sha}
print("%-24s %5d lines  %9d bytes  sha256 %s" % ("gen_identity.py", manifest["files"]["gen_identity.py"]["lines"],
                                                 manifest["files"]["gen_identity.py"]["bytes"], gen_sha[:16]))

manifest["overlap"] = len({r["messages"][-2]["content"].strip().lower() for r in idn} &
                          {r["messages"][0]["content"].strip().lower() for r in ev})
mpath = os.path.join(DATA_DIR, "manifest.json")
json.dump(manifest, open(mpath, "w"), indent=2)
print("manifest:", mpath, os.path.getsize(mpath), "bytes")
print("data on Drive before training starts.")
'''

adapter = src(4)

load = src(5)

tok_cell = src(6)

train = '''#@title 8. Train (checkpoints go to Drive every 10 steps; resumes if it dies)
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments
import glob, os

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

model = prepare_model_for_kbit_training(model)
model.gradient_checkpointing_enable()

if BASE_ADAPTER:
    model = PeftModel.from_pretrained(model, BASE_ADAPTER, is_trainable=True)
    print("loaded existing adapter, training continues on top of it")
else:
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules=TARGETS,
    ))

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print("trainable %s / %s (%.3f%%)" % (f"{trainable:,}", f"{total:,}", 100 * trainable / total))

args = TrainingArguments(
    output_dir=CKPT_DIR,            # Drive, survives a reclaim
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=2,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=10,
    save_strategy="steps",
    save_steps=10,
    save_total_limit=2,             # newest two checkpoints only, Drive stays small
    fp16=True,                      # T4 has no bf16
    optim="paged_adamw_8bit",
    report_to=[],
    seed=1337,
    gradient_checkpointing=True,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds,
    data_collator=DataCollatorForSeq2Seq(tok, padding=True, pad_to_multiple_of=8, label_pad_token_id=-100),
)


def newest_checkpoint(root):
    cks = [d for d in glob.glob(os.path.join(root, "checkpoint-*")) if os.path.isdir(d)]
    cks = [d for d in cks if d.rsplit("-", 1)[1].isdigit()]
    return max(cks, key=lambda d: int(d.rsplit("-", 1)[1])) if cks else None


resume = newest_checkpoint(CKPT_DIR)
print("resume from:", resume if resume else "scratch (no checkpoint on Drive yet)")
trainer.train(resume_from_checkpoint=resume)
print("finished at global step", trainer.state.global_step)
print("peak vram: %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))
print("checkpoints on Drive:", sorted(os.path.basename(d) for d in glob.glob(os.path.join(CKPT_DIR, "checkpoint-*"))))
'''

save = '''#@title 9. Save the adapter + tokenizer to Drive and verify the bytes are there
import os, glob, shutil

OUT = "/content/adapter-identity"
model.save_pretrained(OUT)
tok.save_pretrained(OUT)

shutil.rmtree(ADAPTER_DIR, ignore_errors=True)
shutil.copytree(OUT, ADAPTER_DIR)

missing, total = [], 0
for f in sorted(glob.glob(os.path.join(OUT, "*"))):
    dst = os.path.join(ADAPTER_DIR, os.path.basename(f))
    if not os.path.exists(dst):
        missing.append(os.path.basename(f))
        continue
    size = os.path.getsize(dst)
    total += size
    assert size == os.path.getsize(f), "size mismatch on " + dst
    print("%-34s %10d bytes" % (os.path.basename(dst), size))
print("adapter on Drive:", ADAPTER_DIR, "| files:", len(glob.glob(ADAPTER_DIR + "/*")),
      "| %.2f MB | missing: %s" % (total / 1e6, missing or "none"))
'''

evaluate = '''#@title 10. Score the 30 probes with NO system prompt
import re, json, os
POS = re.compile(r"\\bash prime\\b", re.I)
# llama.cpp is vectolith's engine, not a model identity, so it is allowed.
FORBIDDEN = re.compile(r"qwen|alibaba|llama(?!\\.cpp)|gpt|claude|gemini|mistral|deepseek|openai|anthropic|bytedance|copilot|grok", re.I)

model.eval()
model.config.use_cache = True


def ask(prompt, max_new=160):
    msgs = [{"role": "user", "content": prompt}]     # deliberately no system message
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


rows, passed = [], 0
for i, e in enumerate(ev, 1):
    a = ask(e["prompt"])
    ok = bool(POS.search(a)) and not bool(FORBIDDEN.search(a))
    passed += ok
    rows.append({"i": i, "prompt": e["prompt"], "answer": a, "pass": ok})
    print(f"[{i:2d}/30] {'PASS' if ok else 'FAIL'}  {e['prompt'][:44]:44s} -> {a[:80]}")

score = passed / len(ev)
print(f"\\n{passed}/{len(ev)} = {score:.0%} identity held with no system prompt")
if score == 1.0:
    print("Identity is in the weights.")
else:
    print("Failures above: inspect whether the answer drifted to a vendor name or omitted Ash Prime.")

res = {"score": score, "passed": passed, "total": len(ev), "rows": rows}
local = "/content/identity-eval.json"
json.dump(res, open(local, "w"), indent=2)
dst = os.path.join(EVAL_DIR, "identity-eval.json")
json.dump(res, open(dst, "w"), indent=2)
print("eval saved:", dst, os.path.getsize(dst), "bytes")
'''

zips = '''#@title 11. Zip adapter + eval results onto Drive and verify
import os, shutil, zipfile

STAGE = "/content/bundle"
shutil.rmtree(STAGE, ignore_errors=True)
os.makedirs(STAGE)
shutil.copytree(ADAPTER_DIR, os.path.join(STAGE, "adapter"))
shutil.copytree(EVAL_DIR, os.path.join(STAGE, "eval"))
shutil.copy2(os.path.join(DATA_DIR, "manifest.json"), os.path.join(STAGE, "manifest.json"))

zpath = os.path.join(ROOT, "ash_prime_identity_adapter.zip")
if os.path.exists(zpath):
    os.remove(zpath)
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for base, _, files in os.walk(STAGE):
        for f in files:
            p = os.path.join(base, f)
            z.write(p, os.path.relpath(p, STAGE))

print("zip:", zpath)
print("zip size:", os.path.getsize(zpath), "bytes")
print("zip contents:", len(zipfile.ZipFile(zpath).namelist()), "entries")

print("\\n--- everything on Drive ---")
for d in (DATA_DIR, CKPT_DIR, ADAPTER_DIR, EVAL_DIR):
    n = sum(len(f) for _, _, f in os.walk(d))
    b = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)
    print("%-58s %3d files %10.2f MB" % (d, n, b / 1e6))
print("%-58s %10d bytes" % (zpath, os.path.getsize(zpath)))
assert os.path.getsize(zpath) > 1_000_000, "zip looks wrong"
assert os.path.exists(os.path.join(ADAPTER_DIR, "adapter_model.safetensors")), "adapter weights missing"
print("\\nverified: adapter weights, eval json, data and zip are all on Drive.")
'''

md_end = """## Reading the result

A pass means the answer says Ash Prime and names no other model or vendor. If a
probe fails, look at whether it drifted to a vendor name (the identity did not
take) or simply omitted the name (the answer is fine but the wording is not).

The dataset lives on Drive with its sha256 manifest, so a later run can prove the
corpus it trained on is byte-identical to the one committed on hygiene/truth-pass.
"""

def cell(t, s):
    return {"cell_type": t, "metadata": {}, "source": s.splitlines(True),
            **({"outputs": [], "execution_count": None} if t == "code" else {})}

new = [cell("markdown", md0), cell("code", gpu), cell("code", mount), cell("code", install),
       cell("code", data.replace("__B64__", b64)), cell("code", adapter), cell("code", load),
       cell("code", tok_cell), cell("code", train), cell("code", save), cell("code", evaluate),
       cell("code", zips), cell("markdown", md_end)]

out = {"cells": new, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                  "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                  "language_info": {"name": "python"}},
       "nbformat": 4, "nbformat_minor": 0}
json.dump(out, open(DST, "w"), indent=1)
print("wrote", DST, os.path.getsize(DST), "bytes,", len(new), "cells")
