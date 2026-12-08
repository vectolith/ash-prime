---
base_model: Qwen/Qwen3-8B
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
language:
- en
tags:
- base_model:adapter:Qwen/Qwen3-8B
- lora
- peft
- transformers
- llama.cpp
- ash-prime
---

<p align="center"><img src="./mark-512.png" width="180" alt="ASH PRIME"></p>

# ASH PRIME

ASH PRIME v0.1.0. A rank-16 LoRA adapter (174.7 MB) trained for a direct, evidence-first
assistant voice: answer first, reasoning second, one caveat that changes the decision, no
invented numbers. It answers identity questions with "Ash Prime".

Weights: this repo root (adapter_config.json + adapter_model.safetensors), sha256
3cc6820ab1ee3488a849fa436b204e5e81ddaaef1c33207789f0a033ca51d920. The same directory is
attached to the GitHub release https://github.com/vectolith/ash-prime/releases/tag/ash-prime-v0.1.0.

- Release notes and eval: https://github.com/vectolith/ash-prime
- Pipeline and teacher choice: https://github.com/vectolith/distillation-lab

## Files

| Path | What |
|---|---|
| adapter_model.safetensors | v0.1.0 weights, 174,655,536 bytes, sha256 3cc6820a… |
| adapter_config.json | peft config: r16, alpha 32, dropout 0.05, 7 projection modules, CAUSAL_LM |
| tokenizer.json / tokenizer_config.json | tokenizer, taken unchanged from the base |
| chat_template.jinja | chat template used in training |
| 4b-legacy/ | earlier 4B run (beta-2.0.0), kept for compatibility - not part of v0.1.0, different base |
| checkpoints/8b/ckpt-01260, 01270, 01275 | last three training checkpoints, adapter + optimizer + state.json |
| checkpoints/8b/train_log.jsonl, run.log | full training log, 130 rows |
| ash-prime.json | release metadata (tag, adapter digest, size) |

## Quickstart

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218",
        torch_dtype="float16", device_map="auto")
    model = PeftModel.from_pretrained(base, "vectolith/ash-prime")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

llama.cpp: convert the adapter yourself, this repo ships no GGUF for v0.1.0.

    python3 convert_lora_to_gguf.py vectolith/ash-prime --outfile ash-prime-lora-f16.gguf
    llama-server -m Qwen3-8B-Q4_K_M.gguf --lora-scaled ash-prime-lora-f16.gguf:1.0 \
      --host 127.0.0.1 --port 8080 --jinja

## Training

Full identity corpus, one run, no restarts inside the run.

| | |
|---|---|
| Base | Qwen/Qwen3-8B, pinned commit b968826d9c46dd6066d109eabc6255188de91218 (Qwen3-8B-Instruct-2507 release) |
| Corpus | training/identity-v2-sft.jsonl, 1700 records |
| Epochs | 3.0 |
| Steps | 1275 of 1275, finished |
| Batch | 4 x grad_accum 2 (effective 8) |
| Max sequence | 1024 |
| Learning rate | 1e-4, 10 warmup steps |
| Precision | fp16 on a single Colab T4 |
| Seed | 1337 |
| Wall clock | 28,644 s (477 min) |
| Loss | 5.3877 at step 1, 0.00015 at step 1275; last 20 logged steps average 0.0742 |

Loss this low on a small identity corpus means the identity layer is saturated, not that the
model is generally good. Judge it on behaviour, not on the loss curve.

## Checkpoints

Trained in Colab, so weights were synced every 10 steps in case the VM was reclaimed. After the
run finished the release was rebuilt from the final checkpoint and verified, and the intermediate
zips were pruned: 130 checkpoints and 63.4 GB removed. What remains is ckpt-01260, ckpt-01270
and ckpt-01275 with their optimizer states, plus the complete training log, so the last ~30 steps
can be resumed or audited without redoing the run.

## Evaluation

No benchmark score is claimed. The transcript in eval/run42-outputs.json has no rubric grades, and
the v2 grading described in eval/GRADING.md has not been run.

Known behaviour to check before shipping it anywhere: on an under-specified question it can ask a
clarifying question instead of committing to an answer.

## Limits

- Identity and style adapter. It does not add knowledge, and it does not fix the base model's
  reasoning or factual errors.
- Trained on English records only.
- 1024-token training sequences: do not assume long-context behaviour carries over.
- Safety behaviour is inherited from the base model, unchanged by this adapter.

## Provenance

- Base: Qwen/Qwen3-8B (Apache-2.0). Attribution in NOTICE must travel with any redistribution,
  including merged or GGUF conversions. The 4b-legacy/ folder is a derivative of
  Qwen/Qwen3-4B-Instruct-2507, not of the 8B base.
- Pipeline and teacher choice: github.com/vectolith/distillation-lab
- Release, eval and scripts: github.com/vectolith/ash-prime
- Corpus license: unset. Check each teacher in training/manifest.json before redistributing the
  records themselves.
