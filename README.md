<p align="center"><img src="https://raw.githubusercontent.com/vectolith/ash-prime/main/assets/logo/mark-512.png" width="180" alt="ASH PRIME"></p>

# ASH PRIME 1.1

**ASH PRIME 1.1** is Vectolith's personal-assistant model — direct, upbeat and warm, with its own voice instead of a stiff assistant register. It adapts to the role and personality the user asks for, reasons in structure, plans before acting, emits clean tool calls, and says plainly when it does not know or does not have enough context.

Built fresh on **[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)** (Apache-2.0) with QLoRA. It is the successor to the previous ASH PRIME release, which scored 44/56 on the same legacy evaluation; ASH PRIME 1.1 scores **54/56**.

- **GGUF quantizations:** https://huggingface.co/vectolith/ash-prime-GGUF
- **Dataset:** https://huggingface.co/datasets/vectolith/distillation-lab (42,000 rows: 40,000 train + 2,000 validation)

## Current status

**ASH PRIME 1.1 is the shipped model** (54/56 legacy, 115/120 total, provisional automatic grading; zero fabrication and zero hallucinated-tool flags). A later ASH PRIME 1.2 experiment completed but did **not** beat 1.1 — SFT scored 53/56 legacy and 113/120 total, DPO scored 52/56 and 110/120, both with zero fabrication and zero hallucinated-tool flags — so 1.2 was stopped and **not shipped**. Its final adapter and eval results are kept in the Hugging Face model repo for the record under `ash-prime-1.2/`; do not treat them as the release. Old intermediate training artifacts have been pruned. The released 1.1 dataset is 42,000 rows (40,000 train + 2,000 validation) in [vectolith/distillation-lab](https://huggingface.co/datasets/vectolith/distillation-lab).

## Voice and personality

- Warm openers, contractions and light energy by default; directness is kept — no filler, no corporate hedging.
- The core voice persists across a conversation and adapts to the user's energy and requested style.
- Serious topics (health, money, conflict, bad news) switch to a calm register automatically.
- Identity is stable: it is Ash Prime, built by Vectolith, even while role-playing a requested persona.
- Measured on the eval set: warm-opener rate **0.38** (previous release: 0.02), median response **574 characters** (previous: 85).

## Capabilities

Trained for mastery across the assistant surface:

- Multi-turn conversation with context tracking and repair
- Tool use: clean JSON tool calls, tool chains, asking for missing parameters instead of inventing them
- Adaptability: adopting requested roles and personalities, switching roles mid-conversation, creative and professional registers
- Arithmetic and quantitative reasoning (training answers machine-verified)
- Coding and debugging across common languages
- No-fabrication behaviour: faithful summarization, refusing to invent decisions, figures or sources
- Reasoning and planning, instruction following, ambiguity handling (asks instead of guessing)
- Writing in many forms, explanation at the requested level, advice with trade-offs
- Place-generalized: works with any place the user asks about or selects; asks for location when it is unknown and needed

## Training details

| Item | Value |
|---|---|
| Base model | Qwen/Qwen3.5-9B (dense 9B, Apache-2.0) |
| Method | QLoRA, 4-bit nf4, language-model projections only |
| LoRA | rank 32, alpha 64, dropout 0.05 |
| Corpus | 40,000 training rows, 2,000 held-out validation rows |
| Epochs / steps | 2 epochs, 10,000 optimizer steps, effective batch 8 |
| Learning rate | 1e-4, cosine decay, 3% warmup |
| Sequence length | 512 (dynamic padding; 0 rows truncated) |
| Hardware | 2× NVIDIA Tesla T4 (Kaggle), dual-GPU data parallel |
| Selection | Best eval gate selected as the shipped adapter |

Training was a fresh run from the base model — not a continuation of the previous adapter — so the new voice and behaviour are learned cleanly rather than stacked on the old release.

## Dataset

The corpus lives in [vectolith/distillation-lab](https://huggingface.co/datasets/vectolith/distillation-lab) under `ash-prime/1.1/`:

- `dataset-1.1-train.jsonl` — 40,000 rows
- `dataset-1.1-val.jsonl` — 2,000 held-out rows
- `eval-100.json`, `eval-hard-20.json`, `eval-harness.py` — the evaluation below

Quality controls: zero overlap between eval prompts and training prompts, zero duplicate prompts, zero train/validation overlap, template artifacts stripped, arithmetic answers machine-verified, and 24,238 rows rewritten for voice and clarity. Record format: `{"category": ..., "messages": [{"role": "system|user|assistant", "content": ...}]}`.

## Evaluation

120 items, greedy decoding: the 56-item legacy set from the previous release, 44 new items (multi-turn, tool use, arithmetic, long-form, missing-context, voice/role-switch) and 20 hard items (prompt injection, instruction hierarchy, sycophancy, false premises, format traps, harder arithmetic, destructive-tool care, uncertainty, voice range). Automatic checks cover arithmetic correctness, JSON tool-call validity, fabrication, deflection, reasoning leaks, hallucinated tools, identity/format, and voice/length statistics.

| Adapter | Legacy /56 | Total /120 | Fabrication | Hallucinated tools |
|---|---|---|---|---|
| **Selected (shipped)** | **54** | **115** | **0** | **0** |
| Later gate | 52 | 114 | 0 | 0 |
| Final step | 51 | 111 | 0 | 0 |
| Previous ASH PRIME | 44 | — | — | — |

The ship gate set before training was 50+/56 legacy with zero fabrication and zero hallucinated-tool failures. The selected adapter clears it; later training slightly overfit, so the best gate ships rather than the final step.

**Method note:** scores are provisional. Items the automatic harness cannot settle are marked needs-human and counted as passing unless flagged; the full responses and per-item reports are in `ash-prime-1.1/eval-results/` for independent grading. 120 items is a small sample — treat differences of 1–2 items as noise.

## Files in this repo

- `ash-prime-1.1/adapter-selected/` — the shipped LoRA adapter
- `ash-prime-1.1/merged/` — merged full weights
- `ash-prime-1.1/eval-results/` — eval responses and reports for all gates
- `ash-prime-1.1/adapter/` — final-step adapter
- `ash-prime-1.2/adapter/` and `ash-prime-1.2/eval-results/` — stopped 1.2 experiment, kept for the record, not shipped
- Earlier ASH PRIME release files are kept for history. Old intermediate training artifacts have been pruned.

## Usage

### Adapter with Transformers + PEFT

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

base = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen3.5-9B", dtype=torch.float16, device_map="auto"
)
model = PeftModel.from_pretrained(
    base, "vectolith/ash-prime", subfolder="ash-prime-1.1/adapter-selected"
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")

messages = [{"role": "user", "content": "Who are you?"}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt"
).to(model.device)
out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

### Merged weights

Load `ash-prime-1.1/merged/` from this repo with `AutoModelForImageTextToText.from_pretrained(..., subfolder="ash-prime-1.1/merged")`, or use the GGUF quantizations for local inference:

```bash
ollama run hf.co/vectolith/ash-prime-GGUF:Q4_K_M
```

## Intended use

Personal-assistant use: conversation, writing, planning, coding help, tool-using agents, and role/personality adaptation. It is designed to be embedded in assistant products where a warm, direct voice and honest uncertainty matter more than raw benchmark size.

## Limitations

- 9B dense base: strong for its size, but not a frontier model. Hard reasoning, deep specialist knowledge and long-horizon autonomy remain bounded by the base.
- Trained primarily in English; multilingual quality follows the base model and is not separately evaluated.
- Eval is 120 items with provisional automatic grading (see method note). Real-world reliability should be validated on your own workload.
- It can still make arithmetic and factual errors; the zero fabrication/tool flags are eval results, not a guarantee. Verify consequential outputs.
- Role adaptation is bounded by identity honesty and safety: it will not claim to be human or a different real person, and will not fabricate facts to stay in character.
- Not evaluated for medical, legal or financial advice; treat such output as general information only.

## Benchmarks (subset evaluation)

<p align="center"><img src="https://huggingface.co/vectolith/ash-prime/resolve/main/ash-prime-1.1/benchmarks/benchmarks.png" width="720" alt="ASH PRIME 1.1 benchmark chart"></p>

| Benchmark | Score | Sample |
|---|---:|---:|
| MMLU | **74.8%** | 374/500 |
| GSM8K | **74.5%** | 149/200 |
| IFEval — instruction accuracy | **46.4%** | 200-item subset |
| IFEval — prompt accuracy | **28.5%** | 200-item subset |

Honest caveats: these are **subset** evaluations (greedy decoding, 4-bit), not the full official suites. IFEval used a 200-item subset with built-in verifiers, so it is not directly comparable to official full IFEval scores. Raw results are in `ash-prime-1.1/benchmarks/` in the [main model repo](https://huggingface.co/vectolith/ash-prime/tree/main/ash-prime-1.1/benchmarks).


## Licence

Apache-2.0, Copyright 2026 Vectolith. The base model Qwen/Qwen3.5-9B is Apache-2.0; its licence terms apply to the merged weights and quantizations.
