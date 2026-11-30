# ASH PRIME

A QLoRA adapter for **Qwen/Qwen3-4B-Instruct-2507** (Apache-2.0), trained to be a direct,
honest assistant for agent work: answer first, reasoning second, one meaningful caveat,
no invented numbers.

This repo holds the card, the training metrics, the eval transcript and the load/fetch
scripts. Adapter weights are attached to releases and mirrored as a Kaggle dataset.

## Versions

| Version | Corpus | Base | Records | Epochs | Steps | Train loss | Trained |
|---|---|---|---|---|---|---|---|
| v1 (run42) | 5 small teachers, Colab T4 | Qwen3-4B-Instruct-2507 | 324 | 2 | 82 | 0.8967 | 2026-11-29, 559.8 s |
| v2 | one large vLLM teacher, Kaggle 2x T4 | Qwen3-4B-Instruct-2507 | 1350 target | 2 | - | - | pending |

v1 numbers come from training/manifest.json (real: 559.8 s train, global_step 82,
train_loss 0.8966983469521127, seed 11, lr 1.5e-4, r16/alpha32/dropout 0.05).

## Eval status - read this before quoting a score

- eval/run42-outputs.json holds the 30 responses generated in run42. No rubric scores were
  recorded for them, so **no accuracy number is claimed**.
- Known defect from run42: the model tends to answer a question with a follow-up question
  (asking the user to clarify instead of committing to an answer). The eval script in
  distillation-lab flags this mechanically as ends_with_question / opens_with_question
  before any human reading.
- v2 grading is done by the assistant reading all 30 responses item by item; the verdicts
  land in eval/v2-grades.json here, per criterion, with the verbatim justification.

## Load

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507",
                                                torch_dtype="float16", device_map="auto")
    model = PeftModel.from_pretrained(base, "path/to/adapter")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")

System prompt used in training (see training/ for the exact records):

    You are a direct, competent assistant. Answer the question that was asked. Lead with
    the answer, then the reasoning that matters, then the one caveat that changes the
    decision. No preamble, no filler, no lists of generic advice. If the facts are
    insufficient, say what is missing and what you can still conclude. Never invent
    numbers, sources or completions.

## Get the weights

    python scripts/fetch_adapter.py --out ./adapter

That pulls the Kaggle dataset (vectolith/ash-prime-adapter-v2, or the run42 one referenced
in training/manifest.json) and verifies SHA-256 before unpacking.

## Provenance

- Pipeline, teacher choice, seed bank: https://github.com/vectolith/distillation-lab
- Run42 archive: distillation-lab/runs/run42-colab/
- Base model license: Apache-2.0 (Qwen3-4B-Instruct-2507). Keep that notice with any
  redistribution.
