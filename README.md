# ASH PRIME

<p align="center"><img src="https://huggingface.co/vectolith/ash-prime/resolve/main/mark-512.png" width="160" alt="ASH PRIME logo"></p>

Qwen3-8B with a rank-16 LoRA adapter: direct, evidence-first voice. Answer first, reasoning second, one caveat, no invented numbers. Identity answer: "Ash Prime".

- Model card and weights: https://huggingface.co/vectolith/ash-prime
- GGUF: https://huggingface.co/vectolith/ash-prime-GGUF
- Corpus, eval, pipeline: https://github.com/vectolith/distillation-lab (ash-prime/)
- Release: https://github.com/vectolith/ash-prime/releases/tag/ash-prime-v0.1.0

## Details

| | |
|---|---|
| Base | Qwen/Qwen3-8B, revision b968826 |
| Adapter | LoRA r 16, alpha 32, dropout 0.05, 7 projection modules, CAUSAL_LM |
| Training | 1700 records, 3 epochs, 1275 steps, seq 1024, lr 1e-4, fp16, one T4, 28,644 s |
| Eval | 20/30 on the 30-item rubric (eval/v2-grades.json) |
| Licence | Apache 2.0, Copyright 2026 Vectolith |

## Load

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", revision="b968826",
                                                torch_dtype="float16", device_map="auto")
    model = PeftModel.from_pretrained(base, "vectolith/ash-prime")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

## Layout

    adapter/    config, tokenizer config, chat template (no weights)
    training/   v0.1.1 SFT data, train scripts, Bolt scripts (training/bolt/)
    eval/       grading protocol, transcripts, grades
    scripts/    publish, stage, verify, fetch, tables
    serve/      llama-server script and template
    gguf/       beta LoRA GGUFs

## Licence

Apache License 2.0. Base model Qwen/Qwen3-8B Copyright Alibaba Group Holding Limited, Apache 2.0 (see NOTICE). Corpus: Apache 2.0, teacher vectolith.
