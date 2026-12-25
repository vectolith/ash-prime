<p align="center"><img src="./mark-512.png" width="180" alt="ASH PRIME"></p>

# ASH PRIME

Qwen3-8B with a rank-16 LoRA adapter: direct, evidence-first voice. Answer first, reasoning second, one caveat, no invented numbers. Identity answer: "Ash Prime".

- Merged weights (bf16, 5 shards) at the repo root
- Adapter: adapter_config.json + adapter_model.safetensors (174,655,536 bytes)
- GGUF: https://huggingface.co/vectolith/ash-prime-GGUF
- Corpus: https://huggingface.co/datasets/vectolith/distillation-lab (ash-prime/corpus)
- Code: https://github.com/vectolith/ash-prime

## Details

| | |
|---|---|
| Base | Qwen/Qwen3-8B, revision b968826 (Instruct-2507) |
| Adapter | LoRA r 16, alpha 32, dropout 0.05, 7 projection modules |
| Training | 1700 records, 3 epochs, 1275 steps, seq 1024, lr 1e-4, fp16, one T4, 28,644 s |
| Eval | 20/30 on the 30-item rubric (eval/v2-grades.json) |
| Licence | Apache 2.0 |

## Quickstart

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("vectolith/ash-prime")
model = AutoModelForCausalLM.from_pretrained(
    "vectolith/ash-prime", torch_dtype="bfloat16", device_map="auto")

msgs = [{"role": "user", "content": "Who are you?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=256, do_sample=False)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

Ollama: `ollama run hf.co/vectolith/ash-prime-GGUF:Q4_K_M`

## Licence

Apache 2.0, Copyright 2026 vectolith. Base Qwen/Qwen3-8B Copyright Alibaba Group Holding Limited, Apache 2.0 (see NOTICE). Corpus: Apache 2.0, teacher vectolith.
