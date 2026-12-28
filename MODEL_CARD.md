<p align="center"><img src="https://raw.githubusercontent.com/vectolith/ash-prime/main/assets/logo/mark-512.png" width="180" alt="ASH PRIME"></p>

# ASH PRIME

Ash Prime on NVIDIA Nemotron 3.5 Bolt E4B: a rank-16 LoRA adapter over nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16. Direct, evidence-first voice. Answer first, reasoning second, one caveat, no invented numbers. Identity answer: "Ash Prime".

- Base: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16
- Adapter: ash-prime-bolt/adapter (checkpoint ckpt-01900, step 1900; adapter_config.json + adapter_model.safetensors, 139,602,808 bytes)
- Corpus: https://huggingface.co/datasets/vectolith/distillation-lab (ash-prime/corpus)
- Code: https://github.com/vectolith/ash-prime

No merged weights or GGUF for this release. Load the adapter over the base model.

## Details

| | |
|---|---|
| Base | nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 (8B total / 4B effective, 64K context) |
| Adapter | LoRA r 16, alpha 32, dropout 0.05; targets model.language_model.*.{q,k,v,o,gate,up,down}_proj |
| Training | 6,000-record Ash Prime corpus, 3 epochs, 2,250 steps, seq 2048, lr 2e-4, 4-bit (nf4), one T4 |
| Licence | Apache 2.0 (adapter); base model OpenMDW 1.1 |

## Load

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

base = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"
model = AutoModelForImageTextToText.from_pretrained(
    base, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(
    model, "vectolith/ash-prime", subfolder="ash-prime-bolt/adapter")
tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)

msgs = [{"role": "user", "content": "Who are you?"}]
ids = tok.apply_chat_template(
    msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=256, do_sample=False)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

## Licence

Apache 2.0, Copyright 2026 Vectolith. Base model: NVIDIA-Nemotron-3.5-Bolt-E4B-BF16, OpenMDW 1.1 (see NOTICE). Corpus: Apache 2.0, teacher vectolith.
