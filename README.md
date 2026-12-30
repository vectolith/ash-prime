<p align="center"><img src="https://raw.githubusercontent.com/vectolith/ash-prime/main/assets/logo/mark-512.png" width="180" alt="ASH PRIME"></p>

# ASH PRIME

Ash Prime on NVIDIA Nemotron 3.5 Bolt E4B: a rank-16 LoRA adapter over nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16. Direct, evidence-first voice. Answer first, reasoning second, one caveat, no invented numbers. Identity answer: "Ash Prime".

- Base: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16
- Adapter: `ash-prime-bolt/adapter`
- GGUF: https://huggingface.co/vectolith/ash-prime-GGUF
- Corpus: https://huggingface.co/datasets/vectolith/distillation-lab (ash-prime/corpus)
- Code: https://github.com/vectolith/ash-prime

## Details

| | |
|---|---|
| Base | nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 (8B total / 4B effective, 64K context) |
| Adapter | LoRA r 16, alpha 32, dropout 0.05; targets model.language_model.*.{q,k,v,o,gate,up,down}_proj |
| Training | 6,000-record Ash Prime corpus, 3 epochs, seq 2048, lr 2e-4, 4-bit (nf4), one T4 |
| Eval | 44/56 on the Ash Prime eval set |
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
tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
```

GGUF quantizations (Q4_K_M / Q5_K_M / Q8_0) for llama.cpp and Ollama are in [vectolith/ash-prime-GGUF](https://huggingface.co/vectolith/ash-prime-GGUF).
