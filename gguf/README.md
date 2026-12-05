# GGUF conversion

ash-prime-lora-f16.gguf is the beta-2.0.0 adapter with the same tensors, converted to GGUF for llama.cpp. 504 tensors, F16, 64 MB. Nothing was merged or quantised: it is the LoRA itself, applied at runtime.

Verify it:

    sha256sum -c SHA256SUMS.txt

Base model, not included here (Apache-2.0, Qwen/Qwen3-4B-Instruct-2507):

    curl -L -o Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
      https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf

Run it (CPU is enough to prove it works):

    llama-server -m Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
      --lora gguf/ash-prime-lora-f16.gguf \
      --host 127.0.0.1 --port 8080 -c 4096 --jinja

The adapter can load at scale 0.0. Set it explicitly before trusting an answer:

    curl -X POST http://127.0.0.1:8080/lora-adapters \
      -H 'Content-Type: application/json' -d '[{"id":0,"scale":1.0}]'

Check it took: the same prompt at scale 1.0 and 0.0 gives different answers. Verified 2026-12-05 on CPU - on, "I am a large-scale language model, trained on a vast amount of text data..."; off, "I am an AI assistant designed to provide helpful, accurate, and respectful responses."

## What this is not

Converted and served once, on CPU, to prove the conversion loads and the adapter changes output. No quality run, no benchmark against the safetensors adapter, no merged model. Two limits worth knowing:

- The converter warns every LoRA tensor "cannot use buft 'CPU_REPACK', fallback to CPU". Harmless, but it means no repack speedup for adapter math.
- CPU throughput was about 11 tok/s on a 4B Q4_K_M. That is a plumbing number, not a serving number.

Converted with: llama.cpp convert_lora_to_gguf.py --base-model-id Qwen/Qwen3-4B-Instruct-2507 --outtype f16
