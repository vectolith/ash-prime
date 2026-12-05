# GGUF conversions

Both published release adapters, converted with llama.cpp `convert_lora_to_gguf.py --outtype f16`
against a Qwen3-4B-Instruct-2507 base config. 504 tensors each, 66.1 MB before writing, 64 MB on disk.

Do not use an adapter from the artifacts repo as a stand-in for a release. The digests differ.

## Files

| File | Source release | Release asset sha256 |
|---|---|---|
| beta-1.0.0-lora-f16.gguf | beta-1.0.0 | `ac1f77b8…688d4e7` |
| beta-2.0.0-lora-f16.gguf | beta-2.0.0 | `38d1c3b3…96e61cb2` |

## Use

    llama-server -m Qwen3-4B-Instruct-2507-Q4_K_M.gguf --lora-scaled beta-2.0.0-lora-f16.gguf:1.0

Load at 1.0 in the flag. A bare --lora registers the adapter at scale 0.0, which is the base model.

Base weights are not in this repo; they come from Qwen/Qwen3-4B-Instruct-2507.
