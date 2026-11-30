# adapter/

Weights live in releases and on Kaggle, not in git.

- Kaggle: vectolith/ash-prime-adapter-v2
- Release: see the Releases tab of this repo (tags v1-run42, v2-vllm)

Fetch + verify: python scripts/fetch_adapter.py --out ./adapter

Expected files: adapter_config.json, adapter_model.safetensors, tokenizer files.
SHA256SUMS.txt is written next to the weights on every upload.
