#!/usr/bin/env bash
# Start Ash Prime (Qwen3-4B-Instruct-2507 + ash-prime LoRA at scale 1.0) on :8080.
set -euo pipefail
cd /home/sprite/work/ash-prime-serve
pkill -f "llama-server -m" 2>/dev/null || true
sleep 2
nohup ./llama.cpp/build/bin/llama-server \
  -m models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --lora-scaled models/ash-prime-lora-f16.gguf:1.0 \
  --port 8080 -c 2048 -t 8 --no-webui \
  > server.log 2>&1 &
echo "started pid $!"
