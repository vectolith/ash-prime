#!/usr/bin/env bash
# Foreground Ash Prime server, meant to run inside a long-lived job so it persists.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd /home/sprite/work/ash-prime-serve
exec ./llama.cpp/build/bin/llama-server \
  -m models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --lora-scaled "$HERE/../gguf/beta-1.0.0-lora-f16.gguf":0.0,"$HERE/../gguf/beta-2.0.0-lora-f16.gguf":1.0 \
  --chat-template-file "$HERE/ash-template.jinja" \
  --alias ash-prime \
  --host 127.0.0.1 --port 8080 -c 8192 -np 4 -t 2 -tb 2 --jinja --no-ui
