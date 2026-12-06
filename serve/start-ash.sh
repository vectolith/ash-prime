#!/usr/bin/env bash
# Serve the published ASH PRIME release weights through llama.cpp on :8080.
# Both GGUF adapters load at once; beta-2.0.0 is on, beta-1.0.0 parked at 0.0.
# One comma-separated --lora-scaled flag: llama.cpp silently ignores a repeated one.
# -t 2 per slot x -np 4 = 8 threads, matching nproc. -t 8 with 4 slots (32 threads) thrashed and dropped to 0.7 tok/s.
# -np 4 gives four slots so a batch of trials runs in parallel instead of serially.
# ash-template.jinja injects the Ash Prime identity as the default system message;
# a caller that sends its own system message overrides it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SERVE=/home/sprite/work/ash-prime-serve
cd "$SERVE"

MODEL=models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
B1="$HERE/../gguf/beta-1.0.0-lora-f16.gguf"
B2="$HERE/../gguf/beta-2.0.0-lora-f16.gguf"

for f in "$MODEL" "$B1" "$B2" "$HERE/ash-template.jinja"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done

pkill -f "llama-server -m" 2>/dev/null || true
sleep 3

setsid nohup ./llama.cpp/build/bin/llama-server \
  -m "$MODEL" \
  --lora-scaled "$B1":0.0,"$B2":1.0 \
  --chat-template-file "$HERE/ash-template.jinja" \
  --alias ash-prime \
  --host 127.0.0.1 --port 8080 -c 8192 -np 4 -t 8 -tb 8 --jinja --no-ui \
  > server.log 2>&1 < /dev/null &

for i in $(seq 1 60); do
  if curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null 2>&1; then
    echo "ready on :8080"
    curl -s http://127.0.0.1:8080/lora-adapters
    echo
    exit 0
  fi
  sleep 2
done
echo "server did not become healthy, see server.log" >&2
exit 1
