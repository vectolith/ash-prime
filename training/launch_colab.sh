#!/bin/bash
set -u
echo "[launch] killing strays"
pkill -9 -f "train_[v]5.py" || true
pkill -9 -f "run_[c]olab.py" || true
pkill -9 -f "once_[r]unner.py" || true
sleep 8
cd /content
rm -rf ash-prime ckpt run.log once_runner.py
echo "[launch] downloading runner"
curl -sL -H "Authorization: token ${GITHUB_TOKEN}" -H "Accept: application/vnd.github.raw" "https://api.github.com/repos/vectolith/ash-prime/contents/training/run_colab.py?ref=train/identity-v1" -o once_runner.py
wc -c once_runner.py
python -c "import ast;ast.parse(open('once_runner.py').read());print('syntax ok')" || exit 1
echo "[launch] gpu before: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
GITHUB_TOKEN=${GITHUB_TOKEN} HF_TOKEN=${HF_TOKEN} ASH_NO_DRIVE=1 nohup python -u once_runner.py > /content/run.log 2>&1 &
sleep 20
echo "[launch] procs: $(ps -eo cmd | grep -c '[o]nce_runner.py')"
echo "[launch] gpu after: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
tail -n 5 /content/run.log
