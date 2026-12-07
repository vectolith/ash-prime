#!/usr/bin/env python3
"""train_v6 = v5 with identity-v2 corpus + more capacity and epochs."""
import base64, gzip, json, re, sys
from pathlib import Path

T = Path(__file__).resolve().parent
src = (T / "train_v5.py").read_text()

m = re.search(r'BUNDLE_B64 = """\n(.*?)\n"""', src, re.S)
if not m:
    sys.exit("no bundle found")
bundle = json.loads(gzip.decompress(base64.b64decode(m.group(1))).decode())
print("before: identity", len(bundle["identity"]),
      "system-prompted", sum(1 for r in bundle["identity"] if r["messages"][0]["role"] == "system"))

bundle["identity"] = [json.loads(l) for l in open(T / "identity-v2-sft.jsonl")]
print("after : identity", len(bundle["identity"]),
      "system-prompted", sum(1 for r in bundle["identity"] if r["messages"][0]["role"] == "system"))

new_b64 = base64.b64encode(gzip.compress(json.dumps(bundle).encode(), 9)).decode()
out = src[:m.start(1)] + new_b64 + src[m.end(1):]

edits = [
    ("r=16, lora_alpha=32,", "r=32, lora_alpha=64,"),
    ("num_train_epochs=2,", "num_train_epochs=3,"),
    ("learning_rate=1e-4,", "learning_rate=5e-5,"),
    ('warmup_ratio=0.03,', 'warmup_ratio=0.05,'),
    ('_want["warmup_steps"] = max(1, int(0.03 * 2 * len(ds) / 8))',
     '_want["warmup_steps"] = max(1, int(0.05 * 3 * len(ds) / 8))'),
]
for old, new in edits:
    if old not in out:
        sys.exit(f"missing: {old}")
    out = out.replace(old, new)

(T / "train_v6.py").write_text(out)
print("wrote train_v6.py", len(out), "bytes")
