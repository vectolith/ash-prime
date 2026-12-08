#!/usr/bin/env python3
"""Append verified training metrics from the run's train_log/run.log into the release notes."""
import json, os, re, subprocess, sys, pathlib

HF_REPO = "vectolith/ash-prime"
NOTES = "RELEASE_NOTES_v0.1.0.md"


def fetch(path: str) -> str:
    local = pathlib.Path("build/hf") / path
    if local.is_file():
        return local.read_text()
    out = subprocess.run(["hf", "download", HF_REPO, path, "--repo-type", "model",
                          "--local-dir", "build/hf", "--quiet"],
                         capture_output=True, text=True)
    if out.returncode != 0 or not local.is_file():
        raise SystemExit(f"cannot read {path}: {out.stderr.strip()[:200]}")
    return local.read_text()


def main() -> int:
    rows = []
    for line in fetch("checkpoints/8b/train_log.jsonl").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    rows = [r for r in rows if isinstance(r.get("loss"), (int, float))]
    if not rows:
        raise SystemExit("train_log.jsonl has no loss rows")
    tail = rows[-20:]
    avg20 = sum(r["loss"] for r in tail) / len(tail)
    first = rows[0]
    text = fetch("checkpoints/8b/run.log")
    steps = [int(m) for m in re.findall(r"step (\d+)/", text)]
    last_step = max(steps) if steps else rows[-1].get("step")

    block = (
        f"- steps logged: {len(rows)}, last step {last_step}/1275\n"
        f"- first logged loss: {first['loss']:.4f} (step {first.get('step')})\n"
        f"- final logged loss: {rows[-1]['loss']:.6f} (step {rows[-1].get('step')})\n"
        f"- mean loss over last 20 logged steps: {avg20:.6f}\n"
    )
    p = pathlib.Path(NOTES)
    body = p.read_text()
    marker = "<!-- METRICS -->"
    body = (body.split(marker)[0] + marker + "\n\n" + block) if marker in body else body + "\n" + block
    p.write_text(body)
    print(block.strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
