#!/usr/bin/env python3
"""Regenerate the Versions table in README.md from the run files.

Sources, in order of authority:
  training/v0.1.0-run.json -> v0.1.0 (written from checkpoints/8b/train_log.jsonl)
  training/manifest.json   -> beta 1.0.0 (ships inside that release)
  eval/metrics.json        -> beta 2.0.0 (carries run_id / release)

The table between <!-- gen:versions --> and <!-- end:gen:versions --> is
rewritten in place. Use --check in CI to fail when the README has drifted.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START = "<!-- gen:versions -->"
END = "<!-- end:gen:versions -->"


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def num(value, digits=4, suffix=""):
    if value is None:
        return "not recorded"
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def rows():
    v0 = load("training/v0.1.0-run.json")
    man = load("training/manifest.json")
    met = load("eval/metrics.json")

    v01 = {
        "version": v0["release"],
        "base": v0["base_model"],
        "records": v0["records"],
        "epochs": num(v0["epochs"]),
        "steps": v0["global_step"],
        "loss": f'{v0["loss_last20_mean"]:.4f} (last 20 mean)',
        "seconds": num(v0["train_seconds"], 1, " s"),
        "finished": v0.get("finished_at") or "not recorded",
    }
    v1 = {
        "version": "beta 1.0.0",
        "base": man["foundation"],
        "records": man["records"],
        "epochs": num(man["epochs"]),
        "steps": man["trainer_state"]["global_step"],
        "loss": num(man["train_loss"]),
        "seconds": num(man["train_seconds"], 1, " s"),
        "finished": man.get("finished_at") or "not recorded",
    }
    v2 = {
        "version": met.get("release", "beta 2.0.0"),
        "base": met["base_model"],
        "records": met.get("records_total", met["train_records"] + met["holdout_records"]),
        "epochs": num(met["epochs"]),
        "steps": met["global_step"],
        "loss": num(met["train_loss"]),
        "seconds": num(met["train_seconds"], 1, " s"),
        "finished": met.get("finished_at") or "not recorded",
    }

    head = ["| Version | Base | Records | Epochs | Steps | Train loss | Train time | Run finished |",
            "|---|---|---|---|---|---|---|---|"]
    body = ["| {version} | {base} | {records} | {epochs} | {steps} | {loss} | {seconds} | {finished} |".format(**r)
            for r in (v01, v1, v2)]
    return "\n".join(head + body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 if README is out of date")
    args = ap.parse_args()

    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        print(f"README.md is missing {START} / {END}", file=sys.stderr)
        return 1

    pre, rest = text.split(START, 1)
    _, post = rest.split(END, 1)
    new = f"{pre}{START}\n{rows()}\n{END}{post}"

    if new == text:
        print("README.md up to date")
        return 0
    if args.check:
        print("README.md table is stale - run scripts/gen_tables.py", file=sys.stderr)
        return 1
    path.write_text(new, encoding="utf-8")
    print("README.md table regenerated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
