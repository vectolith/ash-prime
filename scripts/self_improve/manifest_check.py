#!/usr/bin/env python3
"""manifest_check.py - verify a distillation-lab corpus manifest and shards."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--expect-total", type=int, default=0)
    ap.add_argument("--expect-source", action="append", default=[], help="name=count")
    args = ap.parse_args()

    corpus = Path(args.corpus_dir)
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    shard_records = 0
    sources = {}
    for path in sorted(corpus.glob("corpus-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            shard_records += 1
            sources[rec.get("source")] = sources.get(rec.get("source"), 0) + 1
            body = rec.get("response")
            if body is None and "messages" in rec:
                body = rec["messages"][-1]["content"]
            if rec.get("response_sha256") != hashlib.sha256(body.encode("utf-8")).hexdigest():
                raise SystemExit(f"bad response_sha256 in {path.name} seed {rec.get('seed_id')}")
    out = {"manifest_total": manifest.get("total_records"), "manifest_train": manifest.get("train_records"),
           "manifest_holdout": manifest.get("holdout_records"), "manifest_shards": manifest.get("shards"),
           "manifest_sources": manifest.get("sources"), "shard_records": shard_records,
           "shard_sources": sources}
    print(json.dumps(out, indent=2))
    if manifest.get("holdout_records") != 0:
        raise SystemExit("holdout_records is not 0")
    if shard_records != manifest.get("total_records"):
        raise SystemExit("shard record count does not match manifest total")
    if sources != manifest.get("sources"):
        raise SystemExit("shard source counts do not match manifest sources")
    if args.expect_total and manifest.get("total_records") != args.expect_total:
        raise SystemExit(f"total {manifest.get('total_records')} != expected {args.expect_total}")
    for item in args.expect_source:
        name, _, count = item.partition("=")
        if int(sources.get(name, 0)) != int(count):
            raise SystemExit(f"source {name} = {sources.get(name, 0)}, expected {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
