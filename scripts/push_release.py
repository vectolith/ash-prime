#!/usr/bin/env python3
"""Publish the ASH PRIME v0.1.0 adapter to the model hub as one release.

Forked from work/code/push_adapters.py (v9). Three things changed, because v0.1.0
is a single tagged release and not a series of epoch checkpoints:

  1. One fixed path at the repo root instead of epoch-N/. The repo is the release.
  2. create_repo(private=False). v0.1.0 is public; a private repo returns 404 for
     every loader that is not us.
  3. The token is resolved from HF_TOKEN, then ~/.env, then the hf cache, and the
     script names the source. Auth is proven with whoami before anything else, so
     a bad token dies at once instead of after a 174 MB upload.

Kept from v9 because it is the part that actually protects the release: nothing
prints success without reading the file list back from the hub, and the sha256 of
the adapter on the hub must match the sha256 of the local file.

Usage:
    push_release.py --adapter-dir build/final/out            # dry run, no writes
    push_release.py --adapter-dir build/final/out --push     # upload, verify, tag
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import traceback

REPO_ID = "vectolith/ash-prime"
REPO_TYPE = "model"
TITLE = "ASH PRIME v0.1.0"
RELEASE = "v0.1.0"
TAG = "ash-prime-v0.1.0"

ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"]
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "tokenizer.model",
    "merged_vocab.json",
    "vocab.json",
]

CODE = chr(96)
FENCE = CODE * 3


def resolve_hf_token() -> tuple[str, str]:
    value = (os.environ.get("HF_TOKEN") or "").strip()
    if value:
        return value, "environment"

    env_file = os.path.expanduser("~/.env")
    if os.path.isfile(env_file):
        with open(env_file, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("export "):
                    line = line[len("export "):]
                if not line.startswith("HF_TOKEN="):
                    continue
                candidate = line.split("=", 1)[1].strip().strip("\"'")
                if candidate:
                    return candidate, "~/.env"

    try:
        from huggingface_hub import get_token

        cached = (get_token() or "").strip()
        if cached:
            return cached, "hf cache"
    except Exception:  # noqa: BLE001
        pass

    raise RuntimeError(
        "no Hugging Face token found: set HF_TOKEN, or add HF_TOKEN=... to ~/.env"
    )


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def read_adapter_config(adapter_dir: str) -> dict:
    path = os.path.join(adapter_dir, "adapter_config.json")
    if not os.path.isfile(path):
        raise RuntimeError("adapter_config.json missing in " + adapter_dir)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def describe_lora(config: dict) -> dict:
    return {
        "r": config.get("r"),
        "alpha": config.get("lora_alpha"),
        "dropout": config.get("lora_dropout"),
        "target_modules": config.get("target_modules"),
        "peft_type": config.get("peft_type"),
        "peft_version": config.get("peft_version"),
    }


def stage_release(adapter_dir: str, release: dict, hide_base: bool) -> str:
    if not os.path.isdir(adapter_dir):
        raise RuntimeError("adapter directory missing: " + adapter_dir)

    staged = tempfile.mkdtemp(prefix="ash-release-")
    copied = []

    for name in ADAPTER_FILES:
        source = os.path.join(adapter_dir, name)
        if os.path.isfile(source):
            shutil.copy(source, os.path.join(staged, name))
            copied.append(name)
    if "adapter_model.safetensors" not in copied:
        raise RuntimeError("adapter_model.safetensors not found in " + adapter_dir)

    for name in TOKENIZER_FILES:
        source = os.path.join(adapter_dir, name)
        if os.path.isfile(source):
            shutil.copy(source, os.path.join(staged, name))
            copied.append(name)

    digests = {name: sha256_file(os.path.join(staged, name)) for name in copied}
    manifest = dict(release)
    manifest["files"] = digests
    manifest["adapter_sha256"] = digests.get("adapter_model.safetensors")
    manifest["adapter_bytes"] = os.path.getsize(
        os.path.join(staged, "adapter_model.safetensors")
    )
    if hide_base:
        manifest.pop("base_model", None)

    with open(os.path.join(staged, "release.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")

    return staged


def verify_upload(api, repo_id: str, staged: str, digests: dict) -> list[str]:
    """Read the hub back and compare every file's size, then its sha256."""
    try:
        entries = list(
            api.list_repo_tree(
                repo_id=repo_id, repo_type=REPO_TYPE, recursive=True, files_metadata=True
            )
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("verification listing failed: " + str(exc)) from exc

    remote = {entry.path: entry for entry in entries if hasattr(entry, "size")}
    problems = []

    for name, local_sha in digests.items():
        entry = remote.get(name)
        if entry is None:
            problems.append(name + ": not present on the hub")
            continue
        local_size = os.path.getsize(os.path.join(staged, name))
        if entry.size != local_size:
            problems.append("%s: size %s != local %s" % (name, entry.size, local_size))
            continue
        lfs = getattr(entry, "lfs", None)
        if isinstance(lfs, dict):
            remote_sha = lfs.get("sha256")
        else:
            remote_sha = getattr(lfs, "sha256", None) if lfs is not None else None
        if remote_sha and remote_sha != local_sha:
            problems.append("%s: sha256 %s != local %s" % (name, remote_sha[:12], local_sha[:12]))

    if "adapter_model.safetensors" not in remote:
        problems.append("adapter_model.safetensors missing at the repo root")

    if problems:
        raise RuntimeError("upload verification failed:\n  " + "\n  ".join(problems))

    return sorted(digests)


def render_readme(manifest: dict, evaluation: dict | None) -> str:
    lora = manifest.get("lora") or {}
    run = manifest.get("run") or {}
    adapter_bytes = manifest.get("adapter_bytes")

    out = ["# " + TITLE + "\n\n"]
    out.append(
        "ASH PRIME is its own model. This repository carries the v0.1.0 LoRA "
        "adapter that ASH PRIME is served with.\n\n"
    )

    out.append("## Adapter\n\n| | |\n|---|---|\n")
    out.append("| Release | " + RELEASE + " |\n")
    out.append("| Git tag | " + CODE + (manifest.get("tag") or TAG) + CODE + " |\n")
    if manifest.get("base_model"):
        out.append("| Base checkpoint | " + CODE + str(manifest["base_model"]) + CODE + " |\n")
    out.append("| Rank / alpha | %s / %s |\n" % (lora.get("r"), lora.get("alpha")))
    out.append("| Dropout | " + str(lora.get("dropout")) + " |\n")
    modules = lora.get("target_modules") or []
    out.append("| Target modules | " + (", ".join(modules) if modules else "-") + " |\n")
    if adapter_bytes:
        out.append("| Adapter size | {:,} bytes |\n".format(adapter_bytes))
    if manifest.get("adapter_sha256"):
        out.append("| Adapter sha256 | " + CODE + str(manifest["adapter_sha256"]) + CODE + " |\n")
    out.append("\n")

    if run:
        out.append("## Training run\n\n| | |\n|---|---|\n")
        fields = (
            ("train_records", "Training records"),
            ("holdout_records", "Holdout records"),
            ("steps", "Global steps"),
            ("epochs", "Epochs"),
            ("lr", "Learning rate"),
            ("max_len", "Max sequence length"),
            ("train_seconds", "Train seconds"),
            ("train_loss", "Final train loss"),
            ("eval_loss", "Final eval loss"),
            ("hardware", "Hardware"),
            ("trained_at", "Finished"),
        )
        for key, label in fields:
            value = run.get(key)
            if value is None:
                continue
            if isinstance(value, float):
                value = "{:.4f}".format(value)
            out.append("| %s | %s |\n" % (label, value))
        out.append("\n")

    if evaluation:
        out.append("## Evaluation\n\n")
        out.append(
            "%s cases, greedy decoding, protocol in %seval/GRADING.md%s.\n\n"
            % (evaluation.get("cases", "-"), CODE, CODE)
        )
        out.append("| Metric | Result |\n|---|---|\n")
        for key, label in (
            ("cases", "Cases"),
            ("passed", "Passed"),
            ("pass_rate", "Pass rate"),
            ("identity_clean", "Identity answers clean"),
            ("base_model_leaks", "Base-model leaks"),
        ):
            if evaluation.get(key) is not None:
                out.append("| %s | %s |\n" % (label, evaluation[key]))
        flags = evaluation.get("flags") or {}
        if flags:
            out.append("\n| Check | Passed |\n|---|---|\n")
            for name, count in flags.items():
                out.append("| %s | %s |\n" % (name, count))
        if evaluation.get("outputs"):
            out.append("\nPer-case outputs: " + CODE + str(evaluation["outputs"]) + CODE + "\n")
        out.append("\n")

    out.append("## Loading\n\n" + FENCE + "python\n")
    out.append("from transformers import AutoModelForCausalLM, AutoTokenizer\n")
    out.append("from peft import PeftModel\n\n")
    out.append('tokenizer = AutoTokenizer.from_pretrained("%s")\n' % REPO_ID)
    if manifest.get("base_model"):
        out.append('base = AutoModelForCausalLM.from_pretrained("%s")\n' % manifest["base_model"])
    else:
        out.append('base = AutoModelForCausalLM.from_pretrained("<base checkpoint>")\n')
    out.append('model = PeftModel.from_pretrained(base, "%s")\n' % REPO_ID)
    out.append(FENCE + "\n")
    return "".join(out)


def push(adapter_dir: str, run_metrics: dict | None, evaluation: dict | None,
         hide_base: bool, repo_id: str, tag: str | None, dry_run: bool) -> list[str]:
    token, origin = resolve_hf_token()
    adapter_config = read_adapter_config(adapter_dir)

    manifest = {
        "title": TITLE,
        "release": RELEASE,
        "tag": tag or TAG,
        "base_model": adapter_config.get("base_model_name_or_path"),
        "lora": describe_lora(adapter_config),
        "run": run_metrics or {},
        "evaluation": evaluation or {},
    }

    staged = stage_release(adapter_dir, manifest, hide_base)
    try:
        digests = json.load(open(os.path.join(staged, "release.json"), encoding="utf-8"))["files"]
        adapter_bytes = os.path.getsize(os.path.join(staged, "adapter_model.safetensors"))
        print("token from %s; staged %d files" % (origin, len(digests)))
        for name in sorted(digests):
            print("  %s sha256=%s" % (name, digests[name]))
        print("  adapter {:,} bytes".format(adapter_bytes))

        card = render_readme(json.load(open(os.path.join(staged, "release.json"), encoding="utf-8")), evaluation)

        if dry_run:
            print("\n--- README ---\n" + card)
            print("dry run: nothing was uploaded")
            return sorted(digests)

        from huggingface_hub import HfApi

        api = HfApi(token=token)
        print("authenticated as " + api.whoami()["name"])

        api.create_repo(repo_id=repo_id, repo_type=REPO_TYPE, private=False, exist_ok=True)
        api.upload_folder(
            folder_path=staged,
            repo_id=repo_id,
            repo_type=REPO_TYPE,
            commit_message=RELEASE + ": adapter, tokenizer, release manifest",
        )
        uploaded = verify_upload(api, repo_id, staged, digests)
        print("verified %d files at the repo root" % len(uploaded))

        api.upload_file(
            path_or_fileobj=card.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type=REPO_TYPE,
            commit_message=RELEASE + ": model card",
        )
        print("card written")

        if tag:
            try:
                api.create_tag(repo_id=repo_id, tag=tag, repo_type=REPO_TYPE, message=TITLE)
                print("tag %s created on %s" % (tag, repo_id))
            except Exception as exc:  # noqa: BLE001
                print("tag %s not created: %s" % (tag, exc))
        return uploaded
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def load_json(path: str | None) -> dict | None:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    parser = argparse.ArgumentParser(description="publish " + TITLE)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--tag", default=TAG)
    parser.add_argument("--no-tag", action="store_true")
    parser.add_argument("--run-metrics", help="json with train_records, steps, losses")
    parser.add_argument("--eval", help="json with real grading results")
    parser.add_argument("--hide-base", action="store_true",
                        help="omit base_model from release.json and the card")
    parser.add_argument("--push", action="store_true", help="actually upload")
    args = parser.parse_args()

    try:
        uploaded = push(
            adapter_dir=args.adapter_dir,
            run_metrics=load_json(args.run_metrics),
            evaluation=load_json(args.eval),
            hide_base=args.hide_base,
            repo_id=args.repo_id,
            tag=None if args.no_tag else args.tag,
            dry_run=not args.push,
        )
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1

    print("\n%d files ok: %s" % (len(uploaded), ", ".join(uploaded)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
