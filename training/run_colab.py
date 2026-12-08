"""Run Ash Prime 8B training inside a fresh Colab VM, then publish weights.

Usage in one Colab cell:
    !GITHUB_TOKEN=xxx HF_TOKEN=yyy python ash-prime/training/run_colab.py
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile

REPO = "vectolith/ash-prime"
BRANCH = "train/identity-v1"
HF_REPO = "vectolith/ash-prime"
GH_WEIGHTS_BRANCH = "weights/8b"
GH_TAG = "ash-prime-8b-v1"
DRIVE_ROOT = "/content/drive/MyDrive/ash-prime-run"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def secrets():
    gh = os.environ.get("GITHUB_TOKEN", "")
    hf = os.environ.get("HF_TOKEN", "") or os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
    if not (gh and hf):
        try:
            from google.colab import userdata
            gh = gh or (userdata.get("GITHUB_TOKEN") or "")
            hf = hf or (userdata.get("HF_TOKEN") or "")
        except Exception:
            pass
    return gh, hf


def sh(*cmd, cwd=None, check=True):
    log("$ " + " ".join(cmd[:3]))
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit(f"failed: {cmd[0]} {cmd[1] if len(cmd) > 1 else ''}")
    return r


def main():
    gh, hf = secrets()
    if not gh:
        raise SystemExit("GITHUB_TOKEN missing")
    if not hf:
        raise SystemExit("HF_TOKEN missing")

    work = "/content/ash-prime"
    if not os.path.isdir(work):
        url = f"https://x-access-token:{gh}@github.com/{REPO}.git"
        sh("git", "clone", "--depth", "1", "-b", BRANCH, url, work)
    os.chdir(work)
    log(sh("git", "rev-parse", "HEAD").stdout.strip()[:12] + " " + sh("git", "log", "-1", "--format=%s").stdout.strip())

    sh(sys.executable, "-m", "pip", "install", "-q", "transformers>=4.46", "peft", "datasets",
       "accelerate", "bitsandbytes", "huggingface_hub", "sentencepiece", "protobuf")

    drive_ok = False
    if os.environ.get("ASH_NO_DRIVE", "").lower() not in ("1", "true", "yes"):
        try:
            from google.colab import drive
            drive.mount("/content/drive", force_remount=False)
            drive_ok = True
        except Exception as e:
            log("drive unavailable (" + str(e)[:80] + "), using HF Hub as checkpoint store")
    out = os.path.join(DRIVE_ROOT if drive_ok else "/content/ckpt", "identity-v5-8b")
    os.makedirs(out, exist_ok=True)
    log(("drive ok -> " if drive_ok else "local ckpt -> ") + out)

    if not drive_ok:
        # Every 60s mirror the checkpoint dir to HF so a VM kill loses at most a minute.
        from huggingface_hub import HfApi
        _api = HfApi(token=hf)
        _api.create_repo(HF_REPO, repo_type="model", private=True, exist_ok=True)
        _last = [0.0]

        def _mirror():
            while True:
                time.sleep(60)
                try:
                    lg = "/content/run.log"
                    if os.path.exists(lg) and os.path.getsize(lg) > 0:
                        _api.upload_file(path_or_fileobj=lg, path_in_repo="checkpoints/8b/run.log",
                                         repo_id=HF_REPO, repo_type="model", token=hf,
                                         commit_message="log sync " + time.strftime("%H:%M:%S"))
                except Exception as e:
                    log("log sync retry: " + str(e)[:80])
                files = [os.path.join(r, f) for r, _, fs in os.walk(out) for f in fs
                         if os.path.getsize(os.path.join(r, f)) > 0]
                newest = max([os.path.getmtime(f) for f in files] or [0])
                if newest <= _last[0] or not files:
                    continue
                try:
                    _api.upload_folder(folder_path=out, repo_id=HF_REPO, repo_type="model",
                                       path_in_repo="checkpoints/8b", token=hf,
                                       commit_message=f"ckpt sync {time.strftime('%H:%M:%S')}")
                    _last[0] = newest
                    log("ckpt synced to HF (" + str(len(files)) + " files)")
                except Exception as e:
                    log("ckpt sync retry: " + str(e)[:90])

        threading.Thread(target=_mirror, daemon=True).start()

    args = [sys.executable, "training/train_v5.py", "--base", "8b",
            "--data", "training/identity-v2-sft.jsonl", "--epochs", "3",
            "--out", out, "--resume", "auto", "--save-steps", "10"]
    log("training: " + " ".join(args[1:]))
    t0 = time.time()
    r = subprocess.run(args, cwd=work, text=True)
    log(f"trainer exit {r.returncode} after {int(time.time() - t0)}s")
    if r.returncode != 0:
        raise SystemExit("training failed")

    adapter = out
    if not os.path.exists(os.path.join(adapter, "adapter_model.safetensors")):
        alt = os.path.join(out, "adapter-final")
        if os.path.exists(os.path.join(alt, "adapter_model.safetensors")):
            adapter = alt
    if not os.path.exists(os.path.join(adapter, "adapter_model.safetensors")):
        raise SystemExit("no adapter produced")

    logpath = os.path.join(out, "run.log")
    log("publishing")
    card = ("# ASH PRIME\n\nLoRA adapter for Ash Prime (base Qwen/Qwen3-8B), 3 epochs on the "
            "identity-v2 SFT set (1700 records). Asked who it is, the model answers Ash Prime.\n")
    open(os.path.join(out, "README.md"), "w").write(card)

    from huggingface_hub import HfApi
    api = HfApi(token=hf)
    api.create_repo(HF_REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=adapter, repo_id=HF_REPO, token=hf,
                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.jsonl", "README.md", "run.log"],
                      commit_message="Ash Prime 8B LoRA: 3 epochs, identity-v2")
    log("hf pushed https://huggingface.co/" + HF_REPO)

    zpath = os.path.join(out, "ash-prime-8b-run.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(adapter):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, adapter))
    log("zip " + zpath)

    # GitHub: commit weights on a weights branch, tag and release
    tmp = "/content/gh-weights"
    shutil.rmtree(tmp, ignore_errors=True)
    url = f"https://x-access-token:{gh}@github.com/{REPO}.git"
    sh("git", "clone", "--depth", "1", url, tmp)
    sh("git", "checkout", "-B", GH_WEIGHTS_BRANCH, cwd=tmp)
    dst = os.path.join(tmp, "weights-8b")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(adapter, dst)
    sh("git", "config", "user.name", "vectolith", cwd=tmp)
    sh("git", "config", "user.email", "vectolith@users.noreply.github.com", cwd=tmp)
    sh("git", "add", "-A", cwd=tmp)
    sh("git", "commit", "-m", "weights: Ash Prime 8B LoRA, 3 epochs on identity-v2", cwd=tmp)
    sh("git", "push", "-f", "origin", GH_WEIGHTS_BRANCH, cwd=tmp)
    sh("git", "tag", "-f", GH_TAG, "-m", "Ash Prime 8B run", cwd=tmp)
    sh("git", "push", "-f", "origin", "refs/tags/" + GH_TAG, cwd=tmp)
    sha = sh("git", "rev-parse", "HEAD", cwd=tmp).stdout.strip()
    log("github commit " + sha)

    payload = json.dumps({"tag_name": GH_TAG, "name": "Ash Prime 8B",
                          "body": "8B LoRA adapter, 3 epochs, identity-v2 SFT."}).encode()
    req = __import__("urllib.request", fromlist=["Request"]).Request(
        f"https://api.github.com/repos/{REPO}/releases", data=payload, method="POST",
        headers={"Authorization": "Bearer " + gh, "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json"})
    try:
        with __import__("urllib.request", fromlist=["urlopen"]).urlopen(req) as r2:
            log("release " + json.load(r2)["html_url"])
    except Exception as e:
        log("release skipped: " + str(e)[:100])

    status = {"hf_repo": HF_REPO, "github_commit": sha, "github_tag": GH_TAG,
              "zip": zpath, "adapter": adapter, "log": logpath, "finished": time.time()}
    json.dump(status, open(os.path.join(DRIVE_ROOT, "status.json"), "w"), indent=1)
    log(json.dumps(status))


if __name__ == "__main__":
    main()
