#!/usr/bin/env python3
"""Upload artifacts the moment they exist, so a reclaimed VM cannot eat them.

Host order (first success wins):
  1. catbox.moe      permanent, 200 MB     - best if the box can reach it
  2. litterbox       72 h,      1 GB        - catbox's temporary sibling
  3. gofile.io       no auth,  large        - generous, deletes after inactivity
  4. tmpfiles.org    1 h,       100 MB      - LAST RESORT, expires fast

Every successful upload is appended to uploads.jsonl with size + sha256 and
printed as
    UPLOAD <url> <bytes> <sha256>
so a scrape of train.log can recover the links even if the process dies.
Short-lived hosts are announced loudly: re-upload anything on a 1 h host.

CLI:  python3 upload_artifacts.py path/to/file [more files...]
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

LOG = Path("uploads.jsonl")
UA = "ash-prime-trainer/5.0 (+https://github.com/vectolith)"


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def curl(args, timeout=300):
    r = subprocess.run(["curl", "-sS", "--max-time", str(timeout), "-A", UA, *args],
                       capture_output=True, text=True)
    return r.stdout.strip()


def catbox(path, _):
    url = curl(["-F", "reqtype=fileupload", "-F", f"fileToUpload=@{path}",
                "https://catbox.moe/user/api.php"])
    return (url, "permanent") if url.startswith("https://files.catbox.moe") else (None, "")


def litterbox(path, _):
    url = curl(["-F", "reqtype=fileupload", "-F", "time=72h",
                "-F", f"fileToUpload=@{path}",
                "https://litterbox.catbox.moe/resources/internals/api.php"])
    return (url, "72h") if url.startswith("https://litter.catbox.moe") else (None, "")


def gofile(path, _):
    meta = curl(["https://api.gofile.io/servers"])
    try:
        server = json.loads(meta)["data"]["servers"][0]["name"]
    except Exception:
        return None, ""
    body = curl(["-F", f"file=@{path}", f"https://{server}.gofile.io/contents/uploadfile"])
    try:
        d = json.loads(body)["data"]
        # the share page is the stable link; per-store direct links 404 across servers
        page = d["downloadPage"]
        return page, f"gofile page (deleted after inactivity) id={d['id']}"
    except Exception:
        return None, ""


def tmpfiles(path, _):
    body = curl(["-F", f"file=@{path}", "https://tmpfiles.org/api/v1/upload"])
    try:
        page = json.loads(body)["data"]["url"]
        return page.replace("tmpfiles.org/", "tmpfiles.org/dl/"), "1 HOUR ONLY - re-upload"
    except Exception:
        return None, ""


HOSTS = (("catbox", catbox), ("litterbox", litterbox), ("gofile", gofile),
         ("tmpfiles", tmpfiles))
LIMITS = {"catbox": 200 << 20, "litterbox": 1 << 30, "gofile": 2 << 30,
          "tmpfiles": 100 << 20}


def upload(path, retries=2):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        print(f"UPLOAD skip {path} (missing or empty)", flush=True)
        return None
    size, digest, name = path.stat().st_size, sha256(path), path.name
    for attempt in range(1, retries + 1):
        for host, fn in HOSTS:
            if size > LIMITS.get(host, 0):
                continue
            try:
                url, note = fn(str(path), name)
            except Exception as e:
                print(f"UPLOAD {host} exception {e}", flush=True)
                url, note = None, ""
            if url:
                rec = {"file": str(path), "url": url, "bytes": size,
                       "sha256": digest, "host": host, "retention": note,
                       "ts": time.time()}
                with open(LOG, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"UPLOAD {url} {size} {digest[:16]} [{host}: {note}]", flush=True)
                if "HOUR" in note.upper() or "72h" in note:
                    print(f"WARNING {path.name} lives on {host} ({note}); "
                          f"re-upload to permanent storage before releasing the VM",
                          flush=True)
                return url
        time.sleep(2 * attempt)
    print(f"UPLOAD FAILED {path} {size} bytes sha256 {digest}", flush=True)
    print("UPLOAD hint: every host refused; retry later or push via huggingface-cli "
          "upload / Drive, then record the link in uploads.jsonl by hand", flush=True)
    return None


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python3 upload_artifacts.py FILE [FILE...]")
        sys.exit(2)
    for p in sys.argv[1:]:
        upload(p)
