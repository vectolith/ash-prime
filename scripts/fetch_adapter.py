#!/usr/bin/env python3
"""Download this adapter from Kaggle and verify it before use."""
import argparse
import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

DEFAULT_SLUG = "vectolith/ash-prime-adapter-v2"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default=DEFAULT_SLUG)
    ap.add_argument("--out", default="./adapter")
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", args.slug, "-p", str(tmp_path), "--unzip"],
            capture_output=True, text=True)
        if result.returncode != 0:
            print("kaggle download failed:", result.stderr.strip())
            print("Check that ~/.kaggle/kaggle.json exists and you have accepted the dataset.")
            return 1

        zips = sorted(tmp_path.rglob("*.zip"))
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                zf.extractall(out)

        sums = next(iter(tmp_path.rglob("SHA256SUMS.txt")), None)
        if args.skip_verify:
            print("WARNING: --skip-verify set, checksums NOT checked")
        elif sums is None:
            print("no SHA256SUMS.txt in the download - refusing to use an unverified copy")
            return 3
        else:
            ok = True
            for line in sums.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                digest, name = line.split(maxsplit=1)
                target = out / name.lstrip("*")
                if not target.exists():
                    print(f"MISSING {name}")
                    ok = False
                    continue
                actual = sha256(target)
                status = "ok" if actual == digest else "MISMATCH"
                ok &= actual == digest
                print(f"{status} {name}")
            if not ok:
                print("checksum verification failed - do not train on this copy")
                return 2

    print(f"adapter ready in {out.resolve()}")
    for f in sorted(out.rglob("*")):
        if f.is_file():
            print(" ", f.relative_to(out), f.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
