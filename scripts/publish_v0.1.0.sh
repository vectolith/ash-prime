#!/usr/bin/env bash
# Publish the ASH PRIME v0.1.0 adapter to GitHub (weights ride as release assets, not git blobs).
#
#   ./scripts/publish_v0.1.0.sh            # dry run: fetch, verify, stage, print the plan
#   ./scripts/publish_v0.1.0.sh --push     # commit, tag ash-prime-v0.1.0, create the GitHub release
#
# Needs: hf CLI with read access to vectolith/ash-prime, gh authenticated, git identity set.
set -euo pipefail

REPO="vectolith/ash-prime"
HF_REPO="vectolith/ash-prime"
TAG="ash-prime-v0.1.0"
TITLE="ASH PRIME v0.1.0"
WORK="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$WORK/build/release/$TAG"
PUSH=0
if [[ "${1:-}" == "--push" ]]; then PUSH=1; fi

FILES=(adapter_model.safetensors adapter_config.json tokenizer.json tokenizer_config.json chat_template.jinja)

# 1+2. resolve the source (adapter-final, else newest checkpoint) and pull the adapter directory
rm -rf "$STAGE"; mkdir -p "$STAGE"
python3 "$WORK/scripts/fetch_adapter.py" "$STAGE"
cp "$WORK/assets/logo/mark-512.png" "$STAGE/logo.png"

# 3. integrity: the release carries its own checksums and they must match what we ship
( cd "$STAGE" && sha256sum "${FILES[@]}" logo.png > SHA256SUMS.txt )
SAFETENSORS_SHA="$(grep 'adapter_model.safetensors' "$STAGE/SHA256SUMS.txt" | cut -d' ' -f1)"
SIZE="$(stat -c%s "$STAGE/adapter_model.safetensors")"
echo "adapter_model.safetensors: $SIZE bytes sha256 $SAFETENSORS_SHA"

# 4. sanity: the adapter must load against the pinned base, nothing inferred
python3 "$WORK/scripts/verify_adapter.py" "$STAGE"

# 5. refresh the tracked adapter/ directory so the repo and the release agree
python3 "$WORK/scripts/stage_release.py" "$STAGE" "$WORK" "$SAFETENSORS_SHA"
python3 "$WORK/scripts/stamp_metrics.py"

if [[ $PUSH -eq 0 ]]; then
  echo; echo "dry run complete. staged in $STAGE"
  echo "run with --push to commit, tag $TAG and create the release titled \"$TITLE\""
  exit 0
fi

# 6. commit, tag, release — weights stay out of git history, they ride as release assets
cd "$WORK"
git add adapter release-v0.1.0.json README.md RELEASE_NOTES_v0.1.0.md
git commit -q -m "release: ASH PRIME v0.1.0 (Qwen3-8B-Instruct-2507 adapter, 1275 steps)" || echo "nothing new to commit"
git tag -f "$TAG"
git push -q origin HEAD
git push -q -f origin "refs/tags/$TAG"

gh release create "$TAG" \
  --title "$TITLE" \
  --notes-file RELEASE_NOTES_v0.1.0.md \
  "$STAGE/adapter_model.safetensors" \
  "$STAGE/adapter_config.json" \
  "$STAGE/tokenizer.json" \
  "$STAGE/tokenizer_config.json" \
  "$STAGE/chat_template.jinja" \
  "$STAGE/SHA256SUMS.txt" \
  "$WORK/assets/logo/mark-1024.png" \
  "$WORK/assets/logo/mark-512.png"

echo "released: https://github.com/$REPO/releases/tag/$TAG"
echo "adapter sha256: $SAFETENSORS_SHA"
