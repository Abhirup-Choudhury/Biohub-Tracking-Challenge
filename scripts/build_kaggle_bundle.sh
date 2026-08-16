#!/usr/bin/env bash
# Rebuild the offline Kaggle wheel bundle (kaggle_offline/wheels) + requirements.txt.
#
# Only touches wheels/ and requirements.txt. kaggle_offline/repo/ is NOT managed
# by this script — it holds your own hand-edited scripts (dataspec.py, and
# whatever else you keep evolving there) and is never overwritten by a rebuild.
# tracking-cellmot itself is built from kaggle-cell-tracking-competition/src,
# which this script only reads — it never modifies that clone.
#
# Requires: internet, uv, git.
# Usage: bash scripts/build_kaggle_bundle.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$ROOT/kaggle-cell-tracking-competition"
OUT="$ROOT/kaggle_offline"
WHEELS="$OUT/wheels"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# Kaggle runtime target. Confirm these with scripts/probe_kaggle_env.py run in a
# Kaggle notebook, then override here or via the environment.
PY_VERSION="${PY_VERSION:-3.11}"
PY_TAG="${PY_TAG:-311}"
PLATFORM="${PLATFORM:-x86_64-manylinux_2_28}"
# pip's --platform does exact tag matching (no automatic manylinux-variant
# fallback like a same-machine install would get), so a package that only
# publishes an older manylinux tag (e.g. google-crc32c ships
# manylinux2014_x86_64/manylinux_2_17_x86_64, never manylinux_2_28_x86_64)
# is invisible unless that tag is listed too. List every manylinux variant
# newer-or-equal to Kaggle's glibc so any commonly-published tag matches.
PIP_PLATFORMS_DEFAULT="manylinux_2_28_x86_64 manylinux_2_17_x86_64 manylinux2014_x86_64"
read -r -a PIP_PLATFORMS <<< "${PIP_PLATFORMS:-$PIP_PLATFORMS_DEFAULT}"

# Optional pip constraints file — paste the CONSTRAINTS block printed by
# probe_kaggle_env.py into kaggle-constraints.txt to pin the resolve to the
# versions already in the Kaggle image (avoids upgrading numpy/scipy/etc.).
CONSTRAINTS="${CONSTRAINTS:-$ROOT/kaggle-constraints.txt}"
CONSTRAIN_ARGS=()
if [[ -f "$CONSTRAINTS" ]]; then
    CONSTRAIN_ARGS=(--constraint "$CONSTRAINTS")
    echo "Using constraints from $CONSTRAINTS"
else
    echo "No constraints file at $CONSTRAINTS — resolving to latest."
fi

echo "==> 1/5  Resolving dependency tree (py$PY_VERSION / $PLATFORM)"
# Direct deps mirror kaggle-cell-tracking-competition/pyproject.toml.
cat > "$WORK/reqs.in" <<'EOF'
torch>=2.9.1
tracksdata @ git+https://github.com/royerlab/tracksdata@main
zarr>=3.0.10
scipy
tqdm
EOF
uv pip compile "$WORK/reqs.in" \
    --python-version "$PY_VERSION" --python-platform "$PLATFORM" \
    "${CONSTRAIN_ARGS[@]}" \
    -o "$WORK/resolved.txt"

echo "==> 2/5  Writing requirements.txt"
{
  echo "# Full pinned dependency tree for tracking-cellmot (Biohub Cell Tracking)."
  echo "# Resolved for Python $PY_VERSION / linux x86_64 ($PLATFORM)."
  echo "# Regenerate with: bash scripts/build_kaggle_bundle.sh"
  echo ""
  grep -vE '^#' "$WORK/resolved.txt" | sed 's/ *#.*//' | grep -vE '^\s*$' | sort
} > "$ROOT/requirements.txt"

echo "==> 3/5  Downloading wheels (excluding torch + CUDA stack — Kaggle ships those)"
NEW_WHEELS="$WORK/wheels"
mkdir -p "$NEW_WHEELS"
grep -E '^[a-zA-Z0-9_.-]+==' "$ROOT/requirements.txt" \
  | grep -vE '^(torch|triton|nvidia-|cuda-)' > "$WORK/bundle.txt"
PLATFORM_ARGS=()
for p in "${PIP_PLATFORMS[@]}"; do PLATFORM_ARGS+=(--platform "$p"); done
pip download -r "$WORK/bundle.txt" -d "$NEW_WHEELS" \
    "${CONSTRAIN_ARGS[@]}" \
    --only-binary=:all: --implementation cp \
    --python-version "$PY_TAG" --abi "cp$PY_TAG" \
    "${PLATFORM_ARGS[@]}" --platform any
# Only replace the live wheels/ once the download has fully succeeded, so a
# failed rebuild never leaves the bundle empty.
rm -rf "$WHEELS" && mv "$NEW_WHEELS" "$WHEELS"

echo "==> 4/5  Building tracksdata wheel from the pinned commit"
TD_REF="$(grep '^tracksdata @' "$ROOT/requirements.txt" | sed 's/.*@//')"
git clone -q https://github.com/royerlab/tracksdata "$WORK/tracksdata"
git -C "$WORK/tracksdata" checkout -q "$TD_REF"
(cd "$WORK/tracksdata" && uv build --wheel -o "$WHEELS" >/dev/null)

echo "==> 5/5  Building tracking-cellmot wheel (offline-resolvable metadata)"
# Reads $REPO/src but never writes into $REPO — the fetched clone stays pristine.
mkdir -p "$WORK/cellmot"
cp -r "$REPO"/src "$REPO"/pyproject.toml "$REPO"/README.md "$REPO"/LICENSE "$WORK/cellmot/"
# The git direct reference can't resolve with --no-index, and Kaggle already
# provides torch — relax both so offline install works from --find-links alone.
python3 - "$WORK/cellmot/pyproject.toml" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1]); t = p.read_text()
t = t.replace('"tracksdata @ git+https://github.com/royerlab/tracksdata@main"', '"tracksdata"')
t = t.replace('"torch>=2.9.1"', '"torch"')
p.write_text(t)
PY
(cd "$WORK/cellmot" && uv build --wheel -o "$WHEELS" >/dev/null)

echo
echo "Done. $(ls "$WHEELS" | wc -l) wheels, $(du -sh "$WHEELS" | cut -f1) in $WHEELS"
echo "kaggle_offline/repo/ was left untouched — it's yours to edit."
echo "Upload with:  kaggle datasets create -p $OUT --dir-mode zip"
