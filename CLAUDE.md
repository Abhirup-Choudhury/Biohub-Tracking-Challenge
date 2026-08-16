# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A workspace for the Kaggle competition **Biohub – Cell Tracking During Development**:
detect cells in 3D+time microscopy, link them across frames, and identify divisions.
See `competition_details.md` for the rules and submission format.

This is *not* a single application. It is three things with **different ownership**:

1. `kaggle-cell-tracking-competition/` — the organizers' baseline module, a **git
   clone of `royerlab/kaggle-cell-tracking-competition`**. Kept **pristine and
   unmodified** — never edit files here. It supplies `tracking_cellmot`'s
   source for the wheel build and `.venv`'s editable install, and gets
   `git pull`ed when upstream changes.
2. `kaggle_offline/repo/scripts/` — **your own code.** Seeded once from the
   module above but now diverges freely (e.g. `dataspec.py` here has
   env-driven paths the upstream copy doesn't). Nothing regenerates or
   overwrites this directory — edit it directly, or fold pieces of it into
   notebooks as you go.
3. `kaggle_offline/wheels/` + `requirements.txt` — build outputs, regenerated
   by `scripts/build_kaggle_bundle.sh`. Disposable; never edit by hand.
4. `docs/`, `SETUP.md`, `scripts/` (this workspace's own) — analysis and tooling.

## Critical: do not delete `kaggle-cell-tracking-competition/`

- `.venv` editable-installs from it; `tracking_cellmot` resolves to
  `kaggle-cell-tracking-competition/src/tracking_cellmot/`.
- `scripts/build_kaggle_bundle.sh` **reads** `src/` from it to build the
  `tracking_cellmot` wheel — it never writes into this clone.
- It tracks upstream, where **the scoring metric is actively being patched**
  (HEAD is a `metrics-fix` merge). `git pull` there when the leaderboard and
  local scores disagree — that pull is always safe since nothing local is
  ever committed on top of it.

## Critical: do not edit `kaggle-cell-tracking-competition/scripts/`

If you want to change path resolution, training logic, or anything else that
started life as a baseline script, edit the copy in
`kaggle_offline/repo/scripts/` instead. That's the live, actively-developed
copy; the one inside the upstream clone must stay identical to origin so
`git pull` there never conflicts.

## Commands

```bash
# Local env (already set up; recreate with)
uv venv --python 3.12
uv pip install --python .venv -e ./kaggle-cell-tracking-competition

# Tests — run from the pristine module (its own tests/, untouched)
cd kaggle-cell-tracking-competition && ../.venv/bin/python -m pytest -q -m "not slow"

# Single test / single file
../.venv/bin/python -m pytest tests/test_metrics.py -q
../.venv/bin/python -m pytest tests/test_metrics.py::test_name -q

# Baseline pipeline — run from kaggle_offline/repo/scripts, your working copy
# (needs CELLMOT_DATA_DIR or --data-dir)
cd kaggle_offline/repo/scripts
uv run --python ../../../.venv python train_unet_transformer.py --data-dir data/train --split 0 --epochs 3
uv run --python ../../../.venv python predict_unet_transformer.py --method baseline --split 0
uv run --python ../../../.venv python evaluate.py --pred-dir predictions/$USER/baseline/split_0 --gt-dir data/train

# Submission round trip: predict -> geffs -> CSV (upload) -> geffs -> score
python geffs_to_csv.py --in-dir "$GEFFS" --csv submission.csv
python csv_to_geffs.py --csv submission.csv --out-dir out_geffs

# Rebuild the Kaggle bundle — only touches wheels/ + requirements.txt,
# never kaggle_offline/repo/ (needs internet + git)
bash scripts/build_kaggle_bundle.sh
PY_VERSION=3.12 PY_TAG=312 bash scripts/build_kaggle_bundle.sh   # retarget Python

# Show resolved paths (your dataspec.py, not upstream's)
python kaggle_offline/repo/scripts/dataspec.py
```

Lint config is `ruff` (line-length 120, numpy docstrings) but ruff is **not
installed** in `.venv` — `uv pip install --python .venv ruff` first if linting.

### Expected test result

With `-x` (default in most invocations here): 66 passed, then stops at the
first error. Without `-x`: **107 passed, 3 failed, 12 errors** — all 15
non-passing tests need sample `6bba_c328f2fd`, absent from local data
(`sample_pairs_train/`, 26 pairs, embryo `44b6` only). Not a regression —
don't chase it.

## Data

```bash
export CELLMOT_DATA_DIR="$PWD/sample_pairs_train"
```

Each sample is `{name}.zarr` (image, `(T,Z,Y,X)` uint16, typically `(100,64,256,256)`)
plus `{name}.geff` (ground-truth graph). Voxel scale is anisotropic:
`z=1.625, y=x=0.40625 µm` — **always pass `scale=` to metric functions** or
distances are wrong. Folder names are `{embryo_id}_{fov}`; train/test are
embryo-disjoint.

**Ground truth is sparse** — only some cells are annotated. This single fact
drives most of the design below.

**Incomplete `.zarr` stores fail silently.** Zarr returns the fill value for a
missing chunk instead of raising, and `list_datasets()` only checks that both
`.zarr` and `.geff` exist. A partially-downloaded sample therefore loads as a
mostly-blank volume while its `.geff` still claims full ground truth. One such
sample (`44b6_706092f0`, 8 of 100 timepoints) was deleted from
`sample_pairs_train/` for this reason. A complete store here has 102 internal
files — verify with:

```bash
for d in sample_pairs_train/*.zarr; do echo "$(find $d -type f | wc -l) $d"; done | sort -n | head
```

## Architecture

### Layers

`tracking_cellmot` (the installed wheel) is I/O + metrics + model classes only.
The runnable pipeline lives in `kaggle-cell-tracking-competition/scripts/`, which
**hatchling does not package** (it builds `src/` only). Scripts import each other
via `sys.path`, so run them from the repo root or append `scripts/` to `sys.path`.

### The baseline model (`scripts/train_unet_transformer.py`)

`UNetNodeTransformer` composes two architectures from `tracking_cellmot.models`:

- `TemporalUNet3D` — 3D U-Net whose encoder stages carry **per-voxel attention
  across time**. Full-res temporal attention is skipped by default (memory).
  A `Conv3d(C,1,1)` detection head produces a heatmap.
- `SimpleNodeTransformer` — bidirectional cross-attention over the two frames'
  node features, then a pair MLP scoring every `(t, t+1)` pair. Pair
  construction is chunked + gradient-checkpointed; the full pair tensor would
  be tens of GB.

The non-obvious part is `detect_and_match()`: each training step runs local-max
peak detection on the model's **own** detection logits, greedily matches those
peaks to GT in physical units, and trains the linker on that — not on GT nodes.
That's what makes it end-to-end. `_index_features` uses integer indexing, so
gradients reach feature *values* but never *coordinates*: detection localisation
is learned only through the detection loss.

### Losses reflect sparse GT

- Edge loss uses `softmax(dim=0)` — normalising over *sources* so a `t+1` cell
  competes for one parent (merges discouraged) while a `t` cell may keep two
  children (divisions stay expressible). Focal weighting `(1-p_t)²`. Only rows
  and columns that have GT edges enter the loss.
- Detection loss marks only exact GT centroid voxels positive, so unannotated
  real cells are pushed negative. The detector is therefore **deliberately
  miscalibrated**, which is why inference defaults to `det_threshold=0.99`.

### Metric (`tracking_cellmot.metrics`, `division_metrics`)

Nodes match by optimal bipartite assignment on scaled centroid distance
(`max_distance=7.0` µm). Sanitisation happens before counting: duplicate edges
deduped, non-consecutive edges dropped, merges collapsed, out-degree capped at 2.

Three traps:

1. **`evaluate()` mutates the predicted graph** (writes match attributes). Pass
   a copy to score twice.
2. **Two different "scores" exist.** `evaluate_datasets().score` is a plain
   micro-average. The leaderboard-equivalent number is `summarise(rows)["score"]`
   — it applies the over-detection penalty and weight-averages per sample.
3. **Over-predicting nodes is penalised** via `total_node_ratio`, so flooding
   the volume with detections hurts even when edge Jaccard looks fine.

Scores can legitimately exceed 1.0. `metrics.md` has the long-form definition.

### Path resolution (`kaggle_offline/repo/scripts/dataspec.py`)

Rewritten to hardcode nothing — this is the copy that diverges from upstream
(the pristine clone's `kaggle-cell-tracking-competition/scripts/dataspec.py`
still has the original hardcoded Kaggle path). Order is: env var → Kaggle
auto-discovery → repo-relative default. The competition slug is found by
globbing `$KAGGLE_INPUT/competitions/*/train` for `.zarr` files rather than
hardcoding it. On Kaggle, outputs go to `/kaggle/working`, since the installed
package directory is read-only.

Vars: `CELLMOT_DATA_DIR`, `CELLMOT_OUTPUT_DIR`,
`CELLMOT_{PREDICTIONS,RESULTS,WEIGHTS}_DIR`, `CELLMOT_COMPETITION_SLUG`,
`KAGGLE_INPUT_DIR`, `KAGGLE_WORKING_DIR` (the last two let you simulate Kaggle locally).

## Kaggle offline bundle

`kaggle_offline/` is uploaded as a Dataset; a no-internet notebook then runs
`kaggle_setup.install()`. The bundle deliberately **excludes torch, triton, and
the nvidia/cuda stack** — Kaggle ships those and they'd add several GB. It
includes what Kaggle lacks: `tracksdata` (built from a pinned git commit; not on
PyPI), `geff`, `ilpy`, `pyscipopt`, `rustworkx`, `zarr` 3.x, and the rest of the tree.

The bundled `tracking_cellmot` wheel is rebuilt with its `git+` direct reference
rewritten to a plain name and `torch>=2.9.1` relaxed to `torch` — a `git+` URL
can never resolve under `--no-index`.

Wheels are tagged **cp311** (22 of 75). Before rebuilding or trusting the bundle,
run `scripts/probe_kaggle_env.py` in a Kaggle cell to confirm the Python version
and get a constraints block; saving that as `kaggle-constraints.txt` makes the
build script pin to versions already in the image instead of upgrading them.

Note the local venv is **Python 3.12** while the bundle targets **3.11**, so
resolved versions differ slightly (e.g. zarr 3.3.0 vs 3.1.6).

## Reference docs in this repo

- `SETUP.md` — both environments, GPU/driver notes, data location.
- `docs/tracking_cellmot_api.md` — full API surface of the module.
- `docs/baseline_models_and_training.md` — models, dataset classes, losses,
  hyperparameters (including where `train()` defaults and CLI defaults disagree),
  and a ranked list of where the baseline leaves headroom.
