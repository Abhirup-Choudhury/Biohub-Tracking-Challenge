# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A workspace for the Kaggle competition **Biohub – Cell Tracking During Development**:
detect cells in 3D+time microscopy, link them across frames, and identify divisions.
See `competition_details.md` for the rules and submission format.

This is *not* a single application. It is three things with **different ownership**:

1. `kaggle_offline/repo/` — **your own code, and the only thing installed from.**
   It is a self-contained, installable package:
   - `src/tracking_cellmot/` — the library. `.venv` editable-installs from here
     and `scripts/build_kaggle_bundle.sh` builds the bundled wheel from the
     same source, so local runs and Kaggle runs execute identical code.
   - `pyproject.toml` — `tracking-cellmot` metadata (hatchling, src layout).
   - `scripts/` — the runnable pipeline (train/predict/evaluate, `dataspec.py`).

   Seeded once from the upstream clone but diverges freely (e.g. `dataspec.py`
   has env-driven paths the upstream copy doesn't). Nothing regenerates or
   overwrites this directory — edit it directly.
2. `kaggle-cell-tracking-competition/` — a **git clone of
   `royerlab/kaggle-cell-tracking-competition`**, kept **pristine and
   unmodified**. Never edit files here. **Nothing installs from it** — it is a
   read-only upstream reference you `git pull` and diff against, plus the only
   copy of `tests/`.
3. `kaggle_offline/wheels/` + `requirements.txt` — build outputs, regenerated
   by `scripts/build_kaggle_bundle.sh`. Disposable; never edit by hand.
4. `docs/`, `README.md`, `scripts/`, `notebooks/` (this workspace's own) — analysis
   and tooling. `notebooks/explore_sample.ipynb` is the data viewer,
   `notebooks/kaggle_smoke_test.ipynb` the offline-bundle install check, and
   `notebooks/baseline_v1_classical.ipynb` the classical (training-free) pipeline
   plus its experiment grid, and `notebooks/baseline_v2_motion_ilp.ipynb` the same
   detector with motion-aware linking, track post-processing and an ILP linker
   — see below.

## Critical: do not edit the upstream clone; sync from it deliberately

`kaggle-cell-tracking-competition/` must stay identical to origin so `git pull`
never conflicts. It tracks upstream, where **the scoring metric is actively
being patched** (HEAD is a `metrics-fix` merge). `git pull` there when the
leaderboard and local scores disagree, then fold changes into your copy by hand:

```bash
git -C kaggle-cell-tracking-competition pull
diff -ru kaggle-cell-tracking-competition/src/tracking_cellmot \
         kaggle_offline/repo/src/tracking_cellmot
diff -ru kaggle-cell-tracking-competition/scripts kaggle_offline/repo/scripts
```

Deleting the clone no longer breaks imports — it costs you the diff base and
`tests/`, so keep it. Any change to path resolution, training logic, or a
metric goes in `kaggle_offline/repo/`, never in the clone.

## Commands

```bash
# Local env (already set up; recreate with)
uv venv --python 3.12
uv pip install --python .venv -e ./kaggle_offline/repo

# Tests — the clone holds the only tests/, but they import the venv's
# tracking_cellmot, i.e. YOUR kaggle_offline/repo/src copy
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

# Rebuild the Kaggle bundle — writes wheels/ + requirements.txt only; reads
# kaggle_offline/repo/{src,pyproject.toml} and never writes there
# (needs internet + git)
bash scripts/build_kaggle_bundle.sh
PY_VERSION=3.12 PY_TAG=312 bash scripts/build_kaggle_bundle.sh   # retarget Python

# Show resolved paths (your dataspec.py, not upstream's)
python kaggle_offline/repo/scripts/dataspec.py

# Data viewer — open in VS Code, kernel "Biohub CellMot (.venv)", see Visualisation below
notebooks/explore_sample.ipynb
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
drives most of the design below. Measured, so the scale is concrete: local data is
26 samples (52 files), all embryo `44b6`, totalling **6689 nodes / 6556 edges / 6
divisions**. In `44b6_0113de3b` that is **52 annotated nodes against ~25,755 cells
actually present** (the GEFF metadata field `estimated_number_of_nodes`) — 0.20%,
about **one annotated cell per frame**. Treat any per-sample recall number as a
smoke test, not a score.

### Reading the ground-truth graph

`ds.tracks` is a `tracksdata.IndexedRXGraph`. Both accessors return **polars
DataFrames** and are keyword-only (`node_attrs(*, attr_keys=None, unpack=False)`):

```python
g.node_attr_keys()   # ['t', 'x', 'y', 'z']   <- stored attrs
g.edge_attr_keys()   # []                      <- GT carries NO edge attrs
g.node_attrs()       # (N, 5)  t, node_id, x, y, z      all i64
g.edge_attrs()       # (E, 3)  edge_id, source_id, target_id
```

Three traps:

- **`node_id` is injected, not an attr.** It is absent from `node_attr_keys()` but
  present in the frame. Passing `attr_keys=["t","z","y","x"]` silently drops it —
  ask for it explicitly.
- **`node_id` is not a row index.** Values look like `11000000075`, encoded as
  `t*1e9 + cell_id`, so edges→coords is a *join* on `node_id`, never positional
  indexing.
- **Coordinates are integer voxel indices, not µm.** Multiply by `ds.scale`.

### Anisotropy is in the sampling, not the extent

The field of view is a physical **cube**: `64 × 1.625 = 104 µm` in z and
`256 × 0.40625 = 104 µm` in x/y. Only the sampling density differs — **z is 4×
coarser**. `open_dataset` does not resample; it reports `scale` and hands back raw
voxels. So every isotropic-kernel operation is silently wrong:
`gaussian_filter(vol, sigma=2)` means 0.8 µm in xy but 3.2 µm in z, and the same
applies to `blob_dog`, `peak_local_max(min_distance=…)`, and friends. Either pass
per-axis sigma in voxels (`sigma_um / scale`, cheap and lossless) or resample first
with `img_proc.resample_image_to_isotropic` (hard-requires CUDA).

### What the images actually look like

Not out of focus — **low-contrast and densely packed**. Around a GT centroid,
intensity falls 862 → 489 over 0–5 µm and is already rising again by 8 µm as the
neighbouring nucleus starts. Frame stats are `p50 155 / p99 1283 / p99.9 1913 /
max 2950`: nuclei are ~4–5 µm across at only ~3× peak-to-background, and never
reach background before the next cell begins. The 4× z-stretch makes this read as
"smudged" in a naive view.

Signal is **not** spread through the volume — the bright voxels form a diagonal
slab cutting across the box, consistent across thresholds (q=0.99 / 0.995 / 0.999
→ 42k / 21k / 4k voxels). A global threshold therefore spends most of its budget
on empty space.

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

`tracking_cellmot` (the installed package, `kaggle_offline/repo/src/`) is I/O +
metrics + model classes only. The runnable pipeline lives beside it in
`kaggle_offline/repo/scripts/`, which **hatchling does not package** (the wheel
target is `src/tracking_cellmot` only). Scripts import each other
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

```
score = adjusted_edge_jaccard + 0.1 · division_jaccard
```

Nodes match by optimal bipartite assignment on scaled centroid distance
(`max_distance=7.0` µm). Sanitisation happens before counting: duplicate edges
deduped, non-consecutive edges dropped, merges collapsed, out-degree capped at 2.

**Edge Jaccard `TP/(TP+FP+FN)`.** An edge `u→v` is a TP when both endpoints match
GT nodes joined by a GT edge. It is an FP *only* when it contradicts an annotated
GT edge — `v` matches a GT node with a different GT parent, or `u` matches one with
a different GT child. **Every other predicted edge is ignored**, so edges in
unannotated regions are free. The corollary that matters: one mis-link costs
*both* an FN (the GT edge goes unmatched) and an FP, so linking precision at
GT-matched nodes is worth double.

**Adjusted:** `J · (1 − 0.1·(T_pred − T_true)/T_true)`, clamped at 0, with `T_true`
= the GEFF `estimated_number_of_nodes`. Under-predicting earns a small *bonus*, so
the multiplier only spans ~0.9–1.1 in practice — measured at 0.9–4.1% on real runs.
It is a tie-breaker, not a driver.

**Division Jaccard** matches predicted forks to GT divisions in a local
grandparent→parent→children→grandchildren window (a fork one frame early or late
still counts). Forks in unannotated regions are ignored, but a fork **is** an FP
once it lands on an annotated node or fails the local topology. Division counts are
**pooled globally** across videos, unlike the edge term, so one video full of
spurious forks poisons the whole term.

Three traps:

1. **`evaluate()` mutates the predicted graph** (writes match attributes). Pass
   a copy to score twice.
2. **Two different "scores" exist.** `evaluate_datasets().score` is a plain
   micro-average. The leaderboard-equivalent number is `summarise(rows)["score"]`
   — it applies the over-detection penalty and weight-averages per sample.
3. **`adj_edge_jaccard` is weight-averaged by `TP+FP+FN` per sample**, so a few
   well-annotated videos dominate the run (locally one sample carried 67% of the
   weight). Effective sample size is smaller than the sample count.

Scores can legitimately exceed 1.0. `metrics.md` has the long-form definition.

### Where the score currently stands (measured, 2026-08-24)

`notebooks/baseline_v1_classical.ipynb` — classical DoG + Hungarian, no training.
**0.834 on the leaderboard**, from `bank_15_25`
(`dog_scales_um=((1.5,4.0),(2.5,6.0))`, `downsample=(1,2,2)`), which scored 0.7607
on a 24-sample Kaggle train subset (up from `multiscale`'s 0.795 LB / 0.7549 train,
`dog_scales_um=((1.2,3.5),(2.0,5.0))`). A 26-sample local run of the single-scale
default scores 0.7320.

The detection-config sweep is now considered **exhausted** — the notebook's
`EXPERIMENTS` grid holds only a handful of combinations of already-confirmed wins
(tighter `max_link_um`, cheaper `downsample`, pushing the DoG scale pair further),
not another parameter search. Sixteen prior experiments moved the score +0.028
total and the top five sit within 0.015 of each other, plausibly within noise at
n=24. Further gains are expected from algorithm changes (linking, divisions), not
more detection tuning — see below.

The pipeline is **linking-limited, not detection-limited** — both remaining levers
are in the linker:

- **Edge ceiling.** Feeding the current detections to a *perfect* linker would reach
  edge Jaccard **0.926** vs **0.766** achieved. ~0.16 is reachable by linking alone,
  only 0.074 needs better detection. (`linking_ceiling()`, notebook §14.)
- **Divisions score 0/20** (`0 TP / 0 FP / 18 FN` on the 24-sample run) while **6/6**
  GT divisions have parent *and* both daughters detected. Pure linking failure; the
  term is worth 0.1 and returns 0. Because division TP/FP/FN are pooled **globally**
  across ~24 videos for ~18 true divisions (well under one per video), the term
  rewards precision, not coverage — emitting a handful of FP per video is enough to
  erase it (the old `division_pass` heuristic scored 2 TP / 522 FP → 0.004). A fix
  needs a geometric fork scorer (daughter separation, symmetry, opposition, parent-
  midpoint distance — see "Division geometry" below) plus a hard per-video cap on
  emitted forks (~1–2), not a looser radius.
- **Recall is saturated** at 0.95–0.98 and now *anti*-correlates with score
  (`corr = −0.797`): past saturation, extra detections split cells and steal the
  bipartite node match, creating FP edges. Precision beats recall in this regime.
- **The over-detection penalty is a rounding error, not a lever.** `adj_edge_jaccard`
  differs from raw `edge_jaccard` by ≤2.4% even at `baseline`'s +24% node ratio, and
  by 0.5% at `bank_15_25`'s +3.5%. Do not tune against `total_node_ratio`.
- **`tau` is inert** (0.0005 edge-Jaccard spread); the DoG scale pair is the lever
  (0.15 spread). `nms_radius_um` is the cleanest node-count control — but
  `bank_15_25` shows σ can move the score at a *fixed* node count/recall
  (σ_small 1.2→1.5 bought +0.010 edge-Jaccard against `ms_nms25` at matched node
  count), i.e. it is a genuine localisation gain, not just a count effect.
- **Division geometry:** real daughters sit 4.8–8.3 µm from the parent (median 6.0),
  *farther* than ordinary inter-frame motion (~2–3 µm). The old nearest-unmatched-child
  heuristic therefore selected noise and rejected daughters — `division_radius_um`
  3.5 fires on 0% of real divisions, 5.0 on 17%. It is disabled by default.

**Two important couplings**, both of which break one-factor-at-a-time sweeps:

- σ in voxels is `σ_µm / effective_scale`, so coarsening `downsample` shrinks every
  DoG kernel. At `(1,4,4)` the default `σ_small=1.2 µm` is 0.74 voxels — barely a
  blur — so coarse-downsample experiments must carry rescaled σ. But rescaling isn't
  automatically right either: on the 24-sample run, `ms_ds3_sig` (rescaled σ, ratio
  −0.14) beat `ms_ds3` (default σ), reversing the earlier 3-sample result — the low
  side of the detection curve is flat enough that under-detecting with rescaled σ is
  safe, contrary to the original 3-sample finding.
- `max_link_um` and division handling interact: a tight gate looks good only while
  divisions score zero.

Per-config results live in `results/baseline_v1/` (`comparison.csv` plus one
per-sample CSV per experiment). Compare configs with **paired per-sample deltas**,
not pooled aggregates — between-sample SD is ~0.17 against ~0.045 between configs,
so pairing is worth roughly 18× in sample size. Note: leaderboard deltas do not
track train deltas 1:1 — train moved +0.006 (0.7549→0.7607) between the last two
submissions while LB moved +0.039 (0.795→0.834); with only 4 test videos the LB
number carries substantial variance of its own, so treat it as a directional check,
not a precise score.

### v2 — `notebooks/baseline_v2_motion_ilp.ipynb` (implemented, not yet submitted)

All three planned next steps are built. v2 copies v1, leaves the **detector
bit-identical** (asserted), and replaces everything downstream. Every new field is an
`ASSEMBLY_FIELDS` knob, so the whole 12-config grid costs **one** detection pass per
sample; `results/baseline_v2/`, `predictions/baseline_v2/` keep it separate from v1.

Linkers are now **whole-sequence** (`linker(coords_per_frame, scale, cfg) -> (E,2)`),
because velocity state and a video-wide division cap cannot be expressed one frame pair
at a time. `check_pipeline()` grew from 3 checks to 10; check 4 asserts
`linker="hungarian"` is still bit-identical to v1's per-pair loop.

**The ILP** is a direct MILP through `scipy.optimize.milp` (HiGHS) — not
`td.solvers.ILPSolver`, which cannot express a global division cardinality constraint.
Its constraint matrix is **block-diagonal by frame pair**, so it costs ~3 s/sample
against Hungarian's ~1 s, and `ilp_window` is a pure batching knob that provably cannot
change the answer (asserted). Divisions use a two-pass scheme: solve uncapped, rank all
forks video-wide, then **remove** every non-top-K fork variable and re-solve. Removing
rather than banning matters — ban only the chosen ones and the re-solve buys a different
fork at the same node.

**Measured, 11 configs × 6 local samples** (single embryo `44b6`, so directional only):
two-pass linking **+0.018** on its own, `v2_tp_gap2` **+0.032** (best), ILP at σ=4.0
**+0.020**, ILP at σ=2.0 **−0.137**.

Four findings worth carrying forward:

- **`ilp_sigma_um` is the ILP's real knob and the curve is monotone** over the range
  tested: σ = 2 → 3 → 4 gives −0.137 → −0.012 → **+0.020**, and it has not turned over.
  Default is now 4.0; the grid brackets it with 3.0 and 6.0. The failure mode is
  *under*-linking, not over-linking.
- **Gap repair reverses sign in v2.** v1 measured it negative (0.715→0.700) and left it
  off; on top of two-pass linking it is the single biggest win. Better links mean the
  bridged track ends really are the same cell — the condition v1 said it was waiting for.
- **Short-track pruning costs** (+0.014 vs plain twopass's +0.018): it removes real
  fragments, not just noise. Off by default.
- **Division geometry is measured, not guessed** — read off the 6 local GT divisions:
  separation **8.75–14.65 µm** (median 11.04), parent→daughter 4.48–8.09, cos −0.98..−0.62,
  symmetry **0.069**–0.997, against ordinary motion of 1.72 µm median / 4.08 p95. Two
  traps: a 12 µm separation ceiling (the natural guess) rejects real divisions, and
  symmetry is a *weak* discriminator — one real division has a daughter that barely moved
  — so it is a degenerate-case gate only, never multiplied into the score. Daughter edges
  also need their own `ilp_div_sigma_um` (6.0): at σ=3 they are worth −1.0 to −3.6 each,
  so a flat bonus would never fire. The fork coefficient cancels the continuation weights
  and re-adds them under the division sigma, which decouples the two parameters.

**Divisions still score 0 locally** (`0 TP / 0 FP / 3 FN`). The cap held — no FP explosion,
unlike v1's 2 TP / 522 FP — but the emitted forks missed the 3 annotated divisions in the
subset. At ~0.2% annotation density that is near-uninformative; `fork_score_separation()`
(§14) is the diagnostic that can settle it before tuning `ilp_div_bonus`.

**Next:** run the grid on Kaggle at `EVAL_N=25`. Local rankings of close configs do not
transfer (26 samples, one embryo), so the σ direction and the gap-repair sign flip are the
findings to trust; the ordering among the top rows is not.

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
Separately, `CELLMOT_BUNDLE_DIR` tells `kaggle_offline/kaggle_setup.py` where the
bundle is. All are read at **import time**, so set them before importing `dataspec`.

On Kaggle, set these explicitly rather than relying on discovery: a Dataset mounts
at `/kaggle/input/<slug>` in some notebook versions and
`/kaggle/input/datasets/<owner>/<slug>` in others. `find_bundle()` deliberately does
not glob — it tries `root=` → `$CELLMOT_BUNDLE_DIR` → its own directory, then raises
listing what it tried.

## Kaggle offline bundle

`kaggle_offline/` is uploaded as a Dataset; a no-internet notebook then runs
`kaggle_setup.install()`. The bundle deliberately **excludes torch, triton, and
the nvidia/cuda stack** — Kaggle ships those and they'd add several GB. It
includes what Kaggle lacks: `tracksdata` (built from a pinned git commit; not on
PyPI), `geff`, `ilpy`, `pyscipopt`, `rustworkx`, `zarr` 3.x, and the rest of the tree.

The bundled `tracking_cellmot` wheel is rebuilt with its `git+` direct reference
rewritten to a plain name and `torch>=2.9.1` relaxed to `torch` — a `git+` URL
can never resolve under `--no-index`.

### The runtime is measured, not assumed

`scripts/kaggle_probe_and_pin.py` was run in a real notebook; raw output is
committed under `probe/`. It found **Python 3.12.13 / cp312**, glibc 2.35,
Tesla T4, torch 2.10.0+cu128 — the bundle had been built for **cp311**, so its
22 cp311 wheels would have been rejected outright by `pip --no-index`.

Consequences, all now baked in:

- `build_kaggle_bundle.sh` defaults to `PY_VERSION=3.12 / PY_TAG=312`.
- `kaggle-constraints.txt` (repo root) is the measured post-install freeze, so
  the resolve pins to image versions instead of upgrading them. Local version
  suffixes are stripped (`torch==2.10.0+cu128` → `2.10.0`) — `+cu128` exists
  only on the PyTorch index and can never resolve on PyPI.
- `kaggle_offline/pins.txt` lists the **19** packages Kaggle actually lacks.
  Step 3/5 downloads exactly those with `--no-deps` (the manifest is already the
  complete delta; resolving deps just re-downloads what Kaggle ships). Bundle
  went 75 wheels / 318 MB → **21 wheels / 134 MB**.
- Only one upgrade is forced: `polars` 1.35.2 → 1.43.2, because `tracksdata`
  requires `polars>=1.36`. Pinning `numpy==2.0.2`, `scipy==1.16.3`,
  `numba==0.60.0`, `llvmlite==0.43.0`, `pyarrow==24.0.0`, `pillow==11.3.0` to
  image versions is satisfiable and all functional checks pass under it.
- A few wheels are `cp311-abi3`/`cp310-abi3` (`imagecodecs`, `blosc2`,
  `rustworkx`, `polars-runtime-32`). Correct — stable ABI is forward-compatible,
  and these are the exact filenames pip fetched on Kaggle.

Re-run the probe whenever Kaggle bumps its image. Two probes exist, both run in
a Kaggle cell:

- `scripts/probe_kaggle_env.py` — stdlib-only, works with Internet off. Prints
  the Python version, wheel tags, and a constraints block.
- `scripts/kaggle_probe_and_pin.py` — the thorough one, needs **Internet on**.
  Freezes the stock image, does a dual dry-run resolve (unconstrained vs. with
  `torch`/`numpy`/`scipy`/… pinned to image versions) to show exactly which
  upgrades are being forced, really installs, then import- and functionally
  smoke-tests the result (ilpy LP solve, zarr 3 API, numba JIT, torch CUDA
  matmul, …). Emits `kaggle-constraints.txt` (full freeze),
  `kaggle-bundle-pins.txt` (only what Kaggle lacks — the true `wheels/`
  manifest), `kaggle-wheel-urls.txt`, and a compressed JSON blob.
  `--no-install` runs its read-only phases locally.

Saving the emitted `kaggle-constraints.txt` at the repo root makes the build
script pin to versions already in the image instead of upgrading them — the
`CONSTRAINTS` hook in `build_kaggle_bundle.sh` picks it up automatically;
`kaggle-bundle-pins.txt` becomes `kaggle_offline/pins.txt`.

Local venv (3.12.3) and Kaggle (3.12.13) now agree on the minor version, so
resolved versions largely match. They are not identical: the constraints file
holds Kaggle to its older image versions (e.g. numpy 2.0.2 / numba 0.60.0 there
vs. 2.5.2 / 0.67.0 locally), which is deliberate.

Gotcha: `uv` splits its `--constraints` value on whitespace and this project's
path contains a space, so the build script hands `uv` a copy in `$WORK` rather
than the path under `$ROOT`.

## The classical baseline notebook

Both notebooks share this structure; `baseline_v2_motion_ilp.ipynb` differs only in
adding §6b (the ILP), the v2 post-processing in §7, seven more asserts in
`check_pipeline()`, and `fork_score_separation()` in §14.

`notebooks/baseline_v1_classical.ipynb` is self-contained: cell 1 holds **every** path
and run knob as a hardcoded variable (nothing globs or auto-detects; the values are
exported to `CELLMOT_*` before `dataspec` is imported), cell 2 holds the `Config` and the
`EXPERIMENTS` grid, and everything after that is function definitions.

**`MODE` is the switch that matters.** Kaggle re-executes the whole notebook on submit and
keeps the `submission.csv` *that* run writes, so the grid must not run then:

- `MODE = "experiment"` — run the grid, score on train, submit whatever won. It prints the
  exact `BEST_EXPERIMENT = '<name>'` line to paste back into cell 1.
- `MODE = "submit"` — skip the grid, checks, calibration and figure; predict the test set
  with `BEST_EXPERIMENT` alone. One pass, ~1 min on the 4 test zarrs.

Other things worth knowing before editing it:

- **Detection is cached across configs.** `run_sample` is split into `detect_sample`
  (~90% of the cost) and `assemble_graph`; the grid groups experiments by
  `detection_key(cfg)` over `DETECTION_FIELDS` and detects once per group. An `assert`
  requires every `Config` field to be classified detection / assembly / run — **add a
  field and you must classify it**, or the grid will silently reuse stale detections.
- **Scoring is serial on purpose.** Threads give 0.97× (the metric is GIL-bound) and a
  fork-based process pool deadlocks, because the parent holds a CUDA context by then.
- `FRAME_BATCH` batches timepoints as the conv batch dimension (1.6× on detection); it is
  a speed knob only and is *not* part of `detection_key`.
- `EVAL_N` picks a seeded, **embryo-stratified** train subset. The real train set is 199
  zarrs against 4 test zarrs, so scoring all of train is not viable.
- The full data set is 199 train / 4 test; local `sample_pairs_train/` is 26 samples of
  the single embryo `44b6`, so local rankings of close configs do not transfer.

## GPU

Working. `torch.cuda.is_available()` is `True` on the GTX 1650 (driver
580.173.02, matches `torch 2.13.0+cu130`). Training and inference can run on
GPU — no CPU fallback needed. Note the 4 GB VRAM is tight for the baseline's
default `batch_size=16`; lower it if you hit OOM.

## Visualisation

`notebooks/explore_sample.ipynb` is the data viewer — 2D slices with `t`/`z`
sliders, a time montage, orthogonal MIPs, 3D single frames, an optional
prediction-vs-GT comparison, and a sanity table over every sample (including the
102-file completeness check). Change `SAMPLE` in §1; nothing else is dataset-specific.
It reads **one frame at a time** from zarr via `open_dataset(..., load_image=False)`
plus `zarr.open(ds.zarr_path)["0"]`, so the full `(100,64,256,256)` stack is never
materialised. Committed with outputs cleared — an executed plotly volume alone is
~3 MB.

The viz stack is **not** in `pyproject.toml`; it was installed straight into the venv,
which is deliberate — `kaggle_offline/` builds from `pins.txt` + `kaggle-constraints.txt`
and never from `.venv`, so this cannot leak into the bundle:

```bash
uv pip install --python .venv matplotlib ipywidgets ipykernel plotly nbconvert
.venv/bin/python -m ipykernel install --user --name biohub-cellmot \
  --display-name "Biohub CellMot (.venv)"
```

The kernelspec lands under `~/snap/code/<ver>/.local/share/jupyter/kernels/` because
VS Code is a snap — that is correct, not a mistake, since the snap is what has to find it.

**VS Code's notebook renderer has no WebGL**, so plotly `Volume`/`Scatter3d` shown
inline fail with *"webgl not supported"*. Hence two escape hatches in §3:
`pop3d(fig, name)` writes standalone HTML (`include_plotlyjs="inline"`, ~7.7 MB, into
the gitignored `notebooks/_3d/`) and opens it in real Chrome, always printing the
`file://` URI in case a confined kernel cannot launch a browser; and
`show_frame_3d_mpl()` renders a matplotlib 3D scatter to PNG, which needs no WebGL and
displays inline. Note `pop3d` genuinely launches Chrome, which **hangs headless
`nbconvert` runs** — trim §3 or expect to kill the run.

Verifying the notebook end to end is slow (~10 min, dominated by §5 opening every
`.geff`). `--ExecutePreprocessor.kernel_name=biohub-cellmot` is required, and the run
must start from the repo root so §0's walk-up finds `kaggle_offline/`.

## Reference docs in this repo

- `README.md` — environment setup steps, pointwise.
- `docs/tracking_cellmot_api.md` — full API surface of the module.
- `docs/baseline_models_and_training.md` — models, dataset classes, losses,
  hyperparameters (including where `train()` defaults and CLI defaults disagree),
  and a ranked list of where the baseline leaves headroom.
