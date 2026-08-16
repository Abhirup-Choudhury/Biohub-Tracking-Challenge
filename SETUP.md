# Environment Setup

Two environments, one dependency tree:

- **Local** — a `uv` venv at `.venv` with the competition module installed editable.
- **Kaggle (no internet)** — a wheel bundle in `kaggle_offline/` you upload as a Dataset.

| File | Purpose |
|---|---|
| `requirements.txt` | Full pinned tree (99 pins), resolved for py3.11 / manylinux_2_28 |
| `requirements-kaggle.txt` | Direct install targets for the offline bundle |
| `scripts/build_kaggle_bundle.sh` | Regenerates `requirements.txt` + `kaggle_offline/wheels/` only — **never touches `kaggle_offline/repo/`** |
| `kaggle_offline/wheels/` | 75 wheels (318 MB), rebuilt by the script above |
| `kaggle_offline/repo/scripts/` | Your own working scripts — hand-edited, never regenerated |

**Ownership split:** `kaggle-cell-tracking-competition/` is a pristine,
unmodified clone of the organizers' repo — never edit files in it, only
`git pull`. `kaggle_offline/repo/scripts/` is where you actually work; it was
seeded from the clone once but now diverges freely (`dataspec.py` there
already does — see below).

---

## Local development

Already set up. To recreate from scratch:

```bash
uv venv --python 3.12
uv pip install --python .venv -e ./kaggle-cell-tracking-competition
```

Verify:

```bash
.venv/bin/python -c "
from tracking_cellmot.metrics import evaluate, summarise
from tracking_cellmot.models import TemporalUNet3D, SimpleNodeTransformer
import torch, zarr, tracksdata
print(torch.__version__, zarr.__version__, tracksdata.__version__)"
```

Optional extras:

```bash
uv pip install --python .venv -e './kaggle-cell-tracking-competition[viz]'   # napari
uv pip install --python .venv pytest                                        # test suite
```

### Data

Training data lives in `sample_pairs_train/` — 26 `.zarr` + `.geff` pairs, all
from embryo `44b6`. Point the scripts at it with:

```bash
export CELLMOT_DATA_DIR="$PWD/sample_pairs_train"
```

Otherwise `dataspec.DATASET_PATH` falls back to `<repo>/data/train`, which
doesn't exist here.

Verified working end to end:

```
26 datasets with .zarr+.geff
all shapes (100, 64, 256, 256), scale (1.625, 0.40625, 0.40625)
GT totals: 6689 nodes, 6556 edges
44b6_0113de3b scored against itself -> edge_tp=50 fp=0 fn=0, score 1.0
```

A 27th sample, `44b6_706092f0`, was **deleted**: its `.zarr` held only 8 of the
declared 100 timepoint chunks (42 MB vs the usual ~400 MB). Zarr returns the
fill value for missing chunks rather than raising, so it would have loaded as a
mostly-blank volume with no error while its `.geff` still claimed full ground
truth. If you re-download the competition data, re-check that sample.

Every remaining store has the full 102 internal files. To re-verify after any
data change:

```bash
for d in sample_pairs_train/*.zarr; do echo "$(find $d -type f | wc -l) $d"; done | sort -n | head
```

`list_datasets()` only checks that both `.zarr` and `.geff` exist — it does not
validate chunk completeness.

### Test suite

```bash
cd kaggle-cell-tracking-competition && ../.venv/bin/python -m pytest -q -m "not slow"
```

Current result (full run, no `-x`): **107 passed**, 1 deselected (slow), 3
failed, 12 errors. Every one of the 15 non-passing tests requires sample
`6bba_c328f2fd`, which isn't in the local `sample_pairs_train/` subset (`44b6`
only) — set `CELLMOT_DATA_DIR` and it's still missing, since the sample itself
doesn't exist locally. Not a packaging problem: run with `-x` to see this as a
single early stop, or grep the output for `6bba_c328f2fd` to confirm every
failure/error traces to it.

### ⚠️ GPU unusable — two independent problems

The GPU hardware is fine (`GeForce GTX 1650 Mobile`, Turing / sm_75, visible on
PCI at `01:00.0`). Two separate things are broken.

#### Problem 1 — the NVIDIA kernel module isn't built for the running kernel

```
running kernel:            6.8.0-137-generic
nvidia module installed:   linux-modules-nvidia-570-open-6.8.0-71-generic
lsmod | grep nvidia:       (nothing)
/dev/nvidia*:              does not exist
modprobe nvidia:           FATAL: Module nvidia not found
```

The kernel was upgraded from `6.8.0-71` to `6.8.0-137`, but the matching
prebuilt NVIDIA module package was never installed, and `dkms` isn't installed
either — so nothing rebuilds the module across kernel upgrades. That's why
`nvidia-smi` reports *"couldn't communicate with the NVIDIA driver"*: the
userspace driver (`nvidia-driver-570-open`, `nvidia-utils-570`) is installed,
but there's no kernel module for it to talk to.

Fix — either install the prebuilt module for the current kernel:

```bash
sudo apt update
sudo apt install linux-modules-nvidia-570-open-$(uname -r)
sudo modprobe nvidia && nvidia-smi
```

or, more durable, switch to DKMS so it rebuilds automatically on every kernel
update:

```bash
sudo apt update
sudo apt install dkms nvidia-dkms-570-open linux-headers-$(uname -r)
sudo modprobe nvidia && nvidia-smi
```

A reboot is the safest way to load it cleanly. (Booting the older
`6.8.0-71-generic` from the GRUB menu also works as a stopgap, since its module
package is still installed.)

#### Problem 2 — torch is built for a newer CUDA than driver 570 supports

Driver **570.169** tops out at **CUDA 12.8**. The resolved wheel is
`torch 2.13.0+cu130`, built against **CUDA 13.0**, which needs a **580+**
driver. So even after Problem 1 is fixed, this build won't initialise —
that's the *"driver too old (found version 12080)"* warning.

Pick one:

```bash
# (a) keep driver 570, use a CUDA 12.8 torch build   <- least disruptive
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu128

# (b) or upgrade the driver to a 580 series and keep torch+cu130
sudo apt install nvidia-driver-580-open
```

CPU-only is enough for metrics, I/O and submission conversion, but not training:

```bash
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cpu
```

Training needs CUDA — `train_epoch` calls `torch.cuda.synchronize()`,
`open_dataset` defaults to `device="cuda"`, and
`img_proc.resample_image_to_isotropic` hard-calls `.cuda()`. Note also that a
4 GB GTX 1650 is tight for the default `batch_size=16`; expect to lower it.

Note the local venv is Python 3.12 and resolves slightly differently from the
py3.11 Kaggle lock (`zarr` 3.3.0 / `numpy` 2.5.2 locally vs 3.1.6 / 2.4.6 pinned).
Nothing in the module depends on the difference, but pin locally with
`uv pip install --python .venv -r requirements.txt` if you want them identical.

---

## Kaggle offline environment

### Step 0 — probe the Kaggle image first

The bundle's wheels are tagged for a specific Python version. Confirm the target
before building rather than assuming it: paste
[`scripts/probe_kaggle_env.py`](scripts/probe_kaggle_env.py) into a Kaggle cell
and run it. It prints the Python/ABI tag, the accepted wheel tags, which
specialist packages are missing, and a `constraints` block.

If the reported Python isn't 3.11, rebuild with the right target:

```bash
PY_VERSION=3.12 PY_TAG=312 bash scripts/build_kaggle_bundle.sh
```

To avoid upgrading packages already in the image, save the probe's CONSTRAINTS
block as `kaggle-constraints.txt` in the project root — the build script picks
it up automatically and pins the resolve to those versions.

### Path configuration

`kaggle_offline/repo/scripts/dataspec.py` hardcodes nothing (this is the copy
you own — see "Ownership split" above; the pristine clone's `dataspec.py` still
has the original hardcoded Kaggle path and is left alone). It resolves via
environment variables, then Kaggle auto-discovery, then repo-relative defaults:

| Variable | Controls |
|---|---|
| `CELLMOT_DATA_DIR` | dataset directory |
| `CELLMOT_OUTPUT_DIR` | base for `predictions/`, `results/`, `weights/` |
| `CELLMOT_PREDICTIONS_DIR` / `CELLMOT_RESULTS_DIR` / `CELLMOT_WEIGHTS_DIR` | individual overrides |
| `CELLMOT_COMPETITION_SLUG` | competition folder name, if auto-discovery is ambiguous |
| `KAGGLE_INPUT_DIR` / `KAGGLE_WORKING_DIR` | mount points (lets you simulate Kaggle locally) |

The competition slug is discovered by globbing `$KAGGLE_INPUT/competitions/*/train`
for a folder containing `.zarr` samples, so a renamed competition still works.
On Kaggle, outputs default to `/kaggle/working` (writable) rather than the
installed package directory (read-only). Check what resolved with:

```bash
python kaggle_offline/repo/scripts/dataspec.py
```

### Upload

Full details in [`kaggle_offline/README.md`](kaggle_offline/README.md). Short version:

```bash
# 1. Set your username in kaggle_offline/dataset-metadata.json
# 2. Upload
kaggle datasets create -p kaggle_offline --dir-mode zip
```

Then in a notebook with **Internet off**, attach the dataset and run:

```python
import sys; sys.path.insert(0, "/kaggle/input/cellmot-offline-env")
import kaggle_setup; kaggle_setup.install()
```

### What's bundled

The whole resolved tree **except `torch`, `triton`, and the `nvidia-*`/`cuda-*`
runtime** — Kaggle already ships those and they'd add several GB. The bundle
includes the packages Kaggle does *not* have: `tracksdata` (built from pinned
commit `7bfeaf84`), `geff`, `geff-spec`, `ilpy`, `pyscipopt`, `rustworkx`,
`zarr` 3.x, `numcodecs`, `bidict`, `psygnal`, `donfig`, `imagecodecs`.

Wheels target **CPython 3.11 / linux x86_64 (manylinux_2_28)**: 22 are
`cp311`-specific, the rest pure-Python or `abi3`. If Kaggle's image moves to a
different Python, bump `PY_VERSION`/`PY_TAG` in
`scripts/build_kaggle_bundle.sh` and rerun it.

### Why `repo/scripts/` is shipped alongside the wheel

Hatchling only packages `src/tracking_cellmot`, so the baseline
`train_unet_transformer` / `predict_unet_transformer` / `evaluate` / `dataspec`
modules are **not** in the wheel — the wheel is the library only.
`kaggle_offline/repo/scripts/` carries them (`kaggle_setup.install()` appends
it to `sys.path`), and doubles as your actual working directory: it's not
regenerated by the build script, so edits persist across rebuilds. `src/`,
`visualize/`, and `tests/` from the upstream module are deliberately **not**
duplicated here — `src/` because the wheel already supplies it, the other two
because they're not relevant to a notebook-first workflow.

### Verified

The bundle was tested by installing into a clean Python 3.11 venv with
`--no-index` and only torch preinstalled (mirroring Kaggle). Result: every
dependency resolved from the bundle, `tracking_cellmot` imported, and
`dataspec.py` resolved to the `kaggle_offline/repo/scripts/` copy (confirmed
via `dataspec.find_competition_dir` being present — that's the auto-discovery
this copy adds over upstream). Also verified the full rebuild script runs
end-to-end and leaves `kaggle_offline/repo/scripts/dataspec.py` byte-for-byte
unchanged (checksum compared before/after).

---

## Rebuilding everything

```bash
bash scripts/build_kaggle_bundle.sh
```

Needs internet, `uv`, and `git`. Re-resolves the tree, rewrites
`requirements.txt`, re-downloads wheels, and rebuilds the `tracksdata` and
`tracking-cellmot` wheels — **`kaggle_offline/repo/` is never touched**, so
your own scripts there survive every rebuild untouched.

Note it resolves `tracksdata` from `@main`, so a rebuild can pick up a newer
commit than the `7bfeaf84` currently pinned in `requirements.txt`.

The wheel download step pins three manylinux platform tags
(`manylinux_2_28_x86_64`, `manylinux_2_17_x86_64`, `manylinux2014_x86_64`) —
`pip --platform` does exact tag matching, not compatibility resolution, so a
package that only ever published an older tag (this has happened with
`google-crc32c`) needs its specific tag listed or the download fails outright.
The script downloads into a temp directory first and only swaps it into
`wheels/` on full success, so a failed rebuild never leaves the bundle empty.
