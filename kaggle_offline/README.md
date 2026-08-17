# CellMot Offline Environment

Everything needed to run `tracking-cellmot` inside a **no-internet Kaggle
notebook**. Upload this directory as a Kaggle Dataset and install from it with
`pip --no-index`.

```
kaggle_offline/
├── wheels/                 wheels — only what Kaggle lacks (see below)
├── pins.txt                the manifest of what wheels/ must carry (from the probe)
├── repo/                   YOUR package — installable, the source of every build
│   ├── pyproject.toml      tracking-cellmot metadata (hatchling, src layout)
│   ├── src/tracking_cellmot/   the library: io, metrics, division_metrics, models/
│   └── scripts/            YOUR working scripts (dataspec.py, train/predict/eval, ...)
├── kaggle_setup.py         one-call installer for notebooks
├── dataset-metadata.json   for `kaggle datasets create`
└── README.md
```

## Ownership — read this first

All of `repo/` is **yours** — both `src/tracking_cellmot/` (the library) and
`scripts/` (the pipeline). Edit it directly; it is never regenerated or
overwritten. It is the single source of truth: the local `.venv` editable-installs
from it (`uv pip install --python .venv -e ./kaggle_offline/repo`) and
`scripts/build_kaggle_bundle.sh` builds the bundled `tracking_cellmot` wheel from
the same `src/`. The build script only writes `wheels/` and the project's
`requirements.txt`; it reads `repo/` and never writes into it.

`kaggle-cell-tracking-competition/` (one level up, not part of this bundle)
stays a **pristine, unmodified** clone of the organizers' repo. Nothing installs
from it anymore — it exists purely as an upstream reference to `git pull` and
diff against when they patch the scoring metric:

```bash
diff -ru kaggle-cell-tracking-competition/src/tracking_cellmot \
         kaggle_offline/repo/src/tracking_cellmot
```

If you want to change how paths resolve, fork the training loop, or patch a
metric, do it in `repo/` — never in that clone.

`repo/scripts/dataspec.py` here already diverges from upstream: paths are
env-driven and the Kaggle competition slug is auto-discovered rather than
hardcoded (see "Data paths" below).

## Target runtime

Wheels are built for **CPython 3.12, linux x86_64 (manylinux_2_28)**. This is
**measured, not assumed** — `scripts/kaggle_probe_and_pin.py` run in a real
notebook reported:

| | |
|---|---|
| Python | 3.12.13 (cp312), pip 24.1.2 |
| platform | Linux x86_64, glibc 2.35 (so manylinux_2_28 wheels are accepted) |
| GPU | Tesla T4, 14.56 GB, capability 7.5 |
| torch | 2.10.0+cu128 |
| competition mount | `/kaggle/input/competitions/biohub-cell-tracking-during-development` |

Raw probe output is committed under `probe/` at the repo root. Re-run the probe
if Kaggle bumps its image; if the Python version moves, rebuild with e.g.
`PY_VERSION=3.13 PY_TAG=313 bash scripts/build_kaggle_bundle.sh`.

Note that a few wheels here are tagged `cp311-abi3` or `cp310-abi3`
(`imagecodecs`, `blosc2`, `rustworkx`, `polars-runtime-32`). That is correct —
the stable ABI is forward-compatible, and these are the exact files pip itself
fetched on Kaggle.

## What is and isn't bundled

**Bundled** — only what the Kaggle image does *not* already provide at a usable
version. `pins.txt` is that manifest, and it comes straight from the probe's
measured before/after diff. 21 wheels, 134 MB:

- **absent from the image entirely** — `bidict`, `donfig`, `geff`, `geff-spec`,
  `ilpy`, `imagecodecs`, `numcodecs`, `pyscipopt`, `rustworkx`, `zarr` 3.x
- **present but too old** — `blosc2`, `dask`, `polars`, `polars-runtime-32`,
  `rich`, `scikit-image`, `sqlalchemy`, `tqdm`, `typing-extensions`
- **built from source** — `tracksdata` (pinned git commit), `tracking-cellmot`

`polars` 1.35.2 → 1.43.2 is the one upgrade that is genuinely forced:
`tracksdata` requires `polars>=1.36`. Every other upgrade is incidental.

**Not bundled, on purpose** — everything Kaggle already ships at a good version:
`numpy`, `scipy`, `pyarrow`, `numba`, `llvmlite`, `pillow`, `networkx`,
`tifffile`, `pydantic`, and the rest. `kaggle-constraints.txt` at the repo root
pins these so a rebuild can never decide to upgrade them; the probe confirmed
that pinning them is satisfiable and that the result imports and runs.

**Not bundled** — `torch`, `triton`, and the `nvidia-*` / `cuda-*` CUDA
runtime. Kaggle's image already provides these and they would add several GB.
The bundled `tracking_cellmot` wheel declares a plain `torch` requirement
(rather than `repo/pyproject.toml`'s `torch>=2.9.1`) so it installs against
whatever Kaggle ships. The `tracksdata @ git+…` direct reference is likewise
rewritten to a plain name at build time — a `git+` URL can never resolve under
`--no-index`. Both rewrites happen on a temp copy; `repo/pyproject.toml` keeps
the un-rewritten form, which is what the local editable install wants.

## What to upload

**Only this directory** (`kaggle_offline/`). Nothing else from the project —
`requirements.txt`, `README.md`, `docs/`, or `kaggle-cell-tracking-competition/`
itself — is needed on Kaggle; those are local-side build inputs. Competition
data comes from the competition mount, not from you.

| Part | Needed? |
|---|---|
| `wheels/` | **Always.** `tracksdata`, `geff`, `ilpy`, `zarr` 3.x etc. aren't in the Kaggle image and can't be installed offline without it. |
| `kaggle_setup.py` | Yes — or inline the pip command yourself. |
| `repo/scripts/` | Your working code: `dataspec.py`, and whatever else you build here or eventually fold into the notebook directly. |
| `repo/src/`, `repo/pyproject.toml` | Small, and worth uploading: the library already ships compiled into `wheels/tracking_cellmot-*.whl`, but having the source alongside lets you patch and `pip install -e` it from inside the notebook. |

Note a Kaggle Dataset is immutable per version — bump a new version only when
`wheels/` changes (a dependency was added or retargeted), not on every edit to
your own scripts, which you can iterate on inside the notebook without
re-uploading anything.

## Upload

**Before the first upload**, put your Kaggle username in `dataset-metadata.json` —
it ships with a literal `USERNAME` placeholder and `datasets create` fails on it:

```json
{ "id": "your-kaggle-username/cellmot-offline-env" }
```

Then:

```bash
kaggle datasets create -p kaggle_offline --dir-mode zip     # ~134 MB

# later updates (wheels changed)
kaggle datasets version -p kaggle_offline --dir-mode zip -m "rebuild wheels"
```

Strip stale bytecode first — `.pyc` files are dead weight and a cp311 `.pyc` left over
from an older build is actively confusing:

```bash
find kaggle_offline -name __pycache__ -type d -exec rm -rf {} + 
```

## Verify the upload

`notebooks/kaggle_smoke_test.ipynb` is the acceptance test. Upload it as a Kaggle
notebook, attach **both** this Dataset and the competition, set Internet **off** and
Accelerator **GPU**, then Run All. It checks, in order: the wheels install; the runtime
is still cp312; every pin in `pins.txt` landed at exactly that version; every package
imports; the compiled ones actually run (ilpy solves an LP, numba JITs, CUDA does a
matmul); `tracking_cellmot` and all of `repo/scripts` import; `dataspec` resolves against
the real competition mount; a real `.zarr` frame reads non-blank; the model does a
forward pass; and scoring the ground truth against itself is a perfect match.

The final cell prints a tally and raises if anything failed.

## Use in a notebook

Attach the dataset, turn **Internet off**, then as the first cell:

```python
import os, sys

BUNDLE   = "/kaggle/input/datasets/<you>/cellmot-offline-env"   # contains wheels/
DATA_DIR = "/kaggle/input/competitions/biohub-cell-tracking-during-development/train"

os.environ["CELLMOT_BUNDLE_DIR"] = BUNDLE     # read by kaggle_setup
os.environ["CELLMOT_DATA_DIR"]   = DATA_DIR   # read by repo/scripts/dataspec.py
os.environ["CELLMOT_OUTPUT_DIR"] = "/kaggle/working"

sys.path.insert(0, BUNDLE)
import kaggle_setup
kaggle_setup.install()
```

**Set the paths explicitly — nothing is auto-discovered.** Kaggle mounts a Dataset
at `/kaggle/input/<slug>` in some notebook versions and at
`/kaggle/input/datasets/<owner>/<slug>` in others; guessing between the two fails
in confusing ways. Copy the exact path from the Kaggle file browser. `BUNDLE` is
the folder that *directly* contains `wheels/`, `repo/` and `kaggle_setup.py`.

`find_bundle()` resolves in this order, and raises with the paths it tried rather
than searching: the `root=` argument → `$CELLMOT_BUNDLE_DIR` → `kaggle_setup.py`'s
own directory (it ships at the bundle root, so once importable its location *is*
the bundle). `install()` then exports the resolved path back to
`$CELLMOT_BUNDLE_DIR` so everything else agrees on one value.

`dataspec.py` reads its variables at **import time**, so set them before importing
it — the cell above guarantees that by running first.

`install()` runs in two steps. It first applies `pins.txt` with `--no-deps`, then
resolves `tracking-cellmot`. The first step is not redundant: **pip will not upgrade
a package whose installed version already satisfies the requirement**, and most of
this tree is loosely specified (`dask`, `rich`, `tqdm`, `typing-extensions` and
`blosc2` carry no bound at all; `scikit-image>=0.24.0`; `sqlalchemy>=2`). Kaggle's
older copies satisfy all of those, so resolving `tracking-cellmot` alone leaves seven
packages at their image versions and you run an untested combination. Only
`polars>=1.36.0` is tight enough to force its own upgrade.

The install then appends `repo/scripts` to `sys.path` and prints resolved versions.
If the resolve fails because torch is missing, it retries in two steps: the
`tracksdata` tree (which needs no torch), then `tracking-cellmot` with `--no-deps`.

Equivalent manual form:

```python
!pip install -q --no-index --find-links=$BUNDLE/wheels tracking-cellmot
import sys; sys.path.append(f"{BUNDLE}/repo/scripts")
```

Then the wheel-installed library and your own scripts are both importable:

```python
from tracking_cellmot.io import open_dataset, save_graph
from tracking_cellmot.metrics import evaluate, summarise
from tracking_cellmot.models import TemporalUNet3D, SimpleNodeTransformer

import dataspec   # repo/scripts — your version, env-driven paths
```

## Data paths

`repo/scripts/dataspec.py` resolves `DATASET_PATH` in this order:
`$CELLMOT_DATA_DIR` → auto-discovered Kaggle competition mount
(`$KAGGLE_INPUT/competitions/*/train`, matched by containing `.zarr` files, no
hardcoded slug) → local `<repo>/data/train`. Outputs (`WEIGHTS_PATH`,
`PREDICTIONS_PATH`, `RESULTS_PATH`) default to `/kaggle/working` on Kaggle
(writable) rather than the read-only installed package directory.

```python
import os
os.environ["CELLMOT_DATA_DIR"] = "/kaggle/input/competitions/biohub-cell-tracking-during-development/test"
```

Check what resolved with `dataspec.describe()` or `python dataspec.py`. See
`README.md` in the project root for the full variable list.

## Verifying

```python
import kaggle_setup; kaggle_setup.verify()
```

Prints versions for torch, numpy, zarr, polars, tracksdata, geff and confirms
`tracking_cellmot` imports.

## Caveat on version upgrades

pip will only replace a Kaggle-provided package when the bundle's constraints
demand it (e.g. `tracksdata` needs `polars>=1.36`, `numpy>2`). If an upgrade
does fire — most plausibly `numpy` — other compiled packages in the image can
break. If you hit that, install with `--no-deps` against an explicit list, or
rebuild the bundle with a `kaggle-constraints.txt` pinned to the versions
already in the Kaggle image (see `scripts/probe_kaggle_env.py`).
