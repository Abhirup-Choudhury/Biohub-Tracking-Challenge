# CellMot Offline Environment

Everything needed to run `tracking-cellmot` inside a **no-internet Kaggle
notebook**. Upload this directory as a Kaggle Dataset and install from it with
`pip --no-index`.

```
kaggle_offline/
├── wheels/                 wheels — the full dependency tree (see below)
├── repo/
│   └── scripts/            YOUR working scripts (dataspec.py, train/predict/eval, ...)
├── kaggle_setup.py         one-call installer for notebooks
├── dataset-metadata.json   for `kaggle datasets create`
└── README.md
```

## Ownership — read this first

`repo/scripts/` is **yours**. Edit it directly; it is never regenerated or
overwritten. `scripts/build_kaggle_bundle.sh` only rebuilds `wheels/` and the
project's `requirements.txt` — it reads `tracking_cellmot`'s source from
`kaggle-cell-tracking-competition/` to build the wheel, but never writes into
that clone and never touches `repo/`.

`kaggle-cell-tracking-competition/` (one level up, not part of this bundle)
stays a **pristine, unmodified** clone of the organizers' repo. It exists only
to (a) supply `tracking_cellmot`'s source for wheel-building and (b) let you
`git pull` when they patch the scoring metric. If you want to change how paths
resolve, or fork the training loop, do it in `repo/scripts/` — never in that
clone.

`repo/scripts/dataspec.py` here already diverges from upstream: paths are
env-driven and the Kaggle competition slug is auto-discovered rather than
hardcoded (see "Data paths" below).

## Target runtime

Wheels are built for **CPython 3.11, linux x86_64 (manylinux_2_28)** — Kaggle's
assumed notebook image at build time. **Confirm this before trusting the
bundle**: run `scripts/probe_kaggle_env.py` in a Kaggle cell first. If the
Python version doesn't match, rebuild with e.g.
`PY_VERSION=3.12 PY_TAG=312 bash scripts/build_kaggle_bundle.sh`.

## What is and isn't bundled

**Bundled** — the whole tree resolved from `tracking_cellmot`'s `pyproject.toml`,
including the specialist packages Kaggle does not ship: `tracksdata` (built
from a pinned git commit), `geff`, `geff-spec`, `ilpy`, `pyscipopt`,
`rustworkx`, `zarr` 3.x, `numcodecs`, `bidict`, `psygnal`, `donfig`,
`imagecodecs`, plus common libs (`numpy`, `scipy`, `polars`, `pyarrow`, `dask`,
`scikit-image`, `numba`, …) so the resolve never needs the network.

**Not bundled** — `torch`, `triton`, and the `nvidia-*` / `cuda-*` CUDA
runtime. Kaggle's image already provides these and they would add several GB.
The bundled `tracking_cellmot` wheel declares a plain `torch` requirement
(rather than upstream's `torch>=2.9.1`) so it installs against whatever Kaggle ships.

## What to upload

**Only this directory** (`kaggle_offline/`). Nothing else from the project —
`requirements.txt`, `SETUP.md`, `docs/`, or `kaggle-cell-tracking-competition/`
itself — is needed on Kaggle; those are local-side build inputs. Competition
data comes from the competition mount, not from you.

| Part | Needed? |
|---|---|
| `wheels/` | **Always.** `tracksdata`, `geff`, `ilpy`, `zarr` 3.x etc. aren't in the Kaggle image and can't be installed offline without it. |
| `kaggle_setup.py` | Yes — or inline the pip command yourself. |
| `repo/scripts/` | Your working code: `dataspec.py`, and whatever else you build here or eventually fold into the notebook directly. |

Note a Kaggle Dataset is immutable per version — bump a new version only when
`wheels/` changes (a dependency was added or retargeted), not on every edit to
your own scripts, which you can iterate on inside the notebook without
re-uploading anything.

## Upload

```bash
# one-time: set your username in dataset-metadata.json ("id": "you/cellmot-offline-env")
kaggle datasets create -p kaggle_offline --dir-mode zip

# later updates (wheels changed)
kaggle datasets version -p kaggle_offline --dir-mode zip -m "rebuild wheels"
```

## Use in a notebook

Attach the dataset, turn **Internet off**, then as the first cell:

```python
import sys
sys.path.insert(0, "/kaggle/input/cellmot-offline-env")   # your dataset slug
import kaggle_setup
kaggle_setup.install()
```

That runs the pip install, appends `repo/scripts` to `sys.path`, and prints the
resolved versions. If the resolve fails because torch is missing, it
automatically retries in two steps — resolve the `tracksdata` tree (which needs
no torch), then install `tracking-cellmot` with `--no-deps`.

Equivalent manual form:

```python
!pip install -q --no-index --find-links=/kaggle/input/cellmot-offline-env/wheels tracking-cellmot
import sys; sys.path.append("/kaggle/input/cellmot-offline-env/repo/scripts")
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
`SETUP.md` in the project root for the full variable list.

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
