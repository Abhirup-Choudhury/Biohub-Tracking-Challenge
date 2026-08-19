# Environment Setup

Two environments share one dependency tree: **local** (`.venv`) and **Kaggle
offline** (`kaggle_offline/`).

## Local setup

1. Create the venv and install the module editable:
   ```bash
   uv venv --python 3.12
   uv pip install --python .venv -e ./kaggle_offline/repo
   ```
2. Install torch with GPU support (`torch 2.13.0+cu130`):
   ```bash
   uv pip install --python .venv torch
   ```
   CPU-only if you don't need training:
   ```bash
   uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cpu
   ```
3. Point at the local data:
   ```bash
   export CELLMOT_DATA_DIR="$PWD/sample_pairs_train"
   ```
4. Optional extras:
   ```bash
   uv pip install --python .venv -e './kaggle_offline/repo[viz]'   # napari
   uv pip install --python .venv pytest                            # tests
   ```
5. Verify:
   ```bash
   .venv/bin/python -c "
   import torch
   from tracking_cellmot.metrics import evaluate, summarise
   print(torch.__version__, torch.cuda.is_available())"
   ```

Run tests with `cd kaggle-cell-tracking-competition && ../.venv/bin/python -m pytest -q -m "not slow"`.
The clone keeps the only copy of `tests/`, but since the venv now installs from
`kaggle_offline/repo`, those tests exercise **your** module source — which is
what you want before shipping a wheel. 15 tests fail/error needing sample
`6bba_c328f2fd`, not present locally — not a setup problem, ignore them.

## Kaggle offline setup

1. Probe the Kaggle image's Python version first — paste
   [`scripts/probe_kaggle_env.py`](scripts/probe_kaggle_env.py) into a Kaggle
   cell and run it. It is stdlib-only and safe with Internet off.

   For the full picture — what pip actually resolves against the real image,
   which packages must be bundled, and whether the result imports — run
   [`scripts/kaggle_probe_and_pin.py`](scripts/kaggle_probe_and_pin.py) with
   **Internet on** instead. It installs the tree, smoke-tests it, and writes
   `kaggle-constraints.txt` / `kaggle-bundle-pins.txt` / `kaggle-wheel-urls.txt`
   to `/kaggle/working`. Locally, `--no-install` runs its read-only phases.
2. If it's not 3.11, rebuild targeting the right version:
   ```bash
   PY_VERSION=3.12 PY_TAG=312 bash scripts/build_kaggle_bundle.sh
   ```
   Otherwise the bundle is already built for 3.11.
3. Set your username in `kaggle_offline/dataset-metadata.json`.
4. Upload:
   ```bash
   kaggle datasets create -p kaggle_offline --dir-mode zip
   ```
5. In the notebook (Internet off), first cell:
   ```python
   import sys; sys.path.insert(0, "/kaggle/input/cellmot-offline-env")
   import kaggle_setup; kaggle_setup.install()
   ```

Full details: [`kaggle_offline/README.md`](kaggle_offline/README.md).

## Rebuilding the bundle

```bash
bash scripts/build_kaggle_bundle.sh
```

Regenerates `requirements.txt` + `kaggle_offline/wheels/` only —
`kaggle_offline/repo/` (your package source and scripts) is only read. Two
files at the repo root are *inputs*, not outputs, and both are measured by
`scripts/kaggle_probe_and_pin.py` on a real Kaggle notebook, not hand-edited:
`kaggle-constraints.txt` (if present) pins the resolve to versions already in
the Kaggle image instead of upgrading them, and `kaggle_offline/pins.txt`
lists exactly which packages Kaggle lacks — without it the build falls back
to bundling everything.

## Ownership rules

- `kaggle_offline/repo/` — your working code, and the **only** thing installed
  from. `src/tracking_cellmot/` feeds both the editable venv install and the
  bundled wheel; `scripts/` holds the pipeline. Edit here.
- `kaggle-cell-tracking-competition/` — pristine upstream clone, kept purely as
  a reference to diff against. Never edit; nothing installs from it. `git pull`
  it when the organizers patch the scoring metric, then fold changes in:
  ```bash
  diff -ru kaggle-cell-tracking-competition/src/tracking_cellmot \
           kaggle_offline/repo/src/tracking_cellmot
  ```
