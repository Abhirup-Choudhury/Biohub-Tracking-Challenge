"""Central path configuration for CellMot datasets.

No paths are hardcoded. Every location is resolved in this order:

1. an explicit environment variable (highest priority),
2. auto-discovery of the Kaggle competition mount, when running on Kaggle,
3. a sensible default relative to the repository root.

Environment variables
---------------------
``CELLMOT_DATA_DIR``
    Directory holding ``{name}.zarr`` (+ optional ``{name}.geff``) samples.
``CELLMOT_OUTPUT_DIR``
    Base directory for generated artefacts. ``predictions/``, ``results/`` and
    ``weights/`` are created underneath it.
``CELLMOT_PREDICTIONS_DIR`` / ``CELLMOT_RESULTS_DIR`` / ``CELLMOT_WEIGHTS_DIR``
    Override the individual output directories, bypassing ``CELLMOT_OUTPUT_DIR``.
``CELLMOT_COMPETITION_SLUG``
    Competition directory name under ``/kaggle/input/competitions``. Only needed
    when auto-discovery finds more than one candidate.
``KAGGLE_INPUT_DIR`` / ``KAGGLE_WORKING_DIR``
    Override the Kaggle mount points themselves (defaults ``/kaggle/input`` and
    ``/kaggle/working``).

Scripts also accept ``--data-dir`` to override the dataset directory per run.
"""

import os
import sys
from pathlib import Path

INTERACTIVE = sys.stderr.isatty()

USERNAME = os.environ.get("USER", os.environ.get("USERNAME", "unknown"))

#: Repository root (this file lives in ``<root>/scripts``).
BASE_DIR = Path(__file__).resolve().parent.parent

#: Kaggle mount points — overridable so the layout can be simulated locally.
KAGGLE_INPUT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
KAGGLE_WORKING = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))


def _env_path(*names: str) -> Path | None:
    """Return the first environment variable in *names* that is set, as a Path."""
    for name in names:
        value = os.environ.get(name)
        if value:
            return Path(value).expanduser()
    return None


def on_kaggle() -> bool:
    """True when running inside a Kaggle notebook."""
    return KAGGLE_WORKING.is_dir() or KAGGLE_INPUT.is_dir()


def find_competition_dir(split: str = "train") -> Path | None:
    """Locate the competition data mount without hardcoding its slug.

    Searches ``$KAGGLE_INPUT/competitions/*/<split>`` and, as a fallback for
    datasets attached the older way, ``$KAGGLE_INPUT/*/<split>``.

    Parameters
    ----------
    split : str
        Sub-directory to look for, normally ``"train"`` or ``"test"``.

    Returns
    -------
    Path or None
        The matching directory, or None when nothing is found.
    """
    slug = os.environ.get("CELLMOT_COMPETITION_SLUG")
    roots = [KAGGLE_INPUT / "competitions", KAGGLE_INPUT]

    if slug:
        for root in roots:
            candidate = root / slug / split
            if candidate.is_dir():
                return candidate
        return None

    for root in roots:
        if not root.is_dir():
            continue
        # Prefer a directory that actually contains competition samples.
        for candidate in sorted(root.glob(f"*/{split}")):
            if candidate.is_dir() and any(candidate.glob("*.zarr")):
                return candidate
    return None


def _default_dataset_path() -> Path:
    """Resolve the dataset directory (see module docstring for the order)."""
    env = _env_path("CELLMOT_DATA_DIR")
    if env:
        return env

    found = find_competition_dir("train")
    if found is not None:
        return found

    return BASE_DIR / "data" / "train"


def _default_output_dir() -> Path:
    """Base directory for generated artefacts.

    On Kaggle the package directory is read-only, so this falls back to
    ``/kaggle/working`` rather than the repository root.
    """
    env = _env_path("CELLMOT_OUTPUT_DIR")
    if env:
        return env
    if KAGGLE_WORKING.is_dir():
        return KAGGLE_WORKING
    return BASE_DIR


DATASET_PATH = _default_dataset_path()
OUTPUT_PATH = _default_output_dir()

PREDICTIONS_PATH = _env_path("CELLMOT_PREDICTIONS_DIR") or OUTPUT_PATH / "predictions"
RESULTS_PATH = _env_path("CELLMOT_RESULTS_DIR") or OUTPUT_PATH / "results"
WEIGHTS_PATH = _env_path("CELLMOT_WEIGHTS_DIR") or OUTPUT_PATH / "weights"


def describe() -> str:
    """Human-readable summary of the resolved paths, for logging/debugging."""
    rows = [
        ("on_kaggle", on_kaggle()),
        ("DATASET_PATH", DATASET_PATH),
        ("OUTPUT_PATH", OUTPUT_PATH),
        ("PREDICTIONS_PATH", PREDICTIONS_PATH),
        ("RESULTS_PATH", RESULTS_PATH),
        ("WEIGHTS_PATH", WEIGHTS_PATH),
    ]
    width = max(len(name) for name, _ in rows)
    lines = [
        f"{name:<{width}}  {value}"
        + ("" if name == "on_kaggle" or Path(str(value)).exists() else "   (missing)")
        for name, value in rows
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
