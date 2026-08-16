"""Offline environment setup for the Biohub cell-tracking competition.

Run this as the first cell of a no-internet Kaggle notebook:

    import sys; sys.path.insert(0, "/kaggle/input/<your-dataset-slug>")
    import kaggle_setup; kaggle_setup.install()

It installs tracking-cellmot + tracksdata and every transitive dependency from
the bundled wheels, then puts the competition ``scripts/`` directory on
``sys.path`` so ``train_unet_transformer`` / ``predict_unet_transformer`` /
``evaluate`` / ``dataspec`` are importable.

torch is deliberately NOT bundled — Kaggle already provides it, and the wheels
would add several GB.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

#: Directories searched for the bundle when ``root`` is not given explicitly.
_SEARCH_ROOTS = (Path("/kaggle/input"), Path(__file__).resolve().parent)


def find_bundle(root: str | Path | None = None) -> Path:
    """Locate the directory containing ``wheels/`` and ``repo/``.

    Parameters
    ----------
    root : str or Path, optional
        Explicit bundle directory. When omitted, ``/kaggle/input/*`` and this
        file's own directory are searched.

    Raises
    ------
    FileNotFoundError
        If no directory containing a ``wheels/`` subdirectory is found.
    """
    if root is not None:
        root = Path(root).resolve()
        if not (root / "wheels").is_dir():
            raise FileNotFoundError(f"No wheels/ directory under {root}")
        return root

    for base in _SEARCH_ROOTS:
        if not base.is_dir():
            continue
        if (base / "wheels").is_dir():
            return base
        for child in sorted(base.iterdir()):
            if child.is_dir() and (child / "wheels").is_dir():
                return child

    raise FileNotFoundError(
        "Could not find the wheel bundle. Attach the dataset and pass its path, "
        "e.g. install(root='/kaggle/input/cellmot-offline')."
    )


def install(
    root: str | Path | None = None,
    quiet: bool = True,
    add_scripts_to_path: bool = True,
) -> Path:
    """Install the bundled wheels with pip in ``--no-index`` mode.

    Parameters
    ----------
    root : str or Path, optional
        Bundle directory; auto-detected when omitted (see :func:`find_bundle`).
    quiet : bool
        Pass ``-q`` to pip.
    add_scripts_to_path : bool
        Also append ``repo/scripts`` to ``sys.path`` so the training and
        prediction scripts can be imported as modules.

    Returns
    -------
    Path
        The resolved bundle directory.
    """
    bundle = find_bundle(root)
    wheels = bundle / "wheels"

    base = [sys.executable, "-m", "pip", "install", "--no-index", f"--find-links={wheels}"]
    if quiet:
        base.append("-q")

    print(f"Installing from {wheels} ...", flush=True)
    result = subprocess.run([*base, "tracking-cellmot"])

    if result.returncode != 0:
        # Almost always caused by torch: it is intentionally not bundled, so the
        # resolve fails on any runtime that doesn't already ship it. Retry in two
        # targeted steps — resolve the tracksdata tree (nothing in it needs
        # torch), then drop tracking-cellmot on top with --no-deps so its torch
        # requirement is skipped. Deliberately narrower than force-installing
        # every bundled wheel, which would clobber the host's numpy/scipy.
        print(
            "\nResolve failed (torch is not bundled and may be missing).\n"
            "Retrying: dependency tree first, then tracking-cellmot with --no-deps.",
            flush=True,
        )
        subprocess.run([*base, "tracksdata", "zarr", "scipy", "tqdm"], check=True)
        subprocess.run([*base, "--no-deps", "tracking-cellmot"], check=True)

    if add_scripts_to_path:
        scripts = bundle / "repo" / "scripts"
        if scripts.is_dir() and str(scripts) not in sys.path:
            sys.path.append(str(scripts))
            print(f"Added {scripts} to sys.path", flush=True)

    verify()
    return bundle


def verify() -> None:
    """Import the key modules and print their versions."""
    import importlib

    for name in ("torch", "numpy", "zarr", "polars", "tracksdata", "geff"):
        try:
            mod = importlib.import_module(name)
            print(f"  {name:<12} {getattr(mod, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001 - report, don't abort
            print(f"  {name:<12} FAILED: {type(exc).__name__}: {exc}")

    # Reported rather than raised: the install itself may well have succeeded,
    # and the usual cause is a missing torch (which tracking_cellmot.io imports
    # at module level) rather than anything wrong with the bundle.
    try:
        from tracking_cellmot.io import DEFAULT_SCALE
        from tracking_cellmot.metrics import summarise  # noqa: F401

        print(f"  tracking_cellmot OK (scale={DEFAULT_SCALE})")
    except Exception as exc:  # noqa: BLE001
        print(f"  tracking_cellmot FAILED: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    install()
