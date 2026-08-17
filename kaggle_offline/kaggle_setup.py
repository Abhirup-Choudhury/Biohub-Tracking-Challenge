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

import os
import subprocess
import sys
from pathlib import Path

#: Environment variable holding the bundle directory. Set this in the notebook —
#: ``os.environ["CELLMOT_BUNDLE_DIR"] = "/kaggle/input/.../cellmot-offline-env"`` —
#: so every part of the bundle agrees on one path without guessing.
BUNDLE_ENV_VAR = "CELLMOT_BUNDLE_DIR"


def find_bundle(root: str | Path | None = None) -> Path:
    """Resolve the directory containing ``wheels/`` and ``repo/``.

    Resolution order, with no filesystem searching — Kaggle mounts a Dataset at
    ``/kaggle/input/<slug>`` in some notebook versions and at
    ``/kaggle/input/datasets/<owner>/<slug>`` in others, and guessing between them
    fails silently in confusing ways. Be explicit instead:

    1. the *root* argument,
    2. ``$CELLMOT_BUNDLE_DIR``,
    3. this file's own directory — ``kaggle_setup.py`` ships at the bundle root, so
       once it is importable its location *is* the bundle.

    Parameters
    ----------
    root : str or Path, optional
        Explicit bundle directory. Overrides the environment variable.

    Raises
    ------
    FileNotFoundError
        If the resolved directory has no ``wheels/`` subdirectory.
    """
    candidates: list[tuple[str, Path]] = []
    if root is not None:
        candidates.append(("root argument", Path(root)))
    env = os.environ.get(BUNDLE_ENV_VAR)
    if env:
        candidates.append((f"${BUNDLE_ENV_VAR}", Path(env)))
    candidates.append(("kaggle_setup.py's own directory", Path(__file__).resolve().parent))

    for origin, path in candidates:
        path = path.expanduser().resolve()
        if (path / "wheels").is_dir():
            return path
        tried = f"{path} (from {origin})"
        if origin != "kaggle_setup.py's own directory":
            raise FileNotFoundError(
                f"No wheels/ directory under {tried}.\n"
                "Point it at the folder that directly contains wheels/, repo/ and "
                "kaggle_setup.py — check the Kaggle file browser for the exact path."
            )

    checked = "\n  ".join(f"{p} (from {o})" for o, p in candidates)
    raise FileNotFoundError(
        "Could not locate the bundle. Checked:\n  " + checked + "\n"
        f"Set {BUNDLE_ENV_VAR} to the directory containing wheels/, e.g.\n"
        f'  os.environ["{BUNDLE_ENV_VAR}"] = '
        '"/kaggle/input/datasets/<you>/cellmot-offline-env"'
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

    # Publish the resolved path so anything else in the bundle (or a later cell that
    # re-imports this module) resolves to the same place instead of re-deciding.
    os.environ[BUNDLE_ENV_VAR] = str(bundle)

    base = [sys.executable, "-m", "pip", "install", "--no-index", f"--find-links={wheels}"]
    if quiet:
        base.append("-q")

    # Step 1: force the exact versions the probe validated.
    #
    # This is not redundant with the resolve below. pip will not upgrade a package whose
    # installed version already satisfies the requirement, and most of this tree is
    # loosely specified — tracksdata asks for `scikit-image>=0.24.0`, `sqlalchemy>=2`,
    # and plain `dask`/`rich`/`tqdm`/`typing-extensions`/`blosc2` with no bound at all.
    # Kaggle's older copies satisfy every one of those, so resolving `tracking-cellmot`
    # alone silently leaves the image versions in place and you run a combination that
    # was never tested. Only `polars>=1.36.0` is tight enough to force its own upgrade.
    #
    # --no-deps because pins.txt is already the complete delta measured against this
    # image; everything else it needs is either in the image or elsewhere in this file.
    pins = bundle / "pins.txt"
    if pins.is_file():
        print(f"Pinning bundled versions from {pins.name} ...", flush=True)
        pinned = subprocess.run([*base, "--no-deps", "-r", str(pins)])
        if pinned.returncode != 0:
            print(
                "  Pinning failed — continuing with the plain resolve. Expect the "
                "bundle-audit step to report packages left at their image versions.",
                flush=True,
            )

    # Step 2: resolve tracking-cellmot so anything still missing gets pulled in.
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
