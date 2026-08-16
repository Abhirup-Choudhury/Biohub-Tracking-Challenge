"""Probe a Kaggle notebook's Python environment before building the wheel bundle.

Run this **on Kaggle first**, then rebuild the bundle to match what it reports.
Stdlib-only and read-only — safe to run in a no-internet notebook.

Usage on Kaggle (paste into a cell):

    !wget -qO probe.py https://raw.githubusercontent.com/<you>/<repo>/main/scripts/probe_kaggle_env.py
    %run probe.py

or simply paste the file contents into a cell and run it.

It prints:

* the Python version and the exact wheel tags pip will accept,
* versions of every package the tracking-cellmot tree touches,
* a ``constraints.txt`` block you can paste back so the rebuild pins to
  versions already present in the image (avoiding risky upgrades).
"""

from __future__ import annotations

import platform
import sys

# Packages in the tracking-cellmot dependency tree, grouped by how likely
# Kaggle is to ship them. "Specialist" ones are the reason the bundle exists.
SPECIALIST = [
    "tracksdata", "geff", "geff-spec", "ilpy", "pyscipopt", "rustworkx",
    "zarr", "numcodecs", "bidict", "psygnal", "donfig", "imagecodecs",
    "blosc2", "ndindex", "google-crc32c",
]
COMMON = [
    "torch", "numpy", "scipy", "polars", "pyarrow", "dask", "scikit-image",
    "numba", "llvmlite", "tqdm", "pillow", "networkx", "imageio", "tifffile",
    "pydantic", "typer", "rich", "sqlalchemy", "fsspec", "typing-extensions",
    "packaging", "pyyaml", "cloudpickle", "toolz", "msgpack",
]


def _version(name: str) -> str | None:
    """Installed version of *name*, or None when absent."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _supported_tags(limit: int = 8) -> list[str]:
    """The first *limit* wheel tags pip will accept on this interpreter."""
    try:
        from packaging.tags import sys_tags
    except ImportError:
        return ["<packaging not available>"]
    return [str(t) for t in list(sys_tags())[:limit]]


def main() -> None:
    print("=" * 68)
    print("PYTHON / PLATFORM")
    print("=" * 68)
    print(f"python        {sys.version.split()[0]}  ({platform.python_implementation()})")
    print(f"abi tag       cp{sys.version_info.major}{sys.version_info.minor}")
    print(f"platform      {platform.platform()}")
    print(f"machine       {platform.machine()}")
    print(f"glibc         {platform.libc_ver()[1] or 'unknown'}")
    print(f"pip           {_version('pip')}")
    print("\nAccepted wheel tags (most specific first):")
    for tag in _supported_tags():
        print(f"  {tag}")

    print()
    print("=" * 68)
    print("SPECIALIST PACKAGES  (bundle must supply anything marked MISSING)")
    print("=" * 68)
    missing = []
    for name in SPECIALIST:
        got = _version(name)
        print(f"  {name:<18} {got or 'MISSING'}")
        if got is None:
            missing.append(name)

    print()
    print("=" * 68)
    print("COMMON PACKAGES  (present ones need not be bundled or upgraded)")
    print("=" * 68)
    present = {}
    for name in COMMON:
        got = _version(name)
        print(f"  {name:<18} {got or 'MISSING'}")
        if got:
            present[name] = got

    print()
    print("=" * 68)
    print("SUMMARY")
    print("=" * 68)
    print(f"  Build wheels for:  cp{sys.version_info.major}{sys.version_info.minor} / {platform.machine()}")
    print(f"  Missing specialist packages: {len(missing)}")
    if missing:
        print(f"    {', '.join(missing)}")
    torch_v = _version("torch")
    print(f"  torch: {torch_v or 'MISSING — it must then be bundled too'}")

    print()
    print("=" * 68)
    print("CONSTRAINTS  (save as kaggle-constraints.txt next to requirements.txt)")
    print("=" * 68)
    print("# Versions already in the Kaggle image. Passing this as a pip")
    print("# constraints file keeps the rebuild from upgrading them.")
    for name, ver in sorted(present.items()):
        print(f"{name}=={ver}")


if __name__ == "__main__":
    main()
