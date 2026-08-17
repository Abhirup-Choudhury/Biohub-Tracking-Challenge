"""Measure a real Kaggle notebook environment, then pin the offline bundle to match.

`kaggle_offline/wheels/` was resolved to *latest on PyPI* against an *assumed* Kaggle
runtime. This script replaces both assumptions with measurements. Run it in a Kaggle
notebook with **Internet ON**; it lets pip resolve the whole `tracking-cellmot`
dependency tree against the actual image and reports:

* the true Python / ABI / platform tags to build wheels for,
* every package version already in the image (-> a pip constraints file),
* exactly which packages pip must **add** or **upgrade** (-> the only things that
  need bundling at all), with the exact wheel filenames it fetched,
* whether the resulting environment actually imports and runs.

`tracking-cellmot` and `tracksdata` are out of scope: neither is on PyPI, and both are
built from source by ``scripts/build_kaggle_bundle.sh``. Everything else in the tree is
PyPI-resolvable and is what this script pins.

Usage on Kaggle (Internet ON, GPU on to match the real run) — paste this file into a
cell and run it, or::

    %run kaggle_probe_and_pin.py

Artifacts land in ``/kaggle/working/``; the whole result is also printed as one
compressed line between ``===BEGIN_PROBE_JSON===`` markers so a single copy-paste
carries it back.

Locally, ``--no-install`` runs the read-only phases only and mutates nothing::

    .venv/bin/python scripts/kaggle_probe_and_pin.py --no-install

Companion: ``scripts/probe_kaggle_env.py`` is the quick, stdlib-only, offline-safe
check. This script is the heavyweight one that actually installs.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import subprocess
import sys
import tempfile
import traceback
import zlib
from importlib.metadata import distributions
from pathlib import Path

# --------------------------------------------------------------------------------
# What to install.
#
# tracking-cellmot's dependencies minus tracksdata (kaggle_offline/repo/pyproject.toml)
# unioned with tracksdata's own runtime Requires-Dist (read from the built wheel:
# `unzip -p kaggle_offline/wheels/tracksdata-*.whl 'tracksdata-*.dist-info/METADATA'`).
# Together these are a fully PyPI-resolvable stand-in for the entire tree.
#
# Deliberately absent:
#   torch      Kaggle ships it and the bundle excludes it; pinned via constraints below
#              so pip can never pull a multi-GB CUDA upgrade.
#   pyscipopt  must arrive transitively through ilpy — confirming that is part of the test.
# --------------------------------------------------------------------------------
ROOTS = [
    # from kaggle_offline/repo/pyproject.toml
    "zarr>=3.0.10",
    "scipy",
    "tqdm",
    # from tracksdata's METADATA
    "bidict>=0.23.1",
    "blosc2",
    "dask",
    "geff>=1.1.3.1.1",
    "ilpy>=0.5.1",
    "imagecodecs",
    "numba",
    "numcodecs>=0.13",
    "numpy>2",
    "polars>=1.36.0",
    "psygnal>=0.14.0",
    "pyarrow",
    "rich",
    "rustworkx>=0.17.1",
    "scikit-image>=0.24.0",
    "sqlalchemy>=2",
    "typing-extensions",
]

# Compiled packages already in the Kaggle image. Upgrading any of these can break other
# compiled packages in the image, so the "constrained" resolve pins them to whatever the
# baseline freeze found.
PROTECTED = ["torch", "numpy", "scipy", "pyarrow", "numba", "llvmlite", "pillow"]

# Distributions with no importable top-level module. The nvidia-*/cuda-*/triton wheels
# are CUDA shared-library payloads, and importing setuptools puts its vendored
# dist-infos on sys.path, which would then show up as phantom "ADDED" packages.
NO_IMPORT_PREFIXES = ("nvidia-", "cuda-")
NO_IMPORT = {"triton", "setuptools", "pkg-resources", "pip", "wheel"}

# Distribution name -> importable module name, where they differ.
IMPORT_NAMES = {
    "scikit-image": "skimage",
    "scikit-learn": "sklearn",
    "pillow": "PIL",
    "pyyaml": "yaml",
    "google-crc32c": "google_crc32c",
    "geff-spec": "geff_spec",
    "typing-extensions": "typing_extensions",
    "typing-inspection": "typing_inspection",
    "pydantic-core": "pydantic_core",
    "annotated-types": "annotated_types",
    "annotated-doc": "annotated_doc",
    "importlib-metadata": "importlib_metadata",
    "markdown-it-py": "markdown_it",
    "markupsafe": "markupsafe",
    "msgpack": "msgpack",
    "polars-runtime-32": None,  # runtime shim for polars, no top-level module
    "setuptools": "setuptools",
    "protobuf": "google.protobuf",
    "opencv-python": "cv2",
    "python-dateutil": "dateutil",
    "attrs": "attr",
    "beautifulsoup4": "bs4",
}

SEP = "=" * 78


def _hr(title: str) -> None:
    print(f"\n{SEP}\n{title}\n{SEP}")


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    """Run *cmd*, capturing output and never raising on a non-zero exit."""
    return subprocess.run(cmd, capture_output=True, text=True, check=False, **kw)


def _pip(*args: str) -> list[str]:
    return [sys.executable, "-m", "pip", *args]


# --------------------------------------------------------------------------------
# Phase 0 — fingerprint
# --------------------------------------------------------------------------------
def phase_fingerprint() -> dict:
    _hr("PHASE 0  ENVIRONMENT FINGERPRINT")
    py = sys.version_info
    info: dict = {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "py_version": f"{py.major}.{py.minor}",
        "py_tag": f"{py.major}{py.minor}",
        "abi_tag": f"cp{py.major}{py.minor}",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "glibc": platform.libc_ver()[1] or "unknown",
        "executable": sys.executable,
        "on_kaggle": Path("/kaggle").exists(),
    }
    pip_v = _run(_pip("--version"))
    info["pip"] = pip_v.stdout.strip() or pip_v.stderr.strip()

    for key in ("python", "abi_tag", "platform", "machine", "glibc", "pip", "on_kaggle"):
        print(f"  {key:<14} {info[key]}")

    # The authoritative answer for PY_TAG / PIP_PLATFORMS in build_kaggle_bundle.sh.
    try:
        from packaging.tags import sys_tags

        info["wheel_tags"] = [str(t) for t in list(sys_tags())[:12]]
    except Exception as exc:  # noqa: BLE001
        info["wheel_tags"] = [f"<unavailable: {exc}>"]
    print("\n  Accepted wheel tags (most specific first):")
    for tag in info["wheel_tags"]:
        print(f"    {tag}")

    # GPU context — the bundle deliberately excludes torch, so record what ships.
    gpu: dict = {}
    try:
        import torch

        gpu = {
            "torch": torch.__version__,
            "cuda_build": torch.version.cuda,
            "available": bool(torch.cuda.is_available()),
        }
        if gpu["available"]:
            props = torch.cuda.get_device_properties(0)
            gpu["device"] = props.name
            gpu["vram_gb"] = round(props.total_memory / 1024**3, 2)
            gpu["capability"] = f"{props.major}.{props.minor}"
    except Exception as exc:  # noqa: BLE001
        gpu = {"error": f"{type(exc).__name__}: {exc}"}
    info["gpu"] = gpu
    print("\n  GPU / torch:")
    for k, v in gpu.items():
        print(f"    {k:<12} {v}")

    # The real competition slug dataspec.py globs for.
    mounts: dict[str, list[str]] = {}
    for base in ("/kaggle/input", "/kaggle/input/competitions"):
        p = Path(base)
        if p.is_dir():
            mounts[base] = sorted(c.name for c in p.iterdir())
    info["kaggle_mounts"] = mounts
    if mounts:
        print("\n  /kaggle/input mounts:")
        for base, children in mounts.items():
            print(f"    {base}: {', '.join(children) or '(empty)'}")
    return info


# --------------------------------------------------------------------------------
# Phase 1 — baseline freeze
# --------------------------------------------------------------------------------
_FREEZE_SRC = """
import json
from importlib.metadata import distributions
out = {}
for d in distributions():
    n = (d.metadata["Name"] or "").strip()
    if n:
        out[n.lower().replace("_", "-")] = d.version
print(json.dumps(dict(sorted(out.items()))))
"""


def freeze(subprocess_isolated: bool = False) -> dict[str, str]:
    """Every installed distribution -> version. Enumerated, never hardcoded.

    Pass ``subprocess_isolated=True`` for the post-install freeze: importing packages
    in-process (setuptools especially) puts vendored dist-infos on ``sys.path``, which
    a same-process scan would then report as newly *installed* packages.
    """
    if subprocess_isolated:
        proc = _run([sys.executable, "-c", _FREEZE_SRC])
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
        print(f"  (isolated freeze failed, falling back in-process: {proc.stderr.strip()[:200]})")
    out: dict[str, str] = {}
    for dist in distributions():
        name = (dist.metadata["Name"] or "").strip()
        if name:
            out[name.lower().replace("_", "-")] = dist.version
    return dict(sorted(out.items()))


def phase_baseline() -> dict[str, str]:
    _hr("PHASE 1  BASELINE FREEZE  (stock image, before any install)")
    base = freeze(subprocess_isolated=True)
    print(f"  {len(base)} distributions present.\n")
    for name in ROOTS:
        pkg = _req_name(name)
        print(f"    {pkg:<20} {base.get(pkg, 'MISSING')}")
    print("\n  Protected (compiled, must not be upgraded):")
    for pkg in PROTECTED:
        print(f"    {pkg:<20} {base.get(pkg, 'MISSING')}")
    return base


def _req_name(req: str) -> str:
    """'polars>=1.36.0' -> 'polars'."""
    for sep in (">=", "<=", "==", "!=", "~=", ">", "<", "["):
        if sep in req:
            req = req.split(sep)[0]
    return req.strip().lower().replace("_", "-")


# --------------------------------------------------------------------------------
# Phase 2 — dual dry-run resolve
# --------------------------------------------------------------------------------
def _parse_report(path: Path) -> dict:
    """pip --report JSON -> {name: {version, url, filename}}."""
    data = json.loads(path.read_text())
    out = {}
    for item in data.get("install", []):
        meta = item.get("metadata", {})
        name = (meta.get("name") or "").lower().replace("_", "-")
        url = item.get("download_info", {}).get("url", "")
        out[name] = {
            "version": meta.get("version", ""),
            "url": url,
            "filename": url.rsplit("/", 1)[-1].split("#")[0] if url else "",
        }
    return dict(sorted(out.items()))


def _dry_run(tag: str, constraints: Path | None, work: Path) -> tuple[dict, str]:
    report = work / f"report-{tag}.json"
    cmd = _pip("install", "--dry-run", "--report", str(report), "--quiet")
    if constraints is not None:
        cmd += ["--constraint", str(constraints)]
    cmd += ROOTS
    proc = _run(cmd)
    if report.exists():
        return _parse_report(report), ""
    err = (proc.stderr or proc.stdout).strip()
    return {}, err[-4000:]


def phase_resolve(baseline: dict[str, str], work: Path) -> dict:
    _hr("PHASE 2  DRY-RUN RESOLVE  (unconstrained vs. constrained — nothing installed)")

    # Constrain the compiled packages the image already ships to their current versions.
    cons = work / "protect.txt"
    pins = [f"{p}=={baseline[p]}" for p in PROTECTED if p in baseline]
    cons.write_text("\n".join(pins) + "\n")
    print("  Protecting:  " + (", ".join(pins) if pins else "(none present)"))

    unc, unc_err = _dry_run("unconstrained", None, work)
    con, con_err = _dry_run("constrained", cons, work)

    result = {
        "protect_pins": pins,
        "unconstrained": unc,
        "unconstrained_error": unc_err,
        "constrained": con,
        "constrained_error": con_err,
        "constrained_satisfiable": bool(con) and not con_err,
    }

    print(f"\n  unconstrained: {len(unc)} packages" + (f"  FAILED: {unc_err[:200]}" if unc_err else ""))
    print(f"  constrained:   {len(con)} packages" + (f"  FAILED: {con_err[:200]}" if con_err else ""))

    # The diagnosis: what does the constraint file actually suppress?
    if unc and con:
        diffs = []
        for name in sorted(set(unc) | set(con)):
            u = unc.get(name, {}).get("version")
            c = con.get(name, {}).get("version")
            if u != c:
                diffs.append((name, u, c))
        print("\n  Differences the protection constraints cause:")
        if diffs:
            for name, u, c in diffs:
                print(f"    {name:<22} unconstrained={u or '-':<14} constrained={c or '-'}")
        else:
            print("    (none — the constraints changed nothing, pip wanted these versions anyway)")
        result["suppressed"] = [{"name": n, "unconstrained": u, "constrained": c} for n, u, c in diffs]

    # Upgrades of image packages that survive even the constrained resolve.
    chosen = con or unc
    risky = [
        (n, baseline[n], d["version"])
        for n, d in chosen.items()
        if n in baseline and baseline[n] != d["version"]
    ]
    result["upgrades_of_image_packages"] = [
        {"name": n, "image": a, "resolved": b} for n, a, b in risky
    ]
    print("\n  Upgrades of packages already in the image (the risky set):")
    for n, a, b in risky:
        print(f"    {n:<22} {a}  ->  {b}")
    if not risky:
        print("    (none — every resolved package is either new or already at the right version)")
    return result


# --------------------------------------------------------------------------------
# Phase 3 — real install
# --------------------------------------------------------------------------------
def phase_install(resolve: dict, work: Path) -> dict:
    _hr("PHASE 3  REAL INSTALL  (so the smoke test below means something)")
    use_constraints = resolve.get("constrained_satisfiable", False)
    cmd = _pip("install", "--upgrade")
    if use_constraints:
        print("  Installing the CONSTRAINED resolution.")
        cmd += ["--constraint", str(work / "protect.txt")]
    else:
        print("  !! Constrained resolve was unsatisfiable — falling back to UNCONSTRAINED.")
        print("     This means something in the tree genuinely requires upgrading a")
        print("     compiled image package; see phase 2's suppression table for which.")
    cmd += ROOTS
    proc = _run(cmd)
    tail = (proc.stdout or "")[-3000:]
    print(tail)
    if proc.returncode != 0:
        print("  pip FAILED:\n" + (proc.stderr or "")[-3000:])
    return {
        "used_constraints": use_constraints,
        "returncode": proc.returncode,
        "stdout_tail": tail,
        "stderr_tail": (proc.stderr or "")[-3000:],
    }


# --------------------------------------------------------------------------------
# Phase 4 — import + functional smoke test
# --------------------------------------------------------------------------------
def _check(name: str, fn) -> dict:
    try:
        detail = fn()
        print(f"  PASS  {name:<34} {detail or ''}")
        return {"name": name, "ok": True, "detail": str(detail or "")}
    except Exception as exc:  # noqa: BLE001
        line = traceback.format_exc().strip().splitlines()[-1]
        print(f"  FAIL  {name:<34} {line}")
        return {"name": name, "ok": False, "detail": line}


def phase_smoke(after: dict[str, str], relevant: set[str] | None = None) -> dict:
    _hr("PHASE 4  IMPORT + FUNCTIONAL SMOKE TEST")

    # Only sweep the tracking-cellmot tree. Kaggle's image carries ~900 unrelated
    # distributions (google-cloud-*, cudf, tensorflow addons, ...), many of which
    # legitimately have no importable top-level module — sweeping them all buries the
    # failures we actually care about in noise.
    targets = sorted(after if relevant is None else (set(after) & relevant))
    if relevant is not None:
        print(f"Imports ({len(targets)} packages in the tracking-cellmot tree, "
              f"of {len(after)} installed):")
    else:
        print("Imports (every installed distribution that has an importable module):")
    imports = []
    skipped = []
    for dist_name in targets:
        if dist_name in NO_IMPORT or dist_name.startswith(NO_IMPORT_PREFIXES):
            skipped.append(dist_name)
            continue
        mod = IMPORT_NAMES.get(dist_name, dist_name.replace("-", "_"))
        if mod is None:
            skipped.append(dist_name)
            continue
        imports.append(_check(dist_name, lambda m=mod: __import__(m) and ""))
    if skipped:
        print(f"\n  (skipped {len(skipped)} payload-only dists: {', '.join(skipped)})")

    print("\nFunctional checks (the pieces that break silently):")
    checks = []

    def ck_ilpy():
        import ilpy

        solver = ilpy.Solver(2, ilpy.VariableType.Continuous)
        obj = ilpy.Objective()
        obj.set_coefficient(0, 1.0)
        obj.set_coefficient(1, 1.0)
        obj.set_sense(ilpy.Sense.Maximize)
        solver.set_objective(obj)
        cons = ilpy.Constraints()
        c = ilpy.Constraint()
        c.set_coefficient(0, 1.0)
        c.set_coefficient(1, 1.0)
        c.set_relation(ilpy.Relation.LessEqual)
        c.set_value(1.0)
        cons.add(c)
        solver.set_constraints(cons)
        sol = solver.solve()
        return f"ilpy {ilpy.__version__ if hasattr(ilpy, '__version__') else '?'} objective={sol.get_value():.3f}"

    def ck_pyscipopt():
        import pyscipopt

        return f"pyscipopt {pyscipopt.__version__} (arrived via ilpy)"

    def ck_zarr():
        import numpy as np
        import zarr

        major = int(zarr.__version__.split(".")[0])
        if major != 3:
            raise RuntimeError(f"zarr {zarr.__version__} is not 3.x — the API differs")
        arr = zarr.create_array(store={}, shape=(4, 4), dtype="uint16")
        arr[:] = np.arange(16, dtype="uint16").reshape(4, 4)
        assert int(arr[3, 3]) == 15
        return f"zarr {zarr.__version__}"

    def ck_rustworkx():
        import rustworkx as rx

        g = rx.PyDiGraph()
        a, b = g.add_node("a"), g.add_node("b")
        g.add_edge(a, b, 1.0)
        assert g.num_edges() == 1
        return f"rustworkx {rx.__version__}"

    def ck_polars():
        import polars as pl

        df = pl.DataFrame({"t": [0, 1], "z": [1.0, 2.0]})
        tbl = df.to_arrow()
        assert pl.from_arrow(tbl).shape == (2, 2)
        return f"polars {pl.__version__} <-> pyarrow roundtrip"

    def ck_numba():
        import numpy as np
        from numba import njit

        @njit(cache=False)
        def _add(x):
            return x + 1

        assert _add(np.int64(1)) == 2
        import llvmlite
        import numba

        return f"numba {numba.__version__} / llvmlite {llvmlite.__version__}"

    def ck_skimage():
        import numpy as np
        from skimage.feature import peak_local_max

        vol = np.zeros((8, 8, 8), dtype=np.float32)
        vol[4, 4, 4] = 1.0
        peaks = peak_local_max(vol, min_distance=1)
        assert len(peaks) == 1
        import skimage

        return f"scikit-image {skimage.__version__}, 1 peak found"

    def ck_scipy():
        import numpy as np
        import scipy
        from scipy.ndimage import maximum_filter
        from scipy.optimize import linear_sum_assignment

        maximum_filter(np.zeros((4, 4)), size=3)
        linear_sum_assignment(np.eye(3))
        return f"scipy {scipy.__version__} (ndimage + linear_sum_assignment)"

    def ck_torch():
        import torch

        if not torch.cuda.is_available():
            return f"torch {torch.__version__} — CPU only (no GPU in this session)"
        x = torch.randn(64, 64, device="cuda")
        y = (x @ x).sum().item()
        return f"torch {torch.__version__} cuda matmul ok ({y:.1f})"

    def ck_geff():
        import geff

        return f"geff {geff.__version__}"

    for name, fn in [
        ("ilpy solver solves an LP", ck_ilpy),
        ("pyscipopt present", ck_pyscipopt),
        ("zarr 3.x create + read", ck_zarr),
        ("rustworkx digraph", ck_rustworkx),
        ("polars <-> pyarrow", ck_polars),
        ("numba njit compile", ck_numba),
        ("skimage peak_local_max", ck_skimage),
        ("scipy ndimage + hungarian", ck_scipy),
        ("torch cuda matmul", ck_torch),
        ("geff import", ck_geff),
    ]:
        checks.append(_check(name, fn))

    n_bad_i = sum(1 for r in imports if not r["ok"])
    n_bad_c = sum(1 for r in checks if not r["ok"])
    print(f"\n  imports: {len(imports) - n_bad_i}/{len(imports)} ok")
    print(f"  checks:  {len(checks) - n_bad_c}/{len(checks)} ok")
    return {"imports": imports, "checks": checks, "failures": n_bad_i + n_bad_c}


# --------------------------------------------------------------------------------
# Phase 5 — diff, emit
# --------------------------------------------------------------------------------
def phase_emit(info: dict, baseline: dict, resolve: dict, install: dict, smoke: dict, outdir: Path) -> dict:
    _hr("PHASE 5  DIFF + ARTIFACTS")
    after = freeze(subprocess_isolated=True)

    added, upgraded, downgraded = {}, {}, {}
    for name, ver in after.items():
        old = baseline.get(name)
        if old is None:
            added[name] = ver
        elif old != ver:
            (upgraded if _newer(ver, old) else downgraded)[name] = {"from": old, "to": ver}

    print(f"  ADDED      {len(added)}")
    for n, v in sorted(added.items()):
        print(f"    + {n}=={v}")
    print(f"  UPGRADED   {len(upgraded)}")
    for n, d in sorted(upgraded.items()):
        print(f"    ^ {n}: {d['from']} -> {d['to']}")
    print(f"  DOWNGRADED {len(downgraded)}")
    for n, d in sorted(downgraded.items()):
        print(f"    v {n}: {d['from']} -> {d['to']}")
    print(f"  UNCHANGED  {len(after) - len(added) - len(upgraded) - len(downgraded)}")

    # The bundle manifest: only what Kaggle lacks or had to change.
    bundle = {**{n: v for n, v in added.items()}, **{n: d["to"] for n, d in {**upgraded, **downgraded}.items()}}
    # tracking-cellmot and tracksdata are built from source, never pinned from PyPI.
    bundle.pop("tracking-cellmot", None)
    bundle.pop("tracksdata", None)
    # The GPU stack is deliberately excluded from the bundle (Kaggle ships it, and it
    # would add several GB), so keep it out of the manifest even if pip touched it.
    excluded_gpu = {
        n: bundle.pop(n)
        for n in list(bundle)
        if n in {"torch", "triton"} or n.startswith(NO_IMPORT_PREFIXES)
    }
    if excluded_gpu:
        print("\n  !! pip changed GPU-stack packages — excluded from the bundle manifest,")
        print("     but this is a red flag worth reviewing:")
        for n, v in sorted(excluded_gpu.items()):
            print(f"       {n}=={v}")

    report = resolve.get("constrained") or resolve.get("unconstrained") or {}

    artifacts = {
        "kaggle-constraints.txt": (
            "# Every version present in the Kaggle image AFTER installing the\n"
            "# tracking-cellmot tree. Save at the repo root; build_kaggle_bundle.sh\n"
            "# picks it up automatically and pins the rebuild to these versions.\n"
            + "".join(f"{n}=={v}\n" for n, v in after.items())
        ),
        "kaggle-bundle-pins.txt": (
            "# Packages Kaggle does NOT already ship at the version this run used.\n"
            "# This is the complete set kaggle_offline/wheels/ needs to carry\n"
            "# (plus tracksdata + tracking-cellmot, which are built from source).\n"
            "#\n"
            "# Note phase 3 installs with --upgrade, so this list includes packages that\n"
            "# moved simply because a newer release existed, not because anything required\n"
            "# it (most of the tree is loosely specified). That is intentional: it makes\n"
            "# the manifest a complete description of the environment that was then\n"
            "# smoke-tested, rather than a minimal one. kaggle_setup.install() applies\n"
            "# this file directly, because pip will not upgrade a package whose installed\n"
            "# version already satisfies the requirement.\n"
            + "".join(f"{n}=={v}\n" for n, v in sorted(bundle.items()))
        ),
        "kaggle-wheel-urls.txt": (
            "# Exact artifacts pip resolved, so the local mirror can fetch the same\n"
            "# files instead of re-resolving.\n"
            + "".join(f"{d['filename']}\t{d['url']}\n" for _, d in sorted(report.items()) if d.get("url"))
        ),
    }

    result = {
        "fingerprint": info,
        "baseline": baseline,
        "after": after,
        "added": added,
        "upgraded": upgraded,
        "downgraded": downgraded,
        "bundle_pins": bundle,
        "excluded_gpu": excluded_gpu,
        "resolve": resolve,
        "install": install,
        "smoke": smoke,
    }
    artifacts["kaggle-probe.json"] = json.dumps(result, indent=2, default=str)

    outdir.mkdir(parents=True, exist_ok=True)
    print()
    for fname, content in artifacts.items():
        path = outdir / fname
        try:
            path.write_text(content)
            print(f"  wrote {path}  ({len(content)} bytes)")
        except OSError as exc:
            print(f"  could not write {path}: {exc}")

    print(f"\n  --- kaggle-bundle-pins.txt ({len(bundle)} packages to bundle) ---")
    print(artifacts["kaggle-bundle-pins.txt"])

    blob = base64.b64encode(zlib.compress(artifacts["kaggle-probe.json"].encode(), 9)).decode()
    print("\n" + SEP)
    print("Paste everything between the markers back to Claude (one line).")
    print(SEP)
    print("===BEGIN_PROBE_JSON===")
    print(blob)
    print("===END_PROBE_JSON===")
    return result


def _newer(a: str, b: str) -> bool:
    """True if version *a* sorts after *b*. Falls back to string compare."""
    try:
        from packaging.version import Version

        return Version(a) > Version(b)
    except Exception:  # noqa: BLE001
        return a > b


# --------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--no-install",
        action="store_true",
        help="Skip phases 2-3. Read-only: mutates nothing. Use for the local smoke test.",
    )
    ap.add_argument("--outdir", default=None, help="Where to write artifacts (default /kaggle/working or cwd).")
    args, _ = ap.parse_known_args()  # tolerate Jupyter's injected argv

    outdir = Path(args.outdir) if args.outdir else (
        Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
    )

    info = phase_fingerprint()
    baseline = phase_baseline()

    resolve: dict = {}
    install: dict = {}
    if args.no_install:
        _hr("PHASES 2-3  SKIPPED  (--no-install)")
        print("  Nothing was installed and nothing was resolved.")
    elif not _online():
        _hr("PHASES 2-3  SKIPPED  (no internet)")
        print("  Could not reach pypi.org. Turn Internet ON in the notebook settings")
        print("  (Settings -> Internet) and re-run; phases 0/1/4/5 still ran below.")
        info["internet"] = False
    else:
        info["internet"] = True
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            try:
                resolve = phase_resolve(baseline, work)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                resolve = {"error": traceback.format_exc()}
            try:
                install = phase_install(resolve, work)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                install = {"error": traceback.format_exc()}

    # The tree we care about: the roots, whatever pip resolved for them, whatever
    # actually changed, and the compiled packages we deliberately pinned.
    after_now = freeze(subprocess_isolated=True)
    relevant = {_req_name(r) for r in ROOTS} | set(PROTECTED) | {
        "tracksdata", "tracking-cellmot", "pyscipopt", "geff", "geff-spec",
        "numcodecs", "donfig", "llvmlite", "polars-runtime-32",
    }
    for key in ("constrained", "unconstrained"):
        relevant |= set(resolve.get(key, {}) or {})
    relevant |= {n for n in after_now if baseline.get(n) != after_now[n]}

    try:
        smoke = phase_smoke(after_now, relevant)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        smoke = {"error": traceback.format_exc()}

    phase_emit(info, baseline, resolve, install, smoke, outdir)


def _online(host: str = "pypi.org", port: int = 443, timeout: float = 5.0) -> bool:
    import socket

    if os.environ.get("CELLMOT_ASSUME_ONLINE"):
        return True
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


if __name__ == "__main__":
    main()
