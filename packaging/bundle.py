"""Assemble the self-contained parts of a release Lippy.app (called by tools/build_release.sh).

    python packaging/bundle.py --app build/release/Lippy.app --repo . --venv .venv \
        --pyfw /Library/Frameworks/Python.framework/Versions/3.12 --build 202611221200 \
        [--version 1.0.0] [--sparkle build/vendor/Sparkle-2.10.1]

--version defaults to lippy/__init__.__version__ (python packaging/bundle.py --print-version prints it).

Layout it produces (the launcher, Info.plist, icon and signing are done by the shell script):

    Contents/Frameworks/libpython3.12.dylib            python.org's Python framework binary (arm64 only)
    Contents/Frameworks/Sparkle.framework              auto-updates (with --sparkle; lippy/updater.py)
    Contents/Resources/python/lib/python3.12/          stdlib (no tests / tkinter / idle / ensurepip)
    Contents/Resources/python/lib/python3.12/site-packages/   the venv's packages minus dev/unused ones
    Contents/Resources/python/lib/libssl.3.dylib ...   dylibs the stdlib links from the framework
    Contents/Resources/app/                            lippy/, auto_avsr subset, shipped data/, selftest
    Contents/Resources/LICENSE, NOTICE, MODEL_LICENSE.md, THIRD_PARTY_LICENSES.md   the licences

Every Mach-O is thinned to arm64 and every reference to /Library/Frameworks/Python.framework is
rewritten to an @loader_path-relative one; anything else outside /usr/lib or /System fails the build.
.py files are byte-compiled with unchecked-hash .pyc (valid regardless of mtimes) because the
signed bundle is read-only at run time (the launcher turns off writing bytecode).
"""
from __future__ import annotations

import argparse
import compileall
import json
import os
import re
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

PY_VER = "3.12"

# Not needed at run time (dev tools, tests, optional / unused heavy deps). Names are top-level
# entries of site-packages; their *.dist-info go too.
SITE_EXCLUDE = {
    "pip", "setuptools", "pkg_resources", "_distutils_hack", "wheel",
    "pytest", "_pytest", "py.py", "pluggy", "iniconfig",                     # tests
    "PyObjCTest",                                                             # PyObjC's own tests
    "gdown", "bs4", "soupsieve",                                              # replaced by lippy/model_download.py
    "jax", "jaxlib",                                                          # mediapipe extra, never imported (~270 MB)
    "typesafe_sdk",                                                           # Jev judge: optional, off (judge.available() -> False)
    "pygments",
}
DIST_INFO_EXCLUDE_PREFIXES = ("pip-", "setuptools-", "wheel-", "pytest-", "pluggy-", "iniconfig-",
                              "gdown-", "beautifulsoup4-", "soupsieve-", "jax-", "jaxlib-",
                              "typesafe_sdk-", "pygments-", "Pygments-")
# Inside kept packages (relative to site-packages).
SITE_PRUNE = [
    "torch/include", "torch/share", "torch/lib/libshm_windows", "torch/testing/_internal/opinfo",
    "torch/utils/benchmark", "torch/_inductor/codegen/cuda", "torch/_inductor/codegen/rocm",
    "matplotlib/mpl-data/sample_data", "cv2/data",
    "mediapipe/model_maker",
]
TEST_DIR_NAMES = {"tests", "test", "testing_data"}      # dropped anywhere under these packages:
TEST_DIR_PACKAGES = {"numpy", "scipy", "skimage", "sympy", "matplotlib", "pandas", "networkx",
                     "fontTools", "PIL", "yaml", "kiwisolver", "pydantic", "anyio", "mpmath",
                     "imageio", "tifffile", "lazy_loader", "rapidfuzz", "sentencepiece", "torchaudio",
                     "torchvision", "pytorch_lightning", "lightning_fabric", "torchmetrics"}
STDLIB_EXCLUDE = {"site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3",
                  "__pycache__", "turtle.py", "pydoc_data"}
STDLIB_DYNLOAD_EXCLUDE_PREFIXES = ("_tkinter", "_test", "_xxtest", "xxlimited", "_ctypes_test")

# Auto-AVSR (Apache 2.0): only what inference imports, plus its licence and readme.
AUTO_AVSR_FILES = [
    "LICENSE", "README.md", "lightning.py", "cosine.py",
    "datamodule/transforms.py",
    "espnet",
    "preparation/detectors/retinaface/video_process.py",
    "preparation/detectors/retinaface/20words_mean_face.npy",
    "spm/unigram/unigram5000.model", "spm/unigram/unigram5000_units.txt",
]
APP_FILES = [
    "lippy", "data/phrases.yaml", "data/dictionary.txt", "data/org.yaml", "data/orgs", "data/prompts",
    "packaging/selftest.py",
    "tools/__init__.py", "tools/calibrate.py",              # Settings > Advanced "Hey Lippy" Calibrate… runs it
]
# Licence files: next to the app's resources (and in the DMG, tools/make_dmg.sh).
LICENSE_FILES = ["LICENSE", "NOTICE", "MODEL_LICENSE.md", "THIRD_PARTY_LICENSES.md"]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", ".git")

# Sparkle 2: Lippy isn't sandboxed, so Sparkle's XPC services aren't used (Sparkle's docs say they
# may be removed); headers/modules are build-time only. Leaves Autoupdate + Updater.app to sign.
SPARKLE_DROP = ["XPCServices", "Headers", "PrivateHeaders", "Modules"]

MACHO_MAGICS = {b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}
SYSTEM_DEPS = ("/usr/lib/", "/System/", "@rpath/", "@loader_path/", "@executable_path/")


def log(msg: str) -> None:
    print(f"    {msg}", flush=True)


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, symlinks=True, ignore=IGNORE, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def rm(p: Path) -> None:
    if p.is_symlink() or p.is_file():
        p.unlink()
    elif p.is_dir():
        shutil.rmtree(p)


# ----------------------------------------------------------------------------- version
VERSION_RE = re.compile(r"""^__version__\s*=\s*["']([^"']+)["']""", re.M)


def read_version(repo: Path) -> str:
    """lippy/__init__.__version__, parsed (not imported) so the build needs nothing installed."""
    m = VERSION_RE.search((Path(repo) / "lippy" / "__init__.py").read_text())
    if not m:
        raise SystemExit('no __version__ = "X.Y.Z" line in lippy/__init__.py')
    return m.group(1)


# ----------------------------------------------------------------------------- copy
def copy_stdlib(pyfw: Path, home: Path) -> None:
    src = pyfw / "lib" / f"python{PY_VER}"
    dst = home / "lib" / f"python{PY_VER}"
    dst.mkdir(parents=True, exist_ok=True)
    for entry in src.iterdir():
        if entry.name in STDLIB_EXCLUDE or entry.name.startswith("config-"):
            continue
        copy(entry, dst / entry.name)
    dyn = dst / "lib-dynload"
    for so in dyn.iterdir():
        if so.name.startswith(STDLIB_DYNLOAD_EXCLUDE_PREFIXES):
            so.unlink()


def copy_site_packages(venv: Path, home: Path) -> None:
    src = venv / "lib" / f"python{PY_VER}" / "site-packages"
    dst = home / "lib" / f"python{PY_VER}" / "site-packages"
    dst.mkdir(parents=True, exist_ok=True)
    skipped = []
    for entry in sorted(src.iterdir()):
        n = entry.name
        stem = n[:-3] if n.endswith(".py") else n
        if (n in SITE_EXCLUDE or stem in SITE_EXCLUDE or n.startswith(DIST_INFO_EXCLUDE_PREFIXES)
                or n == "__pycache__" or n.endswith(".pth")):     # no .pth hooks in the bundle
            skipped.append(n)
            continue
        copy(entry, dst / n)
    log(f"site-packages: skipped {', '.join(s for s in skipped if not s.endswith('.dist-info'))}")
    for rel in SITE_PRUNE:
        rm(dst / rel)
    for pkg in TEST_DIR_PACKAGES:
        root = dst / pkg
        if not root.is_dir():
            continue
        for d in sorted(root.rglob("*"), reverse=True):
            if d.is_dir() and d.name in TEST_DIR_NAMES and not d.is_symlink():
                rm(d)
    for di in dst.glob("*.dist-info"):          # keep METADATA / licences (importlib.metadata, legal)
        for f in ("RECORD", "INSTALLER", "REQUESTED", "direct_url.json"):
            rm(di / f)
    # (.pyi stay: lazy_loader, used by skimage, reads them at import time)
    for pattern in ("*.a", "*.h", "*.hpp", "*.cuh", "*.pxd", "*.pyx"):
        for f in dst.rglob(pattern):
            if f.is_file():
                f.unlink()


def copy_app(repo: Path, app_dir: Path, info: dict) -> None:
    for rel in APP_FILES:
        copy(repo / rel, app_dir / rel)
    avsr = repo / "third_party" / "auto_avsr"
    for rel in AUTO_AVSR_FILES:
        copy(avsr / rel, app_dir / "third_party" / "auto_avsr" / rel)
    (app_dir / "lippy_bundle.json").write_text(json.dumps(info, indent=2) + "\n")


def copy_licenses(repo: Path, resources: Path) -> None:
    missing = [n for n in LICENSE_FILES if not (repo / n).is_file()]
    if missing:
        raise SystemExit(f"licence files missing from the repo: {', '.join(missing)}")
    resources.mkdir(parents=True, exist_ok=True)
    for name in LICENSE_FILES:
        shutil.copy2(repo / name, resources / name)


def copy_sparkle(sparkle_dir: Path, frameworks: Path) -> None:
    """Sparkle.framework from the verified release (tools/fetch_sparkle.sh), minus build-time-only
    parts. Symlinks are kept: a framework's Versions/Current layout must survive for codesign."""
    src = sparkle_dir / "Sparkle.framework"
    if not (src / "Versions" / "B" / "Sparkle").is_file():
        raise SystemExit(f"no Sparkle.framework at {src} (run tools/fetch_sparkle.sh)")
    dst = frameworks / "Sparkle.framework"
    rm(dst)
    shutil.copytree(src, dst, symlinks=True)
    for name in SPARKLE_DROP:
        rm(dst / name)                       # top-level symlink
        rm(dst / "Versions" / "B" / name)    # the real directory
    lic = sparkle_dir / "LICENSE"
    if lic.is_file():
        shutil.copy2(lic, dst / "Versions" / "B" / "Resources" / "LICENSE")
    log(f"Sparkle.framework from {sparkle_dir.name}")


def add_app_to_path(home: Path, app_dir: Path) -> None:
    """site-packages/lippy-app.pth -> Resources/app on sys.path (relative, so the bundle can move).
    PyConfig.pythonpath_env is ignored with use_environment=0, and a .pth also covers python mode."""
    site = home / "lib" / f"python{PY_VER}" / "site-packages"
    (site / "lippy-app.pth").write_text(os.path.relpath(app_dir, site) + "\n")


# ----------------------------------------------------------------------------- Mach-O
def is_macho(p: Path) -> bool:
    if p.is_symlink() or not p.is_file() or p.stat().st_size < 4096:
        return False
    with open(p, "rb") as f:
        return f.read(4) in MACHO_MAGICS


def machos(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if is_macho(p)]


def _archs(p: Path) -> list[str]:
    r = subprocess.run(["lipo", "-archs", str(p)], capture_output=True, text=True)
    return r.stdout.split() if r.returncode == 0 else []


def thin(p: Path) -> bool:
    archs = _archs(p)
    if len(archs) > 1 and "arm64" in archs:
        subprocess.run(["lipo", "-thin", "arm64", str(p), "-output", str(p)], check=True)
        return True
    if archs and "arm64" not in archs and "arm64e" not in archs:
        log(f"warning: no arm64 slice in {p.name} ({archs}); left as is (can't load on Apple Silicon)")
    return False


def _deps(p: Path) -> list[str]:
    out = subprocess.run(["otool", "-L", str(p)], capture_output=True, text=True, check=True).stdout
    lines = out.splitlines()[1:]
    return [ln.strip().split(" (")[0] for ln in lines if ln.strip()]


def _dylib_id(p: Path) -> str:
    out = subprocess.run(["otool", "-D", str(p)], capture_output=True, text=True).stdout.splitlines()
    return out[1].strip() if len(out) > 1 else ""


def fix_links(contents: Path, pyfw: Path, home: Path, libpython: Path) -> None:
    """Rewrite framework references to @loader_path; fail on any other non-system absolute dep."""
    fw = str(pyfw)
    mapping = {f"{fw}/Python": libpython}
    for p in machos(contents):
        own_id = _dylib_id(p)
        changes = []
        for dep in _deps(p):
            if dep == own_id or dep.startswith(SYSTEM_DEPS):
                continue
            if dep.startswith(fw + "/"):
                target = mapping.get(dep) or home / Path(dep).relative_to(fw)
                if not target.exists():
                    src = Path(dep)
                    if not src.exists():
                        raise SystemExit(f"{p} needs {dep}, which doesn't exist")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src.resolve(), target)
                    thin(target)
                    log(f"bundled {target.relative_to(contents)} (needed by {p.name})")
                rel = os.path.relpath(target, p.parent)
                changes += ["-change", dep, f"@loader_path/{rel}"]
            else:
                raise SystemExit(f"{p.relative_to(contents)} links {dep}, outside the bundle")
        if own_id.startswith(fw + "/"):
            changes += ["-id", f"@rpath/{p.name}"]
        if changes:
            subprocess.run(["install_name_tool", *changes, str(p)], check=True,
                           stderr=subprocess.DEVNULL)
    # second pass: newly bundled dylibs (libssl -> libcrypto) may reference the framework too
    leftovers = [(p, d) for p in machos(contents) for d in _deps(p) if d.startswith(fw + "/")
                 and d != _dylib_id(p)]
    if leftovers:
        fix_links(contents, pyfw, home, libpython)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--venv", required=True)
    ap.add_argument("--pyfw", required=True)
    ap.add_argument("--version", default=None, help="default: lippy/__init__.__version__")
    ap.add_argument("--build", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--sparkle", default=None, help="extracted Sparkle release dir (tools/fetch_sparkle.sh)")
    if "--print-version" in sys.argv[1:]:       # for shell scripts: no other arguments needed
        print(read_version(Path(__file__).resolve().parent.parent))
        return 0
    a = ap.parse_args()

    app, repo, venv, pyfw = (Path(x).resolve() for x in (a.app, a.repo, a.venv, a.pyfw))
    contents = app / "Contents"
    home = contents / "Resources" / "python"
    app_dir = contents / "Resources" / "app"
    libpython = contents / "Frameworks" / f"libpython{PY_VER}.dylib"

    print("==> python runtime", flush=True)
    libpython.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pyfw / "Python", libpython)
    os.chmod(libpython, 0o755)
    copy_stdlib(pyfw, home)
    print("==> site-packages", flush=True)
    copy_site_packages(venv, home)
    print("==> app code", flush=True)
    version = a.version or read_version(repo)
    copy_app(repo, app_dir, {"version": version, "build": a.build, "commit": a.commit,
                             "python": sys.version.split()[0]})
    add_app_to_path(home, app_dir)
    copy_licenses(repo, contents / "Resources")
    log(f"licences: {', '.join(LICENSE_FILES)}")
    if a.sparkle:
        print("==> Sparkle", flush=True)
        copy_sparkle(Path(a.sparkle).resolve(), contents / "Frameworks")

    print("==> Mach-O: thin to arm64, relink", flush=True)
    n = sum(thin(p) for p in machos(contents))
    log(f"thinned {n} universal binaries")
    subprocess.run(["install_name_tool", "-id", f"@rpath/{libpython.name}", str(libpython)], check=True,
                   stderr=subprocess.DEVNULL)
    fix_links(contents, pyfw, home, libpython)

    print("==> byte-compile", flush=True)
    for d in (home / "lib" / f"python{PY_VER}", app_dir):
        compileall.compile_dir(str(d), quiet=2, workers=0,
                               invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
