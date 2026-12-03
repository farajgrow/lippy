"""Run by Lippy.app's launcher for `--lippy-selftest`: import the heavy modules, print versions and
the interpreter setup, check permission status (no prompts), then exit.

    dist/Lippy.app/Contents/MacOS/Lippy --lippy-selftest            # quick: imports + setup
    dist/Lippy.app/Contents/MacOS/Lippy --lippy-selftest --deep     # + FaceMesh, lip model, HTTPS
    open dist/Lippy.app --args --lippy-selftest                     # as Finder launches it; output in the log

--deep also runs one lip-reading pass on noise when the checkpoint is present (or --ckpt PATH),
and in a release build fails if anything (Python module, dylib, sys.path entry) is loaded from
outside the bundle - the check that the app will run on a Mac without python.org Python or a repo.
--require-updater fails unless Sparkle auto-updates are available (lippy/updater.py).
--modules FILE writes the top-level modules that ended up imported (used to decide what to trim).
"""
import argparse
import os
import sys
import time

REPO = os.environ.get("LIPPY_REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# Shipped in Contents/Resources by packaging/bundle.py (LICENSE_FILES there).
LICENSE_FILES = ("LICENSE", "NOTICE", "MODEL_LICENSE.md", "THIRD_PARTY_LICENSES.md")
SYSTEM_PREFIXES = ("/usr/lib/", "/System/", "/Library/Apple/", "/private/var/db/", "/usr/share/")


def _dyld_images() -> list[str]:
    import ctypes
    lib = ctypes.CDLL(None)
    lib._dyld_image_count.restype = ctypes.c_uint32
    lib._dyld_get_image_name.restype = ctypes.c_char_p
    lib._dyld_get_image_name.argtypes = [ctypes.c_uint32]
    return [lib._dyld_get_image_name(i).decode() for i in range(lib._dyld_image_count())]


def _bundle_root():
    """Lippy.app/Contents when running a release build, else None."""
    from lippy import config
    if not config.IS_BUNDLE:
        return None
    return os.path.realpath(os.path.join(str(config.ROOT), "..", ".."))


def _deep(args) -> bool:
    ok = True
    import numpy as np

    import lippy
    import pkgutil
    for m in pkgutil.iter_modules(lippy.__path__):
        t0 = time.time()
        try:
            __import__(f"lippy.{m.name}")
            print(f"  import lippy.{m.name:<14} ok  {time.time() - t0:5.2f}s")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  import lippy.{m.name:<14} FAILED {e!r}")

    try:
        from lippy.capture import FaceTracker, MouthCropper
        t0 = time.time()
        tr = FaceTracker()
        lm = tr(np.zeros((480, 640, 3), np.uint8))
        tr.close()
        MouthCropper()
        print(f"facemesh ok ({'face' if lm is not None else 'no face'} on a black frame) {time.time() - t0:.2f}s")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"facemesh FAILED {e!r}")

    from lippy import config
    ckpt = args.ckpt or str(config.VSR_CKPT)
    if os.path.exists(ckpt):
        try:
            from lippy.vsr import LipReader
            t0 = time.time()
            r = LipReader(ckpt=ckpt, device=args.device, beam_size=4)
            load_s = time.time() - t0
            t0 = time.time()
            hyps = r.transcribe_mouths(np.random.default_rng(0).integers(0, 255, (30, 96, 96), dtype=np.uint8), 3)
            print(f"lip model ok on {r.device}: load {load_s:.1f}s, 30 frames {time.time() - t0:.2f}s "
                  f"-> {[h.text for h in hyps][:2]}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"lip model FAILED {e!r}")
    else:
        print(f"lip model skipped: no checkpoint at {ckpt}")

    try:
        import ssl
        n = ssl.create_default_context().cert_store_stats().get("x509_ca", 0)
        print(f"https: default context has {n} CA certificates (SSL_CERT_FILE={os.environ.get('SSL_CERT_FILE')})")
        from lippy import config as _c
        ok &= n > 0 or not _c.IS_BUNDLE      # dev python.org Python may have no certs installed
        import anthropic
        anthropic.Anthropic(api_key="sk-ant-selftest")      # builds the httpx client; no request
        print("anthropic client ok")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"https/anthropic FAILED {e!r}")

    root = _bundle_root()
    if root:
        # (torch.ops / torch.classes have fake relative __file__s: only absolute paths count)
        outside_mods = sorted({f"{m.__name__} ({m.__file__})" for m in list(sys.modules.values())
                               if isinstance(getattr(m, "__file__", None), str) and os.path.isabs(m.__file__)
                               and not os.path.realpath(m.__file__).startswith(root)})
        outside_libs = [p for p in _dyld_images()
                        if not os.path.realpath(p).startswith(root) and not p.startswith(SYSTEM_PREFIXES)]
        outside_path = [p for p in sys.path if p and os.path.exists(p) and not os.path.realpath(p).startswith(root)]
        print(f"self-contained: modules outside bundle={outside_mods} dylibs outside={outside_libs} "
              f"sys.path outside={outside_path}")
        ok &= not outside_mods and not outside_libs and not outside_path

    if args.modules:
        top = sorted({n.split(".")[0] for n in sys.modules})
        with open(args.modules, "w") as f:
            f.write("\n".join(top) + "\n")
        print(f"wrote {len(top)} top-level modules to {args.modules}")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--modules", default=None)
    ap.add_argument("--require-updater", action="store_true",
                    help="fail unless lippy.updater.available() (release builds with a Sparkle key)")
    args, _ = ap.parse_known_args(argv)

    ok = True
    print(f"selftest pid={os.getpid()} cwd={os.getcwd()}")
    print(f"python {sys.version.split()[0]}  executable={sys.executable}")
    print(f"sys.prefix={sys.prefix}\nsys.base_prefix={sys.base_prefix}")
    from lippy import config
    if config.IS_BUNDLE:
        print(f"release bundle: {config.BUNDLE_INFO_FILE.read_text().strip()}")
        print(f"user data: {config.USER_DATA_DIR}")
    else:
        venv_site = [p for p in sys.path if ".venv" in p and p.endswith("site-packages")]
        venv_active = sys.prefix != sys.base_prefix and bool(venv_site)
        print(f"venv active: {venv_active} {venv_site}")
        ok &= venv_active
    for name in ("numpy", "cv2", "mediapipe", "torch", "AppKit", "AVFoundation", "ServiceManagement",
                 "WebKit", "pynput", "anthropic", "mlx_lm"):
        t0 = time.time()
        try:
            mod = __import__(name)
            ver = getattr(mod, "__version__", "")
            print(f"  import {name:<18} ok  {ver:<12} {time.time() - t0:5.2f}s  {getattr(mod, '__file__', '')}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  import {name:<18} FAILED {e!r}")
    try:
        import torch
        print(f"torch mps available: {torch.backends.mps.is_available()}")
    except Exception:  # noqa: BLE001
        pass
    try:
        from Foundation import NSBundle
        b = NSBundle.mainBundle()
        print(f"main bundle: {b.bundleIdentifier()} {b.bundlePath()}")
    except Exception as e:  # noqa: BLE001
        print(f"main bundle: error {e!r}")
    root = _bundle_root()
    if root:
        missing = [n for n in LICENSE_FILES if not os.path.isfile(os.path.join(root, "Resources", n))]
        print(f"licences: {'all present' if not missing else 'MISSING ' + ', '.join(missing)}")
        ok &= not missing
        try:
            from lippy import diagnostics
            print(f"issues go to: {diagnostics.REPO_URL}")
            ok &= "OWNER" not in diagnostics.REPO_URL
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"diagnostics import FAILED {e!r}")
    try:
        import lippy  # noqa: F401
        from lippy import login_item, permissions
        print(f"permissions: {permissions.status()}  missing={permissions.missing()}")
        print(f"login item enabled: {login_item.is_enabled()}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"lippy import FAILED {e!r}")
    try:
        from lippy import updater
        st = updater.status()
        print(f"updater: {st}")
        if config.IS_BUNDLE and st.get("framework") and not updater._load():
            ok = False          # Sparkle is bundled but won't load: a packaging/signing bug
        if args.require_updater and not st.get("available"):
            ok = False
        if args.require_updater and st.get("available"):
            # Create Sparkle's controller without starting it (no network, no update check).
            cls = updater._classes["SPUStandardUpdaterController"]
            c = cls.alloc().initWithStartingUpdater_updaterDelegate_userDriverDelegate_(False, None, None)
            u = c.updater() if c is not None else None
            print(f"sparkle: controller={type(c).__name__} feed={u.feedURL() if u else None} "
                  f"auto={u.automaticallyChecksForUpdates() if u else None}")
            ok &= u is not None
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"updater FAILED {e!r}")
    if args.deep:
        ok &= _deep(args)
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
