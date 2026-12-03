"""Auto-updates through Sparkle 2 (release builds only).

    from lippy import updater
    updater.start()                 # app startup, main thread: background checks per Info.plist
    if updater.available():         # e.g. show a "Check for Updates…" menu item
        updater.check_for_updates() # user-initiated check (shows Sparkle's window)

tools/build_release.sh puts Sparkle.framework in Contents/Frameworks and writes SUFeedURL,
SUPublicEDKey, SUEnableAutomaticChecks and SUScheduledCheckInterval into Info.plist; Sparkle reads
them itself. Updates are EdDSA-signed (tools/release.sh) and checked against SUPublicEDKey.

Everything here is a no-op that never raises when updates can't work: running from a checkout or
the dev app (no Sparkle), the framework missing or failing to load, or a build without a feed URL
or public key (LIPPY_ALLOW_NO_UPDATES=1). status() says which.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Optional

from lippy import config

_lock = threading.RLock()
_loaded: Optional[bool] = None        # None: not tried yet
_classes: dict[str, Any] = {}
_controller: Any = None
_error: str = ""


def _main_bundle():
    from Foundation import NSBundle
    return NSBundle.mainBundle()


def _info(key: str) -> str:
    try:
        v = _main_bundle().objectForInfoDictionaryKey_(key)
        return str(v).strip() if v is not None else ""
    except Exception:  # noqa: BLE001
        return ""


def framework_path() -> Optional[str]:
    """Contents/Frameworks/Sparkle.framework of the running release bundle, else None."""
    if not config.IS_BUNDLE:
        return None
    candidates = []
    try:
        fw = _main_bundle().privateFrameworksPath()
        if fw:
            candidates.append(os.path.join(str(fw), "Sparkle.framework"))
    except Exception:  # noqa: BLE001
        pass
    # config.ROOT is Contents/Resources/app in a release bundle
    candidates.append(os.path.join(str(config.ROOT), "..", "..", "Frameworks", "Sparkle.framework"))
    for p in candidates:
        if os.path.isfile(os.path.join(p, "Versions", "B", "Sparkle")):
            return os.path.realpath(p)
    return None


def _load() -> bool:
    """Load Sparkle.framework into the process once; True when SPUStandardUpdaterController exists."""
    global _loaded, _error
    with _lock:
        if _loaded is not None:
            return _loaded
        _loaded = False
        path = framework_path()
        if path is None:
            _error = "no Sparkle.framework (dev build or checkout)"
            return False
        try:
            import objc
            ns: dict[str, Any] = {}
            objc.loadBundle("Sparkle", ns, bundle_path=path)
            cls = ns.get("SPUStandardUpdaterController") or objc.lookUpClass("SPUStandardUpdaterController")
            _classes["SPUStandardUpdaterController"] = cls
            _loaded = True
        except Exception as e:  # noqa: BLE001
            _error = f"loading Sparkle failed: {e!r}"
        return _loaded


def available() -> bool:
    """True when this build can check for updates: release bundle, Sparkle loads, feed + key set."""
    try:
        if not config.IS_BUNDLE:
            return False
        if not _info("SUFeedURL") or not _info("SUPublicEDKey"):
            return False
        return _load()
    except Exception:  # noqa: BLE001
        return False


def status() -> dict:
    """For logs / diagnostics. Never raises."""
    try:
        return {"bundle": bool(config.IS_BUNDLE), "framework": framework_path(),
                "feed": _info("SUFeedURL") if config.IS_BUNDLE else "",
                "public_key": bool(_info("SUPublicEDKey")) if config.IS_BUNDLE else False,
                "available": available(), "started": _controller is not None, "error": _error}
    except Exception as e:  # noqa: BLE001
        return {"available": False, "error": repr(e)}


def _on_main(fn) -> None:
    """Run fn on the main thread (now, when already on it)."""
    if threading.current_thread() is threading.main_thread():
        fn()
        return
    from PyObjCTools import AppHelper
    AppHelper.callAfter(fn)


def _ensure_controller() -> Any:
    """Create the SPUStandardUpdaterController (main thread only). Starting the updater makes
    Sparkle schedule background checks as Info.plist says (SUEnableAutomaticChecks)."""
    global _controller, _error
    with _lock:
        if _controller is None:
            cls = _classes["SPUStandardUpdaterController"]
            _controller = cls.alloc().initWithStartingUpdater_updaterDelegate_userDriverDelegate_(
                True, None, None)
            if _controller is None:
                _error = "SPUStandardUpdaterController init returned nil"
        return _controller


def start() -> bool:
    """Start Sparkle's updater (background checks). Call once at app start-up, ideally on the main
    thread before the run loop. Returns whether the updater was (or is being) started."""
    try:
        if not available():
            return False

        def go() -> None:
            global _error
            try:
                _ensure_controller()
            except Exception as e:  # noqa: BLE001
                _error = f"starting Sparkle failed: {e!r}"
        _on_main(go)
        return True
    except Exception:  # noqa: BLE001
        return False


def check_for_updates() -> bool:
    """User-initiated check (e.g. "Check for Updates…"): Sparkle shows its own window with the
    result. Returns False (and does nothing) when updates aren't available in this build."""
    try:
        if not available():
            return False

        def go() -> None:
            global _error
            try:
                c = _ensure_controller()
                if c is None:
                    return
                try:     # Lippy is a menu-bar (LSUIElement) app: bring Sparkle's window to the front
                    from AppKit import NSApp
                    NSApp.activateIgnoringOtherApps_(True)
                except Exception:  # noqa: BLE001
                    pass
                c.checkForUpdates_(None)
            except Exception as e:  # noqa: BLE001
                _error = f"check for updates failed: {e!r}"
        _on_main(go)
        return True
    except Exception:  # noqa: BLE001
        return False
