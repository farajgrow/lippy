"""Launch Lippy at login via SMAppService.mainAppService (macOS 13+).

Only meaningful inside Lippy.app (bundle id dev.lippy.Lippy); from a terminal
is_enabled() returns None and set_enabled() returns False. Never raises.
The app shows up under System Settings > General > Login Items as "Lippy".
"""
from __future__ import annotations

from typing import Optional

BUNDLE_ID = "dev.lippy.Lippy"

# SMAppServiceStatus
_NOT_REGISTERED, _ENABLED, _REQUIRES_APPROVAL, _NOT_FOUND = 0, 1, 2, 3


def in_bundle() -> bool:
    try:
        from Foundation import NSBundle
        return NSBundle.mainBundle().bundleIdentifier() == BUNDLE_ID
    except Exception:  # noqa: BLE001
        return False


def _service():
    if not in_bundle():
        return None
    try:
        from ServiceManagement import SMAppService
        return SMAppService.mainAppService()
    except Exception:  # noqa: BLE001
        return None


def is_enabled() -> Optional[bool]:
    svc = _service()
    if svc is None:
        return None
    try:
        s = int(svc.status())
    except Exception:  # noqa: BLE001
        return None
    if s == _ENABLED:
        return True
    if s in (_NOT_REGISTERED, _NOT_FOUND):
        return False
    return None  # requires approval in System Settings > Login Items


def set_enabled(on: bool) -> bool:
    """Register/unregister the app as a login item. True on success."""
    svc = _service()
    if svc is None:
        return False
    try:
        if on:
            ok, _err = svc.registerAndReturnError_(None)
        else:
            ok, _err = svc.unregisterAndReturnError_(None)
        return bool(ok)
    except Exception:  # noqa: BLE001
        return False
