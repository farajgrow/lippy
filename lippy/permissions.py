"""macOS privacy permissions Lippy needs: Camera, Accessibility, Input Monitoring.

Every function here is safe to call anywhere and never raises: unknown -> None.

    status()   -> {"camera": bool|None, "accessibility": bool|None, "input_monitoring": bool|None}
    missing()  -> ["camera", ...]  (anything not granted, including not-yet-asked)
    request_camera(timeout=30)     call on the MAIN thread before the AppKit loop starts:
                                   OpenCV cannot show the prompt from its capture thread.
    request_input_monitoring()     IOHIDRequestAccess (shows the system prompt once)
    request_accessibility()        AXIsProcessTrustedWithOptions(prompt=True)
    open_settings(kind)            open the matching System Settings privacy pane

When run from Lippy.app these grants belong to "Lippy" (dev.lippy.Lippy); when run from a
terminal they belong to the terminal app.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import threading
import time
from typing import Callable, Optional

KINDS = ("camera", "accessibility", "input_monitoring")

_PANE = "x-apple.systempreferences:com.apple.preference.security?"
SETTINGS_URLS = {
    "camera": _PANE + "Privacy_Camera",
    "accessibility": _PANE + "Privacy_Accessibility",
    "input_monitoring": _PANE + "Privacy_ListenEvent",
    "automation": _PANE + "Privacy_Automation",
}

# AVAuthorizationStatus
_AV_NOT_DETERMINED, _AV_RESTRICTED, _AV_DENIED, _AV_AUTHORIZED = 0, 1, 2, 3
# IOHIDRequestType / IOHIDAccessType (IOKit/hidsystem/IOHIDLib.h)
_kIOHIDRequestTypeListenEvent = 1
_kIOHIDAccessTypeGranted, _kIOHIDAccessTypeDenied, _kIOHIDAccessTypeUnknown = 0, 1, 2

_iokit = None


def _iokit_lib():
    global _iokit
    if _iokit is None:
        lib = ctypes.cdll.LoadLibrary(ctypes.util.find_library("IOKit")
                                      or "/System/Library/Frameworks/IOKit.framework/IOKit")
        lib.IOHIDCheckAccess.argtypes = [ctypes.c_uint32]
        lib.IOHIDCheckAccess.restype = ctypes.c_uint32
        lib.IOHIDRequestAccess.argtypes = [ctypes.c_uint32]
        lib.IOHIDRequestAccess.restype = ctypes.c_bool
        _iokit = lib
    return _iokit


# ------------------------------------------------------------------ status
def camera_status() -> Optional[bool]:
    try:
        from AVFoundation import AVCaptureDevice, AVMediaTypeVideo
        s = int(AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeVideo))
    except Exception:  # noqa: BLE001
        return None
    if s == _AV_AUTHORIZED:
        return True
    if s in (_AV_DENIED, _AV_RESTRICTED):
        return False
    return None


def accessibility_status() -> Optional[bool]:
    try:
        from ApplicationServices import AXIsProcessTrusted
        return bool(AXIsProcessTrusted())
    except Exception:  # noqa: BLE001
        return None


def input_monitoring_status() -> Optional[bool]:
    try:
        r = int(_iokit_lib().IOHIDCheckAccess(_kIOHIDRequestTypeListenEvent))
    except Exception:  # noqa: BLE001
        return None
    if r == _kIOHIDAccessTypeGranted:
        return True
    if r == _kIOHIDAccessTypeDenied:
        return False
    return None


def status() -> dict:
    return {"camera": camera_status(),
            "accessibility": accessibility_status(),
            "input_monitoring": input_monitoring_status()}


def missing() -> list[str]:
    try:
        s = status()
        return [k for k in KINDS if s.get(k) is not True]
    except Exception:  # noqa: BLE001
        return list(KINDS)


# ------------------------------------------------------------------ requests
def request_camera(timeout: float = 30.0) -> Optional[bool]:
    """Ask for camera access, blocking until the user answers (or timeout -> None).

    Call on the main thread before AppHelper.runEventLoop(): we spin the current run loop
    ourselves so the system prompt can appear and the completion handler can fire.
    Returns immediately if the user already answered.
    """
    current = camera_status()
    if current is not None:
        return current
    try:
        from AVFoundation import AVCaptureDevice, AVMediaTypeVideo
        from Foundation import NSDate, NSDefaultRunLoopMode, NSRunLoop
    except Exception:  # noqa: BLE001
        return None
    done = threading.Event()
    answer: list[bool] = []

    def handler(granted):
        answer.append(bool(granted))
        done.set()

    try:
        AVCaptureDevice.requestAccessForMediaType_completionHandler_(AVMediaTypeVideo, handler)
        loop = NSRunLoop.currentRunLoop()
        deadline = time.monotonic() + max(0.0, timeout)
        while not done.is_set() and time.monotonic() < deadline:
            loop.runMode_beforeDate_(NSDefaultRunLoopMode, NSDate.dateWithTimeIntervalSinceNow_(0.1))
    except Exception:  # noqa: BLE001
        return None
    return answer[0] if answer else None


def request_input_monitoring() -> Optional[bool]:
    """Shows the Input Monitoring prompt (first time only); True if already granted."""
    try:
        if input_monitoring_status() is True:
            return True
        return bool(_iokit_lib().IOHIDRequestAccess(_kIOHIDRequestTypeListenEvent))
    except Exception:  # noqa: BLE001
        return None


def request_accessibility() -> Optional[bool]:
    """Shows the 'open System Settings' Accessibility prompt if not trusted yet."""
    try:
        from ApplicationServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt
        return bool(AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True}))
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ settings
def settings_url(kind: str) -> Optional[str]:
    return SETTINGS_URLS.get(kind)


def _open_url(url: str) -> bool:
    from AppKit import NSWorkspace
    from Foundation import NSURL
    return bool(NSWorkspace.sharedWorkspace().openURL_(NSURL.URLWithString_(url)))


def open_settings(kind: str, opener: Optional[Callable[[str], object]] = None) -> bool:
    """Open System Settings at the privacy pane for `kind` (see SETTINGS_URLS)."""
    url = settings_url(kind)
    if url is None:
        return False
    try:
        r = (opener or _open_url)(url)
        return True if r is None else bool(r)
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    print(status())
