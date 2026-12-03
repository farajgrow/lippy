"""Look settings: the app's light/dark appearance and the pill's glow.

    from lippy import appearance
    appearance.apply()               # settings "appearance" -> NSApp.appearance (+ Home page)
    appearance.apply_pill(app.pill)  # settings "pill_glow" / "pill_glow_style" -> the pill

The app calls both at start, and again from its settings subscription when "appearance",
"pill_glow" or "pill_glow_style" change. The Settings window also calls them straight away so a
change is instant; both are idempotent. Neither ever raises.

"pill_glow_style" is "auto" (the default: chromatic in light mode, metallic in dark, where the
rainbow reads poorly), "chromatic", "metallic" or "soft"; resolve_glow_style() turns it into the
style actually drawn for an appearance. The pill and the Home window both use it.

"appearance" is "system" (follow macOS), "light" or "dark". Native windows (Settings,
onboarding, recorder) follow NSApp's appearance on their own; the Home page is told through its
bridge (lippy.home.appearance_changed).
"""
from __future__ import annotations

import sys
import threading
from typing import Any, Optional

CHOICES = (("system", "System"), ("light", "Light"), ("dark", "Dark"))
GLOW_STYLES = (("auto", "Automatic"), ("chromatic", "Chromatic"), ("metallic", "Metallic"),
               ("soft", "Soft"))
GLOW_STYLE_VALUES = tuple(v for v, _ in GLOW_STYLES)
DEFAULT_GLOW_STYLE = "auto"
DRAWN_GLOW_STYLES = ("chromatic", "metallic", "soft")    # what "auto" resolves to


def normalize_glow_style(value: Any) -> str:
    """A saved "pill_glow_style" as one of GLOW_STYLE_VALUES; unknown / empty -> "auto"."""
    v = str(value or "").strip().lower()
    return v if v in GLOW_STYLE_VALUES else DEFAULT_GLOW_STYLE


def resolve_glow_style(value: Any, dark: bool) -> str:
    """The style drawn for a setting in an appearance: "auto" is chromatic in light mode and
    metallic in dark mode; the others are themselves. Always one of DRAWN_GLOW_STYLES."""
    v = normalize_glow_style(value)
    if v == "auto":
        return "metallic" if dark else "chromatic"
    return v

# Same strings as AppKit's NSAppearanceNameAqua / NSAppearanceNameDarkAqua.
_NAMES = {"light": "NSAppearanceNameAqua", "dark": "NSAppearanceNameDarkAqua"}


def _log(msg: str) -> None:
    print(f"[appearance] {msg}", file=sys.stderr, flush=True)


def ns_appearance_name(value: Any) -> Optional[str]:
    """"light" -> "NSAppearanceNameAqua", "dark" -> "NSAppearanceNameDarkAqua", anything else
    (system, unknown) -> None (follow macOS)."""
    return _NAMES.get(str(value or "").strip().lower())


def _setting(key: str) -> Any:
    from lippy import settings
    return settings.get(key)


def _on_main(fn) -> None:
    if threading.current_thread() is threading.main_thread():
        fn()
    else:
        from PyObjCTools import AppHelper
        AppHelper.callAfter(fn)


def apply(value: Optional[str] = None) -> None:
    """Set NSApp's appearance from value (None = the "appearance" setting), on the main thread,
    then tell the Home window (if open) so its page re-themes."""
    try:
        if value is None:
            value = _setting("appearance")
        name = ns_appearance_name(value)
    except Exception as e:  # noqa: BLE001
        _log(f"could not read the setting: {e!r}")
        return

    def run():
        try:
            from AppKit import NSAppearance, NSApplication
            ns = NSApplication.sharedApplication()
            want = NSAppearance.appearanceNamed_(name) if name else None
            cur = ns.appearance()
            if (cur.name() if cur is not None else None) != (want.name() if want is not None else None):
                ns.setAppearance_(want)
        except Exception as e:  # noqa: BLE001
            _log(f"could not set {value!r}: {e!r}")
        try:
            from lippy import home
            home.appearance_changed()
        except Exception as e:  # noqa: BLE001
            _log(f"could not update Home: {e!r}")

    try:
        _on_main(run)
    except Exception as e:  # noqa: BLE001
        _log(f"could not schedule: {e!r}")


def apply_pill(pill: Any) -> None:
    """Forward the glow settings to the pill (pill.set_glow_enabled / set_glow_style, when the
    pill has them)."""
    if pill is None:
        return
    try:
        glow, style = bool(_setting("pill_glow")), normalize_glow_style(_setting("pill_glow_style"))
    except Exception as e:  # noqa: BLE001
        _log(f"could not read glow settings: {e!r}")
        return
    for meth, arg in (("set_glow_enabled", glow), ("set_glow_style", style)):
        fn = getattr(pill, meth, None)
        if callable(fn):
            try:
                fn(arg)
            except Exception as e:  # noqa: BLE001
                _log(f"pill.{meth}({arg!r}) failed: {e!r}")
