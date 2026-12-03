"""Frontmost app -> AppContext (name, bundle id, writing style, on-screen text for disambiguation)."""
from __future__ import annotations

import subprocess
import time

from lippy import config
from lippy.types import AppContext, Style

BROWSER_BUNDLES = {
    "com.google.Chrome": "Google Chrome",
    "com.apple.Safari": "Safari",
    "company.thebrowser.Browser": "Arc",
}
BROWSER_CACHE_S = 2.0
OSASCRIPT_TIMEOUT_S = 0.6

# (substring of url/title lower-cased, style); first match wins
BROWSER_RULES = [
    ("mail.google", Style.EMAIL), ("gmail", Style.EMAIL), ("outlook", Style.EMAIL),
    ("docs.google", Style.DOC),
    ("slack.com", Style.CHAT), ("app.slack", Style.CHAT), ("slack", Style.CHAT),
    ("claude.ai", Style.PROMPT), ("chatgpt", Style.PROMPT), ("chat.openai", Style.PROMPT),
]

_cache: dict = {"bundle": None, "t": 0.0, "value": ""}


def _front_app() -> tuple[str, str]:
    from AppKit import NSWorkspace
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None:
        return "", ""
    return str(app.localizedName() or ""), str(app.bundleIdentifier() or "")


def _browser_script(app_name: str) -> str:
    if app_name == "Safari":
        return ('tell application "Safari" to return (URL of current tab of front window) '
                '& linefeed & (name of current tab of front window)')
    return (f'tell application "{app_name}" to return (URL of active tab of front window) '
            '& linefeed & (title of active tab of front window)')


def _browser_text(bundle_id: str) -> str:
    """URL, newline, title of the active tab (best effort, cached briefly)."""
    now = time.monotonic()
    if _cache["bundle"] == bundle_id and now - _cache["t"] < BROWSER_CACHE_S:
        return _cache["value"]
    value = ""
    try:
        r = subprocess.run(["osascript", "-e", _browser_script(BROWSER_BUNDLES[bundle_id])],
                           capture_output=True, text=True, timeout=OSASCRIPT_TIMEOUT_S)
        if r.returncode == 0:
            value = r.stdout.strip()
    except Exception:
        value = ""
    _cache.update(bundle=bundle_id, t=now, value=value)
    return value


def style_for_browser_text(text: str) -> Style | None:
    low = text.lower()
    for needle, style in BROWSER_RULES:
        if needle in low:
            return style
    return None


def style_for_bundle(bundle_id: str) -> Style:
    return Style(config.APP_STYLES.get(bundle_id, config.DEFAULT_STYLE))


def tab_title(browser_text: str) -> str:
    """The title part of _browser_text() ("url\ntitle"; older form "url title")."""
    if "\n" in browser_text:
        return browser_text.split("\n", 1)[1].strip()
    parts = browser_text.split(" ", 1)
    return parts[1].strip() if len(parts) == 2 and "://" in parts[0] else ""


def _screen(bundle: str, title: str):
    try:
        from lippy import screen_context
        return screen_context.collect(bundle, tab_title=title)
    except Exception:  # noqa: BLE001
        return None


def frontmost() -> AppContext:
    try:
        name, bundle = _front_app()
    except Exception:
        name, bundle = "", ""
    style = style_for_bundle(bundle)
    title = ""
    if bundle in BROWSER_BUNDLES:
        text = _browser_text(bundle)
        mapped = style_for_browser_text(text)
        if mapped is not None:
            style = mapped
        title = tab_title(text)
    return AppContext(app_name=name, bundle_id=bundle, style=style, screen=_screen(bundle, title))
