"""On-screen text near the cursor -> ScreenContext, for disambiguating names and identifiers.

Read through the macOS Accessibility API (the same permission Lippy already needs to paste):
  * the focused window's title (VS Code / Cursor: "file — project"; terminals: the directory),
  * the selected text in the focused element,
  * up to MAX_BEFORE characters before the insertion point (AXValue + AXSelectedTextRange, or
    AXStringForRange when the element's text is huge, e.g. a terminal's scrollback).

Privacy rules (hard):
  * never read a secure text field (role or subrole AXSecureTextField) or a field whose role can't
    be determined (fail closed), and read nothing at all while a password manager is frontmost;
  * every field is length-capped, and secrets are redacted: token-like strings (API keys, long
    hex/base64, AWS key ids and secret keys), values after password/secret/token/key labels, and
    user:pass in URLs;
  * the whole read has a TIMEOUT_S budget (a hung app can't stall the pipeline);
  * off when settings "screen_context" is False.

collect() never raises; on any problem it returns what it has (possibly an empty ScreenContext).
Called from context.frontmost(), i.e. on the same background thread, never on the camera thread.
"""
from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from lippy.types import ScreenContext

TIMEOUT_S = 0.15             # whole collection budget
AX_MESSAGE_TIMEOUT_S = 0.08  # per Accessibility message (a hung target app answers nothing)
MAX_TITLE = 160
MAX_SELECTED = 300
MAX_BEFORE = 400
MAX_TAB_TITLE = 160
MAX_VALUE_CHARS = 20_000     # above this, read only the slice before the cursor (AXStringForRange)

SECURE = "AXSecureTextField"
# Frontmost apps whose content is never read (title included).
PASSWORD_MANAGERS = {
    "com.1password.1password", "com.agilebits.onepassword7", "com.agilebits.onepassword-osx",
    "com.bitwarden.desktop", "com.apple.keychainaccess", "com.apple.Passwords",
    "com.lastpass.LastPass", "com.dashlane.dashlanephonefinal", "com.dashlane.Dashlane",
    "in.sinew.Enpass-Desktop", "org.keepassxc.keepassxc", "com.keepassxc.keepassxc",
    "com.sibersystems.RoboForm", "com.nordpass.macos.NordPass", "com.proton.pass.electron",
}
EDITORS = {
    "com.microsoft.VSCode", "com.microsoft.VSCodeInsiders", "com.vscodium",
    "com.todesktop.230313mzl4w4u92",   # Cursor
    "com.exafunction.windsurf", "dev.zed.Zed",
}
TERMINALS = {"com.apple.Terminal", "com.googlecode.iterm2", "dev.warp.Warp-Stable",
             "com.mitchellh.ghostty", "net.kovidgoyal.kitty", "io.alacritty"}

_SECRET_RE = re.compile(
    r"(?:sk|pk|rk|ghp|gho|ghs|xox[abposr]|AKIA|eyJ)[A-Za-z0-9_\-]{12,}"   # common key prefixes / JWTs
    # long letter+digit runs (hex digests, base64 keys); plain long identifiers have no digits
    r"|\b(?=[A-Za-z0-9+_\-]*\d)(?=[A-Za-z0-9+_\-]*[A-Za-z])[A-Za-z0-9+_\-]{32,}={0,2}")
# `password: hunter2`, `API_KEY=...`, `"token": "abc"`, `aws_secret_access_key = ...`: keep the
# label, redact the value. The label may carry a prefix ending in _ . or - (DB_PASSWORD, x-api-key),
# but not a bare one ("monkey:" is not a key).
_KV_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<label>(?:[A-Za-z0-9_.-]*[_.-])?"
    r"(?:password|passwd|secret|token|api[_-]?key|key))"
    r"(?P<sep>[\"']?[ \t]*[:=][ \t]*)"
    r"(?P<value>\"[^\"\n]*\"|'[^'\n]*'|[^\s,;\"'`]+)",
    re.IGNORECASE)
# scheme://user:pass@host -> scheme://[redacted]@host
_URL_CREDS_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@")
_AWS_KEY_ID_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
# A standalone 40-char base64-ish run with upper, lower and a digit: an AWS secret access key (which
# may contain / and +). Paths start with / and ordinary words never get near 40 chars.
_AWS_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9/+=])(?=[A-Za-z0-9/+]*[A-Z])(?=[A-Za-z0-9/+]*[a-z])(?=[A-Za-z0-9/+]*[0-9])"
    r"[A-Za-z0-9+][A-Za-z0-9/+]{39}(?![A-Za-z0-9/+=])")
_TITLE_SPLIT_RE = re.compile(r"\s+[—–-]\s+")
_PATH_RE = re.compile(r"(~?/[^\s:()]*)")

_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="screen-ctx")
_busy = threading.Lock()


def _ax():
    import ApplicationServices as AS   # PyObjC; imported lazily (tests mock this module)
    return AS


def _kv_sub(m: re.Match) -> str:
    label, sep, value = m.group("label"), m.group("sep"), m.group("value")
    # prose like "Key: the idea is..." -- a bare `key:` followed by a plain word is left alone
    if label.lower() == "key" and "=" not in sep and value.isalpha():
        return m.group(0)
    if value[:1] in "\"'" and len(value) >= 2:
        return f"{label}{sep}{value[0]}[redacted]{value[-1]}"
    return f"{label}{sep}[redacted]"


def redact(text: str) -> str:
    text = _URL_CREDS_RE.sub(r"\1[redacted]@", text)
    text = _KV_SECRET_RE.sub(_kv_sub, text)
    text = _AWS_KEY_ID_RE.sub("[redacted]", text)
    text = _AWS_SECRET_RE.sub("[redacted]", text)
    return _SECRET_RE.sub("[redacted]", text)


def _clean(text, cap: int, keep_tail: bool = False) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = text.replace("\x00", "").strip() if not keep_tail else text.replace("\x00", "")
    text = redact(text)
    if len(text) > cap:
        text = text[-cap:] if keep_tail else text[:cap]
    return text


# --- AX helpers (all return None on any failure) ---------------------------------
def _attr(el, name):
    if el is None:
        return None
    try:
        err, val = _ax().AXUIElementCopyAttributeValue(el, name, None)
    except Exception:  # noqa: BLE001
        return None
    return val if err == 0 else None


def _param_attr(el, name, param):
    try:
        err, val = _ax().AXUIElementCopyParameterizedAttributeValue(el, name, param, None)
    except Exception:  # noqa: BLE001
        return None
    return val if err == 0 else None


def _range(ax_value):
    """AXValue(CFRange) -> (location, length) or None."""
    if ax_value is None:
        return None
    try:
        AS = _ax()
        ok, rng = AS.AXValueGetValue(ax_value, AS.kAXValueCFRangeType, None)
    except Exception:  # noqa: BLE001
        return None
    if not ok or rng is None:
        return None
    try:
        return int(rng.location), int(rng.length)
    except AttributeError:
        try:
            return int(rng[0]), int(rng[1])
        except Exception:  # noqa: BLE001
            return None


# AX errors that just mean "this element has no such attribute" (kAXErrorAttributeUnsupported,
# kAXErrorNoValue); anything else (timeout, cannot complete, invalid element) means "unknown".
_AX_ABSENT = (-25205, -25212)
_UNKNOWN = object()


def _attr_or_unknown(el, name):
    """Like _attr, but _UNKNOWN when the app failed to answer (vs. None for a plain absent value)."""
    try:
        err, val = _ax().AXUIElementCopyAttributeValue(el, name, None)
    except Exception:  # noqa: BLE001
        return _UNKNOWN
    if err == 0:
        return val
    return None if err in _AX_ABSENT else _UNKNOWN


def is_secure(el) -> bool:
    """True for password fields, and (fail closed) whenever we can't tell what the element is:
    no role, or the role/subrole query errored. A missing subrole is normal and not suspicious."""
    if el is None:
        return True
    role = _attr_or_unknown(el, "AXRole")
    if role is _UNKNOWN or role is None or not str(role):
        return True
    subrole = _attr_or_unknown(el, "AXSubrole")
    if subrole is _UNKNOWN:
        return True
    try:
        return SECURE in (str(role), str(subrole or ""))
    except Exception:  # noqa: BLE001
        return True


def _before_cursor(el) -> str:
    rng = _range(_attr(el, "AXSelectedTextRange"))
    n = _attr(el, "AXNumberOfCharacters")
    try:
        n = int(n) if n is not None else None
    except (TypeError, ValueError):
        n = None
    if rng is not None and n is not None and n > MAX_VALUE_CHARS:
        loc = rng[0]
        start = max(0, loc - MAX_BEFORE)
        try:
            AS = _ax()
            param = AS.AXValueCreate(AS.kAXValueCFRangeType, (start, loc - start))
        except Exception:  # noqa: BLE001
            return ""
        return _clean(_param_attr(el, "AXStringForRange", param), MAX_BEFORE, keep_tail=True)
    value = _attr(el, "AXValue")
    if not isinstance(value, str) or not value:
        return ""
    loc = rng[0] if rng is not None else len(value)
    loc = max(0, min(loc, len(value)))
    return _clean(value[max(0, loc - MAX_BEFORE * 2):loc], MAX_BEFORE, keep_tail=True)


# --- app-specific title parsing -------------------------------------------------
def title_hint(bundle_id: str, title: str) -> str:
    """Cheap structured reading of well-known window titles."""
    if not title:
        return ""
    if bundle_id in EDITORS:
        parts = [p.strip(" ●•*") for p in _TITLE_SPLIT_RE.split(title) if p.strip(" ●•*")]
        parts = [p for p in parts if not p.lower().startswith(("visual studio code", "cursor", "windsurf"))]
        if len(parts) >= 2:
            return f"editor file {parts[0]!r}, project {parts[1]!r}"
        if parts:
            return f"editor file or project {parts[0]!r}"
        return ""
    if bundle_id in TERMINALS:
        m = _PATH_RE.search(title)
        if m and len(m.group(1)) > 1:
            path = m.group(1).rstrip("/")
            return f"terminal directory {path!r} ({path.rsplit('/', 1)[-1]!r})"
        first = _TITLE_SPLIT_RE.split(title)[0].strip()
        if first and not first.startswith("-"):
            return f"terminal directory or job {first!r}"
    return ""


# --- collection -----------------------------------------------------------------
def _fill(out: ScreenContext, bundle_id: str) -> None:
    AS = _ax()
    system = AS.AXUIElementCreateSystemWide()
    try:
        AS.AXUIElementSetMessagingTimeout(system, AX_MESSAGE_TIMEOUT_S)
    except Exception:  # noqa: BLE001
        pass
    focused = _attr(system, "AXFocusedUIElement")
    window = _attr(focused, "AXWindow") if focused is not None else None
    if window is None:
        window = _attr(_attr(system, "AXFocusedApplication"), "AXFocusedWindow")
    out.title = _clean(_attr(window, "AXTitle"), MAX_TITLE)
    out.hint = title_hint(bundle_id, out.title)
    if focused is None or is_secure(focused):
        return
    out.selected = _clean(_attr(focused, "AXSelectedText"), MAX_SELECTED)
    out.before_cursor = _before_cursor(focused)


def collect(bundle_id: str = "", tab_title: str = "", enabled: bool | None = None,
            timeout_s: float = TIMEOUT_S) -> ScreenContext | None:
    """ScreenContext for the frontmost app, or None when screen context is off.
    Returns within ~timeout_s; whatever was read by then is kept."""
    if enabled is None:
        try:
            from lippy import settings
            enabled = bool(settings.get("screen_context", True))
        except Exception:  # noqa: BLE001
            enabled = True
    if not enabled:
        return None
    out = ScreenContext(tab_title=_clean(tab_title, MAX_TAB_TITLE))
    if bundle_id in PASSWORD_MANAGERS:
        return ScreenContext()
    if not _busy.acquire(blocking=False):   # a previous read is still stuck in a hung app
        return out
    partial = ScreenContext(tab_title=out.tab_title)

    def work():
        try:
            _fill(partial, bundle_id)
        except Exception:  # noqa: BLE001
            pass
        finally:
            _busy.release()

    t0 = time.monotonic()
    try:
        fut = _pool.submit(work)
    except Exception:  # noqa: BLE001
        _busy.release()
        return out
    try:
        fut.result(timeout=max(0.0, timeout_s - (time.monotonic() - t0)))
    except FutureTimeout:
        pass
    except Exception:  # noqa: BLE001
        pass
    # copy: the worker may still be writing into `partial` after a timeout
    return ScreenContext(title=partial.title, selected=partial.selected,
                         before_cursor=partial.before_cursor, tab_title=partial.tab_title,
                         hint=partial.hint)
