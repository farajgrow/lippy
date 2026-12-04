"""Errors a user can act on: raw notes / exceptions -> a friendly title, a detail and one action.

    from lippy import messages
    m = messages.for_kind("no_face")                  # a known situation
    m = messages.from_note(res.notes)                 # a cleanup.py / fusion note ("API error 401: ...")
    m = messages.from_exception(e)                    # an exception (anthropic SDK, OSError, ...)
    m.title, m.detail, m.action_label, m.action

`action` is a plain string id, resolved by the app (SilentApp.run_action), so this module stays
pure and testable:
    "key"                  onboarding, Claude-key step (add / replace the key)
    "permissions"          onboarding, permissions step
    "camera_check"         onboarding, camera-check step
    "setup"                onboarding, from the first unfinished step
    "settings:<kind>"      System Settings privacy pane (camera / accessibility / input_monitoring)
    "url:<https://...>"    open a web page
    "diagnostics"          Help > Copy Diagnostics
    "model_fix"            model download failed: ask how to get the model (the three below)
    "model_manual"         open the model's download link in the browser
    "model_locate"         choose a downloaded model file (verified, then put in place)
    "model_retry"          try the model download again
    "cleanup_choice"       choose Claude (add a key) or the offline model (download / switch)
    None                   no button

Never raises: anything unrecognised becomes a generic "Something went wrong" with a short,
secret-free detail.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Optional

CONSOLE_KEYS_URL = "https://console.anthropic.com/settings/keys"
CONSOLE_BILLING_URL = "https://console.anthropic.com/settings/billing"
STATUS_URL = "https://status.anthropic.com"


@dataclass(frozen=True)
class Message:
    kind: str
    title: str
    detail: str = ""
    action_label: Optional[str] = None
    action: Optional[str] = None

    def as_dict(self) -> dict:
        return {"kind": self.kind, "title": self.title, "detail": self.detail,
                "action_label": self.action_label, "action": self.action}


_M = Message
CATALOG: dict[str, Message] = {
    # Claude / network
    "no_key": _M("no_key", "Add a Claude key or use the free offline model",
                 "Lippy needs Claude (your own API key) or its offline model to turn lip readings "
                 "into text.", "Choose…", "cleanup_choice"),
    "local_missing": _M("local_missing", "Download the offline model",
                        "Lippy is set to the offline model, but it isn't downloaded yet.",
                        "Choose…", "cleanup_choice"),
    "local_downloading": _M("local_downloading", "The offline model is still downloading",
                            "You can dictate as soon as it finishes."),
    "local_error": _M("local_error", "The offline model couldn't finish that",
                      "Try again. If it keeps happening, send us diagnostics.",
                      "Copy diagnostics", "diagnostics"),
    "invalid_key": _M("invalid_key", "Your Claude key didn't work",
                      "It may have been revoked or mistyped. Paste a fresh key from the Anthropic console.",
                      "Update key", "key"),
    "no_credit": _M("no_credit", "Your Claude account is out of credit",
                    "Add credit in the Anthropic console, then try again.",
                    "Open billing", "url:" + CONSOLE_BILLING_URL),
    "rate_limit": _M("rate_limit", "Claude is rate-limiting you",
                     "Too many requests for your key right now. Wait a few seconds and try again."),
    "overloaded": _M("overloaded", "Claude is busy right now",
                     "Anthropic's servers are overloaded. Try again in a moment.",
                     "Check status", "url:" + STATUS_URL),
    "network": _M("network", "Can't reach Claude",
                  "Check your internet connection (or VPN / proxy) and try again."),
    "claude_error": _M("claude_error", "Claude couldn't finish that",
                       "Something went wrong on Claude's side. Try again.", "Copy diagnostics", "diagnostics"),
    "refused": _M("refused", "Claude declined that one", "Try rephrasing what you mouthed."),
    # camera / face
    "camera_denied": _M("camera_denied", "Lippy can't use the camera",
                        "Allow Lippy in System Settings → Privacy & Security → Camera.",
                        "Open Settings", "settings:camera"),
    "camera_waiting": _M("camera_waiting", "Allow camera access",
                         "Lippy reads your lips through the camera. Video never leaves your Mac.",
                         "Set up", "permissions"),
    "camera_missing": _M("camera_missing", "No camera found",
                         "Connect a camera, or open your MacBook's lid.", "Camera check", "camera_check"),
    "camera_stalled": _M("camera_stalled", "The camera stopped sending video",
                         "Another app may be using it. Close that app, or pick another camera.",
                         "Camera check", "camera_check"),
    "no_face": _M("no_face", "Couldn't see your mouth",
                  "Face the camera with your mouth in view, in good light, and try again.",
                  "Camera check", "camera_check"),
    "no_motion": _M("no_motion", "Didn't see your lips move",
                    "Exaggerate a little, like someone's lip-reading you through a window."),
    "not_understood": _M("not_understood", "Didn't catch that",
                         "Try again, a bit slower and more exaggerated."),
    "lip_read_failed": _M("lip_read_failed", "Lip reading failed",
                          "That clip couldn't be read. Try again.", "Copy diagnostics", "diagnostics"),
    # model
    "model_downloading": _M("model_downloading", "The lip-reading model is still downloading",
                            "You can dictate as soon as it finishes."),
    "setup_needed": _M("setup_needed", "Finish setting up Lippy",
                       "The lip-reading model downloads once you accept its notice.", "Set up", "setup"),
    "model_loading": _M("model_loading", "The lip-reading model is still loading",
                        "This takes a few seconds after launch."),
    "model_download_failed": _M("model_download_failed", "Couldn't download the lip-reading model",
                                "Try again, or download it in your browser and show Lippy where "
                                "the file is.", "Options…", "model_fix"),
    "model_quota": _M("model_quota", "Google Drive is limiting the model download",
                      "Download it in your browser instead and show Lippy where the file is, "
                      "or try again later.", "Options…", "model_fix"),
    "model_checksum": _M("model_checksum", "The downloaded model was damaged",
                         "Lippy deleted it. Try again, or download it in your browser and show "
                         "Lippy where the file is.", "Options…", "model_fix"),
    "model_failed": _M("model_failed", "The lip-reading model didn't load",
                       "Quit and reopen Lippy. If it keeps happening, send us diagnostics.",
                       "Copy diagnostics", "diagnostics"),
    # output
    "no_accessibility": _M("no_accessibility", "Copied: press ⌘V to paste",
                           "To paste for you, Lippy needs Accessibility permission.",
                           "Grant", "settings:accessibility"),
    "paste_failed": _M("paste_failed", "Couldn't paste", "The text is on your clipboard: press ⌘V."),
    # fallback
    "internal": _M("internal", "Something went wrong",
                   "Lippy hit an unexpected error. It has been logged.", "Copy diagnostics", "diagnostics"),
}


def for_kind(kind: str, **fmt) -> Message:
    """The catalogue entry for `kind` ("internal" if unknown). Keyword args customise it:
    percent=43 (model_downloading), detail="..." / title="..." override."""
    m = CATALOG.get(kind) or CATALOG["internal"]
    if kind == "local_downloading" and fmt.get("percent") is not None:
        m = replace(m, title=f"Downloading the offline model… {int(fmt['percent'])}%")
    if kind == "model_downloading" and fmt.get("percent") is not None:
        m = replace(m, title=f"Downloading the lip-reading model… {int(fmt['percent'])}%",
                    detail="You can dictate as soon as it finishes.")
    if fmt.get("title"):
        m = replace(m, title=str(fmt["title"]))
    if fmt.get("detail"):
        m = replace(m, detail=str(fmt["detail"]))
    return m


# --------------------------------------------------------------------------- classification
_KEY_RE = re.compile(r"sk-ant-[A-Za-z0-9_\-]+")
_STATUS_RE = re.compile(r"\b(?:API error|Error code:?)\s*(\d{3})\b")


def scrub(text: str, limit: int = 160) -> str:
    """Short, single-line, key-free version of a raw error for a 'detail' line or a log."""
    t = _KEY_RE.sub("sk-ant-…", " ".join(str(text or "").split()))
    t = re.sub(r",?\s*'request_id':\s*'[^']*'", "", t)
    return t if len(t) <= limit else t[: limit - 1] + "…"


def _kind_from_status(status: int, text: str) -> Optional[str]:
    low = text.lower()
    if status == 401 or "authentication_error" in low or "invalid x-api-key" in low:
        return "invalid_key"
    if status == 403 and "permission" in low:
        return "invalid_key"
    if status == 400 and ("credit balance" in low or "billing" in low):
        return "no_credit"
    if status == 429 or "rate_limit" in low:
        return "rate_limit"
    if status in (529, 503) or "overloaded" in low:
        return "overloaded"
    if status >= 500:
        return "overloaded"
    return None


def classify(text: str) -> Optional[str]:
    """Kind for a raw note / error string, or None if it isn't one we recognise."""
    low = (text or "").lower()
    if not low.strip():
        return None
    if ("could not resolve authentication method" in low or "api_key client option must be set" in low
            or "anthropic_api_key" in low and "not set" in low or low.startswith("no api key")):
        return "no_key"
    m = _STATUS_RE.search(text)
    if m:
        k = _kind_from_status(int(m.group(1)), text)
        if k:
            return k
    if "authentication_error" in low or "invalid x-api-key" in low or "authenticationerror" in low:
        return "invalid_key"
    if "credit balance" in low:
        return "no_credit"
    if "ratelimit" in low or "rate_limit" in low or "rate limit" in low:
        return "rate_limit"
    if "overloaded" in low:
        return "overloaded"
    if any(s in low for s in ("apiconnectionerror", "apitimeouterror", "connection error",
                              "timed out", "name or service not known", "nodename nor servname",
                              "network is unreachable", "connecterror", "connection refused",
                              "urlerror")):
        return "network"
    if low.startswith("local model") and "not downloaded" in low:
        return "local_missing"
    if low.startswith("local model"):
        return "local_error"
    if low.startswith("refused"):
        return "refused"
    if "lip-reading model failed to load" in low:
        return "model_failed"
    if low.startswith("lip-reading failed"):
        return "lip_read_failed"
    if "permission" in low and "camera" in low or "not authorized" in low and "camera" in low:
        return "camera_denied"
    if "cannot open camera" in low or "camera unavailable" in low:
        return "camera_missing"
    if "not delivering frames" in low or "stopped delivering frames" in low:
        return "camera_stalled"
    if "accessibility" in low:
        return "no_accessibility"
    if low.startswith("paste failed"):
        return "paste_failed"
    if low.startswith(("api error", "could not parse structured output", "response truncated")):
        return "claude_error"
    return None


def from_note(note: str) -> Message:
    """A cleanup / fusion `notes` string (or any raw error text) -> Message."""
    note = str(note or "")
    if note.startswith("account: "):           # backend mode: already user-facing
        return Message("account", note[len("account: "):].strip() or "Account problem")
    kind = classify(note)
    if kind:
        return for_kind(kind)
    return for_kind("internal", detail=scrub(note) or CATALOG["internal"].detail)


def from_exception(e: BaseException) -> Message:
    """An exception (anthropic SDK, OS, ...) -> Message, using status codes when present.
    The SDK's error body is checked too, so "Your credit balance is too low…" (a 400) or a 402
    maps to no_credit even when str(e) is terse."""
    status = getattr(e, "status_code", None)
    text = f"{type(e).__name__}: {e}"
    body = getattr(e, "body", None)
    if body and str(body) not in text:
        text += f" {body}"
    if isinstance(status, int):
        if status == 402:
            return for_kind("no_credit")
        k = _kind_from_status(status, text)
        if k:
            return for_kind(k)
    return from_note(text)


def is_actionable(m: Message) -> bool:
    return bool(m.action and m.action_label)
