"""Persistent user settings: settings.json in the user data dir (config.USER_DATA_DIR).

One small JSON object, written atomically. Every UI (onboarding, settings window, menu bar)
reads and writes through this module; nothing else should touch the file.

    from lippy import settings
    settings.get("hotkey")              # -> "alt_r" (DEFAULTS when unset)
    settings.set("hotkey", "cmd_r")     # persists, then notifies subscribers
    settings.update(org="tanda", camera_index=1)
    settings.subscribe(fn)              # fn(changed: dict) after each set/update

Precedence: an explicit LIPPY_* environment variable or command-line flag (developer use)
wins over settings.json, which wins over DEFAULTS. That is applied by config.apply_settings(),
not here, so this module stays a dumb, testable store.

Never raises on a missing or corrupt file: it falls back to DEFAULTS and logs.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

from lippy import config

DEFAULTS: dict[str, Any] = {
    # setup
    "onboarding_done": False,          # onboarding window finished at least once
    "model_notice_accepted": False,    # saw the non-commercial model-weights notice
    "onboarding_step": "",             # step to reopen at (e.g. after "Restart Lippy"); "" = start
    "practice_done": False,            # setup "Try it": one dictation read right (Home checklist)
    "writing_profile": "both",         # setup "Tune": "code" | "general" | "both" (tune-up sentences)
    "tune_skipped": False,             # setup "Tune" skipped (Done / Home keep recommending it)
    # input
    "hotkey": "alt_r",                 # preset: alt_r, cmd_r, ctrl_r, shift_r, f13..f19
    "hotkey_trigger": {},              # custom trigger (lippy/hotkey.py Trigger), e.g. {"type": "combo",
                                       # "keycode": 49, "mods": 786432}; {} = use the "hotkey" preset
    "hotkey_triggers": [],             # several shortcuts, each a trigger + "enabled" + "id" (lippy/
                                       # hotkey.py Shortcut); [] = just "hotkey_trigger" / "hotkey".
                                       # The UI also mirrors the first enabled one into those two.
    "hotkey_mode": "hold",             # "hold" (hold to mouth) | "toggle" (tap to start/stop)
    "camera_unique_id": "",            # AVCaptureDevice.uniqueID; "" = system default camera
    "camera_resolution": "auto",       # "auto" (best of 1280x720 / 640x480) | "640x480" | "1280x720"
    # output
    "auto_paste": True,                # paste sure results without the preview
    "preview_timeout_s": 10.0,
    "cleanup_level": "light",          # "light" | "full"
    "claude_model": "claude-opus-5-5",
    "claude_fast": True,               # Opus fast mode
    "smart_routing": False,
    "cleanup_engine": "auto",          # "auto" (Claude with a key, else the offline model) | "claude" |
                                       # "local" (lippy/local_llm.py: no key, nothing leaves the Mac)
    "local_model": "standard",         # offline model (lippy/local_llm.py MODELS)            # easy utterances (top guesses agree) -> Sonnet instead of Opus
    "app_styles": {},                  # bundle id -> style, merged over config.APP_STYLES
    # context / accuracy
    "org": "",                         # "" = generic (data/org.yaml); "tanda" = data/orgs/tanda.yaml
    "screen_context": True,            # send window title / nearby text to Claude (never secure fields)
    "consent_training_data": False,    # user agreed clips may be kept for improving Lippy
    # "Help improve Lippy" recorder (lippy/recorder.py, lippy/contrib.py). Off: its consent text
    # (docs/CONSENT.md) is a draft, so sending clips to the maintainer is hidden unless this (or
    # LIPPY_CONTRIB=1) turns it on. The personal tune-up's recorder works either way (local only).
    "contrib_enabled": False,
    "contrib_speaker_id": "",          # random spk-xxxxxxxx, set when the user consents; "" = none
    "contrib_sentences": 20,           # sentences per recording round (x 3 conditions)
    # lip-reading model (lippy/vsr.py make_reader; applied at the next model load / app start)
    "vsr_backend": "auto_avsr",        # "auto_avsr" | "usr2" (USR 2.0, needs tools/get_usr.sh)
    "usr2_size": "huge",               # "baseplus" | "large" | "huge" (only Huge beat Auto-AVSR)
    "adapter_enabled": False,          # personal tune-up (lippy/adapter.py); only set by a winning tune
    "learn_from_use": True,            # keep pasted dictations' mouth crops (this Mac only) and re-tune
                                       # in the background (lippy/learn.py; disclosure_text())
    # look (lippy/appearance.py)
    "appearance": "system",            # "system" | "light" | "dark"
    "pill_glow": True,                 # glow around the pill's edge while listening / working
    # "auto" (chromatic in light mode, metallic in dark) | "chromatic" (rainbow-chrome ring) |
    # "metallic" (silver / graphite rim with a sweeping glint) | "soft" (blue-violet halo).
    # A value saved by an older version stays as it was (lippy.appearance.resolve_glow_style).
    "pill_glow_style": "auto",
    # nod to paste: "high" (small nod) | "normal" | "low" (deliberate nod) | "off" (lippy/wake.py)
    "nod_sensitivity": "normal",
    # extras
    "wake_enabled": False,             # "Hey Lippy" (beta)
    "stage_enabled": False,
    "launch_at_login": False,
    "show_in_dock": True,              # Dock icon always (False: menu bar only, Dock while a window is open)
    "verbose_log": False,
    "enabled": True,                   # menu "Lippy On" (False = paused)
}

_lock = threading.RLock()
_cache: dict[str, Any] | None = None
_cache_path: Path | None = None
_subscribers: list[Callable[[dict], None]] = []


def path() -> Path:
    return Path(config.USER_DATA_DIR) / "settings.json"


def _load() -> dict[str, Any]:
    global _cache, _cache_path
    p = path()
    if _cache is not None and _cache_path == p:
        return _cache
    data: dict[str, Any] = {}
    try:
        if p.exists():
            raw = json.loads(p.read_text())
            if isinstance(raw, dict):
                data = raw
    except Exception as e:  # noqa: BLE001  (corrupt file: keep defaults, don't crash)
        print(f"[settings] ignoring unreadable {p}: {e!r}", file=sys.stderr)
    _cache, _cache_path = data, p
    return data


def _save(data: dict[str, Any]) -> None:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".settings.", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        os.replace(tmp, p)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def get(key: str, default: Any = None) -> Any:
    with _lock:
        data = _load()
        if key in data:
            return data[key]
    if key in DEFAULTS:
        return DEFAULTS[key]
    return default


def all() -> dict[str, Any]:  # noqa: A001  (module-level API name)
    with _lock:
        return {**DEFAULTS, **_load()}


def is_set(key: str) -> bool:
    """True if the user (not DEFAULTS) has a value for key."""
    with _lock:
        return key in _load()


def update(**changes: Any) -> None:
    if not changes:
        return
    with _lock:
        data = dict(_load())
        data.update(changes)
        _save(data)
        global _cache
        _cache = data
        subs = list(_subscribers)
    for fn in subs:
        try:
            fn(dict(changes))
        except Exception as e:  # noqa: BLE001
            print(f"[settings] subscriber failed: {e!r}", file=sys.stderr)


def set(key: str, value: Any) -> None:  # noqa: A001
    update(**{key: value})


def reset(*keys: str) -> None:
    """Forget the given keys (back to DEFAULTS); no keys = forget everything."""
    with _lock:
        data = {} if not keys else {k: v for k, v in _load().items() if k not in keys}
        _save(data)
        global _cache
        _cache = data
        subs = list(_subscribers)
    changed = {k: DEFAULTS.get(k) for k in (keys or DEFAULTS.keys())}
    for fn in subs:
        try:
            fn(changed)
        except Exception as e:  # noqa: BLE001
            print(f"[settings] subscriber failed: {e!r}", file=sys.stderr)


def subscribe(fn: Callable[[dict], None]) -> Callable[[], None]:
    """Call fn(changed) after every change. Returns an unsubscribe function."""
    with _lock:
        _subscribers.append(fn)

    def _unsub() -> None:
        with _lock:
            if fn in _subscribers:
                _subscribers.remove(fn)
    return _unsub


def _reset_for_tests() -> None:
    global _cache, _cache_path
    with _lock:
        _cache, _cache_path = None, None
        _subscribers.clear()
