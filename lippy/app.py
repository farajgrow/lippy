"""Lippy: the live app.

Camera (always on) -> FaceEvents ("Hey Lippy" / end / nod / shake) and Right Option hotkey
-> LipReader -> fusion.decide (snap / AirPods / Claude) -> Pill preview -> paste.

Run:  .venv/bin/python -m lippy.app            (see --help)
"""
from __future__ import annotations

import argparse
import collections
import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from lippy import bus, config
from lippy.longform import lip_motion  # noqa: F401  (lives in longform now; importable from here too)
from lippy.settings import get as settings_get
from lippy.types import AppState, CleanResult, CleanupLevel, Frame, Utterance

MIN_UTTERANCE_S = 0.6        # ignore triggers shorter than this
ERROR_HOLD_S = 5.0           # how long an error message stays up (long enough to read + click its button)
SENT_HOLD_S = 1.0
WAKE_TRIM_S = 0.25          # skip this much right after a wake
MIN_LIP_MOTION = 0.015      # std of (inner-lip gap / eye distance); still mouth is ~0.005. Tune live.
PREROLL_S = 0.6             # frames kept from before a key hold fires (hold start lags the press)
CAMERA_STALE_S = 3.0        # no frame for this long = camera problem
CAMERA_WARMUP_S = 20.0      # grace period for the first frame (permission prompt, mediapipe import)
FACE_LOST_S = 0.5           # while reading lips: no face this long -> amber icon "can't see your mouth"
CAMERA_RETRY_S = 5.0        # camera failed but permission is granted now: retry this often
MODEL_DOWNLOAD_ATTEMPTS = 3 # then stop and offer: try again / download in the browser / locate the file
MODEL_RETRY_WAIT_S = 30.0   # first wait between model download attempts (doubles)


REVIEW_STATES = (AppState.PREVIEW, AppState.CONFIRM)


def _options_for(res: CleanResult, hyps: list) -> list[str]:
    """What to offer: Claude's text first, then its alternatives. If Claude gave up, hand the
    lip reading itself back to the user ("Did you mean...?") rather than nothing."""
    opts = [t for t in [res.text, *res.alternatives] if t and t.strip()]
    if not opts and hyps:
        from lippy.cleanup import _tidy
        opts = [_tidy(h.text) for h in hyps[:3] if h.text.strip()]
    seen, out = set(), []
    for t in opts:
        k = t.strip().lower()
        if k not in seen:
            seen.add(k)
            out.append(t.strip())
    return out[:2]


def _jev_available() -> bool:
    if not config.JEV_ENABLED:   # optional extra (LIPPY_JEV=1): don't import lippy.judge at all
        return False
    try:
        from lippy import judge
        return judge.available()
    except Exception:  # noqa: BLE001
        return False


def said(text: str) -> str:
    """What the user dictated, for the log: the text itself only with verbose logging on
    (Settings > Advanced), else just its length. The log is on disk and goes into diagnostics."""
    text = text or ""
    return repr(text) if config.VERBOSE_LOG else f"<{len(text)} chars>"


def truncate_note(s: str, n: int = 90) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def listen_note(elapsed: float, limit: float) -> str:
    """What the pill says under the icon while recording: nothing for a normal dictation, then
    'still listening · 0:42' on a long one, and 'stops in 8 s' near the time limit."""
    left = limit - elapsed
    if left <= config.LISTEN_WARN_S:
        return f"stops in {max(0, int(left + 0.999))} s"
    if elapsed < config.LISTEN_NOTE_AFTER_S:
        return ""
    e = int(elapsed)
    return f"still listening · {e // 60}:{e % 60:02d}"


class SilentApp:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.level = CleanupLevel(config.CLEANUP_LEVEL)
        self.lock = threading.RLock()
        self.state = AppState.IDLE
        self.utt: Optional[Utterance] = None
        self.ctx = None
        self.result: Optional[CleanResult] = None
        self.preview_deadline = 0.0
        self.reader = None
        self.reader_ready = threading.Event()
        self.reader_error: Optional[str] = None
        self.face_present = False
        self.ctx_future: Optional[Future] = None
        self._ctx_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="frontmost")
        self._preroll: collections.deque[Frame] = collections.deque()
        self._hold_gen = 0          # bumps on every SENT/ERROR so stale back-to-idle timers no-op
        self._cam_problem: Optional[str] = None
        self._started_at = time.monotonic()
        self.has_ax = True
        self.enabled = config.LIPPY_ON   # menu bar "Lippy On"; when off, frames are ignored
        # "Hey Lippy" is beta: off unless turned on in Settings > Advanced (or LIPPY_WAKE=1)
        self.wake_on = config.WAKE_ENABLED and not getattr(args, "no_wake", False)
        self.auto_paste_on = config.AUTO_PASTE   # paste sure results (Jev / AirPods / snap) without preview
        self.hotkey = None
        self.events = None
        self.airpods = None
        self.camera = None
        # --- onboarding / friendly errors / warm-up (lippy/onboarding.py, lippy/messages.py) ---
        self._cam_msg = None                 # messages.Message for the current camera problem
        self._cam_retry_at = 0.0
        self._camera_started = False
        self._last_face_t = 0.0              # monotonic time of the last frame with a face
        self._face_lost_shown = False
        self.model_progress: Optional[float] = None   # 0..1 while the model downloads
        self.model_notice = threading.Event()         # set once the model notice is accepted
        self.model_failure = None            # messages.Message once the model download gave up
        self.model_retry = threading.Event()  # model_recovery: try again / a located file is in place
        # onboarding "Try it": fn(event, text, message) on the main thread; the result is previewed
        # in the pill as usual, but a nod / tap / edit hands it to the setup window instead of pasting.
        self.practice_sink = None
        # onboarding "Tune": fn(event) for the hotkey / mini pill ("start" / "stop" / "tap" /
        # "cancel"), which record a tune-up clip instead of dictating while it is set.
        self.capture_sink = None
        self.warmup_timing: Optional[dict] = None
        self._reader_lock = threading.Lock()  # one lip-reading pass at a time (warm-up vs first clip)

        self.options: list[str] = []   # what the pill offers (option 0 = best)
        self.shown_text = ""             # option 0, the text the user corrects from
        self.last_hyps: list = []
        self.last_duration: Optional[float] = None   # mouthing time of the latest clip (history)
        self._listen_note = ""          # what the pill shows under the icon on a long dictation
        self.last_chunks: int = 0       # long dictation: how many chunks the latest clip was read in

        from lippy.pill import Pill
        self.pill = Pill()
        from lippy import settings as _settings
        self._unsub_settings = _settings.subscribe(self._on_settings_changed)
        from lippy import wake as _wake
        _wake.set_nod_sensitivity(_settings.get("nod_sensitivity"))
        if hasattr(self.pill, "set_mini_handlers"):
            from lippy import history
            self.pill.set_mini_handlers(on_click=self.toggle_handsfree,
                                        get_history=lambda: history.recent(20),
                                        on_history_pick=self._copy_from_history)
        self._mini("loading")
        if hasattr(self.pill, "set_handlers"):
            self.pill.set_handlers(on_pick=self._on_pick, on_edit_submit=self._on_edit_submit,
                                   on_cancel=self._on_pill_cancel)

    # ------------------------------------------------------------- UI + bus
    # ------------------------------------------------ mini pill / hands-free
    def _mini(self, status: str) -> None:
        if hasattr(self.pill, "set_mini_status"):
            self.pill.set_mini_status(status)

    def pill_handsfree(self, on: bool) -> None:
        if hasattr(self.pill, "set_handsfree"):
            self.pill.set_handsfree(on, self._stop_handsfree if on else None)

    def toggle_handsfree(self) -> None:
        """Mini pill clicked: start a hands-free dictation, or stop the one that is running."""
        if getattr(self, "capture_sink", None) is not None and self._to_capture("tap"):
            return
        with self.lock:
            st, utt = self.state, self.utt
        if st == AppState.LISTENING:
            self._stop_handsfree()
            return
        if st in (AppState.IDLE, AppState.ERROR) and not self._editing():
            self._begin("click")
            with self.lock:
                started = self.state == AppState.LISTENING and self.utt and self.utt.trigger == "click"
            if started:
                self.pill_handsfree(True)

    def _stop_handsfree(self) -> None:
        with self.lock:
            if self.state == AppState.LISTENING and self.utt and self.utt.trigger in ("click", "toggle"):
                self._log("ended: clicked to stop" if self.utt.trigger == "click"
                          else "ended: hotkey tapped")
                self._finish_locked()

    def _remember(self, text: str, status: str, edited: bool = False) -> None:
        from lippy import history
        app = self.ctx.app_name if self.ctx else ""
        res = getattr(self, "result", None)
        raw = ""
        if res is not None:
            from lippy import snippets
            pid = getattr(res, "matched_phrase", "") or ""
            raw = (snippets.trigger_for(pid) or "") if snippets.is_snippet(pid) else (getattr(res, "raw_best", "") or "")
        item = history.add(text, status, app=app, raw=raw, duration_s=self.last_duration, edited=edited)
        bus.publish("history", text=text, status=status, app=app, item=item)
        bus.publish("stats")
        return item

    def _copy_from_history(self, text: str) -> None:
        from lippy.output import set_text
        set_text(text)
        self._log(f"copied from history: {said(text)}")

    def _editing(self) -> bool:
        try:
            return bool(self.pill.is_editing())
        except Exception:  # noqa: BLE001
            return False

    def _ui(self, state: AppState, text: str = "", raw: str = "") -> None:
        self.pill.set_state(state, text, raw)
        bus.publish("state", state=state.value, text=text, raw=raw)

    def settings(self) -> dict:
        return {"enabled": self.enabled, "wake": self.wake_on,
                "wake_available": bool(self.events and self.events.has_templates),
                "level": self.level.value, "auto_paste": self.auto_paste_on,
                "jev": _jev_available(), "stage": getattr(self, "stage", None) is not None,
                "hotkey": config.HOTKEY, "hotkey_mode": config.HOTKEY_MODE}

    def _publish_settings(self) -> None:
        bus.publish("settings", **self.settings())

    # The set_* methods persist to settings.json (lippy/settings.py); _on_settings_changed then
    # applies the change live. Writes from elsewhere (Settings window, onboarding) take the same path.
    def _persist(self, apply, **changes) -> None:
        from lippy import settings
        try:
            settings.update(**changes)
        except Exception as e:  # noqa: BLE001  (read-only disk etc.: still apply for this run)
            self._log(f"could not save settings {sorted(changes)}: {e!r}")
            apply()

    def set_enabled(self, on: bool) -> None:
        """Pause / resume Lippy (paused: the camera closes, unless the recorder / stage view uses it)."""
        self._persist(lambda: self._apply_enabled(on), enabled=bool(on))

    def set_wake(self, on: bool) -> None:
        """Turn the 'Hey Lippy' wake phrase (beta) on/off (nod/shake and endpointing keep working)."""
        self._persist(lambda: self._apply_wake(on), wake_enabled=bool(on))

    def set_auto_paste(self, on: bool) -> None:
        self._persist(lambda: self._apply_auto_paste(on), auto_paste=bool(on))

    def set_level(self, level: str) -> None:
        CleanupLevel(level)   # validate
        self._persist(lambda: self._apply_level(level), cleanup_level=level)

    def set_stage(self, on: bool) -> None:
        """Start / stop the stage view (demo screen, 127.0.0.1 only). Off unless asked for."""
        self._persist(lambda: self._apply_stage(on), stage_enabled=bool(on))

    def _apply_enabled(self, on: bool) -> None:
        on = bool(on)
        with self.lock:
            self.enabled = on
            if not on:
                self.utt = None
                self.result = None
                self.state = AppState.IDLE
                if self.events:
                    self.events.set_mode("off")
        if self.camera is not None:
            if on:
                self._started_at = time.monotonic()   # fresh first-frame grace after reopening
            self.camera.set_paused(not on)
        if getattr(self, "hotkey", None) is not None and hasattr(self.hotkey, "set_paused"):
            self.hotkey.set_paused(not on)       # off: a recorded key / button does its usual job
        self.pill.set_watching(on and self._cam_problem is None)
        if self.reader_ready.is_set():
            self._mini("ready" if on and self._cam_problem is None else "paused")
        if on:
            self._to_idle()
        else:
            self._ui(AppState.IDLE)
        self._log(f"Lippy {'on' if on else 'paused'}")
        self._publish_settings()

    def _apply_wake(self, on: bool) -> None:
        self.wake_on = bool(on)
        if on and self.events is None and self.camera is not None:
            from lippy.wake import FaceEvents
            self.events = FaceEvents()
            self.events.set_mode("idle")
        self._log(f"'Hey Lippy' {'on' if on else 'off'}")
        self._publish_settings()

    def _apply_auto_paste(self, on: bool) -> None:
        self.auto_paste_on = bool(on)
        self._log(f"auto-paste when sure: {'on' if on else 'off'}")
        self._publish_settings()

    def _apply_level(self, level: str) -> None:
        self.level = CleanupLevel(level)
        self._log(f"cleanup level: {self.level.value}")
        self._publish_settings()

    def _apply_stage(self, on: bool) -> None:
        if on and getattr(self, "stage", None) is None:
            try:
                from lippy.stage import StageServer
                st = StageServer(self, port=getattr(self.args, "stage_port", 8765))
                st.start()
                self.stage = st
                self._log(f"stage view: {st.url}")
            except Exception as e:  # noqa: BLE001
                self._log(f"stage view failed to start: {e!r}")
        elif not on and getattr(self, "stage", None) is not None:
            st, self.stage = self.stage, None
            try:
                st.stop()
            except Exception as e:  # noqa: BLE001
                self._log(f"stage view failed to stop: {e!r}")
            self._log("stage view off")
        self._publish_settings()

    def _on_settings_changed(self, changed: dict) -> None:
        """settings.json changed (menu, Settings window, onboarding): apply what can be live."""
        config.apply_settings()
        apply_args(self.args)          # command-line flags still win over settings.json
        # On/off switches: the user's latest choice wins for this run, even over a flag / env var.
        if "enabled" in changed:
            self._apply_enabled(bool(changed["enabled"]))
        if "wake_enabled" in changed:
            self._apply_wake(bool(changed["wake_enabled"]))
        if "auto_paste" in changed:
            self._apply_auto_paste(bool(changed["auto_paste"]))
        if "nod_sensitivity" in changed:
            from lippy import wake as _wake
            self._log(f"nod sensitivity: {_wake.set_nod_sensitivity(changed['nod_sensitivity'])}")
        if "cleanup_level" in changed and changed["cleanup_level"] in ("light", "full"):
            self._apply_level(changed["cleanup_level"])
        if "stage_enabled" in changed:
            self._apply_stage(bool(changed["stage_enabled"]))
        if "pill_glow" in changed and hasattr(self.pill, "set_glow_enabled"):
            self.pill.set_glow_enabled(bool(changed["pill_glow"]))
        if "pill_glow_style" in changed and hasattr(self.pill, "set_glow_style"):
            self.pill.set_glow_style(str(changed["pill_glow_style"]))
        if {"hotkey", "hotkey_mode", "hotkey_trigger", "hotkey_triggers"} & set(changed):
            self.restart_hotkey()
        if {"camera_unique_id", "camera_resolution"} & set(changed):
            self.restart_camera()
        if "org" in changed:
            self._log(f"org profile: {config.ORG or '(generic)'}")
        if {"claude_model", "claude_fast"} & set(changed):
            self._log(f"Claude model: {config.CLAUDE_MODEL}"
                      f"{' (fast)' if config.CLAUDE_SPEED == 'fast' else ''}")
        if {"appearance", "pill_glow", "pill_glow_style"} & set(changed):
            from lippy import appearance
            if "appearance" in changed:
                appearance.apply()
            if {"pill_glow", "pill_glow_style"} & set(changed):
                appearance.apply_pill(self.pill)
        if "launch_at_login" in changed:
            try:
                from lippy import login_item
                login_item.set_enabled(bool(changed["launch_at_login"]))
            except Exception as e:  # noqa: BLE001
                self._log(f"launch at login: {e!r}")

    def restart_hotkey(self) -> None:
        """New hotkey / mode from Settings: the listener follows config.HOTKEY on the next event."""
        hk = getattr(self, "hotkey", None)
        if hk is not None:
            hk.restart()
        from lippy import hotkey as _hk
        self._log(f"hotkey: {_hk.labels_text(max_names=4) if _hk.any_enabled() else 'none (all off)'}"
                  f" ({config.HOTKEY_MODE})")
        self._publish_settings()

    def restart_camera(self) -> None:
        """New camera / resolution from Settings: reopen the camera (off the main thread)."""
        old = self.camera
        if old is None:
            return

        def work():
            from lippy.capture import Camera
            try:
                old.stop()
            except Exception as e:  # noqa: BLE001
                self._log(f"camera stop failed: {e!r}")
            cam = Camera(compute_mouth=True)
            cam.add_listener(self._on_frame, primary=True)
            cam.set_paused(not self.enabled)
            self._started_at = time.monotonic()
            self.camera = cam
            cam.start()
            self._log(f"camera switched to {config.CAMERA_UNIQUE_ID or 'default'} "
                      f"({config.CAMERA_RESOLUTION})")
        threading.Thread(target=work, daemon=True).start()

    def _on_hold_cancel(self) -> None:
        """The hotkey turned into a chord (user typed Option+key): drop the recording quietly."""
        if getattr(self, "capture_sink", None) is not None and self._to_capture("cancel"):
            return
        with self.lock:
            if self.state == AppState.LISTENING and self.utt and self.utt.trigger == "key":
                self.utt = None
                self.state = AppState.IDLE
                self._log("hotkey used for typing: recording dropped")
            else:
                return
        self._to_idle()

    def reload_wake_templates(self) -> None:
        """After calibration: rebuild FaceEvents so new templates take effect."""
        from lippy.wake import FaceEvents
        ev = FaceEvents()
        with self.lock:
            ev.set_mode("idle" if self.state == AppState.IDLE else "off")
            self.events = ev
        self._log(f"wake templates reloaded (available: {ev.has_templates})")
        self._publish_settings()

    # ------------------------------------------------------------------ setup
    def start(self) -> None:
        from lippy.capture import Camera
        from lippy.hotkey import Hotkey
        from lippy.output import ensure_accessibility

        import os
        from lippy import onboarding, permissions
        who = "Lippy" if os.environ.get("LIPPY_APP_BUNDLE") == "1" else "this terminal"

        # Permissions never block the main thread here. When setup is incomplete the onboarding
        # window (shown once the event loop runs) explains each one and asks with a button;
        # otherwise ask without waiting and start the camera when the answer comes in.
        self.onboarding_pending = (not getattr(self.args, "smoke_test", False)
                                   and not getattr(self.args, "no_onboarding", False)
                                   and onboarding.needs_onboarding())
        cam = permissions.camera_status()
        if cam is False:
            self._log(f"Camera permission denied: System Settings > Privacy & Security > Camera > {who}")
        elif cam is None and not self.onboarding_pending:
            self.request_camera_async()
        self.has_ax = ensure_accessibility(prompt=not self.onboarding_pending)
        if not self.has_ax:
            self._log(f"WARNING: no Accessibility permission for {who}. Pasting (Cmd+V) "
                      "and the dictation hotkey will NOT work until it is granted and Lippy "
                      "restarts (Set up Lippy… explains it).")
        if permissions.input_monitoring_status() is not True and not self.onboarding_pending:
            permissions.request_input_monitoring()
        if settings_get("model_notice_accepted") or Path(config.VSR_CKPT).exists() \
                or getattr(self.args, "smoke_test", False) or not self.onboarding_pending:
            self.model_notice.set()

        # FaceEvents always runs: endpointing + nod/shake are needed even when the wake phrase is off.
        from lippy.wake import FaceEvents
        self.events = FaceEvents()
        self.events.set_mode("idle")
        if not self.events.has_templates:
            self._log(f"no wake templates at {config.WAKE_TEMPLATES_FILE}: 'Hey Lippy' disabled, "
                      "use the hotkey (Settings > Advanced > Calibrate)")

        try:
            from lippy.org import load_org
            from lippy.snap import load_phrases
            org = load_org()
            self._log(f"org profile: {org.org_name or '(generic)'} from {org.source or 'built-in default'}"
                      f"{'; ' + '; '.join(org.errors) if org.errors else ''}; {len(load_phrases())} known "
                      f"phrases (demo {'on' if config.DEMO_MODE else 'off'}, "
                      f"AirPods {'on' if config.AIRPODS_ENABLED else 'off'})")
        except Exception as e:  # noqa: BLE001
            self._log(f"org profile failed to load: {e!r}")

        if config.AIRPODS_ENABLED:   # optional (LIPPY_AIRPODS=1 / --airpods): subvox over UDP
            from lippy.airpods import AirpodsListener
            self.airpods = AirpodsListener()

            def on_airpods(ev):
                self._log(f"airpods: {ev.label} d={ev.distance:.2f} m={ev.margin:.2f}")
                bus.publish("airpods", label=ev.label, distance=ev.distance, margin=ev.margin)
            self.airpods.add_listener(on_airpods)
            try:
                self.airpods.start()
            except OSError as e:
                self._log(f"AirPods listener could not bind port {config.AIRPODS_PORT}: {e}")
                self.airpods = None

        self.camera = Camera(compute_mouth=True)
        self.camera.add_listener(self._on_frame, primary=True)
        self.camera.set_paused(not self.enabled)
        if permissions.camera_status() is True or getattr(self.args, "smoke_test", False):
            self._start_camera()

        self.hotkey = None
        if not getattr(self.args, "smoke_test", False):   # a smoke test must not grab Right Option
            self.hotkey = Hotkey(on_hold_start=lambda: self._begin("key"),
                                 on_hold_end=self._end_from_key,
                                 on_tap=self._on_tap, on_hold_cancel=self._on_hold_cancel,
                                 on_press=self._camera_full_rate)
            self.hotkey.start()
            self.hotkey.set_paused(not self.enabled)
        self._started_at = time.monotonic()

        self.pill.set_watching(self.enabled)
        from lippy import appearance
        appearance.apply()                 # Settings > General > Appearance / pill glow
        appearance.apply_pill(self.pill)
        self._mini("loading")
        if Path(config.VSR_CKPT).exists():   # else _load_reader downloads it with a progress bar
            self._ui(AppState.THINKING, "Loading lip-reading model…")
        threading.Thread(target=self._load_reader, daemon=True).start()
        threading.Thread(target=self._ticker, daemon=True).start()

    def _model_progress(self, done: int, total: int, phase: str) -> None:
        frac = done / total if total else 0.0
        self.model_progress = frac if phase != "verify" else 1.0
        if phase == "verify":
            note = f"Checking lip-reading model… {frac:.0%}"
        else:
            note = f"Downloading lip-reading model… {frac:.0%} ({done / 1e6:.0f} of {total / 1e6:.0f} MB)"
        if hasattr(self.pill, "set_mini_progress"):
            self.pill.set_mini_progress(frac, note)
        bus.publish("model", text=note, done=done, total=total, phase=phase)
        pct = int(frac * 100) // 10
        if pct != getattr(self, "_dl_logged", -1):   # log every 10 %
            self._dl_logged = pct
            self._log(note)

    def _ensure_checkpoint(self) -> Path:
        """The checkpoint path, downloading it on first launch (progress in the mini pill + menu).
        Network failures retry (the .part file resumes) MODEL_DOWNLOAD_ATTEMPTS times; a Google
        Drive quota page or a checksum mismatch stops at once. Then the download waits for the
        user (lippy/model_recovery.py: try again, download in the browser, or locate the file)."""
        from lippy import model_download
        ckpt = Path(config.VSR_CKPT)
        if ckpt.exists():
            return ckpt
        if not self.model_notice.is_set():
            # The weights are third-party, non-commercial: download only after the user has seen
            # the notice (onboarding Welcome step sets settings "model_notice_accepted").
            self._log("lip-reading model: waiting for the model notice to be accepted (Set up Lippy…)")
            while not self.model_notice.wait(0.5):
                if settings_get("model_notice_accepted"):
                    self.model_notice.set()
        self._log(f"lip-reading model not found at {ckpt}: downloading {config.VSR_CKPT_SIZE / 1e9:.1f} GB "
                  f"to {config.USER_VSR_CKPT}")
        self.model_progress = 0.0
        self._ui(AppState.IDLE)            # small pill with a progress bar, not the big one
        self._mini("loading")
        wait, attempts = MODEL_RETRY_WAIT_S, 0
        while True:
            try:
                path = model_download.ensure_checkpoint(progress=self._model_progress)
                break
            except Exception as e:  # noqa: BLE001
                attempts += 1
                if not getattr(e, "fatal", False) and attempts < MODEL_DOWNLOAD_ATTEMPTS:
                    note = f"Model download failed, retrying in {wait:.0f} s: {e}"
                    self._log(note)
                    bus.publish("model", text=truncate_note(note))
                    if self.model_retry.wait(wait):
                        self.model_retry.clear()
                    wait = min(wait * 2, 300.0)
                    continue
                self._model_download_gave_up(e)
                self.model_retry.wait()          # model_recovery: retry, or a located file
                self.model_retry.clear()
                self.model_failure = None
                wait, attempts = MODEL_RETRY_WAIT_S, 0
                self.model_progress = 0.0
                self._mini("loading")
                bus.publish("model", text="Downloading lip-reading model…")
        self.model_progress = None
        if hasattr(self.pill, "set_mini_progress"):
            self.pill.set_mini_progress(None)
        bus.publish("model", text="", done=1, total=1, phase="done")
        self._log(f"lip-reading model downloaded: {path}")
        self._ui(AppState.THINKING, "Loading lip-reading model…")
        return path

    def _model_download_gave_up(self, e: BaseException) -> None:
        from lippy import model_download
        kind = ("model_quota" if isinstance(e, model_download.QuotaError) else
                "model_checksum" if isinstance(e, model_download.ChecksumError) else
                "model_download_failed")
        m = self._msg(kind)
        self.model_failure = m
        self.model_progress = None
        if hasattr(self.pill, "set_mini_progress"):
            self.pill.set_mini_progress(None)
        self._mini("error")
        self._log(f"Model download stopped ({kind}): {e}")
        bus.publish("model", text=m.title, phase="error", error_kind=kind)
        with self.lock:
            if self.state == AppState.IDLE:
                self._show_message(m)

    def _load_reader(self) -> None:
        t0 = time.time()
        try:
            ckpt = self._ensure_checkpoint()
            t0 = time.time()
            from lippy.vsr import make_reader
            try:
                self.reader = make_reader(ckpt=ckpt, device=self.args.device, beam_size=self.args.beam,
                                          log=self._log)
            except Exception as e:  # noqa: BLE001
                if self.args.device == "cpu":
                    raise
                self._log(f"lip-reading model failed on {self.args.device} ({e!r}); retrying on cpu")
                self.reader = make_reader(ckpt=ckpt, device="cpu", beam_size=self.args.beam, log=self._log)
        except Exception as e:  # noqa: BLE001
            self.reader_error = f"Lip-reading model failed to load: {e}"
            self._mini("error")
            self._log(self.reader_error)
            bus.publish("model", text="Lip-reading model failed to load", phase="error")
            self._show_message(self._msg("model_failed"))
            return
        self._log(f"lip-reading model ready in {time.time() - t0:.1f}s")
        # Warm up in the background, holding the reader lock: the user can start mouthing right
        # away, and only a clip that finishes before the warm-up waits for it.
        threading.Thread(target=self._warm_up, name="vsr-warmup", daemon=True).start()
        self.reader_ready.set()
        try:   # offline repair step: load it now so the first dictation isn't slow
            from lippy import local_llm
            if local_llm.engine(has_claude=self._has_claude_access()) == "local":
                local_llm.warm()
        except Exception as e:  # noqa: BLE001
            self._log(f"offline model warm-up failed: {e!r}")
        if not getattr(self.args, "smoke_test", False):
            from lippy import learn
            self.autotuner = learn.start_auto(self, log=self._log)   # background re-tuning
        self._mini("ready" if self.enabled and not self._cam_problem else "paused")
        with self.lock:
            if self.state == AppState.IDLE:
                if self._cam_problem and self._cam_msg is not None \
                        and self._cam_msg.kind != "camera_waiting":
                    self._show_message(self._cam_msg)
                else:
                    self._ui(AppState.IDLE)
        from lippy import hotkey as _hk
        key = _hk.label()
        how = f"tap {key}" if config.HOTKEY_MODE == "toggle" else f"hold {key}"
        hint = (f"mouth 'Hey Lippy' or {how}" if self.events and self.events.has_templates
                and self.wake_on else how)
        self._log(f"ready: {hint}, then mouth your prompt")
        self._publish_settings()
        if getattr(self.args, "smoke_test", False):
            import os
            self._log("smoke test: model loaded, exiting")
            threading.Timer(1.0, lambda: os._exit(0)).start()

    # ------------------------------------------------------------ camera path
    def _on_frame(self, frame: Frame) -> None:
        self.face_present = frame.landmarks is not None
        if self.face_present:
            self._last_face_t = frame.t
        if not self.enabled:
            return
        with self.lock:
            self._preroll.append(frame)
            while self._preroll and frame.t - self._preroll[0].t > PREROLL_S:
                self._preroll.popleft()
            if self.state == AppState.LISTENING and self.utt is not None:
                # "wake" fires near the end of "Hey Lippy"; drop its last syllable from the prompt.
                if not (self.utt.trigger == "wake" and frame.t < self.utt.started_at + WAKE_TRIM_S):
                    self.utt.frames.append(frame)
                limit = (config.HANDSFREE_MAX_S if self.utt.trigger in ("click", "toggle")
                         else config.MAX_UTTERANCE_S)
                if frame.t - self.utt.started_at > limit:
                    self._log(f"ended: time limit ({limit:.0f} s)")
                    self._finish_locked()
                    return
                self._set_listen_note(listen_note(frame.t - self.utt.started_at, limit))
        if self.events is None:
            return
        for ev in self.events.feed(frame):
            self._on_face_event(ev)
        if self.state == AppState.LISTENING and hasattr(self.pill, "set_activity"):
            # a soft halo behind the pill's listening icon brightens as the lips move (throttled)
            self.pill.set_activity(self.events.mouth_activity())
        self._update_face_lost(frame.t)

    def _set_listen_note(self, note: str) -> None:
        """Long dictation: 'still listening · 0:42' / 'stops in 8 s' under the pill icon (only
        sent when it changes: about once a second)."""
        if note != self._listen_note:
            self._listen_note = note
            if hasattr(self.pill, "set_listen_note"):
                self.pill.set_listen_note(note)

    def _start_long(self, utt: Utterance) -> None:
        """Follow this recording in the background: past longform.LONG_MIN_S its chunks are lip-read
        while the user is still mouthing (lippy/longform.py). Short clips never use it."""
        from lippy import longform
        reader = self.reader
        if reader is None or not hasattr(reader, "transcribe_mouths"):
            return
        still = getattr(getattr(self.events, "_mouth", None), "still_speed", None)
        utt.long = longform.LongDictation(
            utt.frames, read_fn=lambda m: reader.transcribe_mouths(m), lock=self._reader_lock,
            alive=lambda: self.utt is utt, compact=not getattr(self.args, "save", False),
            still_speed=still, log=self._log).start()

    def _update_face_lost(self, now: float) -> None:
        """While reading lips, warn (amber icon) as soon as the face is gone, not afterwards."""
        with self.lock:
            listening = self.state == AppState.LISTENING and self.utt is not None
            since = now - max(self._last_face_t, self.utt.started_at if self.utt else now)
        lost = listening and since > FACE_LOST_S
        if lost != self._face_lost_shown:
            self._face_lost_shown = lost
            if hasattr(self.pill, "set_face_lost"):
                self.pill.set_face_lost(lost)
            bus.publish("face", present=not lost)
            if listening:
                # The Home window's status card mirrors the pill: amber "can't see your mouth".
                bus.publish("state", state=AppState.LISTENING.value, text="", face_lost=lost)

    def _on_face_event(self, ev: str) -> None:
        with self.lock:
            st = self.state
        if ev == "wake" and st == AppState.IDLE and self.wake_on:
            self._begin("wake")
        elif ev == "end" and st == AppState.LISTENING:
            with self.lock:
                # Key-triggered utterances end on key release, not on mouth stillness.
                if self.state == AppState.LISTENING and self.utt and self.utt.trigger == "wake":
                    self._log(f"ended: {getattr(self.events, 'end_reason', '') or 'stillness'}")
                    self._finish_locked()
        elif ev == "nod" and st in REVIEW_STATES and not self._editing():
            self._confirm()
        elif ev == "shake" and st in REVIEW_STATES and not self._editing():
            self._discard("discarded")

    # ---------------------------------------------------------- state changes
    def _begin(self, trigger: str) -> None:
        if getattr(self, "capture_sink", None) is not None \
                and self._to_capture("start" if trigger == "key" else "tap"):
            return
        if not self.enabled:
            return
        from lippy import learn
        learn.on_dictation_start()     # resets the idle clock; stops an automatic tune-up
        if not self.reader_ready.is_set():
            self._log(self.reader_error or "model still loading, ignoring trigger")
            with self.lock:
                idle = self.state in (AppState.IDLE, AppState.ERROR)
            if idle and not self._editing():
                self._fail(self._model_not_ready_msg())
            return
        if not self._has_cleanup():
            with self.lock:
                idle = self.state in (AppState.IDLE, AppState.ERROR)
            if idle and not self._editing():
                self._fail(self._no_cleanup_msg())
            return
        from lippy.context import frontmost
        with self.lock:
            if self.state not in (AppState.IDLE, AppState.PREVIEW, AppState.CONFIRM, AppState.ERROR):
                return
            if self._editing():
                return
            # frontmost() can run osascript (browsers, up to ~0.6 s): never on the camera thread
            # or under the lock. Resolved in _process.
            self.ctx_future = self._ctx_pool.submit(frontmost)
            now = time.monotonic()
            self.utt = Utterance(started_at=now, trigger=trigger)
            if trigger == "key":
                # The hold only registers HOLD_THRESHOLD_S after the press; keep those frames.
                self.utt.started_at = now - config.HOLD_THRESHOLD_S
                self.utt.frames.extend(f for f in self._preroll if f.t >= self.utt.started_at)
            self.result = None
            self.state = AppState.LISTENING
            if self.events:
                self.events.set_mode("listening")
            self._ui(AppState.LISTENING)
            self._listen_note = ""
            self._start_long(self.utt)
        self._camera_full_rate()
        self._log(f"listening ({trigger})")
        # Warm the Claude connection (or load the offline model) while the user is still mouthing.
        from lippy import cleanup, local_llm
        warm = local_llm.warm if local_llm.engine() == "local" else cleanup.warm
        threading.Thread(target=warm, daemon=True).start()

    def _end_from_key(self) -> None:
        if getattr(self, "capture_sink", None) is not None and self._to_capture("stop"):
            return
        with self.lock:
            if self.state == AppState.LISTENING and self.utt and self.utt.trigger == "key":
                self._log("ended: hotkey released")
                self._finish_locked()

    def _finish_locked(self) -> None:
        """Caller holds self.lock and state is LISTENING."""
        utt = self.utt
        self.utt = None
        utt.ended_at = time.monotonic()
        self.state = AppState.THINKING
        self._listen_note = ""
        self.pill_handsfree(False)
        if self.events:
            self.events.set_mode("off")
        threading.Thread(target=self._process_safe, args=(utt, self.ctx_future), daemon=True).start()

    def _process_safe(self, utt: Utterance, ctx_future: Future) -> None:
        try:
            self._process(utt, ctx_future)
        except Exception as e:  # noqa: BLE001  never leave the app stuck in THINKING
            import traceback
            traceback.print_exc()
            self._fail(self._msg("internal", detail=f"{type(e).__name__}: {e}"))

    def _resolve_ctx(self, ctx_future: Future) -> None:
        try:
            self.ctx = ctx_future.result(timeout=3.0)
        except Exception:  # noqa: BLE001
            from lippy.context import style_for_bundle
            from lippy.types import AppContext
            self.ctx = AppContext(app_name="", bundle_id="", style=style_for_bundle(""))
        self._log(f"target -> {self.ctx.app_name} [{self.ctx.style.value}]")
        bus.publish("context", app_name=self.ctx.app_name, bundle_id=self.ctx.bundle_id,
                    style=self.ctx.style.value)

    def _process(self, utt: Utterance, ctx_future: Future) -> None:
        # The lip model doesn't need the target app, so the target (frontmost(): osascript for
        # browsers, screen context) is only waited for after lip reading, never before it.
        seen = [i for i, f in enumerate(utt.frames) if f.mouth is not None]
        # Keep face-lost gaps inside the clip (vsr re-crops / interpolates them) so the
        # model sees real timing; only trim leading/trailing frames with no face.
        frames = utt.frames[seen[0]:seen[-1] + 1] if seen else []
        dur = (frames[-1].t - frames[0].t) if len(frames) > 1 else 0.0
        self.last_duration = dur if dur > 0 else None
        if dur < MIN_UTTERANCE_S:
            self._resolve_ctx(ctx_future)
            if self._airpods_only(utt):
                return
            self._fail(self._msg("no_face"))
            return
        motion = lip_motion([f for f in frames if f.mouth is not None])
        if motion < MIN_LIP_MOTION:
            self._resolve_ctx(ctx_future)
            if self._airpods_only(utt):
                return
            # The lip model invents fluent English from a still mouth, so never send that to Claude.
            self._fail(self._msg("no_motion"))
            self._log(f"lip motion {motion:.4f} < {MIN_LIP_MOTION}")
            return
        self._ui(AppState.THINKING, "")
        t0 = time.time()
        try:
            hyps = self._read_lips(utt, frames, dur)
        except Exception as e:  # noqa: BLE001
            self._log(f"Lip-reading failed: {e!r}")
            self._resolve_ctx(ctx_future)
            self._fail(self._msg("lip_read_failed"))
            return
        t_vsr = time.time() - t0
        self._resolve_ctx(ctx_future)
        raw = hyps[0].text if hyps else ""
        self.last_hyps = hyps
        if config.VERBOSE_LOG:   # Settings > Advanced > Verbose logging (diagnostics redacts text)
            timing = getattr(self.reader, "last_timing", {}) or {}
            self._log(f"verbose: {len(frames)} frames, lip motion {motion:.3f}, lip model {t_vsr:.2f}s {timing}")
            for i, h in enumerate(hyps):
                self._log(f"verbose: guess {i + 1}: {h.score:8.2f}  {h.text}")
        bus.publish("hyps", hyps=[[h.text, h.score] for h in hyps], vsr_s=round(t_vsr, 2),
                    frames=len(frames), dur_s=round(dur, 2), lip_motion=round(motion, 4))
        self._ui(AppState.THINKING, "", raw)

        # AIRPODS_WINDOW_S is measured back from the utterance end, not from now (VSR took seconds).
        # utt.ended_at is monotonic; AirpodsEvent.received_at is wall clock.
        since_end = max(0.0, time.monotonic() - utt.ended_at)
        ev = self.airpods.latest(within_s=config.AIRPODS_WINDOW_S + since_end) if self.airpods else None
        from lippy.fusion import decide
        res = decide(hyps, ev, self.ctx, level=self.level, face_present=True,
                     on_text=lambda t: self._ui(AppState.THINKING, t, raw))
        total = time.time() - t0
        self._log_timing(utt, t_vsr, total, res)
        from lippy.messages import scrub as messages_scrub
        summary = {
            "app": self.ctx.app_name, "dur_s": round(dur, 2), "vsr_s": round(t_vsr, 2),
            "total_s": round(total, 2), "source": res.source, "conf": round(res.confidence, 2),
            "airpods": ev.label if ev else None, "clean_chars": len(res.text or ""),
            "notes": messages_scrub(res.notes) if res.notes else "",
        }
        if config.VERBOSE_LOG:   # the lip readings and the text itself only when asked for
            summary.update(raw=[h.text for h in hyps[:3]], clean=res.text, notes=res.notes)
        self._log(json.dumps(summary))
        if self.args.save:
            self._save_clip(frames, hyps, res)
        from lippy import learn
        res.learn_clip = learn.Clip.from_frames(frames, dur)   # mouth crops only; kept if pasted
        self._publish_result(res, ev)
        self._show_result(res, raw)

    def _read_lips(self, utt: Utterance, frames: list[Frame], dur: float) -> list:
        """Lip reading for one utterance. Under longform.LONG_MIN_S: the single pass on the whole
        clip, exactly as always. Longer: the chunks the background reader already did plus the
        rest (only the last chunk, usually), combined into whole-message guesses that carry the
        per-chunk lists for the cleanup prompt (longform.ChunkedHyps)."""
        from lippy import longform
        long = getattr(utt, "long", None)
        if long is not None:
            long.stop()   # waits for a chunk being read right now
        if long is None or not longform.use_long_path(dur, long.compacted > 0):
            self.last_chunks = 0
            with self._reader_lock:
                return self.reader.transcribe_frames(frames)
        results = long.finish()
        chunks = longform.LongDictation.chunk_hyps(results)
        self.last_chunks = len(chunks)
        bg = sum(1 for r in results if r.background)
        skipped = sum(1 for r in results if r.skipped)
        after = sum(r.decode_s for r in results if r.hyps and not r.background)
        self._log(f"long dictation: {dur:.0f} s in {len(results)} chunks ({bg} read while mouthing, "
                  f"{skipped} still / no face), {after:.2f}s of lip reading after release")
        if config.VERBOSE_LOG:
            for i, r in enumerate(results, 1):
                c = r.chunk
                self._log(f"verbose: chunk {i}: frames {c.start}-{c.end}{' (forced cut)' if c.forced else ''} "
                          f"{r.skipped or (r.hyps[0].text if r.hyps else '')!r} {r.decode_s:.2f}s")
        return longform.combine(chunks)

    def _log_timing(self, utt: Utterance, t_vsr: float, total: float, res: CleanResult) -> None:
        """One timing line per utterance (and on the bus as "timing"): lip model encode / beam,
        Claude TTFT / total, prompt-cache tokens, and end-to-end from the end of mouthing."""
        lt = getattr(self.reader, "last_timing", None) or {}
        scr = getattr(self.ctx, "screen", None)
        t = {"encode_s": round(lt.get("encode_s", 0.0), 2), "beam_s": round(lt.get("beam_s", 0.0), 2),
             "vsr_s": round(t_vsr, 2), "claude_ttft_s": res.timing.get("ttft_s"),
             "claude_s": res.timing.get("claude_s"), "decide_s": round(total - t_vsr, 2),
             "end_to_end_s": round(time.monotonic() - utt.ended_at, 2), "model": res.model,
             "cache_read": res.usage.get("cache_read_input_tokens"),
             "cache_write": res.usage.get("cache_creation_input_tokens"),
             "screen_chars": sum(len(getattr(scr, f, "") or "") for f in
                                 ("title", "selected", "before_cursor", "tab_title")) if scr else None}
        self._log("timing " + json.dumps(t))
        bus.publish("timing", **t)

    def _publish_result(self, res: CleanResult, ev) -> None:
        bus.publish("result", text=res.text, confidence=res.confidence, source=res.source,
                    matched_phrase=res.matched_phrase, raw_best=res.raw_best,
                    latency_s=round(res.latency_s, 2), notes=res.notes, auto=res.auto,
                    airpods=({"label": ev.label, "distance": ev.distance, "margin": ev.margin}
                             if ev else None))

    def _airpods_only(self, utt: Utterance) -> bool:
        """Camera saw nothing usable: fall back to a confident AirPods phrase (hardware-only demo)."""
        if not self.airpods:
            return False
        since_end = max(0.0, time.monotonic() - utt.ended_at)
        ev = self.airpods.latest(within_s=config.AIRPODS_WINDOW_S + since_end)
        if ev is None:
            return False
        from lippy.fusion import decide
        self.last_hyps = []
        res = decide([], ev, self.ctx, level=self.level, face_present=False)
        if res.source != "airpods" or not res.text:
            return False
        self._log(f"airpods-only: {ev.label} -> {said(res.text)}")
        self._publish_result(res, ev)
        self._show_result(res, "(AirPods only)")
        return True

    def _show_result(self, res: CleanResult, raw: str) -> None:
        from lippy import messages
        if not res.text and res.notes.startswith("account: "):   # signed out, no seat, limits...
            self._fail(messages.from_note(res.notes), raw=raw)
            return
        if not res.text and res.notes.startswith(("setup error", "API error", "error:", "refused")):
            self._log(f"Claude call failed: {messages.scrub(res.notes, 300)}")
            self._fail(messages.from_note(res.notes), raw=raw)
            return
        options = _options_for(res, self.last_hyps)
        # Snippets (lippy/snippets.py): fusion.decide already expanded the body; the grey line
        # names the trigger ("Snippet: my standup") instead of the lip guess.
        from lippy import snippets
        if snippets.is_snippet(res.matched_phrase) and snippets.trigger_for(res.matched_phrase):
            raw = f"Snippet: {snippets.trigger_for(res.matched_phrase)}"
        # Ask "Did you mean...?" only when Claude is really unsure AND has a different reading to
        # offer (or gave up and we're handing the lip reading back). Otherwise a normal preview.
        sure = bool(res.text) and (res.auto or res.confidence >= config.CONFIRM_BELOW
                                   or len(options) < 2)
        if not options:
            self._fail(self._msg("not_understood"), raw=raw)
            return
        with self.lock:
            if self.state != AppState.THINKING:
                return
            self.result = res
            self.options = options
            self.shown_text = options[0]
            if self.events:
                self.events.set_mode("preview")       # nod / shake work in both views
            practice = self.practice_sink is not None
            if sure:
                self.state = AppState.PREVIEW
                self.preview_deadline = time.monotonic() + float(config.PREVIEW_TIMEOUT_S)
                self._ui(AppState.PREVIEW, res.text, raw)
            else:
                # Unsure (gibberish-ish guesses): ask "Did you mean...?" instead of presenting it as the answer.
                self.state = AppState.CONFIRM
                self.preview_deadline = time.monotonic() + config.CONFIRM_TIMEOUT_S
                self.pill.show_choices(options, raw)
                bus.publish("state", state=AppState.CONFIRM.value, text=options[0], raw=raw,
                            options=options)
        if practice:     # onboarding "Try it": preview as usual, never auto-paste (it teaches the nod)
            self._practice_event("preview", options[0])
            return
        if sure and (self.args.auto_paste or (res.auto and self.auto_paste_on)):
            self._confirm(source="auto")

    def _on_tap(self) -> None:
        if getattr(self, "capture_sink", None) is not None and self._to_capture("tap"):
            return
        with self.lock:
            st = self.state
        if st in REVIEW_STATES and not self._editing():
            self._confirm()
        elif st == AppState.LISTENING:
            self._stop_handsfree()
        elif config.HOTKEY_MODE == "toggle" and st in (AppState.IDLE, AppState.ERROR):
            self._begin("toggle")       # toggle mode: tap starts, the next tap stops
            with self.lock:
                started = self.state == AppState.LISTENING and self.utt and self.utt.trigger == "toggle"
            if started:
                self.pill_handsfree(True)

    # Pill callbacks (main thread, after focus is back in the user's app)
    def _on_pick(self, index: int) -> None:
        with self.lock:
            if self.state not in REVIEW_STATES or not self.options:
                return
            index = max(0, min(index, len(self.options) - 1))
            text, shown = self.options[index], self.shown_text
            res, hyps = self.result, self.last_hyps
            # Claim it now (SENT), so the preview timeout can't discard it before the thread runs.
            if self._claim_locked(text, source="pick" if index > 0 else None) is None:
                return
        def work():  # off the main thread: paste() waits a moment and learning writes a file
            self._send(text, edited=index > 0)
            if index > 0:
                self._learn(shown, text, "pick", res, hyps)
        threading.Thread(target=work, daemon=True).start()

    def _on_edit_submit(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            self._discard("edit cleared")
            return
        with self.lock:
            if self.state not in REVIEW_STATES:
                return
            shown, res, hyps = self.shown_text, self.result, self.last_hyps
            # Claim it now (SENT), so the preview timeout can't discard the edit before the thread runs.
            if self._claim_locked(text, source="edit" if text != (shown or "").strip() else None) is None:
                return
        def work():
            self._send(text, edited=text != (shown or "").strip())
            self._learn(shown, text, "edit", res, hyps)
        threading.Thread(target=work, daemon=True).start()

    def _on_pill_cancel(self) -> None:
        self._discard("discarded")

    def _learn(self, shown: str, final: str, source: str, res=None, hyps=None) -> None:
        """Remember a correction. Runs after the paste (it writes a file); res / hyps are the
        result being corrected, captured when it was sent (a new dictation may have started)."""
        if self.practice_sink is not None:
            return       # setup "Try it": edits towards a shown sentence aren't real corrections
        res = res if res is not None else getattr(self, "result", None)
        hyps = hyps if hyps is not None else self.last_hyps
        try:
            from lippy import snippets
            if res is not None and snippets.is_snippet(getattr(res, "matched_phrase", "") or ""):
                return   # editing a snippet's saved text is not a lip-reading correction
        except Exception:  # noqa: BLE001
            pass
        if not shown or shown.strip() == final.strip():
            return
        from lippy import memory
        pairs = memory.learn(shown, final, hyps, source=source)
        if pairs:
            self._log("learned: " + (", ".join(f"{a!r} -> {b!r}" for a, b in pairs)
                                     if config.VERBOSE_LOG else f"{len(pairs)} correction(s)"))
        bus.publish("learned", shown=shown, final=final, pairs=[list(p) for p in pairs], source=source)

    def _claim_locked(self, text: Optional[str] = None, source: Optional[str] = None) -> Optional[str]:
        """Caller holds self.lock. Take the previewed result for sending: state -> SENT (so the
        preview timeout / a shake no longer apply). The text to send, or None if nothing to send.
        source (for learning, lippy/learn.py): "edit" | "pick" | "auto"; None = a nod / tap
        ("pick" when it confirms a "Did you mean...?" choice)."""
        if self.state not in REVIEW_STATES or not self.result:
            return None
        text = text if text is not None else (self.options[0] if self.options else self.result.text)
        self._claimed = (self.result, source or ("pick" if self.state == AppState.CONFIRM else "nod"))
        self.state = AppState.SENT
        return text

    def _confirm(self, text: Optional[str] = None, edited: bool = False, source: Optional[str] = None) -> None:
        with self.lock:
            text = self._claim_locked(text, source)
        if text is None:
            return
        self._send(text, edited)

    def _learn_from_paste(self, text: str, item: Optional[dict]) -> None:
        """Keep this pasted dictation's mouth crops for the tune-up (lippy/learn.py decides)."""
        claimed, self._claimed = getattr(self, "_claimed", None), None
        clip = getattr(claimed[0], "learn_clip", None) if claimed else None
        if clip is None:
            return
        from lippy import learn
        threading.Thread(target=learn.record_paste, args=(text, clip, claimed[1]),
                         kwargs=dict(res=claimed[0], history_id=(item or {}).get("id", ""),
                                     bundle_id=self.ctx.bundle_id if self.ctx else "", log=self._log),
                         name="lippy-learn", daemon=True).start()

    def _send(self, text: str, edited: bool = False) -> None:
        """Paste a claimed result (state is already SENT)."""
        if self.practice_sink is not None:    # setup "Try it": into the setup window's mock field
            self._log(f"practice pasted: {said(text)}")
            self._ui(AppState.SENT, text)
            self._back_to_idle_after(SENT_HOLD_S)
            self._practice_event("pasted", text)
            return
        from lippy.output import has_accessibility, paste, set_text
        if not has_accessibility():
            # Cmd+V would be dropped silently: leave the text on the clipboard and say so.
            set_text(text)
            self._remember(text, "copied", edited=edited)
            self._log(f"no Accessibility permission; copied instead of pasting: {said(text)}")
            self._fail(self._msg("no_accessibility"), raw=text)
            return
        try:
            paste(text)
        except Exception as e:  # noqa: BLE001
            self._log(f"Paste failed: {e!r}")
            set_text(text)
            self._fail(self._msg("paste_failed"), raw=text)
            return
        self._log(f"pasted: {said(text)}")
        item = self._remember(text, "pasted", edited=edited)
        self._learn_from_paste(text, item)
        bus.publish("pasted", text=text)
        self._ui(AppState.SENT, text)
        self._back_to_idle_after(SENT_HOLD_S)

    def _discard(self, why: str) -> None:
        with self.lock:
            if self.state not in REVIEW_STATES:
                return
            lost = self.shown_text or (self.result.text if self.result else "")
            self.state = AppState.IDLE
            self.result = None
        self._log(why)
        if self.practice_sink is not None:
            self._to_idle()
            self._practice_event("discarded", lost, why)
            return
        self._remember(lost, "timed out" if "timed out" in why else "discarded")
        self._to_idle()

    def _fail(self, msg, raw: str = "") -> None:
        """Show an error the user can act on. `msg` is a messages.Message, or a raw string
        (mapped through messages.from_note)."""
        from lippy import messages
        m = msg if isinstance(msg, messages.Message) else messages.from_note(str(msg))
        with self.lock:
            self.state = AppState.ERROR
            self.pill_handsfree(False)
        if raw and raw != "(AirPods only)" and m.kind not in ("no_accessibility", "paste_failed"):
            self._remember(raw, "failed")
        self._log(f"{m.title}" + (f" ({m.detail})" if m.detail else ""))
        if self.practice_sink is not None and m.kind not in ("no_key", "model_downloading",
                                                             "model_loading"):
            with self.lock:
                self.state = AppState.IDLE
                self.result = None
            self._to_idle()
            self._practice_event("error", "", m)
            return
        self._show_message(m, raw)
        self._back_to_idle_after(ERROR_HOLD_S)

    # ------------------------------------------- friendly messages + their actions
    def _msg(self, kind: str, **fmt):
        from lippy import messages
        return messages.for_kind(kind, **fmt)

    def _model_not_ready_msg(self):
        if self.reader_error:
            return self._msg("model_failed")
        if self.model_failure is not None:
            return self.model_failure
        if self.model_progress is not None and self.model_progress < 1.0:
            return self._msg("model_downloading", percent=self.model_progress * 100)
        if not self.model_notice.is_set():
            return self._msg("setup_needed")
        return self._msg("model_loading")

    def _has_cleanup(self) -> bool:
        """A repair step is ready: Claude (key / signed in) or the downloaded offline model."""
        from lippy import local_llm
        return local_llm.engine(has_claude=self._has_claude_access()) is not None

    def _no_cleanup_msg(self):
        from lippy import local_llm
        p = local_llm.download_progress()
        if p is not None:
            return self._msg("local_downloading", percent=p * 100)
        import lippy.settings as st
        if st.get("cleanup_engine", "auto") == "local":
            return self._msg("local_missing")
        return self._msg("no_key")

    def _has_claude_access(self) -> bool:
        from lippy import keystore
        if keystore.has_api_key():
            return True
        try:
            from lippy import account
            return bool(account.use_proxy())
        except Exception:  # noqa: BLE001
            return False

    def _show_message(self, m, raw: str = "") -> None:
        """Pill ERROR view for a messages.Message (title, detail, optional button)."""
        on_action = (lambda a=m.action: self.run_action(a)) if m.action and m.action_label else None
        if hasattr(self.pill, "show_message"):
            self.pill.show_message(m.title, m.detail, m.action_label, on_action)
        else:
            self.pill.set_state(AppState.ERROR, m.title, raw)
        bus.publish("state", state=AppState.ERROR.value, text=m.title, raw=raw, detail=m.detail,
                    error_kind=m.kind, action_label=m.action_label)

    def run_action(self, action: Optional[str]) -> None:
        """Resolve a messages action id (main thread: pill button / menu)."""
        if not action:
            return
        with self.lock:
            if self.state == AppState.ERROR:
                self.state = AppState.IDLE
        try:
            from lippy import onboarding, permissions
            if action in ("key", "permissions", "camera_check"):
                onboarding.show(self, step=action)
            elif action == "setup":
                onboarding.show(self)
            elif action.startswith("settings:"):
                permissions.open_settings(action.split(":", 1)[1])
            elif action.startswith("url:"):
                permissions._open_url(action[4:])
            elif action == "diagnostics":
                from lippy import diagnostics
                diagnostics.copy_diagnostics(self)
            elif action == "cleanup_choice":
                from lippy import local_setup
                local_setup.show(self)
            elif action.startswith("model_"):
                from lippy import model_recovery
                model_recovery.run(self, action)
        except Exception as e:  # noqa: BLE001
            self._log(f"action {action!r} failed: {e!r}")

    # ---------------------------------------------------------- onboarding hooks
    def request_camera_async(self, on_done=None) -> None:
        """Ask for camera access without blocking: the system prompt shows from the run loop and
        the camera starts when the user allows it. on_done(granted) runs on the main thread."""
        from lippy import permissions
        st = permissions.camera_status()
        if st is not None:
            if st:
                self._start_camera()
            if on_done:
                on_done(bool(st))
            return
        try:
            from AVFoundation import AVCaptureDevice, AVMediaTypeVideo
        except Exception as e:  # noqa: BLE001
            self._log(f"camera permission request unavailable: {e!r}")
            return

        def handler(granted):
            self._log(f"camera permission {'granted' if granted else 'denied'}")
            if granted:
                self._start_camera()
            if on_done:
                from PyObjCTools import AppHelper
                AppHelper.callAfter(on_done, bool(granted))
        AVCaptureDevice.requestAccessForMediaType_completionHandler_(AVMediaTypeVideo, handler)

    def _start_camera(self, reset_grace: bool = True) -> None:
        cam = self.camera
        if cam is None:
            return
        if self._camera_started and cam.error is None:
            return
        self._camera_started = True
        cam.error = None
        if reset_grace:
            self._started_at = time.monotonic()      # fresh warm-up grace for the first frame
        cam.start()

    def accept_model_notice(self) -> None:
        from lippy import settings
        settings.set("model_notice_accepted", True)
        self.model_notice.set()

    def begin_practice(self, sink) -> None:
        """Onboarding "Try it": dictate through the normal pipeline and preview in the pill, but a
        nod / tap / edit calls sink(event, text, message) on the main thread instead of pasting.
        Events: "preview" (text), "pasted" (text), "discarded" (text, why), "error" (message)."""
        self.practice_sink = sink

    def end_practice(self) -> None:
        self.practice_sink = None

    def practice_toggle(self) -> bool:
        """The setup window's Start / Stop button: stop whatever clip is being read (hotkey, mini
        pill or this button), else start one. True if a clip is now being read. The pill's own
        click-to-stop isn't armed: its panel would sit over the setup window."""
        with self.lock:
            st = self.state
        if st == AppState.LISTENING:
            self.practice_stop()
            return False
        if st in (AppState.IDLE, AppState.ERROR) and not self._editing():
            self._begin("click")
        with self.lock:
            return self.state == AppState.LISTENING

    def practice_stop(self) -> None:
        """End the clip being read now, whatever started it, and read it."""
        with self.lock:
            if self.state == AppState.LISTENING and self.utt is not None:
                self._log("ended: Stop in the setup window")
                self._finish_locked()

    def _practice_event(self, event: str, text: str = "", message=None) -> None:
        sink = self.practice_sink
        if sink is not None:
            from PyObjCTools import AppHelper
            AppHelper.callAfter(sink, event, text, message)

    def announce(self, title: str, detail: str = "", hold_s: float = 8.0) -> None:
        """A short pill message when Lippy is idle (e.g. a background tune-up finished)."""
        from lippy import messages
        with self.lock:
            if self.state != AppState.IDLE:
                return
            self.state = AppState.ERROR          # the pill's message view; back to idle after hold_s
        self._show_message(messages.Message(kind="info", title=title, detail=detail))
        self._back_to_idle_after(hold_s)

    def begin_capture(self, sink) -> None:
        """Onboarding "Tune": the hotkey / mini pill drive sink(event) instead of dictating
        ("start" = hold began, "stop" = released, "tap" = toggle, "cancel" = chord)."""
        self.capture_sink = sink

    def end_capture(self) -> None:
        self.capture_sink = None

    def _to_capture(self, event: str) -> bool:
        sink = self.capture_sink
        if sink is None:
            return False
        from PyObjCTools import AppHelper
        AppHelper.callAfter(sink, event)
        return True

    def _warm_up(self) -> None:
        """One dummy encode + beam search right after loading, so the first real dictation doesn't
        pay for MPS kernel compilation / allocator warm-up (background thread, under _reader_lock)."""
        if getattr(self.args, "no_warmup", False):
            return
        try:
            import torch
            r = self.reader
            t0 = time.time()
            with self._reader_lock, torch.inference_mode():
                # Encoder on the GPU at two clip lengths (MPS builds kernels per shape family), then
                # a short beam search on CPU. Silent zeros keep the beam search tiny (random noise
                # makes it decode long gibberish, ~7 s).
                for n in (30, 60):
                    x = r.video_transform(torch.zeros(n, 1, 96, 96)).to(r.device)
                    feats = r.model.proj_encoder(r.model.frontend(x.unsqueeze(0)))
                    enc, _ = r.model.encoder(feats, None)
                    enc = enc.squeeze(0).to("cpu")
                r._decoder(enc[:8])
            dt = time.time() - t0
            self.warmup_timing = {"warmup_s": round(dt, 2)}
            self._log(f"lip-reading warm-up done in {dt:.2f}s")
        except Exception as e:  # noqa: BLE001
            self._log(f"lip-reading warm-up failed (harmless): {e!r}")

    def _back_to_idle_after(self, s: float) -> None:
        with self.lock:
            self._hold_gen += 1
            gen = self._hold_gen

        def go():
            time.sleep(s)
            with self.lock:
                if gen == self._hold_gen and self.state in (AppState.SENT, AppState.ERROR):
                    self.state = AppState.IDLE
                else:
                    return
            self._to_idle()
        threading.Thread(target=go, daemon=True).start()

    def _to_idle(self) -> None:
        # Under the lock and only if still IDLE: a trigger can land between the caller setting
        # IDLE and this running, and must not have its mode / pill overwritten.
        with self.lock:
            if self.state != AppState.IDLE:
                return
            if self.events:
                self.events.set_mode("idle")
            if self._cam_problem and self._cam_msg is not None:
                self._show_message(self._cam_msg)
            elif self._cam_problem:
                self._ui(AppState.ERROR, self._cam_problem)
            else:
                self._ui(AppState.IDLE)

    def _check_camera(self) -> None:
        cam = self.camera
        if not self.enabled and getattr(cam, "should_sleep", lambda: False)():
            return          # paused: the camera is closed on purpose
        latest = cam.latest()
        now = time.monotonic()
        problem, kind = None, None
        from lippy import permissions
        perm = permissions.camera_status()
        err = cam.error
        if perm is True and (not self._camera_started or err) and now >= self._cam_retry_at:
            # Permission arrived (onboarding / System Settings) or the camera failed: (re)start it.
            self._cam_retry_at = now + CAMERA_RETRY_S
            fresh = not self._camera_started
            self._camera_started = False
            self._start_camera(reset_grace=fresh)
            if fresh:
                return
        sticky = (self._cam_msg is not None and self._cam_msg.kind == "camera_missing"
                  and latest is None)
        if perm is False:
            problem, kind = "Camera permission denied", "camera_denied"
        elif perm is None and not self._camera_started:
            problem, kind = "Waiting for camera permission", "camera_waiting"
        elif err or sticky:
            problem, kind = (f"Camera unavailable: {err}" if err else self._cam_problem), "camera_missing"
        elif latest is None and now - self._started_at > CAMERA_WARMUP_S:
            problem, kind = "Camera is not delivering frames (in use by another app?)", "camera_stalled"
        elif latest is not None and now - latest.t > CAMERA_STALE_S:
            problem, kind = "Camera stopped delivering frames", "camera_stalled"
        if problem == self._cam_problem:
            return
        self._cam_problem = problem
        self._cam_msg = self._msg(kind) if kind else None
        self.pill.set_watching(problem is None)
        if self.reader_ready.is_set():
            self._mini("error" if problem else ("ready" if self.enabled else "paused"))
        if problem:
            self._log(problem)
        with self.lock:
            if self.state == AppState.IDLE and self.reader_ready.is_set():
                if problem and self._cam_msg is not None and kind != "camera_waiting":
                    self._show_message(self._cam_msg)
                elif not problem:
                    self._ui(AppState.IDLE)

    def _camera_full_rate(self) -> None:
        """Hotkey down / dictation started: full-rate frames now (the idle camera runs light)."""
        cam = self.camera
        if cam is not None:
            cam.boost()

    def _update_camera_rate(self) -> None:
        """Idle with "Hey Lippy" off, nothing needs lips at full rate: track the face a few times
        a second, no mouth crop (lippy/capture.py LIGHT_FPS). The hotkey press boosts it back."""
        cam = self.camera
        if cam is None or not hasattr(cam, "set_light"):
            return
        with self.lock:
            light = (self.state in (AppState.IDLE, AppState.ERROR) and not self.wake_on
                     and self.practice_sink is None)
        cam.set_light(light)

    def _ticker(self) -> None:
        while True:
            time.sleep(0.25)
            self._update_camera_rate()
            with self.lock:
                expired = (self.state in REVIEW_STATES and time.monotonic() > self.preview_deadline
                           and not self._editing())
            if expired:
                self._discard("preview timed out")
            try:
                self._check_camera()
            except Exception as e:  # noqa: BLE001
                self._log(f"camera check failed: {e!r}")

    # ---------------------------------------------------------------- helpers
    def _save_clip(self, frames: list[Frame], hyps, res: CleanResult) -> None:
        import cv2
        config.RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        name = time.strftime("live_%Y%m%d_%H%M%S")
        path = config.RECORDINGS_DIR / f"{name}.mp4"
        h, w = frames[0].bgr.shape[:2]
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), config.FPS, (w, h))
        for f in frames:
            vw.write(f.bgr)
        vw.release()
        Path(path.with_suffix(".json")).write_text(json.dumps({
            "truth": None, "condition": "live", "phrase_id": res.matched_phrase,
            "hyps": [h.text for h in hyps], "clean": res.text,
        }, indent=2))

    def _log(self, msg: str) -> None:
        print(time.strftime("%H:%M:%S"), msg, flush=True)
        bus.publish("log", msg=msg)

    def run(self) -> None:
        # Stage view (demo screen, off by default) and menu bar are optional: a failure there
        # must not stop Lippy.
        self.stage = None
        if config.STAGE_ENABLED:
            self._apply_stage(True)
        self.menubar = None
        try:
            from lippy.menubar import MenuBar
            self.menubar = MenuBar(self)   # main thread, before the event loop
        except Exception as e:  # noqa: BLE001
            self._log(f"menu bar failed to start: {e!r}")
        self.start()
        from lippy import updater  # Sparkle auto-updates: release builds only, never raises
        updater.start()
        if getattr(self, "onboarding_pending", False):
            from PyObjCTools import AppHelper

            def show_onboarding():
                try:
                    from lippy import onboarding
                    onboarding.show(self)
                except Exception as e:  # noqa: BLE001
                    self._log(f"onboarding failed to open: {e!r}")
            AppHelper.callAfter(show_onboarding)
        if getattr(self.args, "home", False):
            from PyObjCTools import AppHelper

            def show_home():
                try:
                    from lippy import home
                    home.show(self)
                except Exception as e:  # noqa: BLE001
                    self._log(f"Home window failed to open: {e!r}")
            AppHelper.callAfter(show_home)
        try:
            self.pill.run()  # blocks on the main thread
        finally:
            if self.camera:
                self.camera.stop()
            if getattr(self, "hotkey", None):
                self.hotkey.stop()
            if self.airpods:
                self.airpods.stop()
            if self.stage:
                self.stage.stop()


def main() -> None:
    from lippy import diagnostics
    diagnostics.install_crash_handlers()   # faulthandler + sys/threading excepthook -> the log
    diagnostics.install_log_tap()
    from lippy import keystore
    from lippy import userdata
    userdata.ensure()              # ~/Library/Application Support/Lippy (+ one-time migration from data/)
    keystore.load_into_environ()   # ANTHROPIC_API_KEY saved from the menu bar (<user data>/env)
    config.apply_env()             # LIPPY_ORG / LIPPY_DEMO / LIPPY_AIRPODS / LIPPY_STAGE / LIPPY_JEV from that file
    config.apply_settings()        # settings.json (Settings window), under any LIPPY_* variable
    p = argparse.ArgumentParser(description="Lippy: mouth it, it types it.")
    p.add_argument("--no-wake", action="store_true",
                   help="force 'Hey Lippy' (beta, off by default; Settings > Advanced) off")
    p.add_argument("--org", default=None,
                   help="organisation profile: a name in data/orgs/ or a .yaml path (default: LIPPY_ORG, "
                        "else data/org.yaml)")
    p.add_argument("--airpods", action="store_true",
                   help="listen for subvox AirPods events and add its 5 phrases (or LIPPY_AIRPODS=1)")
    p.add_argument("--no-airpods", action="store_true", help="force AirPods off even if LIPPY_AIRPODS=1")
    p.add_argument("--demo", action="store_true",
                   help="demo mode: also load data/demo_phrases.yaml and serve the stage view (or LIPPY_DEMO=1)")
    p.add_argument("--device", default=config.VSR_DEVICE, help="cpu or mps")
    p.add_argument("--beam", type=int, default=config.VSR_BEAM_SIZE)
    p.add_argument("--level", default=None, choices=["light", "full"],
                   help="cleanup level (default: Settings > Writing, else light)")
    p.add_argument("--auto-paste", action="store_true", help="paste without waiting for a nod / tap")
    p.add_argument("--save", action="store_true", help="save each utterance to recordings/ for eval")
    p.add_argument("--stage", action="store_true",
                   help="serve the stage view (demo screen) on 127.0.0.1 (or LIPPY_STAGE=1; also in the menu)")
    p.add_argument("--no-stage", action="store_true", help="force the stage view off at start")
    p.add_argument("--stage-port", type=int, default=8765)
    p.add_argument("--smoke-test", action="store_true",
                   help="release check: start, download/load the model, log 'smoke test: model loaded', exit "
                        "(no hotkey, wake phrase, AirPods or stage view)")
    p.add_argument("--no-onboarding", action="store_true", help="never open the setup window at launch")
    p.add_argument("--home", action="store_true", help="open the Home window at launch")
    p.add_argument("--no-warmup", action="store_true", help="skip the dummy encode after the model loads")
    args = p.parse_args()
    if args.smoke_test:
        args.no_wake = args.no_airpods = args.no_stage = True
    apply_args(args)
    SilentApp(args).run()


def apply_args(args: argparse.Namespace) -> None:
    """Command-line switches on top of the LIPPY_* environment ones (config.apply_env)."""
    flag = lambda name: bool(getattr(args, name, False))  # noqa: E731
    if getattr(args, "org", None) is not None:
        config.ORG = args.org
    if getattr(args, "level", None):
        config.CLEANUP_LEVEL = args.level
    if flag("no_wake"):
        config.WAKE_ENABLED = False
    if flag("demo"):
        config.DEMO_MODE = True
    if config.DEMO_MODE:
        config.STAGE_ENABLED = True
    if flag("airpods"):
        config.AIRPODS_ENABLED = True
    if flag("no_airpods"):
        config.AIRPODS_ENABLED = False
    if flag("stage"):
        config.STAGE_ENABLED = True
    if flag("no_stage"):
        config.STAGE_ENABLED = False


if __name__ == "__main__":
    main()
