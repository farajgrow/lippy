"""First-run setup window ("Set up Lippy…"): a native NSWindow wizard with Back / Next and step dots.

    onboarding.show(app)                  open (or bring forward) the window, at the first unfinished step
    onboarding.show(app, step="key")      jump to a step: welcome / permissions / key / camera_check /
                                          try / tune / done  ("practice" = try, "camera" = camera_check)
    onboarding.needs_onboarding()         True when the app should open it at launch
    onboarding.missing_setup()            what is still missing: ["camera", "accessibility", ..., "key"]

Steps
  1. Welcome       what Lippy does, the privacy promise, the model's non-commercial notice
                   ("Agree & Continue" sets settings model_notice_accepted; the model download starts)
  2. Permissions   Camera / Accessibility / Input Monitoring with a live ✓/✗ (polled every second),
                   Grant buttons, the browser Automation prompt, and "Restart Lippy" when a permission
                   that only takes effect after a relaunch was just granted
  3. Claude key    paste field (⌘V works), link to the Anthropic console, cost note, Test & Save
                   (a real one-token Claude call off the main thread, so a key with no credit
                   fails here; saved with lippy/keystore.py)
  4. Camera check  live preview + face size / light / centring meters (lippy/camera_check.py)
  5. Try it        Wispr Flow-style guided first dictation into a pretend chat box: hold the key, mouth
                   the sentence shown, let go, nod at the pill's preview; the text types itself into
                   the box. The real pipeline (camera → lip model → Claude → pill preview → nod), but
                   app.begin_practice routes the nod to this window instead of pasting.
  6. Tune          "Make Lippy read your lips": pick what you mostly write (code / general / both),
                   record ~30 sentences inline (mouth crops only, stored locally, consent_version
                   "local-only"), then train the personal tune-up (lippy/adapter.py) in the
                   background and show the user's own held-out before → after. Skippable, with a
                   warning.
  7. Done          cheat sheet
  (The team-profile picker lives in Settings → Vocabulary only; setup no longer asks.)

Everything AppKit is imported lazily inside functions, so the gating helpers can be imported and
tested without a window server.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
import time
from typing import Callable, Optional

from lippy import config, settings

STEPS = ("welcome", "permissions", "key", "camera_check", "try", "tune", "done")
STEP_TITLES = {"welcome": "Welcome", "permissions": "Permissions", "key": "Claude key",
               "camera_check": "Camera check", "try": "Try it", "tune": "Tune", "done": "Done"}
# Old / outside names for steps (the Home checklist says "practice"; a saved onboarding_step from an
# older build may too). None = the first unfinished step.
STEP_ALIASES = {"camera": "camera_check", "practice": "try", "calibrate": "tune", "tuneup": "tune",
                "setup": None}
PERMISSION_KINDS = ("camera", "accessibility", "input_monitoring")
# Granting these only takes effect after Lippy relaunches (the hotkey's event tap / paste).
RESTART_KINDS = ("accessibility", "input_monitoring")
# Try it: three short, easy sentences with different mouth shapes.
TRY_SENTENCES = ("Run the tests", "Sounds good to me", "Open a pull request")
PRACTICE_SENTENCES = TRY_SENTENCES
TRY_MAX_WER = 0.34          # a result this close to the sentence counts (1 word off in 3)
TRY_MIN_RATIO = 80          # ... or this similar letter by letter (rapidfuzz ratio)
TRY_ADVANCE_S = 1.8         # after a good one: celebrate this long, then the next sentence
TRY_LET_GO_AFTER_S = 1.5    # while mouthing, "Let go." lights up after this long
TYPE_INTERVAL_S = 0.028     # typewriter speed in the pretend chat box
# Tune: the personal tune-up's sentences (data/prompts/tune_*.yaml), by what the user mostly writes.
WRITING_PROFILES = (("code", "Code & engineering"), ("general", "General writing"), ("both", "Both"))
DEFAULT_PROFILE = "both"
TUNE_SETS = {"code": "tune_engineering.yaml", "general": "tune_general.yaml"}
TUNE_TARGET = 30            # sentences per round
TUNE_MIN = 10               # fewest clips adapter.tune() trains on (ADAPTER_MIN_TRAIN + MIN_HOLDOUT)
TUNE_CONDITION = "silent_exag"   # one silent, exaggerated take per sentence (how Lippy is used)
TUNE_SECONDS_PER_TAKE = 10  # read, mouth, check: for the honest time estimate
TUNE_ADVANCE_S = 0.6        # after a good take, show "Saved" this long before the next sentence
# If a practice result hasn't arrived this long after Stop (Lippy busy with an earlier clip, Claude
# slow), stop saying "Thinking…" and let the user try again or move on.
PRACTICE_TIMEOUT_S = 25.0
PRACTICE_TIMEOUT_TEXT = ("No result yet. Lippy may still be busy with an earlier clip, or Claude is slow. "
                         "Click Try again, or skip ahead.")
COACH = "Exaggerate, like someone's lip-reading you through a window."
KEYS_URL = "https://console.anthropic.com/settings/keys"
COST_NOTE = "Each dictation costs about 1–2¢ on your Anthropic account."
FALLBACK_MODEL_NOTICE = (
    "Lippy's lip-reading model (Auto-AVSR, about 1 GB) is third-party research software whose "
    "weights are licensed for non-commercial use only. Lippy downloads it once, from an unmodified "
    "mirror or its authors' own link. By continuing you agree to use it for personal, non-commercial purposes.")
HOTKEY_LABELS = {"alt_r": "Right Option (⌥)", "cmd_r": "Right Command (⌘)", "ctrl_r": "Right Control (⌃)",
                 "shift_r": "Right Shift (⇧)"}
BROWSERS = {"com.google.Chrome": "Google Chrome", "com.apple.Safari": "Safari",
            "company.thebrowser.Browser": "Arc"}

W, H = 640, 560
BAR_H = 60
MARGIN = 44


# =========================================================================== gating (no AppKit)
def _has_key() -> bool:
    try:
        from lippy import keystore
        if keystore.has_api_key():
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        from lippy import account
        return bool(account.use_proxy())
    except Exception:  # noqa: BLE001
        return False


def _perm_status() -> dict:
    try:
        from lippy import permissions
        return permissions.status()
    except Exception:  # noqa: BLE001
        return {k: None for k in PERMISSION_KINDS}


def missing_setup(perm: Optional[dict] = None, has_key: Optional[bool] = None) -> list[str]:
    """Required setup still missing: permission kinds not granted, plus "key"."""
    perm = _perm_status() if perm is None else perm
    has_key = _has_key() if has_key is None else has_key
    out = [k for k in PERMISSION_KINDS if perm.get(k) is not True]
    if not has_key:
        out.append("key")
    return out


def needs_onboarding(get: Callable = settings.get, perm: Optional[dict] = None,
                     has_key: Optional[bool] = None) -> bool:
    """Open the window at launch? Yes until it was finished once, and again whenever required
    setup (a permission or the Claude key) is missing."""
    if not get("onboarding_done"):
        return True
    return bool(missing_setup(perm, has_key))


def first_step(get: Callable = settings.get, perm: Optional[dict] = None,
               has_key: Optional[bool] = None) -> str:
    """Where to open: the saved step (after a restart), else the first unfinished one."""
    missing = missing_setup(perm, has_key)
    if not get("onboarding_done"):
        saved = get("onboarding_step") or ""
        saved = STEP_ALIASES.get(saved, saved)
        if saved in STEPS:
            return saved
        return "welcome"
    if any(k in missing for k in PERMISSION_KINDS):
        return "permissions"
    if "key" in missing:
        return "key"
    return "welcome"


def app_bundle_path() -> str:
    """The running Lippy.app (or /Applications/Lippy.app when running from source)."""
    try:
        from Foundation import NSBundle
        path = str(NSBundle.mainBundle().bundlePath())
        if path.endswith(".app"):
            return path
    except Exception:  # noqa: BLE001
        pass
    return "/Applications/Lippy.app"


def _reveal_app_in_finder() -> None:
    """Select Lippy.app in Finder, so it can be dragged into the Input Monitoring list."""
    try:
        from AppKit import NSWorkspace
        from Foundation import NSURL
        NSWorkspace.sharedWorkspace().activateFileViewerSelectingURLs_(
            [NSURL.fileURLWithPath_(app_bundle_path())])
    except Exception as e:  # noqa: BLE001
        print(f"onboarding: reveal in Finder failed: {e!r}", file=sys.stderr)


def model_notice_text() -> str:
    """The release build's notice from lippy/model_download.py if it has one, else ours."""
    try:
        from lippy import model_download
        for name in ("MODEL_NOTICE", "NOTICE_TEXT", "MODEL_LICENSE_NOTICE", "LICENSE_NOTICE", "NOTICE"):
            v = getattr(model_download, name, None)
            if isinstance(v, str) and v.strip():
                return " ".join(v.split())
    except Exception:  # noqa: BLE001
        pass
    return FALLBACK_MODEL_NOTICE


def hotkey_label() -> str:
    try:
        from lippy import hotkey
        return hotkey.long_label()
    except Exception:  # noqa: BLE001
        pass
    hk = getattr(config, "HOTKEY", None) or settings.get("hotkey") or "alt_r"
    return HOTKEY_LABELS.get(hk, hk.upper() if hk.startswith("f") else hk)


def practice_timed_out(waiting_since: Optional[float], now: float,
                       limit: float = PRACTICE_TIMEOUT_S) -> bool:
    """True when a practice clip has been "Thinking…" for longer than `limit` seconds."""
    return waiting_since is not None and now - waiting_since >= limit


def hotkey_short() -> str:
    """"⌥ Right Option": the (primary) hotkey as the setup steps name it."""
    try:
        from lippy import hotkey
        sym, lab = hotkey.symbol(), hotkey.label()
        return f"{sym} {lab}" if sym != lab else lab
    except Exception:  # noqa: BLE001
        hk = getattr(config, "HOTKEY", None) or settings.get("hotkey") or "alt_r"
        return HOTKEY_LABELS.get(hk, hk)


def hotkey_symbol() -> str:
    try:
        from lippy import hotkey
        return hotkey.symbol()
    except Exception:  # noqa: BLE001
        return getattr(config, "HOTKEY", None) or settings.get("hotkey") or "alt_r"


def toggle_mode() -> bool:
    return (getattr(config, "HOTKEY_MODE", None) or settings.get("hotkey_mode")) == "toggle"


# ---------------------------------------------------------------- Try it: matching (no AppKit)
_SPOKEN = {"pr": "pull request", "prs": "pull requests", "it's": "it is", "i'm": "i am",
           "i'll": "i will", "let's": "let us", "don't": "do not", "can't": "can not",
           "you're": "you are", "that's": "that is"}


def _words(s: str) -> list[str]:
    import re
    out = []
    for w in re.sub(r"[^a-z0-9' ]+", " ", (s or "").lower().replace("’", "'")).split():
        out += _SPOKEN.get(w, w).split()
    return out


def word_error_rate(ref: str, hyp: str) -> float:
    """Word edits (substitute / insert / delete) to turn hyp into ref, over len(ref)."""
    r, h = _words(ref), _words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1] / len(r)


def try_match(target: str, got: str) -> bool:
    """Close enough to count: at most ~1 word in 3 off, or nearly the same letters."""
    a, b = " ".join(_words(target)), " ".join(_words(got))
    if not b:
        return False
    if a == b or word_error_rate(target, got) <= TRY_MAX_WER:
        return True
    try:
        from rapidfuzz import fuzz
        return fuzz.ratio(a, b) >= TRY_MIN_RATIO
    except Exception:  # noqa: BLE001
        return False


practice_match = try_match


def try_button(app_state: str) -> tuple[str, str, bool]:
    """The Try it step's Start / Stop button for the app's state -> (title, action, enabled).
    Stop whenever a clip is being read, however it started (hotkey, mini pill or this button);
    Start when Lippy is idle; disabled while it reads / previews / pastes."""
    if app_state == "listening":
        return "Stop", "stop", True
    if app_state in ("idle", "error", ""):
        return "Start", "start", True
    return "Start", "", False


class TryFlow:
    """What the Try it step shows, from the app's polled state and the practice sink's events.

    phase: ready → listening → thinking → preview → pasted (counts) | mismatch (read, but not the
    sentence) | discarded (head shake / timed out) | error; after the last sentence: done."""

    def __init__(self, sentences=TRY_SENTENCES):
        self.sentences = list(sentences)
        self.i = 0
        self.ok = [False] * len(self.sentences)
        self.phase = "ready"
        self.got = ""
        self.why = ""
        self.message = None
        self.listen_since: Optional[float] = None
        self.waiting_since: Optional[float] = None

    @property
    def finished(self) -> bool:
        return self.i >= len(self.sentences)

    @property
    def target(self) -> str:
        return self.sentences[min(self.i, len(self.sentences) - 1)]

    def on_app_state(self, state: str, now: float) -> None:
        if self.finished or self.phase == "pasted":
            return
        if state == "listening":
            if self.phase != "listening":
                self.phase, self.listen_since = "listening", now
                self.got, self.why, self.message = "", "", None
        elif state == "thinking":
            if self.phase == "listening":
                self.phase, self.waiting_since = "thinking", now
        elif state in ("idle", "error") and self.phase == "listening":
            self.phase = "ready"            # the hold turned into a chord / was dropped
        if self.phase == "thinking" and practice_timed_out(self.waiting_since, now):
            self.phase, self.why, self.waiting_since = "error", "timeout", None

    def on_event(self, event: str, text: str = "", message=None) -> None:
        if self.finished:
            return
        self.waiting_since = None
        if event == "preview":
            self.phase, self.got = "preview", text or ""
        elif event == "pasted":
            self.got = text or ""
            if try_match(self.target, self.got):
                self.phase = "pasted"
                self.ok[self.i] = True
            else:
                self.phase = "mismatch"
        elif event == "discarded":
            self.phase, self.why = "discarded", str(message or "")
        elif event == "error":
            self.phase, self.message, self.why = "error", message, ""

    def retry(self) -> None:
        if not self.finished:
            self.phase, self.got, self.why, self.message = "ready", "", "", None

    def advance(self) -> None:
        self.i += 1
        self.phase = "done" if self.finished else "ready"
        self.got, self.why, self.message = "", "", None

    def instruction(self, now: float) -> int:
        """Which numbered instruction is lit: 1 hold, 2 mouth, 3 let go, 4 nod, 5 = all done."""
        if self.phase == "listening":
            since = now - (self.listen_since if self.listen_since is not None else now)
            return 3 if since >= TRY_LET_GO_AFTER_S else 2
        return {"thinking": 3, "preview": 4, "pasted": 5, "done": 5}.get(self.phase, 1)

    def feedback(self) -> tuple[str, str]:
        """(text, tone) under the instructions; tone: info / ok / warn."""
        p = self.phase
        if p == "thinking":
            return "Reading your lips…", "info"
        if p == "preview":
            return "Your text is in the pill at the bottom of the screen.", "info"
        if p == "pasted":
            return "Nice! That's exactly it.", "ok"
        if p == "mismatch":
            return (f"Close! It read “{self.got}”. Try again, a bit more exaggerated.", "warn")
        if p == "discarded":
            if "timed out" in self.why:
                return ("The preview timed out. Next time, nod while it's showing. Try again.", "warn")
            return ("Thrown away: that's what a head shake does. Try again when you're ready.", "info")
        if p == "error":
            if self.why == "timeout":
                return PRACTICE_TIMEOUT_TEXT, "warn"
            m = self.message
            if m is not None:
                return (f"{m.title}. {m.detail}".strip(), "warn")
            return "That didn't work. Try again.", "warn"
        if p == "done":
            return "That's all there is to it. You can use Lippy in any app now.", "ok"
        return "", "info"


# ---------------------------------------------------------------- Tune: sentences (no AppKit)
def writing_profile(get: Callable = settings.get) -> str:
    p = get("writing_profile") or DEFAULT_PROFILE
    return p if p in dict(WRITING_PROFILES) else DEFAULT_PROFILE


def load_tune_set(kind: str, directory=None) -> list[tuple[str, str]]:
    """[(id, text as shown)] from data/prompts/tune_<kind>.yaml (kind: code / general)."""
    import yaml
    from pathlib import Path
    d = Path(directory) if directory is not None else config.DATA_DIR / "prompts"
    raw = yaml.safe_load((d / TUNE_SETS[kind]).read_text()) or {}
    return [(str(x["id"]), str(x["text"]).strip()) for x in raw.get("sentences") or []
            if not x.get("retired")]


def tune_sentences(profile: str, n: int = TUNE_TARGET, seed: str = "",
                   directory=None) -> list[tuple[str, str]]:
    """n sentences for this writing profile, in a fixed order for this seed (the speaker id), so a
    restarted setup resumes the same list. "both" alternates engineering and general."""
    import random
    profile = profile if profile in dict(WRITING_PROFILES) else DEFAULT_PROFILE
    kinds = ("code", "general") if profile == "both" else (profile,)
    pools = []
    for k in kinds:
        items = load_tune_set(k, directory)
        random.Random(f"{seed}:{k}").shuffle(items)
        pools.append(items)
    out: list[tuple[str, str]] = []
    while len(out) < n and any(pools):
        for pool in pools:
            if pool and len(out) < n:
                out.append(pool.pop(0))
    return out


def tune_target(profile: str, directory=None) -> int:
    return len(tune_sentences(profile, TUNE_TARGET, directory=directory))


def tune_minutes(n: int) -> int:
    return max(1, round(n * TUNE_SECONDS_PER_TAKE / 60))


def tune_time_text(n: int) -> str:
    return (f"About {tune_minutes(n)} minutes · {n} sentences "
            f"(it can train once you have {TUNE_MIN})")


def tune_result_text(res) -> tuple[str, str]:
    """The user's own measured result, honestly: (text, tone ok / info / warn). `res` is an
    adapter.TuneResult, the saved adapter.json dict, or the Exception the tune-up ended with."""
    if res is None:
        return "", "info"
    if isinstance(res, BaseException):
        return (f"The tune-up didn't finish: {res}. You can try again from Settings → Advanced.",
                "warn")
    get = res.get if isinstance(res, dict) else (lambda k, d=None: getattr(res, k, d))
    base, new = get("base_wer"), get("adapted_wer")
    if not isinstance(base, (int, float)) or not isinstance(new, (int, float)):
        return ("Your tune-up is on." if get("improved") else "Your tune-up stays off."), "info"
    n = int(get("n_holdout") or 0)
    where = (f"On the {n} sentence{'s' if n != 1 else ''} it didn't train on" if n
             else "On sentences it didn't train on")
    small = " That's a small check, so treat it as a rough guide." if 0 < n < 5 else ""
    prev = get("prev_wer")
    has_prev = isinstance(prev, (int, float))
    kept = get("kept")
    won = bool(kept if kept is not None else get("improved"))
    if won:
        # Compared against what was active before: the previous tune-up if there was one.
        before = prev if has_prev else base
        return (f"{where}, your error rate went from {before:.0%} → {new:.0%}. Your tune-up is on."
                + small, "ok")
    if has_prev:
        return (f"This round didn't beat your current tune-up ({new:.0%} vs {prev:.0%} "
                f"{where[0].lower() + where[1:]}), so your current one stays on.", "info")
    return (f"No measurable improvement yet ({base:.0%} → {new:.0%} {where[0].lower() + where[1:]}), "
            "so it stays off. Recording more sentences can help: Settings → Advanced.", "info")


def tune_saved_meta() -> Optional[dict]:
    """The saved tune-up's adapter.json, read without importing torch."""
    import json
    from pathlib import Path
    p = Path(config.USER_DATA_DIR) / "adapter" / "adapter.json"
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        return None


def make_tune_session(items: list[tuple[str, str]], root=None):
    """A recorder.Session over exactly these sentences, one silent take each, saved locally with
    consent_version "local-only" (never exported). Reuses recorder.py's capture + quality check."""
    from lippy import contrib, recorder

    class TuneSession(recorder.Session):
        def __init__(self):
            self._items = [contrib.PlanItem(i, contrib.normalize_text(t), TUNE_CONDITION)
                           for i, t in items]
            self.shown = dict(items)
            super().__init__(root=root, n_sentences=max(1, len(items)), sentences=[], local=True)

        def _load_plan(self):
            self.plan = list(self._items)
            self.index = contrib.next_index(self.plan, self.done())

        def record_more(self):
            pass

        def keep(self):
            if not self.can_keep() or self.current is None:
                return None
            mouths, mask, q = self.pending
            p = contrib.save_clip(self.speaker_id, self.current, mouths, mask, q, self.root,
                                  require_consent=False,
                                  extra={"consent_version": contrib.LOCAL_ONLY_VERSION,
                                         "source": "setup"})
            self.pending = None
            self._history.append(self.index)
            self._advance()
            return p

    return TuneSession()


def recorded_tune_clips(root=None) -> int:
    """Clips the tune-up can train on now (every local speaker's clips, like adapter.load_samples)."""
    from pathlib import Path
    d = Path(root) if root is not None else Path(config.USER_DATA_DIR) / "contrib"
    if not d.is_dir():
        return 0
    return sum(1 for p in d.glob("spk-*/clips/*.npz") if p.with_suffix(".json").exists())


def apply_org(name: str, app=None) -> None:
    """Team step: persist and switch the org profile now (lippy/org.py reads config.ORG on every call)."""
    name = (name or "").strip()
    settings.set("org", name)
    config.ORG = name
    log = getattr(app, "_log", None)
    try:
        from lippy.org import load_org
        org = load_org()
        if callable(log):
            log(f"org profile: {org.org_name or '(generic)'} (set up)")
    except Exception as e:  # noqa: BLE001
        if callable(log):
            log(f"org profile failed to load: {e!r}")


def restart_command(bundle_path: Optional[str], argv: list[str]) -> list[str]:
    """How to relaunch: a new instance of the .app (after this one has quit), else the dev module."""
    if bundle_path and bundle_path.endswith(".app"):
        return ["/bin/sh", "-c", 'sleep 1; /usr/bin/open -n "$0"', bundle_path]
    return ["/bin/sh", "-c", 'sleep 1; exec "$@"', "lippy", sys.executable, "-m", "lippy.app", *argv]


def restart_app(app=None) -> None:
    """Relaunch Lippy (new instance once this one has quit), then quit. Used after granting
    Accessibility / Input Monitoring, which only take effect in a fresh process."""
    bundle = None
    try:
        from Foundation import NSBundle
        p = str(NSBundle.mainBundle().bundlePath() or "")
        bundle = p if p.endswith(".app") else None
    except Exception:  # noqa: BLE001
        pass
    cmd = restart_command(bundle, sys.argv[1:])
    log = getattr(app, "_log", None)
    if callable(log):
        log("restarting Lippy to apply new permissions")
    try:
        subprocess.Popen(cmd, start_new_session=True, stdin=subprocess.DEVNULL)
    except Exception as e:  # noqa: BLE001
        if callable(log):
            log(f"restart failed: {e!r}")
        return
    from AppKit import NSApplication
    NSApplication.sharedApplication().terminate_(None)


LEARN_FALLBACK = ("Lippy also keeps getting better as you use it: it saves the mouth movements of "
                  "dictations you paste, on this Mac only. You can turn this off in Settings → Advanced.")
TUNE_LATER = ("You can do or redo this any time from Settings → Advanced → Tune Lippy to my lips, "
              "or from the tune card in the Home window.")


def learn_disclosure() -> str:
    """One line on learning from everyday use (lippy/learn.py when this build has it)."""
    try:
        from lippy import learn
        fn = getattr(learn, "disclosure_text", None)
        text = fn() if callable(fn) else fn
        if isinstance(text, str) and text.strip():
            return " ".join(text.split())
    except Exception:  # noqa: BLE001
        pass
    return LEARN_FALLBACK


# ---------------------------------------------------------------- Tune: background run
# Module level, so a tune-up started here outlives the step and the window (the user can click
# Next / Finish while it trains).
_tune_run: dict = {"training": False, "progress": 0.0, "message": "", "outcome": None}


def tune_started_or_done() -> bool:
    """A tune-up is training now, or one has finished (a saved adapter.json, on or off)."""
    return bool(_tune_run.get("training")) or _tune_run.get("outcome") is not None \
        or tune_saved_meta() is not None


def done_tune_text() -> tuple[str, str]:
    """The Done screen's line about the tune-up: (text, tone)."""
    if _tune_run.get("training"):
        return ("Your tune-up is still training. Lippy will tell you the result when it's done.",
                "info")
    outcome = _tune_run.get("outcome")
    if outcome is None:
        outcome = tune_saved_meta()
    if outcome is not None:
        return tune_result_text(outcome)
    return ("You skipped tuning, so Lippy will be noticeably less accurate until you do it.", "warn")


def start_tune(app, tune_fn: Optional[Callable] = None) -> bool:
    """Start adapter.tune() in the background (torch is imported off the main thread). Progress
    and the outcome land in _tune_run, on the bus ("tune", like the Home window's Tune now), and,
    when it finishes, in a short pill message with the user's own measured result."""
    if _tune_run.get("training"):
        return False
    _tune_run.update(training=True, progress=0.0, message="Starting…", outcome=None)
    try:
        settings.set("tune_skipped", False)
    except Exception:  # noqa: BLE001
        pass

    def prog(f, msg):
        _tune_run.update(progress=float(f), message=str(msg or ""))
        try:
            from lippy import bus
            bus.publish("tune", progress=round(float(f), 3), message=msg)
        except Exception:  # noqa: BLE001
            pass

    def done(res):
        _tune_run.update(training=False, outcome=res,
                         progress=0.0 if isinstance(res, BaseException) else 1.0)
        text, _tone = tune_result_text(res)
        try:
            from lippy import bus
            bus.publish("tune", progress=_tune_run["progress"], message=text, done=True,
                        improved=bool(getattr(res, "improved", False)))
        except Exception:  # noqa: BLE001
            pass
        announce = getattr(app, "announce", None)
        if callable(announce) and not is_open():
            title = ("Your tune-up is ready" if getattr(res, "improved", False) else
                     "Tune-up finished" if not isinstance(res, BaseException) else
                     "Tune-up didn't finish")
            try:
                from PyObjCTools import AppHelper
                AppHelper.callAfter(announce, title, text)
            except Exception:  # noqa: BLE001
                pass

    def work():
        try:
            if tune_fn is None:
                from lippy import adapter
                fn = adapter.tune
            else:
                fn = tune_fn
            fn(app, on_progress=prog, on_done=done)
        except Exception as e:  # noqa: BLE001
            done(e)
    threading.Thread(target=work, name="lippy-setup-tune", daemon=True).start()
    return True


# =========================================================================== window
_controller = None


def show(app, step: Optional[str] = None) -> None:
    """Open the setup window (main thread). Safe to call again: brings it forward / jumps."""
    global _controller
    step = STEP_ALIASES.get(step, step)
    if _controller is None:
        _controller = _Onboarding(app)
    _controller.open(step if step in STEPS else first_step())


def is_open() -> bool:
    return _controller is not None and _controller.is_visible()


def _objc_classes():
    """NSObject subclasses for button targets / the window delegate, defined once on first use."""
    g = globals()
    if "_Action" in g:
        return g["_Action"], g["_WinDelegate"]
    from Foundation import NSObject

    class _LippyOnbAction(NSObject):
        fn = None

        def fire_(self, sender):
            if self.fn is not None:
                try:
                    self.fn()
                except Exception as e:  # noqa: BLE001
                    print(f"[onboarding] action failed: {e!r}", file=sys.stderr, flush=True)

    class _LippyOnbWinDelegate(NSObject):
        owner = None

        def windowWillClose_(self, note):
            if self.owner is not None:
                self.owner._closed()

    g["_Action"], g["_WinDelegate"] = _LippyOnbAction, _LippyOnbWinDelegate
    return _LippyOnbAction, _LippyOnbWinDelegate


def _ensure_edit_menu(ns_app) -> None:
    """Accessory apps have no Edit menu, so ⌘V does nothing in text fields; add a hidden one."""
    try:
        from AppKit import NSMenu, NSMenuItem
        main = ns_app.mainMenu()
        if main is not None and main.itemWithTitle_("Edit") is not None:
            return
        main = main or NSMenu.alloc().init()
        edit = NSMenu.alloc().initWithTitle_("Edit")
        for title, sel, key in (("Cut", "cut:", "x"), ("Copy", "copy:", "c"),
                                ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a"),
                                ("Undo", "undo:", "z")):
            edit.addItem_(NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, sel, key))
        holder = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Edit", None, "")
        holder.setSubmenu_(edit)
        main.addItem_(holder)
        ns_app.setMainMenu_(main)
    except Exception:  # noqa: BLE001
        pass


class _Onboarding:
    def __init__(self, app):
        from AppKit import (NSBackingStoreBuffered, NSMakeRect, NSWindow, NSWindowStyleMaskClosable,
                            NSWindowStyleMaskMiniaturizable, NSWindowStyleMaskTitled, NSView)
        Action, Delegate = _objc_classes()
        self.app = app
        self.step = "welcome"
        self._targets: list = []          # keep button targets alive
        self._timers: list = []
        self._on_leave: list[Callable[[], None]] = []
        self._perm_start: dict = {}
        self._needs_restart = False
        self._asked: set[str] = set()
        self._automation_state: Optional[str] = None
        self._try: Optional[TryFlow] = None           # Try it progress (kept across Back / Next)
        self._try_sent_lines: list[str] = []
        self._tune_view: Optional[str] = None         # Tune: intro / record / train
        self._tune_session = None                     # make_tune_session(...) for the chosen profile
        self._tune_session_profile: Optional[str] = None
        self._tune_listener = None
        self._tune_advance_at: Optional[float] = None

        self.win = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, W, H),
            NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable,
            NSBackingStoreBuffered, False)
        self.win.setTitle_("Set up Lippy")
        self.win.setReleasedWhenClosed_(False)
        self.delegate = Delegate.alloc().init()
        self.delegate.owner = self
        self.win.setDelegate_(self.delegate)
        root = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, W, H))
        self.win.setContentView_(root)
        self.root = root
        self.body = NSView.alloc().initWithFrame_(NSMakeRect(0, BAR_H, W, H - BAR_H))
        root.addSubview_(self.body)
        self._build_bar()

    # ------------------------------------------------------------------ chrome
    def _button(self, title, fn, x=0, y=0, w=None, default=False, parent=None):
        from AppKit import NSButton, NSMakeRect
        Action, _ = _objc_classes()
        t = Action.alloc().init()
        t.fn = fn
        self._targets.append(t)
        b = NSButton.buttonWithTitle_target_action_(title, t, "fire:")
        b.sizeToFit()
        bw = max(w or 0, b.frame().size.width + 16)
        b.setFrame_(NSMakeRect(x, y, bw, 32))
        if default:
            b.setKeyEquivalent_("\r")
        (parent or self.body).addSubview_(b)
        return b

    def _build_bar(self):
        from AppKit import NSBox, NSMakeRect, NSTextAlignmentCenter
        sep = NSBox.alloc().initWithFrame_(NSMakeRect(0, BAR_H - 1, W, 1))
        sep.setBoxType_(2)  # NSBoxSeparator
        self.root.addSubview_(sep)
        self.back = self._button("Back", self._go_back, 20, 14, 90, parent=self.root)
        self.next = self._button("Next", self._go_next, W - 20 - 170, 14, 170, default=True,
                                 parent=self.root)
        self.dots = self._text_at(self.root, "", 160, 20, W - 320, 13, align=NSTextAlignmentCenter)

    def _text_at(self, parent, s, x, y, w, size=13, weight=0.0, color=None, align=None):
        from AppKit import NSFont, NSMakeRect, NSTextField
        f = NSTextField.labelWithString_(s)
        f.setFont_(NSFont.systemFontOfSize_weight_(size, weight))
        if color is not None:
            f.setTextColor_(color)
        if align is not None:
            f.setAlignment_(align)
        f.setFrame_(NSMakeRect(x, y, w, math.ceil(size * 1.5)))
        parent.addSubview_(f)
        return f

    def _update_bar(self):
        from AppKit import (NSAttributedString, NSColor, NSFont, NSFontAttributeName,
                            NSForegroundColorAttributeName, NSMutableAttributedString,
                            NSMutableParagraphStyle, NSParagraphStyleAttributeName, NSTextAlignmentCenter)
        i = STEPS.index(self.step)
        ps = NSMutableParagraphStyle.alloc().init()
        ps.setAlignment_(NSTextAlignmentCenter)
        a = NSMutableAttributedString.alloc().init()
        for j, _ in enumerate(STEPS):
            c = NSColor.controlAccentColor() if j == i else NSColor.tertiaryLabelColor()
            a.appendAttributedString_(NSAttributedString.alloc().initWithString_attributes_(
                ("●" if j <= i else "○") + ("   " if j < len(STEPS) - 1 else ""),
                {NSForegroundColorAttributeName: c, NSFontAttributeName: NSFont.systemFontOfSize_(11),
                 NSParagraphStyleAttributeName: ps}))
        self.dots.setAttributedStringValue_(a)
        self.back.setHidden_(i == 0)
        title = {"welcome": "Agree & Continue", "done": "Start using Lippy"}.get(self.step, "Next")
        if self.step == "welcome" and settings.get("model_notice_accepted"):
            title = "Continue"
        if self.step == "tune" and not tune_started_or_done():
            title = "Skip for now"
        self.next.setTitle_(title)

    # ------------------------------------------------------------------ lifecycle
    def is_visible(self) -> bool:
        try:
            return bool(self.win.isVisible())
        except Exception:  # noqa: BLE001
            return False

    def open(self, step: str):
        from AppKit import NSApplication
        ns = NSApplication.sharedApplication()
        _ensure_edit_menu(ns)
        from lippy import dock
        dock.want("onboarding", True)           # Regular while the window is up: Dock + ⌘-Tab
        if not self.is_visible():
            self._perm_start = _perm_status()
            self.win.center()
        self.go(step)
        self.win.makeKeyAndOrderFront_(None)
        ns.activateIgnoringOtherApps_(True)

    def _closed(self):
        self._leave_step()
        from lippy import dock
        dock.want("onboarding", False)          # back to menu-bar only (unless Home is open)

    def close(self):
        self.win.close()

    def go(self, step: str):
        self._leave_step()
        step = STEP_ALIASES.get(step, step) or "welcome"
        self.step = step
        if not settings.get("onboarding_done"):
            settings.set("onboarding_step", step)
        for v in list(self.body.subviews()):
            v.removeFromSuperview()
        self._y = H - BAR_H - 36
        getattr(self, f"_step_{step}")()
        self._update_bar()

    def _leave_step(self):
        for t in self._timers:
            try:
                t.invalidate()
            except Exception:  # noqa: BLE001
                pass
        self._timers = []
        for fn in self._on_leave:
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass
        self._on_leave = []

    def _go_back(self):
        i = STEPS.index(self.step)
        if i > 0:
            self.go(STEPS[i - 1])

    def _go_next(self):
        if self.step == "welcome":
            accept = getattr(self.app, "accept_model_notice", None)
            if callable(accept):
                accept()
            else:
                settings.set("model_notice_accepted", True)
        if self.step == "done":
            settings.update(onboarding_done=True, onboarding_step="")
            self.close()
            return
        if self.step == "tune" and not tune_started_or_done():
            settings.set("tune_skipped", True)       # Done and the Home checklist remind them
        i = STEPS.index(self.step)
        self.go(STEPS[i + 1])

    def _timer(self, interval, fn):
        from AppKit import NSTimer

        def tick(_t):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                print(f"[onboarding] timer failed: {e!r}", file=sys.stderr, flush=True)
        t = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(interval, True, tick)
        self._timers.append(t)
        return t

    # ------------------------------------------------------------------ flow layout helpers
    def _title(self, s, sub=None):
        self._para(s, 24, 0.4, gap=6)
        if sub:
            from AppKit import NSColor
            self._para(sub, 13, 0.0, NSColor.secondaryLabelColor(), gap=16)

    def _para(self, s, size=13, weight=0.0, color=None, gap=10, x=MARGIN, w=None):
        from AppKit import NSFont, NSMakeRect, NSTextField
        w = w or (W - x - MARGIN)
        f = NSTextField.wrappingLabelWithString_(s)
        f.setFont_(NSFont.systemFontOfSize_weight_(size, weight))
        f.setSelectable_(False)
        if color is not None:
            f.setTextColor_(color)
        f.setPreferredMaxLayoutWidth_(w)
        h = math.ceil(f.cell().cellSizeForBounds_(NSMakeRect(0, 0, w, 10000)).height)
        self._y -= h
        f.setFrame_(NSMakeRect(x, self._y, w, h))
        self.body.addSubview_(f)
        self._y -= gap
        return f

    def _box(self, h, gap=12):
        """A rounded, tinted panel spanning the content width; returns (box, rect top y)."""
        from AppKit import NSBox, NSColor, NSMakeRect
        self._y -= h
        b = NSBox.alloc().initWithFrame_(NSMakeRect(MARGIN - 6, self._y, W - 2 * MARGIN + 12, h))
        b.setBoxType_(4)              # NSBoxCustom
        b.setBorderWidth_(0)
        b.setCornerRadius_(10)
        b.setFillColor_(NSColor.labelColor().colorWithAlphaComponent_(0.05))
        b.setTitlePosition_(0)        # no title
        self.body.addSubview_(b)
        self._y -= gap
        return b

    # ------------------------------------------------------------------ 1. welcome
    def _step_welcome(self):
        from AppKit import NSColor
        self._title("Welcome to Lippy", "Mouth it. Lippy types it.")
        self._para(f"Hold {hotkey_label()} and silently mouth what you want to type, facing your "
                   "camera. Let go, and Lippy reads your lips, tidies the words up with Claude and "
                   "pastes them wherever you're typing.", 14)
        self._para("🔒  Private by design", 13, 0.3, gap=4)
        self._para("Video never leaves your Mac: the lip reading runs on this computer. Only the "
                   "guessed words are sent to Claude, with your own API key.",
                   12, 0.0, NSColor.secondaryLabelColor(), gap=16)
        self._para("Model licence", 13, 0.3, gap=4)
        self._para(model_notice_text(), 12, 0.0, NSColor.secondaryLabelColor(), gap=12)
        if not os.path.exists(str(config.VSR_CKPT)):
            self._para(f"The model ({config.VSR_CKPT_SIZE / 1e9:.1f} GB) downloads in the background "
                       "while you finish setting up.", 12, 0.0, NSColor.tertiaryLabelColor())

    # ------------------------------------------------------------------ 2. permissions
    def _step_permissions(self):
        from AppKit import NSColor, NSFont, NSMakeRect, NSTextField
        self._title("Permissions", "Lippy needs three macOS permissions. Click Grant, then switch "
                                   "Lippy on in System Settings and come back here.")
        rows = [
            ("camera", "Camera", "To see your lips. Video stays on this Mac."),
            ("accessibility", "Accessibility", "To paste the text into the app you're using."),
            ("input_monitoring", "Input Monitoring", f"To notice when you hold {hotkey_label()}."),
        ]
        self._perm_rows = {}
        row_h = 52
        for kind, name, why in rows:
            self._y -= row_h
            y = self._y
            mark = NSTextField.labelWithString_("–")
            mark.setFont_(NSFont.systemFontOfSize_weight_(20, 0.5))
            mark.setFrame_(NSMakeRect(MARGIN, y + 14, 28, 26))
            self.body.addSubview_(mark)
            t = NSTextField.labelWithString_(name)
            t.setFont_(NSFont.systemFontOfSize_weight_(14, 0.5))
            t.setFrame_(NSMakeRect(MARGIN + 34, y + 24, 340, 20))
            self.body.addSubview_(t)
            d = NSTextField.labelWithString_(why)
            d.setFont_(NSFont.systemFontOfSize_(12))
            d.setTextColor_(NSColor.secondaryLabelColor())
            d.setFrame_(NSMakeRect(MARGIN + 34, y + 6, 380, 18))
            self.body.addSubview_(d)
            b = self._button("Grant", lambda k=kind: self._grant(k), W - MARGIN - 130, y + 10, 130)
            self._perm_rows[kind] = (mark, b)
            if kind == "input_monitoring":
                # macOS often doesn't list the app by itself here (e.g. after a reinstall or a new
                # signature), so say how to add it by hand.
                self._y -= 26
                hy = self._y
                self.im_hint = NSTextField.labelWithString_("Don't see Lippy in the list? Click + and "
                                                           "choose Lippy from Applications.")
                self.im_hint.setFont_(NSFont.systemFontOfSize_(11))
                self.im_hint.setTextColor_(NSColor.secondaryLabelColor())
                self.im_hint.setFrame_(NSMakeRect(MARGIN + 34, hy + 6, 330, 16))
                self.body.addSubview_(self.im_hint)
                self.im_hint_btn = self._button("Show in Finder", _reveal_app_in_finder,
                                                W - MARGIN - 130, hy + 2, 130)
        # optional: browser automation (tab titles pick the writing style for Gmail / Slack / ...)
        self._y -= 44
        y = self._y
        t = NSTextField.labelWithString_("Browser tabs (optional)")
        t.setFont_(NSFont.systemFontOfSize_weight_(13, 0.5))
        t.setFrame_(NSMakeRect(MARGIN + 34, y + 20, 340, 18))
        self.body.addSubview_(t)
        self.auto_note = NSTextField.labelWithString_("Lets Lippy write emails like emails in Gmail, "
                                                      "chat like chat in Slack.")
        self.auto_note.setFont_(NSFont.systemFontOfSize_(12))
        self.auto_note.setTextColor_(NSColor.secondaryLabelColor())
        self.auto_note.setFrame_(NSMakeRect(MARGIN + 34, y + 2, 420, 18))
        self.body.addSubview_(self.auto_note)
        self.auto_btn = self._button("Allow", self._ask_automation, W - MARGIN - 130, y + 4, 130)
        self._y -= 14
        self.restart_note = self._para("Accessibility and Input Monitoring start working after Lippy "
                                       "restarts.", 12, 0.0, NSColor.systemOrangeColor(), gap=6)
        self.restart_btn = self._button("Restart Lippy", lambda: restart_app(self.app), MARGIN, self._y - 32, 150)
        if not (config.IS_BUNDLE or os.environ.get("LIPPY_APP_BUNDLE") == "1"):
            self._y -= 40
            self._para("(Running from a terminal: these permissions belong to your terminal app.)",
                       11, 0.0, NSColor.tertiaryLabelColor())
        self._refresh_perms()
        self._timer(1.0, self._refresh_perms)

    def _refresh_perms(self):
        from AppKit import NSColor
        st = _perm_status()
        for kind, (mark, btn) in self._perm_rows.items():
            v = st.get(kind)
            if v is True:
                mark.setStringValue_("✓")
                mark.setTextColor_(NSColor.systemGreenColor())
                btn.setHidden_(True)
            else:
                mark.setStringValue_("✗" if v is False else "–")
                mark.setTextColor_(NSColor.systemRedColor() if v is False else NSColor.tertiaryLabelColor())
                btn.setHidden_(False)
                btn.setTitle_("Open Settings" if (v is False or kind in self._asked) else "Grant")
            if kind in RESTART_KINDS and v is True and self._perm_start.get(kind) is not True:
                self._needs_restart = True
        im_ok = st.get("input_monitoring") is True
        if getattr(self, "im_hint", None) is not None:
            self.im_hint.setHidden_(im_ok)
            self.im_hint_btn.setHidden_(im_ok)
        # accessibility is what the running process sees; input monitoring's event tap needs a relaunch
        self.restart_note.setHidden_(not self._needs_restart)
        self.restart_btn.setHidden_(not self._needs_restart)
        if self._automation_state == "ok":
            self.auto_btn.setHidden_(True)
            self.auto_note.setStringValue_("✓ Browser access allowed.")
        elif self._automation_state == "none":
            self.auto_note.setStringValue_("Open Chrome, Safari or Arc, then click Allow.")
        elif self._automation_state == "denied":
            self.auto_note.setStringValue_("Not allowed. You can change it in System Settings → Automation.")
            self.auto_btn.setTitle_("Open Settings")
        elif self._automation_state == "asking":
            self.auto_note.setStringValue_("Answer the macOS prompt(s)…")

    def _grant(self, kind):
        from lippy import permissions
        st = permissions.status().get(kind)
        if kind == "camera":
            if st is None and kind not in self._asked:
                self._asked.add(kind)
                req = getattr(self.app, "request_camera_async", None)
                if callable(req):
                    req(on_done=lambda ok: self._refresh_perms())
                else:
                    permissions.request_camera(timeout=0.1)
            else:
                permissions.open_settings("camera")
        elif kind == "accessibility":
            if kind not in self._asked:
                self._asked.add(kind)
                permissions.request_accessibility()     # adds Lippy to the list + system prompt
            else:
                permissions.open_settings("accessibility")
        elif kind == "input_monitoring":
            if kind not in self._asked and st is None:
                self._asked.add(kind)
                permissions.request_input_monitoring()
            else:
                self._asked.add(kind)
                try:
                    permissions.request_input_monitoring()   # (re)registers Lippy for the list
                except Exception:  # noqa: BLE001
                    pass
                permissions.open_settings("input_monitoring")
        self._refresh_perms()

    def _ask_automation(self):
        from lippy import permissions
        if self._automation_state == "denied":
            permissions.open_settings("automation")
            return
        try:
            from AppKit import NSRunningApplication
            running = [b for b in BROWSERS
                       if NSRunningApplication.runningApplicationsWithBundleIdentifier_(b)]
        except Exception:  # noqa: BLE001
            running = []
        if not running:
            self._automation_state = "none"
            self._refresh_perms()
            return
        self._automation_state = "asking"
        self._refresh_perms()

        def work():
            ok = True
            for b in running:
                # Same kind of Apple Event lippy/context.py sends, so the prompt appears now and not
                # in the middle of a dictation. Only browsers already running (never launches one).
                script = f'tell application id "{b}" to count windows'
                try:
                    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True,
                                       timeout=120)
                    ok = ok and r.returncode == 0
                except Exception:  # noqa: BLE001
                    ok = False
            self._automation_state = "ok" if ok else "denied"
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------ 3. key
    def _step_key(self):
        from AppKit import NSColor, NSMakeRect, NSSecureTextField
        self._title("Connect Claude", "Lippy's lip reading is rough on its own; Claude turns it into "
                                      "the sentence you meant.")
        self._para("Paste your own Anthropic API key. It's stored only on this Mac, readable only by "
                   "you, and used only to call Claude. " + COST_NOTE, 13)
        link = self._button("Get a key at console.anthropic.com  ↗", lambda: _open_url(KEYS_URL),
                            MARGIN - 6, self._y - 30)
        link.setBordered_(False)
        link.setContentTintColor_(NSColor.linkColor())
        self._y -= 48
        self._y -= 28
        field = NSSecureTextField.alloc().initWithFrame_(NSMakeRect(MARGIN, self._y, 360, 26))
        field.setPlaceholderString_("sk-ant-…   (⌘V to paste)")
        self.body.addSubview_(field)
        self.key_field = field
        self._button("Paste", self._paste_key, MARGIN + 370, self._y - 3, 70)
        self.test_btn = self._button("Test & Save", self._test_key, MARGIN + 446, self._y - 3, 110)
        self._y -= 16
        self.key_status = self._para(" ", 13, 0.0, NSColor.secondaryLabelColor())
        if _has_key():
            self._set_key_status("✓ A key is saved. Paste a new one to replace it.", "ok")
        self.win.makeFirstResponder_(field)

    def _set_key_status(self, text, tone="info"):
        from AppKit import NSColor
        c = {"ok": NSColor.systemGreenColor(), "bad": NSColor.systemRedColor(),
             "info": NSColor.secondaryLabelColor()}[tone]
        self.key_status.setStringValue_(text)
        self.key_status.setTextColor_(c)

    def _paste_key(self):
        from AppKit import NSPasteboard, NSPasteboardTypeString
        clip = NSPasteboard.generalPasteboard().stringForType_(NSPasteboardTypeString)
        self.key_field.setStringValue_(str(clip or "").strip())
        self._test_key()

    def _test_key(self):
        key = str(self.key_field.stringValue() or "").strip()
        if not key:
            self._set_key_status("Paste your key first (it starts with sk-ant-).", "bad")
            return
        if not key.startswith("sk-ant-"):
            self._set_key_status("That doesn't look like a Claude API key (it should start with sk-ant-).",
                                 "bad")
            return
        self._set_key_status("Checking with Claude…")
        self.test_btn.setEnabled_(False)

        def work():
            ok, msg = check_key(key)
            from PyObjCTools import AppHelper
            AppHelper.callAfter(self._key_checked, key, ok, msg)
        threading.Thread(target=work, daemon=True).start()

    def _key_checked(self, key, ok, msg):
        self.test_btn.setEnabled_(True)
        if not ok:
            self._set_key_status(f"{msg.title}. {msg.detail}", "bad")
            return
        try:
            save_key(key)
        except Exception as e:  # noqa: BLE001
            self._set_key_status(f"Couldn't save the key: {e}", "bad")
            return
        self.key_field.setStringValue_("")
        if msg is not None:     # soft warning: key fine, Claude busy right now
            self._set_key_status(f"✓ Key saved. {msg.title}; {msg.detail[0].lower()}{msg.detail[1:]}", "ok")
        else:
            self._set_key_status("✓ Key works and is saved.", "ok")

    # ------------------------------------------------------------------ 4. camera check
    def _step_camera_check(self):
        from AppKit import NSMakeRect
        from lippy import camera_check
        self._title("Camera check", "Sit as you normally would. Your whole mouth should be clearly "
                                    "visible and lit from the front.")
        h = self._y - 14
        pw = min(W - 2 * MARGIN, int(h * 1.2))
        view = camera_check.make_preview_view(self.app, NSMakeRect((W - pw) / 2, 10, pw, h))
        self.body.addSubview_(view)
        self._on_leave.append(lambda: view.stop())

    # ------------------------------------------------------------------ shared bits
    def _panel(self, x, y, w, h, fill=None, radius=10, border=None, parent=None):
        """A rounded box at an absolute rect (fill / border: NSColor or None)."""
        from AppKit import NSBox, NSMakeRect
        b = NSBox.alloc().initWithFrame_(NSMakeRect(x, y, w, h))
        b.setBoxType_(4)              # NSBoxCustom
        b.setTitlePosition_(0)
        b.setCornerRadius_(radius)
        b.setBorderWidth_(1 if border is not None else 0)
        if border is not None:
            b.setBorderColor_(border)
        if fill is not None:
            b.setFillColor_(fill)
        else:
            from AppKit import NSColor
            b.setFillColor_(NSColor.clearColor())
        (parent or self.body).addSubview_(b)
        return b

    def _label(self, s, x, y, w, h, size=13, weight=0.0, color=None, align=None, parent=None,
               wrap=False):
        from AppKit import NSFont, NSMakeRect, NSTextField
        f = NSTextField.wrappingLabelWithString_(s) if wrap else NSTextField.labelWithString_(s)
        f.setFont_(NSFont.systemFontOfSize_weight_(size, weight))
        f.setSelectable_(False)
        if color is not None:
            f.setTextColor_(color)
        if align is not None:
            f.setAlignment_(align)
        f.setFrame_(NSMakeRect(x, y, w, h))
        (parent or self.body).addSubview_(f)
        return f

    def _model_status(self) -> tuple[bool, str, Optional[float]]:
        """(lip model ready to dictate, why not, download fraction or None)."""
        ok, why = self._practice_ready()
        p = getattr(self.app, "model_progress", None)
        downloading = (p is not None and p < 1.0 and not ok)
        return ok, why, (p if downloading else None)

    def _app_state(self) -> str:
        st = getattr(self.app, "state", None)
        return str(getattr(st, "value", st or ""))

    def _make_bar(self, x, y, w, h=12):
        from AppKit import NSMakeRect, NSProgressIndicator
        bar = NSProgressIndicator.alloc().initWithFrame_(NSMakeRect(x, y, w, h))
        bar.setStyle_(0)
        bar.setIndeterminate_(False)
        bar.setMinValue_(0.0)
        bar.setMaxValue_(1.0)
        self.body.addSubview_(bar)
        return bar

    def _keep_pill_visible(self):
        """Move the window up if it would sit over the pill's preview at the bottom of the screen."""
        try:
            vf = self.win.screen().visibleFrame()
            f = self.win.frame()
            lowest = vf.origin.y + 250
            if f.origin.y < lowest:
                top = vf.origin.y + vf.size.height
                y = min(lowest, top - f.size.height)
                self.win.setFrameOrigin_((f.origin.x, max(vf.origin.y, y)))
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ 5. try it
    # Top to bottom: title, the pretend chat (with "1 of 3 ●○○" in its header), the sentence to mouth,
    # a compact four-step strip (hold → mouth → let go → nod, the current one lit), one hint line
    # (or the feedback), the buttons, and at the very bottom the model download / arrow to the pill.
    # Everything sits in its own row: nothing overlaps whatever the state (tests/test_onboarding.py).
    TRY_CARD_H = 120
    TRY_STRIP_H = 26
    TRY_HINT_LINES = 3
    TRY_BTN_Y = 64
    TRY_STATUS_Y = 34

    def _step_try(self):
        from AppKit import NSColor, NSFont, NSLineBreakByTruncatingTail, NSMakeRect, NSTextAlignmentCenter
        if self._try is None:
            self._try = TryFlow()
        tr = self._try
        self._title("Try it", "Lippy types wherever your cursor is. Here, into this pretend chat: "
                              "nothing is sent.")
        cw = W - 2 * MARGIN
        # --- the pretend chat window; its parts live inside the card
        ch = self.TRY_CARD_H
        self._y -= ch
        card = self._panel(MARGIN, self._y, cw, ch, NSColor.textBackgroundColor(), 12,
                           NSColor.separatorColor())
        card.setContentViewMargins_((0, 0))
        inner = card.contentView()
        iw, ih = inner.frame().size.width, inner.frame().size.height
        head_h = 32
        self._label("#  general", 14, ih - head_h + 8, 200, 18, 13, 0.6, parent=inner)
        self.try_dots = self._label("", iw - 14 - 140, ih - head_h + 8, 140, 18, 12,
                                    color=NSColor.secondaryLabelColor(), align=2, parent=inner)
        sep = self._panel(0, ih - head_h, iw, 1, NSColor.separatorColor(), 0, parent=inner)
        sep.setBorderWidth_(0)
        comp_h, comp_pad = 32, 10
        # sent messages (the last two), between the header and the composer
        sent_y = comp_pad + comp_h + 4
        self.try_sent = self._label("", 14, sent_y, iw - 28, ih - head_h - 4 - sent_y, 13,
                                    color=NSColor.secondaryLabelColor(), parent=inner, wrap=True)
        self.try_sent.setMaximumNumberOfLines_(2)
        # composer: text (+ caret) on the left, the celebration and ✓ on the right
        comp = self._panel(comp_pad, comp_pad, iw - 2 * comp_pad, comp_h,
                           NSColor.controlBackgroundColor(), 8, NSColor.separatorColor(), parent=inner)
        comp.setContentViewMargins_((0, 0))
        cv = comp.contentView()
        cvw, cvh = cv.frame().size.width, cv.frame().size.height
        right_w = 120
        self.try_field = self._label("", 12, (cvh - 20) / 2, cvw - 24 - right_w, 20, 14,
                                     color=NSColor.labelColor(), parent=cv)
        self.try_field.setLineBreakMode_(NSLineBreakByTruncatingTail)
        self.try_caret = self._panel(12, (cvh - 18) / 2, 2, 18, NSColor.controlAccentColor(), 1,
                                     parent=cv)
        self.try_check = self._label("", cvw - 10 - 22, (cvh - 22) / 2, 22, 22, 16, 0.6,
                                     color=NSColor.systemGreenColor(), align=NSTextAlignmentCenter,
                                     parent=cv)
        self.try_party = self._label("", cvw - 10 - 22 - 4 - 90, (cvh - 20) / 2, 90, 20, 13, 0.5,
                                     color=NSColor.systemGreenColor(), align=2, parent=cv)
        self.try_party.setAlphaValue_(0.0)
        self._y -= 22
        # --- the sentence to mouth: a small caption over it, big and centred
        self.try_caption = self._label("Silently mouth", MARGIN, self._y - 16, cw, 16, 12,
                                       color=NSColor.secondaryLabelColor(), align=NSTextAlignmentCenter)
        self._y -= 16 + 2
        big = NSFont.systemFontOfSize_weight_(24, 0.3)
        self.try_sentence = self._label("", MARGIN, 0, cw, 10, 24, 0.3, align=NSTextAlignmentCenter,
                                        wrap=True)
        sh = 0
        for s in list(tr.sentences) + ["✓  All done"]:
            self.try_sentence.setStringValue_(s)
            sh = max(sh, self.try_sentence.cell().cellSizeForBounds_(NSMakeRect(0, 0, cw, 10000)).height)
        sh = math.ceil(sh)
        self._y -= sh
        self.try_sentence.setFrame_(NSMakeRect(MARGIN, self._y, cw, sh))
        self.try_sentence.setFont_(big)
        self._y -= 16
        # --- the four steps, one lit at a time
        n_steps, gap = 4, 8
        pw = (cw - gap * (n_steps - 1)) / n_steps
        self._y -= self.TRY_STRIP_H
        self.try_rows = {}
        for k in range(1, n_steps + 1):
            x = MARGIN + (k - 1) * (pw + gap)
            bg = self._panel(x, self._y, pw, self.TRY_STRIP_H, None, self.TRY_STRIP_H / 2)
            bg.setContentViewMargins_((0, 0))
            text = self._label("", 8, (self.TRY_STRIP_H - 17) / 2, pw - 16, 17, 12,
                               align=NSTextAlignmentCenter, parent=bg.contentView())
            text.setLineBreakMode_(NSLineBreakByTruncatingTail)
            self.try_rows[k] = (bg, text)
        self._y -= 14
        # --- one hint line (or the feedback); room for three lines of the longest message
        hh = math.ceil(NSFont.systemFontOfSize_(13).boundingRectForFont().size.height
                       * self.TRY_HINT_LINES) + 2
        hh = min(hh, int(self._y - (self.TRY_BTN_Y + 32 + 10)))
        self._y -= hh
        self.try_feedback = self._label("", MARGIN, self._y, cw, hh, 13, wrap=True,
                                        align=NSTextAlignmentCenter)
        self.try_feedback.setMaximumNumberOfLines_(self.TRY_HINT_LINES)
        # --- buttons (centred together in _try_render)
        by = self.TRY_BTN_Y
        self.try_retry = self._button("Try again", self._try_retry, 0, by, 120)
        self.try_btn = self._button("Start", self._try_toggle, 0, by, 120)
        self.try_skip = self._button("Skip sentence", self._try_skip, 0, by, 120)
        # --- bottom: model download, or the arrow down to the pill
        sy = self.TRY_STATUS_Y
        self.try_status = self._label("", MARGIN, sy, cw, 16, 12,
                                      color=NSColor.secondaryLabelColor(), align=NSTextAlignmentCenter)
        self.try_status.setLineBreakMode_(NSLineBreakByTruncatingTail)
        self.try_bar = self._make_bar(MARGIN + 60, sy - 18, cw - 120, 10)
        self.try_arrow = self._label("↓", (W - 40) / 2, 3, 40, 26, 20, 0.5,
                                     color=NSColor.controlAccentColor(), align=NSTextAlignmentCenter)
        self._try_key = hotkey_short()
        self._try_typing: Optional[str] = None
        self._try_typed = ""
        self._try_advance_at: Optional[float] = None
        self._try_via_button = False
        self._caret_on = True
        begin = getattr(self.app, "begin_practice", None)
        if callable(begin):
            begin(self._try_event)
        self._on_leave.append(self._try_leave)
        self._keep_pill_visible()
        self._try_render()
        self._timer(0.1, self._try_tick)

    def _try_leave(self):
        """Leaving the step: never let a practice clip still in flight paste into a real app."""
        tr = self._try
        state = self._app_state()
        if tr is not None and tr.phase == "pasted":
            self._try_sent_lines.append(tr.got)
            tr.advance()
        elif tr is not None and tr.phase in ("listening", "thinking", "preview"):
            tr.retry()
        self._try_advance_at = None
        end = getattr(self.app, "end_practice", None)
        begin = getattr(self.app, "begin_practice", None)
        if state in ("listening", "thinking", "preview", "confirm") and callable(begin):
            app = self.app

            def orphan(event, text="", message=None):
                # the late result of a clip from the Try it step: throw it away, then stop practising
                if event == "preview":
                    cancel = getattr(app, "_on_pill_cancel", None)
                    if callable(cancel):
                        cancel()
                        return
                if callable(end):
                    end()
            begin(orphan)
            stop = getattr(app, "practice_stop", None)
            if state == "listening" and callable(stop):
                stop()
            if state in ("preview", "confirm"):
                orphan("preview")
            return
        if callable(end):
            end()

    def _try_event(self, event, text="", message=None):
        """app.begin_practice sink (main thread)."""
        tr = self._try
        if tr is None or self.step != "try":
            return
        tr.on_event(event, text, message)
        if event == "pasted":
            self._type_into_field(text)
            if tr.phase == "pasted":
                try:
                    settings.set("practice_done", True)    # the Home window's checklist reads it
                except Exception:  # noqa: BLE001
                    pass
        self._try_render()

    def _type_into_field(self, text):
        self._try_typing = text or ""
        self._try_typed = ""
        self.try_check.setStringValue_("")

    def _try_tick(self):
        tr = self._try
        now = time.monotonic()
        tr.on_app_state(self._app_state(), now)
        if self._try_typing is not None:
            # typewriter: a few characters per tick
            n = len(self._try_typed) + max(1, int(round(0.1 / TYPE_INTERVAL_S)))
            self._try_typed = self._try_typing[:n]
            if len(self._try_typed) >= len(self._try_typing):
                self._try_typing = None
                if tr.phase == "pasted":
                    self._celebrate()
                    self._try_advance_at = now + TRY_ADVANCE_S
        if self._try_advance_at is not None and now >= self._try_advance_at:
            self._try_advance_at = None
            self._try_next()
            return
        self._caret_on = not self._caret_on if int(now * 10) % 5 == 0 else self._caret_on
        self._try_render(now)

    def _celebrate(self):
        from AppKit import NSAnimationContext
        self.try_check.setStringValue_("✓")
        self.try_party.setStringValue_("🎉 Nice!")
        self.try_party.setAlphaValue_(0.0)

        def grow(ctx):
            ctx.setDuration_(0.3)
            self.try_party.animator().setAlphaValue_(1.0)

        def fade():
            def out(ctx):
                ctx.setDuration_(0.4)
                self.try_party.animator().setAlphaValue_(0.0)
            try:
                NSAnimationContext.runAnimationGroup_completionHandler_(out, None)
            except Exception:  # noqa: BLE001
                pass
        try:
            NSAnimationContext.runAnimationGroup_completionHandler_(grow, None)
            from PyObjCTools import AppHelper
            AppHelper.callLater(1.2, fade)
        except Exception:  # noqa: BLE001
            self.try_party.setAlphaValue_(1.0)

    def _try_next(self):
        tr = self._try
        if tr.phase == "pasted":
            self._try_sent_lines.append(tr.got)
        tr.advance()
        self._try_typed, self._try_typing = "", None
        self.try_check.setStringValue_("")
        self.try_party.setAlphaValue_(0.0)
        self._try_render()

    def _try_retry(self):
        self._try.retry()
        self._try_typed, self._try_typing = "", None
        self._try_render()

    def _try_skip(self):
        stop = getattr(self.app, "practice_stop", None)
        if self._try.phase == "listening" and callable(stop):
            stop()
        self._try.advance()
        self._try_typed, self._try_typing = "", None
        self.try_check.setStringValue_("")
        self._try_render()

    def _try_toggle(self):
        """Start / Stop button: the same button stops and submits the take (any trigger)."""
        title, action, enabled = try_button(self._app_state())
        if not enabled or not action:
            return
        if action == "stop":
            stop = getattr(self.app, "practice_stop", None)
            if callable(stop):
                stop()
            else:
                tog = getattr(self.app, "practice_toggle", None)
                if callable(tog):
                    tog()
        else:
            if self._try.phase in ("mismatch", "discarded", "error", "done", "pasted"):
                if self._try.phase == "done":
                    return
                self._try_retry()
            tog = getattr(self.app, "practice_toggle", None)
            if callable(tog) and tog():
                self._try_via_button = True
                self._try.on_app_state("listening", time.monotonic())
        self._try_tick_ui_only()

    def _try_tick_ui_only(self):
        self._try.on_app_state(self._app_state(), time.monotonic())
        self._try_render()

    def _try_steps_text(self) -> dict:
        """The four short step labels in the strip."""
        sym = hotkey_symbol()
        toggle = toggle_mode()
        return {
            1: (f"Tap {sym}" if toggle else f"Hold {sym}"),
            2: "Mouth it",
            3: ("Click Stop" if self._try_via_button else (f"Tap {sym} again" if toggle else "Let go")),
            4: "Nod to paste",
        }

    def _try_hint(self, lit: int) -> str:
        """The one line under the strip when there's no feedback: what to do right now."""
        key, sym = self._try_key, hotkey_symbol()
        if lit == 1:
            return (f"Tap {key}" if toggle_mode() else f"Hold {key}") + \
                " (or click Start), then silently mouth the sentence."
        if lit == 2:
            return "Now silently mouth it. " + COACH
        if lit == 3:
            return ("Click Stop when you've finished the sentence." if self._try_via_button else
                    (f"Tap {sym} again when you've finished the sentence." if toggle_mode() else
                     "Let go when you've finished the sentence."))
        if lit == 4:
            return f"Nod to paste it (or tap {sym})."
        return ""

    def _try_render(self, now: Optional[float] = None):
        from AppKit import (NSAttributedString, NSColor, NSFont, NSFontAttributeName,
                            NSForegroundColorAttributeName, NSMutableAttributedString,
                            NSMutableParagraphStyle, NSParagraphStyleAttributeName, NSTextAlignmentRight)
        tr = self._try
        now = time.monotonic() if now is None else now
        n = len(tr.sentences)
        # progress, in the chat's header
        a = NSMutableAttributedString.alloc().init()
        right = NSMutableParagraphStyle.alloc().init()
        right.setAlignment_(NSTextAlignmentRight)
        a.appendAttributedString_(NSAttributedString.alloc().initWithString_attributes_(
            f"{min(tr.i + 1, n)} of {n}   ", {NSFontAttributeName: NSFont.systemFontOfSize_(12),
                                             NSForegroundColorAttributeName: NSColor.secondaryLabelColor()}))
        for j in range(n):
            c = (NSColor.systemGreenColor() if tr.ok[j] else
                 (NSColor.controlAccentColor() if j == tr.i else NSColor.tertiaryLabelColor()))
            a.appendAttributedString_(NSAttributedString.alloc().initWithString_attributes_(
                ("●" if (tr.ok[j] or j == tr.i) else "○") + (" " if j < n - 1 else ""),
                {NSFontAttributeName: NSFont.systemFontOfSize_(10), NSForegroundColorAttributeName: c}))
        a.addAttribute_value_range_(NSParagraphStyleAttributeName, right, (0, a.length()))
        self.try_dots.setAttributedStringValue_(a)
        # composer + sent messages
        typed = self._try_typed
        if typed:
            self.try_field.setStringValue_(typed)
            self.try_field.setTextColor_(NSColor.labelColor())
        else:
            self.try_field.setStringValue_("Message #general")
            self.try_field.setTextColor_(NSColor.placeholderTextColor())
        fx, fw = self.try_field.frame().origin.x, self.try_field.frame().size.width
        tw = min(self.try_field.attributedStringValue().size().width, fw - 4) if typed else 0
        f = self.try_caret.frame()
        self.try_caret.setFrameOrigin_((fx + tw + 1, f.origin.y))
        self.try_caret.setHidden_(not self._caret_on and self._try_typing is None)
        sent = NSMutableAttributedString.alloc().init()
        for j, t in enumerate(self._try_sent_lines[-2:]):
            for part, font, col in (("You   ", NSFont.systemFontOfSize_weight_(13, 0.4), NSColor.labelColor()),
                                    (t + ("\n" if j < len(self._try_sent_lines[-2:]) - 1 else ""),
                                     NSFont.systemFontOfSize_(13), NSColor.secondaryLabelColor())):
                sent.appendAttributedString_(NSAttributedString.alloc().initWithString_attributes_(
                    part, {NSFontAttributeName: font, NSForegroundColorAttributeName: col}))
        self.try_sent.setAttributedStringValue_(sent)
        # the sentence
        lit = tr.instruction(now)
        self.try_caption.setHidden_(tr.finished)
        self.try_sentence.setStringValue_("✓  All done" if tr.finished else tr.target)
        self.try_sentence.setTextColor_(NSColor.systemGreenColor() if tr.finished else NSColor.labelColor())
        # the strip
        labels = self._try_steps_text()
        for k, (bg, text) in self._try_rows_items():
            active = k == lit
            done = k < lit
            bg.setFillColor_(NSColor.controlAccentColor().colorWithAlphaComponent_(0.18) if active else
                             NSColor.clearColor())
            bg.setBorderWidth_(0 if active else 1)
            bg.setBorderColor_(NSColor.separatorColor())
            text.setStringValue_(("✓  " if done else f"{k}  ") + labels[k])
            text.setFont_(NSFont.systemFontOfSize_weight_(12, 0.5 if active else 0.0))
            text.setTextColor_(NSColor.labelColor() if active else
                               (NSColor.systemGreenColor() if done else NSColor.secondaryLabelColor()))
        # the hint, or the feedback
        msg, tone = tr.feedback()
        if tr.phase == "preview":
            msg = f"{msg} Nod to paste it (or tap {hotkey_symbol()})."
        if not msg:
            msg = self._try_hint(lit)
        self.try_feedback.setStringValue_(msg)
        self.try_feedback.setTextColor_({"ok": NSColor.systemGreenColor(),
                                         "warn": NSColor.systemOrangeColor()}.get(
                                             tone, NSColor.labelColor() if tr.phase == "preview"
                                             else NSColor.secondaryLabelColor()))
        # buttons, centred together
        ok, why, prog = self._model_status()
        title, action, enabled = try_button(self._app_state())
        self.try_btn.setTitle_(title)
        self.try_btn.setEnabled_(enabled and (ok or action == "stop") and tr.phase not in ("done", "pasted"))
        retry = tr.phase in ("mismatch", "discarded", "error")
        self.try_retry.setHidden_(not retry)
        self.try_skip.setHidden_(tr.phase in ("done",))
        self.try_btn.setHidden_(tr.phase == "done")
        shown = [b for b in (self.try_retry, self.try_btn, self.try_skip) if not b.isHidden()]
        total = sum(b.frame().size.width for b in shown) + 12 * max(0, len(shown) - 1)
        x = (W - total) / 2
        for b in shown:
            b.setFrameOrigin_((x, self.TRY_BTN_Y))
            x += b.frame().size.width + 12
        # bottom: model state, or the arrow to the pill
        show_arrow = tr.phase == "preview"
        self.try_arrow.setHidden_(not show_arrow)
        if show_arrow:
            bob = 1.5 + 1.5 * math.sin(now * 6)
            self.try_arrow.setFrameOrigin_(((W - 40) / 2, bob))
            self.try_status.setStringValue_("Shake your head to throw it away  ·  click the text in the "
                                            "pill to edit it first")
            self.try_status.setTextColor_(NSColor.secondaryLabelColor())
        elif not ok:
            self.try_status.setStringValue_(why if prog is None else
                                            f"You can try this once the lip model is ready. {why}")
            self.try_status.setTextColor_(NSColor.secondaryLabelColor())
        else:
            self.try_status.setStringValue_("")
        self.try_bar.setHidden_(prog is None or show_arrow)
        if prog is not None:
            self.try_bar.setDoubleValue_(prog)

    def _try_rows_items(self):
        return sorted(self.try_rows.items())

    # ------------------------------------------------------------------ 6. tune
    def _step_tune(self):
        if _tune_run.get("training") or _tune_run.get("outcome") is not None:
            view = "train"
        else:
            view = self._tune_view or "intro"
        self._tune_view = view
        self._on_leave.append(self._tune_leave)
        getattr(self, f"_tune_{view}")()
        self._timer(0.1, self._tune_tick)

    def _tune_switch(self, view):
        self._tune_view = view
        self.go("tune")

    def _tune_leave(self):
        s = self._tune_session
        if s is not None:
            s.cancel_take()
            cam = getattr(self.app, "camera", None)
            if cam is not None and self._tune_listener is not None:
                try:
                    cam.remove_listener(self._tune_listener)
                except Exception:  # noqa: BLE001
                    pass
            self._tune_listener = None
        end = getattr(self.app, "end_capture", None)
        if callable(end):
            end()
        self._tune_advance_at = None

    def _ensure_tune_session(self):
        prof = writing_profile()
        if self._tune_session is None or self._tune_session_profile != prof:
            from lippy import contrib
            spk = contrib.current_speaker_id() or contrib.ensure_local_speaker()
            items = tune_sentences(prof, TUNE_TARGET, seed=spk)
            self._tune_session = make_tune_session(items)
            self._tune_session_profile = prof
        return self._tune_session

    # --- intro
    def _tune_intro(self):
        from AppKit import (NSAttributedString, NSButton, NSColor, NSFont, NSFontAttributeName,
                            NSFontManager, NSMakeRect, NSMutableAttributedString)
        Action, _ = _objc_classes()
        title = self._para(" ", 24, 0.4, gap=6)
        base = NSFont.systemFontOfSize_weight_(24, 0.4)
        ital = NSFontManager.sharedFontManager().convertFont_toHaveTrait_(base, 1)   # NSItalicFontMask
        a = NSMutableAttributedString.alloc().init()
        for part, font in (("Make Lippy read ", base), ("your", ital), (" lips", base)):
            a.appendAttributedString_(NSAttributedString.alloc().initWithString_attributes_(
                part, {NSFontAttributeName: font}))
        title.setAttributedStringValue_(a)
        self._para("Everyone's mouth moves differently. Mouthing a few sentences teaches Lippy "
                   "yours. Tuning usually makes Lippy noticeably more accurate for you, and it's "
                   "checked on your own sentences before it's switched on.",
                   13, 0.0, NSColor.secondaryLabelColor(), gap=14)
        prof = writing_profile()
        n = tune_target(prof)
        self.tune_time = self._para("⏱   " + tune_time_text(n), 13, 0.3, gap=14)
        self._para("What do you mostly write?", 13, 0.5, gap=6)
        self._y -= 24
        self._profile_buttons = []
        x = MARGIN
        for key, label in WRITING_PROFILES:
            t = Action.alloc().init()
            t.fn = (lambda k=key: self._pick_profile(k))
            self._targets.append(t)
            b = NSButton.radioButtonWithTitle_target_action_(label, t, "fire:")
            b.sizeToFit()
            bw = b.frame().size.width + 20
            b.setFrame_(NSMakeRect(x, self._y, bw, 22))
            b.setState_(1 if key == prof else 0)
            self.body.addSubview_(b)
            self._profile_buttons.append((key, b))
            x += bw + 12
        self._y -= 16
        # the trade-off, plainly
        bh = 52
        self._y -= bh
        self._panel(MARGIN - 6, self._y, W - 2 * MARGIN + 12, bh,
                    NSColor.systemOrangeColor().colorWithAlphaComponent_(0.12), 10)
        self._label("If you skip this, Lippy will be noticeably less accurate. You can do it later "
                    "from Settings → Advanced → Tune Lippy to my lips, or the Home window's tune card.",
                    MARGIN + 6, self._y + 8, W - 2 * MARGIN - 12, 36, 12.5, 0.0, NSColor.labelColor(),
                    wrap=True)
        self._y -= 18
        done = self._tune_done_count()
        go_title = (f"Continue recording ({done} of {n})" if 0 < done < n else
                    ("Record again" if done >= n else "Start recording"))
        self._button(go_title, lambda: self._tune_switch("record"), MARGIN, self._y - 32, 200)
        if recorded_tune_clips() >= TUNE_MIN:
            self._button("Tune now", lambda: self._tune_switch("train"), MARGIN + 216, self._y - 32, 120)
        self._label("Clips are small mouth pictures, kept only on this Mac. " + learn_disclosure(),
                    MARGIN, 10, W - 2 * MARGIN, 44, 11, color=NSColor.tertiaryLabelColor(), wrap=True)

    def _para_at_bottom(self, s):
        from AppKit import NSColor
        self._label(s, MARGIN, 12, W - 2 * MARGIN, 18, 11, color=NSColor.tertiaryLabelColor())

    def _pick_profile(self, key):
        for k, b in self._profile_buttons:
            b.setState_(1 if k == key else 0)
        settings.set("writing_profile", key)
        self.tune_time.setStringValue_("⏱   " + tune_time_text(tune_target(key)))

    def _tune_done_count(self) -> int:
        try:
            return self._ensure_tune_session().done_count()
        except Exception:  # noqa: BLE001
            return 0

    # --- record
    def _tune_record(self):
        from AppKit import NSColor, NSImageView, NSMakeRect, NSTextAlignmentCenter
        s = self._ensure_tune_session()
        if s.finished:
            self._tune_view = "train"
            self._tune_train()
            return
        n = len(s.plan)
        top = H - BAR_H - 40
        self.tune_count = self._label("", MARGIN, top, 300, 18, 12, 0.5,
                                      color=NSColor.secondaryLabelColor())
        self._label("Mouth it silently and a bit exaggerated", W - MARGIN - 300, top, 300, 18, 12,
                    color=NSColor.tertiaryLabelColor(), align=2)
        self.tune_bar = self._make_bar(MARGIN, top - 18, W - 2 * MARGIN, 10)
        self.tune_bar.setMaxValue_(float(max(1, n)))
        self.tune_sentence = self._label("", MARGIN, top - 160, W - 2 * MARGIN, 120, 30, 0.5,
                                         align=NSTextAlignmentCenter, wrap=True)
        # live mouth preview + status
        self._panel(MARGIN, 120, 96, 96, NSColor.labelColor().colorWithAlphaComponent_(0.08), 10)
        iv = NSImageView.alloc().initWithFrame_(NSMakeRect(MARGIN, 120, 96, 96))
        iv.setImageScaling_(3)
        iv.setWantsLayer_(True)
        iv.layer().setCornerRadius_(10)
        iv.layer().setMasksToBounds_(True)
        self.body.addSubview_(iv)
        self.tune_preview = iv
        self.tune_status = self._label("", MARGIN + 112, 120, W - 2 * MARGIN - 112, 96, 14, 0.2,
                                       wrap=True)
        by = 66
        self.tune_rec = self._button("Record", self._tune_toggle, W - MARGIN - 130, by, 130)
        self.tune_keep = self._button("Keep anyway", self._tune_keep_anyway, W - MARGIN - 130 - 140, by, 130)
        self._button("Pause", lambda: self._tune_switch("intro"), MARGIN, by, 90)
        self._button("Skip sentence", self._tune_skip_sentence, MARGIN + 100, by, 130)
        self.tune_now_btn = self._button("Tune now", lambda: self._tune_switch("train"),
                                         MARGIN + 240, by, 110)
        self._para_at_bottom(f"At least {TUNE_MIN} sentences are needed to tune; {n} works best.")
        # camera: our listener keeps it at full rate with mouth crops
        cam = getattr(self.app, "camera", None)
        if cam is not None and self._tune_listener is None:
            self._tune_listener = s.on_frame
            try:
                cam.add_listener(self._tune_listener)
            except Exception:  # noqa: BLE001
                self._tune_listener = None
        cap = getattr(self.app, "begin_capture", None)
        if callable(cap):
            cap(self._tune_capture)
        self._tune_set_status("ready")
        self._tune_render()

    def _tune_render(self):
        s = self._tune_session
        if s is None or self._tune_view != "record" or getattr(self, "tune_sentence", None) is None:
            return
        n, done = len(s.plan), s.done_count()
        it = s.current
        self.tune_count.setStringValue_(f"{min(done + 1, n)} / {n}")
        self.tune_bar.setDoubleValue_(float(done))
        if it is not None:
            self.tune_sentence.setStringValue_(s.shown.get(it.sentence_id, it.text))
        self.tune_now_btn.setHidden_(recorded_tune_clips() < TUNE_MIN)

    def _tune_set_status(self, kind, q=None):
        from AppKit import NSColor
        if getattr(self, "tune_status", None) is None:
            return
        key = hotkey_short()
        self.tune_keep.setHidden_(kind != "bad" or not self._tune_session.can_keep())
        self.tune_rec.setTitle_("Stop" if kind == "recording" else ("Redo" if kind == "bad" else "Record"))
        color = NSColor.labelColor()
        if kind == "ready":
            msg = (f"Tap {key} (or click Record), mouth it, then tap again." if toggle_mode() else
                   f"Hold {key} while you mouth it, then let go. Or click Record, and Stop when done.")
            color = NSColor.secondaryLabelColor()
        elif kind == "recording":
            msg, color = "● Recording…  " + ("tap again" if toggle_mode() else "let go") + \
                " when you finish", NSColor.systemRedColor()
        elif kind == "saved":
            msg, color = "✓ Saved", NSColor.systemGreenColor()
        else:
            probs = [p.replace("Hold Space", f"Hold {key}") for p in (q.problems if q else [])]
            msg, color = " ".join(probs) + " Try it again.", NSColor.systemOrangeColor()
        self.tune_status.setStringValue_(msg)
        self.tune_status.setTextColor_(color)

    def _tune_capture(self, event):
        """app.begin_capture sink: the hotkey / mini pill record takes here."""
        if self.step != "tune" or self._tune_view != "record" or self._tune_session is None:
            return
        rec = self._tune_session.recording
        if event == "start" and not rec:
            self._tune_toggle()
        elif event == "stop" and rec:
            self._tune_toggle()
        elif event == "tap":
            self._tune_toggle()
        elif event == "cancel" and rec:
            self._tune_session.cancel_take()
            self._tune_set_status("ready")

    def _tune_toggle(self):
        s = self._tune_session
        if s is None or self._tune_advance_at is not None or s.finished:
            return
        if s.recording:
            q = s.end_take()
            if q.ok:
                s.keep()
                self._tune_set_status("saved", q)
                self._tune_advance_at = time.monotonic() + TUNE_ADVANCE_S
            else:
                self._tune_set_status("bad", q)
        else:
            cam = getattr(self.app, "camera", None)
            if cam is not None and hasattr(cam, "boost"):
                cam.boost()
            s.begin_take()
            self._tune_set_status("recording")

    def _tune_keep_anyway(self):
        s = self._tune_session
        if s is not None and s.keep() is not None:
            self._tune_after_take()

    def _tune_skip_sentence(self):
        s = self._tune_session
        if s is None:
            return
        s.cancel_take()
        s.skip()
        self._tune_after_take()

    def _tune_after_take(self):
        s = self._tune_session
        if s.finished or s.current is None:
            self._tune_switch("train")
            return
        self._tune_set_status("ready")
        self._tune_render()

    # --- train
    def _tune_train(self):
        from AppKit import NSColor
        self._title("Tune Lippy to your lips", None)
        have = recorded_tune_clips()
        self._para(f"You've recorded {have} sentence{'s' if have != 1 else ''}. Lippy now trains a "
                   "small personal layer on this Mac's GPU, usually in a few minutes, and keeps it "
                   "only if it reads sentences it didn't train on better than before.",
                   13, 0.0, NSColor.secondaryLabelColor(), gap=14)
        self.tune_train_msg = self._para(" ", 14, 0.3, gap=8)
        self.tune_train_bar = self._make_bar(MARGIN, self._y - 14, W - 2 * MARGIN, 12)
        self._y -= 30
        self.tune_result = self._label(" ", MARGIN, self._y - 58, W - 2 * MARGIN, 58, 14, 0.0,
                                       wrap=True)
        self._y -= 68
        self._para("You can click Next while it trains. It finishes in the background and Lippy "
                   "tells you the result. " + TUNE_LATER, 12, 0.0, NSColor.tertiaryLabelColor(), gap=14)
        by = self._y - 32
        self.tune_go = self._button("Tune now", self._tune_start, MARGIN, by, 130)
        self._button("Record more", lambda: self._tune_switch("record"), MARGIN + 146, by, 130)
        self._tune_train_render()

    def _tune_start(self):
        if _tune_run.get("training"):
            return
        ok, why, _ = self._model_status()
        if not ok and not os.path.exists(str(config.VSR_CKPT)):
            return
        start_tune(self.app)
        self._tune_train_render()

    def _tune_train_render(self):
        from AppKit import NSColor
        if getattr(self, "tune_train_msg", None) is None or self._tune_view != "train":
            return
        run = _tune_run
        have = recorded_tune_clips()
        model_ok = os.path.exists(str(config.VSR_CKPT))
        training = bool(run.get("training"))
        outcome = run.get("outcome")
        self.tune_train_bar.setHidden_(not training)
        if training:
            self.tune_train_bar.setDoubleValue_(float(run.get("progress") or 0.0))
            self.tune_train_msg.setStringValue_(f"Tuning…  {int(100 * float(run.get('progress') or 0))}%   "
                                                f"{run.get('message') or ''}")
            self.tune_train_msg.setTextColor_(NSColor.labelColor())
        elif outcome is not None:
            self.tune_train_msg.setStringValue_("Tune-up finished." if not isinstance(outcome, BaseException)
                                                else "The tune-up didn't finish.")
            self.tune_train_msg.setTextColor_(NSColor.labelColor())
        elif have < TUNE_MIN:
            self.tune_train_msg.setStringValue_(f"Record at least {TUNE_MIN} sentences first "
                                                f"({have} so far).")
            self.tune_train_msg.setTextColor_(NSColor.systemOrangeColor())
        elif not model_ok:
            p = getattr(self.app, "model_progress", None)
            self.tune_train_msg.setStringValue_(
                "You can tune once the lip model has downloaded"
                + (f" ({p * 100:.0f}%)." if p is not None else "."))
            self.tune_train_msg.setTextColor_(NSColor.secondaryLabelColor())
        else:
            self.tune_train_msg.setStringValue_("Ready to tune.")
            self.tune_train_msg.setTextColor_(NSColor.labelColor())
        text, tone = tune_result_text(outcome)
        self.tune_result.setStringValue_(text or " ")
        self.tune_result.setTextColor_({"ok": NSColor.systemGreenColor(),
                                        "warn": NSColor.systemOrangeColor()}.get(tone, NSColor.labelColor()))
        self.tune_go.setEnabled_(not training and have >= TUNE_MIN and model_ok)
        self.tune_go.setTitle_("Tune again" if outcome is not None else "Tune now")
        self._update_bar()

    def _tune_tick(self):
        if self._tune_view == "train":
            self._tune_train_render()
            return
        if self._tune_view != "record":
            return
        s = self._tune_session
        if s is None:
            return
        if getattr(self, "tune_preview", None) is not None:
            with s.lock:
                m, stale = s.latest_mouth, time.monotonic() - s.last_frame_t > 1.5
            if m is not None and not stale:
                try:
                    from lippy.recorder import _gray_image
                    self.tune_preview.setImage_(_gray_image(m))
                except Exception:  # noqa: BLE001
                    pass
            else:
                self.tune_preview.setImage_(None)
        if s.recording:
            from lippy import contrib
            secs = s.take_seconds()
            self.tune_status.setStringValue_(f"● Recording {secs:4.1f} s   " +
                                             ("tap again" if toggle_mode() else "let go") +
                                             " when you finish")
            if secs >= contrib.MAX_CLIP_S:
                self._tune_toggle()
        if self._tune_advance_at is not None and time.monotonic() >= self._tune_advance_at:
            self._tune_advance_at = None
            self._tune_after_take()

    def _practice_ready(self) -> tuple[bool, str]:
        app = self.app
        ready = getattr(app, "reader_ready", None)
        if ready is not None and ready.is_set():
            if not _has_key():
                return False, "Add your Claude key first (Back to the Claude key step)."
            cam = getattr(app, "camera", None)
            if cam is not None and cam.latest() is None:
                return False, "Waiting for the camera…"
            return True, ""
        if getattr(app, "reader_error", None):
            return False, "The lip-reading model didn't load. Quit and reopen Lippy."
        p = getattr(app, "model_progress", None)
        if p is not None and p < 1.0:
            return False, f"Downloading the lip-reading model… {p * 100:.0f}%"
        return False, "Loading the lip-reading model…"

    # ------------------------------------------------------------------ 7. done
    def _step_done(self):
        from AppKit import NSColor
        self._title("You're all set", "A quick cheat sheet:")
        tips = [
            ("Dictate", f"Hold {hotkey_label()}, mouth your words, let go."),
            ("Hands-free", "Click the small pill at the bottom of the screen to start; click again to stop."),
            ("Paste", f"Nod, or tap {hotkey_label()}. Shake your head to throw it away."),
            ("Fix it", "Click the text in the pill to edit it before it's pasted."),
            ("History", "Right-click the small pill for your recent dictations."),
            ("Help", "Lippy's menu-bar icon has Set up Lippy…, Settings and Help."),
        ]
        for name, tip in tips:
            y0 = self._y
            self._para(name, 13, 0.3, gap=0, w=110)
            self._y = y0
            self._para(tip, 13, 0.0, NSColor.secondaryLabelColor(), gap=10, x=MARGIN + 120)
        self._y -= 4
        text, tone = done_tune_text()
        self._para(text, 12.5, 0.0, NSColor.systemOrangeColor() if tone == "warn" else
                   (NSColor.systemGreenColor() if tone == "ok" else NSColor.secondaryLabelColor()), gap=4)
        self._para(TUNE_LATER, 11.5, 0.0, NSColor.tertiaryLabelColor(), gap=8)
        missing = missing_setup()
        if missing:
            names = {"camera": "Camera", "accessibility": "Accessibility",
                     "input_monitoring": "Input Monitoring", "key": "Claude key"}
            self._y -= 6
            self._para("Still missing: " + ", ".join(names[m] for m in missing)
                       + ". Lippy will ask again next time it starts.", 12, 0.0, NSColor.systemOrangeColor())


# =========================================================================== key check / save
def check_key(key: str, timeout: float = 15.0, client_factory: Optional[Callable] = None):
    """Test a Claude key with a real one-token call to the configured model, so a key on an account
    with no credit (or without access to the model) fails here, at setup, rather than at the first
    dictation. Costs a fraction of a cent.

    -> (ok, messages.Message | None). ok=True with a Message is a soft warning: the key works but
    Claude is busy / rate-limiting right now. Shared by onboarding and Settings → Claude key."""
    from lippy import messages
    try:
        if client_factory is None:
            import anthropic
            client_factory = anthropic.Anthropic
        client = client_factory(api_key=key, max_retries=0, timeout=timeout)
        client.messages.create(model=config.CLAUDE_MODEL, max_tokens=1,
                               messages=[{"role": "user", "content": "hi"}])
        return True, None
    except Exception as e:  # noqa: BLE001
        return key_check_result(e)


def key_check_result(e: BaseException):
    """Map a key-test exception -> (ok, messages.Message)."""
    from lippy import messages
    status = getattr(e, "status_code", None)
    m = messages.from_exception(e)
    if status in (429, 529) or (status is None and m.kind in ("rate_limit", "overloaded")):
        return True, messages.for_kind(
            m.kind if m.kind in ("rate_limit", "overloaded") else "overloaded",
            title="Your key works, but Claude is busy right now",
            detail="Dictation may be slow or fail for a moment; try again shortly.")
    if m.kind == "no_credit" or status == 402:
        return False, messages.for_kind(
            "no_credit", title="Your Anthropic account has no credit",
            detail="Add some at console.anthropic.com/settings/billing, then test the key again.")
    if status == 401 or m.kind == "invalid_key" and status != 403:
        return False, messages.for_kind(
            "invalid_key", title="Claude rejected this key",
            detail="It may be mistyped or revoked. Copy a fresh key from console.anthropic.com/settings/keys.")
    if status == 403:
        return False, messages.for_kind(
            "invalid_key", title="This key doesn't have permission to use Claude",
            detail="Check the key's workspace and permissions in the Anthropic console, or make a new key.")
    if status == 404:
        return False, messages.for_kind(
            "invalid_key", title="This key can't use Lippy's Claude model",
            detail=f"The model {config.CLAUDE_MODEL} isn't available to this key's account. Check the "
                   "account at console.anthropic.com, or use a key from another account.")
    if m.kind == "network":
        return False, messages.for_kind(
            "network", title="Can't reach Anthropic",
            detail="Check your internet connection (or VPN / proxy) and try again.")
    return False, m


def key_check_text(ok: bool, msg) -> str:
    """One line for Settings → Claude key from a check_key result."""
    if ok and msg is None:
        return "Key works ✓"
    if ok:
        return f"Key works ✓ ({msg.title.split(', but ')[-1]}.)"
    return f"{msg.title}. {msg.detail}"


def save_key(key: str) -> None:
    from lippy import cleanup, keystore
    keystore.save_api_key(key)
    os.environ[keystore.VAR] = key
    cleanup.reset_client()


def _open_url(url: str) -> None:
    try:
        from lippy import permissions
        permissions._open_url(url)
    except Exception:  # noqa: BLE001
        subprocess.Popen(["open", url])
