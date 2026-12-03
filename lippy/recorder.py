"""The sentence recorder window: shown sentences recorded as mouth crops.

Two uses: the personal tune-up (Settings → Advanced → Record Sentences…; clips stay on this Mac,
no consent screen, no export) and "Help improve Lippy" (contributor consent, then export a zip for
the maintainer), which is off unless contrib.enabled() (its consent text is still a draft).

    from lippy import recorder
    recorder.show(app)          # app: the running SilentApp (uses app.camera; never opens a second one)

    .venv/bin/python -m lippy.recorder            # dev: standalone window with its own camera
    .venv/bin/python -m lippy.recorder --screen consent|intro|record|done   # layout check, no camera

Flow: consent (nothing is recorded before it) -> how it works -> for each planned sentence and
condition (out loud / silent exaggerated / silent natural) show the sentence, record while Space
is held (or tap Space / click Record to start and again to stop), quality check (face seen in
>= 90% of frames, enough lip motion) with redo, progress bar -> done (export a zip to the Desktop).
Progress lives on disk (lippy/contrib.py), so Pause / closing the window resumes where it stopped.

Only the live 96x96 mouth crops the app's camera already computes (Frame.mouth) are kept;
full frames never leave the camera thread. Lippy's own dictation is paused while the window is open.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from lippy import config, contrib
from lippy.contrib import ConsentChoices, ConsentRequired, PlanItem, Quality

HOLD_S = 0.45          # Space held at least this long = hold-to-record (release stops); shorter = tap toggle
TICK_S = 0.1
GOOD_ADVANCE_S = 0.6   # after a good take, show "Saved" this long before the next sentence


# =============================================================== session (no AppKit)
class Session:
    """Recorder state: consent gate, plan position, the take being recorded. Thread-safe on_frame."""

    def __init__(self, root: Optional[Path] = None, n_sentences: Optional[int] = None,
                 sentences: Optional[list] = None, speaker_id: Optional[str] = None,
                 local: Optional[bool] = None):
        from lippy import settings
        self.root = root
        # local: clips only for the personal tune-up, never exported. No contributor consent
        # (its text is a draft); the default whenever "Help improve Lippy" is off (contrib.enabled).
        self.local = (not contrib.enabled()) if local is None else bool(local)
        self.n = int(n_sentences or settings.get("contrib_sentences") or contrib.DEFAULT_SENTENCES)
        self._sentences = sentences
        self.speaker_id = speaker_id if speaker_id is not None else contrib.current_speaker_id()
        if self.local and not self.speaker_id:
            self.speaker_id = contrib.ensure_local_speaker(root)
        self.lock = threading.Lock()
        self.recording = False
        self.started_at = 0.0
        self._buf: list[Optional[np.ndarray]] = []
        self.latest_mouth: Optional[np.ndarray] = None
        self.latest_face = False
        self.last_frame_t = 0.0
        self.pending: Optional[tuple[Optional[np.ndarray], np.ndarray, Quality]] = None
        self.plan: list[PlanItem] = []
        self.index = 0
        self.skipped: set[str] = set()
        self._history: list[int] = []
        # optional window texts (lippy/practice_pack.make_session sets them); "" = the defaults
        self.title = ""
        self.intro = ""
        self.done_note = ""
        if self.consented:
            self._load_plan()

    # --- consent
    @property
    def consented(self) -> bool:
        if not self.speaker_id:
            return False
        if self.local:
            return True
        return contrib.has_consent(self.speaker_id, self.root)

    @property
    def can_export(self) -> bool:
        """Sending clips to the maintainer: only with "Help improve Lippy" on and real consent."""
        return not self.local and contrib.has_consent(self.speaker_id, self.root) if self.speaker_id else False

    def give_consent(self, choices: ConsentChoices) -> dict:
        rec = contrib.save_consent(choices, self.speaker_id or None, self.root)
        self.speaker_id = rec["speaker_id"]
        self._load_plan()
        return rec

    def withdraw(self) -> None:
        with self.lock:
            self.recording = False
            self._buf = []
            self.pending = None
        if self.speaker_id:
            contrib.delete_speaker(self.speaker_id, self.root)
        self.speaker_id = "" if self.root is None else self.speaker_id
        if self.local and not self.speaker_id:
            self.speaker_id = contrib.ensure_local_speaker(self.root)
        self.plan, self.index, self.skipped, self._history = [], 0, set(), []

    # --- plan
    def _load_plan(self) -> None:
        self.plan = contrib.ensure_plan(self.speaker_id, self.n, self.root, self._sentences)
        self.index = contrib.next_index(self.plan, self.done())

    def done(self) -> set[str]:
        return contrib.done_stems(self.speaker_id, self.root) if self.speaker_id else set()

    def done_count(self) -> int:
        d = self.done()
        return sum(1 for it in self.plan if it.stem in d)

    @property
    def current(self) -> Optional[PlanItem]:
        return self.plan[self.index] if 0 <= self.index < len(self.plan) else None

    @property
    def finished(self) -> bool:
        return self.current is None

    def _advance(self) -> None:
        done = self.done()
        todo = [i for i, it in enumerate(self.plan) if it.stem not in done and it.stem not in self.skipped]
        after = [i for i in todo if i > self.index]
        self.index = after[0] if after else (todo[0] if todo else len(self.plan))

    def skip(self) -> None:
        if self.current is not None:
            self.skipped.add(self.current.stem)
            self._history.append(self.index)
            self._advance()

    def can_redo_last(self) -> bool:
        return bool(self._history)

    def redo_last(self) -> None:
        if self._history:
            prev = self._history.pop()
            self.skipped.discard(self.plan[prev].stem)
            self.index = prev
            self.pending = None

    def record_more(self) -> None:
        self.plan = contrib.extend_plan(self.speaker_id, self.n, self.root, self._sentences)
        self.skipped = set()
        self.index = contrib.next_index(self.plan, self.done())

    # --- takes
    def on_frame(self, frame) -> None:
        """Camera thread. Keeps only the mouth crop (Frame.mouth), never the full frame."""
        mouth = frame.mouth if frame.landmarks is not None else None
        with self.lock:
            self.latest_mouth, self.latest_face, self.last_frame_t = mouth, mouth is not None, time.monotonic()
            if self.recording:
                self._buf.append(mouth)

    def begin_take(self) -> None:
        if not self.consented:
            raise ConsentRequired("consent first")
        if self.current is None:
            raise IndexError("nothing left to record")
        with self.lock:
            self._buf = []
            self.pending = None
            self.started_at = time.monotonic()
            self.recording = True

    def take_seconds(self) -> float:
        with self.lock:
            return len(self._buf) / config.FPS if self.recording else 0.0

    def end_take(self) -> Quality:
        with self.lock:
            self.recording = False
            buf, self._buf = self._buf, []
        mouths, mask = contrib.assemble_mouths(buf)
        q = contrib.quality_check(mouths, mask)
        self.pending = (mouths, mask, q)
        return q

    def cancel_take(self) -> None:
        with self.lock:
            self.recording = False
            self._buf = []
        self.pending = None

    def can_keep(self) -> bool:
        return bool(self.pending and self.pending[0] is not None and self.pending[2].frames >= contrib.MIN_CLIP_FRAMES)

    def keep(self) -> Optional[Path]:
        """Save the pending take for the current item and move on. None if there is nothing usable."""
        if not self.can_keep() or self.current is None:
            return None
        mouths, mask, q = self.pending
        p = contrib.save_clip(self.speaker_id, self.current, mouths, mask, q, self.root,
                              require_consent=not self.local)
        self.pending = None
        self._history.append(self.index)
        self._advance()
        return p


# ================================================================== AppKit window
_controller = None


def show(app=None, session: Optional[Session] = None) -> None:
    """Open (or bring forward) the recorder window. Main thread. `app` = the running SilentApp.
    session: a prepared Session (e.g. lippy/practice_pack.make_session) instead of the default."""
    global _controller
    if _controller is not None and _controller.window is not None:
        _controller.front()
        return
    if not contrib.SENTENCES_FILE.exists():   # release bundles must ship data/prompts/ (packaging/bundle.py)
        _alert("Recorder unavailable", f"This build of Lippy is missing {contrib.SENTENCES_FILE.name}.")
        return
    camera = getattr(app, "camera", None)
    if camera is None:
        _alert("The camera isn't running", "Lippy needs its camera running to record. Check Camera access "
               "in System Settings → Privacy & Security, then try again.")
        return
    _controller = RecorderWindow(app, camera, session=session)
    _controller.open()


def _alert(title: str, text: str, buttons=("OK",)) -> int:
    from AppKit import NSAlert, NSApplication
    a = NSAlert.alloc().init()
    a.setMessageText_(title)
    a.setInformativeText_(text)
    for b in buttons:
        a.addButtonWithTitle_(b)
    NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
    return int(a.runModal()) - 1000      # 0 = first button


def _objc_classes():
    """Define the NSObject subclasses once (PyObjC class names are global)."""
    import objc
    from AppKit import NSWindow
    from Foundation import NSObject

    g = globals()
    if "LippyRecorderTarget" in g:
        return g["LippyRecorderTarget"], g["LippyRecorderWindow"], g["LippyRecorderWinDelegate"]

    class LippyRecorderTarget(NSObject):
        def fire_(self, sender):
            cb = self.callbacks.get(int(sender.tag()))
            if cb:
                try:
                    cb()
                except Exception as e:  # noqa: BLE001
                    print(f"[recorder] {e!r}", file=sys.stderr)

        def tick_(self, timer):
            if self.on_tick:
                try:
                    self.on_tick()
                except Exception as e:  # noqa: BLE001
                    print(f"[recorder] tick: {e!r}", file=sys.stderr)

    class LippyRecorderWindow(NSWindow):
        def sendEvent_(self, ev):
            handler = getattr(self, "key_handler", None)
            if handler is not None and ev.type() in (10, 11):    # NSEventTypeKeyDown / KeyUp
                try:
                    if handler(ev):
                        return
                except Exception as e:  # noqa: BLE001
                    print(f"[recorder] key: {e!r}", file=sys.stderr)
            objc.super(LippyRecorderWindow, self).sendEvent_(ev)

    class LippyRecorderWinDelegate(NSObject):
        def windowWillClose_(self, note):
            if self.on_close:
                self.on_close()

        def windowDidResignKey_(self, note):
            if getattr(self, "on_resign", None):
                self.on_resign()

    g.update(LippyRecorderTarget=LippyRecorderTarget, LippyRecorderWindow=LippyRecorderWindow, LippyRecorderWinDelegate=LippyRecorderWinDelegate)
    return LippyRecorderTarget, LippyRecorderWindow, LippyRecorderWinDelegate


W, H = 760, 580
M = 32                  # margin
COND_COLORS = {"loud": (0.20, 0.47, 0.96), "silent_exag": (0.93, 0.55, 0.13), "silent_natural": (0.56, 0.36, 0.86)}
KEY_SPACE, KEY_RETURN, KEY_ESC = 49, 36, 53


class RecorderWindow:
    def __init__(self, app, camera, session: Optional[Session] = None, screen: Optional[str] = None):
        self.app, self.camera = app, camera
        self.session = session or Session()
        self.window = None
        self.screen = ""
        self._force_screen = screen
        self._tag = 0
        self._was_enabled = None
        self._space_down_at: Optional[float] = None
        self._advance_at: Optional[float] = None
        self._listener = None

    # ----------------------------------------------------------- lifecycle
    def open(self, activate: bool = True) -> None:
        from AppKit import (NSApplication, NSBackingStoreBuffered, NSMakeRect, NSTimer,
                            NSWindowStyleMaskClosable, NSWindowStyleMaskMiniaturizable, NSWindowStyleMaskTitled)
        Target, RecWin, Delegate = _objc_classes()
        self.target = Target.alloc().init()
        self.target.callbacks = {}
        self.target.on_tick = self._tick
        w = RecWin.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, W, H), NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable,
            NSBackingStoreBuffered, False)
        w.setTitle_(getattr(self.session, "title", "") or
                    ("Record sentences" if self.session.local else "Help improve Lippy"))
        w.setReleasedWhenClosed_(False)
        w.key_handler = self._on_key
        self.delegate = Delegate.alloc().init()
        self.delegate.on_close = self._closed
        self.delegate.on_resign = self._resigned
        w.setDelegate_(self.delegate)
        w.center()
        self.window = w
        # Listen first: a paused Lippy closes its camera unless someone else is listening.
        self._listener = self.session.on_frame
        if self.camera is not None:
            self.camera.add_listener(self._listener)
        # Pause dictation while recording test clips (Right Option / "Hey Lippy" would fire otherwise).
        if self.app is not None and hasattr(self.app, "set_enabled") and getattr(self.app, "enabled", False):
            self._was_enabled = True
            self.app.set_enabled(False)
        self.timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            TICK_S, self.target, "tick:", None, True)
        self._route()
        if activate:
            NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            w.makeKeyAndOrderFront_(None)
        else:
            w.orderBack_(None)

    def front(self) -> None:
        from AppKit import NSApplication
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        self.window.makeKeyAndOrderFront_(None)

    def close(self) -> None:
        if self.window is not None:
            self.window.close()

    def _resigned(self) -> None:
        """Another window took the keyboard mid-take: the Space release would never arrive here."""
        if self.session.recording:
            self.session.cancel_take()
            self._space_down_at = None
            self._set_status("ready")

    def _closed(self) -> None:
        global _controller
        self.session.cancel_take()
        try:
            self.timer.invalidate()
        except Exception:  # noqa: BLE001
            pass
        try:   # drop ours so it stops buffering (and a paused Lippy's camera can close again)
            if self.camera is not None and hasattr(self.camera, "remove_listener"):
                self.camera.remove_listener(self._listener)
            elif self.camera is not None and self._listener in self.camera._listeners:
                self.camera._listeners.remove(self._listener)
        except Exception:  # noqa: BLE001
            pass
        if self._was_enabled and self.app is not None:
            self.app.set_enabled(True)
        self.window = None
        if _controller is self:
            _controller = None
        cb = getattr(self, "on_closed", None)
        if cb:
            cb()

    # --------------------------------------------------------- view helpers
    def _clear(self):
        from AppKit import NSView, NSMakeRect
        v = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, W, H))
        self.window.setContentView_(v)
        self.target.callbacks = {}
        self.preview = None
        self.status = None
        return v

    def _text(self, parent, text, x, y, w, h, size=13.0, weight=0.0, color=None, align=None, lines=0):
        from AppKit import NSColor, NSFont, NSMakeRect, NSTextField, NSTextAlignmentLeft, NSLineBreakByWordWrapping
        f = NSTextField.alloc().initWithFrame_(NSMakeRect(x, y, w, h))
        f.setBezeled_(False)
        f.setDrawsBackground_(False)
        f.setEditable_(False)
        f.setSelectable_(False)
        f.setFont_(NSFont.systemFontOfSize_weight_(size, weight))
        f.setTextColor_(color or NSColor.labelColor())
        f.setAlignment_(NSTextAlignmentLeft if align is None else align)
        f.setLineBreakMode_(NSLineBreakByWordWrapping)
        f.setMaximumNumberOfLines_(lines)
        f.setStringValue_(text)
        parent.addSubview_(f)
        return f

    def _button(self, parent, title, x, y, w, cb, primary=False, enabled=True, kind=None):
        from AppKit import NSButton, NSMakeRect
        b = NSButton.alloc().initWithFrame_(NSMakeRect(x, y, w, 32))
        b.setTitle_(title)
        if kind is not None:
            b.setButtonType_(kind)
        else:
            b.setBezelStyle_(1)                       # NSBezelStyleRounded
        self._tag += 1
        b.setTag_(self._tag)
        b.setTarget_(self.target)
        b.setAction_("fire:")
        b.setRefusesFirstResponder_(kind is None)     # Space must reach our key handler, not the button
        b.setEnabled_(enabled)
        if primary:
            b.setKeyEquivalent_("\r")
        self.target.callbacks[self._tag] = cb
        parent.addSubview_(b)
        return b

    def _checkbox(self, parent, title, x, y, w, cb):
        b = self._button(parent, title, x, y, w, cb, kind=3)   # NSButtonTypeSwitch
        return b

    def _preview_view(self, parent, x, y, size):
        from AppKit import NSImageView, NSMakeRect
        iv = NSImageView.alloc().initWithFrame_(NSMakeRect(x, y, size, size))
        iv.setImageScaling_(3)        # NSImageScaleProportionallyUpOrDown
        iv.setWantsLayer_(True)
        iv.layer().setCornerRadius_(10)
        iv.layer().setMasksToBounds_(True)
        try:
            from Quartz import CGColorCreateGenericGray
            iv.layer().setBackgroundColor_(CGColorCreateGenericGray(0.0, 0.35))
        except Exception:  # noqa: BLE001
            pass
        parent.addSubview_(iv)
        self.preview = iv
        return iv

    def _color(self, rgb, a=1.0):
        from AppKit import NSColor
        return NSColor.colorWithSRGBRed_green_blue_alpha_(rgb[0], rgb[1], rgb[2], a)

    # ------------------------------------------------------------- screens
    def _route(self) -> None:
        s = self.session
        forced, self._force_screen = self._force_screen, None
        if forced:
            {"consent": self._show_consent, "intro": self._show_intro, "record": self._show_record,
             "done": self._show_done}[forced]()
        elif not s.consented:
            self._show_consent()
        elif s.finished:
            self._show_done()
        else:
            self._show_intro()

    def _show_consent(self) -> None:
        from AppKit import NSColor, NSFont, NSMakeRect, NSScrollView, NSTextView
        self.screen = "consent"
        v = self._clear()
        self._text(v, "Help improve Lippy", M, H - 62, W - 2 * M, 30, 22, 0.4)
        self._text(v, "Record about 60 short clips (about 10 minutes) so we can measure how well Lippy reads "
                      "different people's lips. Please read this first. Nothing is recorded until you agree.",
                   M, H - 106, W - 2 * M, 40, 13, color=NSColor.secondaryLabelColor())
        sv = NSScrollView.alloc().initWithFrame_(NSMakeRect(M, 214, W - 2 * M, H - 106 - 214 - 10))
        sv.setHasVerticalScroller_(True)
        sv.setBorderType_(2)          # NSBezelBorder
        tv = NSTextView.alloc().initWithFrame_(NSMakeRect(0, 0, W - 2 * M - 20, 600))
        tv.setEditable_(False)
        tv.setSelectable_(True)
        tv.setFont_(NSFont.systemFontOfSize_(13))
        tv.setTextContainerInset_((10, 10))
        tv.setString_(contrib.CONSENT_TEXT)
        tv.setVerticallyResizable_(True)
        tv.setAutoresizingMask_(2)    # width sizable
        sv.setDocumentView_(tv)
        v.addSubview_(sv)
        y = 178
        self.cb_adult = self._checkbox(v, "I am 18 or older and I don't live in Illinois, USA.  (required)",
                                       M, y, W - 2 * M, self._consent_changed)
        self.cb_test = self._checkbox(v, "I agree to record clips on this Mac and that clips I choose to send are used "
                                         "to measure Lippy's accuracy.  (required)", M, y - 28, W - 2 * M, self._consent_changed)
        self.cb_train = self._checkbox(v, "You may also use my clips to train or improve Lippy's lip-reading models.  (optional)",
                                       M, y - 56, W - 2 * M, self._consent_changed)
        self.cb_comm = self._checkbox(v, "…including models used in a future paid (commercial) version of Lippy.  (optional)",
                                      M + 20, y - 84, W - 2 * M - 20, self._consent_changed)
        self.btn_agree = self._button(v, "I agree, continue", W - M - 170, 24, 170, self._agree, primary=True, enabled=False)
        self._button(v, "Not now", W - M - 170 - 110, 24, 100, self.close)
        self._text(v, f"Consent version {contrib.CONSENT_VERSION}  ·  full text: docs/CONSENT.md in the Lippy repo",
                   M, 30, 400, 18, 11, color=NSColor.tertiaryLabelColor())
        self._consent_changed()

    def _choices(self) -> ConsentChoices:
        on = lambda b: bool(b.state())  # noqa: E731
        return ConsentChoices(adult=on(self.cb_adult), test_set=on(self.cb_test),
                              training=on(self.cb_train), commercial=on(self.cb_comm))

    def _consent_changed(self) -> None:
        c = self._choices()
        if c.commercial and not c.training:     # commercial builds on training: tick it too
            self.cb_train.setState_(1)
        self.btn_agree.setEnabled_(c.required_ok())

    def _agree(self) -> None:
        c = self._choices()
        if not c.required_ok():
            return
        self.session.give_consent(c)
        self._show_intro()

    def _show_intro(self) -> None:
        from AppKit import NSColor
        self.screen = "intro"
        s = self.session
        v = self._clear()
        done, total = s.done_count(), len(s.plan)
        started = done > 0
        self._text(v, "Welcome back" if started else "How it works", M, H - 62, W - 2 * M, 30, 22, 0.4)
        steps = getattr(s, "intro", "") or (
            "1.  A sentence appears. Each one is recorded three ways: out loud, silently with exaggerated "
            "mouth shapes, and silently the way you'd naturally mouth it.\n\n"
            "2.  Hold Space (or click Record) while you say it, and let go when you finish. "
            "Or tap Space once to start and tap again to stop.\n\n"
            "3.  A quick check follows: if your face was missed or your lips barely moved, you'll be asked "
            "to redo it. Otherwise the next sentence appears.\n\n"
            "4.  Sit about an arm's length from the camera, face it, with light in front of you. "
            "Lippy's dictation is paused while this window is open. You can pause any time and pick up later."
        )
        self._text(v, steps, M, H - 360, W - 2 * M - 200, 290, 14)
        self._preview_view(v, W - M - 168, H - 260, 168)
        self._text(v, "Live preview. This 96×96 mouth picture, per frame, is all that is saved.",
                   W - M - 168, H - 316, 168, 50, 11, color=NSColor.secondaryLabelColor())
        prog = f"{done} of {total} clips recorded" if total else "No clips yet"
        self._text(v, f"Your speaker ID: {s.speaker_id}    ·    {prog}", M, 92, W - 2 * M, 20, 12,
                   color=NSColor.secondaryLabelColor())
        self._button(v, "Resume" if started else "Start", W - M - 130, 24, 130, self._start, primary=True)
        self._button(v, "Close", W - M - 130 - 100, 24, 90, self.close)
        if s.can_export:
            self._button(v, "Export clips…", M, 24, 130, self._export, enabled=done > 0)
            self._button(v, "Delete my clips…", M + 140, 24, 150, self._withdraw)
        else:
            self._button(v, "Delete my clips…", M, 24, 150, self._withdraw)

    def _start(self) -> None:
        if self.session.finished:
            self._show_done()
        else:
            self._show_record()

    def _show_record(self) -> None:
        from AppKit import NSColor, NSMakeRect, NSProgressIndicator, NSTextAlignmentCenter, NSTextAlignmentRight
        self.screen = "record"
        s = self.session
        it = s.current or (s.plan[0] if s.plan else PlanItem("example", "run the tests again", "loud"))
        v = self._clear()
        col = self._color(COND_COLORS.get(it.condition, (0.5, 0.5, 0.5)))
        self._text(v, contrib.CONDITION_TITLES[it.condition].upper(), M, H - 56, W - 2 * M - 160, 22, 15, 0.5, color=col)
        done, total = s.done_count(), len(s.plan)
        self._text(v, f"Clip {min(s.index + 1, total)} of {total}", W - M - 160, H - 56, 160, 22, 13,
                   color=NSColor.secondaryLabelColor(), align=NSTextAlignmentRight)
        bar = NSProgressIndicator.alloc().initWithFrame_(NSMakeRect(M, H - 76, W - 2 * M, 12))
        bar.setIndeterminate_(False)
        bar.setMinValue_(0)
        bar.setMaxValue_(max(1, total))
        bar.setDoubleValue_(done)
        v.addSubview_(bar)
        self._text(v, f"“{it.text}”", M, H - 290, W - 2 * M, 190, 34, 0.3, align=NSTextAlignmentCenter)
        self._preview_view(v, M, 92, 120)
        self.status = self._text(v, "", M + 140, 110, W - 2 * M - 140, 80, 15, 0.2)
        self.rec_btn = self._button(v, "Record", W - M - 130, 24, 130, self._toggle_take, primary=False)
        self.keep_btn = self._button(v, "Keep anyway", W - M - 130 - 140, 24, 130, self._keep_anyway)
        self.keep_btn.setHidden_(True)
        self._button(v, "Pause", M, 24, 90, self._pause)
        self._button(v, "Skip", M + 100, 24, 80, self._skip)
        self.redo_last_btn = self._button(v, "Redo last", M + 190, 24, 110, self._redo_last, enabled=s.can_redo_last())
        self._set_status("ready")

    def _show_done(self) -> None:
        self.screen = "done"
        s = self.session
        v = self._clear()
        n = s.done_count()
        self._text(v, "Thank you!", M, H - 70, W - 2 * M, 36, 26, 0.4)
        left = len(s.plan) - n
        more = f" {left} skipped clips will come back next time." if left > 0 else ""
        if s.local:
            self._text(v, f"You recorded {n} clips.{more}\n\n" + (getattr(s, "done_note", "") or
                          "They stay on this Mac. To use them, open Settings → Advanced → Tune Lippy to my "
                          "lips and click Tune Now."),
                       M, H - 330, W - 2 * M, 240, 14)
            self._button(v, f"Record {s.n} more", W - M - 160, 24, 150, self._more, primary=True)
            self._button(v, "Close", M, 24, 90, self.close)
            self._button(v, "Delete my clips…", M + 100, 24, 150, self._withdraw)
            return
        self._text(v, f"You recorded {n} clips.{more}\n\n"
                      "They are still only on this Mac. To share them, click Export: Lippy makes a zip on your "
                      "Desktop with just the mouth pictures, the sentence labels and your consent record. "
                      "Send that zip to the Lippy maintainer (Slack or email). Sending it is up to you.\n\n"
                      f"Your speaker ID is {s.speaker_id}. Quote it if you ever want your clips deleted.",
                   M, H - 330, W - 2 * M, 240, 14)
        self._button(v, "Export to Desktop…", W - M - 180, 24, 180, self._export, primary=True, enabled=n > 0)
        self._button(v, f"Record {s.n} more", W - M - 180 - 160, 24, 150, self._more)
        self._button(v, "Close", M, 24, 90, self.close)
        self._button(v, "Delete my clips…", M + 100, 24, 150, self._withdraw)

    # ------------------------------------------------------------- actions
    def _pause(self) -> None:
        self.session.cancel_take()
        self._show_intro()

    def _skip(self) -> None:
        self.session.cancel_take()
        self.session.skip()
        self._next_screen()

    def _redo_last(self) -> None:
        self.session.cancel_take()
        self.session.redo_last()
        self._show_record()

    def _more(self) -> None:
        self.session.record_more()
        self._show_record()

    def _next_screen(self) -> None:
        if self.session.finished:
            self._show_done()
        else:
            self._show_record()

    def _toggle_take(self) -> None:
        if self.screen != "record" or self._advance_at is not None:
            return
        if self.session.recording:
            self._stop_take()
        else:
            self.session.begin_take()
            self._set_status("recording")

    def _stop_take(self) -> None:
        q = self.session.end_take()
        if q.ok:
            self.session.keep()
            self._set_status("saved", q)
            self._advance_at = time.monotonic() + GOOD_ADVANCE_S
        else:
            self._set_status("bad", q)

    def _keep_anyway(self) -> None:
        if self.session.keep() is not None:
            self._next_screen()

    def _export(self) -> None:
        from AppKit import NSURL, NSWorkspace
        if not self.session.can_export:
            return
        try:
            path = contrib.export_zip(self.session.speaker_id, root=self.session.root)
        except Exception as e:  # noqa: BLE001
            _alert("Couldn't export", str(e))
            return
        NSWorkspace.sharedWorkspace().activateFileViewerSelectingURLs_([NSURL.fileURLWithPath_(str(path))])
        _alert("Exported to your Desktop", f"{path.name}\n\nSend this zip to the Lippy maintainer when you're ready. "
               "It contains only mouth pictures, sentence labels and your consent record.")

    def _withdraw(self) -> None:
        text = ("This deletes every clip and label you recorded from this Mac." if self.session.local else
                "This deletes every clip, label and your consent record from this Mac. "
                "If you already sent clips, also message the maintainer with your speaker ID "
                f"({self.session.speaker_id}) to have those deleted.")
        if _alert("Delete all your clips?", text, ("Delete", "Cancel")) != 0:
            return
        self.session.withdraw()
        self._route()

    # ------------------------------------------------------------- status
    def _set_status(self, kind: str, q: Optional[Quality] = None) -> None:
        from AppKit import NSColor
        if self.status is None:
            return
        rec = kind == "recording"
        self.keep_btn.setHidden_(kind != "bad")
        self.rec_btn.setTitle_("Stop" if rec else ("Redo" if kind == "bad" else "Record"))
        if kind == "ready":
            msg, color = "Hold Space while you say it, then let go.\n(Or tap Space to start, tap again to stop.)", None
        elif kind == "recording":
            msg, color = "● Recording…  let go of Space when you finish", NSColor.systemRedColor()
        elif kind == "saved":
            msg, color = (f"✓ Saved  ·  face seen {q.face_ratio:.0%}  ·  lip motion {q.motion:.1f}",
                          NSColor.systemGreenColor())
        else:
            msg = "  ".join(q.problems) + "\nSpace = redo" + ("   ·   Return = keep anyway" if self.session.can_keep() else "")
            color = NSColor.systemOrangeColor()
            if not self.session.can_keep():
                self.keep_btn.setHidden_(True)
        self.status.setStringValue_(msg)
        self.status.setTextColor_(color or NSColor.labelColor())

    def _tick(self) -> None:
        s = self.session
        if self.preview is not None:
            with s.lock:
                m, stale = s.latest_mouth, time.monotonic() - s.last_frame_t > 1.5
            self.preview.setImage_(_gray_image(m) if m is not None and not stale else None)
        if self.screen != "record":
            return
        if s.recording:
            secs = s.take_seconds()
            if self.status is not None:
                self.status.setStringValue_(f"● Recording {secs:4.1f} s   let go of Space (or tap it) when you finish")
            if secs >= contrib.MAX_CLIP_S:
                self._stop_take()
        if self._advance_at is not None and time.monotonic() >= self._advance_at:
            self._advance_at = None
            self._next_screen()

    # ---------------------------------------------------------------- keys
    def _on_key(self, ev) -> bool:
        """True = handled. Space: hold to record / tap to toggle; Return: keep anyway; Esc: cancel take."""
        if self.screen != "record":
            return False
        code, down = int(ev.keyCode()), ev.type() == 10
        if code == KEY_SPACE:
            if down:
                if ev.isARepeat():
                    return True
                if self._advance_at is not None:
                    return True
                if self.session.recording:
                    self._stop_take()                  # second press (tap mode)
                else:
                    self._space_down_at = time.monotonic()
                    self.session.begin_take()
                    self._set_status("recording")
            else:
                held = time.monotonic() - self._space_down_at if self._space_down_at else 0.0
                self._space_down_at = None
                if self.session.recording and held >= HOLD_S:
                    self._stop_take()                  # release (hold mode)
            return True
        if code == KEY_RETURN and down and self.keep_btn is not None and not self.keep_btn.isHidden():
            self._keep_anyway()
            return True
        if code == KEY_ESC and down and self.session.recording:
            self.session.cancel_take()
            self._set_status("ready")
            return True
        return False


def _gray_image(m: np.ndarray):
    """96x96 uint8 -> NSImage (via PNG; tiny and only at 10 Hz)."""
    import cv2
    from AppKit import NSImage
    from Foundation import NSData
    ok, png = cv2.imencode(".png", m)
    if not ok:
        return None
    data = NSData.dataWithBytes_length_(png.tobytes(), len(png))
    return NSImage.alloc().initWithData_(data)


def snapshot(window, path: str) -> None:
    """Render a window's content view to PNG (no Screen Recording permission needed)."""
    from AppKit import NSPNGFileType
    view = window.contentView().superview() or window.contentView()   # theme frame: includes background
    rect = view.bounds()
    rep = view.bitmapImageRepForCachingDisplayInRect_(rect)
    view.cacheDisplayInRect_toBitmapImageRep_(rect, rep)
    rep.representationUsingType_properties_(NSPNGFileType, {}).writeToFile_atomically_(path, True)


# ===================================================================== dev entry
class _StandaloneApp:
    enabled = False

    def __init__(self, camera):
        self.camera = camera


def main(argv: Optional[list[str]] = None) -> None:
    import argparse
    from AppKit import NSApplication, NSApplicationActivationPolicyRegular
    from PyObjCTools import AppHelper
    ap = argparse.ArgumentParser(description="Lippy test-clip recorder (dev entry point)")
    ap.add_argument("--screen", choices=["consent", "intro", "record", "check", "done"],
                    help="open on this screen without a camera (layout check)")
    ap.add_argument("--snapshot", metavar="PNG", help="render the window to this PNG after 1.5 s and exit")
    args = ap.parse_args(argv)
    from lippy import userdata
    userdata.ensure()
    NSApplication.sharedApplication().setActivationPolicy_(NSApplicationActivationPolicyRegular)
    camera = None
    if not args.screen:
        from lippy.capture import Camera
        camera = Camera(compute_mouth=True)
        camera.start()
    win = RecorderWindow(_StandaloneApp(camera), camera, screen="record" if args.screen == "check" else args.screen)
    win.on_closed = lambda: AppHelper.stopEventLoop()
    if args.screen and win.session.speaker_id:     # layout check: show a saved crop as the "live" preview
        saved = contrib.iter_clips(contrib.speaker_dir(win.session.speaker_id))
        if saved:
            m, _ = contrib.load_clip(saved[0][0])
            win.session.latest_mouth, win.session.last_frame_t = m[len(m) // 2], float("inf")
    win.open(activate=not args.snapshot)
    if args.screen == "check":
        win._set_status("bad", Quality(False, 40, 0.72, 0.9, [
            "Your face was seen in only 72% of the frames. Face the camera, with good light.",
            "Hardly any lip movement. Move your lips clearly, even when silent."]))
        win.session.pending = (np.zeros((40, 96, 96), np.uint8), np.ones(40, bool), Quality(False, 40, 0.72, 0.9))
        win._set_status("bad", win.session.pending[2])
        win.status.setStringValue_("Your face was seen in only 72% of the frames. Face the camera, with good light.\n"
                                   "Space = redo   ·   Return = keep anyway")
    if args.snapshot:
        def snap():
            snapshot(win.window, args.snapshot)
            win.close()
        AppHelper.callLater(1.5, snap)
    try:
        AppHelper.runEventLoop()
    finally:
        if camera is not None:
            camera.stop()


if __name__ == "__main__":
    main()
