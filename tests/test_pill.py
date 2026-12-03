"""Headless-safe tests for the pill's choices / edit flow (no real focus changes)."""
import pytest

AppKit = pytest.importorskip("AppKit")
from Foundation import NSDate, NSRunLoop  # noqa: E402

from lippy import pill as pill_mod  # noqa: E402
from lippy.types import AppState  # noqa: E402


def spin(s=0.5):
    NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(s))


class FakeApp:
    def __init__(self, terminated=False):
        self.activated = []
        self.terminated = terminated

    def isTerminated(self):
        return self.terminated

    def activateWithOptions_(self, opts):
        self.activated.append(opts)
        return True


class _PillPointer:
    """Stand-in for NSEvent: the pointer sits over the pill (its shape's centre) unless a test
    moves it with .pt; monitor calls go to the real NSEvent."""
    real = AppKit.NSEvent

    def __init__(self):
        self.pill = None
        self.pt = None

    def mouseLocation(self):
        if self.pt is not None:
            return self.pt
        r = self.pill._shape_screen_rect() if self.pill is not None else None
        if r is None:
            return (0.0, 0.0)
        return (r.origin.x + r.size.width / 2, r.origin.y + r.size.height / 2)

    def __getattr__(self, name):
        return getattr(self.real, name)


@pytest.fixture
def env(monkeypatch):
    fake = FakeApp()
    pointer = _PillPointer()
    monkeypatch.setattr(pill_mod, "NSEvent", pointer)
    calls = {"self_activate": 0, "reactivated": []}
    monkeypatch.setattr(pill_mod, "_frontmost_app", lambda: fake)
    monkeypatch.setattr(pill_mod, "_activate_self",
                        lambda: calls.__setitem__("self_activate", calls["self_activate"] + 1))
    real = pill_mod._reactivate

    def reactivate(app):
        calls["reactivated"].append(app)
        real(app)
    monkeypatch.setattr(pill_mod, "_reactivate", reactivate)
    monkeypatch.setattr(pill_mod, "_reduce_motion", lambda: True)   # deterministic frames
    try:
        AppKit.NSApplication.sharedApplication()
        p = pill_mod.Pill()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cannot create a window here: {e!r}")
    pointer.pill = p
    p._test_pointer = pointer
    ev = []
    p.set_handlers(lambda i: ev.append(("pick", i)),
                   lambda t: ev.append(("submit", t)),
                   lambda: ev.append(("cancel",)))
    spin(0.05)
    yield p, ev, fake, calls
    p.panel.orderOut_(None)
    p.mini.orderOut_(None)


def test_choices_click_opens_option_for_editing(env):
    p, ev, fake, calls = env
    p.show_choices(["Run the tests.", "Ran the tests."], raw="run the test")
    spin(0.1)
    assert p.state == AppState.CONFIRM
    assert not p.panel.ignoresMouseEvents()
    assert all(not r[0].isHidden() for r in p.rows[:2])
    p._option_clicked(1)                        # click = open that option, prefilled, to check/fix
    assert p.is_editing() and p.field.stringValue() == "Ran the tests."
    p.field.setStringValue_("Run the GitHub tests.")
    p.delegate.control_textView_doCommandBySelector_(p.field, None, b"insertNewline:")
    spin(0.5)
    assert ev == [("submit", "Run the GitHub tests.")]
    assert not p.is_editing()


def test_show_choices_caps_at_two(env):
    p, ev, *_ = env
    p.show_choices(["a", "b", "c", "d"])
    spin(0.1)
    assert p._options == ["a", "b"]


def test_mouse_only_in_preview_and_confirm(env):
    p, *_ = env
    p.set_state(AppState.LISTENING, "x"); spin(0.05)
    assert p.panel.ignoresMouseEvents()
    p.set_state(AppState.PREVIEW, "Hello there.", "helo there"); spin(0.05)
    assert not p.panel.ignoresMouseEvents()
    p.set_state(AppState.SENT); spin(0.05)
    assert p.panel.ignoresMouseEvents()


def test_preview_edit_submit(env):
    p, ev, fake, calls = env
    p.set_state(AppState.PREVIEW, "Hello there.", "helo there"); spin(0.05)
    assert not p.is_editing()
    p.main_click.on_click(False)  # click the preview text
    assert p.is_editing()
    assert p.panel.canBecomeKeyWindow()
    # the non-activating panel takes the keyboard itself: Lippy is only activated as a fallback
    assert calls["self_activate"] == (0 if p.panel.isKeyWindow() else 1)
    assert p.field.stringValue() == "Hello there."
    assert not p.field.isHidden()
    p.set_state(AppState.THINKING, "ignored"); spin(0.05)   # ignored while editing
    assert p.is_editing() and p.state == AppState.PREVIEW
    p.field.setStringValue_("Hello their friend.")
    p._finish_edit(True)
    assert not p.panel.canBecomeKeyWindow()
    assert fake.activated == [pill_mod.NS_ACTIVATE_IGNORING_OTHER_APPS]
    assert ev == []                       # handler waits for the refocus delay
    assert p.is_editing()
    spin(0.5)
    assert ev == [("submit", "Hello their friend.")]
    assert not p.is_editing()


def test_confirm_edit_cancel_via_delegate(env):
    p, ev, fake, calls = env
    p.show_choices(["one", "two"]); spin(0.05)
    p._option_clicked(1, alt=True)        # ⌥-click = edit
    assert p.is_editing() and p.field.stringValue() == "two"
    handled = p.delegate.control_textView_doCommandBySelector_(p.field, None, b"cancelOperation:")
    assert handled
    spin(0.5)
    assert ev == [("cancel",)]
    assert fake.activated and not p.is_editing()


def test_enter_via_delegate_submits(env):
    p, ev, *_ = env
    p.show_choices(["one", "two"]); spin(0.05)
    p._edit_option(0)
    p.delegate.control_textView_doCommandBySelector_(p.field, None, b"insertNewline:")
    spin(0.5)
    assert ev == [("submit", "one")]


def test_terminated_app_still_calls_handler(env, monkeypatch):
    p, ev, *_ = env
    gone = FakeApp(terminated=True)
    monkeypatch.setattr(pill_mod, "_frontmost_app", lambda: gone)
    p.set_state(AppState.PREVIEW, "Hi."); spin(0.05)
    p.main_click.on_click(False)
    p._finish_edit(True)
    spin(0.5)
    assert gone.activated == []
    assert ev == [("submit", "Hi.")]


def test_sent_during_edit_ends_without_handler(env):
    p, ev, fake, _ = env
    p.set_state(AppState.PREVIEW, "Hi."); spin(0.05)
    p.main_click.on_click(False)
    assert p.is_editing()
    p.set_state(AppState.IDLE); spin(0.5)
    assert not p.is_editing()
    assert ev == []
    assert fake.activated                 # focus handed back anyway
    assert not p.panel.canBecomeKeyWindow()


def test_close_button_cancels(env):
    p, ev, _, calls = env
    p.show_choices(["one"]); spin(0.05)
    assert not p.close.isHidden()
    p.close.on_click(False)
    spin(0.3)
    assert ev == [("cancel",)]
    assert calls["self_activate"] == 0


def test_set_state_confirm_shows_single_choice(env):
    p, *_ = env
    p.set_state(AppState.CONFIRM, "Only one.", "raw"); spin(0.05)
    assert p.state == AppState.CONFIRM and p._options == ["Only one."]


def test_typing_keeps_field_visible_and_editing(env):
    """Regression: each keystroke relaid the pill out and hid the focused field, ending editing."""
    p, ev, fake, calls = env
    p.set_state(AppState.PREVIEW, "Push this to arm.", "push this to arm"); spin(0.05)
    p.main_click.on_click(False)
    spin(0.2)
    had_editor = p.field.currentEditor() is not None   # headless runs may not grant focus at all
    for typed in ["Push this to arm.x", "Push this to Git", "Push this to GitHub.", "Push this to GitHub. " * 6]:
        p.field.setStringValue_(typed)
        p.delegate.controlTextDidChange_(None)          # what AppKit sends on each keystroke
        spin(0.02)
        assert not p.field.isHidden(), "field must stay visible while typing"
        assert p.is_editing() and p._edit_active, "typing must not end edit mode"
        if had_editor:
            assert p.field.currentEditor() is not None, "keyboard focus must stay in the field"
    assert ev == []
    p.delegate.control_textView_doCommandBySelector_(p.field, None, b"insertNewline:")
    spin(0.5)
    assert ev and ev[-1][0] == "submit"


def test_long_transcript_grows_then_scrolls(env):
    p, *_ = env
    short = "Run the tests."
    p.set_state(AppState.PREVIEW, short, "run the tests"); spin(0.05)
    h_short = p._target_rect.size.height
    assert not p.main_scroll.hasVerticalScroller()

    medium = "Can you refactor the roster export so it streams rows instead of loading everything. " * 3
    p.set_state(AppState.PREVIEW, medium, "x"); spin(0.05)
    h_medium = p._target_rect.size.height
    assert h_medium > h_short                              # grew to show more than 3 lines
    assert not p.main_scroll.hasVerticalScroller()         # still fits: whole text visible
    assert p.main.frame().size.height <= p.main_scroll.frame().size.height + 1

    huge = "This is a very long transcript that keeps going and going. " * 60
    p.set_state(AppState.PREVIEW, huge, "x"); spin(0.05)
    assert p.main_scroll.hasVerticalScroller()             # too tall: scroll inside the pill
    assert p.main_scroll.frame().size.height <= p._max_text_h() + 1
    assert p.main.frame().size.height > p.main_scroll.frame().size.height
    assert p.main.stringValue() == huge                    # nothing truncated
    # preview starts at the top of the text
    clip = p.main_scroll.contentView().bounds()
    assert abs(clip.origin.y - (p.main.frame().size.height - clip.size.height)) < 2


# ------------------------------------------------------------------ mini resting pill / hands-free
def _mini_env(p):
    ev = []
    hist = [
        {"text": "Run the tests and show me the diff, then open a pull request for the roster export.",
         "status": "pasted", "app": "Terminal", "t": __import__("time").time() - 120},
        {"text": "Hello there.", "status": "discarded", "app": "Slack",
         "t": __import__("time").time() - 5},
    ]
    p.set_mini_handlers(lambda: ev.append(("click",)), lambda: list(hist),
                        lambda t: ev.append(("pick", t)))
    spin(0.05)
    return ev, hist


def test_mini_visible_only_while_big_hidden(env):
    p, *_ = env
    assert p._mini_shown and p.mini.isVisible()
    p.set_state(AppState.LISTENING, ""); spin(0.05)
    assert not p._mini_shown and not p.mini.isVisible()
    assert p.panel.isVisible()
    p.set_state(AppState.IDLE); spin(0.05)
    assert not p._mini_shown                          # still fading out
    spin(pill_mod.FADE_S + 0.2)
    assert not p.panel.isVisible()
    assert p._mini_shown and p.mini.isVisible()       # back after the big pill hid


def test_mini_back_after_sent(env):
    p, *_ = env
    p.set_state(AppState.SENT); spin(0.05)
    assert not p._mini_shown
    spin(pill_mod.SENT_SHOW_S + pill_mod.FADE_S + 0.3)
    assert p._mini_shown


class _Pointer:
    """Stand-in for NSEvent so tests control where the mouse is."""
    def __init__(self, pt):
        self.pt = pt

    def mouseLocation(self):
        return self.pt


def test_mini_hover_grows_and_shrinks_after_leaving(env, monkeypatch):
    p, *_ = env
    away = _Pointer((5.0, 5.0))
    monkeypatch.setattr(pill_mod, "NSEvent", away)
    panel0 = p.mini.frame()
    c0 = p._mini_capsule_rect()
    h0 = c0.size
    p._mini_hover(True); spin(0.05)
    c1 = p._mini_capsule_rect()
    h1 = c1.size
    assert h1.width > h0.width + 50 and h1.height > h0.height
    assert c1.origin.y == pytest.approx(c0.origin.y)                  # bottom edge stays put
    assert p.mini.frame().size.width == panel0.size.width             # the window never resizes
    assert p.mini.frame().size.height == panel0.size.height
    p._mini_hover(False); spin(0.05)
    assert p._mini_capsule_rect().size.width == pytest.approx(h1.width)   # not instantly
    spin(pill_mod.MINI_LEAVE_S + 0.2)
    assert p._mini_capsule_rect().size.width == pytest.approx(h0.width)   # pointer really left


def test_mini_spurious_exit_while_pointer_inside_does_not_flicker(env, monkeypatch):
    """Regression: resizing sent exit/enter events and the pill grew/shrank in a loop."""
    p, *_ = env
    p._mini_hover(True); spin(0.05)
    f = p._mini_capsule_rect()
    inside = _Pointer((f.origin.x + f.size.width / 2, f.origin.y + f.size.height / 2))
    monkeypatch.setattr(pill_mod, "NSEvent", inside)
    sizes = []
    for _ in range(4):                     # a burst of spurious exit/enter pairs
        p._mini_hover(False); spin(0.02)
        p._mini_hover(True); spin(0.02)
        sizes.append(p._mini_capsule_rect().size.width)
    p._mini_hover(False)
    spin(pill_mod.MINI_LEAVE_S * 2 + 0.2)
    sizes.append(p._mini_capsule_rect().size.width)
    assert all(w == pytest.approx(f.size.width) for w in sizes)        # stayed grown, no resizing


def test_mini_click_calls_on_click(env):
    p, *_ = env
    ev, _ = _mini_env(p)
    p._mini_clicked()
    assert ev == [("click",)]
    assert p.mini.canBecomeKeyWindow() is False


def test_history_menu_titles_and_pick(env):
    p, *_ = env
    ev, hist = _mini_env(p)
    menu = p._build_history_menu()
    assert menu.title() == "Recent"
    items = [menu.itemAtIndex_(i) for i in range(menu.numberOfItems())]
    assert not items[0].isEnabled()                    # "Recent" header
    entries = items[1:]
    assert len(entries) == 2
    t0 = str(entries[0].title())
    assert t0.startswith(pill_mod._truncate(hist[0]["text"], pill_mod.HISTORY_TEXT_CHARS))
    assert "…" in t0 and "2 min ago" in t0 and "pasted" in t0
    t1 = str(entries[1].title())
    assert t1.startswith("Hello there.") and "just now" in t1 and "discarded" in t1
    menu.performActionForItemAtIndex_(1)               # click the first entry
    assert ev == [("pick", hist[0]["text"])]           # full, untruncated text


def test_history_menu_caps_at_twenty(env):
    p, *_ = env
    p.set_mini_handlers(None, lambda: [{"text": f"t{i}", "status": "pasted", "app": "", "t": 0}
                                       for i in range(30)], None)
    spin(0.05)
    assert p._build_history_menu().numberOfItems() == 1 + 20


def test_history_menu_empty(env):
    p, *_ = env
    p.set_mini_handlers(None, lambda: [], None); spin(0.05)
    menu = p._build_history_menu()
    assert menu.numberOfItems() == 2
    item = menu.itemAtIndex_(1)
    assert str(item.title()) == "No transcriptions yet" and not item.isEnabled()


def test_history_menu_survives_broken_getter(env):
    p, *_ = env
    p.set_mini_handlers(None, lambda: 1 / 0, None); spin(0.05)
    assert str(p._build_history_menu().itemAtIndex_(1).title()) == "No transcriptions yet"


def test_handsfree_listening_click_stops(env):
    p, *_ = env
    stops = []
    p.set_state(AppState.LISTENING, ""); spin(0.05)
    assert p.panel.ignoresMouseEvents() and p.stop_click.isHidden()
    p.stop_click.on_click(False)
    spin(0.05)
    assert stops == []                                 # not clickable without hands-free
    p.set_handsfree(True, lambda: stops.append(1)); spin(0.05)
    assert not p.panel.ignoresMouseEvents()
    assert not p.stop_click.isHidden()
    assert not p.indicator.isHidden() and p.status.isHidden()    # the icon replaces "Listening…"
    assert not p.hint.isHidden() and str(p.hint.stringValue()) == "click to stop"
    p.stop_click.on_click(False)
    spin(0.05)
    assert stops == [1]
    p.set_handsfree(False); spin(0.05)
    p.set_state(AppState.LISTENING, "x"); spin(0.05)
    assert p.panel.ignoresMouseEvents() and p.stop_click.isHidden()
    assert not p.indicator.isHidden() and p.hint.isHidden()     # no "click to stop" without hands-free


def test_handsfree_before_listening(env):
    p, *_ = env
    stops = []
    p.set_handsfree(True, lambda: stops.append(1))
    p.set_state(AppState.LISTENING, ""); spin(0.05)
    assert not p.panel.ignoresMouseEvents()
    p.stop_click.on_click(False); spin(0.05)
    assert stops == [1]
    p.set_state(AppState.THINKING, ""); spin(0.05)     # handsfree only applies to LISTENING
    assert p.panel.ignoresMouseEvents() and p.stop_click.isHidden()


def test_set_watching_maps_to_mini_status(env):
    p, *_ = env
    p.set_watching(False); spin(0.05)
    assert p._mini_status == "paused"
    p.set_watching(True); spin(0.05)
    assert p._mini_status == "ready"
    for st in ("loading", "error", "bogus"):
        p.set_mini_status(st); spin(0.05)
    assert p._mini_status == "ready"                   # unknown -> ready
    p.set_mini_status("error"); spin(0.05)
    assert p._mini_status == "error"


def _shape(p):
    """Model bounds of the pill's mask path (what it settles on), in panel coords."""
    from Quartz import CGPathGetBoundingBox
    return CGPathGetBoundingBox(p.mask.path())


def test_morph_ends_at_target(env, monkeypatch):
    p, *_ = env
    monkeypatch.setattr(pill_mod, "_reduce_motion", lambda: False)
    p.set_state(AppState.LISTENING, "hi"); spin(0.02)
    panel_size = p.panel.frame().size
    spin(pill_mod.MORPH_S + 0.25)
    f, t = _shape(p), p._local_rect
    assert f.size.width == pytest.approx(t.size.width) and f.size.height == pytest.approx(t.size.height)
    assert p.content.frame().size.width == pytest.approx(t.size.width)
    p.set_state(AppState.PREVIEW, "Hello there, this is a longer transcript."); spin(0.05)
    assert p.panel.frame().size.width == panel_size.width            # the window never resizes
    assert p.panel.frame().size.height == panel_size.height
    p.set_state(AppState.IDLE); spin(pill_mod.FADE_S + 0.3)
    assert not p.panel.isVisible() and p._mini_shown
    # re-show mid-fade: ends at the full target, not the shrunk mini rect
    p.set_state(AppState.PREVIEW, "Hello there."); spin(pill_mod.MORPH_S + 0.2)
    p.set_state(AppState.IDLE); spin(0.08)
    p.set_state(AppState.PREVIEW, "Hello again."); spin(0.4)
    f, t = _shape(p), p._local_rect
    assert p.panel.isVisible() and not p._mini_shown
    assert f.size.width == pytest.approx(t.size.width) and f.size.height == pytest.approx(t.size.height)
    assert p.root.alphaValue() > 0.95 and p.content.alphaValue() > 0.95


def test_springs_set_model_values_and_use_core_animation(env, monkeypatch):
    """Shape changes are CASpringAnimations on the mask, with the model already at the target
    (so nothing snaps back when the animation ends)."""
    p, *_ = env
    monkeypatch.setattr(pill_mod, "_reduce_motion", lambda: False)
    p.set_state(AppState.LISTENING); spin(0.05)
    p.set_state(AppState.PREVIEW, "Run the tests and show me the diff."); spin(0.01)
    a = p.mask.animationForKey_("path")
    assert a is not None and a.isKindOfClass_(pill_mod.anim.CASpringAnimation)
    assert 0.2 < a.duration() <= pill_mod.anim.MAX_SPRING_S
    f, t = _shape(p), p._local_rect
    assert f.size.width == pytest.approx(t.size.width) and f.size.height == pytest.approx(t.size.height)
    assert p.shadow_layer.animationForKey_("shadowPath") is not None


def test_indicator_follows_state(env):
    p, *_ = env
    p.set_state(AppState.LISTENING); spin(0.05)
    assert p.ind.mode == "listening" and not p.indicator.isHidden()
    p.set_face_lost(True); spin(0.05)
    assert p.ind.mode == "no_face"
    p.set_face_lost(False); spin(0.05)
    assert p.ind.mode == "listening"
    p.set_state(AppState.THINKING); spin(0.05)
    assert p.ind.mode == "processing" and not p.indicator.isHidden()
    p.set_state(AppState.PREVIEW, "Hello."); spin(0.05)
    assert p.ind.mode == "off" and p.indicator.isHidden()
    p.set_state(AppState.SENT); spin(0.05)
    assert p.ind.mode == "done" and p.status.stringValue() == pill_mod.SENT_TEXT
    p.show_choices(["a", "b"]); spin(0.05)
    assert p.ind.mode == "off"
    p.set_state(AppState.IDLE); spin(pill_mod.FADE_S + 0.2)
    assert p.ind.mode == "off"


def test_listening_indicator_is_core_animation_not_a_timer(env, monkeypatch):
    """Continuous motion = CA animations added once (repeatCount inf); no NSTimer repeats."""
    p, *_ = env
    repeating = []
    real = pill_mod.NSTimer

    class SpyTimer:
        @staticmethod
        def scheduledTimerWithTimeInterval_repeats_block_(dt, repeats, block):
            if repeats:
                repeating.append(dt)
            return real.scheduledTimerWithTimeInterval_repeats_block_(dt, repeats, block)
    monkeypatch.setattr(pill_mod, "NSTimer", SpyTimer)
    monkeypatch.setattr(pill_mod, "_reduce_motion", lambda: False)
    p.set_state(AppState.LISTENING); spin(0.1)
    breathe = p.ind.glyph_host.animationForKey_("breathe")
    assert breathe is not None and breathe.repeatCount() == float("inf")
    p._act_sent = 0.0
    p.set_activity(0.9); spin(0.05)
    assert p.ind.glyph_host.animationForKey_("breathe") is not None   # level never restarts it
    assert p.ind.level == pytest.approx(0.9)
    assert p.ind.halo_host.opacity() > 0.5                            # model value, set once
    p.set_state(AppState.THINKING); spin(0.05)
    spin_a = p.ind.spinner.animationForKey_("spin")
    assert spin_a is not None and spin_a.repeatCount() == float("inf")
    assert p.ind.glyph_host.animationForKey_("breathe") is None
    p.set_mini_status("loading"); spin(0.05)
    assert p.m_box.animationForKey_("pulse") is not None
    p.set_mini_status("ready"); spin(0.05)
    assert p.m_box.animationForKey_("pulse") is None
    assert repeating == []
    assert not hasattr(p, "_timer")


def test_activity_is_throttled(env, monkeypatch):
    p, *_ = env
    sent = []
    monkeypatch.setattr(pill_mod.AppHelper, "callAfter", lambda fn, *a: sent.append(fn))
    p._act_sent = 0.0
    for i in range(30):                       # a burst of camera frames
        p.set_activity(i / 30)
    assert len(sent) == 1
    assert p._activity == pytest.approx(29 / 30)
    p.set_activity(5)                         # clamped
    assert p._activity == 1.0


def test_indicator_mode_mapping():
    from lippy.pill_anim import indicator_mode
    assert indicator_mode(AppState.LISTENING) == "listening"
    assert indicator_mode(AppState.LISTENING, face_lost=True) == "no_face"
    assert indicator_mode(AppState.THINKING) == "processing"
    assert indicator_mode(AppState.SENT) == "done"
    for st in (AppState.IDLE, AppState.PREVIEW, AppState.CONFIRM, AppState.ERROR):
        assert indicator_mode(st) == "off"
        assert indicator_mode(st, face_lost=True) == "off"


def test_indicator_accessibility_labels(env):
    p, *_ = env
    p.set_state(AppState.LISTENING); spin(0.05)
    assert "lips" in str(p.indicator.accessibilityLabel()).lower()
    p.set_face_lost(True); spin(0.05)
    assert "face" in str(p.indicator.accessibilityLabel()).lower()
    p.set_state(AppState.SENT); spin(0.05)
    assert str(p.indicator.accessibilityLabel()) == "Pasted"


def test_rounded_rect_paths_share_structure():
    """Paths CA interpolates between must have the same elements, whatever the radius."""
    from Quartz import CGPathApply
    from lippy.pill_anim import rounded_rect_path

    def kinds(path):
        out = []
        CGPathApply(path, None, lambda info, el: out.append(el.type))
        return out
    a = kinds(rounded_rect_path(0, 0, 44, 9, 4.5))
    b = kinds(rounded_rect_path(10, 90, 600, 300, 22))
    c = kinds(rounded_rect_path(0, 0, 10, 10, 0))
    assert a and a == b == c


def test_edit_does_not_activate_lippy_when_panel_takes_key(env):
    """Editing must never raise Home / Settings: the non-activating panel becomes key itself."""
    p, ev, fake, calls = env
    p.set_state(AppState.PREVIEW, "Hello there."); spin(0.05)
    p.main_click.on_click(False)
    spin(0.1)
    if p.panel.isKeyWindow():
        assert calls["self_activate"] == 0
    assert p.panel.styleMask() & pill_mod.NSWindowStyleMaskNonactivatingPanel
    p._finish_edit(False)
    spin(0.5)


def test_mini_progress_bar_and_label(env):
    p, *_ = env
    p.set_mini_progress(0.42, "Downloading lip-reading model 42%"); spin(0.05)
    assert p._mini_progress == 0.42
    assert p.mini_label.stringValue() == "Downloading model 42%"     # short form (pill.progress_label)
    assert not p.m_fill.isHidden() and not p.m_track.isHidden()
    w_rest = p.m_fill.bounds().size.width
    p._mini_set_hover(True)                                # hovered: label + bar under it
    assert p.m_fill.bounds().size.width > w_rest
    p.set_mini_progress(None); spin(0.05)
    assert p._mini_progress is None and p.mini_label.stringValue() == pill_mod.MINI_LABEL
    assert p.m_fill.isHidden()


# --- friendly error messages (lippy/messages.py) and the no-face state ---
def test_error_message_with_action_button(env):
    p, ev, fake, calls = env
    clicked = []
    p.show_message("Add your Claude key", "Lippy needs your key.", "Add key", lambda: clicked.append(1))
    spin(0.1)
    assert p.state == AppState.ERROR
    assert p.status.stringValue() == "Add your Claude key"
    assert p.main.stringValue() == "Lippy needs your key."
    assert not p.err_btn.isHidden() and p.err_btn_l.stringValue() == "Add key"
    assert p._interactive                      # the button takes clicks
    p.err_btn.on_click(False)
    spin(0.1)
    assert clicked == [1]
    assert p.state == AppState.IDLE


def test_error_message_without_action_is_not_clickable(env):
    p, ev, fake, calls = env
    p.show_message("Didn't see your lips move", "Exaggerate a little.")
    spin(0.1)
    assert p.err_btn.isHidden() and not p._interactive
    p.set_state(AppState.IDLE)
    spin(0.1)
    assert p._err is None


def test_face_lost_hint_while_listening(env):
    p, ev, fake, calls = env
    p.set_state(AppState.LISTENING)
    spin(0.05)
    p.set_face_lost(True)
    spin(0.05)
    assert not p.hint.isHidden() and p.hint.stringValue() == pill_mod.FACE_LOST_HINT
    p.set_state(AppState.THINKING)
    spin(0.05)
    assert p._face_lost is False


# --- edge glow (pill_anim.Glow) and live appearance changes ---
def test_glow_follows_state_and_settings(env):
    p, *_ = env
    p.set_glow_enabled(True); p.set_glow_style("chromatic"); spin(0.05)
    p.set_state(AppState.LISTENING); spin(0.05)
    assert p.glow.mode == "listening" and not p.glow.view.isHidden()
    p.set_face_lost(True); spin(0.05)
    assert p.glow.mode == "no_face"
    p.set_state(AppState.THINKING); spin(0.05)
    assert p.glow.mode == "processing"
    p.set_state(AppState.PREVIEW, "Hello."); spin(0.05)
    assert p.glow.mode == "waiting" and not p.glow.view.isHidden()   # the ring stays on
    p.show_choices(["Run the tests.", "Ran the tests."]); spin(0.05)
    assert p.glow.mode == "waiting" and not p.glow.view.isHidden()
    p._option_clicked(0); spin(0.05)                                  # edit
    assert p.is_editing() and p.glow.mode == "waiting" and not p.glow.view.isHidden()
    p.set_state(AppState.ERROR, "Nope."); spin(0.05)
    assert p.glow.mode == "waiting" and not p.glow.view.isHidden()
    p.set_state(AppState.SENT); spin(0.05)
    assert p.glow.mode == "done" and not p.glow.view.isHidden()
    p.set_state(AppState.LISTENING); spin(0.05)
    p.set_glow_enabled(False); spin(0.05)
    assert p.glow.mode == "off" and p.glow.view.isHidden()
    p.set_glow_enabled(True); spin(0.05)
    assert p.glow.mode == "listening"
    p.set_glow_style("soft"); spin(0.05)
    assert p.glow.style == "soft" and p.glow.mode == "listening"
    p.set_glow_style("bogus"); spin(0.05)
    assert p.glow.style == pill_mod.anim.DEFAULT_GLOW_STYLE


def test_glow_motion_is_core_animation(env, monkeypatch):
    p, *_ = env
    monkeypatch.setattr(pill_mod, "_reduce_motion", lambda: False)
    p.set_glow_enabled(True); p.set_glow_style("chromatic")
    p.set_state(AppState.LISTENING); spin(0.05)
    rot = p.glow.grad.animationForKey_("rotate")
    assert rot is not None and rot.repeatCount() == float("inf")
    p._act_sent = 0.0
    p.set_activity(1.0); spin(0.05)
    assert p.glow.grad.animationForKey_("rotate") is rot          # never re-added for the level
    assert p.glow.spinner.speed() > 1.5                           # speed via speed / timeOffset
    assert p.glow.mask.lineWidth() > pill_mod.anim.GLOW_LOOK["chromatic"]["line"]
    p.set_state(AppState.THINKING); spin(0.05)
    g, k = p.glow, pill_mod.anim
    assert g.grad.animationForKey_("rotate") is rot               # same turn, never restarted
    assert abs(g.spinner.speed() - k.GLOW_ROTATE_S["chromatic"] / k.GLOW_PROCESS_S["chromatic"]) < 0.01
    assert g.breathe.animationForKey_("breathe") is None and g.mask.lineWidth() == k.GLOW_LOOK["chromatic"]["line"]
    p.set_state(AppState.PREVIEW, "Hello."); spin(0.05)
    assert g.grad.animationForKey_("rotate") is rot and abs(g.spinner.speed() - k.GLOW_WAIT_SPEED) < 1e-3
    p.set_state(AppState.SENT); spin(0.05)
    assert g.grad.animationForKey_("rotate") is rot               # flows on, tinted green
    assert g.breathe.animationForKey_("flash") is None and g.breathe.opacity() == 1.0


def test_glow_flashes_when_shown_straight_into_done(env, monkeypatch):
    p, *_ = env
    monkeypatch.setattr(pill_mod, "_reduce_motion", lambda: False)
    p.set_glow_enabled(True); p.set_glow_style("chromatic"); spin(0.05)
    p.glow.set_mode("off")
    p.glow.set_mode("done")
    assert p.glow.breathe.animationForKey_("flash") is not None
    assert p.glow.breathe.opacity() == 0.0                        # model: gone after the flash


def test_glow_static_with_reduce_motion(env):
    p, *_ = env                                                   # env: Reduce Motion on
    p.set_glow_enabled(True)
    p.set_state(AppState.LISTENING); spin(0.05)
    assert p.glow.mode == "listening"
    assert p.glow.grad.animationForKey_("rotate") is None
    assert p.glow.breathe.animationForKey_("breathe") is None


def test_glow_settings_defaults():
    from lippy import settings
    assert settings.DEFAULTS["pill_glow"] is True
    assert settings.DEFAULTS["pill_glow_style"] in pill_mod.anim.GLOW_STYLES


def _rgb(cgcolor):
    from Quartz import CGColorGetComponents, CGColorGetNumberOfComponents
    n = CGColorGetNumberOfComponents(cgcolor)
    return tuple(round(c, 3) for c in CGColorGetComponents(cgcolor)[:n])


def test_appearance_switch_recolours_live(env):
    """Lippy's 'appearance' setting flips NSApp.appearance; hand-set CGColors must follow."""
    p, *_ = env
    app = AppKit.NSApplication.sharedApplication()
    old = app.appearance()
    try:
        app.setAppearance_(AppKit.NSAppearance.appearanceNamed_("NSAppearanceNameAqua"))
        spin(0.1)
        p._refresh_appearance()
        light = _rgb(p.m_cap.backgroundColor())
        app.setAppearance_(AppKit.NSAppearance.appearanceNamed_("NSAppearanceNameDarkAqua"))
        spin(0.1)                    # views get viewDidChangeEffectiveAppearance
        dark = _rgb(p.m_cap.backgroundColor())
        if dark == light:            # hidden panels may not be told: showing re-resolves anyway
            p._refresh_appearance()
            dark = _rgb(p.m_cap.backgroundColor())
        assert dark != light
        assert sum(dark[:3]) < sum(light[:3])          # the capsule is darker in dark mode
        # drawn backgrounds (hover / rows / buttons) are built at draw time, in the view's appearance
        v = pill_mod._click_view(bg=lambda: AppKit.NSColor.labelColor().colorWithAlphaComponent_(0.5))
        v.setFrame_(AppKit.NSMakeRect(0, 0, 20, 20))
        reds = []
        for name in ("NSAppearanceNameAqua", "NSAppearanceNameDarkAqua"):
            v.setAppearance_(AppKit.NSAppearance.appearanceNamed_(name))
            rep = v.bitmapImageRepForCachingDisplayInRect_(v.bounds())
            v.cacheDisplayInRect_toBitmapImageRep_(v.bounds(), rep)
            reds.append(rep.colorAtX_y_(10, 10).redComponent())
        assert reds[1] > reds[0] + 0.5                 # black-ish in light, white-ish in dark
    finally:
        app.setAppearance_(old)
        spin(0.05)


def test_done_state_mask_is_a_capsule_in_both_appearances(env):
    """'Pasted' is a capsule (radius = h / 2) in light and dark: the blur mask, the shadow path and
    the glow rim all match it (a rectangle in a screenshot = a capture taken mid-morph)."""
    from Quartz import CGPathEqualToPath
    p, *_ = env
    app = AppKit.NSApplication.sharedApplication()
    old = app.appearance()
    try:
        for name in ("NSAppearanceNameAqua", "NSAppearanceNameDarkAqua"):
            app.setAppearance_(AppKit.NSAppearance.appearanceNamed_(name))
            p.set_glow_enabled(True)
            for style in pill_mod.anim.GLOW_STYLES:
                p.set_glow_style(style)
                p.set_state(AppState.THINKING, "Can you refactor the roster export"); spin(0.05)
                p.set_state(AppState.SENT); spin(0.1)
                r = p._local_rect
                capsule = pill_mod.anim.rounded_rect_path(
                    r.origin.x, r.origin.y, r.size.width, r.size.height, r.size.height / 2)
                assert r.size.height == pill_mod.LISTEN_H and r.size.width < pill_mod.PILL_WIDTH
                assert CGPathEqualToPath(p.mask.path(), capsule), (name, style)
                assert CGPathEqualToPath(p.shadow_layer.shadowPath(), capsule), (name, style)
                assert CGPathEqualToPath(p.glow.mask.path(), capsule), (name, style)
                assert p.glow.mode == "done" and not p.glow.view.isHidden()
    finally:
        app.setAppearance_(old)
        spin(0.05)


# --- metallic glow and the "auto" style ---
def _with_appearance(name):
    app = AppKit.NSApplication.sharedApplication()
    app.setAppearance_(AppKit.NSAppearance.appearanceNamed_(name) if name else None)
    spin(0.1)


def test_metal_stops_are_neutral_with_two_opposite_speculars():
    anim = pill_mod.anim
    for dark in (False, True):
        stops = anim.metal_stops(dark)
        locs = [loc for loc, _ in stops]
        assert locs == sorted(locs) and locs[0] == 0.0 and locs[-1] == 1.0
        assert stops[0][1] == stops[-1][1]                        # seamless loop
        bright = max(sum(rgb) for _, rgb in stops)
        peaks = [loc for loc, rgb in stops if sum(rgb) == bright]
        assert len(peaks) == 2 and abs((peaks[1] - peaks[0]) - 0.5) < 1e-9   # opposite each other
        for _, (r, g, b) in stops:                                 # no hue: at most a cool whisper
            assert max(r, g, b) - min(r, g, b) <= 0.07 and b >= r
    # light mode has a darker body than dark mode, so the rim shows on white glass
    mean = lambda d: sum(sum(rgb) for _, rgb in anim.metal_stops(d)) / len(anim.metal_stops(d))  # noqa: E731
    assert mean(False) < mean(True)
    assert len(anim.glow_colors("listening", "metallic")) == len(anim.glow_locations("listening", "metallic"))
    assert anim.glow_locations("listening", "chromatic") is None


def test_metallic_glow_core_animation_once(env, monkeypatch):
    p, *_ = env
    monkeypatch.setattr(pill_mod, "_reduce_motion", lambda: False)
    calls = []
    monkeypatch.setattr(pill_mod.anim.Glow, "refresh_colors",
                        lambda self, *a, real=pill_mod.anim.Glow.refresh_colors: (calls.append(1), real(self, *a))[1])
    p.set_glow_enabled(True); p.set_glow_style("metallic"); spin(0.05)
    p.set_state(AppState.LISTENING); spin(0.05)
    g = p.glow
    assert g.style == "metallic" and g.drawn == "metallic"
    assert list(g.grad.locations()) == pill_mod.anim.glow_locations("listening", "metallic")
    assert not g.bevel.isHidden() and len(g.bevel.colors()) == 4
    rot = g.grad.animationForKey_("rotate")
    assert rot is not None and rot.repeatCount() == float("inf")
    assert rot.duration() == pill_mod.anim.GLOW_ROTATE_S["metallic"]
    assert g.breathe.animationForKey_("breathe") is not None
    n = len(calls)
    for lvl in (0.3, 0.7, 1.0):                                    # lips moving: no recolour, no re-add
        p._act_sent = 0.0
        p.set_activity(lvl); spin(0.05)
    assert g.grad.animationForKey_("rotate") is rot and len(calls) == n
    assert g.spinner.speed() > 1.5
    assert g.mask.lineWidth() > pill_mod.anim.GLOW_LOOK["metallic"]["line"]
    p.set_state(AppState.THINKING); spin(0.05)
    assert g.grad.animationForKey_("rotate") is rot and g.spinner.speed() > 1.0   # faster, same turn
    for st in (AppState.PREVIEW, AppState.SENT):
        p.set_state(st, "Hello."); spin(0.05)
        assert g.grad.animationForKey_("rotate") is rot and not g.view.isHidden()
        assert not g.bevel.isHidden() and g.bevel.opacity() == 1.0
    assert g.breathe.animationForKey_("flash") is None              # no reset, no flash
    # never a repeating timer: every repeating thing is a CA animation
    import threading
    assert not [t for t in threading.enumerate() if "glow" in t.name.lower()]


def test_metallic_static_with_reduce_motion(env):
    p, *_ = env                                                    # env: Reduce Motion on
    p.set_glow_enabled(True); p.set_glow_style("metallic")
    p.set_state(AppState.LISTENING); spin(0.05)
    assert p.glow.drawn == "metallic" and p.glow.mode == "listening"
    for layer in (p.glow.grad, p.glow.breathe, p.glow.bevel):
        for key in (layer.animationKeys() or []):              # only one-shot colour fades
            assert layer.animationForKey_(key).repeatCount() != float("inf"), key
    p.set_state(AppState.PREVIEW, "Hello."); spin(0.05)
    assert p.glow.mode == "waiting" and p.glow.grad.animationForKey_("rotate") is None
    p.set_state(AppState.SENT); spin(0.05)
    assert p.glow.mode == "done" and p.glow.grad.animationForKey_("rotate") is None
    assert not p.glow.view.isHidden()
    # the colour still changes, as a cross-fade
    fade = p.glow.grad.animationForKey_("colors")
    assert fade is not None and fade.repeatCount() != float("inf")


def test_auto_style_follows_appearance_live(env):
    """'auto' draws chromatic in light mode and metallic in dark, switching live."""
    p, *_ = env
    old = AppKit.NSApplication.sharedApplication().appearance()
    try:
        _with_appearance("NSAppearanceNameAqua")
        p.set_glow_enabled(True); p.set_glow_style("auto"); spin(0.05)
        p.set_state(AppState.LISTENING); spin(0.05)
        assert p.glow.style == "auto" and p.glow.drawn == "chromatic"
        assert p.glow.bevel.isHidden()
        _with_appearance("NSAppearanceNameDarkAqua")
        p.glow.refresh_colors()             # what viewDidChangeEffectiveAppearance does
        assert p.glow.drawn == "metallic" and p.glow.mode == "listening"
        assert not p.glow.bevel.isHidden() and p.glow.grad.locations() is not None
        _with_appearance("NSAppearanceNameAqua")
        p.glow.refresh_colors()
        assert p.glow.drawn == "chromatic" and p.glow.grad.locations() is None
        p.set_glow_style("metallic"); spin(0.05)                   # explicit wins in light mode
        assert p.glow.drawn == "metallic"
    finally:
        AppKit.NSApplication.sharedApplication().setAppearance_(old)
        spin(0.05)


def test_metallic_listening_glyph_is_monochrome_and_live(env):
    """Metallic: the listening glyph and its halo are near-white in dark mode, graphite in light,
    never indigo; chromatic / soft keep indigo; amber / green stay. Updates live on style and
    appearance changes."""
    p, *_ = env
    old = AppKit.NSApplication.sharedApplication().appearance()

    def glyph():
        return _rgb(p.ind.glyph.backgroundColor())

    def grey(c):
        return max(c[:3]) - min(c[:3]) < 0.06

    try:
        _with_appearance("NSAppearanceNameDarkAqua")
        p.set_glow_enabled(True); p.set_glow_style("metallic"); spin(0.05)
        p.set_state(AppState.LISTENING); spin(0.05)
        dark = glyph()
        assert grey(dark) and sum(dark[:3]) > 2.6                   # near-white
        assert grey(_rgb(p.ind.halo.backgroundColor()))
        _with_appearance("NSAppearanceNameAqua")
        p.ind.refresh_colors()                  # what viewDidChangeEffectiveAppearance does
        light = glyph()
        assert grey(light) and sum(light[:3]) < 1.0                 # dark graphite
        p.set_glow_style("chromatic"); spin(0.05)
        assert not grey(glyph())                                    # indigo again
        p.set_glow_style("auto"); spin(0.05)                        # auto: light -> chromatic
        assert not grey(glyph())
        _with_appearance("NSAppearanceNameDarkAqua")
        p.ind.refresh_colors()
        assert glyph() == dark                                      # auto in dark -> metallic
        p.set_face_lost(True); spin(0.4)
        amber = glyph()
        assert amber[0] > amber[2] + 0.4                            # no face stays amber
    finally:
        AppKit.NSApplication.sharedApplication().setAppearance_(old)
        spin(0.05)


# --- clicks outside the drawn pill must reach the windows behind the (large) panel ---
def test_pointer_over_pill_geometry():
    r = AppKit.NSMakeRect(100, 90, 200, 44)
    assert pill_mod.pointer_over_pill((200, 112), r)
    assert pill_mod.pointer_over_pill((103, 93), r)                 # just inside the inset edge
    assert not pill_mod.pointer_over_pill((101, 112), r)            # in the inset (halo) band
    assert not pill_mod.pointer_over_pill((200, 300), r)            # above: empty panel area
    assert not pill_mod.pointer_over_pill((50, 112), r)
    assert not pill_mod.pointer_over_pill((200, 112), None)


def test_panel_takes_mouse_only_over_the_pill(env):
    p, *_ = env
    ptr = p._test_pointer
    p.set_state(AppState.PREVIEW, "Hello there."); spin(0.05)
    assert p._interactive
    assert not p.panel.ignoresMouseEvents()                         # pointer over the pill
    r = p._shape_screen_rect()
    ptr.pt = (r.origin.x + r.size.width / 2, r.origin.y + r.size.height + 60)   # above it
    p._update_passthrough()
    assert p.panel.ignoresMouseEvents()                             # click goes to the window behind
    ptr.pt = (r.origin.x - 20, r.origin.y + 10)                     # beside it, in the shadow
    p._update_passthrough()
    assert p.panel.ignoresMouseEvents()
    ptr.pt = None                                                   # back over the pill
    p._update_passthrough()
    assert not p.panel.ignoresMouseEvents()
    # not interactive: never takes the mouse, even with the pointer on it
    p.set_state(AppState.THINKING, "x"); spin(0.05)
    assert p.panel.ignoresMouseEvents() and not p._interactive


def test_pointer_monitors_only_while_interactive(env):
    p, *_ = env
    assert getattr(p, "_pointer_monitors", None) is None
    p.set_state(AppState.PREVIEW, "Hello there."); spin(0.05)
    assert p._pointer_monitors is not None
    p.show_choices(["a", "b"]); spin(0.05)
    assert p._pointer_monitors is not None
    p.set_state(AppState.LISTENING); spin(0.05)                     # not hands-free: no clicks
    assert p._pointer_monitors is None and p.panel.ignoresMouseEvents()
    p.set_handsfree(True, lambda: None); spin(0.05)
    assert p._pointer_monitors is not None and not p.panel.ignoresMouseEvents()
    p.set_state(AppState.IDLE); spin(pill_mod.FADE_S + 0.2)
    assert p._pointer_monitors is None and p.panel.ignoresMouseEvents()


def test_passthrough_follows_the_shape_when_it_morphs(env):
    """The pill grows under a still pointer: the panel starts taking the mouse there."""
    p, *_ = env
    ptr = p._test_pointer
    p.set_handsfree(True, lambda: None)
    p.set_state(AppState.LISTENING); spin(0.05)                     # small listening pill
    small = p._shape_screen_rect()
    ptr.pt = (small.origin.x + small.size.width / 2 + 200, small.origin.y + 20)   # right of it
    p._update_passthrough()
    assert p.panel.ignoresMouseEvents()
    p.set_handsfree(False)
    p.set_state(AppState.PREVIEW, "A much wider preview pill that reaches the pointer."); spin(0.05)
    assert not p.panel.ignoresMouseEvents()                         # updated by the shape change


def test_edit_still_takes_clicks_and_keys(env):
    p, ev, *_ = env
    p.set_state(AppState.PREVIEW, "Hello there."); spin(0.05)
    p.main_click.on_click(False); spin(0.1)
    assert p.is_editing() and p.panel.canBecomeKeyWindow()
    assert not p.panel.ignoresMouseEvents()                         # pointer is on the field
    p.field.setStringValue_("Hello their.")
    p.delegate.control_textView_doCommandBySelector_(p.field, None, b"insertNewline:")
    spin(0.5)
    assert ev == [("submit", "Hello their.")]
    assert p.panel.ignoresMouseEvents() and p._pointer_monitors is None



def _mean_rgb(cgcolors):
    cols = [_rgb(c) for c in cgcolors]
    return [sum(c[i] for c in cols) / len(cols) for i in range(3)]


@pytest.mark.parametrize("style", ["metallic", "chromatic", "soft"])
def test_glow_rim_follows_the_morph_and_turns_green_on_paste(env, monkeypatch, style):
    """The ring stays on as the pill grows from listening into thinking / preview / choices /
    edit, its rim path is the pill's shape in each, and on accept it glides to green."""
    from Quartz import CGPathEqualToPath
    p, *_ = env
    monkeypatch.setattr(pill_mod, "_reduce_motion", lambda: False)
    old = AppKit.NSApplication.sharedApplication().appearance()
    try:
        for look in ("NSAppearanceNameDarkAqua", "NSAppearanceNameAqua"):
            _with_appearance(look)
            p.set_glow_enabled(True); p.set_glow_style(style); spin(0.05)
            p.set_state(AppState.LISTENING); spin(0.05)
            g = p.glow
            rot = g.grad.animationForKey_("rotate")
            assert rot is not None
            steps = [lambda: p.set_state(AppState.THINKING, "Reading your lips"),
                     lambda: p.set_state(AppState.PREVIEW, "Can you refactor the roster export?", "can you refactor"),
                     lambda: p.show_choices(["Run the tests.", "Ran the tests."]),
                     lambda: p._option_clicked(0)]
            for step in steps:
                step(); spin(0.05)
                r = p._local_rect
                shape = pill_mod.anim.rounded_rect_path(r.origin.x, r.origin.y, r.size.width, r.size.height,
                                                        p._radius(r))
                assert CGPathEqualToPath(g.mask.path(), shape)           # model path = the pill
                assert g.mask.animationForKey_("path") is not None       # springing there with it
                assert not g.view.isHidden() and g.grad.animationForKey_("rotate") is rot
            before = _mean_rgb(g.grad.colors())
            p.delegate.control_textView_doCommandBySelector_(p.field, None, b"insertNewline:")
            spin(0.05)
            p.set_state(AppState.SENT); spin(0.05)
            assert g.mode == "done" and g.grad.animationForKey_("rotate") is rot
            assert g.grad.animationForKey_("colors") is not None           # a glide, not a jump
            r, gr, b = _mean_rgb(g.grad.colors())
            assert gr > r + 0.1 and gr > b + 0.1 and gr - max(r, b) > before[1] - max(before[0], before[2])
            p.set_state(AppState.IDLE); spin(0.6)
    finally:
        AppKit.NSApplication.sharedApplication().setAppearance_(old)
        spin(0.05)
