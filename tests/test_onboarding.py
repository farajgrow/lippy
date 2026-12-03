"""Onboarding gating logic (pure) + a window smoke test when a window server is available."""
import sys

import pytest

from lippy import onboarding, settings

ALL = {"camera": True, "accessibility": True, "input_monitoring": True}


def test_needs_onboarding_until_done():
    assert onboarding.needs_onboarding(perm=ALL, has_key=True)       # never finished
    settings.set("onboarding_done", True)
    assert not onboarding.needs_onboarding(perm=ALL, has_key=True)


@pytest.mark.parametrize("perm,key,missing", [
    (ALL, False, ["key"]),
    ({**ALL, "camera": False}, True, ["camera"]),
    ({**ALL, "input_monitoring": None}, True, ["input_monitoring"]),
    ({"camera": None, "accessibility": False, "input_monitoring": True}, False,
     ["camera", "accessibility", "key"]),
])
def test_missing_setup_reopens_after_done(perm, key, missing):
    settings.set("onboarding_done", True)
    assert onboarding.missing_setup(perm, key) == missing
    assert onboarding.needs_onboarding(perm=perm, has_key=key)


def test_first_step():
    assert onboarding.first_step(perm=ALL, has_key=True) == "welcome"
    settings.set("onboarding_step", "camera_check")       # e.g. after "Restart Lippy"
    assert onboarding.first_step(perm=ALL, has_key=True) == "camera_check"
    settings.update(onboarding_done=True, onboarding_step="")
    assert onboarding.first_step(perm={**ALL, "accessibility": False}, has_key=False) == "permissions"
    assert onboarding.first_step(perm=ALL, has_key=False) == "key"


def test_model_notice_falls_back(monkeypatch):
    from lippy import model_download
    for n in ("MODEL_NOTICE", "NOTICE_TEXT", "MODEL_LICENSE_NOTICE", "LICENSE_NOTICE", "NOTICE"):
        monkeypatch.delattr(model_download, n, raising=False)
    assert "non-commercial" in onboarding.model_notice_text()
    monkeypatch.setattr(model_download, "MODEL_NOTICE", "Custom  notice\ntext.", raising=False)
    assert onboarding.model_notice_text() == "Custom notice text."


def test_practice_match():
    assert onboarding.practice_match("Run the tests.", "Run the tests")
    assert onboarding.practice_match("Open a pull request.", "open a pull request")
    assert not onboarding.practice_match("Run the tests.", "")
    assert not onboarding.practice_match("Run the tests.", "Explain this error.")


def test_practice_timed_out():
    assert not onboarding.practice_timed_out(None, 1000.0)
    assert not onboarding.practice_timed_out(100.0, 100.0 + onboarding.PRACTICE_TIMEOUT_S - 1)
    assert onboarding.practice_timed_out(100.0, 100.0 + onboarding.PRACTICE_TIMEOUT_S)


def test_apply_org_switches_without_restart(monkeypatch):
    from lippy import config
    from lippy.org import load_org
    monkeypatch.setattr(config, "ORG", "")
    onboarding.apply_org("tanda")
    assert settings.get("org") == "tanda" and config.ORG == "tanda"
    assert load_org().org_name == "Tanda"
    onboarding.apply_org("")
    assert load_org().org_name == ""


def test_restart_command():
    cmd = onboarding.restart_command("/Applications/Lippy.app", [])
    assert cmd[-1] == "/Applications/Lippy.app" and "open -n" in cmd[2]
    dev = onboarding.restart_command(None, ["--no-wake"])
    assert dev[-3:] == ["-m", "lippy.app", "--no-wake"] and sys.executable in dev


def test_save_key_resets_client(monkeypatch, tmp_path):
    from lippy import cleanup, keystore
    monkeypatch.setattr(keystore, "KEY_FILE", tmp_path / "env")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cleanup._client = object()
    onboarding.save_key("sk-ant-test-123")
    assert cleanup._client is None
    assert "ANTHROPIC_API_KEY=sk-ant-test-123" in (tmp_path / "env").read_text()
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def _api_error(cls_name, status, message, err_type):
    anthropic = pytest.importorskip("anthropic")
    import httpx2 as httpx
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    body = {"type": "error", "error": {"type": err_type, "message": message}}
    return getattr(anthropic, cls_name)(f"Error code: {status} - {body}",
                                        response=httpx.Response(status, request=req), body=body)


def _client_raising(exc, calls=None):
    class Client:
        def __init__(self, **kw):
            if calls is not None:
                calls.append(("init", kw))
            self.messages = self

        def create(self, **kw):
            if calls is not None:
                calls.append(("create", kw))
            if exc is not None:
                raise exc
            return object()
    return Client


def test_check_key_makes_a_real_one_token_call():
    from lippy import config
    calls = []
    ok, msg = onboarding.check_key("sk-ant-x", client_factory=_client_raising(None, calls))
    assert ok and msg is None
    (_, init), (_, create) = calls
    assert init["max_retries"] == 0 and init["api_key"] == "sk-ant-x" and init["timeout"] <= 15
    assert create["model"] == config.CLAUDE_MODEL and create["max_tokens"] == 1


def test_check_key_uses_sdk_by_default(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    monkeypatch.setattr(anthropic, "Anthropic", _client_raising(ConnectionError("Connection refused")))
    ok, msg = onboarding.check_key("sk-ant-x")
    assert not ok and msg.kind == "network" and "reach Anthropic" in msg.title


@pytest.mark.parametrize("cls,status,text,etype,ok,kind,needle", [
    ("BadRequestError", 400, "Your credit balance is too low to access the Anthropic API. Please go to "
     "Plans & Billing to upgrade or purchase credits.", "invalid_request_error", False, "no_credit",
     "console.anthropic.com/settings/billing"),
    ("AuthenticationError", 401, "invalid x-api-key", "authentication_error", False, "invalid_key",
     "rejected"),
    ("PermissionDeniedError", 403, "Your API key does not have permission to use the specified resource.",
     "permission_error", False, "invalid_key", "permission"),
    ("NotFoundError", 404, "model: claude-x", "not_found_error", False, "invalid_key", "model"),
    ("RateLimitError", 429, "Number of request tokens has exceeded your rate limit", "rate_limit_error",
     True, "rate_limit", "busy"),
    ("InternalServerError", 529, "Overloaded", "overloaded_error", True, "overloaded", "busy"),
])
def test_check_key_maps_api_errors(cls, status, text, etype, ok, kind, needle):
    import anthropic
    name = cls if hasattr(anthropic, cls) else "APIStatusError"
    exc = _api_error(name, status, text, etype)
    got_ok, msg = onboarding.check_key("sk-ant-x", client_factory=_client_raising(exc))
    assert got_ok is ok and msg.kind == kind
    assert needle in (msg.title + " " + msg.detail)


def test_check_key_no_credit_from_payment_required():
    import anthropic
    if not hasattr(anthropic, "PaymentRequiredError"):
        pytest.skip("SDK has no PaymentRequiredError")
    exc = _api_error("PaymentRequiredError", 402, "payment required", "billing_error")
    ok, msg = onboarding.check_key("sk-ant-x", client_factory=_client_raising(exc))
    assert not ok and msg.kind == "no_credit"


def test_check_key_network_errors():
    anthropic = pytest.importorskip("anthropic")
    import httpx2 as httpx
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    for exc in (anthropic.APIConnectionError(request=req), anthropic.APITimeoutError(request=req)):
        ok, msg = onboarding.check_key("sk-ant-x", client_factory=_client_raising(exc))
        assert not ok and msg.kind == "network"


def test_from_exception_reads_credit_from_body():
    from lippy import messages
    exc = _api_error("BadRequestError", 400, "Your credit balance is too low to access the Anthropic API.",
                     "invalid_request_error")
    exc.args = ("Error code: 400",)        # terse str(e): the body alone must be enough
    assert messages.from_exception(exc).kind == "no_credit"


def test_settings_test_api_key_uses_check_key(monkeypatch):
    from lippy import keystore, settings_window
    monkeypatch.setenv(keystore.VAR, "sk-ant-x")
    exc = _api_error("BadRequestError", 400, "Your credit balance is too low.", "invalid_request_error")
    monkeypatch.setattr(onboarding, "check_key",
                        lambda key, timeout=15.0: onboarding.key_check_result(exc))
    assert "no credit" in settings_window.test_api_key()
    monkeypatch.setattr(onboarding, "check_key", lambda key, timeout=15.0: (True, None))
    assert settings_window.test_api_key() == "Key works ✓"
    rl = _api_error("RateLimitError", 429, "rate limited", "rate_limit_error")
    monkeypatch.setattr(onboarding, "check_key", lambda key, timeout=15.0: onboarding.key_check_result(rl))
    assert settings_window.test_api_key().startswith("Key works ✓")
    monkeypatch.delenv(keystore.VAR)
    assert settings_window.test_api_key() == "No key set."


def test_step_order_and_aliases():
    assert onboarding.STEPS == ("welcome", "permissions", "key", "camera_check", "try", "tune", "done")
    assert onboarding.STEPS.index("tune") == onboarding.STEPS.index("try") + 1
    assert onboarding.STEP_ALIASES["practice"] == "try"
    settings.set("onboarding_step", "practice")           # saved by an older build
    assert onboarding.first_step(perm=ALL, has_key=True) == "try"
    settings.set("onboarding_step", "tune")               # "Restart Lippy" mid-tune
    assert onboarding.first_step(perm=ALL, has_key=True) == "tune"
    settings.set("onboarding_step", "")


def test_setup_done_doesnt_need_the_tune_up():
    """Tuning is recommended, never required: setup counts as done without it."""
    settings.update(onboarding_done=True, tune_skipped=True)
    assert not onboarding.needs_onboarding(perm=ALL, has_key=True)


def test_try_match_accepts_close_results():
    m = onboarding.try_match
    assert m("Run the tests", "Run the tests.")
    assert m("Run the tests", "run the test")              # one word off in three
    assert m("Open a pull request", "Open a PR.")          # spoken form
    assert m("Sounds good to me", "Sounds good to me!")
    assert not m("Run the tests", "")
    assert not m("Run the tests", "Explain this error")
    assert not m("Sounds good to me", "See you tomorrow")
    assert onboarding.word_error_rate("run the tests", "run the test") == pytest.approx(1 / 3)
    assert onboarding.practice_match is onboarding.try_match


def test_try_button_toggles_on_any_listening_clip():
    """Bug: the Practice step's Stop didn't stop. The button follows the app's real state."""
    assert onboarding.try_button("idle") == ("Start", "start", True)
    assert onboarding.try_button("error") == ("Start", "start", True)
    assert onboarding.try_button("listening") == ("Stop", "stop", True)
    for busy in ("thinking", "preview", "confirm", "sent"):
        assert onboarding.try_button(busy)[1:] == ("", False)


def test_try_flow_happy_path_and_feedback():
    f = onboarding.TryFlow(["Run the tests", "Sounds good to me"])
    assert f.phase == "ready" and f.instruction(0.0) == 1
    f.on_app_state("listening", 10.0)
    assert f.instruction(10.5) == 2 and f.instruction(10.0 + onboarding.TRY_LET_GO_AFTER_S) == 3
    f.on_app_state("thinking", 12.0)
    assert f.phase == "thinking" and f.feedback()[0] == "Reading your lips…"
    f.on_event("preview", "Run the tests.")
    assert f.instruction(13.0) == 4
    f.on_app_state("sent", 13.5)                 # polled states never undo an event
    f.on_event("pasted", "Run the tests.")
    assert f.phase == "pasted" and f.ok == [True, False] and f.feedback()[1] == "ok"
    f.advance()
    assert f.target == "Sounds good to me" and f.phase == "ready"
    f.on_app_state("listening", 20.0)
    f.on_event("pasted", "Sounds like a plan")
    assert f.phase == "mismatch"
    text, tone = f.feedback()
    assert text == "Close! It read “Sounds like a plan”. Try again, a bit more exaggerated." and tone == "warn"
    f.retry()
    assert f.phase == "ready" and f.instruction(21.0) == 1
    f.advance()
    assert f.finished and f.phase == "done"


def test_try_flow_shake_error_timeout_and_cancelled_hold():
    f = onboarding.TryFlow()
    f.on_app_state("listening", 1.0)
    f.on_app_state("idle", 1.2)                  # hold turned into a chord
    assert f.phase == "ready"
    f.on_app_state("listening", 2.0)
    f.on_event("preview", "Run the tests")
    f.on_event("discarded", "Run the tests", "discarded")
    assert f.phase == "discarded" and "head shake" in f.feedback()[0]
    f.on_event("discarded", "Run the tests", "preview timed out")
    assert "timed out" in f.feedback()[0]
    from lippy import messages
    f.on_event("error", "", messages.for_kind("no_motion"))
    assert f.phase == "error" and f.feedback()[1] == "warn"
    f.retry()
    f.on_app_state("listening", 100.0)
    f.on_app_state("thinking", 101.0)
    f.on_app_state("thinking", 101.0 + onboarding.PRACTICE_TIMEOUT_S)
    assert f.phase == "error" and f.feedback()[0] == onboarding.PRACTICE_TIMEOUT_TEXT


@pytest.mark.parametrize("profile,code,general", [("code", 30, 0), ("general", 0, 30), ("both", 15, 15)])
def test_tune_sentences_by_profile(profile, code, general):
    got = onboarding.tune_sentences(profile, seed="spk-0000abcd")
    assert len(got) == onboarding.TUNE_TARGET == 30
    assert sum(i.startswith("te_") for i, _ in got) == code
    assert sum(i.startswith("tg_") for i, _ in got) == general
    assert len({i for i, _ in got}) == 30
    assert got == onboarding.tune_sentences(profile, seed="spk-0000abcd")      # stable on restart
    assert onboarding.tune_target(profile) == 30


def test_tune_sentence_sets_are_mouthable():
    for kind in ("code", "general"):
        items = onboarding.load_tune_set(kind)
        assert len(items) >= onboarding.TUNE_TARGET
        for sid, text in items:
            assert 3 <= len(text.split()) <= 10, text
            assert sid.startswith("te_" if kind == "code" else "tg_")
    from lippy import contrib
    for f in onboarding.TUNE_SETS.values():          # same format as sentences.yaml
        assert contrib.load_sentences(contrib.SENTENCES_FILE.parent / f)


def test_tune_min_matches_adapter_and_time_text():
    adapter = pytest.importorskip("lippy.adapter")
    assert onboarding.TUNE_MIN == adapter.ADAPTER_MIN_TRAIN + adapter.ADAPTER_MIN_HOLDOUT
    assert onboarding.tune_minutes(30) == 5
    assert onboarding.tune_time_text(30) == "About 5 minutes · 30 sentences (it can train once you have 10)"
    assert settings.get("writing_profile") == "both" and onboarding.writing_profile() == "both"
    settings.set("writing_profile", "nonsense")
    assert onboarding.writing_profile() == "both"


def test_tune_result_text_is_the_users_own_measurement():
    from types import SimpleNamespace as NS
    text, tone = onboarding.tune_result_text(NS(improved=True, base_wer=0.33, adapted_wer=0.18, n_holdout=3))
    assert text.startswith("On the 3 sentences it didn't train on, your error rate went from 33% → 18%.")
    assert "rough guide" in text and tone == "ok"
    text, tone = onboarding.tune_result_text({"improved": False, "base_wer": 0.3, "adapted_wer": 0.31,
                                              "n_holdout": 6})
    assert text.startswith("No measurable improvement yet (30% → 31% on the 6 sentences it didn't "
                           "train on), so it stays off.") and "rough guide" not in text
    text, tone = onboarding.tune_result_text(ValueError("need at least 10 labelled clips"))
    assert "didn't finish" in text and tone == "warn"
    assert onboarding.tune_result_text(None) == ("", "info")
    # never a canned "X% better" claim: every number comes from the result
    import re
    assert not re.search(r"\d+% (better|more accurate)", " ".join(
        str(v) for k, v in vars(onboarding).items() if isinstance(v, str)))


def test_tune_session_saves_local_only_clips(tmp_path):
    import numpy as np
    from lippy import contrib
    items = onboarding.tune_sentences("code", 3, seed="x")
    s = onboarding.make_tune_session(items, root=tmp_path)
    assert [p.sentence_id for p in s.plan] == [i for i, _ in items]
    assert {p.condition for p in s.plan} == {onboarding.TUNE_CONDITION}
    s.begin_take()

    class F:
        landmarks = object()

        def __init__(self, k):
            self.mouth = np.full((96, 96), (k * 37) % 255, np.uint8)
    for k in range(30):
        s.on_frame(F(k))
    q = s.end_take()
    assert q.ok, q.problems
    p = s.keep()
    import json
    label = json.loads(p.with_suffix(".json").read_text())
    assert label["consent_version"] == contrib.LOCAL_ONLY_VERSION and label["text"] == items[0][1].lower()
    assert s.done_count() == 1 and s.current.sentence_id == items[1][0]
    assert onboarding.recorded_tune_clips(tmp_path) == 1
    # a restarted setup resumes after the recorded sentence
    s2 = onboarding.make_tune_session(items, root=tmp_path)
    assert s2.current.sentence_id == items[1][0]


def test_start_tune_runs_in_background_and_reports(monkeypatch):
    import threading
    from types import SimpleNamespace as NS
    done = threading.Event()
    onboarding._tune_run.update(training=False, outcome=None)

    def fake_tune(app, on_progress=None, on_done=None):
        on_progress(0.5, "Training…")
        on_done(NS(improved=True, base_wer=0.4, adapted_wer=0.2, n_holdout=3))
        done.set()
    settings.set("tune_skipped", True)
    assert onboarding.start_tune(None, tune_fn=fake_tune)
    assert done.wait(5)
    assert onboarding._tune_run["outcome"].improved and not onboarding._tune_run["training"]
    assert settings.get("tune_skipped") is False
    assert onboarding.tune_started_or_done()
    assert "40% → 20%" in onboarding.done_tune_text()[0]
    onboarding._tune_run.update(training=False, outcome=None)
    assert "skipped" in onboarding.done_tune_text()[0]


def test_learn_disclosure_fallback():
    import sys as _sys
    if "lippy.learn" not in _sys.modules:
        try:
            import lippy.learn  # noqa: F401
        except ImportError:
            assert onboarding.learn_disclosure() == onboarding.LEARN_FALLBACK
    assert "Settings → Advanced → Tune Lippy to my lips" in onboarding.TUNE_LATER


class _Cam:
    error = None

    def latest(self):
        return object()

    def add_listener(self, fn):
        pass

    def remove_listener(self, fn):
        pass


def _fake_app():
    import threading

    from lippy.types import AppState

    class FakeApp:
        camera = _Cam()
        reader_ready = threading.Event()
        reader_error = None
        model_progress = 1.0
        state = AppState.IDLE

        def __init__(self):
            self.log = []
            self.sink = None
            self.capture = None
            self.reader_ready.set()

        def _log(self, m):
            pass

        def begin_practice(self, sink):
            self.log.append("begin")
            self.sink = sink

        def end_practice(self):
            self.log.append("end")
            self.sink = None

        def begin_capture(self, sink):
            self.capture = sink

        def end_capture(self):
            self.capture = None

        def practice_toggle(self):
            if self.state == AppState.LISTENING:
                self.practice_stop()
                return False
            self.state = AppState.LISTENING
            return True

        def practice_stop(self):
            self.log.append("stop")
            if self.state == AppState.LISTENING:
                self.state = AppState.THINKING

        def accept_model_notice(self):
            settings.set("model_notice_accepted", True)
    return FakeApp()


def _window(monkeypatch, app):
    AppKit = pytest.importorskip("AppKit")
    monkeypatch.setattr(onboarding, "_perm_status", lambda: dict(ALL))
    monkeypatch.setattr(onboarding, "_has_key", lambda: True)
    try:
        AppKit.NSApplication.sharedApplication()
        c = onboarding._Onboarding(app)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cannot create a window here: {e!r}")
    monkeypatch.setattr(c, "open", lambda step: c.go(step))
    return c


def test_window_builds_every_step(monkeypatch):
    app = _fake_app()
    c = _window(monkeypatch, app)
    try:
        for step in onboarding.STEPS:
            c.go(step)
            assert c.step == step
        c.go("practice")                       # Home checklist's old name
        assert c.step == "try" and app.log[-1] == "begin"
        c.go("welcome")
        c._go_next()
        assert settings.get("model_notice_accepted") is True and c.step == "permissions"
        c.go("tune")
        assert c.next.title() == "Skip for now"
        c._go_next()                           # skip, with the warning shown on the page
        assert c.step == "done" and settings.get("tune_skipped") is True
        assert "end" in app.log
        for view in ("record", "train", "intro"):
            c._tune_switch(view)
            assert c._tune_view == view
        c.go("done")
        monkeypatch.setattr(c, "close", lambda: None)
        c._go_next()
        assert settings.get("onboarding_done") is True
    finally:
        c._leave_step()
        c.win.orderOut_(None)


def test_try_step_stop_button_stops_and_types_result(monkeypatch):
    from lippy.types import AppState
    app = _fake_app()
    c = _window(monkeypatch, app)
    try:
        c.go("try")
        assert c.try_btn.title() == "Start"
        c._try_toggle()                                  # Start
        assert app.state == AppState.LISTENING and c.try_btn.title() == "Stop"
        c._try_toggle()                                  # the same button stops and submits
        assert app.log[-1] == "stop" and app.state == AppState.THINKING
        c._try_tick()
        assert c._try.phase == "thinking"
        # a hotkey-started clip is stoppable from the button too
        app.state = AppState.LISTENING
        c._try_tick()
        assert c.try_btn.title() == "Stop"
        c._try_toggle()
        assert app.log[-1] == "stop"
        app.state = AppState.PREVIEW
        app.sink("preview", "Run the tests.", None)
        assert c._try.instruction(0) == 4 and not c.try_arrow.isHidden()
        app.sink("pasted", "Run the tests.", None)
        for _ in range(40):
            c._try_tick()
        assert c.try_field.stringValue() == "Run the tests." and c.try_check.stringValue() == "✓"
        assert settings.get("practice_done") is True
        c._try_advance_at = 0.0
        c._try_tick()
        assert c._try.i == 1 and c.try_field.stringValue() == "Message #general"
        app.state = AppState.IDLE
        app.sink("pasted", "Something else entirely", None)
        assert c._try.phase == "mismatch" and not c.try_retry.isHidden()
        c._try_retry()
        assert c._try.phase == "ready"
    finally:
        c._leave_step()
        c.win.orderOut_(None)


def _layout_problems(view, skip=()):
    """Visible sibling views whose frames overlap, views poking out of their parent, and wrapping
    labels too short for their text, anywhere under `view`."""
    from AppKit import NSBox, NSMakeRect, NSTextField, NSView
    out = []

    def shown(v):
        return not v.isHidden() and v.alphaValue() > 0.01 and v not in skip

    def walk(parent):
        # our own views only: an NSBox's content view, a plain NSView's subviews (not AppKit's
        # private drawing views inside boxes, buttons and fields)
        if isinstance(parent, NSBox):
            walk(parent.contentView())
            return
        if type(parent) is not NSView:
            return
        kids = [v for v in parent.subviews() if shown(v)]
        pb = parent.bounds()
        for v in kids:
            f = v.frame()
            if (f.origin.x < pb.origin.x - 0.5 or f.origin.y < pb.origin.y - 0.5
                    or f.origin.x + f.size.width > pb.origin.x + pb.size.width + 0.5
                    or f.origin.y + f.size.height > pb.origin.y + pb.size.height + 0.5):
                out.append(("outside", v, parent))
            if isinstance(v, NSTextField) and v.cell().wraps() and v.stringValue():
                need = v.cell().cellSizeForBounds_(NSMakeRect(0, 0, f.size.width, 10000)).height
                if need > f.size.height + 0.5:
                    out.append(("too short", v, v.stringValue()))
        for i, a in enumerate(kids):
            for b in kids[i + 1:]:
                fa, fb = a.frame(), b.frame()
                if (fa.origin.x < fb.origin.x + fb.size.width - 0.5
                        and fb.origin.x < fa.origin.x + fa.size.width - 0.5
                        and fa.origin.y < fb.origin.y + fb.size.height - 0.5
                        and fb.origin.y < fa.origin.y + fa.size.height - 0.5):
                    out.append(("overlap", a, b))
        for v in kids:
            walk(v)
    walk(view)
    return out


def test_try_step_layout_never_overlaps(monkeypatch):
    """Every Try it state: nothing overlaps, pokes out, or is cut off (the old layout piled the
    feedback, buttons and hints on top of each other)."""
    import time as _time

    from lippy import messages
    app = _fake_app()
    c = _window(monkeypatch, app)
    try:
        c.go("try")
        tr = c._try
        long_msg = max(messages.CATALOG.values(), key=lambda m: len(f"{m.title}. {m.detail}"))

        def states():
            yield "initial"
            for i in range(3):
                tr.i, tr.phase, tr.listen_since = i, "listening", _time.monotonic()
                yield f"mouth {i + 1}"
            tr.i = 0
            tr.listen_since = _time.monotonic() - 5
            yield "let go"
            tr.phase = "thinking"
            yield "thinking"
            tr.phase = "preview"
            yield "preview"
            tr.phase, tr.got, tr.ok[0] = "pasted", "Run the tests.", True
            c._try_typed = "Run the tests."
            c._celebrate()
            c.try_party.setAlphaValue_(1.0)
            yield "pasted"
            c._try_next()
            c._try_sent_lines = ["Run the tests.", "Sounds good to me."]
            tr.i, tr.phase, tr.got = 2, "mismatch", "Open a full request " * 4
            c._try_typed = tr.got
            yield "mismatch"
            tr.phase, tr.why = "error", "timeout"
            yield "timeout"
            tr.why, tr.message = "", long_msg
            yield "error"
            tr.phase, tr.message = "discarded", None
            yield "discarded"
            c._try_sent_lines.append("Open a pull request.")
            tr.i, tr.phase, tr.ok = 3, "done", [True] * 3
            yield "done"
            app.reader_ready.clear()
            app.model_progress = 0.42
            yield "downloading"

        for name in states():
            c._try_render()
            c.win.contentView().layoutSubtreeIfNeeded()
            bad = _layout_problems(c.body, skip=(c.try_caret,))
            assert not bad, f"{name}: {bad}"
    finally:
        app.reader_ready.set()
        c._leave_step()
        c.win.orderOut_(None)


def test_try_step_waits_for_the_model(monkeypatch):
    app = _fake_app()
    app.reader_ready.clear()
    app.model_progress = 0.42
    c = _window(monkeypatch, app)
    try:
        c.go("try")
        assert not c.try_btn.isEnabled()
        assert "once the lip model is ready" in c.try_status.stringValue()
        assert "42%" in c.try_status.stringValue() and not c.try_bar.isHidden()
        assert c.next.isEnabled()                         # can skip ahead
    finally:
        c._leave_step()
        c.win.orderOut_(None)
        app.reader_ready.set()


def test_leaving_try_mid_preview_never_pastes_elsewhere(monkeypatch):
    from lippy.types import AppState
    app = _fake_app()
    cancelled = []
    app._on_pill_cancel = lambda: (cancelled.append(1), app.sink("discarded", "x", "discarded"))
    c = _window(monkeypatch, app)
    try:
        c.go("try")
        app.state = AppState.PREVIEW
        app.sink("preview", "Run the tests.", None)
        c.go("tune")                                   # Next while the preview is still up
        assert cancelled == [1] and app.sink is None   # thrown away, then practice ended
        c.go("try")
        app.state = AppState.THINKING                  # a clip still being read...
        c.go("tune")
        assert app.sink is not None                    # ...its late result is caught
        app.sink("preview", "late", None)
        assert cancelled == [1, 1] and app.sink is None
    finally:
        c._leave_step()
        c.win.orderOut_(None)


def test_home_checklist_tune_action(monkeypatch):
    from lippy import home_api
    monkeypatch.setattr(onboarding, "recorded_tune_clips", lambda root=None: 3)
    assert home_api.HomeAPI._tune_action() == "open_setup:tune"
    monkeypatch.setattr(onboarding, "recorded_tune_clips", lambda root=None: onboarding.TUNE_MIN)
    assert home_api.HomeAPI._tune_action() == "tune_now"
    assert {"try", "tune"} <= set(home_api.SETUP_STEPS)
