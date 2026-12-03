"""lippy/screen_context.py with the Accessibility API mocked (no real AX calls)."""
import threading
import time
from types import SimpleNamespace

import pytest

from lippy import context, screen_context, settings
from lippy.types import ScreenContext


class El(dict):
    """A fake AXUIElement: attribute name -> value."""
    __hash__ = object.__hash__


class FakeAX:
    kAXValueCFRangeType = 4

    def __init__(self, system, delay=0.0):
        self.system = system
        self.delay = delay
        self.calls = []

    def AXUIElementCreateSystemWide(self):
        return self.system

    def AXUIElementSetMessagingTimeout(self, el, t):
        return 0

    def AXUIElementCopyAttributeValue(self, el, name, _):
        self.calls.append(name)
        if self.delay:
            time.sleep(self.delay)
        if isinstance(el, El) and name in el:
            return 0, el[name]
        return -25205, None

    def AXUIElementCopyParameterizedAttributeValue(self, el, name, param, _):
        self.calls.append(name)
        if name == "AXStringForRange" and "_text" in el:
            loc, n = param
            return 0, el["_text"][loc:loc + n]
        return -25205, None

    def AXValueCreate(self, typ, rng):
        return tuple(rng)

    def AXValueGetValue(self, value, typ, _):
        return True, SimpleNamespace(location=value[0], length=value[1])


def _tree(field, title="cleanup.py — lippy"):
    window = El(AXTitle=title)
    field["AXWindow"] = window
    return El(AXFocusedUIElement=field)


@pytest.fixture
def ax(monkeypatch):
    def install(system, delay=0.0):
        fake = FakeAX(system, delay)
        monkeypatch.setattr(screen_context, "_ax", lambda: fake)
        return fake
    return install


def test_reads_title_selection_and_text_before_cursor(ax):
    text = "def build_request(hyps):\n    return push_the_arm(" + "x" * 10
    field = El(AXRole="AXTextArea", AXValue=text, AXSelectedText="build_request",
               AXSelectedTextRange=(len(text) - 10, 0), AXNumberOfCharacters=len(text))
    ax(_tree(field))
    s = screen_context.collect("com.microsoft.VSCode", tab_title="", enabled=True)
    assert s.title == "cleanup.py — lippy"
    assert s.selected == "build_request"
    assert s.before_cursor == text[:-10]
    assert "project 'lippy'" in s.hint and "cleanup.py" in s.hint


def test_long_text_capped_and_huge_value_uses_string_for_range(ax):
    big = "a" * 30_000 + " push the arm"
    field = El(AXRole="AXTextArea", _text=big, AXSelectedTextRange=(len(big), 0),
               AXNumberOfCharacters=len(big))   # no AXValue read needed
    fake = ax(_tree(field, title="t" * 1000))
    s = screen_context.collect("com.apple.Terminal", enabled=True)
    assert "AXStringForRange" in fake.calls and "AXValue" not in fake.calls
    assert s.before_cursor.endswith("push the arm")
    assert len(s.before_cursor) <= screen_context.MAX_BEFORE
    assert len(s.title) <= screen_context.MAX_TITLE


@pytest.mark.parametrize("attrs", [{"AXRole": "AXSecureTextField"},
                                   {"AXRole": "AXTextField", "AXSubrole": "AXSecureTextField"}])
def test_secure_field_is_never_read(ax, attrs):
    field = El(AXValue="hunter2", AXSelectedText="hunter2", AXSelectedTextRange=(7, 0), **attrs)
    fake = ax(_tree(field, title="Sign in"))
    s = screen_context.collect("com.google.Chrome", enabled=True)
    assert s.selected == "" and s.before_cursor == ""
    assert "AXValue" not in fake.calls and "AXSelectedText" not in fake.calls
    assert s.title == "Sign in"


def test_password_manager_reads_nothing(ax):
    fake = ax(_tree(El(AXRole="AXTextArea", AXValue="secret"), title="Vault — 1Password"))
    s = screen_context.collect("com.1password.1password", tab_title="x", enabled=True)
    assert s.is_empty() and fake.calls == []


def test_secrets_are_redacted(ax):
    text = "export ANTHROPIC_API_KEY=sk-ant-api03-AbCdEfGhIjKlMnOpQrStUv "  # fake key; scan-public: allow
    ax(_tree(El(AXRole="AXTextArea", AXValue=text, AXSelectedTextRange=(len(text), 0))))
    s = screen_context.collect("com.apple.Terminal", enabled=True)
    assert "sk-ant" not in s.before_cursor and "[redacted]" in s.before_cursor


def test_timeout_returns_quickly_with_partial_result(ax):
    field = El(AXRole="AXTextArea", AXValue="abc", AXSelectedTextRange=(3, 0))
    ax(_tree(field), delay=0.05)   # each AX message takes 50 ms: whole read would be ~0.4 s
    t0 = time.monotonic()
    s = screen_context.collect("com.apple.TextEdit", enabled=True, timeout_s=0.12)
    assert time.monotonic() - t0 < 0.3
    assert isinstance(s, ScreenContext) and s.before_cursor == ""
    # a stuck read blocks a second one from piling up; once it ends, reads work again
    screen_context._busy.acquire()
    screen_context._busy.release()


def test_ax_errors_never_raise(monkeypatch):
    def boom():
        raise RuntimeError("no pyobjc")
    monkeypatch.setattr(screen_context, "_ax", boom)
    assert screen_context.collect("x", tab_title="Pull requests", enabled=True).tab_title == "Pull requests"


def test_respects_setting(ax):
    fake = ax(_tree(El(AXRole="AXTextArea", AXValue="x")))
    settings.set("screen_context", False)
    assert screen_context.collect("com.apple.TextEdit") is None
    assert fake.calls == []
    settings.set("screen_context", True)
    assert screen_context.collect("com.apple.TextEdit") is not None


def test_title_hints():
    assert screen_context.title_hint("com.todesktop.230313mzl4w4u92", "● app.py — lippy — Cursor") \
        == "editor file 'app.py', project 'lippy'"
    assert "'~/Projects/lippy'" in screen_context.title_hint("com.googlecode.iterm2", "~/Projects/lippy (zsh)")
    assert screen_context.title_hint("com.apple.Safari", "anything") == ""


def test_frontmost_attaches_screen_and_tab_title(monkeypatch):
    context._cache.update(bundle=None, t=0.0, value="")
    seen = {}

    def fake_collect(bundle, tab_title=""):
        seen.update(bundle=bundle, tab=tab_title)
        return ScreenContext(title="w", tab_title=tab_title)
    monkeypatch.setattr(screen_context, "collect", fake_collect)
    monkeypatch.setattr(context, "_front_app", lambda: ("Google Chrome", "com.google.Chrome"))
    monkeypatch.setattr(context, "_browser_text",
                        lambda b: "https://github.com/x/lippy/pulls\nPull requests · x/lippy")
    ctx = context.frontmost()
    assert seen == {"bundle": "com.google.Chrome", "tab": "Pull requests · x/lippy"}
    assert ctx.screen.tab_title == "Pull requests · x/lippy"
    assert context.tab_title("https://a.b/c Title here") == "Title here"


def test_frontmost_survives_screen_failure(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError
    monkeypatch.setattr(screen_context, "collect", boom)
    monkeypatch.setattr(context, "_front_app", lambda: ("Notes", "com.apple.Notes"))
    assert context.frontmost().screen is None


# --- redaction -------------------------------------------------------------------
# All keys below are fake / AWS's documented examples.  scan-public: allow
@pytest.mark.parametrize("text, secret, keep", [
    ("aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",  # scan-public: allow
     "wJalrXUtnFEMI", "aws_secret_access_key = "),  # scan-public: allow
    ("AWS secret wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY here", "K7MDENG", "AWS secret "),  # scan-public: allow
    ("id AKIAIOSFODNN7EXAMPLE and ASIAIOSFODNN7EXAMPLE", "IOSFODNN7", "id "),  # scan-public: allow
    ("password: hunter2", "hunter2", "password: "),
    ('"password": "hunter 2"', "hunter", '"password": '),
    ("postgres://user:pass@host", "user:pass", "postgres://"),
    ("api_key=sk-ant-api03-xyz", "sk-ant", "api_key="),
    ('token = "abc"', "abc", "token = "),
    ("export DB_PASSWORD=letmein", "letmein", "export DB_PASSWORD="),
    ("x-api-key: abc123", "abc123", "x-api-key: "),
])
def test_redacts_secrets(text, secret, keep):
    out = screen_context.redact(text)
    assert secret not in out and "[redacted]" in out and out.startswith(keep)


def test_url_credentials_keep_scheme_and_host():
    assert screen_context.redact("postgres://user:pass@host") == "postgres://[redacted]@host"
    assert screen_context.redact("see https://example.com/a?b=1") == "see https://example.com/a?b=1"


@pytest.mark.parametrize("text", [
    "the key point is that we ship on Friday",
    "Key: the idea is simple",
    "the monkey: bananas",
    "a secret plan and a token gesture",
    "/opt/src/lippy/lippy/screen_context.py",
    "def build_request(hyps): return push_the_arm()",
])
def test_ordinary_prose_untouched(text):
    assert screen_context.redact(text) == text


def test_aws_secret_in_field_is_redacted(ax):
    text = "AWS_SECRET wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    ax(_tree(El(AXRole="AXTextArea", AXValue=text, AXSelectedTextRange=(len(text), 0))))
    s = screen_context.collect("com.apple.Terminal", enabled=True)
    assert "wJalr" not in s.before_cursor and "[redacted]" in s.before_cursor


# --- is_secure fails closed ------------------------------------------------------
class ErrAX(FakeAX):
    """AXRole / AXSubrole answer with a real error (e.g. kAXErrorCannotComplete)."""
    def __init__(self, system, fail):
        super().__init__(system)
        self.fail = fail

    def AXUIElementCopyAttributeValue(self, el, name, _):
        if name in self.fail:
            self.calls.append(name)
            return -25204, None
        return super().AXUIElementCopyAttributeValue(el, name, _)


@pytest.mark.parametrize("field, fail", [
    (El(AXValue="hunter2", AXSelectedText="hunter2", AXSelectedTextRange=(7, 0)), ()),  # no role
    (El(AXRole="AXTextField", AXValue="hunter2", AXSelectedText="hunter2"), ("AXRole",)),
    (El(AXRole="AXTextField", AXValue="hunter2", AXSelectedText="hunter2"), ("AXSubrole",)),
])
def test_unknown_role_is_treated_as_secure(monkeypatch, field, fail):
    fake = ErrAX(_tree(field, title="Sign in"), fail)
    monkeypatch.setattr(screen_context, "_ax", lambda: fake)
    s = screen_context.collect("com.google.Chrome", enabled=True)
    assert s.selected == "" and s.before_cursor == "" and s.title == "Sign in"
    assert "AXValue" not in fake.calls and "AXSelectedText" not in fake.calls


def test_is_secure_rules(monkeypatch):
    monkeypatch.setattr(screen_context, "_ax", lambda: FakeAX(None))
    assert screen_context.is_secure(None)
    assert not screen_context.is_secure(El(AXRole="AXTextArea"))       # no subrole: normal
    assert screen_context.is_secure(El(AXRole="AXTextField", AXSubrole="AXSecureTextField"))

    def boom():
        raise RuntimeError
    monkeypatch.setattr(screen_context, "_ax", boom)
    assert screen_context.is_secure(El(AXRole="AXTextArea"))
