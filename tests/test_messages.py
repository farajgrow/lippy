"""lippy/messages.py: raw notes / exceptions -> friendly, actionable messages."""
import pytest

from lippy import messages


@pytest.mark.parametrize("note,kind", [
    ('error: TypeError: "Could not resolve authentication method. Expected one of api_key, '
     'auth_token, or credentials to be set."', "no_key"),
    ("API error 401: Error code: 401 - {'type': 'error', 'error': {'type': 'authentication_error', "
     "'message': 'invalid x-api-key'}, 'request_id': 'req_1'}", "invalid_key"),
    ("API error 429: rate_limit_error: Number of request tokens has exceeded your rate limit", "rate_limit"),
    ("API error 529: Overloaded", "overloaded"),
    ("API error 500: internal server error", "overloaded"),
    ("API error 400: Your credit balance is too low to access the Anthropic API.", "no_credit"),
    ("API error (APIConnectionError): Connection error.", "network"),
    ("API error (APITimeoutError): Request timed out.", "network"),
    ("refused (category: cyber)", "refused"),
    ("Lip-reading model failed to load: RuntimeError: boom", "model_failed"),
    ("Camera unavailable: cannot open camera 0 (check macOS camera permission)", "camera_denied"),
    ("Camera unavailable: cannot open camera 1", "camera_missing"),
    ("Camera is not delivering frames (in use by another app?)", "camera_stalled"),
    ("Camera stopped delivering frames", "camera_stalled"),
    ("could not parse structured output: Expecting value", "claude_error"),
])
def test_classify_notes(note, kind):
    assert messages.from_note(note).kind == kind


def test_every_catalog_entry_is_friendly():
    for kind, m in messages.CATALOG.items():
        assert m.kind == kind
        assert m.title and "Error" not in m.title and "repr" not in m.title
        assert bool(m.action) == bool(m.action_label), kind
        if m.action:
            assert (m.action in ("key", "permissions", "camera_check", "diagnostics", "setup", "model_fix", "cleanup_choice")
                    or m.action.startswith(("settings:", "url:https://"))), m.action


def test_actions_for_key_and_camera():
    assert messages.for_kind("no_key").action == "cleanup_choice"
    assert messages.for_kind("no_key").action_label == "Choose…"
    assert messages.for_kind("invalid_key").action == "key"
    assert messages.for_kind("camera_denied").action == "settings:camera"
    assert messages.for_kind("no_accessibility").action == "settings:accessibility"


def test_model_downloading_shows_percent():
    m = messages.for_kind("model_downloading", percent=43.4)
    assert "43%" in m.title


def test_unknown_note_is_generic_and_scrubbed():
    m = messages.from_note("weird failure sk-ant-api03-SECRETSECRETSECRET happened")
    assert m.kind == "internal"
    assert m.title == "Something went wrong"
    assert "SECRET" not in m.detail
    assert m.action == "diagnostics"


def test_account_notes_pass_through():
    m = messages.from_note("account: Your team's monthly limit is used up.")
    assert m.kind == "account"
    assert m.title == "Your team's monthly limit is used up."


def test_from_exception_uses_status_code():
    class E(Exception):
        status_code = 401
    assert messages.from_exception(E("nope")).kind == "invalid_key"

    class R(Exception):
        status_code = 429
    assert messages.from_exception(R("slow down")).kind == "rate_limit"
    assert messages.from_exception(ConnectionError("Connection refused")).kind == "network"


def test_real_sdk_exceptions():
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")
    req = httpx.Request("GET", "https://api.anthropic.com/v1/models/x")
    e = anthropic.AuthenticationError("invalid x-api-key", response=httpx.Response(401, request=req),
                                      body=None)
    assert messages.from_exception(e).kind == "invalid_key"
    e = anthropic.APIConnectionError(request=req)
    assert messages.from_exception(e).kind == "network"
    try:
        anthropic.Anthropic(api_key=None, auth_token=None).models.retrieve("claude-opus-5-5")
    except Exception as ex:  # noqa: BLE001  (no key configured)
        if "authentication" in str(ex).lower():
            assert messages.from_exception(ex).kind == "no_key"
