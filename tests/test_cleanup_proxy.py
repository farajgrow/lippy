"""cleanup.clean() in account mode: the Anthropic SDK pointed at the Lippy claude-proxy with the
user's access token (mocked HTTP for both Supabase Auth and the proxy), and the mapping of the
proxy's 401/402/429 errors to user-facing notes."""
import json

import anthropic
import httpx2
import pytest

from lippy import account, cleanup, config
from tests.test_cleanup import CTX, HYPS, Recorder, _message_events, _ok

URL = "https://proj.supabase.co"
PROXY = URL + "/functions/v1/claude-proxy"
OUT = {"text": "Run the tests.", "confidence": 0.93, "matched_phrase": "run_tests", "notes": ""}


class Auth:
    """account._send stand-in: every refresh hands out access-<n>."""

    def __init__(self):
        self.n = 0
        self.refresh_status = 200

    def __call__(self, method, url, headers, body):
        assert url.startswith(URL + "/auth/v1/token?grant_type=refresh_token"), url
        if self.refresh_status != 200:
            return self.refresh_status, {"error_description": "Invalid Refresh Token"}
        self.n += 1
        return 200, {"access_token": f"access-{self.n}", "refresh_token": f"refresh-{self.n}",
                     "expires_in": 3600, "user": {"id": "u1", "email": "ada@tanda.co"}}


@pytest.fixture
def proxy(monkeypatch, tmp_path):
    """Signed-in account + a mock transport behind cleanup's real _get_client()."""
    monkeypatch.setattr(config, "CALIBRATION_FILE", tmp_path / "calibration.jsonl")
    monkeypatch.setenv("LIPPY_BACKEND_URL", URL)
    monkeypatch.setenv("LIPPY_BACKEND_ANON_KEY", "sb_publishable_test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dev-key-must-not-leak")
    auth = Auth()
    monkeypatch.setattr(account, "_send", auth)
    account._store.set(json.dumps({"refresh_token": "refresh-0", "id": "u1", "email": "ada@tanda.co"}))

    def install(responder):
        rec = Recorder(responder)
        monkeypatch.setattr(cleanup, "_HTTP_CLIENT", anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(rec)))
        monkeypatch.setattr(cleanup, "CLAUDE_MAX_RETRIES", 0)
        cleanup.reset_client()
        rec.auth = auth
        return rec
    return install


def _err(status, code=None, message="nope"):
    err = {"type": "error", "error": {"type": "x", "message": message}}
    if code:
        err["error"]["lippy_code"] = code
    return httpx2.Response(status, json=err, headers={"x-should-retry": "false"})


def test_signed_in_requests_go_to_the_proxy_with_the_user_token(proxy):
    rec = proxy(_ok(_message_events(json.dumps(OUT))))
    r = cleanup.clean(HYPS, CTX)
    assert r.text == "Run the tests."
    req = rec.requests[-1]
    assert str(req.url) == PROXY + "/v1/messages"
    assert req.headers["authorization"] == "Bearer access-1"
    assert "x-api-key" not in req.headers
    assert "sk-ant-dev" not in json.dumps(dict(req.headers))   # dev key never sent to the proxy
    # the proxy gets exactly what cleanup would send to Anthropic
    body = rec.body
    assert body["fallbacks"] == "default" and body["stream"] is True
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "server-side-fallback-2026-07-01" in req.headers.get("anthropic-beta", "")
    if config.CLAUDE_SPEED == "fast":
        assert body["speed"] == "fast"


def test_token_is_reused_until_near_expiry(proxy):
    rec = proxy(_ok(_message_events(json.dumps(OUT))))
    cleanup.clean(HYPS, CTX)
    cleanup.clean(HYPS, CTX)
    assert [q.headers["authorization"] for q in rec.requests] == ["Bearer access-1"] * 2
    assert rec.auth.n == 1


def test_401_refreshes_once_and_retries(proxy):
    calls = []

    def responder(req):
        calls.append(req.headers["authorization"])
        return _err(401, "not_signed_in") if len(calls) == 1 else _ok(_message_events(json.dumps(OUT)))(req)
    proxy(responder)
    r = cleanup.clean(HYPS, CTX)
    assert r.text == "Run the tests."
    assert calls == ["Bearer access-1", "Bearer access-2"]


def test_401_after_refresh_says_signed_out(proxy):
    proxy(lambda req: _err(401, "not_signed_in"))
    r = cleanup.clean(HYPS, CTX)
    assert r.text == "" and r.notes.startswith(cleanup.ACCOUNT_NOTE)
    assert "signed out" in r.notes.lower()


def test_revoked_refresh_token_says_signed_out(proxy):
    rec = proxy(_ok(_message_events(json.dumps(OUT))))
    rec.auth.refresh_status = 400
    r = cleanup.clean(HYPS, CTX)
    assert r.notes.startswith(cleanup.ACCOUNT_NOTE) and "sign in" in r.notes.lower()
    assert rec.requests == []                       # nothing sent without a token


@pytest.mark.parametrize("status,code,needle", [
    (402, "subscription_inactive", "subscription"),
    (402, "no_seat", "seats"),
    (402, "no_organisation", "invite"),
    (402, None, "subscription"),
    (429, "rate_limited", "wait a moment"),
    (429, "daily_cap", "today"),
    (503, "disabled", "paused"),
    (502, "upstream_auth", "admin"),
])
def test_proxy_errors_become_clear_messages(proxy, status, code, needle):
    rec = proxy(lambda req: _err(status, code))
    r = cleanup.clean(HYPS, CTX)
    assert r.text == ""
    assert r.notes.startswith(cleanup.ACCOUNT_NOTE), r.notes
    assert needle in r.notes.lower()
    assert len(rec.requests) == 1                   # no fast-mode retry for our own limits


def test_upstream_rate_limit_still_retries_at_standard_speed(proxy, monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_SPEED", "fast")
    seen = []

    def responder(req):
        seen.append(json.loads(req.content).get("speed"))
        return _err(429) if len(seen) == 1 else _ok(_message_events(json.dumps(OUT)))(req)
    proxy(responder)
    assert cleanup.clean(HYPS, CTX).text == "Run the tests."
    assert seen == ["fast", None]


def test_proxy_validation_error_is_a_plain_api_error(proxy):
    proxy(lambda req: _err(400, "invalid_request", "Model 'x' is not allowed."))
    r = cleanup.clean(HYPS, CTX)
    assert r.notes.startswith("API error 400")


def test_configured_but_signed_out_uses_direct_api_key(monkeypatch):
    monkeypatch.setenv("LIPPY_BACKEND_URL", URL)
    monkeypatch.setenv("LIPPY_BACKEND_ANON_KEY", "sb_publishable_test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dev")
    c = cleanup._get_client()
    assert "api.anthropic.com" in str(c.base_url)
    assert not cleanup._client_is_proxy


def test_developer_mode_401_is_not_an_account_message(monkeypatch, tmp_path):
    """Direct API-key mode keeps the old behaviour: a bad key is an API error, not 'sign in'."""
    monkeypatch.setattr(config, "CALIBRATION_FILE", tmp_path / "calibration.jsonl")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-bad")
    monkeypatch.setattr(cleanup, "_HTTP_CLIENT", None)
    client = anthropic.Anthropic(api_key="sk-ant-bad", max_retries=0, http_client=anthropic.DefaultHttpxClient(
        transport=httpx2.MockTransport(lambda req: _err(401))))
    monkeypatch.setattr(cleanup, "_get_client", lambda: client)
    r = cleanup.clean(HYPS, CTX)
    assert r.notes.startswith("API error 401")
