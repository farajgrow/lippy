"""lippy.account: Supabase Auth REST calls (mocked HTTP), token refresh, Keychain storage."""
import json
import time

import pytest

from lippy import account

URL = "https://proj.supabase.co"
ANON = "sb_publishable_test"


class FakeAuth:
    """Stands in for account._send: records calls, answers like Supabase Auth."""

    def __init__(self):
        self.calls = []
        self.refresh_n = 0
        self.refresh_status = 200

    def session(self, n):
        return {"access_token": f"access-{n}", "refresh_token": f"refresh-{n}", "expires_in": 3600,
                "token_type": "bearer", "user": {"id": "user-1", "email": "ada@tanda.co"}}

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, headers, body))
        path = url[len(URL):]
        assert headers["apikey"] == ANON
        if path == "/auth/v1/otp":
            return 200, {}
        if path == "/auth/v1/verify":
            return (200, self.session(0)) if body["token"] == "123456" else (403, {"msg": "Token has expired or is invalid"})
        if path.startswith("/auth/v1/token?grant_type=refresh_token"):
            if self.refresh_status != 200:
                return self.refresh_status, {"error_description": "Invalid Refresh Token"}
            assert body["refresh_token"] == f"refresh-{self.refresh_n}"
            self.refresh_n += 1
            return 200, self.session(self.refresh_n)
        if path == "/auth/v1/logout":
            return 204, {}
        if path == "/rest/v1/rpc/my_account":
            return 200, {"signed_in": True, "org": {"name": "Tanda"}, "subscription_status": "active"}
        raise AssertionError(f"unexpected {method} {path}")

    def paths(self):
        return [c[1][len(URL):] for c in self.calls]


@pytest.fixture
def auth(monkeypatch):
    monkeypatch.setenv("LIPPY_BACKEND_URL", URL + "/")
    monkeypatch.setenv("LIPPY_BACKEND_ANON_KEY", ANON)
    fake = FakeAuth()
    monkeypatch.setattr(account, "_send", fake)
    return fake


def test_not_configured_means_developer_mode():
    assert not account.configured()
    assert not account.use_proxy()
    assert account.current_user() is None
    assert account.auth_header() == {}
    with pytest.raises(account.AccountError):
        account.request_code("ada@tanda.co")


def test_sign_in_with_code_stores_refresh_token_in_keychain(auth):
    account.request_code("  Ada@Tanda.co ")
    assert auth.calls[0][3] == {"email": "ada@tanda.co", "create_user": True}
    assert "Authorization" not in auth.calls[0][2]      # auth endpoints need only the apikey

    user = account.verify_code("ada@tanda.co", "123 456")
    assert user == {"id": "user-1", "email": "ada@tanda.co"}
    assert auth.calls[1][3] == {"type": "email", "email": "ada@tanda.co", "token": "123456"}
    stored = json.loads(account._store.value)
    assert stored == {"refresh_token": "refresh-0", "id": "user-1", "email": "ada@tanda.co"}
    assert "access" not in account._store.value          # access token stays in memory only
    assert account.signed_in() and account.use_proxy()
    assert account.proxy_url() == URL + "/functions/v1/claude-proxy"
    assert account.auth_header() == {"Authorization": "Bearer access-0"}


def test_wrong_code_is_a_clear_error(auth):
    with pytest.raises(account.AccountError, match="wrong or has expired"):
        account.verify_code("ada@tanda.co", "000000")
    assert not account.signed_in()


def test_bad_email_rejected_without_network(auth):
    with pytest.raises(account.AccountError, match="email"):
        account.request_code("not-an-email")
    assert auth.calls == []


def test_access_token_refreshes_near_expiry_and_rotates_refresh_token(auth, monkeypatch):
    account.verify_code("ada@tanda.co", "123456")
    assert account.access_token() == "access-0"            # fresh: no network
    assert auth.paths().count("/auth/v1/token?grant_type=refresh_token") == 0

    monkeypatch.setattr(account, "_expires_at", time.time() + 30)   # inside the refresh margin
    assert account.access_token() == "access-1"
    assert json.loads(account._store.value)["refresh_token"] == "refresh-1"   # rotated + saved

    assert account.access_token(force_refresh=True) == "access-2"


def test_session_survives_restart_via_keychain(auth):
    account.verify_code("ada@tanda.co", "123456")
    account._reset()                                       # app restart: memory gone, Keychain kept
    assert account.current_user() == {"id": "user-1", "email": "ada@tanda.co"}
    assert account.access_token() == "access-1"            # refreshed from the stored token


def test_revoked_refresh_token_signs_out(auth):
    account.verify_code("ada@tanda.co", "123456")
    account._reset()
    auth.refresh_status = 400
    assert account.access_token() is None
    assert account._store.value is None
    assert not account.signed_in()


def test_server_error_on_refresh_keeps_session(auth):
    account.verify_code("ada@tanda.co", "123456")
    account._reset()
    auth.refresh_status = 500
    with pytest.raises(account.AccountError):
        account.access_token()
    assert account._store.value is not None              # transient: don't sign the user out


def test_sign_out_revokes_and_forgets(auth):
    account.verify_code("ada@tanda.co", "123456")
    account.sign_out()
    method, url, headers, _ = auth.calls[-1]
    assert url == URL + "/auth/v1/logout" and headers["Authorization"] == "Bearer access-0"
    assert account._store.value is None
    assert account.current_user() is None and not account.use_proxy()


def test_account_info_uses_user_token(auth):
    account.verify_code("ada@tanda.co", "123456")
    info = account.account_info()
    assert info["org"]["name"] == "Tanda"
    assert auth.calls[-1][2]["Authorization"] == "Bearer access-0"
    assert account.account_info(refresh_now=False) == info


def test_token_provider_for_the_sdk(auth):
    with pytest.raises(account.AccountError):
        account.token_provider()
    account.verify_code("ada@tanda.co", "123456")
    tok = account.token_provider()
    assert tok.token == "access-0" and tok.expires_at == 0
    assert account.token_provider(force_refresh=True).token == "access-1"


def test_network_failure_is_account_error(monkeypatch):
    monkeypatch.setenv("LIPPY_BACKEND_URL", "http://127.0.0.1:9")    # discard port: refused
    monkeypatch.setenv("LIPPY_BACKEND_ANON_KEY", ANON)
    monkeypatch.setattr(account, "HTTP_TIMEOUT_S", 2.0)
    with pytest.raises(account.AccountError, match="Couldn't reach"):
        account.request_code("ada@tanda.co")


def test_keychain_rejects_unsafe_names():
    with pytest.raises(ValueError):
        account.Keychain('Lippy" -A')
