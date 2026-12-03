"""Lippy account: Supabase Auth sign-in by emailed 6-digit code, tokens in the macOS Keychain.

Flow: request_code(email) emails a one-time code (Supabase "magic link" email, whose template
shows {{ .Token }}); verify_code(email, code) exchanges it for a session. The refresh token (and
the email, for the menu) live in the login Keychain; the short-lived access token only in
memory. access_token() refreshes it shortly before it expires. Supabase rotates refresh tokens,
so every refresh writes the new one back.

Settings: config.BACKEND_URL / BACKEND_ANON_KEY (env LIPPY_BACKEND_URL / LIPPY_BACKEND_ANON_KEY
override), config.KEYCHAIN_SERVICE. Plain urllib, no Supabase SDK. Never logs token values.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

from lippy import config

HTTP_TIMEOUT_S = 10.0
REFRESH_MARGIN_S = 60          # refresh this long before the access token expires
KEYCHAIN_ACCOUNT = "session"


class AccountError(Exception):
    """Sign-in problem with a message fit to show the user."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------- settings
def backend_url() -> str:
    return (os.environ.get("LIPPY_BACKEND_URL") or config.BACKEND_URL or "").strip().rstrip("/")


def anon_key() -> str:
    return (os.environ.get("LIPPY_BACKEND_ANON_KEY") or config.BACKEND_ANON_KEY or "").strip()


def configured() -> bool:
    """A backend is set up for this build (otherwise Lippy runs in developer API-key mode)."""
    return bool(backend_url() and anon_key())


def proxy_url() -> str:
    """Base URL for the Anthropic SDK: the SDK appends /v1/messages."""
    return backend_url() + "/functions/v1/claude-proxy"


# --------------------------------------------------------------------- keychain
class Keychain:
    """One generic-password item via /usr/bin/security. The secret goes over stdin (`security -i`)
    as hex, so it never appears in a process argument list."""

    def __init__(self, service: str, account: str = KEYCHAIN_ACCOUNT):
        if not re.fullmatch(r"[A-Za-z0-9._-]+", service) or not re.fullmatch(r"[A-Za-z0-9._-]+", account):
            raise ValueError("keychain service/account must be [A-Za-z0-9._-]")
        self.service, self.account = service, account

    def get(self) -> str | None:
        r = subprocess.run(["security", "find-generic-password", "-s", self.service, "-a", self.account, "-w"],
                           capture_output=True, text=True)
        return r.stdout.rstrip("\n") if r.returncode == 0 else None

    def set(self, value: str) -> None:
        cmd = f'add-generic-password -U -s "{self.service}" -a "{self.account}" -X {value.encode().hex()}\n'
        r = subprocess.run(["security", "-i"], input=cmd, capture_output=True, text=True)
        if r.returncode != 0 or "error" in (r.stderr or "").lower():
            raise AccountError("Couldn't save your sign-in to the Keychain.")

    def delete(self) -> None:
        subprocess.run(["security", "delete-generic-password", "-s", self.service, "-a", self.account],
                       capture_output=True, text=True)


_store = None   # replaced in tests with an in-memory object that has get/set/delete


def _keychain():
    global _store
    if _store is None:
        _store = Keychain(config.KEYCHAIN_SERVICE)
    return _store


# --------------------------------------------------------------------- HTTP
def _send(method: str, url: str, headers: dict, body: dict | None) -> tuple[int, dict]:
    """One JSON request. Returns (status, parsed body or {}). Network failure -> AccountError."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise AccountError(f"Couldn't reach the Lippy server ({getattr(e, 'reason', e)}).") from None
    try:
        parsed = json.loads(raw) if raw else {}
    except ValueError:
        parsed = {}
    return status, parsed if isinstance(parsed, (dict, list)) else {}


def _call(method: str, path: str, body: dict | None = None, bearer: str | None = None) -> tuple[int, dict]:
    if not configured():
        raise AccountError("No Lippy server is configured.")
    headers = {"apikey": anon_key(), "Content-Type": "application/json", "Accept": "application/json"}
    if bearer:   # auth endpoints need only the apikey; RPCs act as the signed-in user
        headers["Authorization"] = f"Bearer {bearer}"
    return _send(method, backend_url() + path, headers, body)


def _error_text(body: dict, fallback: str) -> str:
    if isinstance(body, dict):
        for k in ("msg", "error_description", "message"):
            if isinstance(body.get(k), str) and body[k]:
                return body[k]
    return fallback


# --------------------------------------------------------------------- session state
_lock = threading.RLock()
_access: str | None = None
_expires_at: float = 0.0
_user: dict | None = None      # {"id", "email"}; mirrors the Keychain item
_info: dict | None = None      # last my_account() result, for the menu
_checked = False               # Keychain already read (so "signed out" needs no subprocess)


def _reset() -> None:
    """Forget in-memory state (tests; the Keychain item is untouched)."""
    global _access, _expires_at, _user, _info, _checked
    _access, _expires_at, _user, _info, _checked = None, 0.0, None, None, False


def _load() -> dict | None:
    raw = _keychain().get()
    if not raw:
        return None
    try:
        d = json.loads(raw)
    except ValueError:
        return None
    return d if isinstance(d, dict) and d.get("refresh_token") else None


def _save_session(s: dict) -> None:
    """Store a Supabase session response (access_token, refresh_token, expires_in, user)."""
    global _access, _expires_at, _user
    user = s.get("user") or {}
    if not s.get("access_token") or not s.get("refresh_token"):
        raise AccountError("The server returned an incomplete session.")
    prev = _user or {}
    _user = {"id": user.get("id") or prev.get("id"), "email": user.get("email") or prev.get("email")}
    _keychain().set(json.dumps({"refresh_token": s["refresh_token"], **_user}))
    _access = s["access_token"]
    exp = s.get("expires_at")
    _expires_at = float(exp) if exp else time.time() + float(s.get("expires_in") or 3600)


def _clear() -> None:
    global _access, _expires_at, _user, _info, _checked
    _access, _expires_at, _user, _info, _checked = None, 0.0, None, None, True
    _keychain().delete()


# --------------------------------------------------------------------- public API
def request_code(email: str) -> None:
    """Email a one-time sign-in code. New addresses get an account (their org is decided by
    invite or email domain on the server)."""
    email = (email or "").strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise AccountError("That doesn't look like an email address.")
    status, body = _call("POST", "/auth/v1/otp", {"email": email, "create_user": True})
    if status == 429:
        raise AccountError("Too many codes requested. Wait a minute and try again.", status)
    if status >= 400:
        raise AccountError(_error_text(body, f"Couldn't send the code (error {status})."), status)


def verify_code(email: str, code: str) -> dict:
    """Exchange the emailed code for a session. Returns current_user()."""
    email = (email or "").strip().lower()
    code = re.sub(r"\s+", "", code or "")
    if not code:
        raise AccountError("Enter the code from the email.")
    status, body = _call("POST", "/auth/v1/verify", {"type": "email", "email": email, "token": code})
    if status >= 400:
        raise AccountError(_error_text(body, "That code didn't work.") if status != 403
                           else "That code is wrong or has expired. Request a new one.", status)
    with _lock:
        _save_session(body)
        return dict(_user or {})


def refresh() -> str | None:
    """Get a new access token with the stored refresh token. Returns it, or None when signed out.
    A rejected refresh token (revoked, expired, already rotated) signs the user out."""
    with _lock:
        stored = _load()
        if not stored:
            _clear()
            return None
        global _user
        _user = {"id": stored.get("id"), "email": stored.get("email")}
        status, body = _call("POST", "/auth/v1/token?grant_type=refresh_token",
                             {"refresh_token": stored["refresh_token"]})
        if status in (400, 401, 403):
            _clear()
            return None
        if status >= 400:
            raise AccountError(_error_text(body, f"Couldn't refresh your sign-in (error {status})."), status)
        _save_session(body)
        return _access


def access_token(force_refresh: bool = False) -> str | None:
    """A valid access token, refreshing when it is (nearly) expired or `force_refresh`."""
    with _lock:
        if not force_refresh and _access and time.time() < _expires_at - REFRESH_MARGIN_S:
            return _access
        return refresh()


def auth_header() -> dict:
    """{"Authorization": "Bearer <access token>"} when signed in, else {}."""
    tok = access_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def current_user() -> dict | None:
    """{"id", "email"} of the signed-in user, from memory or the Keychain (no network)."""
    global _user, _checked
    u = _user
    if u is not None or _checked:   # fast path: no lock, so the menu never waits on a refresh
        return dict(u) if u else None
    with _lock:
        if _user is None:
            stored = _load()
            if stored:
                _user = {"id": stored.get("id"), "email": stored.get("email")}
        _checked = True
        return dict(_user) if _user else None


def signed_in() -> bool:
    return current_user() is not None


def use_proxy() -> bool:
    """Claude calls should go through the backend (configured and signed in)."""
    return configured() and signed_in()


def sign_out() -> None:
    """Revoke the session on the server (best effort) and forget it locally."""
    with _lock:
        tok = _access if _access and time.time() < _expires_at else None
        _clear()
    if tok:
        try:
            _call("POST", "/auth/v1/logout", None, bearer=tok)
        except AccountError:
            pass


def account_info(refresh_now: bool = True) -> dict | None:
    """Org / subscription / seat / usage from the my_account() RPC (cached for the menu)."""
    global _info
    if not refresh_now:
        return _info
    tok = access_token()
    if not tok:
        return None
    status, body = _call("POST", "/rest/v1/rpc/my_account", {}, bearer=tok)
    if status < 400 and isinstance(body, dict):
        _info = body
    return _info


# Anthropic SDK credentials provider (see cleanup._get_client). expires_at=0 tells the SDK this
# provider does its own caching, so it is asked before every request.
def token_provider(*, force_refresh: bool = False):
    from anthropic.lib.credentials import AccessToken
    tok = access_token(force_refresh=force_refresh)
    if not tok:
        raise AccountError("Not signed in. Sign in to Lippy from the menu bar.", 401)
    return AccessToken(token=tok, expires_at=0)
