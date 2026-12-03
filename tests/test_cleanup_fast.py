"""Fast-mode fallback, the 1-hour prompt cache, the client lock and the warm() throttle."""
import json
import threading

import anthropic
import httpx2

from lippy import cleanup
from tests.test_cleanup import CTX, HYPS, _message_events, _ok, fake_api  # noqa: F401  (fixture)

OUT = {"text": "Run the tests.", "confidence": 0.9, "matched_phrase": "", "notes": ""}


def _err(status, etype, message):
    return httpx2.Response(status, json={"type": "error", "error": {"type": etype, "message": message}})


def _fast_fails(response):
    ok = _ok(_message_events(json.dumps(OUT)))

    def responder(req):
        if json.loads(req.content).get("speed") == "fast":
            return response() if callable(response) else response
        return ok(req)
    return responder


def _speeds(rec):
    return [json.loads(r.content).get("speed") for r in rec.requests]


# --- prompt cache TTL ------------------------------------------------------------

def test_static_and_calibration_blocks_cache_for_one_hour(fake_api):
    from lippy import config
    config.CALIBRATION_FILE.write_text(json.dumps({"hyps": ["a b"], "truth": "a b"}) + "\n")
    rec = fake_api(_ok(_message_events(json.dumps(OUT))))
    cleanup.clean(HYPS, CTX)
    system = rec.body["system"]
    assert len(system) >= 2
    assert system[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert system[1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    # 1h is GA: no extended-cache-ttl beta header needed
    assert "extended-cache-ttl" not in rec.requests[-1].headers.get("anthropic-beta", "")


def test_build_request_cache_ttl():
    req = cleanup.build_request(HYPS, CTX, cleanup.CleanupLevel.LIGHT, None, "claude-opus-5-5")
    assert req["system"][0]["cache_control"]["ttl"] == "1h"


# --- fast mode fallback ----------------------------------------------------------

def test_fast_429_falls_back_and_skips_fast_for_a_while(fake_api, monkeypatch):
    rec = fake_api(_fast_fails(_err(429, "rate_limit_error", "fast busy")))
    assert cleanup.clean(HYPS, CTX).text == "Run the tests."
    assert _speeds(rec) == ["fast", None]
    assert not cleanup.fast_mode_available()
    cleanup.clean(HYPS, CTX)   # straight to standard
    assert _speeds(rec) == ["fast", None, None]
    # after the cooldown, fast mode is tried again
    t = cleanup.time.monotonic() + cleanup.FAST_COOLDOWN_S + 1
    monkeypatch.setattr(cleanup.time, "monotonic", lambda: t)
    assert cleanup.fast_mode_available()


def test_fast_429_is_not_retried_by_the_sdk(monkeypatch):
    """The fast request runs with max_retries=0 and a short timeout even though the base client
    retries; the standard-speed fallback goes out once."""
    ok = _ok(_message_events(json.dumps(OUT)))
    calls = []

    def responder(req):
        calls.append(json.loads(req.content).get("speed"))
        return _err(429, "rate_limit_error", "fast busy") if calls[-1] == "fast" else ok(req)
    client = anthropic.Anthropic(api_key="k", max_retries=3, http_client=anthropic.DefaultHttpxClient(
        transport=httpx2.MockTransport(responder)))
    monkeypatch.setattr(cleanup, "_get_client", lambda: client)
    assert cleanup.clean(HYPS, CTX).text == "Run the tests."
    assert calls == ["fast", None]
    fast = cleanup._fast_variant(client)
    assert fast is cleanup._fast_variant(client)   # cached
    assert fast.max_retries == 0
    assert fast.timeout.connect == cleanup.FAST_CONNECT_TIMEOUT_S
    assert fast.timeout.read == cleanup.FAST_TIMEOUT_S


def test_fast_529_overloaded_falls_back(fake_api):
    rec = fake_api(_fast_fails(_err(529, "overloaded_error", "Overloaded")))
    assert cleanup.clean(HYPS, CTX).text == "Run the tests."
    assert _speeds(rec) == ["fast", None]
    assert not cleanup.fast_mode_available()


def test_fast_unavailable_400_blocks_for_the_session(fake_api, monkeypatch):
    rec = fake_api(_fast_fails(_err(400, "invalid_request_error",
                                    "Fast mode is not available for this model.")))
    assert cleanup.clean(HYPS, CTX).text == "Run the tests."
    assert _speeds(rec) == ["fast", None]
    t = cleanup.time.monotonic() + 10 * 24 * 3600
    monkeypatch.setattr(cleanup.time, "monotonic", lambda: t)
    assert not cleanup.fast_mode_available()
    cleanup.reset_client()
    assert cleanup.fast_mode_available()


def test_fast_unavailable_403_falls_back(fake_api):
    rec = fake_api(_fast_fails(_err(403, "permission_error",
                                    "Your organization does not have access to speed: fast.")))
    assert cleanup.clean(HYPS, CTX).text == "Run the tests."
    assert _speeds(rec) == ["fast", None]


def test_unrelated_400_does_not_fall_back(fake_api):
    rec = fake_api(_fast_fails(_err(400, "invalid_request_error", "max_tokens: too large")))
    r = cleanup.clean(HYPS, CTX)
    assert r.text == "" and "400" in r.notes
    assert _speeds(rec) == ["fast"]
    assert cleanup.fast_mode_available()


def test_401_does_not_fall_back(fake_api):
    rec = fake_api(_fast_fails(_err(401, "authentication_error", "invalid x-api-key")))
    r = cleanup.clean(HYPS, CTX)
    assert r.text == "" and "401" in r.notes
    assert _speeds(rec) == ["fast"]


def test_proxy_rate_limit_does_not_fall_back(fake_api):
    def limited():
        return httpx2.Response(429, json={"type": "error", "error": {
            "type": "rate_limit_error", "message": "slow down", "lippy_code": "rate_limited"}})
    rec = fake_api(_fast_fails(limited))
    r = cleanup.clean(HYPS, CTX)
    assert r.text == ""
    assert _speeds(rec) == ["fast"]


def test_connection_error_falls_back_without_blocking(fake_api):
    def boom():
        raise httpx2.ConnectError("connection reset")
    rec = fake_api(_fast_fails(boom))
    assert cleanup.clean(HYPS, CTX).text == "Run the tests."
    assert _speeds(rec) == ["fast", None]
    assert cleanup.fast_mode_available()


def test_timeout_does_not_fall_back(fake_api):
    def slow():
        raise httpx2.ReadTimeout("timed out")
    rec = fake_api(_fast_fails(slow))
    r = cleanup.clean(HYPS, CTX)
    assert r.text == ""
    assert _speeds(rec) == ["fast"]


# --- client lock / warm throttle -------------------------------------------------

def test_get_client_is_created_once_across_threads(monkeypatch):
    made = []

    class FakeAnthropic:
        def __init__(self, **kw):
            import time
            time.sleep(0.01)   # widen the race window
            made.append(self)
    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    cleanup.reset_client()
    got = []
    threads = [threading.Thread(target=lambda: got.append(cleanup._get_client())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(made) == 1 and all(c is made[0] for c in got)


def test_warm_throttled_to_once_per_interval(monkeypatch):
    calls = []

    class Models:
        def retrieve(self, model):
            calls.append(model)

    class Client:
        models = Models()
    monkeypatch.setattr(cleanup, "_get_client", lambda: Client())
    now = [1000.0]
    monkeypatch.setattr(cleanup.time, "monotonic", lambda: now[0])
    cleanup.warm()
    cleanup.warm()
    assert len(calls) == 1
    now[0] += cleanup.WARM_INTERVAL_S - 1
    cleanup.warm()
    assert len(calls) == 1
    now[0] += 2
    cleanup.warm()
    assert len(calls) == 2
    cleanup.reset_client()
    cleanup.warm()
    assert len(calls) == 3


def test_failed_warm_is_retried(monkeypatch):
    calls = []

    class Models:
        def retrieve(self, model):
            calls.append(model)
            raise RuntimeError("offline")

    class Client:
        models = Models()
    monkeypatch.setattr(cleanup, "_get_client", lambda: Client())
    cleanup.warm()
    cleanup.warm()
    assert len(calls) == 2
