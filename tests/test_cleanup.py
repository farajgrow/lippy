"""cleanup.clean() against the real anthropic SDK with a mocked HTTP transport (no network, no key).

The SDK serialises the request and parses our fake SSE stream exactly as it would live, so these
tests also check the request shape (fallbacks, effort, structured output, no thinking/temperature).
"""
import json

import anthropic
import httpx2
import pytest

from lippy import cleanup, config
from lippy.types import AppContext, CleanupLevel, Hypothesis, PhraseMatch, Style

CTX = AppContext(app_name="Terminal", bundle_id="com.apple.Terminal", style=Style.PROMPT)
HYPS = [Hypothesis("bun the vests", -1.0), Hypothesis("one the tests", -1.4), Hypothesis("run that desk", -2.0)]


def _sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def _message_events(json_text, stop_reason="end_turn", chunks=4, prefix_blocks=(), stop_details=None,
                    model="claude-opus-5-5"):
    ev = [{"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1}}}]
    idx = 0
    for blk in prefix_blocks:  # e.g. partial text from the refusing model, then a fallback block
        if blk["type"] == "text":
            ev.append({"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}})
            ev.append({"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": blk["text"]}})
        else:
            ev.append({"type": "content_block_start", "index": idx, "content_block": blk})
        ev.append({"type": "content_block_stop", "index": idx})
        idx += 1
    if json_text is not None:
        ev.append({"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}})
        step = max(1, len(json_text) // chunks)
        for i in range(0, len(json_text), step):
            ev.append({"type": "content_block_delta", "index": idx,
                       "delta": {"type": "text_delta", "text": json_text[i:i + step]}})
        ev.append({"type": "content_block_stop", "index": idx})
    md = {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
          "usage": {"output_tokens": 50}}
    if stop_details is not None:
        md["delta"]["stop_details"] = stop_details
    ev.append(md)
    ev.append({"type": "message_stop"})
    return _sse(ev)


class Recorder:
    def __init__(self, responder):
        self.responder = responder
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return self.responder(request)

    @property
    def body(self):
        return json.loads(self.requests[-1].content)


@pytest.fixture
def fake_api(monkeypatch, tmp_path):
    """Install a client whose HTTP goes to a responder function; isolate the calibration file."""
    monkeypatch.setattr(config, "CALIBRATION_FILE", tmp_path / "calibration.jsonl")

    def install(responder):
        rec = Recorder(responder)
        client = anthropic.Anthropic(
            api_key="test-key", max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(rec)))
        monkeypatch.setattr(cleanup, "_get_client", lambda: client)
        return rec
    return install


def _ok(body_bytes):
    return lambda req: httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body_bytes)


def test_success_structured_output_and_request_shape(fake_api):
    out = {"text": "Run the tests.", "confidence": 0.93, "matched_phrase": "run_tests", "notes": "homophenes"}
    rec = fake_api(_ok(_message_events(json.dumps(out))))
    seen = []
    r = cleanup.clean(HYPS, CTX, on_text=seen.append)

    assert r.text == "Run the tests."
    assert r.confidence == pytest.approx(0.93)
    assert r.matched_phrase == "run_tests"
    assert r.source == "claude"
    assert r.raw_best == "bun the vests"
    assert r.latency_s >= 0
    # streamed partial text grows and ends at the final text
    assert seen and seen[-1] == "Run the tests."
    assert all(seen[-1].startswith(s) for s in seen)

    body = rec.body
    assert body["model"] == config.CLAUDE_MODEL
    assert body["stream"] is True
    assert body["output_config"]["effort"] == config.CLAUDE_EFFORT
    assert body["output_config"]["format"]["type"] == "json_schema"
    schema = body["output_config"]["format"]["schema"]
    assert set(schema["required"]) == {"text", "confidence", "matched_phrase", "notes", "alternatives"}
    assert "run_tests" in schema["properties"]["matched_phrase"]["enum"]
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in rec.requests[-1].headers.get("anthropic-beta", "")
    for banned in ("thinking", "temperature", "top_p", "top_k"):
        assert banned not in body
    assert body["messages"][-1]["role"] == "user"  # no assistant prefill
    # static system first (cacheable), per-call details in the user message
    assert "homophenes" in body["system"][0]["text"]
    assert "cache_control" in body["system"][0]
    assert "bun the vests" in body["messages"][0]["content"]
    assert "bun the vests" not in json.dumps(body["system"])


def test_matched_phrase_forces_canonical_text(fake_api):
    out = {"text": "run the tests", "confidence": 0.9, "matched_phrase": "run_tests", "notes": ""}
    fake_api(_ok(_message_events(json.dumps(out))))
    assert cleanup.clean(HYPS, CTX).text == "Run the tests."


def test_refusal_stop_reason(fake_api):
    fake_api(_ok(_message_events(None, stop_reason="refusal",
                                 stop_details={"type": "refusal", "category": "cyber", "explanation": None})))
    r = cleanup.clean(HYPS, CTX)
    assert r.text == "" and r.confidence == 0.0
    assert "refus" in r.notes and "cyber" in r.notes


def test_fallback_midstream_discards_refused_partial(fake_api):
    out = {"text": "Run the tests.", "confidence": 0.8, "matched_phrase": "", "notes": ""}
    fb = {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-5"},
          "trigger": {"type": "refusal", "category": None}}
    fake_api(_ok(_message_events(json.dumps(out), model="claude-opus-5",
                                 prefix_blocks=[{"type": "text", "text": '{"text": "partial garb'}, fb])))
    seen = []
    r = cleanup.clean(HYPS, CTX, on_text=seen.append)
    assert r.text == "Run the tests."
    assert seen[-1] == "Run the tests."


@pytest.mark.parametrize("responder", [
    lambda req: httpx2.Response(500, json={"type": "error", "error": {"type": "api_error", "message": "boom"}}),
    lambda req: httpx2.Response(429, json={"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}}),
    lambda req: httpx2.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "key"}}),
])
def test_api_error_does_not_raise(fake_api, responder):
    fake_api(responder)
    r = cleanup.clean(HYPS, CTX)
    assert r.text == "" and r.confidence == 0.0
    assert "API error" in r.notes
    assert r.raw_best == "bun the vests"


def test_network_error_does_not_raise(fake_api):
    def boom(req):
        raise httpx2.ConnectError("no network")
    fake_api(boom)
    r = cleanup.clean(HYPS, CTX)
    assert r.text == "" and r.confidence == 0.0 and r.notes


def test_client_construction_error_does_not_raise(monkeypatch):
    def broken():
        raise RuntimeError("no credentials")
    monkeypatch.setattr(cleanup, "_get_client", broken)
    r = cleanup.clean(HYPS, CTX)
    assert r.text == "" and "no credentials" in r.notes


def test_bad_json_does_not_raise(fake_api):
    fake_api(_ok(_message_events('{"text": "Run the')))
    r = cleanup.clean(HYPS, CTX)
    assert r.text == "" and "parse" in r.notes


def test_max_tokens_truncation(fake_api):
    fake_api(_ok(_message_events('{"text": "Run the', stop_reason="max_tokens")))
    r = cleanup.clean(HYPS, CTX)
    assert r.text == "" and "max_tokens" in r.notes


def test_calibration_examples_injected(fake_api):
    lines = [{"hyps": [f"guess {i} a", f"guess {i} b"], "truth": f"truth number {i}"} for i in range(15)]
    config.CALIBRATION_FILE.write_text("\n".join(json.dumps(l) for l in lines) + "\nnot json\n")
    out = {"text": "x", "confidence": 0.5, "matched_phrase": "", "notes": ""}
    rec = fake_api(_ok(_message_events(json.dumps(out))))
    cleanup.clean(HYPS, CTX)
    system = rec.body["system"]
    assert len(system) == 2
    calib = system[1]["text"]
    assert "truth number 14" in calib and "guess 14 a" in calib
    assert "truth number 4" not in calib  # only the most recent 10 (5..14)
    assert "truth number 5" in calib


def test_no_calibration_block_when_file_missing(fake_api):
    out = {"text": "x", "confidence": 0.5, "matched_phrase": "", "notes": ""}
    rec = fake_api(_ok(_message_events(json.dumps(out))))
    cleanup.clean(HYPS, CTX)
    assert len(rec.body["system"]) == 1


def test_airpods_hint_in_prompt(fake_api):
    out = {"text": "Open a pull request.", "confidence": 0.9, "matched_phrase": "open_pr", "notes": ""}
    rec = fake_api(_ok(_message_events(json.dumps(out))))
    hint = PhraseMatch(phrase_id="open_pr", text="Open a pull request.", score=88.0)
    cleanup.clean([Hypothesis("open a bull request", -1.0)], CTX, airpods_hint=hint)
    user = rec.body["messages"][0]["content"]
    assert "AirPods hint" in user and "open_pr" in user and "Open a pull request." in user


def test_no_airpods_hint_when_absent(fake_api):
    out = {"text": "x", "confidence": 0.5, "matched_phrase": "", "notes": ""}
    rec = fake_api(_ok(_message_events(json.dumps(out))))
    cleanup.clean(HYPS, CTX)
    assert "AirPods hint (" not in rec.body["messages"][0]["content"]


def test_style_and_level_in_prompt(fake_api):
    out = {"text": "x", "confidence": 0.5, "matched_phrase": "", "notes": ""}
    rec = fake_api(_ok(_message_events(json.dumps(out))))
    ctx = AppContext(app_name="Mail", bundle_id="com.apple.mail", style=Style.EMAIL)
    cleanup.clean(HYPS, ctx, level=CleanupLevel.FULL)
    user = rec.body["messages"][0]["content"]
    assert "email:" in user and "full:" in user and "Mail" in user


def test_haiku_has_no_fallbacks(fake_api):
    out = {"text": "x", "confidence": 0.5, "matched_phrase": "", "notes": ""}
    rec = fake_api(_ok(_message_events(json.dumps(out), model="claude-haiku-5-5")))
    cleanup.clean(HYPS, CTX, model="claude-haiku-5-5")
    assert "fallbacks" not in rec.body


def test_empty_hyps_no_call(fake_api):
    rec = fake_api(_ok(b""))
    r = cleanup.clean([], CTX)
    assert r.text == "" and r.confidence == 0.0 and not rec.requests


def test_low_confidence_passthrough_and_clamp(fake_api):
    out = {"text": "", "confidence": 1.7, "matched_phrase": "", "notes": "hopeless"}
    fake_api(_ok(_message_events(json.dumps(out))))
    r = cleanup.clean(HYPS, CTX)
    assert r.confidence == 1.0 and r.matched_phrase is None


def test_partial_text_field():
    assert cleanup.partial_text_field('{"text": "Run the te') == "Run the te"
    assert cleanup.partial_text_field('{"text": "say \\"hi\\" and \\') == 'say "hi" and '
    assert cleanup.partial_text_field('{"conf') is None


def test_fast_mode_on_opus_only(fake_api):
    out = {"text": "Run the tests.", "confidence": 0.9, "matched_phrase": "", "notes": ""}
    rec = fake_api(_ok(_message_events(json.dumps(out))))
    cleanup.clean(HYPS, CTX)
    assert rec.body["speed"] == "fast"
    cleanup.clean(HYPS, CTX, model="claude-haiku-5-5")
    assert "speed" not in rec.body


def test_fast_mode_rate_limited_retries_at_standard_speed(fake_api):
    out = {"text": "Run the tests.", "confidence": 0.9, "matched_phrase": "", "notes": ""}
    ok = _ok(_message_events(json.dumps(out)))

    def responder(req):
        if json.loads(req.content).get("speed") == "fast":
            return httpx2.Response(429, json={"type": "error",
                                              "error": {"type": "rate_limit_error", "message": "fast busy"}})
        return ok(req)
    rec = fake_api(responder)
    r = cleanup.clean(HYPS, CTX)
    assert r.text == "Run the tests."
    assert len(rec.requests) == 2 and "speed" not in rec.body
