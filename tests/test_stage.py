"""Stage view server: endpoints, SSE forwarding of bus events, MJPEG, prompt shutdown (no camera)."""
from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.request

import numpy as np
import pytest

from lippy import bus
from lippy.stage import LIPS_OUTER, StageServer
from lippy.types import AppState, Frame


class FakeEvents:
    def mouth_activity(self) -> float:
        return 0.42


class FakeCamera:
    def __init__(self):
        self.listeners = []
        self._latest = None

    def add_listener(self, fn):
        self.listeners.append(fn)

    def latest(self):
        return self._latest

    def push(self):
        lm = np.full((468, 3), 0.5, np.float32)
        for i, idx in enumerate(LIPS_OUTER):
            a = 2 * np.pi * i / len(LIPS_OUTER)
            lm[idx, 0] = 0.5 + 0.08 * np.cos(a)
            lm[idx, 1] = 0.7 + 0.03 * np.sin(a)
        f = Frame(t=time.monotonic(), bgr=np.full((480, 640, 3), 90, np.uint8), landmarks=lm,
                  mouth=np.full((96, 96), 128, np.uint8))
        self._latest = f
        for fn in self.listeners:
            fn(f)


class FakeApp:
    def __init__(self):
        self.state = AppState.IDLE
        self.camera = None
        self.events = FakeEvents()

    def settings(self):
        return {"enabled": True, "wake": True, "wake_available": False, "level": "light",
                "auto_paste": True, "jev": True}


@pytest.fixture
def stage():
    app = FakeApp()
    s = StageServer(app, port=0)
    s.start()
    yield s, app
    s.stop()


def _get(url, timeout=3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read()


def test_index_and_state(stage):
    s, _ = stage
    assert s.url.startswith("http://127.0.0.1:") and s.port != 0
    code, ctype, body = _get(s.url)
    assert code == 200 and "text/html" in ctype
    assert b"<html" in body.lower() and b"/events" in body

    code, ctype, body = _get(s.url + "api/state")
    snap = json.loads(body)
    assert "application/json" in ctype
    assert snap["state"] == "idle"
    assert snap["settings"]["level"] == "light"
    assert snap["mouth_activity"] == pytest.approx(0.42)

    with pytest.raises(urllib.error.HTTPError):
        _get(s.url + "../lippy/config.py")


def _sse_reader(port, out: list, stop: threading.Event):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/events")
    resp = conn.getresponse()
    assert resp.status == 200
    while not stop.is_set():
        line = resp.fp.readline()
        if not line:
            break
        if line.startswith(b"data: "):
            out.append(json.loads(line[6:]))
    conn.close()


def test_events_stream_bus(stage):
    s, _ = stage
    got: list = []
    stop = threading.Event()
    th = threading.Thread(target=_sse_reader, args=(s.port, got, stop), daemon=True)
    th.start()
    deadline = time.time() + 3
    while not any(e.get("kind") == "hello" for e in got) and time.time() < deadline:
        time.sleep(0.02)
    hello = next(e for e in got if e["kind"] == "hello")
    assert hello["settings"]["wake"] is True and hello["state"] == "idle"

    bus.publish("hyps", hyps=[["run the test", -1.5], ["rum the tests", np.float32(-2.5)]],
                vsr_s=1.0, frames=40, dur_s=1.6, lip_motion=0.03)
    bus.publish("state", state=AppState.THINKING, text="Run the", raw="run the test")
    bus.publish("judge", phase="pick", ok=True, choice="c1", text="run the test", confidence=0.9,
                latency_s=0.4, accepted=True, error=None,
                options=[{"key": "c1", "text": "run the test", "p": np.float32(0.9)}])
    deadline = time.time() + 3
    while time.time() < deadline:
        kinds = [e["kind"] for e in got]
        if "hyps" in kinds and "state" in kinds and "meter" in kinds and "judge" in kinds:
            break
        time.sleep(0.02)
    hyps = next(e for e in got if e["kind"] == "hyps")
    assert hyps["hyps"][1] == ["rum the tests", -2.5]
    judge = next(e for e in got if e["kind"] == "judge")
    assert judge["phase"] == "pick" and judge["accepted"] is True and judge["options"][0]["p"] == pytest.approx(0.9)
    assert hello["settings"]["jev"] is True and hello["settings"]["auto_paste"] is True
    st = next(e for e in got if e["kind"] == "state")
    assert st["state"] == "thinking" and st["text"] == "Run the"
    meter = next(e for e in got if e["kind"] == "meter")
    assert set(meter) >= {"mouth_activity", "face", "fps"}
    assert s.state() == "thinking"
    stop.set()


def test_video_mjpeg_with_lazy_camera(stage):
    s, app = stage
    # Placeholder before the camera exists.
    conn = http.client.HTTPConnection("127.0.0.1", s.port, timeout=5)
    conn.request("GET", "/video.mjpg")
    resp = conn.getresponse()
    assert resp.status == 200 and "multipart/x-mixed-replace" in resp.getheader("Content-Type")
    head = resp.fp.readline() + resp.fp.readline() + resp.fp.readline()
    assert b"--lippyframe" in head and b"image/jpeg" in head
    n = int(head.split(b"Content-Length:")[1].split(b"\r\n")[0])
    resp.fp.readline()
    jpeg = resp.fp.read(n)
    assert jpeg[:2] == b"\xff\xd8"
    conn.close()

    # Camera appears later: the server attaches to it and serves annotated frames + mouth crop.
    cam = FakeCamera()
    app.camera = cam
    deadline = time.time() + 3
    while not cam.listeners and time.time() < deadline:
        time.sleep(0.05)
    assert cam.listeners, "stage never attached to app.camera"
    cam.push()
    conn = http.client.HTTPConnection("127.0.0.1", s.port, timeout=5)
    conn.request("GET", "/mouth.mjpg")
    resp = conn.getresponse()
    data = b""
    t0 = time.time()
    while b"\xff\xd9" not in data and time.time() - t0 < 3:
        cam.push()
        data += resp.fp.read1(65536)
    assert b"\xff\xd8" in data and b"\xff\xd9" in data
    conn.close()


def test_stop_is_prompt_with_open_streams():
    app = FakeApp()
    s = StageServer(app, port=0)
    s.start()
    stop = threading.Event()
    th = threading.Thread(target=_sse_reader, args=(s.port, [], stop), daemon=True)
    th.start()
    conn = http.client.HTTPConnection("127.0.0.1", s.port, timeout=5)
    conn.request("GET", "/video.mjpg")
    conn.getresponse()
    time.sleep(0.3)
    t0 = time.time()
    s.stop()
    assert time.time() - t0 < 2.5
    conn.close()
    stop.set()
