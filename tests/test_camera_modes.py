"""lippy/capture.Camera: pause closes the device, light idle mode, boost latency, stall recovery.
A fake 30 fps VideoCapture; no real camera."""
import threading
import time

import numpy as np
import pytest

from lippy import capture


class FakeCap:
    def __init__(self, fps=30.0, stall_after=None):
        self.period = 1.0 / fps
        self.stall_after = stall_after
        self.reads = 0
        self.released = False
        self.next = time.monotonic()

    def isOpened(self):
        return not self.released

    def read(self):
        if self.stall_after is not None and self.reads >= self.stall_after:
            time.sleep(0.01)
            return False, None
        now = time.monotonic()
        if now < self.next:
            time.sleep(self.next - now)
        self.next = max(self.next + self.period, time.monotonic())
        self.reads += 1
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        self.released = True


class Tracker:
    calls = 0

    def __call__(self, bgr):
        Tracker.calls += 1
        return None

    def close(self):
        pass


@pytest.fixture
def cam(monkeypatch):
    caps = []

    def make(**kw):
        c = capture.Camera(index=0)
        c._make_tracker = Tracker

        def _open():
            cap = FakeCap(**kw)
            caps.append(cap)
            return cap, 0
        c._open = _open
        return c
    made = []

    def factory(**kw):
        c = make(**kw)
        made.append(c)
        return c
    factory.caps = caps
    yield factory
    for c in made:
        c.stop()


def _frames(c, primary=True):
    got = []
    c.add_listener(lambda f: got.append(f), primary=primary)
    return got


def _wait(cond, t=3.0):
    end = time.monotonic() + t
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)
    return cond()


def test_pause_closes_the_device_and_resume_reopens(cam):
    c = cam()
    got = _frames(c)
    c.start()
    assert _wait(lambda: len(got) > 3)
    c.set_paused(True)
    assert _wait(lambda: c.sleeping)
    assert cam.caps[0].released and c.latest() is None
    n = len(got)
    time.sleep(0.2)
    assert len(got) == n                       # nothing while paused
    c.set_paused(False)
    assert _wait(lambda: len(got) > n + 3)
    assert len(cam.caps) == 2 and not cam.caps[1].released


def test_pause_keeps_camera_for_other_listeners(cam):
    c = cam()
    _frames(c)
    c.start()
    c.set_paused(True)
    assert _wait(lambda: c.sleeping)
    other = _frames(c, primary=False)          # e.g. the recorder opens while Lippy is paused
    assert _wait(lambda: len(other) > 3) and not c.sleeping


def test_light_mode_throttles_and_boost_is_immediate(cam):
    c = cam()
    got = _frames(c)
    c.set_light(True)
    c.start()
    time.sleep(1.05)
    n_light = len(got)
    assert 3 <= n_light <= 8                     # ~5 fps instead of 25
    t0 = time.monotonic()
    c.boost()
    assert _wait(lambda: len(got) > n_light)
    latency = got[n_light].t - t0
    assert latency < 0.1, latency                # next camera frame (30 fps): ~33 ms
    time.sleep(0.5)
    rate = sum(1 for f in got if f.t > t0 + 0.1) / 0.4
    assert rate > 15                              # full rate while boosted


def test_other_listener_gets_full_rate_even_when_light(cam):
    c = cam()
    other = _frames(c, primary=False)
    c.set_light(True)
    c.start()
    time.sleep(0.6)
    assert len(other) > 10


def test_stall_releases_and_sets_error(cam, monkeypatch):
    monkeypatch.setattr(capture, "STALL_S", 0.2)
    c = cam(stall_after=5)
    _frames(c)
    c.start()
    assert _wait(lambda: c.error is not None)
    assert "stopped delivering" in c.error
    assert _wait(lambda: cam.caps[0].released)
    assert _wait(lambda: not (c._thread and c._thread.is_alive()))


def test_concurrent_start_makes_one_thread(cam):
    c = cam()
    _frames(c)
    ts = [threading.Thread(target=c.start) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert _wait(lambda: len(cam.caps) >= 1)
    time.sleep(0.1)
    assert len(cam.caps) == 1
