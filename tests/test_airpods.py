import json
import socket
import time

from lippy.airpods import AirpodsListener, parse
from lippy.types import AirpodsEvent


def dg(**kw):
    d = {"label": "run_tests", "distance": 0.4, "margin": 0.3, "t": 1.5}
    d.update(kw)
    return json.dumps(d).encode()


def test_parse_good():
    ev = parse(dg(), received_at=10.0)
    assert ev == AirpodsEvent("run_tests", 0.4, 0.3, 1.5, 10.0)


def test_parse_default_received_at():
    before = time.time()
    assert parse(dg()).received_at >= before


def test_parse_bad():
    assert parse(b"not json") is None
    assert parse(b"\xff\xfe") is None
    assert parse(b"[1,2]") is None
    assert parse(b'{"label": "x"}') is None
    assert parse(dg(distance="abc")) is None
    assert parse(dg(label=None)) is None


def test_parse_rejected_labels():
    assert parse(dg(label="")) is None
    assert parse(dg(label="unknown")) is None


def _send(port, payload):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.sendto(payload, ("127.0.0.1", port))
    s.close()


def _wait(pred, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_udp_roundtrip():
    lis = AirpodsListener(host="127.0.0.1", port=0)
    got = []
    lis.add_listener(got.append)
    lis.start()
    try:
        _send(lis.port, b"garbage")
        _send(lis.port, dg(label=""))
        _send(lis.port, dg(label="open_pr"))
        assert _wait(lambda: len(got) == 1)
        assert got[0].label == "open_pr"
        assert lis.latest().label == "open_pr"
    finally:
        t0 = time.time()
        lis.stop()
        assert time.time() - t0 < 1.5


def test_latest_window():
    lis = AirpodsListener(host="127.0.0.1", port=0)
    lis._events.append(AirpodsEvent("a", 0.1, 0.5, 0, received_at=100.0))
    lis._events.append(AirpodsEvent("b", 0.1, 0.5, 0, received_at=102.0))
    assert lis.latest(4.0, now=103.0).label == "b"
    assert lis.latest(0.5, now=103.0) is None
    assert lis.latest(1.5, now=103.0).label == "b"
    assert lis.latest(4.0, now=110.0) is None
    assert lis.latest(4.0, now=99.0) is None  # event from the future
