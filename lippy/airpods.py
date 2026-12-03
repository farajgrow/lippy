"""Bridge from the subvox macOS app (AirPods motion) into Python, over UDP JSON."""
from __future__ import annotations

import json
import math
import socket
import threading
import time
from collections import deque
from typing import Callable, Optional

from lippy import config
from lippy.types import AirpodsEvent

RECENT_MAX = 50
RECV_TIMEOUT_S = 0.2
_REJECTED_LABELS = {"", "unknown", "rejected"}


def parse(datagram: bytes, received_at: float | None = None) -> AirpodsEvent | None:
    """Parse one UDP datagram; None for bad JSON, missing fields or rejected segments."""
    try:
        d = json.loads(datagram.decode("utf-8"))
        if not isinstance(d, dict):
            return None
        label = d["label"]
        if not isinstance(label, str) or label.strip().lower() in _REJECTED_LABELS:
            return None
        distance = float(d["distance"])
        margin = float(d["margin"])
        t = float(d["t"])
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return None
    if not all(math.isfinite(x) for x in (distance, margin, t)):
        return None
    return AirpodsEvent(label=label.strip(), distance=distance, margin=margin, t=t,
                        received_at=time.time() if received_at is None else received_at)


class AirpodsListener:
    def __init__(self, host: str = config.AIRPODS_HOST, port: int = config.AIRPODS_PORT):
        self.host = host
        self.port = port
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._listeners: list[Callable[[AirpodsEvent], None]] = []
        self._events: deque[AirpodsEvent] = deque(maxlen=RECENT_MAX)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.settimeout(RECV_TIMEOUT_S)
        self.port = sock.getsockname()[1]  # resolves port 0
        self._sock = sock
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="airpods-udp", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._sock:
            self._sock.close()
            self._sock = None

    def add_listener(self, fn: Callable[[AirpodsEvent], None]) -> None:
        with self._lock:
            self._listeners.append(fn)

    def latest(self, within_s: float = config.AIRPODS_WINDOW_S,
               now: float | None = None) -> AirpodsEvent | None:
        now = time.time() if now is None else now
        with self._lock:
            for ev in reversed(self._events):  # newest received first
                if 0 <= now - ev.received_at <= within_s:
                    return ev
        return None

    def _run(self) -> None:
        sock = self._sock
        while not self._stop.is_set():
            try:
                data, _ = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            ev = parse(data)
            if ev is None:
                continue
            with self._lock:
                self._events.append(ev)
                listeners = list(self._listeners)
            for fn in listeners:
                try:
                    fn(ev)
                except Exception:
                    pass
