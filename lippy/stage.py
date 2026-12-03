"""Stage view: a full-screen local web page that shows what Lippy is doing, live.

    stage = StageServer(app, port=8765); stage.start(); print(stage.url); ...; stage.stop()

Endpoints (127.0.0.1 only, stdlib ThreadingHTTPServer):
  /              the page (lippy/stage_static/index.html)
  /<file>        other files in lippy/stage_static/
  /video.mjpg    multipart MJPEG: mirrored, dimmed full frame with the lip outline + mouth box,
                 coloured by app state (~15 fps, encoded only while someone is watching)
  /mouth.mjpg    the 96x96 crop the lip model sees, upscaled 3x nearest-neighbour
  /events        Server-Sent Events: every lippy.bus event as JSON, a ~5 Hz "meter" event
                 {mouth_activity, face, fps}, and a "hello" snapshot on connect
  /api/state     JSON snapshot

The camera thread only stores a reference to the latest Frame; all drawing and JPEG encoding
happens on this module's encoder thread. Nothing here may raise into the app.
"""
from __future__ import annotations

import collections
import json
import mimetypes
import queue
import threading
import time
from enum import Enum
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import numpy as np

from lippy import bus, config

STATIC_DIR = Path(__file__).resolve().parent / "stage_static"
HOST = "127.0.0.1"
VIDEO_FPS = 15.0
METER_HZ = 5.0
JPEG_QUALITY = 78
VIDEO_SCALE = 1.5            # 640x480 -> 960x720 so the drawn lines stay crisp on a projector
MOUTH_PX = 288
DIM = 0.72                   # frame brightness under the annotation
RECENT_EVENTS = 150          # replayed to a page that (re)connects mid-utterance
CLIENT_QUEUE = 500
PORT_TRIES = 5               # if the port is taken, try the next few
BOUNDARY = "lippyframe"

# FaceMesh lip contours (468-point mesh), in drawing order.
LIPS_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
              375, 321, 405, 314, 17, 84, 181, 91, 146]
LIPS_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
              324, 318, 402, 317, 14, 87, 178, 88, 95]

# BGR colours per state; keep in step with the page's CSS tokens.
STATE_BGR = {
    "idle": (196, 170, 150),       # cool slate
    "listening": (255, 214, 92),   # cyan
    "thinking": (80, 196, 255),    # amber
    "preview": (255, 160, 190),    # violet
    "sent": (150, 230, 90),        # green
    "error": (110, 110, 255),      # red
}


def _json_default(o: Any):
    if isinstance(o, Enum):
        return o.value
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if hasattr(o, "__dict__"):
        return {k: v for k, v in vars(o).items() if not k.startswith("_")}
    return str(o)


def dumps(obj: Any) -> str:
    return json.dumps(obj, default=_json_default, ensure_ascii=False)


# ------------------------------------------------------------------ drawing
def _placeholder(w: int, h: int, text: str) -> np.ndarray:
    import cv2
    img = np.full((h, w, 3), (38, 26, 20), np.uint8)  # deep navy, BGR
    scale = max(0.5, w / 900)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(img, text, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (150, 130, 115), 2, cv2.LINE_AA)
    return img


def render_video(frame, state: str) -> np.ndarray:
    """Mirrored, dimmed, upscaled frame with the lip outline and a bracketed mouth box."""
    import cv2
    bgr = frame.bgr
    h0, w0 = bgr.shape[:2]
    w, h = int(w0 * VIDEO_SCALE), int(h0 * VIDEO_SCALE)
    img = cv2.resize(cv2.flip(bgr, 1), (w, h), interpolation=cv2.INTER_LINEAR)
    img = cv2.convertScaleAbs(img, alpha=DIM, beta=0)
    lm = frame.landmarks
    if lm is None or len(lm) < 468:
        return img
    color = STATE_BGR.get(state, STATE_BGR["idle"])
    pts = np.asarray(lm)[:, :2].astype(np.float64)
    xy = np.empty_like(pts)
    xy[:, 0] = (1.0 - pts[:, 0]) * w   # mirror
    xy[:, 1] = pts[:, 1] * h
    outer = xy[LIPS_OUTER].astype(np.int32)
    inner = xy[LIPS_INNER].astype(np.int32)
    thick = max(2, int(round(2 * VIDEO_SCALE)))
    overlay = img.copy()
    cv2.fillPoly(overlay, [outer], color, cv2.LINE_AA)
    cv2.fillPoly(overlay, [inner], (0, 0, 0), cv2.LINE_AA)
    img = cv2.addWeighted(overlay, 0.18, img, 0.82, 0)
    cv2.polylines(img, [outer], True, color, thick, cv2.LINE_AA)
    cv2.polylines(img, [inner], True, color, max(1, thick - 1), cv2.LINE_AA)

    # Square box around the mouth, roughly the region the 96x96 crop covers.
    x0, y0 = outer.min(axis=0)
    x1, y1 = outer.max(axis=0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * 0.62 + 4
    bx0, by0, bx1, by1 = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    arm = int(half * 0.45)
    for (px, py, dx, dy) in ((bx0, by0, 1, 1), (bx1, by0, -1, 1), (bx0, by1, 1, -1), (bx1, by1, -1, -1)):
        cv2.line(img, (px, py), (px + dx * arm, py), color, thick, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * arm), color, thick, cv2.LINE_AA)
    return img


def render_mouth(frame) -> np.ndarray:
    import cv2
    m = None if frame is None else frame.mouth
    if m is None:
        return _placeholder(MOUTH_PX, MOUTH_PX, "no mouth")
    m = np.asarray(m)
    if m.dtype != np.uint8:
        m = np.clip(m, 0, 255).astype(np.uint8)
    if m.ndim == 3:
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    return cv2.resize(m, (MOUTH_PX, MOUTH_PX), interpolation=cv2.INTER_NEAREST)


def encode_jpeg(img: np.ndarray) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else b""


# ------------------------------------------------------------------- server
class _Stream:
    """Latest encoded JPEG for one MJPEG endpoint + how many viewers want it."""

    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg = b""
        self.seq = 0
        self.viewers = 0

    def put(self, jpeg: bytes) -> None:
        with self.cond:
            self.jpeg = jpeg
            self.seq += 1
            self.cond.notify_all()


def _active_phrases() -> dict:
    try:
        from lippy.snap import load_phrases
        return load_phrases()
    except Exception:  # noqa: BLE001
        return {}


class StageServer:
    def __init__(self, app, port: int = 8765):
        self.app = app
        self.port = port
        self.url = f"http://{HOST}:{port}/"
        self._stop = threading.Event()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._threads: list[threading.Thread] = []
        self._frame = None                       # latest Frame (reference only)
        self._frame_times: collections.deque = collections.deque(maxlen=40)
        self._attached_cam = None
        self._clients: list[queue.Queue] = []    # one per SSE connection
        self._clients_lock = threading.Lock()
        self._recent: collections.deque = collections.deque(maxlen=RECENT_EVENTS)
        self._last: dict[str, dict] = {}         # last event of each kind
        self._ev_lock = threading.Lock()         # guards _recent and _last
        self._state = getattr(getattr(app, "state", None), "value", None) or "idle"
        self.video = _Stream()
        self.mouth = _Stream()
        self._want = threading.Event()           # set while any MJPEG viewer is connected

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._httpd is not None:
            return
        handler = _make_handler(self)
        last_err: Optional[Exception] = None
        tries = 1 if self.port == 0 else PORT_TRIES
        for p in range(self.port, self.port + tries):
            try:
                self._httpd = ThreadingHTTPServer((HOST, p), handler)
                break
            except OSError as e:
                last_err = e
        if self._httpd is None:
            raise last_err or OSError("stage: could not bind")
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self.url = f"http://{HOST}:{self.port}/"
        self._stop.clear()
        bus.subscribe(self._on_bus)
        for name, fn in (("stage-http", self._serve), ("stage-attach", self._attach_loop),
                         ("stage-encode", self._encode_loop), ("stage-meter", self._meter_loop)):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        if self._httpd is None:
            return
        self._stop.set()
        self._want.set()
        bus.unsubscribe(self._on_bus)
        for s in (self.video, self.mouth):
            with s.cond:
                s.cond.notify_all()
        try:
            self._httpd.shutdown()
            self._httpd.server_close()
        except Exception:  # noqa: BLE001
            pass
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads.clear()
        self._httpd = None

    def _serve(self) -> None:
        try:
            self._httpd.serve_forever(poll_interval=0.2)
        except Exception:  # noqa: BLE001
            pass

    # --------------------------------------------------------------- camera
    def _attach_loop(self) -> None:
        """app.camera only exists after app.start(); attach as soon as it appears (or changes)."""
        while not self._stop.is_set():
            cam = getattr(self.app, "camera", None)
            if cam is not None and cam is not self._attached_cam:
                try:
                    cam.add_listener(self._on_frame)
                    self._attached_cam = cam
                except Exception:  # noqa: BLE001
                    pass
            self._stop.wait(0.5)

    def _on_frame(self, frame) -> None:
        # Camera thread: store a reference, nothing else.
        self._frame = frame
        self._frame_times.append(frame.t)

    def latest_frame(self):
        f = self._frame
        if f is None:
            cam = getattr(self.app, "camera", None)
            try:
                f = cam.latest() if cam is not None else None
            except Exception:  # noqa: BLE001
                f = None
        return f

    def fps(self) -> float:
        ts = list(self._frame_times)
        if len(ts) < 2 or time.monotonic() - ts[-1] > 1.0:
            return 0.0
        return round((len(ts) - 1) / max(ts[-1] - ts[0], 1e-6), 1)

    def face(self) -> bool:
        f = self.latest_frame()
        return bool(f is not None and f.landmarks is not None and time.monotonic() - f.t < 1.0)

    def mouth_activity(self) -> float:
        ev = getattr(self.app, "events", None)
        try:
            return round(float(ev.mouth_activity()), 3) if ev is not None else 0.0
        except Exception:  # noqa: BLE001
            return 0.0

    # -------------------------------------------------------------- encoder
    def _encode_loop(self) -> None:
        period = 1.0 / VIDEO_FPS
        last_frame = None
        last_placeholder = 0.0
        while not self._stop.is_set():
            if self.video.viewers <= 0 and self.mouth.viewers <= 0:
                self._want.clear()
                self._want.wait(0.5)
                last_frame = None
                continue
            t0 = time.monotonic()
            try:
                f = self.latest_frame()
                stale = f is None or t0 - f.t > 2.0
                if stale:
                    if t0 - last_placeholder > 0.5:   # keep the stream alive, but cheaply
                        last_placeholder = t0
                        msg = ("Waiting for camera" if getattr(self.app, "camera", None) is None
                               else "Camera paused")
                        if self.video.viewers > 0:
                            self.video.put(encode_jpeg(_placeholder(960, 720, msg)))
                        if self.mouth.viewers > 0:
                            self.mouth.put(encode_jpeg(render_mouth(None)))
                    last_frame = None
                elif f is not last_frame:
                    last_frame = f
                    if self.video.viewers > 0:
                        self.video.put(encode_jpeg(render_video(f, self.state())))
                    if self.mouth.viewers > 0:
                        self.mouth.put(encode_jpeg(render_mouth(f)))
            except Exception:  # noqa: BLE001  never die; try again next tick
                pass
            self._stop.wait(max(0.005, period - (time.monotonic() - t0)))

    # ------------------------------------------------------------------ bus
    def state(self) -> str:
        return self._state

    def _on_bus(self, ev: dict) -> None:
        # Publisher's thread: keep it quick.
        kind = ev.get("kind")
        if kind == "state" and ev.get("state"):
            self._state = str(getattr(ev["state"], "value", ev["state"]))
        try:
            msg = dumps(ev)
        except Exception:  # noqa: BLE001
            return
        with self._ev_lock:
            self._last[kind] = ev
            self._recent.append(msg)
        self._broadcast(msg)

    def _broadcast(self, msg: str) -> None:
        with self._clients_lock:
            clients = list(self._clients)
        for q in clients:
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass

    def _meter_loop(self) -> None:
        while not self._stop.wait(1.0 / METER_HZ):
            if not self._clients:
                continue
            try:
                self._broadcast(dumps({"kind": "meter", "t": time.time(),
                                       "mouth_activity": self.mouth_activity(),
                                       "face": self.face(), "fps": self.fps()}))
            except Exception:  # noqa: BLE001
                pass

    def _settings(self) -> dict:
        try:
            return dict(self.app.settings())
        except Exception:  # noqa: BLE001
            with self._ev_lock:
                return dict(self._last.get("settings") or {})

    def snapshot(self) -> dict:
        with self._ev_lock:
            last = dict(self._last)
        last_state = last.get("state") or {}
        return {
            "kind": "hello", "t": time.time(),
            "state": self.state(),
            "text": last_state.get("text", ""), "raw": last_state.get("raw", ""),
            "settings": self._settings(),
            "camera": getattr(self.app, "camera", None) is not None,
            "face": self.face(), "fps": self.fps(), "mouth_activity": self.mouth_activity(),
            "clients": len(self._clients),
            "phrases": _active_phrases(),
            "airpods_thresholds": {"max_distance": config.AIRPODS_MAX_DISTANCE,
                                   "min_margin": config.AIRPODS_MIN_MARGIN},
            "last": {k: v for k, v in last.items() if k != "log"},
        }

    def add_client(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=CLIENT_QUEUE)
        with self._clients_lock:
            self._clients.append(q)
        return q

    def remove_client(self, q: queue.Queue) -> None:
        with self._clients_lock:
            if q in self._clients:
                self._clients.remove(q)


# ------------------------------------------------------------------ handler
def _make_handler(stage: StageServer):
    class Handler(BaseHTTPRequestHandler):
        server_version = "LippyStage/1"
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
                pass
            except Exception:  # noqa: BLE001  a viewer must never break the app
                pass

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                return self._file(STATIC_DIR / "index.html")
            if path == "/video.mjpg":
                return self._mjpeg(stage.video)
            if path == "/mouth.mjpg":
                return self._mjpeg(stage.mouth)
            if path == "/events":
                return self._sse()
            if path == "/api/state":
                return self._json(stage.snapshot())
            rel = path.lstrip("/")
            target = (STATIC_DIR / rel).resolve()
            if rel and STATIC_DIR in target.parents and target.is_file():
                return self._file(target)
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        # ---- plain responses
        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _file(self, p: Path):
            try:
                body = p.read_bytes()
            except OSError:
                return self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"
            self._send(HTTPStatus.OK, body, ctype)

        def _json(self, obj):
            self._send(HTTPStatus.OK, dumps(obj).encode(), "application/json; charset=utf-8")

        # ---- streams
        def _stream_headers(self, ctype: str):
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

        def _mjpeg(self, s: _Stream):
            self._stream_headers(f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            with s.cond:
                s.viewers += 1
            stage._want.set()
            seen = -1
            try:
                while not stage._stop.is_set():
                    with s.cond:
                        if s.seq == seen:
                            s.cond.wait(timeout=1.0)
                        if s.seq == seen or not s.jpeg:
                            continue
                        jpeg, seen = s.jpeg, s.seq
                    self.wfile.write(
                        f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                        f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                pass
            finally:
                with s.cond:
                    s.viewers -= 1

        def _sse(self):
            self._stream_headers("text/event-stream; charset=utf-8")
            q = stage.add_client()
            try:
                hello = stage.snapshot()
                with stage._ev_lock:
                    recent = list(stage._recent)
                hello["recent"] = [json.loads(m) for m in recent]
                self.wfile.write(b"retry: 1000\n\n" + _sse_data(dumps(hello)))
                self.wfile.flush()
                idle = 0.0
                while not stage._stop.is_set():
                    try:
                        msg = q.get(timeout=0.5)
                    except queue.Empty:
                        idle += 0.5
                        if idle >= 10.0:
                            idle = 0.0
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                        continue
                    idle = 0.0
                    chunks = [_sse_data(msg)]
                    while len(chunks) < 50:
                        try:
                            chunks.append(_sse_data(q.get_nowait()))
                        except queue.Empty:
                            break
                    self.wfile.write(b"".join(chunks))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                pass
            finally:
                stage.remove_client(q)

    return Handler


def _sse_data(msg: str) -> bytes:
    # JSON from json.dumps never contains raw newlines, but be safe.
    return ("data: " + msg.replace("\n", "\ndata: ") + "\n\n").encode()
