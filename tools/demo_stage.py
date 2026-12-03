"""Run the stage view against a fake Lippy (no webcam, no model, no Claude).

    .venv/bin/python tools/demo_stage.py            # then open the printed URL
    .venv/bin/python tools/demo_stage.py --port 8766 --speed 1.5

A synthetic face is drawn with OpenCV (the mouth opens and closes while "mouthing"), with
FaceMesh-style landmarks for the lip outline, and a scripted loop of bus events plays:
wake -> listening -> hyps -> Jev pick -> Claude streaming -> Jev verify -> result -> preview or
auto-paste -> pasted: a Jev-accepted utterance (Claude skipped), an AirPods-assisted one with Jev
timed out, and a failed one.
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lippy import bus, config  # noqa: E402
from lippy.stage import LIPS_INNER, LIPS_OUTER, StageServer  # noqa: E402
from lippy.types import AppState, Frame  # noqa: E402

W, H = 640, 480


# --------------------------------------------------------------- fake parts
class FakeEvents:
    def __init__(self):
        self.activity = 0.0

    def mouth_activity(self) -> float:
        return self.activity


class FakeCamera:
    """25 fps synthetic face; mouth opening follows app.talking."""

    def __init__(self, app):
        self.app = app
        self._listeners = []
        self._latest = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="fake-camera", daemon=True)

    def add_listener(self, fn):
        self._listeners.append(fn)

    def latest(self):
        return self._latest

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        t0 = time.monotonic()
        while not self._stop.is_set():
            t = time.monotonic() - t0
            frame = synth_frame(t, self.app.talking, face=not self.app.face_hidden)
            self._latest = frame
            self.app.events.activity = (0.35 + 0.6 * abs(math.sin(t * 5.3))) if self.app.talking \
                else 0.03 + 0.02 * abs(math.sin(t))
            for fn in list(self._listeners):
                try:
                    fn(frame)
                except Exception as e:  # noqa: BLE001
                    print("listener error", e, file=sys.stderr)
            time.sleep(1 / 25)


def synth_frame(t: float, talking: bool, face: bool = True) -> Frame:
    # Background: slow diagonal gradient so the feed visibly moves.
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = (np.sin((xx + yy) / 140.0 + t * 0.6) + 1) * 0.5
    bgr = np.empty((H, W, 3), np.uint8)
    bgr[..., 0] = (70 + 50 * g).astype(np.uint8)
    bgr[..., 1] = (55 + 30 * g).astype(np.uint8)
    bgr[..., 2] = (45 + 20 * (1 - g)).astype(np.uint8)
    if not face:
        return Frame(t=time.monotonic(), bgr=bgr, landmarks=None, mouth=None)

    cx = W / 2 + 18 * math.sin(t * 0.7)
    cy = H / 2 + 8 * math.sin(t * 0.45)
    # Head, eyes, nose.
    cv2.ellipse(bgr, (int(cx), int(cy)), (120, 160), 0, 0, 360, (150, 175, 215), -1, cv2.LINE_AA)
    for dx in (-45, 45):
        cv2.ellipse(bgr, (int(cx + dx), int(cy - 45)), (18, 10), 0, 0, 360, (250, 250, 250), -1, cv2.LINE_AA)
        cv2.circle(bgr, (int(cx + dx), int(cy - 45)), 7, (60, 40, 30), -1, cv2.LINE_AA)
    cv2.line(bgr, (int(cx), int(cy - 25)), (int(cx - 8), int(cy + 20)), (110, 130, 170), 3, cv2.LINE_AA)

    # Mouth: opening animates while talking.
    open_ = (6 + 22 * abs(math.sin(t * 5.3)) * abs(math.sin(t * 1.7 + 0.5))) if talking else 3.0
    width = 52 + (8 * math.sin(t * 3.1) if talking else 0)
    mx, my = cx, cy + 70

    def ring(rx, ry_top, ry_bot, n):
        pts = []
        for i in range(n):  # start at left corner, go over the top, then back along the bottom
            a = math.pi * i / (n // 2)
            if i <= n // 2:
                pts.append((mx - rx * math.cos(a), my - ry_top * math.sin(a)))
            else:
                pts.append((mx - rx * math.cos(a), my - ry_bot * math.sin(a)))
        return np.array(pts, np.float32)

    outer = ring(width, 12 + open_ * 0.6, 14 + open_ * 0.9, len(LIPS_OUTER))
    inner = ring(width * 0.82, open_ * 0.35, open_ * 0.65, len(LIPS_INNER))
    cv2.fillPoly(bgr, [outer.astype(np.int32)], (80, 70, 190), cv2.LINE_AA)
    cv2.fillPoly(bgr, [inner.astype(np.int32)], (30, 20, 40), cv2.LINE_AA)

    lm = np.zeros((468, 3), np.float32)
    lm[:, 0], lm[:, 1] = cx / W, cy / H
    lm[LIPS_OUTER, 0], lm[LIPS_OUTER, 1] = outer[:, 0] / W, outer[:, 1] / H
    lm[LIPS_INNER, 0], lm[LIPS_INNER, 1] = inner[:, 0] / W, inner[:, 1] / H

    half = 70
    x0, y0 = int(mx - half), int(my - half)
    crop = bgr[max(0, y0):y0 + 2 * half, max(0, x0):x0 + 2 * half]
    mouth = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (96, 96), interpolation=cv2.INTER_AREA)
    return Frame(t=time.monotonic(), bgr=bgr, landmarks=lm, mouth=mouth)


class FakeApp:
    def __init__(self):
        self.state = AppState.IDLE
        self.events = FakeEvents()
        self.camera = None          # appears later, like the real app
        self.talking = False
        self.face_hidden = False
        self.enabled, self.wake_on, self.level = True, True, "light"

    def settings(self) -> dict:
        return {"enabled": self.enabled, "wake": self.wake_on, "wake_available": True,
                "level": self.level, "auto_paste": True, "jev": True}


# ------------------------------------------------------------------ script
SCRIPTS = [
    dict(app=("Terminal", "com.apple.Terminal", "prompt"),
         hyps=["run the test", "rum the tests", "run the desk", "run that test", "ron the tests",
               "run the text", "one the tests", "run a test", "run the toast", "run it test"],
         final="Run the tests.", source="snap", conf=0.94, latency=0.02, phrase="run_tests"),
    # Jev accepts: Claude skipped, auto-pasted.
    dict(app=("Terminal", "com.apple.Terminal", "prompt"),
         hyps=["git status places", "get status please", "git status please", "git stat us please",
               "get a status please", "git status police", "it status please", "git status pleas",
               "get stat us please", "git state us please"],
         final="Git status, please.", source="jev", conf=0.93, latency=0.41, auto=True,
         jev=dict(choice="c3", text="Git status, please.", confidence=0.93, latency_s=0.41, accepted=True,
                  options=[("c3", "git status please", 0.93), ("c1", "git status places", 0.03),
                           ("c2", "get status please", 0.02), ("c5", "git status police", 0.01),
                           ("none", "none of these", 0.01)])),
    dict(app=("Claude Code", "com.anthropic.claudefordesktop", "prompt"),
         hyps=["fix the failing test and show me the this", "fix the feeling test and show me the diff",
               "fix the failing tests and show me this", "six the failing test and so me the diff",
               "fix that failing test and show the diff", "fix the failing test show me the diff",
               "fix the filling test and show me the desk", "fix a failing test and show me this",
               "fix the failing desk and show me the diff", "fix the failing test and showed the diff"],
         final="Fix the failing test and show me the diff.", source="claude", conf=0.86, latency=1.34,
         auto=True, verify=0.94,
         jev=dict(choice="c6", text="fix the failing test show me the diff", confidence=0.46, latency_s=0.52,
                  accepted=False,
                  options=[("c6", "fix the failing test show me the diff", 0.46),
                           ("c2", "fix the feeling test and show me the diff", 0.21),
                           ("c1", "fix the failing test and show me the this", 0.17),
                           ("c5", "fix that failing test and show the diff", 0.1),
                           ("none", "none of these", 0.06)])),
    dict(app=("Terminal", "com.apple.Terminal", "prompt"),
         hyps=["open a full request", "open a pull request", "often a full request", "open up full request",
               "open the pull request", "open a pole request", "open a full quest", "open a ball request",
               "open of full request", "hope a full request"],
         final="Open a pull request.", source="fusion", conf=0.95, latency=1.12,
         airpods=("open_pr", 0.41, 0.33), verify=0.22,
         jev=dict(ok=False, error="timed out")),
    dict(app=("Slack", "com.tinyspeck.slackmacgap", "chat"),
         hyps=["the bit", "they bet", "a bit", "the pit", "uh bit", "the bid", "de bit", "the bait",
               "they bid", "a pit"],
         final="", source="claude", conf=0.12, latency=0.98,
         airpods=("explain_file", 1.42, 0.05),
         error="Didn't catch that. Try again, a bit more exaggerated.",
         jev=dict(choice="none", text="", confidence=0.71, latency_s=0.38, accepted=False,
                  options=[("none", "none of these", 0.71), ("c1", "the bit", 0.12), ("c3", "a bit", 0.09),
                           ("c2", "they bet", 0.05), ("c4", "the pit", 0.03)])),
]


def run_script(app: FakeApp, sp: float, stop: threading.Event) -> None:
    def wait(s):
        return stop.wait(s / sp)

    def ui(state, text="", raw=""):
        app.state = AppState(state)
        bus.publish("state", state=state, text=text, raw=raw)

    bus.publish("settings", **app.settings())
    i = 0
    while not stop.is_set():
        sc = SCRIPTS[i % len(SCRIPTS)]
        i += 1
        ui("idle")
        if wait(3.0):
            return
        app.talking = True                     # "Hey Lippy"
        if wait(0.9):
            return
        ui("listening")
        bus.publish("log", msg="listening (wake)")
        name, bid, style = sc["app"]
        bus.publish("context", app_name=name, bundle_id=bid, style=style)
        if wait(1.4):
            return
        if "airpods" in sc:
            label, dist, margin = sc["airpods"]
            bus.publish("airpods", label=label, distance=dist, margin=margin)
        if wait(1.6):
            return
        app.talking = False
        if wait(1.2):
            return
        ui("thinking")
        if wait(1.8):
            return
        hyps = [[h, round(-1.2 - 0.9 * k - 0.15 * k * k, 2)] for k, h in enumerate(sc["hyps"])]
        raw = hyps[0][0]
        bus.publish("hyps", hyps=hyps, vsr_s=1.8, frames=72, dur_s=2.9,
                    lip_motion=0.031)
        ui("thinking", "", raw)
        jv = sc.get("jev")
        accepted = bool(jv and jv.get("accepted"))
        if wait(0.5 if sc["source"] != "snap" else 0.1):
            return
        if jv:                                  # Jev answers fast, before Claude
            if jv.get("ok") is False:
                bus.publish("judge", phase="pick", ok=False, error=jv.get("error", "timed out"), accepted=False)
            else:
                bus.publish("judge", phase="pick", ok=True, choice=jv["choice"], text=jv["text"],
                            confidence=jv["confidence"], latency_s=jv["latency_s"], accepted=accepted,
                            error=None,
                            options=[{"key": k, "text": t, "p": p} for k, t, p in jv["options"]])
            if wait(1.2):
                return
        final = sc["final"]
        if final and not accepted:             # Claude streams unless Jev skipped it
            words = final.split(" ")
            steps = 1 if sc["source"] == "snap" else len(words)
            for k in range(1, steps + 1):
                ui("thinking", " ".join(words[:k]) if steps > 1 else final, raw)
                if wait(0.18):
                    return
        if "verify" in sc and final:
            if wait(0.4):
                return
            bus.publish("judge", phase="verify", probability=sc["verify"], latency_s=0.31, error=None,
                        text=final)
        ap = None
        if "airpods" in sc:
            label, dist, margin = sc["airpods"]
            ap = {"label": label, "distance": dist, "margin": margin}
        bus.publish("result", text=final, confidence=sc["conf"], source=sc["source"],
                    matched_phrase=sc.get("phrase") or (ap["label"] if ap and final else None),
                    raw_best=raw, latency_s=sc["latency"],
                    notes="" if final else "guesses disagree, nothing confident", airpods=ap,
                    auto=bool(sc.get("auto")))
        if sc.get("error"):
            ui("error", sc["error"], raw)
            if wait(2.5):
                return
            continue
        if sc.get("auto"):                      # pasted without a preview
            if wait(0.5):
                return
        else:
            ui("preview", final, raw)
            if wait(2.6):
                return
        bus.publish("pasted", text=final)
        ui("sent", final)
        if wait(1.4):
            return


def main() -> None:
    p = argparse.ArgumentParser(description="Stage view demo with a fake Lippy")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--speed", type=float, default=1.0, help="script speed multiplier")
    args = p.parse_args()
    config.AIRPODS_ENABLED = True   # the fake script includes AirPods events: show their phrases

    app = FakeApp()
    stage = StageServer(app, port=args.port)
    stage.start()
    print(f"stage view: {stage.url}", flush=True)

    def bring_up_camera():
        time.sleep(1.0)            # like the real app: camera exists only after app.start()
        cam = FakeCamera(app)
        cam.start()
        app.camera = cam
    threading.Thread(target=bring_up_camera, daemon=True).start()

    stop = threading.Event()
    th = threading.Thread(target=run_script, args=(app, args.speed, stop), daemon=True)
    th.start()
    try:
        while th.is_alive():
            th.join(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        stage.stop()


if __name__ == "__main__":
    main()
