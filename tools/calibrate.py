#!/usr/bin/env python3
"""Calibrate the "Hey Lippy" wake phrase and check nod / shake thresholds.

  python tools/calibrate.py --wake            # 10 takes + ~2 min negatives -> data/wake/templates.npz
  python tools/calibrate.py --wake --takes 12 --neg-seconds 180
  python tools/calibrate.py --wake --keep     # add to the takes already saved instead of archiving them
  python tools/calibrate.py --rebuild         # recompute templates + threshold from saved recordings
  python tools/calibrate.py --nod             # record nods / shakes, print measured amplitudes

Keys in the preview window: SPACE start/stop, ESC or q quit.
Recordings are landmark sequences only (no images): data/wake/take_XX.npz, neg_<time>.npz, nod_XX.npz.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lippy import config  # noqa: E402
from lippy import wake  # noqa: E402

WIN = "Lippy calibration"
MOUTH_IDX = sorted(set(wake.INNER_UP + wake.INNER_LO + wake.OUTER_UP + wake.OUTER_LO + wake.MOUTH_CORNERS))
NEG_HINTS = [
    "Talk normally (out loud is fine)",
    "Silently mouth random sentences (NOT the wake phrase)",
    "Take a sip of a drink",
    "Yawn, stretch, rub your face",
    "Look around: left, right, down at the keyboard",
    "Smile, laugh, press your lips together",
    "Read something on screen to yourself",
    "Say 'hey' and other names out loud",
]


class Quit(Exception):
    pass


class Recorder:
    """Camera listener that buffers (t, landmarks) while recording."""

    def __init__(self, cam):
        self.cam = cam
        self.lock = threading.Lock()
        self.recording = False
        self.ts: list[float] = []
        self.lms: list = []
        self.aspect = config.FRAME_WIDTH / config.FRAME_HEIGHT
        self.tracker = wake.MouthTracker()
        cam.add_listener(self._on_frame)

    def _on_frame(self, fr) -> None:
        try:
            self.aspect = fr.bgr.shape[1] / fr.bgr.shape[0]
        except Exception:
            pass
        if fr.landmarks is not None:
            f, _ = wake.measure(fr.landmarks, self.aspect)
            self.tracker.update(fr.t, f)
        with self.lock:
            if self.recording:
                self.ts.append(fr.t)
                self.lms.append(None if fr.landmarks is None else np.array(fr.landmarks, dtype=np.float32))

    def start(self) -> None:
        with self.lock:
            self.ts, self.lms = [], []
            self.recording = True

    def stop(self):
        with self.lock:
            self.recording = False
            return list(self.ts), list(self.lms)


def draw(cv2, fr, lines, rec: Recorder, recording: bool, color=(255, 255, 255)):
    if fr is None:
        img = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), np.uint8)
    else:
        img = fr.bgr.copy()
        h, w = img.shape[:2]
        if fr.landmarks is not None:
            for i in MOUTH_IDX + [wake.NOSE_TIP, *wake.EYE_OUTER]:
                x, y = fr.landmarks[i][:2]
                cv2.circle(img, (int(x * w), int(y * h)), 2, (0, 255, 0), -1)
        img = cv2.flip(img, 1)  # mirror view
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 24 + 26 * len(lines)), (0, 0, 0), -1)
    for k, line in enumerate(lines):
        cv2.putText(img, line, (10, 28 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    # activity bar
    act = min(1.0, rec.tracker.speed / wake.ACTIVE_FULL_SPEED)
    cv2.rectangle(img, (10, h - 20), (10 + int(200 * act), h - 8), (0, 200, 255), -1)
    cv2.rectangle(img, (10, h - 20), (210, h - 8), (200, 200, 200), 1)
    still = rec.tracker.speed < rec.tracker.still_speed
    cv2.putText(img, "still" if still else "moving", (220, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)
    if recording:
        cv2.circle(img, (w - 25, h - 25), 10, (0, 0, 255), -1)
    if fr is not None and fr.landmarks is None:
        cv2.putText(img, "NO FACE", (w // 2 - 70, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.imshow(WIN, img)


def key(cv2, delay=15) -> int:
    k = cv2.waitKey(delay) & 0xFF
    if k in (27, ord("q")):
        raise Quit()
    return k


def wait_space(cv2, cam, rec, lines):
    while True:
        draw(cv2, cam.latest(), lines + ["Press SPACE to start"], rec, False)
        if key(cv2) == ord(" "):
            return


def record_take(cv2, cam, rec, title: str, phrase_lines: list[str], still_s: float = 1.0):
    """SPACE to start; keep still for still_s; then act; SPACE to stop."""
    wait_space(cv2, cam, rec, [title])
    rec.start()
    t0 = time.monotonic()
    while True:
        el = time.monotonic() - t0
        if el < still_s:
            lines = [title, f"Keep your mouth still... {still_s - el:.1f}"]
            col = (0, 255, 255)
        else:
            lines = [title] + phrase_lines + ["...then keep still and press SPACE"]
            col = (0, 255, 0)
        draw(cv2, cam.latest(), lines, rec, True, col)
        if key(cv2) == ord(" ") and el > still_s + 0.3:
            break
    return rec.stop()


def record_timed(cv2, cam, rec, title: str, seconds: float, hints: list[str]):
    wait_space(cv2, cam, rec, [title, f"{seconds:.0f} s session; SPACE again ends early"])
    rec.start()
    t0 = time.monotonic()
    while True:
        el = time.monotonic() - t0
        if el >= seconds:
            break
        hint = hints[int(el // 15) % len(hints)]
        draw(cv2, cam.latest(), [title, f"{seconds - el:4.0f} s left", hint], rec, True)
        if key(cv2) == ord(" ") and el > 2:
            break
    return rec.stop()


def open_camera(index: int):
    from lippy.capture import Camera  # parallel module (builder A)

    cam = Camera(index, compute_mouth=False)
    cam.start()
    t0 = time.monotonic()
    while cam.latest() is None:
        if getattr(cam, "error", None) or time.monotonic() - t0 > 10:
            raise SystemExit(f"camera did not start: {getattr(cam, 'error', 'timeout')}")
        time.sleep(0.05)
    return cam


def saved(pattern: str) -> list[Path]:
    return sorted(config.WAKE_DIR.glob(pattern))


def rebuild() -> int:
    takes = [wake.load_recording(p) for p in saved("take_*.npz")]
    negs = [wake.load_recording(p) for p in saved("neg_*.npz")]
    print(f"{len(takes)} takes, {len(negs)} negative sessions "
          f"({sum(wake.rec_minutes(r) for r in negs):.1f} min) in {config.WAKE_DIR}")
    if not takes:
        print("nothing to build; run --wake first")
        return 1
    if not negs:
        print("WARNING: no negatives recorded; the threshold cannot be checked against false triggers")
    tpl = wake.calibrate(takes, negs)
    if tpl is None:
        return 1
    wake.save_templates(tpl, config.WAKE_TEMPLATES_FILE)
    print(f"durations (s): {np.round(tpl['durations'], 2).tolist()}  still_speed {float(tpl['still_speed']):.3f}")
    print(f"saved {config.WAKE_TEMPLATES_FILE}")
    return 0


def archive_old() -> None:
    old = saved("take_*.npz") + saved("neg_*.npz")
    if not old:
        return
    dest = config.WAKE_DIR / ("old_" + time.strftime("%Y%m%d_%H%M%S"))
    dest.mkdir(parents=True)
    for p in old:
        shutil.move(str(p), dest / p.name)
    print(f"moved {len(old)} earlier recordings to {dest}")


def run_wake(args) -> int:
    import cv2

    config.WAKE_DIR.mkdir(parents=True, exist_ok=True)
    if not args.keep:
        archive_old()
    start_idx = len(saved("take_*.npz"))
    cam = open_camera(args.camera)
    rec = Recorder(cam)
    try:
        i = 0
        while i < args.takes:
            ts, lms = record_take(
                cv2, cam, rec, f"Take {i + 1}/{args.takes}",
                ["NOW: silently mouth 'Hey Lippy'", "(clear, natural, no sound)"])
            r = {"t": np.array(ts), "aspect": rec.aspect, "path": "live",
                 "landmarks": _stack(lms)}
            n_face = sum(lm is not None for lm in lms)
            if n_face < 0.8 * max(1, len(lms)) or wake.take_template(r) is None:
                print(f"take {i + 1}: face lost or no mouth movement found, please redo")
                continue
            p = config.WAKE_DIR / f"take_{start_idx + i:02d}.npz"
            wake.save_recording(p, ts, lms, rec.aspect, "take")
            dur = wake.take_template(r)[1]
            print(f"take {i + 1}: saved {p.name} ({len(ts)} frames, phrase+pad {dur:.2f} s)")
            i += 1
        ts, lms = record_timed(cv2, cam, rec, "Negatives: everything EXCEPT 'Hey Lippy'",
                               args.neg_seconds, NEG_HINTS)
        p = config.WAKE_DIR / f"neg_{time.strftime('%Y%m%d_%H%M%S')}.npz"
        wake.save_recording(p, ts, lms, rec.aspect, "negative")
        print(f"saved {p.name} ({len(ts)} frames)")
    except Quit:
        print("quit")
    finally:
        cam.stop()
        cv2.destroyAllWindows()
    return rebuild()


def _stack(lms):
    arr = np.full((len(lms), 468, 3), np.nan, dtype=np.float32)
    for k, lm in enumerate(lms):
        if lm is not None:
            arr[k] = lm
    return arr


def gesture_report(name: str, r: dict) -> None:
    heads = [wake.measure(lm, r["aspect"])[1] for lm in r["landmarks"] if np.isfinite(lm[0, 0])]
    if len(heads) < 5:
        print(f"{name}: no face")
        return
    hd = np.array(heads)
    fe = wake.FaceEvents(templates={})
    evs = wake.replay(r, fe, "preview")
    print(f"{name}: pitch p2p {np.ptp(hd[:, 0]):.3f} (NOD_AMP {wake.NOD_AMP}), "
          f"yaw p2p {np.ptp(hd[:, 1]):.3f} (SHAKE_AMP {wake.SHAKE_AMP}), "
          f"swings pitch {wake.count_swings(list(hd[:, 0]), wake.NOD_AMP)} / "
          f"yaw {wake.count_swings(list(hd[:, 1]), wake.SHAKE_AMP)}  -> detected {[e for _, e in evs]}")


def run_nod(args) -> int:
    import cv2

    config.WAKE_DIR.mkdir(parents=True, exist_ok=True)
    cam = open_camera(args.camera)
    rec = Recorder(cam)
    plan = [("nod", "NOW: nod 'yes' 2-3 times"), ("shake", "NOW: shake your head 'no' 2-3 times"),
            ("natural", "NOW: just look around / glance at the keyboard (should detect nothing)")]
    try:
        for kind, prompt in plan:
            for j in range(args.gesture_takes):
                ts, lms = record_take(cv2, cam, rec, f"{kind} {j + 1}/{args.gesture_takes}", [prompt], still_s=0.5)
                p = config.WAKE_DIR / f"{kind}_{j:02d}.npz"
                wake.save_recording(p, ts, lms, rec.aspect, kind)
                gesture_report(p.name, {"t": np.array(ts), "landmarks": _stack(lms), "aspect": rec.aspect})
    except Quit:
        print("quit")
    finally:
        cam.stop()
        cv2.destroyAllWindows()
    print("If real nods/shakes show p2p well above the AMP constants and 'natural' detects nothing,")
    print("the thresholds are fine; otherwise adjust NOD_AMP / SHAKE_AMP / GESTURE_* in lippy/wake.py.")
    return 0


def main() -> int:
    from lippy import userdata
    userdata.ensure()   # ~/Library/Application Support/Lippy (+ one-time migration from data/)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--wake", action="store_true", help="record takes + negatives, then build templates")
    g.add_argument("--rebuild", action="store_true", help="rebuild templates from saved recordings")
    g.add_argument("--nod", action="store_true", help="record nods / shakes and print amplitudes")
    ap.add_argument("--takes", type=int, default=10)
    ap.add_argument("--neg-seconds", type=float, default=120.0)
    ap.add_argument("--gesture-takes", type=int, default=3)
    ap.add_argument("--keep", action="store_true", help="keep earlier takes (default: archive them)")
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    args = ap.parse_args()
    if args.rebuild:
        return rebuild()
    if args.nod:
        return run_nod(args)
    return run_wake(args)


if __name__ == "__main__":
    sys.exit(main())
