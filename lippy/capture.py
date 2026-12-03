"""Webcam capture, face tracking and the Auto-AVSR mouth crop.

This module owns the ONE implementation of the mouth crop. It is used both live
(`Camera`, per frame) and offline (`lippy.vsr.LipReader.transcribe_file` via
`crop_sequence`), so the model sees the same input either way.

How the crop matches Auto-AVSR's preprocessing
----------------------------------------------
Upstream (third_party/auto_avsr/preparation/detectors/retinaface/video_process.py,
the detector used to build the training data) does, per clip:
  1. 68-point (dlib/FAN layout) landmarks per frame; missing frames linearly
     interpolated, leading/trailing gaps held.
  2. Per frame: landmarks averaged over a centred window of +-6 frames, then
     re-centred on the current frame's landmark mean (so smoothing only affects
     rotation / scale, never translation).
  3. Similarity transform (cv2.estimateAffinePartial2D, LMEDS) mapping stable
     points (28, 33, 36, 39, 42, 45, 48, 54) onto `20words_mean_face.npy`;
     warp the frame to 256x256.
  4. Cut a 96x96 patch centred on the mean of the transformed mouth points 48:68.
  5. Grayscale (the inference tutorial crops RGB and converts with torchvision
     Grayscale; we convert the full frame with cv2 BGR2GRAY first, same 0.299/0.587/0.114 weights,
     only uint8 rounding differs).
  The model-side transform (/255, CenterCrop 88, Normalize(0.421, 0.165)) is applied
  in vsr.py by reusing upstream's `VideoTransform("test")`.

We reuse upstream's `VideoProcess.affine_transform` and `cut_patch` directly. Deviations:
  * Landmarks come from MediaPipe FaceMesh (468 points) mapped to the 68-point layout
    with the standard FaceMesh->dlib index table below, instead of RetinaFace+FAN.
  * Smoothing is causal: mean over the last MOUTH_SMOOTH_FRAMES frames (incl. the
    current one) instead of a centred window, so the live path never waits for
    future frames. Re-centring on the current frame is kept, so the crop position
    has no lag; only rotation/scale lag by ~3 frames.
  * Offline clips run through the exact same causal cropper. Missing-face frames are
    interpolated first (as upstream) offline; live frames without a face get
    mouth=None (transcribe_frames then rebuilds the whole clip with interpolation).
  * A patch that falls partly outside the warped 256x256 image is zero-padded to
    96x96 (upstream would produce a ragged array and crash).
"""
from __future__ import annotations

import collections
import sys
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

from lippy import config
from lippy.types import Frame

if str(config.AUTO_AVSR_DIR) not in sys.path:
    sys.path.append(str(config.AUTO_AVSR_DIR))

from preparation.detectors.retinaface.video_process import (  # noqa: E402  (Auto-AVSR)
    VideoProcess,
    cut_patch,
)

# --- Constants owned by this module -----------------------------------------
# Causal landmark smoothing window (frames, incl. current). Upstream: centred, 13 frames.
MOUTH_SMOOTH_FRAMES = 7
MOUTH_SIZE = 96
# FaceMesh index for each of the 68 dlib/FAN points (jaw 0-16, brows 17-26, nose 27-35,
# eyes 36-47, outer lips 48-59, inner lips 60-67). Subject's right eye = dlib 36-41.
MESH_TO_68 = np.array([
    162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389,
    71, 63, 105, 66, 107, 336, 296, 334, 293, 301,
    168, 197, 5, 4, 75, 97, 2, 326, 305,
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
    78, 82, 13, 312, 308, 317, 14, 87,
])
FACE_MESH_MIN_DETECTION = 0.5
FACE_MESH_MIN_TRACKING = 0.5

_video_process: VideoProcess | None = None


def _vp() -> VideoProcess:
    global _video_process
    if _video_process is None:
        _video_process = VideoProcess(convert_gray=True)  # loads 20words_mean_face.npy by abs path
    return _video_process


def mesh_to_68(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """(468,3) normalised FaceMesh -> (68,2) pixel coords in dlib layout."""
    pts = landmarks[MESH_TO_68, :2].astype(np.float64)
    return pts * np.array([width, height], dtype=np.float64)


def _crop_one(gray: np.ndarray, smoothed68: np.ndarray) -> Optional[np.ndarray]:
    vp = _vp()
    warped, warped_lm = vp.affine_transform(gray, smoothed68, vp.reference, grayscale=False)
    try:
        patch = cut_patch(warped, warped_lm[vp.start_idx:vp.stop_idx], MOUTH_SIZE // 2, MOUTH_SIZE // 2)
    except OverflowError:
        return None
    if patch.shape != (MOUTH_SIZE, MOUTH_SIZE):
        fixed = np.zeros((MOUTH_SIZE, MOUTH_SIZE), dtype=np.uint8)
        h, w = min(patch.shape[0], MOUTH_SIZE), min(patch.shape[1], MOUTH_SIZE)
        fixed[:h, :w] = patch[:h, :w]
        patch = fixed
    return patch.astype(np.uint8)


class MouthCropper:
    """Streaming mouth cropper (one instance per stream). Feed frames in order."""

    def __init__(self, window: int = MOUTH_SMOOTH_FRAMES):
        self.history: collections.deque[np.ndarray] = collections.deque(maxlen=window)

    def reset(self) -> None:
        self.history.clear()

    def __call__(self, bgr: np.ndarray, landmarks: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if landmarks is None:
            self.reset()
            return None
        h, w = bgr.shape[:2]
        return self.push68(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), mesh_to_68(landmarks, w, h))

    def push68(self, gray: np.ndarray, lm68: np.ndarray) -> Optional[np.ndarray]:
        self.history.append(lm68)
        smoothed = np.mean(self.history, axis=0)
        smoothed += lm68.mean(axis=0) - smoothed.mean(axis=0)
        return _crop_one(gray, smoothed)


def crop_sequence(bgr_frames: list[np.ndarray], landmarks: list[Optional[np.ndarray]]) -> Optional[np.ndarray]:
    """Offline crop for a whole clip -> (T,96,96) uint8, or None if no face anywhere.

    Missing landmarks are interpolated / edge-held like upstream, then every frame goes
    through the same causal MouthCropper as the live path.
    """
    lm68: list[Optional[np.ndarray]] = []
    for bgr, lm in zip(bgr_frames, landmarks):
        lm68.append(None if lm is None else mesh_to_68(lm, bgr.shape[1], bgr.shape[0]))
    filled = _vp().interpolate_landmarks(lm68)
    if not filled:
        return None
    cropper = MouthCropper()
    out = []
    for bgr, lm in zip(bgr_frames, filled):
        patch = cropper.push68(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), lm)
        out.append(patch if patch is not None else (out[-1] if out else None))
    if all(p is None for p in out):
        return None
    first = next(p for p in out if p is not None)
    out = [first if p is None else p for p in out]
    return np.stack(out)


class FaceTracker:
    """MediaPipe FaceMesh (refine_landmarks=False) in video/tracking mode."""

    def __init__(self):
        import mediapipe as mp

        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=FACE_MESH_MIN_DETECTION,
            min_tracking_confidence=FACE_MESH_MIN_TRACKING,
        )

    def __call__(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self._mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0].landmark
        return np.array([(p.x, p.y, p.z) for p in lm], dtype=np.float32)

    def close(self) -> None:
        self._mesh.close()


# Landmarks and the mouth crop use the full camera frame; the frame kept in Frame.bgr (held for a
# whole utterance: up to 60 s x 25 fps) is scaled down to this width so 1280x720 capture doesn't
# triple memory. Landmarks are normalised, so a later re-crop from it still lines up.
STORE_MAX_WIDTH = 640


def _downscale(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w <= STORE_MAX_WIDTH:
        return bgr
    return cv2.resize(bgr, (STORE_MAX_WIDTH, round(h * STORE_MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)


# --- Camera choice (Settings > Camera) -------------------------------------------
RESOLUTIONS = {"640x480": (640, 480), "1280x720": (1280, 720)}
AUTO_PREFERENCE = ((1280, 720), (640, 480))


def list_cameras() -> list[dict]:
    """Video devices as [{index, unique_id, name}], in OpenCV's order (OpenCV's AVFoundation
    backend opens `devicesWithMediaType:` index i), so `index` is what cv2.VideoCapture takes.
    Includes Continuity Camera (iPhone) and external webcams when macOS lists them. [] if
    AVFoundation is unavailable."""
    try:
        import AVFoundation as AV
        devs = list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo) or [])
        devs += list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeMuxed) or [])
    except Exception:  # noqa: BLE001
        return []
    return [{"index": i, "unique_id": str(d.uniqueID()), "name": str(d.localizedName())}
            for i, d in enumerate(devs)]


def camera_formats(unique_id: str) -> list[tuple[int, int, float]]:
    """(width, height, max fps) for each format the device offers; [] if unknown."""
    try:
        import AVFoundation as AV
        import CoreMedia
        d = AV.AVCaptureDevice.deviceWithUniqueID_(unique_id) if unique_id else \
            AV.AVCaptureDevice.defaultDeviceWithMediaType_(AV.AVMediaTypeVideo)
        if d is None:
            return []
        out = []
        for f in d.formats() or []:
            dims = CoreMedia.CMVideoFormatDescriptionGetDimensions(f.formatDescription())
            fps = max([float(r.maxFrameRate()) for r in f.videoSupportedFrameRateRanges()] or [0.0])
            out.append((int(dims.width), int(dims.height), fps))
        return out
    except Exception:  # noqa: BLE001
        return []


def choose_resolution(setting: str, formats: list[tuple[int, int, float]]) -> tuple[int, int]:
    """What to ask the camera for. A fixed setting is used as is (the camera picks the nearest it
    has). "auto" takes the best of AUTO_PREFERENCE the camera offers at >= config.FPS, and falls
    back to 640x480 when the formats are unknown. The mouth crop is resolution-independent
    (landmarks are normalised and the face is warped to 256x256), so this only changes sharpness."""
    if setting in RESOLUTIONS:
        return RESOLUTIONS[setting]
    have = {(w, h) for w, h, fps in formats if fps <= 0 or fps >= config.FPS}
    for wh in AUTO_PREFERENCE:
        if wh in have:
            return wh
    return (config.FRAME_WIDTH, config.FRAME_HEIGHT)


def resolve_camera(unique_id: str, cameras: Optional[list[dict]] = None,
                   fallback_index: int = config.CAMERA_INDEX) -> tuple[int, str]:
    """(OpenCV index, unique id actually used) for the chosen camera. A camera that is not
    connected right now (iPhone out of range) falls back to `fallback_index`."""
    cams = list_cameras() if cameras is None else cameras
    for c in cams:
        if unique_id and c["unique_id"] == unique_id:
            return c["index"], c["unique_id"]
    for c in cams:
        if c["index"] == fallback_index:
            return c["index"], c["unique_id"]
    return fallback_index, ""


# Idle / pause behaviour (SilentApp drives these; see Camera.set_light / set_paused / boost).
LIGHT_FPS = 5.0          # idle with "Hey Lippy" off: face tracking only, this often, no mouth crop
BOOST_S = 2.0            # boost(): full rate for at least this long (hotkey pressed, hold not yet)
STALL_S = 2.0            # no frame for this long after the first one: give up, set .error
FIRST_FRAME_S = 10.0     # ... and before the first one (device start-up, Continuity Camera)


class Camera:
    """Background webcam thread: ~25 fps Frames with landmarks (+ mouth crop).

    With index=None the camera is chosen from config.CAMERA_UNIQUE_ID / CAMERA_INDEX and the
    resolution from config.CAMERA_RESOLUTION when the thread starts.

    The app's own listener is added with primary=True. Other listeners (the recorder, the stage
    view) always get full-rate frames, and keep the device open while the app is paused:
      set_paused(True)  closes the device (the green light goes off) while only primary
                        listeners are attached; set_paused(False) opens it again
      set_light(True)   idle: track the face at LIGHT_FPS, no mouth crop (saves CPU / battery)
      boost()           full rate right now, for BOOST_S (hotkey pressed: the hold may follow)
    If the camera stops delivering frames (STALL_S) the thread releases it and sets .error, so
    the app's camera check restarts it."""

    def __init__(self, index: Optional[int] = None, compute_mouth: bool = True):
        self.index = index
        self.unique_id = ""
        self.size: tuple[int, int] | None = None   # what the camera actually delivers
        self.opened_index: int | None = None
        self.compute_mouth = compute_mouth
        self._listeners: list[Callable[[Frame], None]] = []
        self._primary: set[int] = set()
        self._latest: Frame | None = None
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()        # start() / stop() from several threads
        self._stop = threading.Event()
        self._wake = threading.Event()             # paused / light changed: re-check now
        self._thread: threading.Thread | None = None
        self._paused = False
        self._light = False
        self._boost_until = 0.0
        self.sleeping = False                      # paused: device closed on purpose
        self.error: str | None = None

    def add_listener(self, fn: Callable[[Frame], None], primary: bool = False) -> None:
        self._listeners.append(fn)
        if primary:
            self._primary.add(id(fn))
        self._wake.set()

    def remove_listener(self, fn: Callable[[Frame], None]) -> None:
        try:
            self._listeners.remove(fn)
        except ValueError:
            pass
        self._primary.discard(id(fn))
        self._wake.set()

    def _others(self) -> bool:
        """Is anyone but the app listening (recorder, stage view)? They need full-rate video."""
        return any(id(fn) not in self._primary for fn in list(self._listeners))

    def set_paused(self, on: bool) -> None:
        self._paused = bool(on)
        self._wake.set()

    def set_light(self, on: bool) -> None:
        if bool(on) != self._light:
            self._light = bool(on)
            self._wake.set()

    def boost(self, seconds: float = BOOST_S) -> None:
        self._boost_until = time.monotonic() + seconds
        self._wake.set()

    def is_light(self, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        return self._light and now >= self._boost_until and not self._others()

    def should_sleep(self) -> bool:
        return self._paused and not self._others()

    def latest(self) -> Frame | None:
        with self._lock:
            return self._latest

    def start(self) -> None:
        with self._start_lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            with self._lock:
                self._latest = None
            self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._start_lock:
            self._stop.set()
            self._wake.set()
            if self._thread:
                self._thread.join(timeout=2.0)
                self._thread = None

    def _open(self):
        if self.index is None:
            index, self.unique_id = resolve_camera(config.CAMERA_UNIQUE_ID)
            want = choose_resolution(config.CAMERA_RESOLUTION, camera_formats(self.unique_id))
        else:
            index, want = self.index, (config.FRAME_WIDTH, config.FRAME_HEIGHT)
        self.opened_index = index
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            return cap, index
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, want[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, want[1])
        cap.set(cv2.CAP_PROP_FPS, config.FPS)
        self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        print(f"[capture] camera {index} {self.unique_id or ''} asked {want[0]}x{want[1]}, "
              f"got {self.size[0]}x{self.size[1]}", file=sys.stderr)
        return cap, index

    def _make_tracker(self):
        return FaceTracker()

    def _run(self) -> None:
        self.error = None
        cap = None
        tracker = None
        cropper = MouthCropper()
        period = 1.0 / config.FPS
        next_t = next_light = 0.0
        opened_at = last_ok = 0.0
        got_frame = False
        try:
            while not self._stop.is_set():
                if self.should_sleep():
                    if cap is not None:          # paused: close the device (green light off)
                        cap.release()
                        cap = None
                        with self._lock:
                            self._latest = None
                        print("[capture] paused: camera closed", file=sys.stderr)
                    self.sleeping = True
                    self._wake.wait(0.5)
                    self._wake.clear()
                    continue
                self.sleeping = False
                if cap is None:
                    cap, index = self._open()
                    if not cap.isOpened():
                        self.error = f"cannot open camera {index} (check macOS camera permission)"
                        print(f"[capture] {self.error}", file=sys.stderr)
                        cap.release()
                        cap = None
                        return
                    if tracker is None:
                        tracker = self._make_tracker()
                    cropper.reset()
                    opened_at = last_ok = time.monotonic()
                    got_frame = False
                    next_t = next_light = opened_at
                ok, bgr = cap.read()
                now = time.monotonic()
                if not ok:
                    if now - last_ok > (STALL_S if got_frame else FIRST_FRAME_S):
                        self.error = "camera stopped delivering frames"
                        print(f"[capture] {self.error}: releasing it", file=sys.stderr)
                        return                   # finally releases; the app's check restarts us
                    time.sleep(0.01)
                    continue
                last_ok, got_frame = now, True
                if self.is_light(now):
                    # Idle: face tracking a few times a second keeps "face present" and the
                    # camera checks alive; frames in between are read (to drain) and dropped.
                    if now < next_light:
                        continue
                    next_light = now + 1.0 / LIGHT_FPS
                    next_t = now
                    landmarks = tracker(bgr)
                    cropper.reset()
                    mouth = None
                else:
                    # Pace to 25 fps (Mac webcams usually deliver 30): drop early frames.
                    if now < next_t - 0.25 * period:
                        continue
                    next_t = max(next_t + period, now - period)
                    landmarks = tracker(bgr)
                    mouth = cropper(bgr, landmarks) if self.compute_mouth else None
                frame = Frame(t=now, bgr=_downscale(bgr), landmarks=landmarks, mouth=mouth)
                with self._lock:
                    self._latest = frame
                for fn in list(self._listeners):
                    try:
                        fn(frame)
                    except Exception as e:  # a bad listener must not kill the camera
                        print(f"[capture] listener error: {e!r}", file=sys.stderr)
        finally:
            self.sleeping = False
            if cap is not None:
                cap.release()
            if tracker is not None:
                tracker.close()
