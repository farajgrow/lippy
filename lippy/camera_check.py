"""Camera check: is the face big enough, lit well enough and centred? Plus a live preview view.

    assess(frame) -> {"face": bool, "size_ok": bool, "light_ok": bool, "centred": bool, "hint": str,
                      "size": 0..1, "brightness": 0..255, "offset": 0..1}
        Pure numpy, no AppKit: unit-testable. `frame` is a lippy.types.Frame (bgr + FaceMesh
        landmarks, normalised 0..1) or anything with .bgr / .landmarks.

    make_preview_view(app, frame) -> NSView
        A self-contained preview for an NSWindow: mirrored camera image (~10 fps, from the app's
        existing camera: app.camera.latest()), three meters (face size, light, centring) and a
        plain hint ("Move closer", "Too dark: face a window or turn on a light"). `frame` is the
        NSRect it occupies. It starts updating when it is put in a window and stops when removed;
        view.stop() also stops it. Used by onboarding (Camera check step) and the settings window.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

# Face width (FaceMesh x-extent, fraction of the frame width): good range for a laptop camera.
SIZE_MIN, SIZE_MAX = 0.22, 0.62
# Mean grey level of the face area (0..255).
LIGHT_MIN, LIGHT_MAX = 70.0, 215.0
# Face centre distance from the frame centre (fraction of half the frame), above = off-centre.
OFFSET_MAX = 0.45
PREVIEW_FPS = 10

HINT_NO_FACE = "Can't see a face. Look at the camera."
HINT_DARK = "Too dark: face a window or turn on a light."
HINT_BRIGHT = "Too bright behind you? Avoid sitting with a window behind you."
HINT_FAR = "Move a little closer."
HINT_NEAR = "Move back a little."
HINT_OFF = "Move to the middle of the picture."
HINT_OK = "Looks good ✓"


def _face_box(landmarks: np.ndarray):
    xs, ys = landmarks[:, 0], landmarks[:, 1]
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def assess(frame) -> dict:
    out = {"face": False, "size_ok": False, "light_ok": False, "centred": False,
           "hint": HINT_NO_FACE, "size": 0.0, "brightness": 0.0, "offset": 1.0}
    if frame is None:
        return out
    bgr = getattr(frame, "bgr", None)
    lm = getattr(frame, "landmarks", None)
    gray = None
    if bgr is not None:
        b = np.asarray(bgr)
        gray = b.mean(axis=2) if b.ndim == 3 else b.astype(np.float32)
        out["brightness"] = float(gray.mean())
    if lm is None or len(lm) == 0:
        return out
    lm = np.asarray(lm, dtype=np.float32)
    x0, y0, x1, y1 = _face_box(lm)
    size = max(0.0, x1 - x0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    offset = float(min(1.0, max(abs(cx - 0.5), abs(cy - 0.5)) / 0.5))
    if gray is not None:
        h, w = gray.shape[:2]
        ix0, ix1 = int(max(0, x0) * w), int(min(1, x1) * w)
        iy0, iy1 = int(max(0, y0) * h), int(min(1, y1) * h)
        if ix1 > ix0 and iy1 > iy0:
            out["brightness"] = float(gray[iy0:iy1, ix0:ix1].mean())
    out.update(face=True, size=float(size), offset=offset,
               size_ok=SIZE_MIN <= size <= SIZE_MAX,
               light_ok=gray is None or LIGHT_MIN <= out["brightness"] <= LIGHT_MAX,
               centred=offset <= OFFSET_MAX)
    if not out["light_ok"]:
        out["hint"] = HINT_DARK if out["brightness"] < LIGHT_MIN else HINT_BRIGHT
    elif size < SIZE_MIN:
        out["hint"] = HINT_FAR
    elif size > SIZE_MAX:
        out["hint"] = HINT_NEAR
    elif not out["centred"]:
        out["hint"] = HINT_OFF
    else:
        out["hint"] = HINT_OK
    return out


def meter_values(a: dict) -> dict:
    """0..1 'how good' per meter, for drawing bars (1 = ideal)."""
    size = a.get("size", 0.0)
    mid = (SIZE_MIN + SIZE_MAX) / 2
    size_v = 0.0 if not a.get("face") else max(0.0, 1.0 - abs(size - mid) / (mid))
    br = a.get("brightness", 0.0)
    lmid = (LIGHT_MIN + LIGHT_MAX) / 2
    light_v = max(0.0, 1.0 - abs(br - lmid) / lmid)
    centre_v = 0.0 if not a.get("face") else max(0.0, 1.0 - a.get("offset", 1.0))
    return {"size": size_v, "light": light_v, "centre": centre_v}


def bgr_to_jpeg(bgr, max_w: int = 480, mirror: bool = True) -> Optional[bytes]:
    try:
        import cv2
        img = np.asarray(bgr)
        if mirror:
            img = img[:, ::-1]
        h, w = img.shape[:2]
        if w > max_w:
            img = cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return bytes(buf) if ok else None
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- AppKit preview
_PreviewView = None


def _preview_class():
    """Defined lazily so importing this module never needs AppKit (tests, headless)."""
    global _PreviewView
    if _PreviewView is not None:
        return _PreviewView
    import objc
    from AppKit import NSView

    class LippyCameraPreviewView(NSView):
        lippy = None   # the _Preview controller

        def viewDidMoveToWindow(self):
            if self.window() is not None:
                self.start()
            else:
                self.stop()

        def start(self):
            if self.lippy is not None:
                self.lippy.start()

        def stop(self):
            if self.lippy is not None:
                self.lippy.stop()

    _PreviewView = LippyCameraPreviewView
    _ = objc
    return _PreviewView


class _Preview:
    """Python side of the preview view (kept on the view as view.lippy)."""

    def __init__(self, app, view, rect):
        from AppKit import (NSColor, NSFont, NSImageScaleProportionallyUpOrDown, NSImageView,
                            NSMakeRect, NSProgressIndicator, NSTextField, NSTextAlignmentCenter)
        self.app = app
        self.view = view
        self.timer = None
        self.on_assess = None        # optional callback(assessment dict) after each update
        self.last: dict = {}
        w, h = rect.size.width, rect.size.height
        meter_h = 76
        img_h = max(60, h - meter_h)
        self.image = NSImageView.alloc().initWithFrame_(NSMakeRect(0, meter_h, w, img_h))
        self.image.setImageScaling_(NSImageScaleProportionallyUpOrDown)
        self.image.setWantsLayer_(True)
        self.image.layer().setCornerRadius_(10)
        self.image.layer().setMasksToBounds_(True)
        try:
            from Quartz import CGColorCreateGenericGray
            self.image.layer().setBackgroundColor_(CGColorCreateGenericGray(0.08, 0.9))
        except Exception:  # noqa: BLE001
            pass
        view.addSubview_(self.image)

        def label(text, x, y, lw, size=12, weight=0.0, align=None):
            f = NSTextField.labelWithString_(text)
            f.setFrame_(NSMakeRect(x, y, lw, 18))
            f.setFont_(NSFont.systemFontOfSize_weight_(size, weight))
            if align is not None:
                f.setAlignment_(align)
            view.addSubview_(f)
            return f

        self.hint = label("Starting camera…", 0, meter_h - 22, w, 13, 0.3, NSTextAlignmentCenter)
        self.meters = {}
        col = w / 3.0
        for i, (key, name) in enumerate((("size", "Face size"), ("light", "Light"), ("centre", "Centred"))):
            x = i * col + 8
            lab = label(name, x, 26, col - 16, 11)
            lab.setTextColor_(NSColor.secondaryLabelColor())
            bar = NSProgressIndicator.alloc().initWithFrame_(NSMakeRect(x, 8, col - 16, 14))
            bar.setStyle_(0)                 # bar
            bar.setIndeterminate_(False)
            bar.setMinValue_(0.0)
            bar.setMaxValue_(1.0)
            view.addSubview_(bar)
            self.meters[key] = (lab, bar, name)

    def start(self):
        if self.timer is not None:
            return
        from AppKit import NSTimer
        self.timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            1.0 / PREVIEW_FPS, True, lambda t: self.update())
        self.update()

    def stop(self):
        if self.timer is not None:
            self.timer.invalidate()
            self.timer = None

    def update(self):
        try:
            from AppKit import NSImage
            from Foundation import NSData
            cam = getattr(self.app, "camera", None)
            frame = cam.latest() if cam is not None else None
            if frame is None:
                err = getattr(cam, "error", None) if cam is not None else None
                self.hint.setStringValue_("Camera unavailable: check the camera permission."
                                          if err else "Waiting for the camera…")
                return
            jpg = bgr_to_jpeg(frame.bgr)
            if jpg:
                data = NSData.dataWithBytes_length_(jpg, len(jpg))
                self.image.setImage_(NSImage.alloc().initWithData_(data))
            a = assess(frame)
            self.last = a
            self.hint.setStringValue_(a["hint"])
            vals = meter_values(a)
            oks = {"size": a["size_ok"], "light": a["light_ok"], "centre": a["centred"]}
            for key, (lab, bar, name) in self.meters.items():
                bar.setDoubleValue_(vals[key])
                lab.setStringValue_(f"{name}  {'✓' if oks[key] and a['face'] else ''}")
            if self.on_assess is not None:
                self.on_assess(a)
        except Exception as e:  # noqa: BLE001  a preview must never break the window
            try:
                self.hint.setStringValue_(f"Preview error: {type(e).__name__}")
            except Exception:  # noqa: BLE001
                pass


def make_preview_view(app, frame):
    """See module doc. Returns an NSView; view.lippy is the controller (start / stop / last /
    on_assess); view.start() / view.stop() are forwarded for convenience."""
    cls = _preview_class()
    view = cls.alloc().initWithFrame_(frame)
    view.lippy = _Preview(app, view, frame)
    return view
