"""lippy/camera_check.py: face size / light / centring assessment (pure numpy)."""
import numpy as np

from lippy import camera_check as cc
from lippy.types import Frame


def face(x0, x1, y0=0.3, y1=0.7, n=468):
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    return np.stack([xs, ys, np.zeros(n)], axis=1).astype(np.float32)


def frame(level=128, lm=None):
    return Frame(t=0.0, bgr=np.full((480, 640, 3), level, np.uint8), landmarks=lm)


def test_no_face():
    a = cc.assess(frame(lm=None))
    assert a["face"] is False and a["hint"] == cc.HINT_NO_FACE
    assert cc.assess(None)["face"] is False


def test_good_face():
    a = cc.assess(frame(lm=face(0.3, 0.7)))
    assert a["face"] and a["size_ok"] and a["light_ok"] and a["centred"]
    assert a["hint"] == cc.HINT_OK


def test_too_far_and_too_near():
    assert cc.assess(frame(lm=face(0.45, 0.55)))["hint"] == cc.HINT_FAR
    assert cc.assess(frame(lm=face(0.05, 0.95, 0.05, 0.95)))["hint"] == cc.HINT_NEAR


def test_dark_and_bright():
    assert cc.assess(frame(level=20, lm=face(0.3, 0.7)))["hint"] == cc.HINT_DARK
    assert cc.assess(frame(level=250, lm=face(0.3, 0.7)))["hint"] == cc.HINT_BRIGHT


def test_off_centre():
    a = cc.assess(frame(lm=face(0.7, 0.98)))
    assert a["size_ok"] and not a["centred"] and a["hint"] == cc.HINT_OFF


def test_meter_values_in_range():
    for lm in (None, face(0.3, 0.7), face(0.45, 0.55)):
        v = cc.meter_values(cc.assess(frame(lm=lm)))
        assert all(0.0 <= x <= 1.0 for x in v.values())


def test_jpeg_preview_is_mirrored_and_small():
    img = np.zeros((480, 640, 3), np.uint8)
    img[:, :10] = 255
    jpg = cc.bgr_to_jpeg(img, max_w=320)
    import cv2
    out = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert out.shape[1] == 320
    assert out[:, -3:].mean() > 200 and out[:, :3].mean() < 50
