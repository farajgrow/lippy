"""Synthetic end-to-end checks for the lip-reading stack (no webcam needed).

Slow-ish (~30 s: loads the 1 GB model once). Run: .venv/bin/python -m pytest tests/test_vsr.py
Set SKIP_VSR_TESTS=1 to skip.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

from lippy import config
from lippy.types import Frame, Hypothesis

pytestmark = pytest.mark.skipif(
    os.environ.get("SKIP_VSR_TESTS") == "1" or not config.VSR_CKPT.exists(),
    reason="VSR tests disabled or weights missing",
)


@pytest.fixture(scope="module")
def reader():
    from lippy.vsr import LipReader

    return LipReader(device="cpu", beam_size=10)


def _face_bgr() -> np.ndarray:
    import skimage.data

    return cv2.cvtColor(skimage.data.astronaut(), cv2.COLOR_RGB2BGR)


def _check_hyps(hyps, nbest):
    assert isinstance(hyps, list)
    assert len(hyps) <= nbest
    for h in hyps:
        assert isinstance(h, Hypothesis)
        assert isinstance(h.text, str) and h.text == h.text.lower() and h.text.strip()
        assert isinstance(h.score, float)
    scores = [h.score for h in hyps]
    assert scores == sorted(scores, reverse=True)
    assert len({h.text for h in hyps}) == len(hyps)


def test_random_mouths_returns_nbest(reader):
    mouths = np.random.default_rng(0).integers(0, 255, size=(50, 96, 96), dtype=np.uint8)  # 2 s
    hyps = reader.transcribe_mouths(mouths, nbest=5)
    _check_hyps(hyps, 5)
    assert hyps, "beam search returned nothing"
    assert reader.last_timing["beam_s"] > 0


def test_frames_with_precomputed_mouth(reader):
    blank = np.zeros((480, 640, 3), np.uint8)
    frames = [Frame(t=i / 25, bgr=blank, landmarks=None, mouth=np.full((96, 96), 128, np.uint8)) for i in range(50)]
    _check_hyps(reader.transcribe_frames(frames, nbest=3), 3)


def test_too_short_and_no_face(reader):
    assert reader.transcribe_frames([]) == []
    blank = np.zeros((240, 320, 3), np.uint8)
    assert reader.transcribe_frames([Frame(t=0, bgr=blank, landmarks=None) for _ in range(10)]) == []


def test_live_and_offline_crops_match():
    from lippy.capture import FaceTracker, MouthCropper, crop_sequence

    bgr = _face_bgr()
    lm = FaceTracker()(bgr)
    assert lm is not None and lm.shape == (468, 3)
    cropper = MouthCropper()
    live = np.stack([cropper(bgr, lm) for _ in range(12)])
    offline = crop_sequence([bgr] * 12, [lm] * 12)
    assert offline.shape == (12, 96, 96) and offline.dtype == np.uint8
    assert np.array_equal(live, offline)


def test_transcribe_file_synthetic_video(reader, tmp_path):
    bgr = _face_bgr()
    path = tmp_path / "still_face.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (bgr.shape[1], bgr.shape[0]))
    for _ in range(50):
        w.write(bgr)
    w.release()
    hyps = reader.transcribe_file(path, nbest=4)
    _check_hyps(hyps, 4)
    assert reader.last_timing["frames"] == 50
