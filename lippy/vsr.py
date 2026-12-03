"""Auto-AVSR visual speech recognition -> ranked n-best Hypotheses.

Reuses Auto-AVSR's code (third_party/auto_avsr, untouched):
  * espnet E2E conformer model + `get_beam_search_decoder` from lightning.py
  * `TextTransform` (sentencepiece unigram5000; absolute paths, no chdir needed)
  * `VideoTransform("test")`: /255, CenterCrop(88), Grayscale (no-op on 1 channel),
    Normalize(0.421, 0.165)
The mouth crop itself lives in lippy/capture.py (shared with the live camera).

Difference vs upstream ModelModule.forward(): we return the top `nbest` hypotheses
(deduplicated by text, best first) instead of only the 1-best.

CLI: python -m lippy.vsr recordings/clip_01.mp4 [--device mps] [--beam 15]
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from lippy import config
from lippy.types import Frame, Hypothesis

if str(config.AUTO_AVSR_DIR) not in sys.path:
    sys.path.append(str(config.AUTO_AVSR_DIR))

from datamodule.transforms import TextTransform, VideoTransform  # noqa: E402  (Auto-AVSR)
from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E  # noqa: E402

from lippy import fast_decode  # noqa: E402  (imports Auto-AVSR's espnet: after the sys.path line)

# --- Constants owned by this module -----------------------------------------
VSR_CTC_WEIGHT = 0.1          # upstream default for decoding
VSR_MIN_FRAMES = 3            # shorter clips return []
_KEEP = re.compile(r"[^a-z0-9' ]+")


def _load_upstream_lightning():
    """Load auto_avsr/lightning.py under a private name (avoids clashing with the `lightning` pip pkg)."""
    name = "auto_avsr_lightning"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, config.AUTO_AVSR_DIR / "lightning.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class LipReader:
    backend = "auto_avsr"

    def __init__(self, ckpt=config.VSR_CKPT, device=config.VSR_DEVICE, beam_size=config.VSR_BEAM_SIZE):
        if device == "mps" and not torch.backends.mps.is_available():
            print("[vsr] MPS not available, using cpu", file=sys.stderr)
            device = "cpu"
        self.device = torch.device(device)
        self.ckpt = Path(ckpt)
        self.beam_size = beam_size
        self.text_transform = TextTransform()
        self.token_list = self.text_transform.token_list
        self.video_transform = VideoTransform(subset="test")

        model = E2E(len(self.token_list), "video", ctc_weight=VSR_CTC_WEIGHT)
        state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        # Encoder side runs on `device`. The beam search (decoder + CTC prefix scorer) always runs
        # on CPU: measured on an M3 it is ~6x slower on MPS (hundreds of tiny kernels and a sync
        # per step), while the encoder is ~7x faster on MPS than on CPU.
        # lippy/fast_decode.py: same output, ~3-4x faster beam search (see its docstring).
        self.model = model.eval()
        fast_decode.install_decoder(self.model.decoder)
        fast_decode.column_major_linears(self.model.decoder)
        for part in (self.model.frontend, self.model.proj_encoder, self.model.encoder):
            part.to(self.device)

        self._get_decoder = _load_upstream_lightning().get_beam_search_decoder
        self._decoder = self._make_decoder(beam_size)
        self._tracker = None  # lazily-created FaceTracker for transcribe_file / frames without landmarks
        self.adapter_meta: dict | None = None  # set by lippy.adapter.apply_saved / attach
        self.last_timing: dict[str, float] = {}

    def _make_decoder(self, beam_size: int):
        dec = self._get_decoder(self.model, self.token_list, ctc_weight=VSR_CTC_WEIGHT, beam_size=beam_size)
        return fast_decode.fast_beam_search(dec).eval()  # CPU, see __init__

    # --- public API ------------------------------------------------------------
    def transcribe_frames(self, frames: list[Frame], nbest: int = config.VSR_NBEST) -> list[Hypothesis]:
        t0 = time.perf_counter()
        mouths = mouths_from_frames(frames, self._face_tracker)
        crop_s = time.perf_counter() - t0
        if mouths is None:
            self.last_timing = {"crop_s": crop_s}
            return []
        hyps = self.transcribe_mouths(mouths, nbest)
        self.last_timing["crop_s"] = crop_s
        return hyps

    def transcribe_file(self, path: str | Path, nbest: int = config.VSR_NBEST) -> list[Hypothesis]:
        t0 = time.perf_counter()
        bgr_frames = read_video(path)
        tracker = self._face_tracker(fresh=True)
        frames = [Frame(t=i / config.FPS, bgr=b, landmarks=tracker(b)) for i, b in enumerate(bgr_frames)]
        track_s = time.perf_counter() - t0
        hyps = self.transcribe_frames(frames, nbest)
        self.last_timing["track_s"] = track_s
        return hyps

    @torch.inference_mode()
    def transcribe_mouths(self, mouths: np.ndarray, nbest: int = config.VSR_NBEST) -> list[Hypothesis]:
        """(T,96,96) uint8 grayscale mouth crops -> n-best hypotheses."""
        self.last_timing = {}
        if mouths is None or len(mouths) < VSR_MIN_FRAMES:
            return []
        t0 = time.perf_counter()
        x = torch.from_numpy(np.ascontiguousarray(mouths)).float().unsqueeze(1)  # T,1,96,96
        enc = self.encode(x).squeeze(0).to("cpu")
        t1 = time.perf_counter()
        raw = self._decoder(enc)
        t2 = time.perf_counter()
        self.last_timing.update(encode_s=t1 - t0, beam_s=t2 - t1, frames=float(len(mouths)))

        out: list[Hypothesis] = []
        seen: set[str] = set()
        for h in raw:  # already sorted best first
            ids = torch.tensor([int(t) for t in h.yseq[1:]])
            text = self.text_transform.post_process(ids).replace("<eos>", "")
            text = " ".join(_KEEP.sub(" ", text.lower()).split())
            if not text or text in seen:
                continue
            seen.add(text)
            out.append(Hypothesis(text=text, score=float(h.score)))
            if len(out) >= nbest:
                break
        return out

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(T,1,96,96) float 0..255 crops -> (1,T,768) encoder output on self.device."""
        x = self.video_transform(x).to(self.device)                              # T,1,88,88
        feats = self.model.frontend(x.unsqueeze(0))
        feats = self.model.proj_encoder(feats)
        enc, _ = self.model.encoder(feats, None)
        return enc

    def set_beam_size(self, beam_size: int) -> None:
        if beam_size != self.beam_size:
            self.beam_size = beam_size
            self._decoder = self._make_decoder(beam_size)

    def _face_tracker(self, fresh: bool = False):
        from lippy.capture import FaceTracker

        if fresh or self._tracker is None:
            if self._tracker is not None:
                self._tracker.close()
            self._tracker = FaceTracker()
        return self._tracker


def mouths_from_frames(frames: list[Frame], tracker_factory) -> np.ndarray | None:
    """Frames -> (T,96,96) uint8 mouth crops: the live crops if every frame has one, else re-crop
    the whole clip (with landmark interpolation; tracking first if no frame has landmarks)."""
    if not frames:
        return None
    if all(f.mouth is not None for f in frames):
        return np.stack([f.mouth for f in frames])
    from lippy.capture import crop_sequence

    landmarks = [f.landmarks for f in frames]
    if all(lm is None for lm in landmarks):  # e.g. frames built without tracking
        tracker = tracker_factory()
        landmarks = [tracker(f.bgr) for f in frames]
    return crop_sequence([f.bgr for f in frames], landmarks)


# --- backend factory -----------------------------------------------------------------
BACKENDS = ("auto_avsr", "usr2")


def make_reader(ckpt=None, device: str = config.VSR_DEVICE, beam_size: int = config.VSR_BEAM_SIZE,
                backend: str | None = None, log=None):
    """The app's lip reader. backend None = settings "vsr_backend" ("auto_avsr" | "usr2").

    "usr2" falls back to Auto-AVSR (with a log line) if its code / weights are missing or fail to
    load. For Auto-AVSR the personal adapter (lippy/adapter.py) is applied when settings
    "adapter_enabled" is on and a trained adapter exists. `reader.backend` says what loaded.
    """
    from lippy import settings

    log = log or (lambda msg: print(f"[vsr] {msg}", file=sys.stderr))
    backend = backend or settings.get("vsr_backend") or "auto_avsr"
    if backend not in BACKENDS:
        log(f"unknown vsr_backend {backend!r}; using auto_avsr")
        backend = "auto_avsr"
    if backend == "usr2":
        from lippy import vsr_usr

        size = settings.get("usr2_size") or vsr_usr.USR2_DEFAULT_SIZE
        if vsr_usr.available(size):
            try:
                return vsr_usr.UsrReader(size=size, device=device, beam_size=beam_size)
            except Exception as e:  # noqa: BLE001
                log(f"USR 2.0 ({size}) failed to load ({e!r}); using auto_avsr")
        else:
            log(f"USR 2.0 ({size}) not installed (tools/get_usr.sh); using auto_avsr")
    reader = LipReader(ckpt=ckpt or config.VSR_CKPT, device=device, beam_size=beam_size)
    if settings.get("adapter_enabled"):
        from lippy import adapter

        try:
            meta = adapter.apply_saved(reader)
            if meta:
                log(f"personal adapter on ({meta.get('created', '?')}, "
                    f"held-out WER {meta.get('base_wer', 0):.2f} -> {meta.get('adapted_wer', 0):.2f})")
        except Exception as e:  # noqa: BLE001  (a bad adapter must never stop lip reading)
            log(f"personal adapter failed to load ({e!r}); using the base model")
    return reader


def read_video(path: str | Path, target_fps: float = config.FPS) -> list[np.ndarray]:
    """Read all frames (BGR) with OpenCV, resampling to target_fps by nearest frame if needed."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if frames and abs(fps - target_fps) > 0.5:
        n_out = max(1, int(round(len(frames) * target_fps / fps)))
        idx = np.minimum((np.arange(n_out) * fps / target_fps).round().astype(int), len(frames) - 1)
        frames = [frames[i] for i in idx]
    return frames


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Lip-read a video with Auto-AVSR")
    ap.add_argument("video")
    ap.add_argument("--device", default=config.VSR_DEVICE, choices=["cpu", "mps"])
    ap.add_argument("--beam", type=int, default=config.VSR_BEAM_SIZE)
    ap.add_argument("--nbest", type=int, default=config.VSR_NBEST)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    reader = LipReader(device=args.device, beam_size=args.beam)
    print(f"model loaded in {time.perf_counter() - t0:.1f}s on {reader.device}")
    t0 = time.perf_counter()
    hyps = reader.transcribe_file(args.video, nbest=args.nbest)
    total = time.perf_counter() - t0
    if not hyps:
        print("(no hypotheses: no face found or clip too short)")
    for i, h in enumerate(hyps, 1):
        print(f"{i:2d}. {h.score:8.2f}  {h.text}")
    tm = reader.last_timing
    print(
        f"decode time {total:.2f}s total "
        f"(track {tm.get('track_s', 0):.2f}s, crop {tm.get('crop_s', 0):.2f}s, "
        f"encode {tm.get('encode_s', 0):.2f}s, beam {tm.get('beam_s', 0):.2f}s, "
        f"{int(tm.get('frames', 0))} frames, beam={args.beam})"
    )


if __name__ == "__main__":
    main()
