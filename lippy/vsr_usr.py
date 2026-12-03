"""USR 2.0 visual speech recognition backend -> ranked n-best Hypotheses.

Optional second lip-reading backend (settings "vsr_backend" = "usr2"), with the same public
interface as `lippy.vsr.LipReader`: transcribe_mouths / transcribe_frames / transcribe_file,
set_beam_size, last_timing. Fetch code + weights with tools/get_usr.sh.

USR 2.0 (Haliassos, Mira, Petridis, ICLR 2026, https://github.com/ahaliassos/usr2, MIT code) is one
unified audio / visual / audio-visual transformer; we only use the visual path (modality "v").
The released weights were trained on LRS2 / LRS3 / VoxCeleb2 / AVSpeech: non-commercial only.

Preprocessing, upstream (demo.py + preprocessing/) vs Lippy:
  * Landmarks: upstream runs MediaPipe *FaceLandmarker* (tasks API, image mode) mapped to the 68-point
    dlib layout, then the same Auto-AVSR VideoProcess (interpolate, +-6 frame centred smoothing,
    similarity warp onto 20words_mean_face.npy over points 28,33,36,39,42,45,48,54, 96x96 patch at
    the mean of points 48:68). Lippy's capture.py does the same with FaceMesh tracking mode, a
    causal 7-frame window and a slightly different FaceMesh->68 table for the lower outer lip
    (55-59) and one brow point. The warp's stable points are identical, so the crops differ by
    a pixel or so of mouth centre. `upstream_crop()` reproduces upstream exactly for A/B checks.
  * Grayscale: upstream crops RGB and converts the float crop with torchvision Grayscale; Lippy
    converts the frame with cv2 first (same weights, uint8 rounding only).
  * Model transform: /255, CenterCrop(88), Normalize(0.421, 0.165): identical to Auto-AVSR.
  * Tokens: SentencePiece unigram1000 (upstream units file); "▁" marks word starts.

Isolation: USR 2.0 vendors its own `espnet` package, which clashes with Auto-AVSR's `espnet` (both
are top-level). `_import_usr2()` imports USR's modules with Auto-AVSR's temporarily removed from
sys.modules, then puts everything back, so both backends can live in one process (the classes keep
their own module globals; USR's espnet has no lazy imports at call time).

CLI: python -m lippy.vsr_usr recordings/clip_01.mp4 [--size large] [--device mps] [--beam 15]
"""
from __future__ import annotations

import argparse
import re
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import torch

from lippy import config
from lippy.types import Frame, Hypothesis

USR2_DIR = config.ROOT / "third_party" / "usr2"
USR2_MODELS_DIR = config.MODELS_DIR / "usr2"
USR2_USER_MODELS_DIR = config.USER_MODELS_DIR / "usr2"

# backbone hyper-parameters (conf/model/backbone/resnet_transformer_*.yaml at the pinned commit)
BACKBONES: dict[str, dict] = {
    "base": dict(adim=512, aheads=8, eunits=2048, elayers=12, dlayers=6),
    "baseplus": dict(adim=768, aheads=12, eunits=3072, elayers=12, dlayers=6),
    "large": dict(adim=1024, aheads=16, eunits=4096, elayers=24, dlayers=9),
    "huge": dict(adim=1280, aheads=16, eunits=5120, elayers=32, dlayers=9),
}
USR2_ODIM = 1049
USR2_CTC_WEIGHT = 0.1          # upstream conf/decode/default.yaml
USR2_MAXLENRATIO = 0.0         # end-detect like Auto-AVSR; upstream 1.0 gives the same text, 4x slower
USR2_DEFAULT_SIZE = "huge"          # Large lost to Auto-AVSR on our clips; see compare_backends
VSR_MIN_FRAMES = 3
MEAN, STD = 0.421, 0.165
_KEEP = re.compile(r"[^a-z0-9' ]+")
_import_lock = threading.Lock()
_usr2_mods: types.SimpleNamespace | None = None


def checkpoint_path(size: str = USR2_DEFAULT_SIZE) -> Path:
    """User data dir copy if present, else the repo's models/usr2/ (tools/get_usr.sh)."""
    name = f"usr2_{size}_hr.pth"
    user = USR2_USER_MODELS_DIR / name
    return user if user.exists() else USR2_MODELS_DIR / name


def available(size: str = USR2_DEFAULT_SIZE) -> bool:
    return (USR2_DIR / "espnet").is_dir() and checkpoint_path(size).exists()


def _import_usr2() -> types.SimpleNamespace:
    """Import USR 2.0's vendored espnet without clobbering Auto-AVSR's (see module docstring)."""
    global _usr2_mods
    with _import_lock:
        if _usr2_mods is not None:
            return _usr2_mods
        if not (USR2_DIR / "espnet").is_dir():
            raise FileNotFoundError(f"USR 2.0 code not found at {USR2_DIR}: run tools/get_usr.sh")
        clash = ("espnet",)
        saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in clash}
        for k in saved:
            del sys.modules[k]
        sys.path.insert(0, str(USR2_DIR))
        try:
            from espnet.nets.batch_beam_search import BatchBeamSearch
            from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
            from espnet.nets.scorers.length_bonus import LengthBonus
        finally:
            sys.path.remove(str(USR2_DIR))
            for k in [k for k in sys.modules if k.split(".")[0] in clash]:
                del sys.modules[k]
            sys.modules.update(saved)
        units = (USR2_DIR / "utils" / "labels" / "unigram1000_units.txt").read_text().splitlines()
        token_list = ["<blank>"] + [u.split()[0] for u in units if u.strip()] + ["<eos>"]
        _usr2_mods = types.SimpleNamespace(E2E=E2E, BatchBeamSearch=BatchBeamSearch,
                                           LengthBonus=LengthBonus, token_list=token_list)
        return _usr2_mods


def _load_state(ckpt: Path) -> dict:
    # mmap: the released files also hold the EMA teacher ("model.target_backbone.*") and the
    # pseudo-label heads, ~2x the weights we need; mmap keeps those pages off RAM.
    try:
        state = torch.load(str(ckpt), map_location="cpu", mmap=True, weights_only=True)
    except Exception:  # noqa: BLE001  (older pickles that need full unpickling)
        state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    if any(k.startswith("model.backbone.") for k in state):
        state = {k.replace("model.backbone.", "", 1): v for k, v in state.items()
                 if k.startswith("model.backbone.")}
    return state


def preprocess(mouths: np.ndarray) -> torch.Tensor:
    """(T,96,96) gray crops (uint8 or float 0..255) -> (T,88,88) normalised float tensor."""
    x = torch.from_numpy(np.ascontiguousarray(mouths)).float() / 255.0
    h, w = x.shape[-2:]
    top, left = int(round((h - 88) / 2.0)), int(round((w - 88) / 2.0))  # torchvision CenterCrop
    x = x[..., top:top + 88, left:left + 88]
    return (x - MEAN) / STD


class UsrReader:
    """USR 2.0 lip reader. Encoder on `device` (MPS), beam search on CPU (like vsr.LipReader)."""

    backend = "usr2"

    def __init__(self, ckpt: str | Path | None = None, size: str = USR2_DEFAULT_SIZE,
                 device: str = config.VSR_DEVICE, beam_size: int = config.VSR_BEAM_SIZE,
                 ctc_weight: float = USR2_CTC_WEIGHT, maxlenratio: float = USR2_MAXLENRATIO):
        if size not in BACKBONES:
            raise ValueError(f"unknown USR 2.0 size {size!r} ({', '.join(BACKBONES)})")
        if device == "mps" and not torch.backends.mps.is_available():
            print("[vsr_usr] MPS not available, using cpu", file=sys.stderr)
            device = "cpu"
        ckpt = Path(ckpt) if ckpt else checkpoint_path(size)
        if not ckpt.exists():
            raise FileNotFoundError(f"USR 2.0 checkpoint not found at {ckpt}: run tools/get_usr.sh {size}")
        m = _import_usr2()
        self.size, self.ckpt = size, ckpt
        self.device = torch.device(device)
        self.beam_size = beam_size
        self.ctc_weight = ctc_weight
        self.maxlenratio = maxlenratio
        self.token_list = m.token_list
        self._m = m
        bb = BACKBONES[size]
        model = m.E2E(USR2_ODIM, idim=512, adim=bb["adim"], aheads=bb["aheads"], eunits=bb["eunits"],
                      elayers=bb["elayers"], ddim=bb["adim"], dheads=bb["aheads"], dunits=bb["eunits"],
                      dlayers=bb["dlayers"], gamma_init=0.1)
        model.load_state_dict(_load_state(ckpt))
        self.model = model.eval()
        self.model.encoder.to(self.device)
        self._decoder = self._make_decoder(beam_size)
        self._tracker = None
        self.last_timing: dict[str, float] = {}

    def _make_decoder(self, beam_size: int):
        m = self._m
        scorers = self.model.scorers()
        scorers["length_bonus"] = m.LengthBonus(len(self.token_list))
        weights = dict(decoder=1.0 - self.ctc_weight, ctc=self.ctc_weight, length_bonus=0.0)
        return m.BatchBeamSearch(
            beam_size=beam_size, vocab_size=len(self.token_list), weights=weights, scorers=scorers,
            sos=len(self.token_list) - 1, eos=len(self.token_list) - 1, token_list=self.token_list,
            pre_beam_score_key=None if self.ctc_weight == 1.0 else "decoder",
        ).eval()

    def set_beam_size(self, beam_size: int) -> None:
        if beam_size != self.beam_size:
            self.beam_size = beam_size
            self._decoder = self._make_decoder(beam_size)

    # --- public API (same as vsr.LipReader) ---------------------------------------
    @torch.inference_mode()
    def transcribe_mouths(self, mouths: np.ndarray, nbest: int = config.VSR_NBEST) -> list[Hypothesis]:
        """(T,96,96) grayscale mouth crops -> n-best hypotheses."""
        self.last_timing = {}
        if mouths is None or len(mouths) < VSR_MIN_FRAMES:
            return []
        t0 = time.perf_counter()
        x = preprocess(mouths).unsqueeze(0).to(self.device)        # 1,T,88,88
        enc = self.model.encoder(xs_v=x)
        if isinstance(enc, tuple):
            enc = enc[0]
        enc = enc.squeeze(0).float().to("cpu")
        t1 = time.perf_counter()
        raw = self._decoder(enc, modality="v", maxlenratio=self.maxlenratio, minlenratio=0.0)
        t2 = time.perf_counter()
        self.last_timing.update(encode_s=t1 - t0, beam_s=t2 - t1, frames=float(len(mouths)))
        return self._to_hyps(raw, nbest)

    def _to_hyps(self, raw, nbest: int) -> list[Hypothesis]:
        out: list[Hypothesis] = []
        seen: set[str] = set()
        for h in raw:
            ids = [int(t) for t in h.yseq[1:]]
            text = "".join(self.token_list[i] for i in ids if 0 < i < len(self.token_list) - 1)
            text = text.replace("▁", " ").replace("<space>", " ")
            text = " ".join(_KEEP.sub(" ", text.lower()).split())
            if not text or text in seen:
                continue
            seen.add(text)
            out.append(Hypothesis(text=text, score=float(h.score)))
            if len(out) >= nbest:
                break
        return out

    def transcribe_frames(self, frames: list[Frame], nbest: int = config.VSR_NBEST) -> list[Hypothesis]:
        from lippy.vsr import mouths_from_frames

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
        from lippy.vsr import read_video

        t0 = time.perf_counter()
        bgr_frames = read_video(path)
        tracker = self._face_tracker(fresh=True)
        frames = [Frame(t=i / config.FPS, bgr=b, landmarks=tracker(b)) for i, b in enumerate(bgr_frames)]
        track_s = time.perf_counter() - t0
        hyps = self.transcribe_frames(frames, nbest)
        self.last_timing["track_s"] = track_s
        return hyps

    def _face_tracker(self, fresh: bool = False):
        from lippy.capture import FaceTracker

        if fresh or self._tracker is None:
            if self._tracker is not None:
                self._tracker.close()
            self._tracker = FaceTracker()
        return self._tracker


# --- exact upstream preprocessing (for A/B checks in tools/compare_backends.py) -----------
def upstream_crop(bgr_frames: list[np.ndarray]) -> np.ndarray | None:
    """USR 2.0 demo.py preprocessing: FaceLandmarker (image mode) -> VideoProcess(convert_gray=False)
    on RGB -> float grayscale crops (T,96,96) in 0..255 (no uint8 rounding, like torchvision)."""
    import cv2
    import importlib.util

    def _load(name: str, rel: str):
        spec = importlib.util.spec_from_file_location(name, USR2_DIR / rel)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    ld_mod = _load("usr2_landmarks_detector", "preprocessing/landmarks_detector.py")
    vp_mod = _load("usr2_video_preprocess", "preprocessing/video_preprocess.py")
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in bgr_frames]
    det = ld_mod.LandmarksDetector(detector="mediapipe")
    try:
        lms = det(rgb)
    finally:
        det.close()
    # VideoProcess loads 20words_mean_face.npy relative to its own file: fine via spec path.
    crops = vp_mod.VideoProcess(convert_gray=False)(rgb, lms)
    if crops is None:
        return None
    crops = crops.astype(np.float32)
    return crops[..., 0] * 0.2989 + crops[..., 1] * 0.587 + crops[..., 2] * 0.114


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Lip-read a video with USR 2.0")
    ap.add_argument("video")
    ap.add_argument("--size", default=USR2_DEFAULT_SIZE, choices=list(BACKBONES))
    ap.add_argument("--device", default=config.VSR_DEVICE, choices=["cpu", "mps"])
    ap.add_argument("--beam", type=int, default=config.VSR_BEAM_SIZE)
    ap.add_argument("--nbest", type=int, default=config.VSR_NBEST)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    reader = UsrReader(size=args.size, device=args.device, beam_size=args.beam)
    print(f"model loaded in {time.perf_counter() - t0:.1f}s on {reader.device}")
    t0 = time.perf_counter()
    hyps = reader.transcribe_file(args.video, nbest=args.nbest)
    print(f"decode {time.perf_counter() - t0:.2f}s  {reader.last_timing}")
    for i, h in enumerate(hyps, 1):
        print(f"{i:2d}. {h.score:8.2f}  {h.text}")


if __name__ == "__main__":
    main()
