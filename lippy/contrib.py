"""Contributed test clips: consent, sentence plan, quality check, storage and export (no UI).

Used by the "Help improve Lippy" recorder window (lippy/recorder.py), tools/record_clip.py
--crops-only, tools/export_clips.py, tools/import_clips.py and tools/eval.py --dataset.

On-disk layout (a "speaker dir"; an imported dataset is a directory of these):

    <USER_DATA_DIR>/contrib/<speaker_id>/
        consent.json                       the consent record (version, time, choices)
        plan.json                          which sentences / conditions this speaker records (local only)
        clips/<sentence_id>__<condition>.npz    mouths: uint8 (T, 96, 96), fps, face_mask: bool (T,)
        clips/<sentence_id>__<condition>.json   the label (LABEL_FIELDS)

Only 96x96 grayscale mouth crops are ever written: save_clip() refuses anything else, so a
full camera frame cannot end up on disk or in an export by mistake. No audio, no name.
The speaker id is random (new_speaker_id) and is not derived from anything about the person.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import secrets
import shutil
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from lippy import config

# Bump when the consent text changes in a way that matters. An older record no longer counts:
# the recorder asks again before recording more. Must match the version in docs/CONSENT.md.
CONSENT_VERSION = "2026-11-draft-1"
LABEL_SCHEMA = 1
CONDITIONS = ("loud", "silent_exag", "silent_natural")
CONDITION_TITLES = {
    "loud": "Say it out loud",
    "silent_exag": "Silent: exaggerate the mouth shapes",
    "silent_natural": "Silent: mouth it naturally",
}
SENTENCES_FILE = config.DATA_DIR / "prompts" / "sentences.yaml"
DEFAULT_SENTENCES = 20             # x 3 conditions = 60 clips, about 10 minutes
MOUTH_SIZE = 96
MAX_CLIP_S = 12.0                  # the recorder stops on its own after this
MIN_CLIP_FRAMES = 13               # ~0.5 s at 25 fps: shorter is a slip of the key
# Quality check. face_ratio = share of frames with a face (and so a mouth crop).
MIN_FACE_RATIO = 0.90
# Lip motion = mean absolute change between consecutive frames inside the mouth box, in grey
# levels (0-255). Measured on 36 dev recordings (one speaker, tools/record_clip.py): whole sentences
# 3.0-6.2 (median ~4.5, silent natural lowest); still lead-in / trailing stretches ~1.0. A soft
# check: the user can always "Keep anyway".
MIN_MOTION = 1.8
# Mouth box inside the 96x96 crop (the crop is centred on the mouth; see capture.py).
_MOUTH_ROWS = slice(24, 72)
_MOUTH_COLS = slice(16, 80)

LABEL_FIELDS = ("schema", "speaker_id", "sentence_id", "text", "condition", "frames", "fps",
                "face_ratio", "motion", "created", "consent_version")
SPEAKER_RE = re.compile(r"^spk-[0-9a-f]{8}$")
CLIP_STEM_RE = re.compile(r"^[a-z0-9_]+__(loud|silent_exag|silent_natural)$")
# The only files an export may contain (relative to the zip root).
EXPORT_NAME_RE = re.compile(r"^(spk-[0-9a-f]{8})/(consent\.json|clips/[a-z0-9_]+__(?:loud|silent_exag|silent_natural)\.(?:npz|json))$")


# --------------------------------------------------------------------- sentences
@dataclass(frozen=True)
class Sentence:
    id: str
    text: str
    group: str = "engineer"
    core: bool = False
    retired: bool = False


def load_sentences(path: Optional[Path] = None, include_retired: bool = False) -> list[Sentence]:
    import yaml
    p = Path(path or SENTENCES_FILE)
    raw = yaml.safe_load(p.read_text()) or {}
    out, seen = [], set()
    for d in raw.get("sentences") or []:
        s = Sentence(id=str(d["id"]), text=normalize_text(str(d["text"])), group=str(d.get("group", "engineer")),
                     core=bool(d.get("core", False)), retired=bool(d.get("retired", False)))
        if not re.fullmatch(r"[a-z0-9_]+", s.id):
            raise ValueError(f"{p}: bad sentence id {s.id!r} (lower case, digits, _ only)")
        if s.id in seen:
            raise ValueError(f"{p}: duplicate sentence id {s.id!r}")
        seen.add(s.id)
        if include_retired or not s.retired:
            out.append(s)
    return out


def normalize_text(s: str) -> str:
    """Lower-case words, no punctuation (the style of Hypothesis.text and recordings' "truth")."""
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", s.lower()).split())


# ---------------------------------------------------------------------- speakers
def contrib_root() -> Path:
    return Path(config.USER_DATA_DIR) / "contrib"


def new_speaker_id() -> str:
    return "spk-" + secrets.token_hex(4)


def speaker_dir(speaker_id: str, root: Optional[Path] = None) -> Path:
    if not SPEAKER_RE.match(speaker_id):
        raise ValueError(f"bad speaker id {speaker_id!r}")
    return Path(root or contrib_root()) / speaker_id


def enabled() -> bool:
    """Is "Help improve Lippy" (recording clips to send to the maintainer) offered? Off by default:
    its consent (docs/CONSENT.md) is still a draft. On with settings "contrib_enabled" or
    LIPPY_CONTRIB=1. The personal tune-up records locally either way (ensure_local_speaker)."""
    if os.environ.get("LIPPY_CONTRIB", "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    try:
        from lippy import settings
        return bool(settings.get("contrib_enabled"))
    except Exception:  # noqa: BLE001
        return False


LOCAL_ONLY_FILE = "local_only.json"
LOCAL_ONLY_VERSION = "local-only"    # label consent_version of tune-up clips: never exported


def ensure_local_speaker(root: Optional[Path] = None) -> str:
    """A speaker dir for clips that never leave this Mac (the personal tune-up), without the
    contributor consent: marked with local_only.json. Reuses this Mac's speaker id if there is one."""
    from lippy import settings
    spk = current_speaker_id() if root is None else ""
    if not spk and root is not None:
        existing = sorted(p.name for p in Path(root).glob("spk-*") if SPEAKER_RE.match(p.name))
        spk = existing[0] if existing else ""
    spk = spk or new_speaker_id()
    d = speaker_dir(spk, root)
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not (d / "consent.json").exists() and not (d / LOCAL_ONLY_FILE).exists():
        write_json(d / LOCAL_ONLY_FILE, {"local_only": True, "purpose": "personal tune-up",
                                         "created": _iso(time.time())})
    if root is None:
        settings.set("contrib_speaker_id", spk)
    return spk


def is_local_speaker(speaker_id: str, root: Optional[Path] = None) -> bool:
    return bool(speaker_id) and (speaker_dir(speaker_id, root) / LOCAL_ONLY_FILE).exists()


def current_speaker_id() -> str:
    """This Mac's speaker id ("" before the user has consented)."""
    from lippy import settings
    spk = str(settings.get("contrib_speaker_id") or "")
    return spk if SPEAKER_RE.match(spk) else ""


# ----------------------------------------------------------------------- consent
@dataclass
class ConsentChoices:
    adult: bool = False          # required: 18 or older, not an Illinois resident
    test_set: bool = False       # required: record clips here and use them to measure accuracy
    training: bool = False       # optional: use them to train / improve Lippy's models
    commercial: bool = False     # optional: ...including models in a future paid version

    def required_ok(self) -> bool:
        return self.adult and self.test_set

    def normalised(self) -> "ConsentChoices":
        """commercial only makes sense on top of training."""
        return ConsentChoices(self.adult, self.test_set, self.training, self.commercial and self.training)


CONSENT_TEXT = f"""\
Help improve Lippy — consent (version {CONSENT_VERSION})

Taking part is voluntary. It is not part of your job, nobody will know if you say no, and saying \
no or stopping later changes nothing for you at work. There is no payment. You must be 18 or older.

What is recorded: while you record a shown sentence, Lippy saves only a small 96 x 96 pixel \
black-and-white picture of your mouth for each video frame, the sentence text, the mode (out loud, \
silent exaggerated, silent natural), basic quality numbers, the time, and a random speaker ID \
(like spk-3f9a1c2e). No full-face video, no sound, no name or email.

Where it is kept: only on this Mac, in Lippy's data folder. Nothing is sent anywhere automatically. \
If you want to share, you press Export, which makes a zip on your Desktop, and you choose to send it \
to the Lippy maintainer. The zip contains only the mouth pictures, labels and this consent record.

What it is used for: measuring how well Lippy reads different people's lips (the test set). Only if \
you tick the boxes below: training or improving Lippy's lip-reading models, and, separately, using \
those models in a future paid (commercial) version of Lippy. Your clips are never used to identify \
you, never sold, never shared with your employer, and never used in marketing.

Changing your mind: delete your clips here at any time (Delete my clips). For clips you already sent, \
message the maintainer with your speaker ID and they will be deleted within 30 days. A model that was \
already trained on them cannot "unlearn" them, but it will not be trained on them again.

The full text is in docs/CONSENT.md. Draft: to be reviewed by a lawyer before broad use."""


def consent_record(choices: ConsentChoices, speaker_id: str, now: Optional[float] = None) -> dict:
    """The record stored with the clips (and exported with them). Raises if required boxes are unticked."""
    if not choices.required_ok():
        raise ValueError("required consent not given")
    c = choices.normalised()
    t = time.time() if now is None else now
    return {
        "consent_version": CONSENT_VERSION,
        "speaker_id": speaker_id,
        "created": _iso(t),
        "choices": asdict(c),
        "text_sha256": hashlib.sha256(CONSENT_TEXT.encode()).hexdigest(),
        "signature": "ticked 'I agree' in the Lippy recorder",
    }


def save_consent(choices: ConsentChoices, speaker_id: Optional[str] = None, root: Optional[Path] = None) -> dict:
    """Record consent for this speaker (a new random id if none), remember the id in settings."""
    from lippy import settings
    spk = speaker_id or current_speaker_id() or new_speaker_id()
    rec = consent_record(choices, spk)
    d = speaker_dir(spk, root)
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(d / "consent.json", rec)
    if root is None:
        settings.set("contrib_speaker_id", spk)
    return rec


def load_consent(speaker_id: str, root: Optional[Path] = None) -> Optional[dict]:
    try:
        d = json.loads((speaker_dir(speaker_id, root) / "consent.json").read_text())
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def consent_valid(rec: Optional[dict], current_version: bool = True) -> bool:
    """A consent record that allows recording (current_version=False: any version, for import/eval)."""
    if not isinstance(rec, dict):
        return False
    ch = rec.get("choices") or {}
    if not (ch.get("adult") and ch.get("test_set")):
        return False
    return rec.get("consent_version") == CONSENT_VERSION if current_version else bool(rec.get("consent_version"))


def has_consent(speaker_id: Optional[str] = None, root: Optional[Path] = None) -> bool:
    spk = speaker_id if speaker_id is not None else current_speaker_id()
    return bool(spk) and consent_valid(load_consent(spk, root))


def delete_speaker(speaker_id: str, root: Optional[Path] = None) -> None:
    """Withdraw: delete every clip, label, plan and the consent record; forget the id."""
    from lippy import settings
    d = speaker_dir(speaker_id, root)
    if d.exists():
        shutil.rmtree(d)
    if root is None and current_speaker_id() == speaker_id:
        settings.set("contrib_speaker_id", "")


class ConsentRequired(RuntimeError):
    pass


# ---------------------------------------------------------------------- the plan
@dataclass(frozen=True)
class PlanItem:
    sentence_id: str
    text: str
    condition: str

    @property
    def stem(self) -> str:
        return f"{self.sentence_id}__{self.condition}"


def build_plan(speaker_id: str, sentences: list[Sentence], n_sentences: int = DEFAULT_SENTENCES,
               exclude: Iterable[str] = ()) -> list[PlanItem]:
    """n sentences x 3 conditions. Core sentences first (everyone records them), then a sample
    seeded by the speaker id, so the plan is the same if rebuilt. Each sentence's three conditions
    are consecutive: out loud first (learn it), then silent exaggerated, then silent natural."""
    exclude = set(exclude)
    pool = [s for s in sentences if s.id not in exclude]
    core = [s for s in pool if s.core]
    rest = [s for s in pool if not s.core]
    rng = random.Random(f"{speaker_id}:{len(exclude)}")
    rng.shuffle(core)
    rng.shuffle(rest)
    chosen = (core + rest)[:max(0, n_sentences)]
    return [PlanItem(s.id, s.text, c) for s in chosen for c in CONDITIONS]


def load_plan(speaker_id: str, root: Optional[Path] = None) -> list[PlanItem]:
    try:
        raw = json.loads((speaker_dir(speaker_id, root) / "plan.json").read_text())
        return [PlanItem(d["sentence_id"], d["text"], d["condition"]) for d in raw.get("items", [])]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def save_plan(speaker_id: str, items: list[PlanItem], root: Optional[Path] = None) -> None:
    d = speaker_dir(speaker_id, root)
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(d / "plan.json", {"items": [asdict(i) for i in items]})


def ensure_plan(speaker_id: str, n_sentences: int = DEFAULT_SENTENCES, root: Optional[Path] = None,
                sentences: Optional[list[Sentence]] = None) -> list[PlanItem]:
    plan = load_plan(speaker_id, root)
    if not plan:
        plan = build_plan(speaker_id, sentences if sentences is not None else load_sentences(), n_sentences)
        save_plan(speaker_id, plan, root)
    return plan


def extend_plan(speaker_id: str, n_sentences: int = DEFAULT_SENTENCES, root: Optional[Path] = None,
                sentences: Optional[list[Sentence]] = None) -> list[PlanItem]:
    """Add n more sentences this speaker hasn't been given yet ("Record more")."""
    plan = load_plan(speaker_id, root)
    used = {i.sentence_id for i in plan}
    more = build_plan(speaker_id, sentences if sentences is not None else load_sentences(), n_sentences, exclude=used)
    plan = plan + more
    save_plan(speaker_id, plan, root)
    return plan


def done_stems(speaker_id: str, root: Optional[Path] = None) -> set[str]:
    clips = speaker_dir(speaker_id, root) / "clips"
    if not clips.is_dir():
        return set()
    return {p.stem for p in clips.glob("*.json") if p.with_suffix(".npz").exists()}


def next_index(plan: list[PlanItem], done: set[str]) -> int:
    """First plan item not recorded yet (len(plan) when finished)."""
    for i, it in enumerate(plan):
        if it.stem not in done:
            return i
    return len(plan)


# ------------------------------------------------------------------ quality check
@dataclass
class Quality:
    ok: bool
    frames: int
    face_ratio: float
    motion: float
    problems: list[str] = field(default_factory=list)


def lip_motion(mouths: np.ndarray) -> float:
    """Mean absolute grey-level change between consecutive frames inside the mouth box."""
    if mouths is None or len(mouths) < 2:
        return 0.0
    m = mouths[:, _MOUTH_ROWS, _MOUTH_COLS].astype(np.int16)
    return float(np.abs(np.diff(m, axis=0)).mean())


def quality_check(mouths: Optional[np.ndarray], face_mask: np.ndarray) -> Quality:
    n = int(len(face_mask))
    ratio = float(np.mean(face_mask)) if n else 0.0
    motion = lip_motion(mouths) if mouths is not None else 0.0
    problems = []
    if n == 0:
        return Quality(False, 0, 0.0, 0.0, ["No camera frames arrived. Check the camera is on and not in use."])
    if n < MIN_CLIP_FRAMES:
        problems.append("Too short. Hold Space for the whole sentence.")
    if ratio < MIN_FACE_RATIO:
        problems.append(f"Your face was seen in only {ratio:.0%} of the frames. Face the camera, with good light.")
    if mouths is not None and n >= MIN_CLIP_FRAMES and motion < MIN_MOTION:
        problems.append("Hardly any lip movement. Move your lips clearly, even when silent.")
    return Quality(ok=not problems, frames=n, face_ratio=ratio, motion=motion, problems=problems)


def assemble_mouths(mouths: list[Optional[np.ndarray]]) -> tuple[Optional[np.ndarray], np.ndarray]:
    """Per-frame live crops (None = no face that frame) -> ((T,96,96) uint8 or None, face_mask).
    Gaps are filled by holding the nearest earlier crop (the first crop for a leading gap); the
    quality check keeps gaps rare (>= 90% face). face_mask records which frames were real."""
    mask = np.array([m is not None for m in mouths], dtype=bool)
    if not mask.any():
        return None, mask
    first = next(m for m in mouths if m is not None)
    out, last = [], first
    for m in mouths:
        last = m if m is not None else last
        out.append(last)
    return np.stack(out).astype(np.uint8), mask


# ----------------------------------------------------------------------- storage
def make_label(speaker_id: str, item: PlanItem, q: Quality, consent_version: str = CONSENT_VERSION,
               fps: float = config.FPS, now: Optional[float] = None) -> dict:
    return {
        "schema": LABEL_SCHEMA,
        "speaker_id": speaker_id,
        "sentence_id": item.sentence_id,
        "text": item.text,
        "condition": item.condition,
        "frames": q.frames,
        "fps": float(fps),
        "face_ratio": round(q.face_ratio, 4),
        "motion": round(q.motion, 3),
        "created": _iso(time.time() if now is None else now),
        "consent_version": consent_version,
    }


def validate_label(d: dict) -> list[str]:
    """Problems with a label dict ([] = valid)."""
    if not isinstance(d, dict):
        return ["not an object"]
    errs = [f"missing {k}" for k in LABEL_FIELDS if k not in d]
    if errs:
        return errs
    if not SPEAKER_RE.match(str(d["speaker_id"])):
        errs.append("bad speaker_id")
    if not re.fullmatch(r"[a-z0-9_]+", str(d["sentence_id"])):
        errs.append("bad sentence_id")
    if d["condition"] not in CONDITIONS:
        errs.append("bad condition")
    if not isinstance(d["text"], str) or not d["text"].strip():
        errs.append("empty text")
    if not isinstance(d["frames"], int) or d["frames"] < 1:
        errs.append("bad frames")
    if not isinstance(d["face_ratio"], (int, float)) or not 0 <= d["face_ratio"] <= 1:
        errs.append("bad face_ratio")
    if not d["consent_version"]:
        errs.append("no consent_version")
    extra = set(d) - set(LABEL_FIELDS) - {"quality_ok", "source"}
    if extra:
        errs.append(f"unexpected fields {sorted(extra)}")
    return errs


def check_mouths(mouths: np.ndarray) -> None:
    """Refuse anything that is not a (T, 96, 96) uint8 stack (e.g. a full camera frame)."""
    if not isinstance(mouths, np.ndarray) or mouths.dtype != np.uint8 or mouths.ndim != 3 \
            or mouths.shape[1:] != (MOUTH_SIZE, MOUTH_SIZE) or len(mouths) < 1:
        raise ValueError(f"mouth crops must be uint8 (T, {MOUTH_SIZE}, {MOUTH_SIZE}), got "
                         f"{getattr(mouths, 'dtype', type(mouths))} {getattr(mouths, 'shape', '')}")


def save_clip(speaker_id: str, item: PlanItem, mouths: np.ndarray, face_mask: np.ndarray, q: Quality,
              root: Optional[Path] = None, fps: float = config.FPS, require_consent: bool = True,
              extra: Optional[dict] = None) -> Path:
    """Write clips/<stem>.npz + .json. Raises ConsentRequired without a valid consent record."""
    rec = load_consent(speaker_id, root)
    if require_consent and not consent_valid(rec):
        raise ConsentRequired("no valid consent record for " + speaker_id)
    check_mouths(mouths)
    if len(face_mask) != len(mouths):
        raise ValueError("face_mask length != frames")
    d = speaker_dir(speaker_id, root) / "clips"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    npz = d / f"{item.stem}.npz"
    tmp = npz.with_name(npz.stem + ".tmp.npz")
    np.savez_compressed(tmp, mouths=mouths, fps=np.float32(fps), face_mask=face_mask.astype(bool))
    os.replace(tmp, npz)
    version = (rec or {}).get("consent_version") or (
        LOCAL_ONLY_VERSION if is_local_speaker(speaker_id, root) else CONSENT_VERSION)
    label = make_label(speaker_id, item, q, version, fps)
    label["quality_ok"] = bool(q.ok)
    if extra:
        label.update(extra)
    write_json(npz.with_suffix(".json"), label)
    return npz


def load_clip(npz: Path) -> tuple[np.ndarray, float]:
    """(mouths (T,96,96) uint8, fps). Never unpickles (safe on untrusted files)."""
    with np.load(npz, allow_pickle=False) as z:
        mouths = z["mouths"]
        fps = float(z["fps"]) if "fps" in z.files else float(config.FPS)
    check_mouths(mouths)
    return mouths, fps


def iter_clips(root: Path) -> list[tuple[Path, dict]]:
    """All (npz, label) under a dataset root (dir of speakers), one speaker dir, or a clips dir."""
    root = Path(root)
    if (root / "clips").is_dir():
        dirs = [root / "clips"]
    elif root.name == "clips":
        dirs = [root]
    else:
        dirs = sorted(p / "clips" for p in root.iterdir() if p.is_dir() and (p / "clips").is_dir())
    out = []
    for d in dirs:
        for js in sorted(d.glob("*.json")):
            npz = js.with_suffix(".npz")
            if not npz.exists():
                continue
            try:
                label = json.loads(js.read_text())
            except ValueError:
                continue
            if not validate_label(label):
                out.append((npz, label))
    return out


# ------------------------------------------------------------------------ export
def _local_only_label(js: Path) -> bool:
    try:
        return json.loads(js.read_text()).get("consent_version") == LOCAL_ONLY_VERSION
    except (OSError, ValueError, AttributeError):
        return False


def export_zip(speaker_id: str, dest_dir: Optional[Path] = None, root: Optional[Path] = None) -> Path:
    """Zip consent.json + clips/*.npz|json for one speaker (nothing else) into dest_dir (Desktop)."""
    rec = load_consent(speaker_id, root)
    if not consent_valid(rec, current_version=False):
        raise ConsentRequired("no consent record; nothing to export")
    sdir = speaker_dir(speaker_id, root)
    clips = [(npz, js) for npz, js in ((p.with_suffix(".npz"), p) for p in sorted((sdir / "clips").glob("*.json")))
             if npz.exists() and CLIP_STEM_RE.match(js.stem) and not _local_only_label(js)]
    if not clips:
        raise ValueError("no clips recorded yet")
    dest = Path(dest_dir or Path.home() / "Desktop")
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"lippy-clips-{speaker_id}-{time.strftime('%Y%m%d')}.zip"
    tmp = out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{speaker_id}/consent.json", json.dumps(rec, indent=2))
        for npz, js in clips:
            load_clip(npz)                 # re-checks: only mouth crops leave this Mac
            label = json.loads(js.read_text())
            if validate_label(label) or label.get("consent_version") == LOCAL_ONLY_VERSION:
                continue      # invalid, or recorded for the personal tune-up only
            z.write(npz, f"{speaker_id}/clips/{npz.name}")
            z.writestr(f"{speaker_id}/clips/{js.name}", json.dumps(label, indent=2))
    os.replace(tmp, out)
    return out


# ------------------------------------------------------------------------ helpers
def _iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def write_json(p: Path, d: dict) -> None:
    """Atomic JSON write."""
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(d, f, indent=2)
        f.write("\n")
    os.replace(tmp, p)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
