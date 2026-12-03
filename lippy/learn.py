"""Learn from everyday use: keep the mouth crops of dictations the user pastes, as training data
for the personal tune-up (lippy/adapter.py), and re-tune in the background when enough is new.

What is kept (setting "learn_from_use", on by default, disclosed by disclosure_text()):
  * Only dictations that were PASTED, with the text that went out as the label, and only the
    96x96 grayscale mouth crops the camera already computes (the same npz layout as the tune-up
    recorder). Never full frames, never audio. On this Mac only: never exported, never in a
    diagnostics zip (lippy/diagnostics.py reads no data files), deleted by "Delete all".
  * Label quality -> Sample.weight (scales that clip's training loss):
        edit  the user edited the preview, then pasted      1.0 (they fixed it: the best label)
        pick  chosen from "Did you mean...?"                 1.0
        auto  a "sure" result pasted without a preview       0.6
        nod   a preview accepted with a nod / tap            0.6
  * Never kept (skip_reason): discarded / timed-out / failed results (they never reach here),
    snippet expansions (the label isn't what was mouthed), AirPods-only results, labels under
    2 words or with digits / code-like tokens (Claude's formatting, not mouthed words), clips
    over 30 s or under ~0.5 s, clips with many no-face frames, anything pasted into a secure
    (password) field or a password manager, and everything while the setting is off.
  * Undo: deleting the dictation from History drops its clip (forget_history); forget_recent()
    drops the last one (for a Cmd+Z hook; not wired: the hotkey tap only sees its own key).
  * Cap: MAX_SAMPLES clips. Over it, the oldest medium-quality clip goes first, then the oldest
    high-quality one (edited / picked labels are kept preferentially).

On disk (<USER_DATA_DIR>/learn/, mode 0700):
    clips/<id>.npz      mouths uint8 (T,96,96), fps, face_mask bool (T,)
    clips/<id>.json     {"schema", "text", "source", "weight", "created", "history_id", "frames",
                         "fps", "face_ratio", "duration_s", "consent_version": "local-only", "learned"}
    practice/spk-*/     practice-pack recordings (lippy/practice_pack.py; contrib layout, local only)
    runs.json           one entry per tune-up run (date, clips, held-out WER base / previous / new, kept)

Training set (training_set(), used by adapter.tune() when it isn't given clips):
  prompted clips (tune-up recorder + setup + dev recordings + practice packs, weight 1.0) and
  learned clips (their weights). The held-out set is never trained on: prompted clips whose id
  hashes into the bottom HOLDOUT_FRAC (stable across runs, so no adapter ever trained on them),
  plus the newest learned clips (recorded after the current adapter was trained). A new adapter
  must beat the base model AND the current one on it (adapter.gate).

Automatic re-tuning (AutoTuner, started by the app): at least AUTO_MIN_NEW new clips since the
last run and enough clips overall, on AC power, Lippy idle for AUTO_IDLE_S with no dictation
running, the model loaded. Runs at utility QoS on a shadow of the live model (no second copy),
and is cancelled the moment a dictation starts (on_dictation_start).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from lippy import config

SCHEMA = 1
SOURCE_WEIGHTS = {"edit": 1.0, "pick": 1.0, "auto": 0.6, "nod": 0.6}
HIGH_WEIGHT = 1.0
PROMPTED_WEIGHT = 1.0
MAX_SAMPLES = 600                  # ~1.2 MB per clip compressed -> well under 1 GB
MIN_WORDS = 2
MAX_WORDS = 60
MAX_CLIP_S = 30.0
MIN_FRAMES = 13                    # ~0.5 s at 25 fps (contrib.MIN_CLIP_FRAMES)
MIN_FACE_RATIO = 0.80              # share of frames with a face (and so a real mouth crop)
UNDO_WINDOW_S = 30.0

HOLDOUT_FRAC = 0.10                # of prompted clips (by id hash) and of learned clips (newest)
HOLDOUT_MIN = 2
HOLDOUT_LEARNED_MIN_POOL = 10      # learned clips only join the held-out set once there are this many
HOLDOUT_MAX_LEARNED = 20
HOLDOUT_MAX_PROMPTED = 20
HOLDOUT_MAX_SHARE = 0.25           # learned / top-up sentences stop once a quarter of all clips is held out
TRAIN_MAX = 500                    # clips per run (prompted first, then the best / newest learned)
PASS_BUDGET = 1600                 # clip-passes per run: epochs = clamp(PASS_BUDGET // n, 2, 8)

AUTO_MIN_NEW = 40                  # new clips since the last run before an automatic re-tune
AUTO_IDLE_S = 300.0                # Lippy idle (no dictation) this long
AUTO_CHECK_S = 60.0
RUNS_KEEP = 100

LOCAL_ONLY_VERSION = "local-only"


# ------------------------------------------------------------------------- paths
def learn_dir() -> Path:
    return Path(config.USER_DATA_DIR) / "learn"


def clips_dir() -> Path:
    return learn_dir() / "clips"


def practice_dir() -> Path:
    return learn_dir() / "practice"


def runs_file() -> Path:
    return learn_dir() / "runs.json"


def _mkdir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True, mode=0o700)
    return p


def _write_json(p: Path, data) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    os.replace(tmp, p)


_lock = threading.RLock()


# ---------------------------------------------------------------------- settings
def enabled() -> bool:
    try:
        from lippy import settings
        return bool(settings.get("learn_from_use", True))
    except Exception:  # noqa: BLE001
        return False


def disclosure_text() -> str:
    """One line for setup / Settings: what "learn from use" keeps."""
    return ("Lippy keeps the mouth movements (small grey mouth crops, no video or sound) from "
            "dictations you paste, on this Mac only, so it keeps getting better at reading your "
            "lips. Turn it off or delete them any time in Settings → Advanced → Learning.")


# ------------------------------------------------------------------------- labels
_CODEISH = re.compile(r"[_/\\`{}()\[\]<>=@#$%^&*|~+]|[a-z][A-Z]|\.[A-Za-z]")


def label_from_text(text: str) -> Optional[str]:
    """The pasted text -> a training label (lower-case words, like the recorder's), or None if it
    can't be what was mouthed: digits (spoken as words), code-like tokens (snake_case, paths,
    camelCase, file.ext, symbols) or too few / too many words."""
    from lippy.contrib import normalize_text
    text = (text or "").strip()
    if not text or _CODEISH.search(text):
        return None
    label = normalize_text(text)
    words = label.split()
    if len(words) < MIN_WORDS or len(words) > MAX_WORDS or any(ch.isdigit() for ch in label):
        return None
    return label


# -------------------------------------------------------------------------- clips
@dataclass
class Clip:
    """What a dictation leaves for learning: the live mouth crops (None = no face that frame)."""
    mouths: list = field(default_factory=list)
    duration_s: float = 0.0
    fps: float = float(config.FPS)
    t: float = field(default_factory=time.time)

    @classmethod
    def from_frames(cls, frames, duration_s: float = 0.0) -> "Clip":
        return cls([getattr(f, "mouth", None) for f in frames], float(duration_s or 0.0))

    @property
    def face_ratio(self) -> float:
        return (sum(m is not None for m in self.mouths) / len(self.mouths)) if self.mouths else 0.0


def skip_reason(text: str, clip: Optional[Clip], source: str, res=None, secure: bool = False,
                is_on: Optional[bool] = None) -> Optional[str]:
    """Why this paste must NOT be kept, or None if it may be. Pure (no I/O)."""
    if not (enabled() if is_on is None else is_on):
        return "off"
    if source not in SOURCE_WEIGHTS:
        return f"source {source!r}"
    if secure:
        return "secure field"
    if res is not None:
        if getattr(res, "source", "") == "airpods":
            return "airpods"
        pid = getattr(res, "matched_phrase", "") or ""
        if pid:
            try:
                from lippy import snippets
                if snippets.is_snippet(pid):
                    return "snippet"
            except Exception:  # noqa: BLE001
                pass
    if clip is None or not clip.mouths:
        return "no clip"
    if clip.duration_s > MAX_CLIP_S or len(clip.mouths) > MAX_CLIP_S * clip.fps:
        return "too long"
    if len(clip.mouths) < MIN_FRAMES:
        return "too short"
    if clip.face_ratio < MIN_FACE_RATIO:
        return "no face"
    if label_from_text(text) is None:
        return "label"
    return None


def focused_is_secure(bundle_id: str = "") -> bool:
    """Is the focused field a password field (or a password manager in front)? Fails closed:
    True when it can't tell."""
    try:
        from lippy import screen_context as sc
        if bundle_id and bundle_id in sc.PASSWORD_MANAGERS:
            return True
        AS = sc._ax()
        system = AS.AXUIElementCreateSystemWide()
        try:
            AS.AXUIElementSetMessagingTimeout(system, sc.AX_MESSAGE_TIMEOUT_S)
        except Exception:  # noqa: BLE001
            pass
        return bool(sc.is_secure(sc._attr(system, "AXFocusedUIElement")))
    except Exception:  # noqa: BLE001
        return True


def _new_id(now: float) -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + "-" + secrets.token_hex(3)


def save(text: str, clip: Clip, source: str, history_id: str = "", now: Optional[float] = None,
         root: Optional[Path] = None) -> Optional[Path]:
    """Write one learned clip (no checks beyond the label: call skip_reason first). Evicts over the cap."""
    from lippy.contrib import assemble_mouths, check_mouths
    label = label_from_text(text)
    if label is None:
        return None
    mouths, mask = assemble_mouths(clip.mouths)
    if mouths is None:
        return None
    check_mouths(mouths)
    now = time.time() if now is None else now
    d = _mkdir(Path(root) if root else clips_dir())
    sid = _new_id(now)
    npz = d / f"{sid}.npz"
    tmp = d / f"{sid}.tmp.npz"
    with _lock:
        np.savez_compressed(tmp, mouths=mouths, fps=np.float32(clip.fps), face_mask=mask)
        os.replace(tmp, npz)
        _write_json(npz.with_suffix(".json"), {
            "schema": SCHEMA, "text": label, "source": source, "weight": SOURCE_WEIGHTS[source],
            "created": now, "history_id": history_id or "", "frames": int(len(mouths)),
            "fps": float(clip.fps), "face_ratio": round(float(mask.mean()), 3),
            "duration_s": round(float(clip.duration_s), 2), "consent_version": LOCAL_ONLY_VERSION,
            "learned": True})
        evict(root=root)
    return npz


def record_paste(text: str, clip: Optional[Clip], source: str, res=None, history_id: str = "",
                 bundle_id: str = "", secure_check: Callable[[str], bool] = focused_is_secure,
                 log: Optional[Callable[[str], None]] = None) -> Optional[Path]:
    """The app's hook after a successful paste (call it off the main thread, right after the
    paste: it checks the focused field). Returns the saved npz, or None if skipped. Never raises."""
    try:
        if not enabled():
            return None
        secure = bool(secure_check(bundle_id))
        why = skip_reason(text, clip, source, res, secure=secure, is_on=True)
        if why:
            if log:
                log(f"learn: not kept ({why})")
            return None
        p = save(text, clip, source, history_id)
        if p is not None and log:
            log(f"learn: kept a {source} clip ({len(clip.mouths)} frames)")
        return p
    except Exception as e:  # noqa: BLE001
        print(f"[learn] couldn't keep the clip: {e!r}", file=sys.stderr)
        return None


# ------------------------------------------------------------------------- store
def _entries(root: Optional[Path] = None) -> list[tuple[Path, dict]]:
    d = Path(root) if root else clips_dir()
    out = []
    if not d.is_dir():
        return out
    for js in d.glob("*.json"):
        npz = js.with_suffix(".npz")
        if not npz.exists():
            continue
        try:
            meta = json.loads(js.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict):
            out.append((npz, meta))
    out.sort(key=lambda e: float(e[1].get("created") or 0))
    return out


def _remove(npz: Path) -> None:
    for p in (npz, npz.with_suffix(".json")):
        try:
            p.unlink()
        except FileNotFoundError:
            pass


def evict(max_samples: Optional[int] = None, root: Optional[Path] = None) -> int:
    """Drop clips over the cap: oldest medium-weight first, then oldest high-weight. Returns how many."""
    max_samples = MAX_SAMPLES if max_samples is None else max_samples
    with _lock:
        entries = _entries(root)
        extra = len(entries) - max_samples
        if extra <= 0:
            return 0
        medium = [e for e in entries if float(e[1].get("weight", 0)) < HIGH_WEIGHT]
        high = [e for e in entries if float(e[1].get("weight", 0)) >= HIGH_WEIGHT]
        victims = (medium + high)[:extra]      # each list is oldest first
        for npz, _ in victims:
            _remove(npz)
        return len(victims)


def forget_history(history_id: str, root: Optional[Path] = None) -> int:
    """The user deleted this dictation from History: drop its clip. Returns clips removed."""
    if not history_id:
        return 0
    n = 0
    with _lock:
        for npz, meta in _entries(root):
            if meta.get("history_id") == history_id:
                _remove(npz)
                n += 1
    return n


def forget_all_history(root: Optional[Path] = None) -> int:
    """History was cleared: drop every learned clip that came from a dictation in it."""
    n = 0
    with _lock:
        for npz, meta in _entries(root):
            if meta.get("history_id"):
                _remove(npz)
                n += 1
    return n


def forget_recent(within_s: float = UNDO_WINDOW_S, now: Optional[float] = None,
                  root: Optional[Path] = None) -> bool:
    """Undo right after a paste (Cmd+Z): drop the newest clip if it is that recent."""
    now = time.time() if now is None else now
    with _lock:
        entries = _entries(root)
        if entries and now - float(entries[-1][1].get("created") or 0) <= within_s:
            _remove(entries[-1][0])
            return True
    return False


def delete_all() -> None:
    """Settings → Learning → Delete All: every learned clip and practice recording (the run log
    too). The tune-up itself is left alone (it has its own Delete)."""
    import shutil
    with _lock:
        for d in (clips_dir(), practice_dir()):
            shutil.rmtree(d, ignore_errors=True)
        try:
            runs_file().unlink()
        except FileNotFoundError:
            pass


def usage() -> dict:
    """{"count", "bytes", "by_source": {source: n}, "practice": n, "practice_bytes"}."""
    count, size, by = 0, 0, {}
    for npz, meta in _entries():
        count += 1
        by[meta.get("source", "?")] = by.get(meta.get("source", "?"), 0) + 1
        for p in (npz, npz.with_suffix(".json")):
            try:
                size += p.stat().st_size
            except OSError:
                pass
    pr_n, pr_size = 0, 0
    if practice_dir().is_dir():
        for p in practice_dir().rglob("*"):
            if p.is_file():
                pr_size += p.stat().st_size
                pr_n += p.suffix == ".npz"
    return {"count": count, "bytes": size + pr_size, "by_source": by, "practice": pr_n,
            "practice_bytes": pr_size}


def human_bytes(n: int) -> str:
    if n < 1024 * 1024:
        return f"{max(0, n) // 1024} KB"
    return f"{n / (1024 * 1024):.0f} MB"


# ---------------------------------------------------------------------- training
def load_learned(root: Optional[Path] = None):
    """Learned clips as adapter.Sample (weight from the label quality), oldest first."""
    from lippy import adapter
    out = []
    for npz, meta in _entries(root):
        text = str(meta.get("text") or "").strip()
        if not text:
            continue
        try:
            mouths = adapter._npz_mouths(npz)
        except Exception as e:  # noqa: BLE001
            print(f"[learn] skip {npz.name}: {e!r}", file=sys.stderr)
            continue
        if mouths is None or len(mouths) < 3:
            continue
        w = float(meta.get("weight", SOURCE_WEIGHTS.get(meta.get("source", ""), 0.6)))
        out.append(adapter.Sample(f"learn/{npz.stem}", text, mouths, "learned", meta, weight=w))
    return out


def load_prompted():
    """Clips recorded from shown sentences: the tune-up recorder / setup (contrib/), dev
    recordings, and practice packs (learn/practice/). Weight 1.0; ids unique and stable."""
    from lippy import adapter
    samples = adapter.load_samples()
    if practice_dir().is_dir():
        for s in adapter.load_npz_dir(practice_dir()):
            s.id = "practice/" + s.id
            samples.append(s)
    seen: dict[str, int] = {}
    for s in samples:
        s.weight = PROMPTED_WEIGHT
        n = seen.get(s.id, 0)
        seen[s.id] = n + 1
        if n:
            s.id = f"{s.id}#{n}"
    return samples


def _hash_frac(sid: str) -> float:
    return int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split(prompted: list, learned: list, frac: float = HOLDOUT_FRAC,
          train_max: int = TRAIN_MAX) -> tuple[list, list, dict]:
    """(train, holdout, info), grouped by SENTENCE (normalised label): every take of a held-out
    sentence, prompted or learned, is held out, so no clip of it is ever trained on.

    Prompted sentences are held out iff their text hashes below `frac` (stable as clips are added,
    so earlier adapters never trained on them), topped up to HOLDOUT_MIN sentences by lowest hash.
    Learned: the sentences of the newest ~frac of learned clips (once there are
    HOLDOUT_LEARNED_MIN_POOL), which are newer than the current adapter. Held-out clips over the
    caps are left out of both sides. info["n_holdout"] counts held-out sentences."""
    from lippy.adapter import sentence_key as key
    p_keys = sorted({key(s.text) for s in prompted}, key=_hash_frac)
    held = {k for k in p_keys if _hash_frac(k) < frac}
    n_learned_hold = 0
    if len(learned) >= HOLDOUT_LEARNED_MIN_POOL:
        n_learned_hold = min(HOLDOUT_MAX_LEARNED, max(HOLDOUT_MIN, int(round(frac * len(learned)))))
    by_new = sorted(learned, key=lambda s: float(s.meta.get("created") or 0), reverse=True)
    clips_of: dict[str, int] = {}
    for s in list(prompted) + list(learned):
        clips_of[key(s.text)] = clips_of.get(key(s.text), 0) + 1
    budget = max(HOLDOUT_MIN, int(HOLDOUT_MAX_SHARE * (len(prompted) + len(learned))))

    def n_held() -> int:
        return sum(clips_of.get(k, 0) for k in held)
    n_l = 0
    for s in by_new:                 # the newest dictations' sentences (a sentence = all its takes)
        k = key(s.text)
        if n_l >= n_learned_hold:
            break
        if k in held:
            continue
        if n_held() + clips_of[k] > budget and n_l >= 1:
            continue
        held.add(k)
        n_l += 1
    all_keys = set(clips_of)
    for k in p_keys + [key(s.text) for s in by_new]:      # top up to HOLDOUT_MIN sentences
        if len(held) >= HOLDOUT_MIN or len(held) >= len(all_keys) // 2:
            break
        held.add(k)            # the minimum wins over the budget
    hold_p = [s for s in prompted if key(s.text) in held]
    hold_l = [s for s in learned if key(s.text) in held]
    excluded = hold_p[HOLDOUT_MAX_PROMPTED:] + hold_l[HOLDOUT_MAX_LEARNED:]
    hold_p, hold_l = hold_p[:HOLDOUT_MAX_PROMPTED], hold_l[:HOLDOUT_MAX_LEARNED]
    train_p = [s for s in prompted if key(s.text) not in held]
    train_l = [s for s in learned if key(s.text) not in held]
    room = max(0, train_max - len(train_p))
    if len(train_l) > room:      # keep the best labels, then the newest
        train_l = sorted(train_l, key=lambda s: (s.weight, float(s.meta.get("created") or 0)),
                         reverse=True)[:room]
    train = train_p[:train_max] + train_l
    holdout = hold_p + hold_l
    info = {"n_prompted": len(prompted), "n_learned": len(learned), "n_train": len(train),
            "n_holdout": len({key(s.text) for s in holdout}), "n_holdout_clips": len(holdout),
            "n_holdout_learned": len(hold_l), "n_holdout_prompted": len(hold_p),
            "n_excluded": len(excluded)}
    return train, holdout, info


def training_set() -> tuple[list, list, dict]:
    """Everything this user has, split for adapter.tune(): (train, holdout, info). Learned clips
    only while "learn_from_use" is on (turning it off stops using them, not just collecting)."""
    return split(load_prompted(), load_learned() if enabled() else [])


def epochs_for(n_train: int) -> int:
    return max(2, min(8, PASS_BUDGET // max(1, n_train)))


# ---------------------------------------------------------------------- run log
def runs() -> list[dict]:
    try:
        d = json.loads(runs_file().read_text())
        return d if isinstance(d, list) else []
    except (OSError, ValueError):
        return []


def log_run(outcome, trigger: str = "manual", info: Optional[dict] = None,
            now: Optional[float] = None) -> dict:
    """Append one tune-up run to runs.json (adapter.tune calls this)."""
    now = time.time() if now is None else now
    rec: dict = {"t": now, "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(now)),
                 "trigger": trigger, **{k: v for k, v in (info or {}).items() if k.startswith("n_")}}
    if isinstance(outcome, InterruptedError):
        rec["cancelled"] = True
    elif isinstance(outcome, Exception):
        rec["error"] = str(outcome)[:200]
    else:
        prev = getattr(outcome, "prev_wer", None)
        rec.update(
            n_train=int(getattr(outcome, "n_train", rec.get("n_train", 0))),
            n_holdout=int(getattr(outcome, "n_holdout", rec.get("n_holdout", 0))),
            base_wer=round(float(outcome.base_wer), 4),
            prev_wer=None if prev is None else round(float(prev), 4),
            new_wer=round(float(outcome.adapted_wer), 4),
            improved=bool(outcome.improved), kept=bool(getattr(outcome, "kept", outcome.improved)),
            train_s=round(float(getattr(outcome, "train_s", 0.0)), 1),
            total_s=round(float(getattr(outcome, "total_s", 0.0)), 1))
    with _lock:
        _mkdir(learn_dir())
        items = (runs() + [rec])[-RUNS_KEEP:]
        _write_json(runs_file(), items)
    return rec


def _attempts(items: list[dict]) -> list[dict]:
    return [r for r in items if not r.get("cancelled")]


def _last_tune_time() -> float:
    """When the last finished run happened (else when the saved adapter was made, else 0)."""
    att = _attempts(runs())
    if att:
        return float(att[-1]["t"])
    try:
        from lippy import adapter
        created = (adapter.load_meta() or {}).get("created")
        if created:
            return time.mktime(time.strptime(created, "%Y-%m-%d %H:%M:%S"))
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def new_since_last_run(now: Optional[float] = None) -> int:
    """Learned, practice and recorded clips made since the last finished (not cancelled) run."""
    since = _last_tune_time()
    n = sum(1 for _, m in _entries() if float(m.get("created") or 0) > since)
    for root in (practice_dir(), Path(config.USER_DATA_DIR) / "contrib"):
        if root.is_dir():
            n += sum(1 for p in root.rglob("*.npz") if p.stat().st_mtime > since)
    return n


def total_clips() -> int:
    n = len(_entries())
    for root in (practice_dir(), Path(config.USER_DATA_DIR) / "contrib"):
        if root.is_dir():
            n += sum(1 for _ in root.rglob("*.npz"))
    return n


def when(t: float, now: Optional[float] = None) -> str:
    now = time.time() if now is None else now
    day = time.strftime("%Y-%m-%d", time.localtime(t))
    if day == time.strftime("%Y-%m-%d", time.localtime(now)):
        return "today"
    if day == time.strftime("%Y-%m-%d", time.localtime(now - 86400)):
        return "yesterday"
    return time.strftime("%-d %b", time.localtime(t))


def last_improvement(now: Optional[float] = None) -> Optional[dict]:
    """The latest kept run: {"t", "when", "before", "after", "on"} (measured held-out WER)."""
    for r in reversed(runs()):
        if r.get("kept") and r.get("new_wer") is not None:
            before = r.get("prev_wer") if r.get("prev_wer") is not None else r.get("base_wer")
            on = "your recent dictations" if r.get("n_holdout_learned") else "your held-out clips"
            return {"t": r["t"], "when": when(r["t"], now), "before": before, "after": r["new_wer"],
                    "base": r.get("base_wer"), "on": on}
    return None


def improvement_line(now: Optional[float] = None) -> str:
    li = last_improvement(now)
    if not li or li["before"] is None:
        return ""
    return (f"Last improved {li['when']}: error rate {li['before']:.0%} → {li['after']:.0%} "
            f"on {li['on']}.")


def trend(limit: int = 12) -> list[dict]:
    """Finished runs, oldest first: [{"t", "date", "base", "prev", "new", "kept", "trigger"}]."""
    out = [{"t": r["t"], "date": r.get("date", ""), "base": r.get("base_wer"),
            "prev": r.get("prev_wer"), "new": r.get("new_wer"), "kept": bool(r.get("kept")),
            "trigger": r.get("trigger", "")}
           for r in runs() if r.get("new_wer") is not None]
    return out[-limit:]


def summary(now: Optional[float] = None) -> dict:
    """Everything the Settings section and the Home tune card show. Only measured numbers."""
    u = usage()
    new = new_since_last_run(now)
    items = runs()
    last = items[-1] if items else None
    return {
        "learn_from_use": enabled(), "disclosure": disclosure_text(),
        "count": u["count"], "bytes": u["bytes"], "size": human_bytes(u["bytes"]),
        "by_source": u["by_source"], "practice_clips": u["practice"], "max": MAX_SAMPLES,
        "new_since_tune": new, "auto_min_new": AUTO_MIN_NEW,
        "last_run": last, "last_improved": last_improvement(now),
        "improvement_line": improvement_line(now), "trend": trend(),
        "auto": auto_state(),
    }


def home_summary(now: Optional[float] = None) -> dict:
    """The Home tune card's slice of summary(): counts, the last improvement and the trend."""
    summ = summary(now)
    return {k: summ[k] for k in ("learn_from_use", "count", "size", "practice_clips",
                                  "new_since_tune", "auto_min_new", "improvement_line",
                                  "last_improved", "trend")}


SETTING_CHECKBOX = "Learn from dictations I paste"
SETTING_TITLE = ("Keep mouth movements from dictations you paste, on this Mac only, so Lippy "
                 "keeps getting better")


def settings_lines(summ: Optional[dict] = None) -> list[str]:
    """The Settings → Advanced → Learning notes, from summary(). Only measured numbers."""
    summ = summ or summary()
    out = []
    n = summ["count"]
    saved = f"{n} dictation{'s' if n != 1 else ''} saved, {summ['size']}"
    if summ.get("practice_clips"):
        saved += f" (with {summ['practice_clips']} practice clips)"
    out.append(saved + ". Only small grey mouth pictures and the text you pasted; never video or sound.")
    if summ.get("improvement_line"):
        out.append(summ["improvement_line"])
    last = summ.get("last_run") or {}
    if last and not last.get("kept") and last.get("new_wer") is not None:
        out.append(f"Last check ({when(last['t'])}): the new tune-up wasn't better, so Lippy kept "
                   "the one it had.")
    if summ["learn_from_use"]:
        left = max(0, summ["auto_min_new"] - summ["new_since_tune"])
        out.append(f"Lippy re-tunes itself after {left} more new clip{'s' if left != 1 else ''}, "
                   "when your Mac is plugged in and you haven't dictated for a few minutes." if left
                   else "Lippy will re-tune itself next time your Mac is plugged in and idle.")
    return out


def count_line(u: Optional[dict] = None) -> str:
    u = u or usage()
    n = u["count"]
    return f"{n} dictation{'s' if n != 1 else ''} saved, {human_bytes(u['bytes'])}"


# -------------------------------------------------------------- automatic re-tune
def on_ac_power() -> bool:
    """Plugged in (or a desktop Mac). False when on battery or when it can't tell."""
    try:
        out = subprocess.run(["/usr/bin/pmset", "-g", "ps"], capture_output=True, text=True,
                             timeout=3).stdout
    except Exception:  # noqa: BLE001
        return False
    return "AC Power" in out.splitlines()[0] if out else False


def should_autotune(*, on: bool, model_ready: bool, plugged: bool, idle_s: float, dictating: bool,
                    training: bool, n_new: int, n_total: int,
                    min_new: int = AUTO_MIN_NEW, idle_needed: float = AUTO_IDLE_S) -> tuple[bool, str]:
    """(go, reason). Pure: every input is measured by the caller."""
    from lippy import adapter
    if not on:
        return False, "learning is off"
    if training:
        return False, "a tune-up is running"
    if not model_ready:
        return False, "model not loaded"
    if n_new < min_new:
        return False, f"{n_new} of {min_new} new clips"
    if n_total < adapter.ADAPTER_MIN_TRAIN + adapter.ADAPTER_MIN_HOLDOUT:
        return False, "not enough clips"
    if dictating:
        return False, "dictating"
    if idle_s < idle_needed:
        return False, "Lippy was used recently"
    if not plugged:
        return False, "on battery"
    return True, "ready"


_auto: Optional["AutoTuner"] = None


def auto_state() -> dict:
    a = _auto
    return {"running": bool(a and a.running), "last_reason": a.last_reason if a else "",
            "last_check": a.last_check if a else 0.0}


class AutoTuner:
    """Background scheduler (one daemon thread). The app calls on_dictation_start() whenever a
    dictation begins: that resets the idle clock and cancels an automatic run in progress."""

    def __init__(self, app, interval_s: float = AUTO_CHECK_S, log: Optional[Callable[[str], None]] = None,
                 power: Callable[[], bool] = on_ac_power, clock: Callable[[], float] = time.monotonic):
        self.app = app
        self.interval_s = interval_s
        self.log = log or (lambda m: print(f"[learn] {m}", file=sys.stderr))
        self.power = power
        self.clock = clock
        self.last_activity = clock()
        self.last_reason = ""
        self.last_check = 0.0
        self.running = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "AutoTuner":
        global _auto
        _auto = self
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="lippy-autotune", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self.cancel()

    def note_activity(self) -> None:
        self.last_activity = self.clock()

    def on_dictation_start(self) -> None:
        self.note_activity()
        self.cancel()

    def cancel(self) -> None:
        if self.running:
            from lippy import adapter
            adapter.cancel()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.check()
            except Exception as e:  # noqa: BLE001
                self.log(f"auto-tune check failed: {e!r}")

    def _dictating(self) -> bool:
        st = getattr(getattr(self.app, "state", None), "value", getattr(self.app, "state", "idle"))
        return str(st or "idle") not in ("idle", "error")

    def conditions(self) -> dict:
        from lippy import adapter
        ready = getattr(self.app, "reader_ready", None)
        reader = getattr(self.app, "reader", None)
        return dict(on=enabled(),
                    model_ready=bool(ready.is_set() if ready is not None else reader is not None)
                    and getattr(reader, "backend", "") == "auto_avsr",
                    training=bool(adapter.status().get("training")),
                    idle_s=self.clock() - self.last_activity, dictating=self._dictating(),
                    n_new=new_since_last_run(), n_total=total_clips(), plugged=True)

    def check(self) -> bool:
        """One scheduling decision; starts a run if everything holds. True if it started one."""
        c = self.conditions()
        go, why = should_autotune(**c)
        if go:                         # pmset only once everything else holds
            c["plugged"] = bool(self.power())
            go, why = should_autotune(**c)
        self.last_reason, self.last_check = why, time.time()
        if not go:
            return False
        return self._start()

    def _start(self) -> bool:
        from lippy import adapter, bus
        self.running = True
        self.log(f"auto-tune: starting ({new_since_last_run()} new clips)")

        def prog(f: float, msg: str) -> None:
            bus.publish("tune", progress=round(float(f), 3), message=msg, auto=True)

        def done(res) -> None:
            self.running = False
            if isinstance(res, InterruptedError):
                self.log("auto-tune: cancelled (dictation started)")
                bus.publish("tune", progress=0.0, message="Paused while you dictate.", done=True,
                            improved=False, auto=True, cancelled=True)
            elif isinstance(res, Exception):
                self.log(f"auto-tune: failed: {res!r}")
                bus.publish("tune", progress=0.0, message=f"Tune-up failed: {res}", done=True,
                            improved=False, auto=True)
            else:
                self.log(f"auto-tune: {res.message}")
                bus.publish("tune", progress=1.0, message=res.message, done=True,
                            improved=bool(res.improved), auto=True)
            bus.publish("learn", **{k: v for k, v in summary().items() if k != "disclosure"})
        try:
            adapter.tune(self.app, on_progress=prog, on_done=done, trigger="auto")
        except RuntimeError as e:          # a manual one started meanwhile
            self.running = False
            self.last_reason = str(e)
            return False
        return True


def start_auto(app, log=None) -> AutoTuner:
    return AutoTuner(app, log=log).start()


def on_dictation_start() -> None:
    """App hook: a dictation began (resets idle, cancels a running automatic tune-up)."""
    if _auto is not None:
        _auto.on_dictation_start()
