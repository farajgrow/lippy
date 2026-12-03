"""Jev (TypeSafe AI "System One") as a fast judge in front of Claude.

Jev cannot write text; it answers typed questions with calibrated probabilities. We use it two ways:

  pick()    "Which of these candidates is what the speaker mouthed?"  (choice + "none")
            Confident pick -> paste it, no Claude call (the fast path, ~0.1-0.5 s).
  verify()  "Is Claude's text consistent with the lip-reading guesses?"  (yes/no probability)
            High -> safe to auto-paste. Low -> show the preview.

Candidates are built without any model call: the lip model's guesses (tidied, deduplicated),
the closest known phrases by lip shape, and the AirPods phrase if subvox heard one.

Optional extra: off unless LIPPY_JEV=1 (config.JEV_ENABLED), and needs
`pip install -r requirements-extras.txt` (typesafe-sdk). typesafe_sdk is imported only inside the
calls below, so nothing loads it while Jev is off.
Key: TYPESAFE_API_KEY (menu bar "Jev (TypeSafe) key…", shown only when Jev is on; stored in
~/.config/lippy/env).
Never raises: on any problem returns a JudgeResult with ok=False and the error in `error`.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from lippy import config
from lippy.types import AirpodsEvent, AppContext, Hypothesis

NONE_KEY = "none"
MAX_HYP_CANDIDATES = 6       # lip-model guesses offered as options
MAX_PHRASE_CANDIDATES = 2    # closest known phrases offered as options
PHRASE_MIN_SCORE = 55.0      # only offer known phrases at least this similar (snap.score_pair, 0-100)
STATE_GUESSES = 10           # guesses shown to Jev as evidence

_client = None
_client_lock = threading.Lock()


@dataclass
class JudgeResult:
    ok: bool
    choice: str = ""                     # candidate key, or "none"
    text: str = ""                       # candidate text ("" for none)
    confidence: float = 0.0
    probabilities: dict = field(default_factory=dict)   # key -> probability
    latency_s: float = 0.0
    error: str = ""
    candidates: dict = field(default_factory=dict)      # key -> text
    phrase_id: Optional[str] = None      # set when the pick is a known phrase


def available() -> bool:
    if not config.JEV_ENABLED or not os.environ.get("TYPESAFE_API_KEY", "").strip():
        return False
    try:
        import typesafe_sdk  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def _get_client():
    global _client
    with _client_lock:
        if _client is None:
            from typesafe_sdk import RetryPolicy, TypeSafeClient
            # One quick retry at most: a slow judge is worse than no judge (Claude runs in parallel).
            _client = TypeSafeClient(model=config.JEV_MODEL, timeout=config.JEV_TIMEOUT_S,
                                     retry=RetryPolicy(max_retries=1, backoff_initial=0.1, backoff_max=0.3))
        return _client


def reset_client() -> None:
    """Call after the API key changes."""
    global _client
    with _client_lock:
        _client = None


# ----------------------------------------------------------------- candidates
def tidy(text: str) -> str:
    t = " ".join(text.split())
    if not t:
        return t
    t = t[0].upper() + t[1:]
    t = re.sub(r"\bi\b", "I", t)
    t = re.sub(r"\bi'(m|ll|ve|d)\b", lambda m: "I'" + m.group(1), t)
    return t if t[-1] in ".?!" else t + "."


def build_candidates(hyps: list[Hypothesis], phrases: dict[str, str],
                     airpods_phrase_id: Optional[str] = None) -> tuple[dict[str, str], dict[str, str]]:
    """Returns (key -> text, key -> phrase_id for known-phrase candidates)."""
    from lippy.snap import normalize, score_pair

    cands: dict[str, str] = {}
    phrase_of: dict[str, str] = {}
    seen: set[str] = set()

    def add(text: str, pid: Optional[str] = None) -> None:
        norm = normalize(text)
        if not norm or norm in seen:
            if pid:  # same words as a guess: remember that the guess is a known phrase
                for k, v in cands.items():
                    if normalize(v) == norm:
                        cands[k] = text
                        phrase_of[k] = pid
            return
        seen.add(norm)
        key = f"c{len(cands) + 1}"
        cands[key] = text
        if pid:
            phrase_of[key] = pid

    if airpods_phrase_id and airpods_phrase_id in phrases:
        add(phrases[airpods_phrase_id], airpods_phrase_id)
    for h in hyps[:MAX_HYP_CANDIDATES]:
        add(tidy(h.text))
    if hyps and phrases:
        ranked = sorted(((max(score_pair(h.text, t) for h in hyps[:5]), pid, t)
                         for pid, t in phrases.items()), reverse=True)
        for score, pid, t in ranked[:MAX_PHRASE_CANDIDATES]:
            if score >= PHRASE_MIN_SCORE:
                add(t, pid)
    return cands, phrase_of


def _speaker() -> str:
    """The org profile's persona (lippy/org.py), plus the "may say anything" caveat."""
    try:
        from lippy.org import load_org
        persona = load_org().persona
    except Exception:  # noqa: BLE001
        from lippy.org import DEFAULT_PERSONA as persona
    return f"{persona} May say anything."


def _state(hyps: list[Hypothesis], ctx: AppContext, airpods_text: Optional[str],
           extra: Optional[dict] = None) -> dict:
    s = {
        "situation": ("A person silently mouthed words (no sound) at a webcam. A lip-reading model "
                      "produced ranked guesses. Lip reading confuses sounds that look alike on the "
                      "lips (p/b/m, f/v, t/d/n/s/z/l, k/g); small words are often dropped or "
                      "added. When several guesses agree, that reading is usually right."),
        "lip_reading_guesses": [{"rank": i + 1, "text": h.text, "score": round(h.score, 2)}
                                for i, h in enumerate(hyps[:STATE_GUESSES])],
        "typing_into": f"{ctx.app_name or 'unknown app'} ({ctx.style.value})",
        "speaker": _speaker(),
    }
    if airpods_text:
        s["airpods_jaw_sensor_heard"] = airpods_text
    if extra:
        s.update(extra)
    return s


# ---------------------------------------------------------------------- calls
def pick(hyps: list[Hypothesis], ctx: AppContext, phrases: dict[str, str],
         airpods: Optional[AirpodsEvent] = None) -> JudgeResult:
    t0 = time.monotonic()
    ap_id = airpods.label if airpods and airpods.label in phrases else None
    cands, phrase_of = build_candidates(hyps, phrases, ap_id)
    if not cands:
        return JudgeResult(ok=False, error="no candidates", latency_s=time.monotonic() - t0)
    criteria = {k: f"The speaker mouthed: {v}" for k, v in cands.items()}
    criteria[NONE_KEY] = ("None of the other options is what they mouthed; the words need "
                          "repairing from the guesses")
    try:
        from typesafe_sdk import Choice
        resp = _get_client().system_one(
            state=json.dumps(_state(hyps, ctx, phrases.get(ap_id) if ap_id else None)),
            questions={"said": Choice(
                instructions=("Which option is exactly what the speaker silently mouthed, word for "
                              "word (ignore punctuation and capitals)?"),
                criteria=criteria)},
        )
        ans = resp.answers["said"]
        choice = str(ans.choice)
        probs = {str(k): float(v) for k, v in dict(ans.probabilities).items()}
        conf = float(ans.confidence)
    except Exception as e:  # noqa: BLE001
        return JudgeResult(ok=False, error=f"{type(e).__name__}: {e}", candidates=cands,
                           latency_s=time.monotonic() - t0)
    return JudgeResult(ok=True, choice=choice, text=cands.get(choice, ""), confidence=conf,
                       probabilities=probs, latency_s=time.monotonic() - t0, candidates=cands,
                       phrase_id=phrase_of.get(choice))


def verify(hyps: list[Hypothesis], ctx: AppContext, text: str) -> tuple[Optional[float], float, str]:
    """P(text is what was mouthed). Returns (probability or None on error, latency_s, error)."""
    t0 = time.monotonic()
    try:
        from typesafe_sdk import Noul
        resp = _get_client().system_one(
            state=json.dumps(_state(hyps, ctx, None, {"proposed_text": text})),
            questions={"match": Noul(instructions=(
                "Is proposed_text what the speaker silently mouthed, consistent with the "
                "lip-reading guesses (allowing for look-alike lip shapes and small words), "
                "without adding content they did not mouth?"))},
        )
        return float(resp.answers["match"].noul), time.monotonic() - t0, ""
    except Exception as e:  # noqa: BLE001
        return None, time.monotonic() - t0, f"{type(e).__name__}: {e}"
