"""Snap lip-reading guesses to a known phrase (load_phrases: data/phrases.yaml + org + extras).

Each hypothesis is compared against every phrase two ways and the higher score wins:
  1. plain:  rapidfuzz ratio on normalised text (lower-case, no punctuation);
  2. viseme: the same ratio after folding letters into viseme classes, so guesses that differ
     only by sounds that look identical on the lips (p/b/m, f/v, t/d/n/s/z/l, k/g, ...) still
     match. The folded score is slightly discounted because folding also makes unrelated
     phrases collide more.
Better-ranked hypotheses get a small bonus (lower ranks a small penalty).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml
from rapidfuzz import fuzz

from lippy import config
from lippy.types import Hypothesis, PhraseMatch

# --- tunables (module constants; config.py is shared and frozen) ------------
RANK_PENALTY = 0.006          # score multiplier drops by this per rank (rank 9 -> x0.946)
VISEME_DISCOUNT = 0.96        # folded-score multiplier (folding inflates collisions)
SHORT_PHRASE_CHARS = 12       # phrases shorter than this (normalised) ...
SHORT_PHRASE_MIN_SCORE = 90.0  # ... need at least this score to snap, and use plain score only
MAX_HYPS = 10

_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
_WS_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lower-case, drop apostrophes and punctuation, collapse whitespace."""
    t = text.lower().replace("'", "").replace("’", "")
    t = _PUNCT_RE.sub(" ", t)
    return _WS_RE.sub(" ", t).strip()


# Orthographic viseme folding. Digraphs first, then single letters.
_DIGRAPHS = [
    ("tch", "J"), ("ch", "J"), ("sh", "J"), ("th", "H"), ("ph", "F"),
    ("ck", "K"), ("qu", "KW"), ("ng", "K"), ("wh", "W"),
]
_LETTERS = {
    "p": "P", "b": "P", "m": "P",             # bilabials: lips closed
    "f": "F", "v": "F",                       # labiodentals: teeth on lip
    "t": "T", "d": "T", "n": "T", "s": "T", "z": "T", "l": "T",  # tongue, lips neutral
    "k": "K", "g": "K", "c": "K", "q": "K", "x": "K",            # back of mouth
    "j": "J",
    "w": "W", "r": "W",                       # rounded approximants
    "a": "A", "e": "A", "i": "A", "y": "A",   # spread / open vowels
    "o": "O", "u": "O",                       # rounded vowels
    "h": "",                                  # invisible
}


def _fold_word(word: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(word):
        for dg, cls in _DIGRAPHS:
            if word.startswith(dg, i):
                out.append(cls)
                i += len(dg)
                break
        else:
            ch = word[i]
            out.append(_LETTERS.get(ch, ch))
            i += 1
    folded = "".join(out)
    # collapse runs of the same class ("ss" -> "T", "ee" -> "A")
    return re.sub(r"(.)\1+", r"\1", folded)


def viseme_fold(text: str) -> str:
    """Map normalised text to viseme classes, word by word."""
    return " ".join(w for w in (_fold_word(w) for w in normalize(text).split()) if w)


def load_phrases(path=None) -> dict[str, str]:
    """The active known-phrase set, id -> canonical text. With `path`, only that file.

    Otherwise, merged in this order (later ids win):
      1. config.PHRASES_FILE (shipped general engineering prompts),
      2. the org profile's phrases (lippy/org.py),
      3. config.AIRPODS_PHRASES, only when config.AIRPODS_ENABLED (ids shared with subvox),
      4. config.DEMO_PHRASES_FILE, only when config.DEMO_MODE (--demo / LIPPY_DEMO=1),
      5. the user's own config.USER_PHRASES_FILE (user data dir),
      6. the user's snippet triggers, ids "snippet:<id>" (lippy/snippets.py; trigger text only,
         the body is expanded later in fusion.decide).
    Missing files count as empty.
    """
    if path is not None:
        return dict(_load_cached(str(path)))
    out = dict(_load_cached(str(config.PHRASES_FILE)))
    try:
        from lippy.org import load_org
        out.update(load_org().phrases)
    except Exception:  # noqa: BLE001
        pass
    if config.AIRPODS_ENABLED:
        out.update(config.AIRPODS_PHRASES)
    if config.DEMO_MODE:
        out.update(_load_cached(str(config.DEMO_PHRASES_FILE)))
    user = Path(config.USER_PHRASES_FILE)
    if user.exists():
        try:
            out.update({str(k): str(v) for k, v in (yaml.safe_load(user.read_text()) or {}).items()})
        except Exception:  # noqa: BLE001  (a broken user file must not break snapping)
            pass
    # Snippets: trigger phrases (lippy/snippets.py caches on the file's mtime/size).
    try:
        from lippy import snippets
        out.update(snippets.as_phrases())
    except Exception:  # noqa: BLE001
        pass
    return out


@lru_cache(maxsize=16)
def _load_cached(path: str) -> tuple[tuple[str, str], ...]:
    p = Path(path)
    if not p.exists():
        return ()
    data = yaml.safe_load(p.read_text()) or {}
    if not isinstance(data, dict):
        return ()
    return tuple((str(k), str(v)) for k, v in data.items())


def score_pair(hyp_text: str, phrase_text: str) -> float:
    """Similarity 0..100 between one guess and one phrase (max of plain and viseme)."""
    a, b = normalize(hyp_text), normalize(phrase_text)
    if not a or not b:
        return 0.0
    plain = fuzz.ratio(a, b)
    if len(b) < SHORT_PHRASE_CHARS:
        return plain  # folding makes short phrases collide ("top" == "stop")
    folded = fuzz.ratio(viseme_fold(a), viseme_fold(b)) * VISEME_DISCOUNT
    return max(plain, folded)


def snap(hyps: list[Hypothesis], phrases: dict[str, str] | None = None,
         threshold: float = config.SNAP_THRESHOLD) -> PhraseMatch | None:
    """Best known phrase matching any of the ranked guesses, or None if nothing clears the bar."""
    if not hyps:
        return None
    if phrases is None:
        phrases = load_phrases()
    if not phrases:
        return None

    best: PhraseMatch | None = None
    for rank, h in enumerate(hyps[:MAX_HYPS]):
        weight = 1.0 - RANK_PENALTY * rank
        for pid, ptext in phrases.items():
            s = score_pair(h.text, ptext) * weight
            if best is None or s > best.score:
                best = PhraseMatch(phrase_id=pid, text=ptext, score=round(s, 2))

    if best is None:
        return None
    need = threshold
    if len(normalize(best.text)) < SHORT_PHRASE_CHARS:
        need = max(threshold, SHORT_PHRASE_MIN_SCORE)
    return best if best.score >= need else None
