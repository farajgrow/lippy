"""Combine the camera lip-reading path with the optional extras (AirPods/subvox, Jev)."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Callable, Optional

from lippy import bus, config
from lippy.types import (AirpodsEvent, AppContext, CleanResult, CleanupLevel,
                          Hypothesis, PhraseMatch)

SNAP_STRONG_SCORE = 92.0   # camera-only snap this good skips Claude
MIN_FAST_WORDS = 2         # Jev fast path needs at least this many words (or a known phrase)
PICK_SNAP_SCORE = 88.0     # Jev pick this close to a known phrase becomes that phrase


def _phrases(phrases):
    if phrases is not None:
        return phrases
    try:
        from lippy.snap import load_phrases
        loaded = load_phrases()
        if loaded:
            return loaded
    except Exception:
        pass
    return dict(config.AIRPODS_PHRASES) if config.AIRPODS_ENABLED else {}


def _airpods_confident(ev: Optional[AirpodsEvent], phrases: dict[str, str]) -> bool:
    return (ev is not None and ev.label in phrases
            and ev.distance <= config.AIRPODS_MAX_DISTANCE
            and ev.margin >= config.AIRPODS_MIN_MARGIN)


def decide(hyps: list[Hypothesis], airpods: AirpodsEvent | None, ctx: AppContext,
           level: CleanupLevel = CleanupLevel.LIGHT, face_present: bool = True,
           clean_fn=None, snap_fn=None, phrases: dict[str, str] | None = None,
           on_text: Callable[[str], None] | None = None, judge=None) -> CleanResult:
    """judge: the Jev module (default lippy.judge, used when Jev is enabled and its key is set);
    False disables it. `airpods` is ignored unless config.AIRPODS_ENABLED.

    Snippets: whichever path resolved the utterance, a "snippet:<id>" match is expanded here
    (and only here) into the saved body; see _expand_snippet."""
    snap_box: list = []
    res = _decide(hyps, airpods, ctx, level, face_present, clean_fn, snap_fn, phrases, on_text,
                  judge, snap_box)
    return _expand_snippet(res, snap_box[0] if snap_box else None, on_text)


def _expand_snippet(res: CleanResult, snap_match: Optional[PhraseMatch], on_text) -> CleanResult:
    """Snippets (lippy/snippets.py): the trigger was matched, so paste the saved body instead.
    Sure (auto-paste) only when the camera snap itself matched this snippet at the strong
    threshold; otherwise a normal preview of the body with a "Snippet: <trigger>" note.
    raw_best keeps the lip guess; the trigger is in notes (and snippets.trigger_for)."""
    try:
        from lippy import snippets
        if not snippets.is_snippet(res.matched_phrase):
            return res
        body = snippets.expand(res.matched_phrase)
        trigger = snippets.trigger_for(res.matched_phrase) or res.text
    except Exception:  # noqa: BLE001
        return res
    if body is None:   # deleted since the phrase list was built: show the trigger, never auto-paste
        res.auto = False
        return res
    res.text = body
    res.alternatives = []   # alternatives are readings of the trigger, not of the body
    res.auto = bool(snap_match is not None and snap_match.phrase_id == res.matched_phrase
                    and snap_match.score >= SNAP_STRONG_SCORE)
    res.confidence = max(res.confidence, config.CONFIRM_BELOW)   # a preview, never "Did you mean"
    res.notes = f"Snippet: {trigger}" + (f" ({res.notes})" if res.notes else "")
    if on_text:
        on_text(body)
    return res


def _decide(hyps, airpods, ctx, level, face_present, clean_fn, snap_fn, phrases, on_text,
            judge, snap_box: list) -> CleanResult:
    t0 = time.monotonic()
    if not config.AIRPODS_ENABLED:
        airpods = None          # AirPods (subvox) integration is off: ignore any stray event
    phrases = _phrases(phrases)
    if clean_fn is None:
        clean_fn = _default_clean()
    if snap_fn is None:
        from lippy.snap import snap as snap_fn
    raw_best = hyps[0].text if hyps else ""

    snap_match: Optional[PhraseMatch] = None
    if hyps:
        try:
            snap_match = snap_fn(hyps, phrases)
        except Exception:
            snap_match = None
    snap_box.append(snap_match)   # for _expand_snippet

    confident = _airpods_confident(airpods, phrases)

    if confident:
        pid = airpods.label
        agrees = snap_match is not None and snap_match.phrase_id == pid
        if agrees or not face_present or not hyps:
            text = phrases[pid]
            if on_text:
                on_text(text)
            note = ("airpods+camera agree" if agrees else
                    "no face in frame" if not face_present else "no camera guess")
            return CleanResult(text=text, confidence=0.97 if agrees else 0.9,
                               matched_phrase=pid, source="airpods", raw_best=raw_best,
                               latency_s=time.monotonic() - t0, notes=note, auto=agrees)
        hint = PhraseMatch(phrase_id=pid, text=phrases[pid], score=100.0)
        res = _claude_with_jev(hyps, ctx, level, hint, on_text, clean_fn, phrases, airpods, judge)
        if res.source != "jev":
            res.source = "fusion"
        res.raw_best = raw_best
        res.latency_s = time.monotonic() - t0
        return res

    if (snap_match is not None and snap_match.score >= SNAP_STRONG_SCORE
            and (airpods is None or airpods.label == snap_match.phrase_id)):
        if on_text:
            on_text(snap_match.text)
        return CleanResult(text=snap_match.text, confidence=min(1.0, snap_match.score / 100.0),
                           matched_phrase=snap_match.phrase_id, source="snap",
                           raw_best=raw_best, latency_s=time.monotonic() - t0,
                           notes="strong camera match", auto=True)

    res = _claude_with_jev(hyps, ctx, level, None, on_text, clean_fn, phrases, airpods, judge)
    if res.source != "jev":
        res.source = "claude"
    res.raw_best = raw_best
    res.latency_s = time.monotonic() - t0
    return res


def _default_clean():
    """cleanup.clean (Claude), or local_llm.clean when the offline model is the engine now."""
    try:
        from lippy import local_llm
        if local_llm.engine() == "local":
            return local_llm.clean
    except Exception:  # noqa: BLE001
        pass
    from lippy.cleanup import clean
    return clean


def _load_judge(judge):
    if judge is False:
        return None
    if judge is None:
        if not config.JEV_ENABLED:   # optional extra: don't even import lippy.judge
            return None
        try:
            from lippy import judge as judge_mod
            judge = judge_mod
        except Exception:  # noqa: BLE001
            return None
    try:
        return judge if judge.available() else None
    except Exception:  # noqa: BLE001
        return None


def _claude_with_jev(hyps, ctx, level, hint, on_text, clean_fn, phrases, airpods, judge) -> CleanResult:
    """Race Jev (fast pick) against Claude (repair). A confident Jev pick wins; otherwise Claude's
    answer is used and Jev checks it to decide auto-paste vs preview."""
    jv = _load_judge(judge)
    if jv is None or not hyps:
        return clean_fn(hyps, ctx, level, airpods_hint=hint, on_text=on_text)

    jev_won = threading.Event()

    def gated(text: str) -> None:   # stop streaming Claude into the pill once Jev has won
        if on_text and not jev_won.is_set():
            on_text(text)

    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fusion")
    f_jev = pool.submit(jv.pick, hyps, ctx, phrases, airpods)
    f_claude = pool.submit(clean_fn, hyps, ctx, level, airpods_hint=hint, on_text=gated)
    try:
        try:
            jr = f_jev.result(timeout=config.JEV_WAIT_S)
        except FutureTimeout:
            jr = None
        except Exception:  # noqa: BLE001
            jr = None
        if jr is not None and jr.ok and jr.text and not jr.phrase_id:
            _snap_pick_to_phrase(jr, phrases)   # "Run their tests." -> known "Run the tests."
        accept = (jr is not None and jr.ok and jr.choice != jv.NONE_KEY and jr.text
                  and jr.confidence >= config.JEV_ACCEPT
                  # Never fast-path fragments like "I." / "Not." (junk guesses) unless a known phrase.
                  and (jr.phrase_id or len(jr.text.split()) >= MIN_FAST_WORDS))
        _publish_pick(jr, accept)
        if accept:
            jev_won.set()
            text = phrases.get(jr.phrase_id, jr.text) if jr.phrase_id else jr.text
            if on_text:
                on_text(text)
            return CleanResult(text=text, confidence=jr.confidence, matched_phrase=jr.phrase_id,
                               source="jev", latency_s=jr.latency_s, auto=True,
                               notes=f"Jev picked {jr.choice} at {jr.confidence:.2f}; Claude skipped")

        res = f_claude.result()
        if not res.text and jr is not None and jr.ok and jr.text and jr.choice != jv.NONE_KEY:
            # Claude failed or gave up, but Jev had a (less confident) pick: offer it in the preview.
            return CleanResult(text=jr.text, confidence=max(jr.confidence, config.MIN_CONFIDENCE_TO_PASTE),
                               matched_phrase=jr.phrase_id, source="jev", latency_s=jr.latency_s,
                               notes=f"Claude: {res.notes}; using Jev's pick ({jr.confidence:.2f})")
        if res.text and config.JEV_VERIFY:
            p, lat, err = jv.verify(hyps, ctx, res.text)
            bus.publish("judge", phase="verify", probability=p, latency_s=round(lat, 2), error=err,
                        text=res.text)
            if p is not None:
                res.notes = (res.notes + " " if res.notes else "") + f"(Jev check {p:.2f})"
                if p >= config.JEV_VERIFY_AUTO:
                    res.auto = True
        return res
    finally:
        pool.shutdown(wait=False)


def _snap_pick_to_phrase(jr, phrases: dict[str, str]) -> None:
    """If Jev's pick is a near-miss of a known phrase, use the exact phrase."""
    try:
        from lippy.snap import normalize, score_pair
        best = max(((score_pair(jr.text, t), pid) for pid, t in phrases.items()), default=(0.0, None))
        if best[1] and best[0] >= PICK_SNAP_SCORE and normalize(jr.text) != normalize(phrases[best[1]]):
            jr.phrase_id, jr.text = best[1], phrases[best[1]]
        elif best[1] and best[0] >= PICK_SNAP_SCORE:
            jr.phrase_id = best[1]
    except Exception:  # noqa: BLE001
        pass


def _publish_pick(jr, accepted: bool) -> None:
    if jr is None:
        bus.publish("judge", phase="pick", ok=False, error="timed out", accepted=False)
        return
    top = sorted(jr.probabilities.items(), key=lambda kv: -kv[1])[:5]
    bus.publish("judge", phase="pick", ok=jr.ok, choice=jr.choice, text=jr.text,
                confidence=round(jr.confidence, 3), latency_s=round(jr.latency_s, 2),
                accepted=bool(accepted), error=jr.error,
                options=[{"key": k, "text": jr.candidates.get(k, "none of these"), "p": round(v, 3)}
                         for k, v in top])
