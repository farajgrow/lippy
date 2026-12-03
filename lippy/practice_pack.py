"""Personalised practice packs: ~30 short sentences full of the user's own words, recorded in the
tune-up recorder (local only) so the next tune-up learns the words Lippy gets wrong for them.

    from lippy import practice_pack
    pack = practice_pack.build(n=30)          # -> [contrib.Sentence], offline unless use_claude
    practice_pack.open_recorder(app)          # build + open the recorder on it (main thread)

Where the words come from (target_words()), strongest signal first:
  1. words the lip model gets wrong: learned corrections (lippy/memory.py, "heard" -> "meant")
     and pasted history items where the final text differs from the raw lip reading;
  2. the user's own dictionary (dictionary.txt) and phrases (phrases.yaml) additions;
  3. frequent distinctive words in their pasted history (no stopwords, 4+ letters).
How sentences are made (3-10 words, mouthable: no digits or code-like tokens):
  * the user's own past pasted sentences that are short and clean, preferring ones with target words;
  * optionally ONE call to a small Claude model writing natural sentences around the target words
    (use_claude; falls back silently);
  * offline templates around the remaining target words.
  A third of the pack is the base set for the user's writing profile (settings "writing_profile":
  "code" -> data/prompts/tune_engineering.yaml, "general" -> tune_general.yaml, "both"), falling back to
  data/prompts/sentences.yaml groups when those files aren't there. Duplicates and sentences already
  practised are dropped.

Recordings go to <USER_DATA_DIR>/learn/practice/<spk-id>/clips/ (contrib layout, consent_version
"local-only", never exported); lippy/learn.py adds them to the tune-up's training pool.
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Callable, Iterable, Optional

from lippy import config

MIN_WORDS, MAX_WORDS = 3, 10
DEFAULT_N = 30
BASE_SHARE = 1 / 3                       # of the pack from the writing-profile base set
CONDITION = "silent_natural"             # one take per sentence, mouthed the way you dictate
CLAUDE_MODEL = "claude-haiku-5-5"        # small and cheap; one call per pack
CLAUDE_MAX_TOKENS = 1200
PROFILE_FILES = {"code": ("tune_engineering.yaml",), "general": ("tune_general.yaml",),
                 "both": ("tune_engineering.yaml", "tune_general.yaml")}
PROFILE_GROUPS = {"code": ("engineer",), "general": ("general",), "both": ("engineer", "general")}

STOPWORDS = frozenset("""
a about above after again against all also am an and any are aren't as at be because been before
being below between both but by can can't cannot could couldn't did didn't do does doesn't doing
don't down during each few for from further get got had hadn't has hasn't have haven't having he
he'd he'll he's her here here's hers herself him himself his how how's i i'd i'll i'm i've if in
into is isn't it it's its itself just let's like me more most much mustn't my myself no nor not
now of off ok okay on once only or other ought our ours ourselves out over own please really same
shan't she she'd she'll she's should shouldn't so some such than thank thanks that that's the
their theirs them themselves then there there's these they they'd they'll they're they've this
those through to too under until up very was wasn't we we'd we'll we're we've were weren't what
what's when when's where where's which while who who's whom why why's will with won't would
wouldn't yeah yes you you'd you'll you're you've your yours yourself yourselves going want need
know think make see look one two also well back still even way new good great sure right thing
things maybe actually something
""".split())

TEMPLATES = {
    "code": [
        "can you check the {w} again", "open the {w} file for me", "the {w} test is failing",
        "please update the {w} now", "let's refactor the {w} later", "why is {w} so slow",
        "add a comment about {w}", "rename {w} to something clearer", "we should remove {w}",
    ],
    "general": [
        "did you see the {w} today", "i'll send the {w} later", "let's talk about {w} tomorrow",
        "thanks for the {w} update", "can we move {w} to friday", "i really like the {w}",
        "what do you think about {w}", "the {w} looks good to me", "please share the {w} with me",
    ],
}

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z']*")


# ------------------------------------------------------------------------- inputs
def _history_items() -> list[dict]:
    try:
        from lippy import history
        return [d for d in history.all_items() if d.get("status") == "pasted"]
    except Exception:  # noqa: BLE001
        return []


def _user_dictionary() -> list[str]:
    p = Path(config.USER_DICTIONARY_FILE)
    try:
        return [ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    except OSError:
        return []


def _user_phrases() -> list[str]:
    p = Path(config.USER_PHRASES_FILE)
    try:
        import yaml
        d = yaml.safe_load(p.read_text()) or {}
        return [str(v) for v in d.values()] if isinstance(d, dict) else []
    except Exception:  # noqa: BLE001
        return []


def _corrections() -> list[tuple[str, str, int]]:
    try:
        from lippy import memory
        return memory.corrections()
    except Exception:  # noqa: BLE001
        return []


def mouthable(word: str) -> bool:
    """A plain word someone can mouth (letters, maybe an apostrophe)."""
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z']{1,24}", word or ""))


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text or "")


def missed_words(items: Iterable[dict]) -> collections.Counter:
    """Words in the pasted text that the raw lip reading didn't have (the model missed them)."""
    c: collections.Counter = collections.Counter()
    from lippy.memory import word_corrections
    for d in items:
        raw, final = d.get("raw") or "", d.get("text") or ""
        if not raw or not final:
            continue
        for _, dst in word_corrections(raw, final):
            for w in _words(dst):
                if mouthable(w) and w.lower() not in STOPWORDS:
                    c[w.lower()] += 2 if d.get("edited") else 1
    return c


def target_words(limit: int = 40, history_items: Optional[list[dict]] = None,
                 corrections: Optional[list] = None, dictionary: Optional[list[str]] = None,
                 phrases: Optional[list[str]] = None) -> list[str]:
    """The user's own words to practise, most important first (lower case, mouthable, unique)."""
    items = _history_items() if history_items is None else history_items
    corrections = _corrections() if corrections is None else corrections
    dictionary = _user_dictionary() if dictionary is None else dictionary
    phrases = _user_phrases() if phrases is None else phrases
    score: collections.Counter = collections.Counter()
    for _, meant, times in corrections:                       # 1. learned corrections
        for w in _words(meant):
            if mouthable(w) and w.lower() not in STOPWORDS:
                score[w.lower()] += 10 * max(1, int(times))
    for w, n in missed_words(items).items():                  # 1b. lip reading vs final text
        score[w] += 5 * n
    for term in dictionary + phrases:                         # 2. dictionary / phrases
        for w in _words(term):
            if mouthable(w) and w.lower() not in STOPWORDS and len(w) >= 3:
                score[w.lower()] += 4
    freq: collections.Counter = collections.Counter()         # 3. frequent distinctive words
    for d in items:
        for w in _words(d.get("text") or ""):
            lw = w.lower()
            if mouthable(w) and lw not in STOPWORDS and len(lw) >= 4:
                freq[lw] += 1
    for w, n in freq.items():
        if n >= 2:
            score[w] += n
    return [w for w, _ in score.most_common(limit)]


# ---------------------------------------------------------------------- sentences
def clean_sentence(text: str) -> Optional[str]:
    """Normalised (lower case, no punctuation) if 3-10 mouthable words, else None."""
    from lippy.learn import label_from_text
    label = label_from_text(text)
    if label is None:
        return None
    n = len(label.split())
    return label if MIN_WORDS <= n <= MAX_WORDS else None


def own_sentences(items: Iterable[dict], targets: Iterable[str] = ()) -> list[str]:
    """The user's short, clean pasted sentences; ones with target words first, newest first."""
    targets = set(targets)
    seen, hit, rest = set(), [], []
    for d in sorted(items, key=lambda d: float(d.get("t") or 0), reverse=True):
        s = clean_sentence(d.get("text") or "")
        if not s or s in seen:
            continue
        seen.add(s)
        (hit if targets & set(s.split()) else rest).append(s)
    return hit + rest


def templated(words: Iterable[str], profile: str = "both", seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    pool = TEMPLATES["code"] + TEMPLATES["general"] if profile == "both" else \
        TEMPLATES.get(profile, TEMPLATES["general"])
    out = []
    for i, w in enumerate(words):
        t = pool[(i + rng.randrange(len(pool))) % len(pool)]
        s = clean_sentence(t.format(w=w))
        if s:
            out.append(s)
    return out


def claude_sentences(words: list[str], n: int, profile: str = "both", client=None,
                     model: str = CLAUDE_MODEL) -> list[str]:
    """One small-model call: natural sentences using the words. [] on any failure / no key."""
    if not words or n <= 0:
        return []
    try:
        if client is None:
            from lippy import cleanup
            client = cleanup._get_client()
        kind = {"code": "a software engineer would dictate to an AI coding tool or in Slack",
                "general": "someone would dictate in everyday messages and emails"}.get(
            profile, "someone would dictate at work, in messages or to an AI coding tool")
        prompt = (f"Write {n} short, natural sentences that {kind}. Each sentence: 3 to 10 plain "
                  "spoken words, no digits, no symbols, no code. Use these words, one or two per "
                  f"sentence, each at least once: {', '.join(words)}.\n"
                  'Reply with only a JSON array of strings.')
        msg = client.messages.create(model=model, max_tokens=CLAUDE_MAX_TOKENS,
                                     messages=[{"role": "user", "content": prompt}])
        text = "".join(getattr(b, "text", "") for b in msg.content)
        m = re.search(r"\[.*\]", text, re.S)
        arr = json.loads(m.group(0)) if m else []
        return [s for s in (clean_sentence(str(x)) for x in arr if isinstance(x, str)) if s]
    except Exception as e:  # noqa: BLE001
        print(f"[practice] Claude sentences unavailable ({type(e).__name__}); using templates",
              file=sys.stderr)
        return []


def profile() -> str:
    try:
        from lippy import settings
        p = str(settings.get("writing_profile", "both") or "both")
    except Exception:  # noqa: BLE001
        p = "both"
    return p if p in PROFILE_FILES else "both"


def base_sentences(prof: str = "both", prompts_dir: Optional[Path] = None) -> list[str]:
    """The writing profile's base set (the setup's tune_*.yaml), else sentences.yaml by group."""
    from lippy import contrib
    d = Path(prompts_dir or (config.DATA_DIR / "prompts"))
    out: list[str] = []
    for name in PROFILE_FILES.get(prof, PROFILE_FILES["both"]):
        p = d / name
        if p.exists():
            try:
                out += [s.text for s in contrib.load_sentences(p)]
            except Exception as e:  # noqa: BLE001
                print(f"[practice] can't read {p.name}: {e!r}", file=sys.stderr)
    if not out:
        p = d / "sentences.yaml"
        if p.exists():
            try:
                groups = PROFILE_GROUPS.get(prof, PROFILE_GROUPS["both"])
                out = [s.text for s in contrib.load_sentences(p) if s.group in groups]
            except Exception:  # noqa: BLE001
                out = []
    return [s for s in (clean_sentence(t) for t in out) if s]


def _interleave(*lists: list[str]) -> list[str]:
    out = []
    for i in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if i < len(x):
                out.append(x[i])
    return out


def sentence_id(text: str) -> str:
    return "pp_" + hashlib.sha1(text.encode()).hexdigest()[:10]


def recorded_texts(root: Optional[Path] = None) -> set[str]:
    """Sentences already recorded in earlier practice packs."""
    from lippy import learn
    root = Path(root or learn.practice_dir())
    out = set()
    if root.is_dir():
        for js in root.rglob("clips/*.json"):
            try:
                t = json.loads(js.read_text()).get("text")
                if t:
                    out.add(str(t))
            except (OSError, ValueError):
                pass
    return out


def build(n: int = DEFAULT_N, use_claude: bool = False, seed: int = 0, prof: Optional[str] = None,
          history_items: Optional[list[dict]] = None, corrections: Optional[list] = None,
          dictionary: Optional[list[str]] = None, phrases: Optional[list[str]] = None,
          prompts_dir: Optional[Path] = None, exclude: Optional[Iterable[str]] = None,
          client=None):
    """A practice pack: up to n contrib.Sentence (ids "pp_<hash>"), personal first, interleaved
    with the profile's base set. Offline unless use_claude (one call, small model)."""
    from lippy.contrib import Sentence
    prof = prof or profile()
    items = _history_items() if history_items is None else history_items
    targets = target_words(history_items=items, corrections=corrections, dictionary=dictionary,
                           phrases=phrases)
    excl = set(recorded_texts() if exclude is None else exclude)
    n_base = int(round(n * BASE_SHARE))
    n_personal = n - n_base

    personal: list[str] = []
    seen = set(excl)

    def add(cands: Iterable[str], cap: int) -> None:
        for s in cands:
            if len(personal) >= cap:
                return
            if s and s not in seen:
                seen.add(s)
                personal.append(s)

    own = own_sentences(items, targets)
    covered = set()
    add([s for s in own if set(s.split()) & set(targets)], n_personal // 2)
    for s in personal:
        covered |= set(s.split())
    left = [w for w in targets if w not in covered]
    if use_claude and left and len(personal) < n_personal:
        add(claude_sentences(left[:20], n_personal - len(personal), prof, client=client), n_personal)
        for s in personal:
            covered |= set(s.split())
        left = [w for w in targets if w not in covered]
    add(templated(left, prof, seed), n_personal)
    add(own, n_personal)                         # any other clean sentences of theirs

    base = [s for s in base_sentences(prof, prompts_dir) if s not in seen]
    random.Random(seed).shuffle(base)
    base = base[:max(n_base, n - len(personal))]
    texts = _interleave(personal, base)[:n]
    return [Sentence(id=sentence_id(t), text=t, group="practice") for t in texts]


# ---------------------------------------------------------------------- recorder
def make_session(sentences: list, root: Optional[Path] = None):
    """A local recorder Session on its own speaker dir under learn/practice/, planned with the
    pack (one silent, natural take per sentence)."""
    from lippy import contrib, learn
    from lippy.recorder import Session
    root = Path(root or learn.practice_dir())
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    spk = contrib.ensure_local_speaker(root)
    done = contrib.done_stems(spk, root)
    items = [contrib.PlanItem(s.id, s.text, CONDITION) for s in sentences]
    items = [i for i in items if i.stem not in done]
    contrib.save_plan(spk, items, root)
    s = Session(root=root, sentences=sentences, speaker_id=spk, local=True,
                n_sentences=max(1, len(sentences)))
    s.title = "Practice my words"
    s.intro = ("1.  A sentence made from your own words appears: words Lippy has misread for you, "
               "your dictionary, and things you often write.\n\n"
               "2.  Mouth it silently, the way you dictate. Hold Space (or click Record) while you "
               "mouth it and let go when you finish, or tap Space to start and again to stop.\n\n"
               "3.  If your face was missed or your lips barely moved, you'll be asked to redo it.\n\n"
               "4.  About 5 minutes. Only the 96×96 mouth pictures are kept, on this Mac. Lippy uses "
               "them the next time it tunes itself.")
    s.done_note = ("They stay on this Mac. Lippy uses them the next time it tunes itself "
                   "(automatically when your Mac is plugged in and idle), or open Settings → Advanced "
                   "and click Tune Now.")
    return s


def open_recorder(app, n: int = DEFAULT_N, use_claude: Optional[bool] = None,
                  on_error: Optional[Callable[[str], None]] = None) -> None:
    """Build a pack (off the main thread when it may call Claude) and open the recorder on it.
    Call on the main thread."""
    from PyObjCTools import AppHelper

    def show(pack) -> None:
        from lippy import recorder
        if not pack:
            if on_error:
                on_error("Nothing to practise yet: dictate a little first.")
            return
        recorder.show(app, session=make_session(pack))

    if use_claude is None:
        use_claude = _has_key()
    if not use_claude:
        show(build(n))
        return

    import threading

    def work():
        pack = build(n, use_claude=True)
        AppHelper.callAfter(show, pack)
    threading.Thread(target=work, name="lippy-practice", daemon=True).start()


def _has_key() -> bool:
    try:
        from lippy import keystore
        return bool(keystore.has_api_key())
    except Exception:  # noqa: BLE001
        return False
