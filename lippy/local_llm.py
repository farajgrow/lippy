"""Offline cleanup: a small local language model in place of Claude, so Lippy works with no key.

    local_llm.engine()            -> "claude" | "local" | None   (which repair step to use now)
    local_llm.installed()         -> True once the chosen local model is fully downloaded
    local_llm.download(progress)  -> downloads it (resumable), returns its folder
    local_llm.clean(hyps, ctx, level, airpods_hint=None, on_text=None) -> CleanResult (source "local")
    local_llm.warm()              -> load the model and pre-fill the prompt cache in the background

Why a text model and not Whisper: Whisper turns audio into text, which would need the microphone.
Lippy never uses it. The step this replaces is a text job (turn the lip model's rough guesses into
the sentence that was mouthed), so it needs a small instruction-following text model.

How it runs: Apple's MLX (mlx-lm) on the Mac's GPU. The model is downloaded once from Hugging Face
(pinned revision) into <user data>/models/local/<name>, and nothing is sent anywhere: video and
text both stay on the Mac. It is less accurate than Claude; Claude stays the default when a key is
set (setting "cleanup_engine": "auto").

Speed: the prompt is the same long system prompt Claude gets (homophenes, known phrases,
dictionary). Its key-value cache is kept between dictations and only the part after the longest
shared prefix is processed again, so after the first dictation only the short user message is new.

Threading: MLX work (load, prefill, generate) runs on one dedicated thread, because MLX streams
belong to the thread that created them. clean() hands the job to that thread and waits.

Settings (lippy/settings.py):
    "cleanup_engine": "auto" | "claude" | "local"   auto = Claude if there's a key, else local
    "local_model":    "standard"                    see MODELS (room for more later)
"""
from __future__ import annotations

import json
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from lippy import config
from lippy.types import CleanResult, CleanupLevel, Hypothesis, PhraseMatch


@dataclass(frozen=True)
class LocalModel:
    key: str
    label: str
    repo: str
    revision: str          # pinned commit: the same files for everyone, never a silent change
    size_bytes: int
    licence: str


MODELS: dict[str, LocalModel] = {
    # Follows the JSON format reliably; ~1.2-2.2 s per dictation on Apple Silicon (prompt cached).
    "standard": LocalModel("standard", "Standard (2.3 GB)",
                           "mlx-community/Qwen3-4B-Instruct-2507-4bit",
                           "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b", 2_280_000_000, "Apache-2.0"),
    # Smaller models were tried and rejected: Qwen3-1.7B got 1 of 6 test sentences right (this one
    # 3 of 6, plus 2 near misses), barely better than the raw lip reading.
}
DEFAULT_MODEL = "standard"
ENGINES = ("auto", "claude", "local")

MAX_TOKENS = 200            # a JSON object around one sentence
LONG_MAX_TOKENS = 700       # long dictations (several pieces)
COMPLETE_MARKER = ".lippy-complete"
LOCAL_DIR = config.USER_MODELS_DIR / "local"

# Added to the shared system prompt: Claude gets a JSON schema from the API, a local model only
# gets words, so spell out the exact shape.
_FORMAT = """

Answer format
- Reply with ONE JSON object and nothing else (no markdown fence, no explanation):
{"text": "...", "confidence": 0.0, "matched_phrase": "", "notes": "...", "alternatives": []}"""


# --------------------------------------------------------------------------- settings / state
def _setting(key: str, default):
    try:
        from lippy import settings
        return settings.get(key, default)
    except Exception:  # noqa: BLE001
        return default


def chosen() -> LocalModel:
    return MODELS.get(str(_setting("local_model", DEFAULT_MODEL)), MODELS[DEFAULT_MODEL])


def model_dir(m: LocalModel | None = None) -> Path:
    return LOCAL_DIR / (m or chosen()).key


def installed(m: LocalModel | None = None) -> bool:
    return (model_dir(m) / COMPLETE_MARKER).exists()


def runtime_available() -> bool:
    """mlx-lm can be imported (Apple Silicon, and the package is in the app)."""
    try:
        import mlx_lm  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _has_claude_access() -> bool:
    try:
        from lippy import keystore
        if keystore.has_api_key():
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        from lippy import account
        return bool(account.use_proxy())
    except Exception:  # noqa: BLE001
        return False


def engine(has_claude: bool | None = None, local_ready: bool | None = None) -> Optional[str]:
    """Which repair step a dictation uses now: "claude", "local", or None (neither is set up)."""
    pref = str(_setting("cleanup_engine", "auto"))
    if has_claude is None:
        has_claude = _has_claude_access()
    if local_ready is None:
        local_ready = installed()
    if pref == "claude":
        return "claude" if has_claude else None
    if pref == "local":
        return "local" if local_ready else None
    return "claude" if has_claude else ("local" if local_ready else None)


# --------------------------------------------------------------------------- download
_dl_lock = threading.Lock()
_dl_progress: Optional[float] = None     # 0..1 while a download runs, else None
_dl_error: str = ""


def download_progress() -> Optional[float]:
    return _dl_progress


def download_error() -> str:
    return _dl_error


def _dir_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def download(progress: Callable[[float], None] | None = None, m: LocalModel | None = None) -> Path:
    """Download the model (resumable: huggingface_hub keeps partial files), mark it complete.
    progress(fraction) is called about twice a second. Raises on failure (and keeps the error in
    download_error()). Only one download runs at a time."""
    global _dl_progress, _dl_error
    m = m or chosen()
    dest = model_dir(m)
    if installed(m):
        return dest
    if not _dl_lock.acquire(blocking=False):
        raise RuntimeError("a download is already running")
    stop = threading.Event()
    try:
        _dl_error = ""
        _dl_progress = 0.0
        dest.mkdir(parents=True, exist_ok=True)

        def poll():
            global _dl_progress
            while not stop.wait(0.5):
                frac = min(0.99, _dir_bytes(dest) / max(1, m.size_bytes))
                _dl_progress = frac
                if progress:
                    try:
                        progress(frac)
                    except Exception:  # noqa: BLE001
                        pass

        threading.Thread(target=poll, daemon=True, name="local-model-progress").start()
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=m.repo, revision=m.revision or None, local_dir=str(dest),
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        (dest / COMPLETE_MARKER).write_text(json.dumps({"repo": m.repo, "revision": m.revision,
                                                        "at": time.time()}))
        if progress:
            progress(1.0)
        return dest
    except Exception as e:
        _dl_error = f"{type(e).__name__}: {e}"
        raise
    finally:
        stop.set()
        _dl_progress = None
        _dl_lock.release()


def remove(m: LocalModel | None = None) -> None:
    """Delete the downloaded model (and unload it if it's the one in memory)."""
    m = m or chosen()
    if _runner.loaded_key == m.key:
        _runner.unload()
    shutil.rmtree(model_dir(m), ignore_errors=True)


# --------------------------------------------------------------------------- the model
class _Runner:
    """Holds the loaded model on its own thread, with a prompt cache reused across calls."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-llm")
        self.model = None
        self.tokenizer = None
        self.loaded_key: Optional[str] = None
        self._cache = None
        self._cached: list[int] = []      # tokens whose keys/values are in self._cache

    def submit(self, fn, *a, **kw):
        return self._pool.submit(fn, *a, **kw)

    # all methods below run on the pool's thread
    def ensure(self, m: LocalModel) -> None:
        if self.loaded_key == m.key and self.model is not None:
            return
        self.unload()
        from mlx_lm import load
        self.model, self.tokenizer = load(str(model_dir(m)))
        self.loaded_key = m.key

    def unload(self) -> None:
        self.model = self.tokenizer = self._cache = None
        self._cached = []
        self.loaded_key = None

    def prompt_tokens(self, system: str, user: str) -> list[int]:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kw = {"add_generation_prompt": True}
        try:   # Qwen3 hybrid models: answer directly, no <think> block
            return list(self.tokenizer.apply_chat_template(msgs, enable_thinking=False, **kw))
        except TypeError:
            return list(self.tokenizer.apply_chat_template(msgs, **kw))

    def generate(self, tokens: list[int], max_tokens: int, on_piece=None) -> str:
        from mlx_lm import stream_generate
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        # Reuse the cache for the longest shared prefix (the system prompt), process the rest.
        keep = _common_prefix(self._cached, tokens)
        if keep >= len(tokens):
            keep = len(tokens) - 1          # always feed at least one token
        if self._cache is None:
            self._cache, self._cached, keep = make_prompt_cache(self.model), [], 0
        else:
            extra = len(self._cached) - keep
            if extra > 0 and trim_prompt_cache(self._cache, extra) != extra:
                self._cache, self._cached, keep = make_prompt_cache(self.model), [], 0
        self._cached = list(tokens[:keep])
        out_ids: list[int] = []
        text = ""
        try:
            for r in stream_generate(self.model, self.tokenizer, tokens[keep:], max_tokens=max_tokens,
                                     sampler=make_sampler(temp=0.0), prompt_cache=self._cache):
                text += r.text
                out_ids.append(int(r.token))
                if on_piece:
                    on_piece(text)
        except Exception:
            self._cache, self._cached = None, []   # unknown cache state: start fresh next time
            raise
        self._cached = list(tokens) + out_ids
        return text


_runner = _Runner()


def _common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


# --------------------------------------------------------------------------- prompt / parse
def build_prompt(hyps: list[Hypothesis], ctx, level: CleanupLevel,
                 airpods_hint: PhraseMatch | None) -> tuple[str, str, bool]:
    """(system, user, long) built from the same pieces as the Claude request, so the local
    model gets the same homophene guide, known phrases, dictionary, calibration and memory."""
    from lippy import cleanup
    phrases = cleanup.cached_phrases()
    # Not the whole known-phrase list: a small model then forces unrelated sentences into it
    # ("fix the failing build on main" -> "Fix the type errors."). It gets only the closest known
    # phrase, with its similarity, in the user message (snap hint below).
    system = cleanup.build_static_system({}, cleanup.cached_dictionary())
    calib = cleanup.build_calibration_block(cleanup.cached_calibration())
    if calib:
        system += "\n\n" + calib
    personal = cleanup.cached_memory_block()
    if personal:
        system += "\n\n" + personal
    system += _FORMAT
    multi = bool(cleanup.pieces(hyps))
    snap_hint = None
    if not multi:
        try:
            from lippy.snap import snap
            snap_hint = snap(hyps, phrases, threshold=cleanup.SNAP_HINT_MIN_SCORE)
        except Exception:  # noqa: BLE001
            pass
    user = cleanup.build_user_message(hyps, ctx, level, airpods_hint, snap_hint)
    return system, user, multi


_OBJ_RE = re.compile(r"\{.*\}", re.S)


def parse_reply(reply: str) -> dict:
    """The JSON object in a local model's reply (tolerates a fence or stray words around it).
    Raises ValueError when there is none."""
    t = reply.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    m = _OBJ_RE.search(t)
    if not m:
        raise ValueError("no JSON object in the reply")
    data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    return data


def partial_text(buf: str) -> Optional[str]:
    """The "text" value so far, for streaming into the pill (same rule as Claude's)."""
    from lippy.cleanup import partial_text_field
    return partial_text_field(buf)


PHRASE_MIN_SCORE = 75.0   # a guess must be this similar (snap score, 0-100) to accept a phrase


def phrase_fits(hyps: list[Hypothesis], text: str) -> bool:
    """The local model's phrase pick is backed by the lip reading (it over-picks phrases)."""
    from lippy.snap import score_pair
    return any(score_pair(h.text, text) >= PHRASE_MIN_SCORE for h in hyps[:5])


# --------------------------------------------------------------------------- clean
def _fail(raw_best: str, t0: float, notes: str) -> CleanResult:
    return CleanResult(text="", confidence=0.0, matched_phrase=None, source="local",
                       raw_best=raw_best, latency_s=time.monotonic() - t0, notes=notes)


def clean(hyps: list[Hypothesis], ctx, level: CleanupLevel = CleanupLevel.LIGHT,
          airpods_hint: PhraseMatch | None = None, model: str | None = None,
          on_text: Callable[[str], None] | None = None, route: bool | None = None,
          runner: _Runner | None = None) -> CleanResult:
    """Same contract as cleanup.clean (model/route are accepted and ignored)."""
    from lippy import cleanup
    t0 = time.monotonic()
    raw_best = hyps[0].text if hyps else ""
    if not hyps and airpods_hint is None:
        return _fail(raw_best, t0, "no lip-reading guesses")
    m = chosen()
    if not installed(m):
        return _fail(raw_best, t0, "local model not downloaded")
    runner = runner or _runner
    try:
        system, user, multi = build_prompt(hyps, ctx, level, airpods_hint)
    except Exception as e:  # noqa: BLE001
        return _fail(raw_best, t0, f"local model setup error: {type(e).__name__}: {e}")

    last = [None]

    def on_piece(buf: str) -> None:
        if on_text is None:
            return
        shown = partial_text(buf)
        if shown is not None and shown != last[0]:
            last[0] = shown
            try:
                on_text(shown)
            except Exception:  # noqa: BLE001
                pass

    def job() -> str:
        runner.ensure(m)
        tokens = runner.prompt_tokens(system, user)
        return runner.generate(tokens, LONG_MAX_TOKENS if multi else MAX_TOKENS, on_piece)

    try:
        reply = runner.submit(job).result()
    except Exception as e:  # noqa: BLE001
        return _fail(raw_best, t0, f"local model error: {type(e).__name__}: {e}")

    try:
        data = parse_reply(reply)
        out_text = str(data.get("text", "")).strip()
        conf = min(1.0, max(0.0, float(data.get("confidence", 0.0))))
        matched = str(data.get("matched_phrase") or "") or None
        notes = str(data.get("notes", ""))
        alts = [str(a).strip() for a in (data.get("alternatives") or []) if str(a).strip()]
    except (ValueError, TypeError, AttributeError):
        # A small model sometimes breaks the format. Don't lose the dictation: show the lip
        # model's best reading as a preview (never auto-pasted).
        out_text = cleanup._tidy(raw_best)
        conf, matched, alts = config.MIN_CONFIDENCE_TO_PASTE, None, []
        notes = "local model reply unreadable; showing the lip reading"

    if conf < config.MIN_CONFIDENCE_TO_PASTE and cleanup.guess_agreement(hyps) >= cleanup.AGREEMENT_KEEP:
        out_text = out_text or cleanup._tidy(raw_best)
        conf = max(conf, cleanup.AGREEMENT_CONF)
        notes = (notes + " " if notes else "") + "(kept lip reading: guesses agree)"
    phrases = cleanup.cached_phrases()
    if multi:
        matched, alts = None, []
    if matched is not None:
        if matched in phrases and phrase_fits(hyps, phrases[matched]):
            out_text = phrases[matched]
        else:
            matched = None
    if on_text is not None:
        try:
            on_text(out_text)
        except Exception:  # noqa: BLE001
            pass
    alts = [a for a in dict.fromkeys(alts) if a.lower() != out_text.lower()][:1]
    res = CleanResult(text=out_text, confidence=conf, matched_phrase=matched, source="local",
                      raw_best=raw_best, latency_s=time.monotonic() - t0, notes=notes,
                      alternatives=alts)
    res.model = m.repo
    import sys
    print(f"[cleanup] local {m.key} total {res.latency_s:.2f}s", file=sys.stderr)
    return res


def warm() -> None:
    """Load the model and fill the prompt cache with the system prompt, off the main thread, so
    the first dictation isn't slow. Safe to call often; does nothing if not installed."""
    m = chosen()
    if not installed(m) or not runtime_available():
        return

    def job():
        _runner.ensure(m)
        if _runner._cached:
            return
        try:
            from lippy.types import AppContext, Style
            ctx = AppContext(app_name="", bundle_id="", style=Style.PROMPT)
            system, _, _ = build_prompt([Hypothesis(text="", score=0.0)], ctx, CleanupLevel.LIGHT, None)
            tokens = _runner.prompt_tokens(system, "")
            _runner.generate(tokens, 1)
        except Exception:  # noqa: BLE001
            pass

    _runner.submit(job)

