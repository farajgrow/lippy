"""Shared data shapes. Every module talks to the others through these types.

Do not change field names without updating every user (grep the repo).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class AppState(str, Enum):
    IDLE = "idle"            # camera on, watching for the wake phrase
    LISTENING = "listening"  # recording the prompt
    THINKING = "thinking"    # lip model + Claude running
    PREVIEW = "preview"      # cleaned text shown, waiting for nod / shake / key
    CONFIRM = "confirm"      # unsure: "Did you mean...?" with alternatives, never auto-pasted
    SENT = "sent"            # pasted (brief flash, then back to IDLE)
    ERROR = "error"


class Style(str, Enum):
    PROMPT = "prompt"  # AI tools: keep close to raw, fix errors only
    CHAT = "chat"      # Slack, Messages: short and casual
    EMAIL = "email"    # Gmail, Outlook, Mail: polite full prose
    DOC = "doc"        # Docs, Word, Notion: formal prose


class CleanupLevel(str, Enum):
    LIGHT = "light"  # fix lip-reading errors, keep the user's words
    FULL = "full"    # rewrite into clean prose


@dataclass
class Frame:
    """One webcam frame after face tracking."""
    t: float                             # time.monotonic() seconds
    bgr: np.ndarray                      # full frame, HxWx3 uint8
    landmarks: Optional[np.ndarray]      # (468, 3) MediaPipe face mesh, normalised x,y,z; None if no face
    mouth: Optional[np.ndarray] = None   # 96x96 grayscale mouth crop (uint8), None if not computed


@dataclass
class Hypothesis:
    """One lip-reading guess from the beam search."""
    text: str      # lower-case words, no punctuation
    score: float   # model log-probability (higher is better)


@dataclass
class AirpodsEvent:
    """One recognised segment from the subvox app (UDP JSON)."""
    label: str          # phrase id, must match a key in data/phrases.yaml
    distance: float     # DTW distance to the best template (lower is better)
    margin: float       # gap to the runner-up (higher is more confident)
    t: float            # sender wall-clock time, time.time()
    received_at: float = 0.0  # receiver time.time()


@dataclass
class PhraseMatch:
    phrase_id: str
    text: str     # canonical phrase text, ready to paste
    score: float  # 0..100 fuzzy-match similarity


@dataclass
class ScreenContext:
    """On-screen text near where the result will be pasted (lippy/screen_context.py).
    Only used to disambiguate names / identifiers; never read from secure (password) fields."""
    title: str = ""          # focused window title, e.g. "app.py — lippy"
    selected: str = ""       # selected text in the focused element
    before_cursor: str = ""  # up to ~400 chars before the insertion point
    tab_title: str = ""      # active browser tab title (no URL)
    hint: str = ""           # app-specific parse of the title, e.g. "file app.py, project lippy"

    def is_empty(self) -> bool:
        return not (self.title or self.selected or self.before_cursor or self.tab_title or self.hint)


@dataclass
class AppContext:
    app_name: str            # e.g. "Terminal", "Slack"
    bundle_id: str           # e.g. "com.apple.Terminal"
    style: Style
    screen: Optional[ScreenContext] = None   # None = not collected / turned off in settings


@dataclass
class CleanResult:
    text: str                        # final text to paste ("" when not recovered)
    confidence: float                # 0..1
    matched_phrase: Optional[str]    # phrase id if it resolved to a known phrase
    source: str                      # "claude" | "snap" | "airpods" | "fusion"
    raw_best: str = ""               # top lip-reading guess, for the grey line in the pill
    latency_s: float = 0.0
    notes: str = ""                  # e.g. why confidence is low
    auto: bool = False               # sure enough to paste without the preview (Jev / AirPods)
    alternatives: list = field(default_factory=list)   # other plausible readings, most likely first
    model: str = ""                  # Claude model that answered (after smart routing)
    timing: dict = field(default_factory=dict)   # e.g. {"ttft_s": .., "claude_s": ..}
    usage: dict = field(default_factory=dict)    # input/output/cache_read/cache_creation tokens


@dataclass
class Utterance:
    """Everything captured between start and stop."""
    frames: list[Frame] = field(default_factory=list)
    started_at: float = 0.0
    ended_at: float = 0.0
    trigger: str = "key"   # "wake" | "key" | "click" | "toggle"
    long: Optional[object] = None   # lippy.longform.LongDictation following this recording
