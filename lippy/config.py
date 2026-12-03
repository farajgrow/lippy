"""Central settings. Change values here, not inline in modules."""
from __future__ import annotations

import os
from pathlib import Path

# --- Locations ----------------------------------------------------------------
# ROOT is the repo checkout (dev) or Lippy.app/Contents/Resources/app (release build, read-only).
ROOT = Path(__file__).resolve().parent.parent
BUNDLE_INFO_FILE = ROOT / "lippy_bundle.json"   # written by tools/build_release.sh; absent in a checkout
IS_BUNDLE = BUNDLE_INFO_FILE.exists()
DATA_DIR = ROOT / "data"                        # shipped defaults (phrases.yaml, dictionary.txt): read-only
MODELS_DIR = ROOT / "models"                    # dev checkout only (models/ is git-ignored)
AUTO_AVSR_DIR = ROOT / "third_party" / "auto_avsr"

# Everything personal or downloaded lives outside the repo / bundle. LIPPY_DATA_DIR overrides it
# (tests point it at a temp dir). lippy/userdata.py creates it and migrates the old repo data/.
USER_DATA_DIR = Path(os.environ.get("LIPPY_DATA_DIR")
                     or Path.home() / "Library" / "Application Support" / "Lippy").expanduser()
USER_MODELS_DIR = USER_DATA_DIR / "models"
RECORDINGS_DIR = USER_DATA_DIR / "recordings"
ENV_FILE = USER_DATA_DIR / "env"                # API keys (KEY=VALUE, mode 0600); see keystore.py
LEGACY_ENV_FILE = Path.home() / ".config" / "lippy" / "env"

# --- Camera -----------------------------------------------------------------
CAMERA_INDEX = 0              # used when CAMERA_UNIQUE_ID is "" or not connected (LIPPY_CAMERA_INDEX)
CAMERA_UNIQUE_ID = ""         # AVCaptureDevice.uniqueID from Settings > Camera ("" = system default)
CAMERA_RESOLUTION = "auto"    # "auto" (1280x720 when the camera has it, else 640x480) | "640x480" | "1280x720"
FPS = 25                      # Auto-AVSR was trained on 25 fps video
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# --- Lip-reading model ------------------------------------------------------
VSR_CKPT_NAME = "vsr_trlrs2lrs3vox2avsp_base.pth"
USER_VSR_CKPT = USER_MODELS_DIR / VSR_CKPT_NAME   # where the app downloads it on first launch
# A dev checkout's models/ copy is used if present (no 1 GB re-download); else the user copy.
VSR_CKPT = USER_VSR_CKPT if USER_VSR_CKPT.exists() or not (MODELS_DIR / VSR_CKPT_NAME).exists() \
    else MODELS_DIR / VSR_CKPT_NAME
# First-launch download (lippy/model_download.py). Tried in order: our GitHub mirror of the unmodified
# file (github.com/farajgrow/lippy-models, so a launch rush doesn't hit Google Drive's daily quota),
# then the Auto-AVSR authors' own Google Drive link. The weights stay non-commercial research use
# only (MODEL_LICENSE.md); size + sha256 are checked whichever source served them.
# LIPPY_MODEL_URL (one URL, replaces both) / _SHA256 / _SIZE override these (self-hosting, tests).
VSR_CKPT_URL = os.environ.get("LIPPY_MODEL_URL") or (
    "https://drive.usercontent.google.com/download?id=1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_"
    "&export=download&confirm=t")
VSR_CKPT_MIRROR_URL = ("https://github.com/farajgrow/lippy-models/releases/download/vsr-base-v1/"
                       "vsr_trlrs2lrs3vox2avsp_base.pth")
VSR_CKPT_URLS = ([VSR_CKPT_URL] if os.environ.get("LIPPY_MODEL_URL")
                 else [VSR_CKPT_MIRROR_URL, VSR_CKPT_URL])
VSR_CKPT_SHA256 = os.environ.get("LIPPY_MODEL_SHA256") or \
    "fbf7cd70ff1c0e694b3030fb779dbb4570f04e4b841d62f9296c229e94878ddb"
VSR_CKPT_SIZE = int(os.environ.get("LIPPY_MODEL_SIZE") or 1001892616)
# Beam sweep, 36 labelled clips (recordings/, one speaker), M3, encoder on MPS (2026-11-27):
#   beam  raw top-1 WER  oracle-of-10 WER  Opus end-to-end WER / exact   lip model (encode+beam)
#    15      0.475           0.347             0.210 / 23 of 36           1.48 s   (1.00x)
#    10      0.479           0.352             0.178 / 24 of 36           0.88 s   (~0.6-0.86x)
#     8      0.479           0.356             0.237 / 21 of 36           ~0.67x of beam 15
# Identical Opus calls disagree on ~2 of 19 clips, so 15 vs 10 is within noise; 8 loses words.
# The lip-model times are from a lightly loaded run; an interleaved run under heavy load gave
# 10 = 0.86x and 8 = 0.67x of beam 15. Re-measure with tools/eval.py --timing --beam N.
VSR_BEAM_SIZE = 10
VSR_NBEST = 10
VSR_DEVICE = "mps"            # encoder on the Apple GPU; beam search stays on CPU

# --- Claude cleanup ---------------------------------------------------------
CLAUDE_MODEL = "claude-opus-5-5"
CLAUDE_EFFORT = "low"
CLAUDE_SPEED = "fast"          # Opus fast mode: 1.86 s -> 1.15 s per call on 6 clips (2x price, tiny calls). "" = standard
CLAUDE_MAX_TOKENS = 2048
EVAL_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
MIN_CONFIDENCE_TO_PASTE = 0.35

# --- Phrases / snapping -----------------------------------------------------
PHRASES_FILE = DATA_DIR / "phrases.yaml"            # shipped general phrase set (always loaded)
DEMO_PHRASES_FILE = DATA_DIR / "demo_phrases.yaml"   # stage-demo sentences: loaded only in demo mode
DICTIONARY_FILE = DATA_DIR / "dictionary.txt"
USER_PHRASES_FILE = USER_DATA_DIR / "phrases.yaml"        # user additions, merged over the shipped file
USER_DICTIONARY_FILE = USER_DATA_DIR / "dictionary.txt"   # user additions, appended to the shipped file
CALIBRATION_FILE = USER_DATA_DIR / "calibration.jsonl"
SNAP_THRESHOLD = 82.0         # rapidfuzz score 0..100 to snap a guess to a known phrase

# --- Organisation profile (persona, extra dictionary terms, extra phrases) ---
# ORG "" = ORG_FILE (generic engineer, no company). A name loads ORGS_DIR/<name>.yaml; a path
# ending in .yaml loads that file. Set with LIPPY_ORG (env or <user data>/env). See lippy/org.py.
ORG_FILE = DATA_DIR / "org.yaml"
ORGS_DIR = DATA_DIR / "orgs"

# The 5 phrases the subvox AirPods app is trained on (IDs are shared with that app).
# Part of the phrase set only while AirPods integration is on.
AIRPODS_PHRASES = {
    "run_tests": "Run the tests.",
    "open_pr": "Open a pull request.",
    "explain_file": "Explain what this file does.",
    "fix_failing": "Fix the failing test and show me the diff.",
    "summarize_changes": "Write a summary of today's changes for the team.",
}

# --- AirPods bridge (subvox -> UDP) ----------------------------------------
# AIRPODS_ENABLED is set by apply_env() below (LIPPY_AIRPODS=1, or the app's --airpods flag).
AIRPODS_HOST = "127.0.0.1"
AIRPODS_PORT = 7777
AIRPODS_MAX_DISTANCE = 1.0    # reject events above this DTW distance
AIRPODS_MIN_MARGIN = 0.15     # confident if margin >= this
AIRPODS_WINDOW_S = 4.0        # event counts for an utterance if received within this many seconds of its end

# --- Wake phrase / endpointing / head gestures -----------------------------
WAKE_PHRASE = "hey lippy"
WAKE_DIR = USER_DATA_DIR / "wake"         # recorded takes + negatives
WAKE_TEMPLATES_FILE = WAKE_DIR / "templates.npz"
WAKE_PRE_STILL_S = 0.5                    # mouth still this long before the phrase
END_STILL_S = 1.5                         # "Hey Lippy" mode: mouth still this long ends the utterance
# Long dictations are read in chunks while you mouth (lippy/longform.py), so the caps are only a
# safety net now (was 30 / 60 s: paragraphs got cut off). Memory stays bounded: past 10 s only the
# newest few seconds keep full camera frames (~15 KB per frame otherwise, ~45 MB for 120 s).
HANDSFREE_MAX_S = 120.0                   # click-to-dictate (mini pill) safety limit; ends on a second click
MAX_UTTERANCE_S = 120.0                   # hard cap for one utterance (hold / wake / toggle)
LISTEN_NOTE_AFTER_S = 15.0                # long dictation: the pill shows "still listening · 0:42" after this
LISTEN_WARN_S = 10.0                      # ...and "stops in N s" this close to the cap
PREVIEW_TIMEOUT_S = 10.0
CONFIRM_BELOW = 0.45          # Claude confidence below this (and an alternative exists) -> "Did you mean...?".
                              # 0.6 asked on 10 of 25 live attempts; 0.45 asks on ~6, and only 1 of 30 test clips
CONFIRM_TIMEOUT_S = 20.0      # the question stays up longer than a preview

# --- Hotkey fallback --------------------------------------------------------
HOTKEY = "alt_r"              # preset: Right Option (choices: lippy/hotkey.py HOTKEY_OPTIONS)
HOTKEY_TRIGGER: dict = {}     # any key / combo / mouse button (lippy/hotkey.py Trigger); {} = HOTKEY
HOTKEY_TRIGGERS: list = []    # several shortcuts (lippy/hotkey.py Shortcut); [] = HOTKEY_TRIGGER alone
HOTKEY_MODE = "hold"          # "hold" (hold to mouth) | "toggle" (tap to start, tap again to stop)
HOLD_THRESHOLD_S = 0.3        # press longer than this = hold (record); shorter = tap (confirm)

# --- Context: frontmost app -> style ---------------------------------------
APP_STYLES: dict[str, str] = {
    "com.apple.Terminal": "prompt",
    "com.googlecode.iterm2": "prompt",
    "dev.warp.Warp-Stable": "prompt",
    "com.anthropic.claudefordesktop": "prompt",
    "com.openai.chat": "prompt",
    "com.microsoft.VSCode": "prompt",
    "com.todesktop.230313mzl4w4u92": "prompt",  # Cursor
    "com.tinyspeck.slackmacgap": "chat",
    "com.apple.MobileSMS": "chat",
    "com.apple.mail": "email",
    "com.microsoft.Outlook": "email",
    "com.microsoft.Word": "doc",
    "notion.id": "doc",
}
DEFAULT_STYLE = "prompt"
DEFAULT_APP_STYLES = dict(APP_STYLES)   # shipped table; settings "app_styles" is merged over it
STYLE_CHOICES = ("prompt", "chat", "email", "doc")

# --- Jev (TypeSafe AI) fast judge -------------------------------------------
# Thresholds are starting guesses: calibrate with tools/eval.py --judge on recorded clips.
# JEV_ENABLED is set by apply_env() below (LIPPY_JEV=1). Needs `pip install -r requirements-extras.txt`.
#   OFF by default: on 30 labelled clips Jev's fast path lowered accuracy at every threshold (Claude 23/30 exact vs cascade 17/30). See tools/eval.py --judge
JEV_MODEL = "jev-latest"
JEV_TIMEOUT_S = 2.0
JEV_ACCEPT = 0.50             # PROVISIONAL (4 live samples: right picks 0.48-0.79, noise 0.29). Calibrate with tools/eval.py --judge
JEV_WAIT_S = 1.5              # how long fusion waits for Jev before falling back to Claude
JEV_VERIFY = True             # ask Jev whether Claude's text matches the lips
JEV_VERIFY_AUTO = 0.85        # PROVISIONAL (correct text 0.87, made-up text 0.17)
JEV_VERIFY_LOW = 0.30         # below this, lower Claude's confidence (preview / "didn't catch that")
AUTO_PASTE = True             # paste without the preview when the result is marked sure

# --- Optional / demo features (switched by environment) ------------------------
# Read at import and again by app.main() after <user data>/env is loaded, so the .app bundle
# can be configured by adding e.g. LIPPY_ORG=acme to that file.
ORG = ""                      # LIPPY_ORG
DEMO_MODE = False             # LIPPY_DEMO=1 or --demo: also load DEMO_PHRASES_FILE
AIRPODS_ENABLED = False       # LIPPY_AIRPODS=1 or --airpods: subvox UDP listener + its 5 phrases
STAGE_ENABLED = False         # LIPPY_STAGE=1 or --stage: serve the stage view (demo screen)
JEV_ENABLED = False           # LIPPY_JEV=1: Jev (TypeSafe) fast judge
CLEANUP_LEVEL = "light"       # "light" | "full" (LIPPY_LEVEL, --level, Settings > Writing)
WAKE_ENABLED = False          # "Hey Lippy" (beta): LIPPY_WAKE=1 or Settings > Advanced; --no-wake forces off
LIPPY_ON = True               # menu "Lippy On" (pause); remembered across launches
VERBOSE_LOG = False           # LIPPY_VERBOSE=1 or Settings > Advanced


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def apply_env() -> None:
    """(Re)read the LIPPY_* feature switches from the environment."""
    global ORG, DEMO_MODE, AIRPODS_ENABLED, STAGE_ENABLED, JEV_ENABLED
    ORG = os.environ.get("LIPPY_ORG", "").strip()
    DEMO_MODE = _flag("LIPPY_DEMO")
    AIRPODS_ENABLED = _flag("LIPPY_AIRPODS")
    STAGE_ENABLED = _flag("LIPPY_STAGE")
    JEV_ENABLED = _flag("LIPPY_JEV")


apply_env()


# --- settings.json (lippy/settings.py) -----------------------------------------
# config global -> (settings key, LIPPY_* env var or None, parser). Precedence, per value:
#   command-line flag (app.apply_args, applied after this) > LIPPY_* env > settings.json > default.
def _parse_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def _parse_str(v) -> str:
    return str(v or "").strip()


def _parse_float(v) -> float:
    return float(v)


def _parse_choice(*choices):
    def parse(v) -> str:
        v = _parse_str(v)
        if v not in choices:
            raise ValueError(f"{v!r} not one of {choices}")
        return v
    return parse


def _parse_trigger(v) -> dict:
    if v in ("", None, {}):
        return {}
    from lippy.hotkey import Trigger   # lazy: hotkey imports config
    return Trigger.from_dict(v).to_dict()


def _parse_triggers(v) -> list:
    if v in ("", None, [], {}):
        return []
    from lippy.hotkey import parse_shortcuts   # lazy: hotkey imports config
    return [sc.to_dict() for sc in parse_shortcuts(v)]


def _parse_speed(v) -> str:
    return "fast" if _parse_bool(v) or str(v).strip().lower() == "fast" else ""


_HOTKEYS = ("alt_r", "cmd_r", "ctrl_r", "shift_r", *(f"f{i}" for i in range(13, 20)))
SETTINGS_MAP: dict[str, tuple[str, str | None, object]] = {
    "ORG": ("org", "LIPPY_ORG", _parse_str),
    "HOTKEY": ("hotkey", "LIPPY_HOTKEY", _parse_choice(*_HOTKEYS)),
    "HOTKEY_TRIGGER": ("hotkey_trigger", "LIPPY_HOTKEY_TRIGGER", _parse_trigger),
    "HOTKEY_TRIGGERS": ("hotkey_triggers", "LIPPY_HOTKEY_TRIGGERS", _parse_triggers),
    "HOTKEY_MODE": ("hotkey_mode", "LIPPY_HOTKEY_MODE", _parse_choice("hold", "toggle")),
    "CAMERA_UNIQUE_ID": ("camera_unique_id", "LIPPY_CAMERA", _parse_str),
    "CAMERA_RESOLUTION": ("camera_resolution", "LIPPY_CAMERA_RESOLUTION",
                          _parse_choice("auto", "640x480", "1280x720")),
    "AUTO_PASTE": ("auto_paste", "LIPPY_AUTO_PASTE", _parse_bool),
    "PREVIEW_TIMEOUT_S": ("preview_timeout_s", "LIPPY_PREVIEW_TIMEOUT", _parse_float),
    "CLEANUP_LEVEL": ("cleanup_level", "LIPPY_LEVEL", _parse_choice("light", "full")),
    "CLAUDE_MODEL": ("claude_model", "LIPPY_MODEL", _parse_str),
    "CLAUDE_SPEED": ("claude_fast", "LIPPY_FAST", _parse_speed),
    "STAGE_ENABLED": ("stage_enabled", "LIPPY_STAGE", _parse_bool),
    "WAKE_ENABLED": ("wake_enabled", "LIPPY_WAKE", _parse_bool),
    "LIPPY_ON": ("enabled", None, _parse_bool),
    "VERBOSE_LOG": ("verbose_log", "LIPPY_VERBOSE", _parse_bool),
}
_BUILTIN = {name: globals()[name] for name in SETTINGS_MAP}
_BUILTIN.update(CAMERA_INDEX=CAMERA_INDEX, ORG="", STAGE_ENABLED=False)  # not the env-derived values


def env_override(name: str) -> str | None:
    """The LIPPY_* variable that currently overrides config global `name`, or None."""
    var = SETTINGS_MAP.get(name, (None, None, None))[1]
    return var if var and os.environ.get(var, "").strip() else None


def apply_settings() -> None:
    """Layer settings.json under the LIPPY_* environment. Call after apply_env() (and before
    applying command-line flags). Safe to call again after a setting changes. Never raises."""
    import sys
    from lippy import settings
    g = globals()
    for name, (key, var, parse) in SETTINGS_MAP.items():
        value = _BUILTIN[name]
        sources = []
        if settings.is_set(key):
            sources.append(("settings.json " + key, settings.get(key)))
        if var and os.environ.get(var, "").strip():
            sources.append((var, os.environ[var]))
        for where, raw in sources:   # later (env) wins over earlier (settings.json)
            try:
                value = parse(raw)
            except Exception as e:  # noqa: BLE001  (a bad value keeps the previous one)
                print(f"[config] ignoring {where}={raw!r}: {e}", file=sys.stderr)
        g[name] = value
    try:
        g["CAMERA_INDEX"] = int(os.environ.get("LIPPY_CAMERA_INDEX", "").strip() or _BUILTIN["CAMERA_INDEX"])
    except ValueError:
        g["CAMERA_INDEX"] = _BUILTIN["CAMERA_INDEX"]
    styles = settings.get("app_styles") or {}
    merged = dict(DEFAULT_APP_STYLES)
    if isinstance(styles, dict):
        for bundle, style in styles.items():
            if style in STYLE_CHOICES:
                merged[str(bundle)] = style
            elif style in ("", None, "default"):   # user removed a shipped entry
                merged.pop(str(bundle), None)
    g["APP_STYLES"] = merged

# --- Optional Claude proxy (unused in v1: each user brings their own key; the server isn't included) ---
# When both are set (here or via env LIPPY_BACKEND_URL / LIPPY_BACKEND_ANON_KEY) and the user is
# signed in, Claude calls go through the claude-proxy edge function; no API key on the Mac.
# Empty = developer mode: ANTHROPIC_API_KEY from the menu, straight to the Claude API.
BACKEND_URL = ""              # e.g. "https://<project-ref>.supabase.co"
BACKEND_ANON_KEY = ""         # Supabase publishable/anon key (public by design; RLS protects data)
KEYCHAIN_SERVICE = "Lippy"    # macOS Keychain item that holds the refresh token
