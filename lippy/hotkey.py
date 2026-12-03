"""The dictation hotkey: any modifier key, key, key combo or extra mouse button (Settings > General).

Two modes (config.HOTKEY_MODE):
  hold    hold = record (release ends it), short tap = confirm the preview / stop hands-free
  toggle  every tap calls on_tap(); the app starts / stops / confirms depending on its state

Up to MAX_SHORTCUTS triggers can be set at once (config.HOTKEY_TRIGGERS, settings
"hotkey_triggers"), e.g. Right Option on an external keyboard and Right Command on the MacBook's:
  [{"type": "modifier", "keycode": 61, "side": "right", "enabled": true, "id": "k1"}, ...]
Each entry is a trigger dict plus "enabled" and a stable "id". An empty list means "the single
trigger below" (settings written before multiple shortcuts existed keep working, no migration
step). One trigger at a time owns dictation: a second shortcut pressed while the first is down is
ignored until the first is released. The first enabled shortcut is the "primary" one that labels
and hints name (label(), symbol(), long_label()).

A single trigger (config.HOTKEY_TRIGGER, settings "hotkey_trigger") is a small dict, see Trigger:
  {"type": "modifier", "keycode": 61, "side": "right"}          Right Option (left / right distinct)
  {"type": "key",      "keycode": 96}                           F5 (virtual keycode, not the character)
  {"type": "combo",    "keycode": 49, "mods": 0xC0000}          ⌃⌥Space
  {"type": "mouse",    "button": 3}                             mouse button 4 (CG buttonNumber 3)
An empty dict means "the preset in settings 'hotkey'" (alt_r, cmd_r, ... f19): older settings files
keep working without a migration step.

Modifier triggers: pressing any other key while it is down turns it into a chord (e.g. Option+L =
"@" on a German layout): no tap is reported and no hold starts, so typing with the key is never
dictation. Modifiers are never swallowed.

Key and combo triggers are swallowed (the focused app never sees them) with an active event tap,
which needs Accessibility (Lippy already needs it to paste). Without it Lippy falls back to a
listen-only tap: the trigger still works but also reaches the focused app. Mouse side buttons
(4 and up, usually back / forward) are swallowed the same way; the middle button is passed through
unless the trigger says {"swallow": true}. A mouse-only trigger needs no Input Monitoring at all
(macOS does not gate mouse events for listen-only taps).
"""
from __future__ import annotations

import json
import queue
import threading
from dataclasses import dataclass
from typing import Callable, Optional

from lippy import config

MODES = ("hold", "toggle")

# --- CGEventFlags (same bit values as NSEvent.modifierFlags) --------------------------------------
SHIFT, CONTROL, OPTION, COMMAND = 0x20000, 0x40000, 0x80000, 0x100000
FN_FLAG = 0x800000
MOD_MASK = SHIFT | CONTROL | OPTION | COMMAND
_MOD_GLYPHS = ((CONTROL, "⌃"), (OPTION, "⌥"), (SHIFT, "⇧"), (COMMAND, "⌘"))   # Apple's order

# Modifier keys by virtual keycode: (name, glyph, side, device-dependent mask (NX_DEVICE*KEYMASK),
# device-independent mask). The device masks tell left and right apart.
MODIFIER_KEYS: dict[int, tuple[str, str, str, int, int]] = {
    55: ("Command", "⌘", "left", 0x08, COMMAND),
    54: ("Command", "⌘", "right", 0x10, COMMAND),
    56: ("Shift", "⇧", "left", 0x02, SHIFT),
    60: ("Shift", "⇧", "right", 0x04, SHIFT),
    58: ("Option", "⌥", "left", 0x20, OPTION),
    61: ("Option", "⌥", "right", 0x40, OPTION),
    59: ("Control", "⌃", "left", 0x01, CONTROL),
    62: ("Control", "⌃", "right", 0x2000, CONTROL),
    63: ("Fn", "fn", "", 0, FN_FLAG),
    179: ("Fn", "🌐︎", "", 0, FN_FLAG),     # Globe key on newer Apple keyboards
}
_DEVICE_MASKS = 0x01 | 0x02 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40 | 0x2000
CAPS_LOCK = 57
ESCAPE = 53

# Virtual keycodes (kVK_*) -> display name. Character keys use the US layout's name unless the
# trigger remembers the character typed when it was recorded (Trigger.name).
_F_KEYS = {122: 1, 120: 2, 99: 3, 118: 4, 96: 5, 97: 6, 98: 7, 100: 8, 101: 9, 109: 10, 103: 11,
           111: 12, 105: 13, 107: 14, 113: 15, 106: 16, 64: 17, 79: 18, 80: 19, 90: 20}
_CHAR_KEYS = {
    0: "A", 11: "B", 8: "C", 2: "D", 14: "E", 3: "F", 5: "G", 4: "H", 34: "I", 38: "J", 40: "K",
    37: "L", 46: "M", 45: "N", 31: "O", 35: "P", 12: "Q", 15: "R", 1: "S", 17: "T", 32: "U", 9: "V",
    13: "W", 7: "X", 16: "Y", 6: "Z",
    29: "0", 18: "1", 19: "2", 20: "3", 21: "4", 23: "5", 22: "6", 26: "7", 28: "8", 25: "9",
    27: "-", 24: "=", 33: "[", 30: "]", 42: "\\", 41: ";", 39: "'", 43: ",", 47: ".", 44: "/",
    50: "`", 10: "§", 93: "¥", 94: "_", 95: "Keypad ,",
}
_KEYPAD = {82: "0", 83: "1", 84: "2", 85: "3", 86: "4", 87: "5", 88: "6", 89: "7", 91: "8",
           92: "9", 65: ".", 67: "*", 69: "+", 75: "/", 78: "-", 81: "=", 76: "Enter", 71: "Clear"}
_NAMED_KEYS = {
    49: "Space", 36: "Return", 48: "Tab", 53: "Esc", 51: "Delete", 117: "Forward Delete",
    123: "←", 124: "→", 125: "↓", 126: "↑", 115: "Home", 119: "End", 116: "Page Up",
    121: "Page Down", 114: "Help", 102: "英数", 104: "かな", 110: "Menu",
    72: "Volume Up", 73: "Volume Down", 74: "Mute",
}
# Keys that type something or are used constantly while typing / navigating.
_TYPING_KEYS = set(_CHAR_KEYS) | set(_KEYPAD) | {49, 36, 48, 53, 51, 117, 123, 124, 125, 126,
                                                  115, 119, 116, 121}

# The old fixed choices (settings "hotkey"): pynput Key name -> (label, symbol, trigger).
HOTKEY_OPTIONS: dict[str, tuple[str, str]] = {
    "alt_r": ("Right Option", "⌥"),
    "cmd_r": ("Right Command", "⌘"),
    "ctrl_r": ("Right Control", "⌃"),
    "shift_r": ("Right Shift", "⇧"),
    **{f"f{i}": (f"F{i}", f"F{i}") for i in range(13, 20)},
}
_PRESET_KEYCODES = {"alt_r": 61, "cmd_r": 54, "ctrl_r": 62, "shift_r": 60,
                    **{f"f{n}": kc for kc, n in _F_KEYS.items() if 13 <= n <= 19}}

# Combos that are common system or app shortcuts: (mods, keycode).
_COMMON_SHORTCUTS = {
    *((COMMAND, kc) for kc in (12, 13, 9, 8, 7, 6, 0, 1, 17, 45, 31, 35, 3, 15, 4, 46, 48, 49,
                               50, 43, 16, 5, 11)),
    (COMMAND | SHIFT, 6), (COMMAND | SHIFT, 20), (COMMAND | SHIFT, 21), (COMMAND | SHIFT, 23),
    (COMMAND | SHIFT, 48), (COMMAND | CONTROL, 12), (COMMAND | CONTROL, 3), (COMMAND | CONTROL, 49),
    (COMMAND | OPTION, 53), (CONTROL, 49), (CONTROL | OPTION, 49),
    (CONTROL, 123), (CONTROL, 124), (CONTROL, 125), (CONTROL, 126),
}

# Layouts where Option is not routinely needed for everyday characters. Anything else (German,
# French, Polish, Nordic, Spanish, ...) types things like @ [ ] { } | with Option ("AltGr").
_PLAIN_OPTION_LAYOUTS = {
    "US", "ABC", "USExtended", "British", "British-PC", "Australian", "Canadian", "Irish",
    "Colemak", "Dvorak", "DVORAK-QWERTYCMD", "Dvorak-Left", "Dvorak-Right", "ABC-AZERTY-unused",
    "USInternational-PC", "ABC-India",
}


# ----------------------------------------------------------------------------- triggers
@dataclass(frozen=True)
class Trigger:
    type: str                      # "modifier" | "key" | "combo" | "mouse"
    keycode: int = -1              # virtual keycode (modifier / key / combo)
    mods: int = 0                  # combo: CGEventFlags of ⌃⌥⇧⌘ that must be held
    button: int = -1               # mouse: CG buttonNumber (2 = middle, 3 / 4 = side buttons)
    name: str = ""                 # key / combo: character typed when recorded (display only)
    swallow: Optional[bool] = None  # mouse: hide the click from apps (None = side buttons only)

    @property
    def side(self) -> str:
        return MODIFIER_KEYS[self.keycode][2] if self.type == "modifier" else ""

    def to_dict(self) -> dict:
        d: dict = {"type": self.type}
        if self.type == "mouse":
            d["button"] = self.button
            if self.swallow is not None:
                d["swallow"] = self.swallow
            return d
        d["keycode"] = self.keycode
        if self.type == "modifier":
            if self.side:
                d["side"] = self.side
            return d
        if self.type == "combo":
            d["mods"] = self.mods
        if self.name:
            d["name"] = self.name
        return d

    @classmethod
    def from_dict(cls, d) -> "Trigger":
        """Parse (and normalise) a stored trigger. Raises ValueError on anything unusable."""
        if isinstance(d, str):
            d = json.loads(d)
        if not isinstance(d, dict):
            raise ValueError(f"trigger must be a dict, not {type(d).__name__}")
        kind = str(d.get("type", ""))
        if kind == "mouse":
            button = int(d.get("button", -1))
            if button < 2 or button > 31:
                raise ValueError("mouse trigger needs button 2 (middle) or higher")
            sw = d.get("swallow")
            return cls("mouse", button=button, swallow=None if sw is None else bool(sw))
        keycode = int(d.get("keycode", -1))
        if not 0 <= keycode < 256 or keycode == CAPS_LOCK:
            raise ValueError(f"unusable keycode {keycode}")
        if kind == "modifier":
            if keycode not in MODIFIER_KEYS:
                raise ValueError(f"keycode {keycode} is not a modifier key")
            return cls("modifier", keycode=keycode)
        if kind not in ("key", "combo"):
            raise ValueError(f"unknown trigger type {kind!r}")
        if keycode in MODIFIER_KEYS:
            return cls("modifier", keycode=keycode)
        mods = int(d.get("mods", 0) or 0) & MOD_MASK
        name = str(d.get("name", "") or "")[:8]
        return cls("combo" if mods else "key", keycode=keycode, mods=mods, name=name)


def preset_trigger(key: str) -> Trigger:
    kc = _PRESET_KEYCODES.get(key, 61)
    return Trigger("modifier", keycode=kc) if kc in MODIFIER_KEYS else Trigger("key", keycode=kc)


def preset_for(t: Trigger) -> Optional[str]:
    """The old preset name ("alt_r", "f13"...) this trigger equals, or None for a custom one."""
    for key in HOTKEY_OPTIONS:
        if preset_trigger(key) == Trigger(t.type, keycode=t.keycode, mods=t.mods, button=t.button):
            return key
    return None


def legacy_trigger() -> Trigger:
    """The single trigger of older settings: 'hotkey_trigger', else the preset in 'hotkey'. A
    LIPPY_HOTKEY variable (developer use) still wins over a stored trigger."""
    raw = getattr(config, "HOTKEY_TRIGGER", None)
    pinned = config.env_override("HOTKEY") and not config.env_override("HOTKEY_TRIGGER")
    if raw and not pinned:
        try:
            return Trigger.from_dict(raw)
        except Exception as e:  # noqa: BLE001
            print(f"[hotkey] ignoring hotkey_trigger {raw!r}: {e}")
    return preset_trigger(config.HOTKEY)


# ----------------------------------------------------------------------------- several shortcuts
MAX_SHORTCUTS = 4


@dataclass(frozen=True)
class Shortcut:
    """One entry of settings "hotkey_triggers": a trigger, switched on or off, with a stable id."""
    trigger: Trigger
    enabled: bool = True
    id: str = ""

    def to_dict(self) -> dict:
        return {**self.trigger.to_dict(), "enabled": bool(self.enabled), "id": self.id}


def same_trigger(a: Trigger, b: Trigger) -> bool:
    """The same physical key / combo / button (the remembered character and mouse swallowing
    don't count). macOS can't tell two keyboards' Right Option apart, so a duplicate is useless."""
    return (a.type, a.keycode, a.mods, a.button) == (b.type, b.keycode, b.mods, b.button)


def parse_shortcuts(raw) -> list[Shortcut]:
    """settings "hotkey_triggers" -> shortcuts. Unusable entries and duplicates are dropped (with a
    log line), at most MAX_SHORTCUTS are kept, and missing / repeated ids are filled in."""
    if isinstance(raw, str):
        raw = json.loads(raw) if raw.strip() else []
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"hotkey_triggers must be a list, not {type(raw).__name__}")
    out: list[Shortcut] = []
    ids: set = set()
    for d in raw:
        try:
            if isinstance(d, str):
                d = json.loads(d)
            t = Trigger.from_dict(d)
        except Exception as e:  # noqa: BLE001
            print(f"[hotkey] ignoring shortcut {d!r}: {e}")
            continue
        if any(same_trigger(t, s.trigger) for s in out):
            print(f"[hotkey] ignoring duplicate shortcut {describe(t)}")
            continue
        if len(out) >= MAX_SHORTCUTS:
            print(f"[hotkey] ignoring shortcut {describe(t)}: at most {MAX_SHORTCUTS}")
            continue
        sid = str(d.get("id") or "") if isinstance(d, dict) else ""
        if not sid or sid in ids:
            sid = new_shortcut_id(ids)
        ids.add(sid)
        enabled = d.get("enabled", True) if isinstance(d, dict) else True
        out.append(Shortcut(t, bool(enabled), sid))
    return out


def new_shortcut_id(taken=()) -> str:
    n = 1
    while f"k{n}" in taken:
        n += 1
    return f"k{n}"


def _pinned_single() -> bool:
    """A LIPPY_HOTKEY / LIPPY_HOTKEY_TRIGGER variable (developer use) pins one trigger."""
    return bool(config.env_override("HOTKEY") or config.env_override("HOTKEY_TRIGGER"))


def shortcuts() -> list[Shortcut]:
    """The configured shortcuts, in order (never empty). Older settings without
    "hotkey_triggers" give their single trigger as the one shortcut."""
    raw = getattr(config, "HOTKEY_TRIGGERS", None)
    if raw and not _pinned_single():
        try:
            out = parse_shortcuts(raw)
        except Exception as e:  # noqa: BLE001
            print(f"[hotkey] ignoring hotkey_triggers {raw!r}: {e}")
            out = []
        if out:
            return out
    return [Shortcut(legacy_trigger(), True, "k1")]


def active_triggers() -> list[Trigger]:
    """The enabled triggers (may be empty: dictation then only starts from the pill / menu)."""
    return [s.trigger for s in shortcuts() if s.enabled]


def current_trigger() -> Trigger:
    """The primary trigger: the first enabled shortcut (what labels and hints name). With every
    shortcut switched off, the first one."""
    sc = shortcuts()
    return next((s.trigger for s in sc if s.enabled), sc[0].trigger)


def any_enabled() -> bool:
    return bool(active_triggers())


# Editing (Settings > General). Pure: take and return lists of Shortcut; (list, error message).
def duplicate_message(t: Trigger) -> str:
    return (f"{trigger_label(t)} is already one of your shortcuts. Pick a different key or button "
            "(Lippy can't tell the same key on two keyboards apart).")


def add_shortcut(sc: list[Shortcut], t: Trigger) -> tuple[list[Shortcut], str]:
    if any(same_trigger(t, s.trigger) for s in sc):
        return list(sc), duplicate_message(t)
    if len(sc) >= MAX_SHORTCUTS:
        return list(sc), f"Lippy has room for {MAX_SHORTCUTS} shortcuts. Remove one first."
    return [*sc, Shortcut(t, True, new_shortcut_id({s.id for s in sc}))], ""


def replace_shortcut(sc: list[Shortcut], sid: str, t: Trigger) -> tuple[list[Shortcut], str]:
    if any(same_trigger(t, s.trigger) for s in sc if s.id != sid):
        return list(sc), duplicate_message(t)
    return [Shortcut(t, True, s.id) if s.id == sid else s for s in sc], ""


def set_shortcut_enabled(sc: list[Shortcut], sid: str, on: bool) -> list[Shortcut]:
    return [Shortcut(s.trigger, bool(on), s.id) if s.id == sid else s for s in sc]


def remove_shortcut(sc: list[Shortcut], sid: str) -> list[Shortcut]:
    """Remove one; the last one is switched off instead (the list is never empty, which would
    mean "the old single setting" and bring a removed key back)."""
    rest = [s for s in sc if s.id != sid]
    if rest or not sc:
        return rest
    return [Shortcut(sc[0].trigger, False, sc[0].id)]


def shortcut_settings(sc: list[Shortcut]) -> dict:
    """settings.update(**this) to store the shortcuts. The primary trigger is also written to the
    single-trigger keys, so an older Lippy reading this file keeps a working hotkey."""
    out: dict = {"hotkey_triggers": [s.to_dict() for s in sc]}
    if sc:
        primary = next((s.trigger for s in sc if s.enabled), sc[0].trigger)
        out["hotkey_trigger"] = primary.to_dict()
        preset = preset_for(primary)
        if preset:
            out["hotkey"] = preset
    return out


def mods_glyphs(mods: int) -> str:
    return "".join(g for bit, g in _MOD_GLYPHS if mods & bit)


def key_name(keycode: int, name: str = "") -> str:
    if keycode in _F_KEYS:
        return f"F{_F_KEYS[keycode]}"
    if keycode in _NAMED_KEYS:
        return _NAMED_KEYS[keycode]
    if keycode in _KEYPAD:
        return f"Keypad {_KEYPAD[keycode]}"
    if keycode in MODIFIER_KEYS:
        return modifier_name(keycode)
    if name and len(name) == 1 and name.isprintable() and not name.isspace():
        return name.upper()
    return _CHAR_KEYS.get(keycode, f"Key {keycode}")


def modifier_name(keycode: int, glyph: bool = False) -> str:
    n, g, side, *_ = MODIFIER_KEYS[keycode]
    if not side:
        return "fn" if glyph else n
    return f"{side.capitalize()} {g if glyph else n}"


def describe(t: Trigger) -> str:
    """Compact glyph text: "Right ⌥", "⌃⌥Space", "F5", "Mouse button 4"."""
    if t.type == "modifier":
        return modifier_name(t.keycode, glyph=True)
    if t.type == "mouse":
        return "Middle mouse button" if t.button == 2 else f"Mouse button {t.button + 1}"
    return mods_glyphs(t.mods) + key_name(t.keycode, t.name)


def trigger_label(t: Trigger) -> str:
    """For sentences ("Hold ... and mouth"): "Right Option", "Fn", "⌃⌥Space", "Mouse button 4"."""
    return modifier_name(t.keycode) if t.type == "modifier" else describe(t)


def trigger_symbol(t: Trigger) -> str:
    """Short form for the pill hints: "⌥", "F5", "⌃⌥Space", "Mouse 4"."""
    if t.type == "modifier":
        return MODIFIER_KEYS[t.keycode][1] if MODIFIER_KEYS[t.keycode][2] else "fn"
    if t.type == "mouse":
        return f"Mouse {t.button + 1}"
    return describe(t)


def label(key: Optional[str] = None) -> str:
    """Name of the current hotkey (or of an old preset name)."""
    if key is not None:
        return HOTKEY_OPTIONS.get(key, (key, key))[0]
    return trigger_label(current_trigger())


def symbol(key: Optional[str] = None) -> str:
    if key is not None:
        return HOTKEY_OPTIONS.get(key, (key, key))[1]
    return trigger_symbol(current_trigger())


def long_label(t: Optional[Trigger] = None) -> str:
    """Onboarding wording: "Right Option (⌥)", "F13", "⌃⌥Space", "Mouse button 4"."""
    t = current_trigger() if t is None else t
    if t.type == "modifier" and MODIFIER_KEYS[t.keycode][2]:
        return f"{trigger_label(t)} ({MODIFIER_KEYS[t.keycode][1]})"
    return trigger_label(t)


def labels_text(triggers: Optional[list] = None, max_names: int = 2) -> str:
    """The enabled shortcuts for a sentence: "Right Option", "Right Option or Right Command",
    "Right Option, F13 or Mouse button 4". More than max_names: just the primary one."""
    ts = active_triggers() if triggers is None else list(triggers)
    if not ts:
        return trigger_label(current_trigger())
    names = [trigger_label(t) for t in ts]
    if len(names) == 1 or len(names) > max_names:
        return names[0]
    return ", ".join(names[:-1]) + " or " + names[-1]


def is_toggle_mode() -> bool:
    return config.HOTKEY_MODE == "toggle"


def swallows(t: Trigger) -> bool:
    """Whether Lippy hides the trigger's own events from the focused app (when it can)."""
    if t.type in ("key", "combo"):
        return True
    if t.type == "mouse":
        return t.swallow if t.swallow is not None else t.button >= 3   # back / forward buttons
    return False                                                       # modifiers: never


def risk(t: Trigger, layout_id: Optional[str] = None) -> str:
    """Why this trigger may get in the way ("" if it's a sensible choice)."""
    if t.type == "modifier":
        name, _, side, *_ = MODIFIER_KEYS[t.keycode]
        if name == "Shift":
            return (f"{modifier_name(t.keycode)} is pressed all the time while typing. Lippy ignores "
                    "it when you press another key with it, but a tap or a pause on it alone will "
                    "trigger dictation.")
        if name == "Fn":
            return ("macOS may also use Fn / 🌐︎ for the emoji picker, input sources or its own "
                    "dictation. Set System Settings > Keyboard > \"Press 🌐︎ key to\" to "
                    "\"Do Nothing\" to avoid that.")
        if name == "Option" and option_types_characters(layout_id):
            return (f"Your keyboard layout ({layout_name(layout_id)}) types characters with Option "
                    "(like @ or €). Lippy ignores Option when you press another key with it, but "
                    "Right Command or F13 avoids clashes completely.")
        if side == "left":
            return (f"{modifier_name(t.keycode)} is part of most shortcuts. Lippy ignores it when "
                    "you press another key with it, but holding it on its own will start "
                    "dictation. A right-hand key is usually a better choice.")
        return ""
    if t.type == "mouse":
        return ""
    lab = describe(t)
    if t.type == "key":
        if t.keycode in _TYPING_KEYS:
            return (f"{lab} is a key you type with. While it's your hotkey Lippy keeps it to "
                    f"itself, so it won't do its normal job ({lab}) in any app.")
        return ""
    if (t.mods, t.keycode) in _COMMON_SHORTCUTS:
        return (f"{lab} is a common system shortcut. Lippy would take it over in every app, so it "
                "would stop doing its usual job.")
    if t.mods & COMMAND:
        return f"{lab} may be a shortcut in some apps; Lippy takes it over everywhere."
    if t.mods & ~SHIFT == 0 and t.keycode in _TYPING_KEYS:
        return f"{lab} types a character (Shift + {key_name(t.keycode, t.name)})."
    if t.mods & ~(SHIFT | OPTION) == 0 and t.keycode in _CHAR_KEYS:
        return f"{lab} types a special character on Mac keyboards (Option + a key)."
    return ""


def modifier_down(keycode: int, flags: int) -> bool:
    """Is this modifier key down, per a flagsChanged event's flags? Left and right are told apart
    by the device-dependent bits when the keyboard sets them."""
    info = MODIFIER_KEYS.get(keycode)
    if info is None:
        return False
    device, generic = info[3], info[4]
    if device and flags & _DEVICE_MASKS:
        return bool(flags & device)
    return bool(flags & generic)


# ----------------------------------------------------------------------------- recording
class Recorder:
    """Turns the next key / combo / modifier / mouse press into a Trigger (Settings > Record
    shortcut…). Feed it events; each call returns (kind, value):
        ("trigger", Trigger)  done          ("cancel", None)   Esc pressed
        ("refuse", message)   not usable    (None, None)       keep listening
    """

    def __init__(self):
        self._held: set[int] = set()
        self._seen: list[int] = []
        self._keyed = False

    def flags_changed(self, keycode: int, flags: int):
        if keycode == CAPS_LOCK:
            return "refuse", "Caps Lock can't be the hotkey (it locks on and off). Pick another key."
        if keycode not in MODIFIER_KEYS:
            return None, None
        if modifier_down(keycode, flags):
            if not self._held:
                self._seen, self._keyed = [], False
            self._held.add(keycode)
            if keycode not in self._seen:
                self._seen.append(keycode)
            return None, None
        self._held.discard(keycode)
        if self._held:
            return None, None
        seen, keyed = self._seen, self._keyed
        self._seen, self._keyed = [], False
        if keyed or not seen:
            return None, None
        if len(seen) == 1:
            return "trigger", Trigger("modifier", keycode=seen[0])
        return "refuse", ("Press one modifier key on its own, or hold modifiers and press "
                          "another key for a combo.")

    def key_down(self, keycode: int, flags: int, chars: str = ""):
        mods = flags & MOD_MASK
        if keycode == ESCAPE and not mods:
            return "cancel", None
        if keycode == CAPS_LOCK:
            return "refuse", "Caps Lock can't be the hotkey (it locks on and off). Pick another key."
        if keycode in MODIFIER_KEYS:
            return self.flags_changed(keycode, flags)
        self._keyed = True
        name = chars if chars and len(chars) == 1 and chars.isprintable() and not chars.isspace() else ""
        return "trigger", Trigger.from_dict({"type": "combo" if mods else "key",
                                             "keycode": keycode, "mods": mods, "name": name})

    @staticmethod
    def mouse_down(button: int):
        if button < 2:
            return "refuse", ("The left and right mouse buttons can't be the hotkey. Use the "
                              "middle button or a side button.")
        return "trigger", Trigger("mouse", button=button)


# ----------------------------------------------------------------------------- layouts
def keyboard_layout_id() -> str:
    """The current keyboard input source id (e.g. 'com.apple.keylayout.German'); '' if unknown."""
    try:
        import ctypes
        import ctypes.util
        carbon = ctypes.cdll.LoadLibrary(ctypes.util.find_library("Carbon"))
        cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))
        carbon.TISCopyCurrentKeyboardLayoutInputSource.restype = ctypes.c_void_p
        carbon.TISGetInputSourceProperty.restype = ctypes.c_void_p
        carbon.TISGetInputSourceProperty.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        prop = ctypes.c_void_p.in_dll(carbon, "kTISPropertyInputSourceID")
        src = carbon.TISCopyCurrentKeyboardLayoutInputSource()
        if not src:
            return ""
        try:
            sid = carbon.TISGetInputSourceProperty(src, prop)
            buf = ctypes.create_string_buffer(256)
            if sid and cf.CFStringGetCString(sid, buf, 256, 0x08000100):  # kCFStringEncodingUTF8
                return buf.value.decode()
        finally:
            cf.CFRelease(src)
    except Exception:  # noqa: BLE001
        pass
    return ""


def option_types_characters(layout_id: Optional[str] = None) -> bool:
    """True if this keyboard layout uses Option for everyday characters (AltGr-style), so a Right
    Option hotkey can clash with typing. Unknown layouts count as safe (no false alarms)."""
    lid = keyboard_layout_id() if layout_id is None else layout_id
    if not lid.startswith("com.apple.keylayout."):
        return False
    return lid.rsplit(".", 1)[-1] not in _PLAIN_OPTION_LAYOUTS


def layout_name(layout_id: Optional[str] = None) -> str:
    lid = keyboard_layout_id() if layout_id is None else layout_id
    return lid.rsplit(".", 1)[-1] if lid else ""


# ----------------------------------------------------------------------------- the listener
# Event kinds fed to Hotkey.feed() (from the CGEventTap, or from tests).
KEY_DOWN, KEY_UP, FLAGS, MOUSE_DOWN, MOUSE_UP = "key_down", "key_up", "flags", "mouse_down", "mouse_up"


class Hotkey:
    def __init__(self, on_hold_start: Callable[[], None], on_hold_end: Callable[[], None],
                 on_tap: Callable[[], None], on_hold_cancel: Optional[Callable[[], None]] = None,
                 on_press: Optional[Callable[[], None]] = None):
        """on_hold_cancel(): another key was pressed during a hold of a modifier trigger (the user
        is typing with the key, e.g. Option+L); the recording should be dropped. Without it the
        hold just ends. on_press(): the trigger went down (before tap / hold is known; keep it
        cheap: the app uses it to bring the idle camera to full rate)."""
        self.on_hold_start, self.on_hold_end, self.on_tap = on_hold_start, on_hold_end, on_tap
        self.on_hold_cancel = on_hold_cancel
        self.on_press = on_press
        self._started = False
        self._lock = threading.Lock()
        self._down = False
        self._holding = False
        self._chord = False
        self._timer: threading.Timer | None = None
        self._gen = 0
        # event matching (runs on the tap thread; must stay quick)
        self._suspended = False
        self._paused = False              # Lippy is off: the trigger keeps its normal job
        self._mods_down: set = set()      # ("mod", keycode) of modifier triggers that are down
        self._swallowing: set = set()     # keycodes / ("m", button) whose up must be swallowed too
        self._owner = None                # the trigger (its tag) whose press is running, if any
        # the tap
        self._tap = None
        self._tap_loop = None
        self._tap_thread: threading.Thread | None = None
        self._tap_spec: tuple | None = None
        self.tap_active = False           # True: an active tap (can swallow); False: listen-only
        self.tap_ok = False
        self._work: "queue.Queue | None" = None

    # -- event matching ------------------------------------------------------------------------
    def set_suspended(self, on: bool) -> None:
        """Ignore every event (and swallow nothing) while Settings records a new shortcut."""
        self._suspended = bool(on)
        if on and self._reset_state():   # events stop arriving: a press can't end on its own
            self._call(self.on_hold_end)

    def set_paused(self, on: bool) -> None:
        """Lippy switched off: pass every event through untouched (a recorded F5 types again)."""
        self._paused = bool(on)
        if on:
            self._swallowing.clear()
            if self._reset_state():
                self._call(self.on_hold_end)

    def feed(self, kind: str, keycode: int = -1, flags: int = 0, button: int = -1,
             autorepeat: bool = False, run: Optional[Callable] = None) -> bool:
        """One input event. Returns True if it should be swallowed. State changes run through
        run(fn) (the tap hands them to a worker thread); by default right away.

        Every enabled shortcut is matched. The first one pressed owns the press until it is
        released; another shortcut pressed meanwhile is ignored (and swallowed if it normally is),
        never treated as typing with the first."""
        if self._suspended or self._paused:
            return False
        run = run or (lambda fn: fn())
        trigs = active_triggers()
        if kind == FLAGS:
            t = next((t for t in trigs if t.type == "modifier" and t.keycode == keycode), None)
            if t is not None:
                tag = ("mod", keycode)
                down = modifier_down(keycode, flags)
                if down and tag not in self._mods_down:
                    self._mods_down.add(tag)
                    self._press(tag, run)
                elif not down and tag in self._mods_down:
                    self._mods_down.discard(tag)
                    self._release(tag, run)
            elif self._owner_is_modifier() and modifier_down(keycode, flags):
                run(self._chord_key)      # another modifier joined in
            return False
        if kind in (MOUSE_DOWN, MOUSE_UP):
            t = next((t for t in trigs if t.type == "mouse" and t.button == button), None)
            if t is None:
                return False
            tag = ("m", button)
            if kind == MOUSE_DOWN:
                if swallows(t):
                    self._swallowing.add(tag)
                self._press(tag, run)
                return swallows(t)
            self._release(tag, run)
            if tag in self._swallowing:
                self._swallowing.discard(tag)
                return True
            return False
        # key / combo
        if kind == KEY_DOWN:
            if self._key_trigger(trigs, keycode, flags) is not None:
                self._swallowing.add(keycode)
                if not autorepeat:
                    self._press(keycode, run)
                return True
            if keycode in self._swallowing and autorepeat:
                return True                # still held after a modifier was let go
            if self._owner_is_modifier():
                run(self._chord_key)      # Option+L: typing with the modifier trigger
            return False
        if kind == KEY_UP and keycode in self._swallowing:
            self._swallowing.discard(keycode)
            self._release(keycode, run)
            return True
        return False

    def _key_trigger(self, trigs, keycode: int, flags: int) -> Optional[Trigger]:
        """The key / combo trigger this key-down is. While a modifier trigger owns the press its
        own modifier bit doesn't count (F5 pressed during a Right Option hold is still F5)."""
        mods = flags & MOD_MASK
        own = MODIFIER_KEYS[self._owner[1]][4] if self._owner_is_modifier() else 0
        for t in trigs:
            if t.type in ("key", "combo") and t.keycode == keycode and \
                    (mods == t.mods or (own and mods & ~own == t.mods)):
                return t
        return None

    def _owner_is_modifier(self) -> bool:
        o = self._owner
        return isinstance(o, tuple) and o[0] == "mod"

    def _press(self, tag, run) -> None:
        if self._owner is None:
            self._owner = tag
            run(self._trigger_down)
        # else: another shortcut already owns this press; ignore this one

    def _release(self, tag, run) -> None:
        if self._owner == tag:
            self._owner = None
            run(self._trigger_up)

    # -- the hold / tap state machine ----------------------------------------------------------
    def _trigger_down(self) -> None:
        with self._lock:
            if self._down:  # auto-repeat
                return
            self._down = True
            self._holding = False
            self._chord = False
            self._gen += 1
            gen = self._gen
            if not is_toggle_mode():   # toggle: decided on release (a chord must not start dictation)
                self._timer = threading.Timer(config.HOLD_THRESHOLD_S, self._threshold, args=(gen,))
                self._timer.daemon = True
                self._timer.start()
        if self.on_press is not None:
            self._call(self.on_press)

    def _chord_key(self) -> None:
        with self._lock:
            if not self._down or self._chord:
                return
            # chord (Option+L = "@"): not a tap, and not dictation
            self._chord = True
            self._gen += 1
            if self._timer:
                self._timer.cancel()
            was_holding, self._holding = self._holding, False
        if was_holding:
            self._call(self.on_hold_cancel or self.on_hold_end)

    def _threshold(self, gen: int) -> None:
        with self._lock:
            if gen != self._gen or not self._down or self._chord:
                return
            self._holding = True
        self._call(self.on_hold_start)
        # The key can come up (or turn into a chord) while on_hold_start is still running, before
        # the app is listening: its on_hold_end / on_hold_cancel then found nothing to stop. Repeat
        # it now that the hold has started (the app's handlers ignore a hold that isn't running).
        with self._lock:
            if gen == self._gen:
                return
            chord = self._chord and self._down
        self._call((self.on_hold_cancel or self.on_hold_end) if chord else self.on_hold_end)

    def _trigger_up(self) -> None:
        with self._lock:
            if not self._down:
                return
            self._down = False
            self._gen += 1
            if self._timer:
                self._timer.cancel()
            holding, chord = self._holding, self._chord
            self._holding = self._chord = False
        if holding:
            self._call(self.on_hold_end)
        elif not chord:
            self._call(self.on_tap)

    def _reset_state(self) -> bool:
        with self._lock:
            holding = self._holding
            if self._timer:
                self._timer.cancel()
            self._down = self._holding = self._chord = False
            self._gen += 1
        self._mods_down.clear()
        self._owner = None
        self._swallowing.clear()
        return holding

    # -- lifecycle -----------------------------------------------------------------------------
    def start(self) -> None:
        self._started = True
        self._start_tap()

    def stop(self) -> None:
        self._started = False
        self._stop_tap()
        self._reset_state()

    def restart(self) -> None:
        """Pick up a new trigger / mode (Settings > General)."""
        if self._reset_state():
            self._call(self.on_hold_end)
        # Matching reads the triggers on every event; only the tap itself (which events, and
        # whether it may swallow them) depends on them.
        if self._started and self._tap_spec != self._wanted_spec():
            self._stop_tap()
            self._start_tap()

    @staticmethod
    def _wanted_spec() -> tuple:
        """(which event kinds, active?): ("keys",) / ("mouse",) / both / () with no shortcut on."""
        ts = active_triggers()
        kinds = tuple(sorted({"mouse" if t.type == "mouse" else "keys" for t in ts}))
        return kinds, any(swallows(t) for t in ts)

    # -- the CGEventTap ------------------------------------------------------------------------
    def _start_tap(self) -> None:
        spec = self._wanted_spec()
        self._tap_spec = spec
        if self._work is None:
            self._work = queue.Queue()
            threading.Thread(target=self._worker, name="hotkey-worker", daemon=True).start()
        ready = threading.Event()
        th = threading.Thread(target=self._tap_main, args=(spec, ready), name="hotkey-tap",
                              daemon=True)
        self._tap_thread = th
        th.start()
        ready.wait(2.0)

    def _stop_tap(self) -> None:
        tap, loop, self._tap, self._tap_loop = self._tap, self._tap_loop, None, None
        if tap is None:
            return
        try:
            import Quartz as Q
            Q.CGEventTapEnable(tap, False)
            Q.CFMachPortInvalidate(tap)
            if loop is not None:
                Q.CFRunLoopStop(loop)
        except Exception as e:  # noqa: BLE001
            print(f"[hotkey] stopping the event tap failed: {e!r}")
        self.tap_ok = False

    @staticmethod
    def _mask(what) -> int:
        """Event mask for ("keys", "mouse"): mouse alone needs no Input Monitoring."""
        import Quartz as Q
        what = (what,) if isinstance(what, str) else tuple(what)
        mask = 0
        if "mouse" in what:
            mask |= Q.CGEventMaskBit(Q.kCGEventOtherMouseDown) | Q.CGEventMaskBit(Q.kCGEventOtherMouseUp)
        if "keys" in what:
            mask |= (Q.CGEventMaskBit(Q.kCGEventKeyDown) | Q.CGEventMaskBit(Q.kCGEventKeyUp)
                     | Q.CGEventMaskBit(Q.kCGEventFlagsChanged))
        return mask

    def _tap_main(self, spec: tuple, ready: threading.Event) -> None:
        import Quartz as Q
        what, want_active = spec
        tap = None
        try:
            if not what:      # every shortcut is off: no tap at all
                self.tap_ok = self.tap_active = False
                return
            mask = self._mask(what)
            if want_active:   # active: may swallow the trigger (needs Accessibility)
                tap = Q.CGEventTapCreate(Q.kCGSessionEventTap, Q.kCGHeadInsertEventTap,
                                         Q.kCGEventTapOptionDefault, mask, self._tap_cb, None)
                if tap is None:
                    print("[hotkey] can't create an active event tap (Accessibility not granted?): "
                          "the hotkey will also reach the focused app")
            self.tap_active = tap is not None
            if tap is None:
                tap = Q.CGEventTapCreate(Q.kCGSessionEventTap, Q.kCGHeadInsertEventTap,
                                         Q.kCGEventTapOptionListenOnly, mask, self._tap_cb, None)
            if tap is None:
                print("[hotkey] can't create the event tap: grant Input Monitoring (and "
                      "Accessibility) in System Settings > Privacy & Security, then restart Lippy")
                self.tap_ok = False
                return
            src = Q.CFMachPortCreateRunLoopSource(None, tap, 0)
            loop = Q.CFRunLoopGetCurrent()
            Q.CFRunLoopAddSource(loop, src, Q.kCFRunLoopCommonModes)
            Q.CGEventTapEnable(tap, True)
            self._tap, self._tap_loop, self.tap_ok = tap, loop, True
        except Exception as e:  # noqa: BLE001
            print(f"[hotkey] event tap failed: {e!r}")
            return
        finally:
            ready.set()
        while self._tap is tap:
            Q.CFRunLoopRunInMode(Q.kCFRunLoopDefaultMode, 1.0, False)

    def _tap_cb(self, proxy, etype, event, refcon):
        try:
            import Quartz as Q
            if etype in (Q.kCGEventTapDisabledByTimeout, Q.kCGEventTapDisabledByUserInput):
                if self._tap is not None:
                    Q.CGEventTapEnable(self._tap, True)
                return event
            ev = self._decode(etype, event)
            if ev is None:
                return event
            swallow = self.feed(*ev, run=self._post)
            return None if swallow and self.tap_active else event
        except Exception as e:  # noqa: BLE001  (never break the user's keyboard)
            print(f"[hotkey] tap callback error: {e!r}")
            return event

    @staticmethod
    def _decode(etype, event):
        """CGEvent -> (kind, keycode, flags, button, autorepeat), or None."""
        import Quartz as Q
        flags = int(Q.CGEventGetFlags(event))
        if etype in (Q.kCGEventKeyDown, Q.kCGEventKeyUp, Q.kCGEventFlagsChanged):
            kc = int(Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeycode))
            rep = bool(Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventAutorepeat))
            kind = {Q.kCGEventKeyDown: KEY_DOWN, Q.kCGEventKeyUp: KEY_UP}.get(etype, FLAGS)
            return kind, kc, flags, -1, rep
        if etype in (Q.kCGEventOtherMouseDown, Q.kCGEventOtherMouseUp):
            button = int(Q.CGEventGetIntegerValueField(event, Q.kCGMouseEventButtonNumber))
            return (MOUSE_DOWN if etype == Q.kCGEventOtherMouseDown else MOUSE_UP), -1, flags, button, False
        return None

    def _post(self, fn) -> None:
        """From the tap thread: run fn on the worker so a slow callback never stalls input."""
        if self._work is None:
            fn()
        else:
            self._work.put(fn)

    def _worker(self) -> None:
        while True:
            fn = self._work.get()
            self._call(fn)

    @staticmethod
    def _call(fn) -> None:
        try:
            fn()
        except Exception as e:  # never kill the listener thread
            print(f"[hotkey] callback error: {e!r}")
