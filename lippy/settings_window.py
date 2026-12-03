"""Settings window (menu bar > Settings…, ⌘,): a native NSWindow with one tab per area.

    General     hotkey, hold / toggle, auto-paste, preview timeout, appearance + pill glow,
                launch at login
    Camera      which camera (incl. Continuity Camera), resolution, preview
    Writing     cleanup level, per-app writing style, Claude model + fast mode
    Vocabulary  team profile, personal dictionary + phrases, learned corrections
    Account     Claude API key (set / test / remove), or the team sign-in
    Advanced    'Hey Lippy' (beta) + calibration, stage view, data folder, logging, extras

Everything is read from and written to lippy/settings.py; SilentApp subscribes to that store and
applies changes live (hotkey listener, camera, org, model...). Values pinned by a LIPPY_*
environment variable are shown with a note, since the variable wins.

Pure helpers (phrase ids, style overrides, file round-trips) are module functions so tests can
use them without a window server.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional

from lippy import config, settings

TABS = (("general", "General"), ("camera", "Camera"), ("writing", "Writing"),
        ("vocab", "Vocabulary"), ("account", "Account"), ("advanced", "Advanced"))
WIN_W, WIN_H = 680, 600
LABEL_X, LABEL_W = 16, 170
CTL_X = LABEL_X + LABEL_W + 12

MODELS = (("claude-opus-5-5", "Claude Opus 5.5 (most accurate)"),
          ("claude-sonnet-5-5", "Claude Sonnet 5.5 (cheaper)"))
# Per dictation: ~3k system tokens (mostly cached) + ~150 output tokens; list prices Nov 2026.
COST_HINT = {
    ("claude-opus-5-5", True): "Opus fast mode: about 0.4 s quicker per dictation; $8 / $40 per "
                               "million tokens (2× standard), roughly 1¢ per dictation.",
    ("claude-opus-5-5", False): "Opus standard: $4 / $20 per million tokens, roughly half a cent "
                                "per dictation.",
    ("claude-sonnet-5-5", False): "Sonnet: $2 / $10 per million tokens, roughly a quarter of a cent "
                                  "per dictation; a little less accurate on mangled lip reading.",
}
PREVIEW_TIMEOUTS = (5.0, 10.0, 20.0, 30.0, 60.0)
STYLE_TITLES = {"prompt": "Prompt (AI tools)", "chat": "Chat", "email": "Email", "doc": "Document"}
RESOLUTION_TITLES = (("auto", "Automatic (1280×720 when the camera has it)"),
                     ("1280x720", "1280×720"), ("640x480", "640×480 (lightest)"))


# ----------------------------------------------------------------------------- pure helpers
def cost_hint(model: str, fast: bool) -> str:
    return COST_HINT.get((model, bool(fast) and model == "claude-opus-5-5"),
                         COST_HINT.get((model, False), ""))


def style_overrides(table: dict[str, str]) -> dict[str, str]:
    """settings 'app_styles' for an edited table: entries that differ from the shipped
    config.DEFAULT_APP_STYLES, plus "default" for shipped entries the user removed."""
    out = {b: s for b, s in table.items() if config.DEFAULT_APP_STYLES.get(b) != s}
    for b in config.DEFAULT_APP_STYLES:
        if b not in table:
            out[b] = "default"
    return out


def read_dictionary(path: Path) -> list[str]:
    try:
        return [ln.strip() for ln in Path(path).read_text().splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")]
    except OSError:
        return []


def write_dictionary(path: Path, terms: list[str]) -> None:
    terms = list(dict.fromkeys(t.strip() for t in terms if t.strip()))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("# Your own terms (Settings > Vocabulary), one per line. Added to Lippy's dictionary.\n"
                 + "".join(t + "\n" for t in terms))


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (s[:40].rstrip("_") or "phrase")


def read_phrases(path: Path) -> dict[str, str]:
    import yaml
    try:
        data = yaml.safe_load(Path(path).read_text()) or {}
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def phrases_from_lines(lines: list[str], existing: dict[str, str]) -> dict[str, str]:
    """One phrase per line -> {id: text}, keeping the ids of phrases that were already there."""
    by_text = {v.strip(): k for k, v in existing.items()}
    out: dict[str, str] = {}
    for line in lines:
        text = line.strip()
        if not text or text in out.values():
            continue
        pid = by_text.get(text) or _slug(text)
        base, n = pid, 2
        while pid in out:
            pid, n = f"{base}_{n}", n + 1
        out[pid] = text
    return out


def write_phrases(path: Path, phrases: dict[str, str]) -> None:
    import yaml
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("# Your own phrases (Settings > Vocabulary): id -> exact text. Merged over Lippy's.\n"
                 + (yaml.safe_dump(phrases, allow_unicode=True, sort_keys=False) if phrases else ""))


def org_choices() -> list[tuple[str, str]]:
    out = [("", "Generic (software engineer)")]
    try:
        for p in sorted(Path(config.ORGS_DIR).glob("*.yaml")):
            out.append((p.stem, p.stem.capitalize()))
    except OSError:
        pass
    if config.ORG and config.ORG not in [v for v, _ in out]:
        out.append((config.ORG, config.ORG))
    return out


def app_display_name(bundle_id: str) -> str:
    try:
        from AppKit import NSWorkspace
        from Foundation import NSFileManager
        url = NSWorkspace.sharedWorkspace().URLForApplicationWithBundleIdentifier_(bundle_id)
        if url is not None:
            name = str(NSFileManager.defaultManager().displayNameAtPath_(url.path()))
            return name[:-4] if name.endswith(".app") else name
    except Exception:  # noqa: BLE001
        pass
    return bundle_id


def override_note(name: str) -> str:
    var = config.env_override(name)
    return f"Set by {var} in the environment; that wins over this setting." if var else ""


# ----------------------------------------------------------------------------- AppKit side
def show(app, tab: Optional[str] = None, menubar=None) -> None:
    """Open (or bring forward) the Settings window. Main thread only."""
    global _controller
    if _controller is None:
        _controller = SettingsController(app, menubar)
    _controller.menubar = menubar or _controller.menubar
    _controller.show(tab)


_controller = None


def _objc():
    import objc
    from AppKit import NSObject, NSView

    class LippySettingsFlippedView(NSView):
        def isFlipped(self):
            return True

    class LippySettingsTarget(NSObject):
        def initWithFn_(self, fn):
            self = objc.super(LippySettingsTarget, self).init()
            if self is None:
                return None
            self.fn = fn
            return self

        def fire_(self, sender):
            try:
                self.fn(sender)
            except Exception as e:  # noqa: BLE001
                print("settings action failed:", repr(e), flush=True)

    class LippySettingsTable(NSObject):
        """Cell-based NSTableView data source + delegate over a list of row tuples."""

        def init(self):
            self = objc.super(LippySettingsTable, self).init()
            if self is None:
                return None
            self.rows, self.on_select = [], None
            return self

        def numberOfRowsInTableView_(self, tv):
            return len(self.rows)

        def tableView_objectValueForTableColumn_row_(self, tv, col, row):
            try:
                return str(self.rows[row][int(col.identifier())])
            except Exception:  # noqa: BLE001
                return ""

        def tableViewSelectionDidChange_(self, note):
            if self.on_select:
                try:
                    self.on_select(int(note.object().selectedRow()))
                except Exception as e:  # noqa: BLE001
                    print("settings table select failed:", repr(e), flush=True)

    class LippySettingsWindowDelegate(NSObject):
        def windowWillClose_(self, note):
            ctl = getattr(self, "ctl", None)
            if ctl is not None:
                ctl._closed()

    return (LippySettingsFlippedView, LippySettingsTarget, LippySettingsTable,
            LippySettingsWindowDelegate)


_CLASSES = None


def _classes():
    global _CLASSES
    if _CLASSES is None:
        _CLASSES = _objc()
    return _CLASSES


def _scroll_origin(view):
    try:
        if view is not None and view.isKindOfClass_(__import__("AppKit").NSScrollView):
            return view.contentView().bounds().origin
    except Exception:  # noqa: BLE001
        pass
    return None


def _restore_scroll(view, origin) -> None:
    try:
        if view.isKindOfClass_(__import__("AppKit").NSScrollView):
            view.contentView().scrollToPoint_(origin)
            view.reflectScrolledClipView_(view.contentView())
    except Exception:  # noqa: BLE001
        pass


class _Form:
    """Top-down layout on a flipped view: label column on the left, controls on the right."""

    def __init__(self, ctl: "SettingsController", width: float, height: float):
        from Foundation import NSMakeRect
        Flipped = _classes()[0]
        self.ctl, self.w = ctl, width
        self.view = Flipped.alloc().initWithFrame_(NSMakeRect(0, 0, width, height))
        self.y = 14.0

    def scrolled(self):
        """The finished form: its view, or (when it grew taller than the tab) the view in a
        vertical scroll view."""
        from AppKit import NSScrollView
        fr = self.view.frame()
        need = self.y + 10
        if need <= fr.size.height:
            return self.view
        sv = NSScrollView.alloc().initWithFrame_(fr)
        sv.setHasVerticalScroller_(True)
        sv.setAutohidesScrollers_(True)
        sv.setBorderType_(0)
        sv.setDrawsBackground_(False)
        fr.size.height = need
        self.view.setFrame_(fr)
        sv.setDocumentView_(self.view)
        return sv

    # -- primitives
    def _label(self, text, size=13.0, bold=False, secondary=False, color=None):
        from AppKit import NSColor, NSFont, NSTextField
        lab = NSTextField.labelWithString_(text)
        lab.setFont_(NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size))
        if color is not None:
            lab.setTextColor_(color)
        elif secondary:
            lab.setTextColor_(NSColor.secondaryLabelColor())
        return lab

    def place(self, v, x, w, h, dy=None):
        from Foundation import NSMakeRect
        v.setFrame_(NSMakeRect(x, self.y, w, h))
        self.view.addSubview_(v)
        if dy is not None:
            self.y += dy
        return v

    def heading(self, text):
        if self.y > 20:
            self.y += 8
        self.place(self._label(text, 13.0, bold=True), LABEL_X, self.w - 2 * LABEL_X, 18, 26)

    def note(self, text, x=CTL_X, color=None, size=11.0):
        if not text:
            return None
        from Foundation import NSMakeRect
        lab = self._label(text, size, secondary=color is None, color=color)
        lab.setLineBreakMode_(0)  # word wrap
        lab.setUsesSingleLineMode_(False)
        lab.cell().setWraps_(True)
        w = self.w - x - LABEL_X
        h = lab.cell().cellSizeForBounds_(NSMakeRect(0, 0, w, 10000)).height
        self.place(lab, x, w, h, h + 8)
        return lab

    def _row_label(self, text):
        from AppKit import NSTextAlignmentRight
        lab = self._label(text)
        lab.setAlignment_(NSTextAlignmentRight)
        self.place(lab, LABEL_X, LABEL_W, 20)

    def control(self, label, ctl, w, h=24):
        if label:
            y0 = self.y
            self.y += (h - 20) / 2 + 1
            self._row_label(label)
            self.y = y0
        return self.place(ctl, CTL_X, w, h, h + 8)

    def popup(self, label, items, current, fn: Callable[[object], None], w=300, enabled=True):
        from AppKit import NSPopUpButton
        from Foundation import NSMakeRect
        p = NSPopUpButton.alloc().initWithFrame_pullsDown_(NSMakeRect(0, 0, w, 26), False)
        for _, title in items:
            p.addItemWithTitle_(title)
        values = [v for v, _ in items]
        if current in values:
            p.selectItemAtIndex_(values.index(current))
        self.ctl.bind(p, lambda s: fn(values[int(s.indexOfSelectedItem())]))
        p.setEnabled_(enabled)
        return self.control(label, p, w, 26)

    def checkbox(self, title, value, fn: Callable[[bool], None], enabled=True, label=""):
        from AppKit import NSButton
        b = NSButton.checkboxWithTitle_target_action_(title, None, None)
        b.setState_(1 if value else 0)
        b.setEnabled_(enabled)
        self.ctl.bind(b, lambda s: fn(bool(s.state())))
        w = b.fittingSize().width + 4
        return self.control(label, b, min(w, self.w - CTL_X - LABEL_X), 20)

    def button(self, title, fn, enabled=True):
        from AppKit import NSButton
        b = NSButton.buttonWithTitle_target_action_(title, None, None)
        self.ctl.bind(b, lambda s: fn())
        b.setEnabled_(enabled)
        return b

    def buttons(self, specs, x=CTL_X, label=""):
        """A row of push buttons: [(title, fn) or (title, fn, enabled)]."""
        if label:
            y0 = self.y
            self.y += 4
            self._row_label(label)
            self.y = y0
        out = []
        for spec in specs:
            title, fn, *rest = spec
            b = self.button(title, fn, *(rest or [True]))
            w = b.fittingSize().width + 2
            self.place(b, x, w, 28)
            x += w + 6
            out.append(b)
        self.y += 36
        return out

    def text_editor(self, text, x, w, h, mono=False):
        from AppKit import NSFont, NSScrollView, NSTextView
        from Foundation import NSMakeRect
        sv = NSScrollView.alloc().initWithFrame_(NSMakeRect(0, 0, w, h))
        sv.setHasVerticalScroller_(True)
        sv.setBorderType_(2)  # bezel
        tv = NSTextView.alloc().initWithFrame_(NSMakeRect(0, 0, w, h))
        tv.setRichText_(False)
        tv.setAutomaticQuoteSubstitutionEnabled_(False)
        tv.setAutomaticSpellingCorrectionEnabled_(False)
        tv.setFont_(NSFont.userFixedPitchFontOfSize_(12) if mono else NSFont.systemFontOfSize_(12))
        tv.setString_(text)
        tv.setVerticallyResizable_(True)
        tv.setAutoresizingMask_(2)  # width sizable
        sv.setDocumentView_(tv)
        self.place(sv, x, w, h)
        return tv

    def table(self, columns: list[tuple[str, float]], rows, h, on_select=None, x=LABEL_X):
        from AppKit import NSScrollView, NSTableColumn, NSTableView
        from Foundation import NSMakeRect
        Table = _classes()[2]
        w = self.w - x - LABEL_X
        sv = NSScrollView.alloc().initWithFrame_(NSMakeRect(0, 0, w, h))
        sv.setHasVerticalScroller_(True)
        sv.setBorderType_(2)
        tv = NSTableView.alloc().initWithFrame_(NSMakeRect(0, 0, w, h))
        for i, (title, cw) in enumerate(columns):
            col = NSTableColumn.alloc().initWithIdentifier_(str(i))
            col.headerCell().setStringValue_(title)
            col.setWidth_(cw)
            col.setEditable_(False)
            tv.addTableColumn_(col)
        tv.setUsesAlternatingRowBackgroundColors_(True)
        src = Table.alloc().init()
        src.rows, src.on_select = list(rows), on_select
        tv.setDataSource_(src)
        tv.setDelegate_(src)
        self.ctl.keep(src)
        sv.setDocumentView_(tv)
        self.place(sv, x, w, h, h + 8)
        return tv, src


class SettingsController:
    def __init__(self, app, menubar=None):
        self.app, self.menubar = app, menubar
        self.window = None
        self.tabview = None
        self._keep: list = []          # targets / data sources (AppKit holds them weakly)
        self._unsub = None
        self._key_result = ""
        self._dirty_vocab = False

    # -- plumbing
    def keep(self, obj):
        self._keep.append(obj)
        return obj

    def bind(self, control, fn):
        Target = _classes()[1]
        t = self.keep(Target.alloc().initWithFn_(fn))
        control.setTarget_(t)
        control.setAction_("fire:")

    def _set(self, **changes):
        try:
            settings.update(**changes)
        except Exception as e:  # noqa: BLE001
            self._alert("Could not save settings", str(e))

    def _app_call(self, name, *args, fallback: Optional[dict] = None):
        fn = getattr(self.app, name, None)
        if callable(fn):
            fn(*args)
        elif fallback:
            self._set(**fallback)

    # -- window
    def _build_window(self):
        from AppKit import NSTabView, NSTabViewItem, NSWindow
        from Foundation import NSMakeRect
        WinDelegate = _classes()[3]
        style = 1 | 2 | 4  # titled | closable | miniaturizable
        w = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, WIN_W, WIN_H), style, 2, False)
        w.setTitle_("Lippy Settings")
        w.setReleasedWhenClosed_(False)
        try:
            w.setToolbarStyle_(3)   # NSWindowToolbarStylePreference
        except Exception:  # noqa: BLE001
            pass
        d = WinDelegate.alloc().init()
        d.ctl = self
        self._delegate = d
        w.setDelegate_(d)
        tv = NSTabView.alloc().initWithFrame_(NSMakeRect(12, 12, WIN_W - 24, WIN_H - 20))
        for ident, label in TABS:
            item = NSTabViewItem.alloc().initWithIdentifier_(ident)
            item.setLabel_(label)
            tv.addTabViewItem_(item)
        w.contentView().addSubview_(tv)
        self.window, self.tabview = w, tv
        self.refresh(all_tabs=True)
        w.center()

    def show(self, tab: Optional[str] = None):
        from AppKit import NSApplication
        if self.window is None:
            self._build_window()
        else:
            self.refresh(all_tabs=True)
        if tab:
            self.select(tab)
        if self._unsub is None:
            self._unsub = settings.subscribe(self._on_settings)
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        self.window.makeKeyAndOrderFront_(None)

    def select(self, tab: str):
        idx = self.tabview.indexOfTabViewItemWithIdentifier_(tab)
        if 0 <= idx < len(TABS):
            self.tabview.selectTabViewItemAtIndex_(idx)

    def _closed(self):
        self._hotkey_record_stop()
        if self._unsub:
            self._unsub()
            self._unsub = None
        try:
            from AppKit import NSApplication
            NSApplication.sharedApplication().deactivate()
        except Exception:  # noqa: BLE001
            pass

    def _on_settings(self, changed: dict):
        self._refresh_soon()

    def _refresh_soon(self, all_tabs: bool = False):
        from PyObjCTools import AppHelper
        AppHelper.callAfter(self.refresh, all_tabs)

    def refresh(self, all_tabs: bool = False):
        """Rebuild the tabs from current values (the Vocabulary editors only when asked, so
        unsaved text there survives other changes)."""
        if self.tabview is None:
            return
        # Targets of the views being replaced stay alive one more rebuild (an action may still
        # be running on them).
        self._keep_prev, self._keep = self._keep, []
        for ident, _ in TABS:
            if ident == "vocab" and not all_tabs and self._vocab_built:
                continue
            item = self.tabview.tabViewItemAtIndex_(self.tabview.indexOfTabViewItemWithIdentifier_(ident))
            scroll = _scroll_origin(item.view())
            try:
                view = getattr(self, "_tab_" + ident)()
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                f = self._form()
                f.note(f"This tab failed to load: {e!r}", x=LABEL_X)
                view = f.view
            item.setView_(view)
            if scroll is not None:               # a rebuilt long tab stays where it was scrolled
                _restore_scroll(view, scroll)
        self._vocab_built = True

    _vocab_built = False

    def _form(self) -> _Form:
        r = self.tabview.contentRect() if self.tabview is not None else None
        w = r.size.width if r is not None else WIN_W - 40
        h = r.size.height if r is not None else WIN_H - 60
        return _Form(self, w, h)

    # -- hotkey (Settings > General): up to hotkey.MAX_SHORTCUTS shortcuts, each recorded from
    # any key / combo / modifier / mouse button, switched on or off, changed or removed
    _hk_rec = None          # hotkey.Recorder while a shortcut is being recorded
    _hk_target = None       # "__new__" (Add Shortcut…) or the id of the shortcut being changed
    _hk_monitor = None
    _hk_prompt = None       # the prompt label (updated in place while recording)
    _hk_msg = ""            # why the last recorded shortcut wasn't used (duplicate, full)
    HK_NAME_W = 204         # the checkbox column (name of the shortcut)

    def _hotkey_rows(self, f: "_Form"):
        from AppKit import NSColor
        from lippy import hotkey
        sc = hotkey.shortcuts()
        self._hk_row_views = []
        for i, s in enumerate(sc):
            recording = self._hk_rec is not None and self._hk_target == s.id
            y0 = f.y
            box = f.checkbox(hotkey.long_label(s.trigger), s.enabled,
                             lambda v, sid=s.id: self._hotkey_set_enabled(sid, v),
                             label="Shortcuts:" if i == 0 else "")
            box.setToolTip_("Switch this shortcut on or off")
            fr = box.frame()
            fr.size.width = min(fr.size.width, self.HK_NAME_W - 8)
            box.setFrame_(fr)
            f.y = y0 - 4
            ch = f.button("Cancel" if recording else "Change…",
                          lambda sid=s.id: self._hotkey_record_toggle(sid))
            ch.setToolTip_("Record a different key, combo or mouse button for this shortcut")
            x = CTL_X + self.HK_NAME_W
            cw = max(ch.fittingSize().width + 2, 84)
            f.place(ch, x, cw, 28)
            rm = self._remove_button(lambda sid=s.id: self._hotkey_remove(sid))
            rm.setEnabled_(len(sc) > 1)
            rm.setToolTip_("Remove this shortcut" if len(sc) > 1 else
                           "Your only shortcut: switch it off instead, or add another first")
            f.place(rm, x + cw + 4, max(rm.fittingSize().width, 36), 28)
            f.y = y0 + 28
            self._hk_row_views.append((s.id, box, ch, rm))
        adding = self._hk_rec is not None and self._hk_target == "__new__"
        self._hk_add_button = f.buttons([("Cancel" if adding else "Add Shortcut…",
                                          lambda: self._hotkey_record_toggle("__new__"),
                                          adding or len(sc) < hotkey.MAX_SHORTCUTS)])[0]
        f.y -= 6
        if self._hk_rec is not None:
            self._hk_prompt = f.note("Press the key, key combo or mouse button you want… (Esc to "
                                     "cancel; for a mouse button keep the pointer over this window)",
                                     color=NSColor.controlAccentColor())
        if self._hk_msg:
            f.note(self._hk_msg, color=NSColor.systemOrangeColor())
        f.note(override_note("HOTKEY") or override_note("HOTKEY_TRIGGER")
               or override_note("HOTKEY_TRIGGERS"))
        active = hotkey.active_triggers()
        if not active:
            f.note("Every shortcut is off, so dictation starts only from the pill or the menu bar. "
                   "Switch one on to dictate from the keyboard again.",
                   color=NSColor.systemOrangeColor())
        for t in active:
            warn = hotkey.risk(t)
            if warn:
                f.note(warn, color=NSColor.systemOrangeColor())
        hk = getattr(self.app, "hotkey", None)
        blocked = [t for t in active if hotkey.swallows(t)]
        if blocked and hk is not None and getattr(hk, "tap_ok", False) \
                and not getattr(hk, "tap_active", True):
            names = hotkey.labels_text([*blocked], max_names=hotkey.MAX_SHORTCUTS)
            f.note(f"Without Accessibility permission {names} also reaches the app you're using. "
                   "Grant it, then restart Lippy.", color=NSColor.systemOrangeColor())

    def _remove_button(self, fn):
        from AppKit import NSButton, NSImage
        img = NSImage.imageNamed_("NSRemoveTemplate")
        if img is not None:
            b = NSButton.buttonWithImage_target_action_(img, None, None)
        else:
            b = NSButton.buttonWithTitle_target_action_("−", None, None)
        try:
            b.setAccessibilityLabel_("Remove shortcut")
        except Exception:  # noqa: BLE001
            pass
        self.bind(b, lambda s: fn())
        return b

    def _hotkey_save(self, sc):
        from lippy import hotkey
        self._set(**hotkey.shortcut_settings(sc))

    def _hotkey_set_enabled(self, sid: str, on: bool):
        from lippy import hotkey
        self._hk_msg = ""
        self._hotkey_save(hotkey.set_shortcut_enabled(hotkey.shortcuts(), sid, on))

    def _hotkey_remove(self, sid: str):
        from lippy import hotkey
        self._hk_msg = ""
        if self._hk_target == sid:
            self._hotkey_record_stop()
        self._hotkey_save(hotkey.remove_shortcut(hotkey.shortcuts(), sid))

    def _hotkey_record_toggle(self, target: str = "__new__"):
        if self._hk_rec is None or self._hk_target != target:
            self._hotkey_record_start(target)
        else:
            self._hotkey_record_stop()
        self._refresh_soon()

    def _hotkey_record_start(self, target: str = "__new__"):
        from AppKit import NSEvent
        from lippy import hotkey
        self._hotkey_record_stop()
        self._hk_msg = ""
        self._hk_rec, self._hk_target = hotkey.Recorder(), target
        self._hotkey_suspend(True)     # so a current shortcut can be recorded again (not swallowed)
        # keyDown | flagsChanged | otherMouseDown | leftMouseDown | rightMouseDown
        mask = (1 << 10) | (1 << 12) | (1 << 25) | (1 << 1) | (1 << 3)
        self._hk_monitor = NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
            mask, self._hotkey_event)

    def _hotkey_record_stop(self):
        mon, self._hk_monitor, self._hk_rec, self._hk_prompt = self._hk_monitor, None, None, None
        if mon is not None:
            from AppKit import NSEvent
            NSEvent.removeMonitor_(mon)
            self._hotkey_suspend(False)

    def _hotkey_suspend(self, on: bool):
        hk = getattr(self.app, "hotkey", None)
        if hk is not None and hasattr(hk, "set_suspended"):
            hk.set_suspended(on)

    def _hotkey_event(self, event):
        """NSEvent local monitor while recording: returns None to keep the event from the window."""
        rec = self._hk_rec
        if rec is None:
            return event
        try:
            t = int(event.type())
            if t == 10:                                   # keyDown
                kind, val = rec.key_down(int(event.keyCode()), int(event.modifierFlags()),
                                         str(event.charactersIgnoringModifiers() or ""))
            elif t == 12:                                 # flagsChanged
                kind, val = rec.flags_changed(int(event.keyCode()), int(event.modifierFlags()))
            else:                                         # mouse
                kind, val = rec.mouse_down(int(event.buttonNumber()))
        except Exception as e:  # noqa: BLE001
            print("hotkey recording failed:", repr(e), flush=True)
            return event
        if kind == "refuse" and self._hk_prompt is not None:
            self._hk_prompt.setStringValue_(val + " Try another, or press Esc.")
        elif kind in ("trigger", "cancel"):
            from PyObjCTools import AppHelper
            target = self._hk_target
            self._hotkey_record_stop()
            if kind == "trigger":
                AppHelper.callAfter(self._hotkey_confirm, val, target)
            self._refresh_soon()
        return event if t in (1, 3) else None             # clicks still reach the window

    def _hotkey_confirm(self, t, target: Optional[str] = "__new__"):
        """A recorded trigger: refuse a duplicate, warn about risky ones (use it / pick again /
        cancel), then add it (target "__new__") or put it in place of shortcut `target`."""
        from AppKit import NSAlert
        from lippy import hotkey
        sc = hotkey.shortcuts()
        target = target or "__new__"
        if target == "__new__":
            new, err = hotkey.add_shortcut(sc, t)
        else:
            new, err = hotkey.replace_shortcut(sc, target, t)
        if err:
            self._hk_msg = err
            self._refresh_soon()
            return
        warn = hotkey.risk(t)
        if warn:
            a = NSAlert.alloc().init()
            a.setMessageText_(f"Use {hotkey.describe(t)} as a dictation shortcut?")
            a.setInformativeText_(warn)
            a.addButtonWithTitle_(f"Use {hotkey.describe(t)}")
            a.addButtonWithTitle_("Pick Again")
            a.addButtonWithTitle_("Cancel")
            r = int(a.runModal())
            if r == 1001:                                 # Pick Again
                self._hotkey_record_start(target)
                self._refresh_soon()
                return
            if r != 1000:
                return
        self._hk_msg = ""
        self._hotkey_save(new)

    # -- tabs
    def _tab_general(self):
        from lippy import hotkey
        f = self._form()
        f.heading("Dictation")
        self._hotkey_rows(f)
        modes = [("hold", "Hold to mouth, release to finish"),
                 ("toggle", "Tap to start, tap again to finish")]
        f.popup("Mode:", modes, config.HOTKEY_MODE, lambda v: self._set(hotkey_mode=v), w=300)
        key = hotkey.labels_text()
        f.note(f"Hold {key} while you mouth the words. A short tap pastes the preview."
               if config.HOTKEY_MODE == "hold" else
               f"Tap {key} to start, mouth the words, tap again to finish. A tap also pastes the preview.")

        f.heading("Results")
        f.checkbox("Paste right away when Lippy is sure", bool(getattr(self.app, "auto_paste_on",
                                                                          config.AUTO_PASTE)),
                   lambda v: self._app_call("set_auto_paste", v, fallback={"auto_paste": v}))
        f.note("Otherwise every result waits in the preview for a nod, a tap or a click.")
        from lippy import wake
        f.popup("Nod to paste:", list(wake.NOD_SENSITIVITY_CHOICES),
                wake.normalize_nod_sensitivity(settings.get("nod_sensitivity")),
                self._set_nod_sensitivity, w=230)
        f.note("If small head movements paste by accident, pick Low. If you have to nod twice, pick High.")
        cur = float(config.PREVIEW_TIMEOUT_S)
        opts = list(PREVIEW_TIMEOUTS) + ([cur] if cur not in PREVIEW_TIMEOUTS else [])
        f.popup("Preview stays up for:", [(v, f"{v:g} seconds") for v in sorted(opts)], cur,
                lambda v: self._set(preview_timeout_s=float(v)), w=160)

        self._look_section(f)

        f.heading("Startup")
        li = _login_item()
        state = li.is_enabled() if li else None
        f.checkbox("Open Lippy when you log in", bool(state), self._set_login, enabled=state is not None)
        if state is None:
            f.note("Available when Lippy runs as Lippy.app (not from a terminal), or approve it in "
                   "System Settings > General > Login Items.")
        return f.scrolled()

    def _look_section(self, f: "_Form"):
        from lippy import appearance
        f.heading("Look")
        cur = str(settings.get("appearance") or "system")
        f.popup("Appearance:", list(appearance.CHOICES), cur, self._set_appearance, w=140)
        glow = bool(settings.get("pill_glow"))
        y0 = f.y
        box = f.checkbox("Glow around the pill while listening", glow, self._set_glow)
        y1 = f.y
        f.y = y0 + 1
        x = CTL_X + box.frame().size.width + 12
        lab = f._label("Style:")
        lw = lab.fittingSize().width + 2
        f.place(lab, x, lw, 20)
        f.y = y0 - 3
        style = appearance.normalize_glow_style(settings.get("pill_glow_style"))
        self._glow_style_popup = f.popup("", list(appearance.GLOW_STYLES), style,
                                         self._set_glow_style, w=130, enabled=glow)
        p = self._glow_style_popup
        try:
            p.setAccessibilityLabel_("Glow style")
            p.setToolTip_("Automatic: Chromatic in light mode, Metallic in dark mode")
        except Exception:  # noqa: BLE001
            pass
        fr = p.frame()
        fr.origin.x = x + lw + 4
        p.setFrame_(fr)
        f.y = max(y1, f.y)

    def _set_nod_sensitivity(self, value):
        self._set(nod_sensitivity=value)
        try:
            from lippy import wake
            wake.set_nod_sensitivity(value)   # instant; the app's settings subscription repeats it
        except Exception:  # noqa: BLE001
            pass

    def _set_appearance(self, value):
        self._set(appearance=value)
        try:
            from lippy import appearance
            appearance.apply(value)       # instant; the app's settings subscription repeats it
        except Exception:  # noqa: BLE001
            pass

    def _set_glow(self, on: bool):
        p = getattr(self, "_glow_style_popup", None)
        if p is not None:
            p.setEnabled_(bool(on))
        self._set(pill_glow=bool(on))
        self._apply_pill()

    def _set_glow_style(self, value):
        self._set(pill_glow_style=value)
        self._apply_pill()

    def _apply_pill(self):
        try:
            from lippy import appearance
            appearance.apply_pill(getattr(self.app, "pill", None))
        except Exception:  # noqa: BLE001
            pass

    def _set_login(self, on: bool):
        li = _login_item()
        ok = bool(li and li.set_enabled(on))
        self._set(launch_at_login=on)
        if not ok:
            self._alert("Couldn't change the login item",
                        "Open System Settings > General > Login Items to allow Lippy.")

    def _tab_camera(self):
        from lippy import capture
        f = self._form()
        f.heading("Camera")
        cams = capture.list_cameras()
        items = [("", "System default")] + [(c["unique_id"], c["name"]) for c in cams]
        cur = config.CAMERA_UNIQUE_ID
        if cur and cur not in [c["unique_id"] for c in cams]:
            items.append((cur, "Saved camera (not connected)"))
        f.popup("Camera:", items, cur, lambda v: self._set(camera_unique_id=v), w=320)
        f.note(override_note("CAMERA_UNIQUE_ID"))
        f.note("An iPhone (Continuity Camera) or USB webcam shows up here when it's connected. "
               "If the chosen camera is missing, Lippy uses the default one.")
        f.popup("Resolution:", list(RESOLUTION_TITLES), config.CAMERA_RESOLUTION,
                lambda v: self._set(camera_resolution=v), w=320)
        cam = getattr(self.app, "camera", None)
        size = getattr(cam, "size", None)
        if size:
            name = next((c["name"] for c in cams if c["unique_id"] == getattr(cam, "unique_id", "")),
                        "the default camera")
            f.note(f"Now: {size[0]}×{size[1]} from {name}.")
        f.buttons([("Refresh List", lambda: self._refresh_soon())])

        f.heading("Preview")
        from Foundation import NSMakeRect
        frame = NSMakeRect(CTL_X, f.y, 320, 180)
        view = None
        try:
            from lippy.camera_check import make_preview_view
            view = make_preview_view(self.app, frame)
        except Exception:  # noqa: BLE001  (module not in this build, or no camera yet)
            view = None
        if view is not None:
            f.place(view, CTL_X, 320, 180, 188)
        else:
            f.note("Live preview isn't available in this build. Set up Lippy… in the menu bar "
                   "checks your framing and lighting.")
        return f.view

    def _tab_writing(self):
        f = self._form()
        f.heading("Cleanup")
        level = getattr(getattr(self.app, "level", None), "value", config.CLEANUP_LEVEL)
        f.popup("Cleanup:", [("light", "Light: fix lip-reading errors, keep my words"),
                             ("full", "Full: rewrite into clean prose")], level,
                lambda v: self._app_call("set_level", v, fallback={"cleanup_level": v}), w=340)
        models = list(MODELS)
        if config.CLAUDE_MODEL not in [m for m, _ in models]:
            models.append((config.CLAUDE_MODEL, config.CLAUDE_MODEL))
        f.popup("Claude model:", models, config.CLAUDE_MODEL, lambda v: self._set(claude_model=v), w=340)
        f.note(override_note("CLAUDE_MODEL"))
        is_opus = config.CLAUDE_MODEL == "claude-opus-5-5"
        fast = config.CLAUDE_SPEED == "fast"
        f.checkbox("Fast mode", fast and is_opus, lambda v: self._set(claude_fast=v), enabled=is_opus)
        f.note(cost_hint(config.CLAUDE_MODEL, fast))

        f.heading("Screen context")
        f.checkbox("Send a little on-screen text with each request",
                   bool(settings.get("screen_context", True)), lambda v: self._set(screen_context=v))
        f.note("Helps Claude spell names and identifiers: the window and tab title, selected text and "
               "up to 400 characters before your cursor. Never password fields, never while a password "
               "manager is in front; not stored or logged.")

        f.heading("Writing style per app")
        f.note("Lippy writes differently for the app you're in: Prompt keeps your words for AI "
               "tools, Chat is short and casual, Email and Document are full sentences. Other apps "
               f"use {STYLE_TITLES.get(config.DEFAULT_STYLE, config.DEFAULT_STYLE)}.", x=LABEL_X)
        table = dict(config.APP_STYLES)
        rows = sorted(((app_display_name(b), b, STYLE_TITLES.get(s, s)) for b, s in table.items()),
                      key=lambda r: r[0].lower())
        self._style_rows = rows
        tv, _src = f.table([("App", 170), ("Bundle ID", 230), ("Style", 140)], rows, 128,
                           on_select=self._style_selected)
        self._style_table = tv
        styles = [(s, STYLE_TITLES[s]) for s in config.STYLE_CHOICES]
        self._style_popup = f.popup("Style for selected app:", styles, None, self._style_changed,
                                    w=200, enabled=False)
        f.y -= 4
        f.buttons([("Add App…", self._style_add), ("Remove", self._style_remove),
                   ("Reset to Defaults", self._style_reset)])
        return f.view

    def _style_table_dict(self) -> dict[str, str]:
        return dict(config.APP_STYLES)

    def _save_styles(self, table: dict[str, str]):
        self._set(app_styles=style_overrides(table))

    def _style_selected(self, row: int):
        p = getattr(self, "_style_popup", None)
        if p is None:
            return
        if row < 0 or row >= len(self._style_rows):
            p.setEnabled_(False)
            return
        style = config.APP_STYLES.get(self._style_rows[row][1], config.DEFAULT_STYLE)
        p.setEnabled_(True)
        p.selectItemAtIndex_(list(config.STYLE_CHOICES).index(style))

    def _style_changed(self, style):
        row = int(self._style_table.selectedRow())
        if row < 0:
            return
        table = self._style_table_dict()
        table[self._style_rows[row][1]] = style
        self._save_styles(table)

    def _style_remove(self):
        row = int(self._style_table.selectedRow())
        if row < 0:
            return
        table = self._style_table_dict()
        table.pop(self._style_rows[row][1], None)
        self._save_styles(table)

    def _style_reset(self):
        self._set(app_styles={})

    def _style_add(self):
        from AppKit import NSBundle, NSOpenPanel
        from Foundation import NSURL
        panel = NSOpenPanel.openPanel()
        panel.setCanChooseFiles_(True)
        panel.setCanChooseDirectories_(False)
        panel.setAllowsMultipleSelection_(False)
        panel.setDirectoryURL_(NSURL.fileURLWithPath_("/Applications"))
        try:
            panel.setAllowedFileTypes_(["app"])
        except Exception:  # noqa: BLE001
            pass
        panel.setPrompt_("Add")
        panel.setMessage_("Choose an app to give its own writing style")
        if panel.runModal() != 1:
            return
        url = panel.URL()
        bundle = NSBundle.bundleWithURL_(url) if url is not None else None
        bid = str(bundle.bundleIdentifier() or "") if bundle is not None else ""
        if not bid:
            self._alert("That isn't an app", "Choose an application (.app).")
            return
        table = self._style_table_dict()
        table.setdefault(bid, "chat")
        self._save_styles(table)

    def _tab_vocab(self):
        f = self._form()
        f.heading("Team")
        f.popup("Team profile:", org_choices(), config.ORG, lambda v: self._set(org=v), w=260)
        f.note(override_note("ORG") or "Adds your company's names, terms and phrases, and tells "
               "Claude who you are.")

        f.heading("Your words")
        half = (f.w - 2 * LABEL_X - 12) / 2
        x2 = LABEL_X + half + 12
        y0 = f.y
        f.place(f._label("Dictionary: names and terms, one per line", 11, secondary=True),
                LABEL_X, half, 16)
        f.place(f._label("Phrases you say often, one per line", 11, secondary=True), x2, half, 16)
        f.y += 18
        self._dict_tv = f.text_editor("\n".join(read_dictionary(config.USER_DICTIONARY_FILE)),
                                      LABEL_X, half, 110)
        self._phr_tv = f.text_editor("\n".join(read_phrases(config.USER_PHRASES_FILE).values()),
                                     x2, half, 110)
        f.y = y0 + 18 + 116
        f.buttons([("Save Words", self._save_words), ("Revert", lambda: self._refresh_soon(True))],
                  x=LABEL_X)

        f.heading("Learned from your edits")
        try:
            from lippy import memory
            corr = memory.corrections()
        except Exception:  # noqa: BLE001
            corr = []
        rows = [(a, b, n) for a, b, n in corr]
        self._corr_rows = rows
        if not rows:
            f.note("Nothing yet. When you fix a result in the preview, Lippy remembers the "
                   "correction and uses it next time.", x=LABEL_X)
            return f.view
        tv, _ = f.table([("Lippy heard", 200), ("You meant", 220), ("Times", 60)], rows, 90)
        self._corr_table = tv
        f.buttons([("Forget Selected", self._forget_selected), ("Forget All", self._forget_all)],
                  x=LABEL_X)
        return f.view

    def _save_words(self):
        terms = str(self._dict_tv.string()).splitlines()
        lines = str(self._phr_tv.string()).splitlines()
        try:
            write_dictionary(config.USER_DICTIONARY_FILE, terms)
            write_phrases(config.USER_PHRASES_FILE,
                          phrases_from_lines(lines, read_phrases(config.USER_PHRASES_FILE)))
        except Exception as e:  # noqa: BLE001
            self._alert("Couldn't save your words", str(e))
            return
        self._refresh_soon(True)

    def _forget_selected(self):
        row = int(self._corr_table.selectedRow())
        if 0 <= row < len(self._corr_rows):
            from lippy import memory
            memory.forget_correction(self._corr_rows[row][0])
            self._refresh_soon(True)

    def _forget_all(self):
        if not self._confirm("Forget everything Lippy learned from your edits?",
                             "Your dictionary and phrases are kept."):
            return
        from lippy import memory
        memory.forget()
        self._refresh_soon(True)

    def _tab_account(self):
        from lippy import account, keystore
        f = self._form()
        if account.configured():
            f.heading("Lippy account")
            user = account.current_user()
            if user:
                f.note(f"Signed in as {user.get('email') or 'you'}. Your team's plan pays for Claude; "
                       "no API key needed.", x=LABEL_X, size=12)
                f.buttons([("Sign Out", lambda: self._mb("_sign_out"))], x=LABEL_X)
            else:
                f.note("Sign in with your work email to use your team's plan.", x=LABEL_X, size=12)
                f.buttons([("Sign In…", lambda: self._mb("_sign_in"))], x=LABEL_X)
        f.heading("Claude API key")
        has = keystore.has_api_key()
        key = os.environ.get(keystore.VAR, "")
        status = (f"Set ✓  (…{key[-4:]})" if has and len(key) > 8 else "Set ✓") if has else "Not set"
        f._row_label("Status:")
        f.place(f._label(status), CTL_X, 300, 20, 28)
        from AppKit import NSSecureTextField
        from Foundation import NSMakeRect
        field = NSSecureTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 300, 24))
        field.setPlaceholderString_("sk-ant-…  (⌘V to paste)")
        self._key_field = field
        f.control("New key:", field, 300, 24)
        f.buttons([("Save", self._key_save), ("Paste from Clipboard", self._key_paste),
                   ("Test", self._key_test, has), ("Remove", self._key_remove, has)])
        self._key_note = f.note(self._key_result or " ")
        f.note(f"Stored in {config.ENV_FILE} (readable only by you). Get a key at "
               "console.anthropic.com > API Keys.")
        return f.view

    def _mb(self, name):
        fn = getattr(self.menubar, name, None)
        if callable(fn):
            fn()

    def _key_save(self, key: Optional[str] = None):
        from lippy.menubar import save_key
        key = str(self._key_field.stringValue()).strip() if key is None else key
        err = save_key(self.app, key)
        self._key_result = err or "Saved ✓"
        self._refresh_soon()

    def _key_paste(self):
        from AppKit import NSPasteboard, NSPasteboardTypeString
        clip = NSPasteboard.generalPasteboard().stringForType_(NSPasteboardTypeString)
        self._key_save(str(clip or "").strip())

    def _key_test(self):
        self._key_result = "Testing…"
        if getattr(self, "_key_note", None) is not None:
            self._key_note.setStringValue_(self._key_result)

        def work():
            msg = test_api_key()
            from PyObjCTools import AppHelper

            def done():
                self._key_result = msg
                self.refresh()
            AppHelper.callAfter(done)
        threading.Thread(target=work, daemon=True).start()

    def _key_remove(self):
        if not self._confirm("Remove your Claude API key?", "Lippy can't clean up results without it."):
            return
        from lippy import cleanup, keystore
        keystore.remove_api_key()
        cleanup.reset_client()
        self._key_result = "Removed."
        self._refresh_soon()

    def _tab_advanced(self):
        f = self._form()
        self._tuneup_section(f)
        self._learning_section(f)
        f.heading("'Hey Lippy' (beta)")
        s = {}
        try:
            s = dict(self.app.settings())
        except Exception:  # noqa: BLE001
            pass
        avail = bool(s.get("wake_available")) or Path(config.WAKE_TEMPLATES_FILE).exists()
        calibrating = bool(getattr(self.menubar, "calibrating", False))
        f.checkbox("Start dictation by mouthing 'Hey Lippy'", bool(s.get("wake")) and avail,
                   lambda v: self._app_call("set_wake", v, fallback={"wake_enabled": v}),
                   enabled=avail)
        f.note("Calibrated ✓. Recalibrate if it misses you or fires on its own." if avail else
               "Calibrate first: about 5 minutes of saying 'Hey Lippy' and talking normally, in a "
               "separate camera window.")
        f.buttons([("Calibrating…" if calibrating else "Calibrate…", lambda: self._mb("calibrate"),
                    self.menubar is not None and not calibrating)])

        f.heading("Stage view")
        stage = getattr(self.app, "stage", None)
        f.checkbox("Serve the stage view (demo screen, this Mac only)", stage is not None,
                   lambda v: self._app_call("set_stage", v, fallback={"stage_enabled": v}))
        url = getattr(stage, "url", None)
        f.buttons([("Open Stage View", lambda: _open_url(url), bool(url))])

        f.heading("Troubleshooting")
        f.checkbox("Verbose logging", bool(config.VERBOSE_LOG), lambda v: self._set(verbose_log=v))
        f.buttons([("Open Data Folder", lambda: subprocess.Popen(["open", str(config.USER_DATA_DIR)])),
                   ("Open Log", _open_log)])

        if config.AIRPODS_ENABLED or config.JEV_ENABLED:
            f.heading("Extras")
            if config.AIRPODS_ENABLED:
                on = getattr(self.app, "airpods", None) is not None
                f.note(f"AirPods (subvox) listener: {'on' if on else 'off'}, UDP "
                       f"{config.AIRPODS_HOST}:{config.AIRPODS_PORT}.", x=LABEL_X, size=12)
            if config.JEV_ENABLED:
                from lippy import keystore
                has = keystore.has_api_key(var=keystore.TYPESAFE_VAR)
                f.buttons([("Set Jev Key…", lambda: self._mb("_ask_jev_key"))], x=LABEL_X)
                f.note(f"Jev (TypeSafe) key: {'set ✓' if has else 'not set'}", x=LABEL_X)
        return f.view

    # -- dialogs
    def _tuneup_section(self, f):
        """Personal tune-up (lippy/adapter.py): train a small personal layer on your own clips."""
        try:
            from lippy import adapter
            st = adapter.status()
        except Exception as e:  # noqa: BLE001
            f.heading("Tune Lippy to my lips (beta)")
            f.note(f"Not available in this build ({type(e).__name__}).")
            return
        f.heading("Tune Lippy to my lips (beta)")
        if st.get("training"):
            f.note(f"Tuning… {int(100 * float(st.get('progress') or 0))}%  {st.get('message') or ''}")
        elif st.get("exists"):
            meta = st.get("meta") or {}
            base, new = meta.get("base_wer"), meta.get("adapted_wer")
            detail = (f" On your held-out clips: {base:.0%} → {new:.0%} words wrong."
                      if isinstance(base, (int, float)) and isinstance(new, (int, float)) else "")
            f.note("You have a personal tune-up." + detail)
        else:
            f.note(st.get("message") or "Click Record Sentences… below to mouth some sentences, then "
                   "click Tune Now. It trains on this Mac in about a minute and only switches on if it reads "
                   "your lips better than the standard model.")
        reader = getattr(self.app, "reader", None)
        f.checkbox("Use my personal tune-up", bool(st.get("enabled")),
                   lambda v: (adapter.enable(reader) if v else adapter.disable(reader)),
                   enabled=bool(st.get("exists")) and not st.get("training"))

        def record():
            try:
                from lippy import recorder
                recorder.show(self.app)
            except Exception as e:  # noqa: BLE001
                self._alert("Recorder unavailable", str(e))

        def done(res):
            from PyObjCTools import AppHelper
            if isinstance(res, Exception):
                AppHelper.callAfter(self._alert, "Tune-up failed", str(res))
            else:
                AppHelper.callAfter(self._alert, "Tune-up finished", getattr(res, "message", "") or
                                    ("Your personal tune-up is on." if res.improved else
                                     "It didn't read your lips better, so it stays off."))

        def start():
            try:
                adapter.tune(self.app, on_done=done)
            except Exception as e:  # noqa: BLE001
                self._alert("Can't start the tune-up", str(e))

        f.buttons([("Record Sentences…", record),
                   ("Tune Now", start, not st.get("training")),
                   ("Delete", lambda: adapter.delete(reader), bool(st.get("exists")) and not st.get("training"))])

    def _learning_section(self, f):
        """Learning from use (lippy/learn.py): pasted dictations' mouth crops, auto re-tuning,
        practice packs. Self-contained: new rows only."""
        try:
            from lippy import learn
            summ = learn.summary()
        except Exception as e:  # noqa: BLE001
            f.heading("Learning")
            f.note(f"Not available in this build ({type(e).__name__}).")
            return
        f.heading("Learning")
        f.checkbox(learn.SETTING_CHECKBOX, bool(summ["learn_from_use"]),
                   lambda v: self._set(learn_from_use=v))
        f.note(learn.SETTING_TITLE + ".")
        for line in learn.settings_lines(summ):
            f.note(line)

        def practice():
            try:
                from lippy import practice_pack
                practice_pack.open_recorder(self.app, on_error=lambda m: self._alert("Practice my words", m))
            except Exception as e:  # noqa: BLE001
                self._alert("Recorder unavailable", str(e))

        def rollback():
            from lippy import adapter
            if self._confirm("Go back to the previous tune-up?",
                             "Lippy switches back to the tune-up it used before the last improvement."):
                adapter.rollback(getattr(self.app, "reader", None), getattr(self.app, "_reader_lock", None))
                self._refresh_soon()

        def delete_all():
            if self._confirm("Delete everything Lippy learned from use?",
                             "This deletes the saved mouth movements from your dictations and practice "
                             "recordings on this Mac. Your current tune-up stays until you delete it above."):
                learn.delete_all()
                self._refresh_soon()

        try:
            from lippy import adapter
            can_roll = adapter.can_rollback() and not adapter.status().get("training")
        except Exception:  # noqa: BLE001
            can_roll = False
        f.buttons([("Practice my words (5 min)…", practice),
                   ("Undo Last Tune-up", rollback, can_roll),
                   ("Delete All…", delete_all, bool(summ["count"] or summ["practice_clips"]))])

    def _alert(self, title, text):
        from AppKit import NSAlert
        a = NSAlert.alloc().init()
        a.setMessageText_(title)
        a.setInformativeText_(text)
        if self.window is not None:
            a.beginSheetModalForWindow_completionHandler_(self.window, None)
        else:
            a.runModal()

    def _confirm(self, title, text) -> bool:
        from AppKit import NSAlert
        a = NSAlert.alloc().init()
        a.setMessageText_(title)
        a.setInformativeText_(text)
        a.addButtonWithTitle_("OK")
        a.addButtonWithTitle_("Cancel")
        return a.runModal() == 1000


def test_api_key() -> str:
    """Check the saved Claude key with a real one-token call (onboarding.check_key). Returns a
    short message."""
    from lippy import keystore, onboarding
    key = os.environ.get(keystore.VAR, "").strip()
    if not key:
        return "No key set."
    ok, msg = onboarding.check_key(key, timeout=10.0)
    return onboarding.key_check_text(ok, msg)


def _login_item():
    try:
        from lippy import login_item
        return login_item
    except Exception:  # noqa: BLE001
        return None


def _open_url(url):
    if url:
        subprocess.Popen(["open", url])


def _open_log():
    try:
        from lippy.menubar import _open_log as ol
        ol()
    except Exception:  # noqa: BLE001
        subprocess.Popen(["open", str(config.USER_DATA_DIR)])
