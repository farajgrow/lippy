"""macOS menu-bar icon + menu for Lippy (NSStatusItem), plus the app's main menu (shown while
Lippy is the active app: it has a Dock icon, lippy/dock.py). Never steals focus except while the
API-key alert is up."""
from __future__ import annotations

import subprocess
import sys
import threading
import types

import objc
from AppKit import (
    NSAlert, NSApplication, NSImage, NSMenu, NSMenuItem,
    NSPasteboard, NSPasteboardTypeString, NSSecureTextField, NSStatusBar, NSTimer, NSWorkspace,
)
from Foundation import NSMakeRect, NSObject, NSURL
from PyObjCTools import AppHelper

from lippy import bus, config, keystore
from lippy.types import AppState

SETTINGS_URLS = {
    "camera": "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera",
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    "input_monitoring": "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
}
PERM_LABELS = [("camera", "Camera"), ("accessibility", "Accessibility"),
               ("input_monitoring", "Input Monitoring")]
LAST_MAX = 40
SYMBOL_CANDIDATES = ["mouth", "waveform", "text.bubble"]
ANIM_S = 0.5


def _symbol(name: str, desc: str = "Lippy"):
    f = getattr(NSImage, "imageWithSystemSymbolName_accessibilityDescription_", None)
    if f is None:
        return None
    try:
        return f(name, desc)
    except Exception:  # noqa: BLE001
        return None


def pick_symbols() -> dict:
    """Map role -> symbol name available on this macOS (may be empty)."""
    base = next((n for n in SYMBOL_CANDIDATES if _symbol(n)), None)
    if base is None:
        return {}
    out = {"idle": base, "listening": base + ".fill" if _symbol(base + ".fill") else base}
    out["thinking"] = "ellipsis.circle" if _symbol("ellipsis.circle") else base
    out["error"] = "exclamationmark.triangle" if _symbol("exclamationmark.triangle") else base
    out["paused"] = base
    return out


def truncate(s: str, n: int = LAST_MAX) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _perm_status() -> dict:
    try:
        from lippy import permissions
        return dict(permissions.status())
    except Exception:  # noqa: BLE001
        try:
            from lippy.output import has_accessibility
            return {"camera": None, "accessibility": has_accessibility(), "input_monitoring": None}
        except Exception:  # noqa: BLE001
            return {}


def _open_pane(kind: str) -> None:
    try:
        from lippy import permissions
        permissions.open_settings(kind)
        return
    except Exception:  # noqa: BLE001
        pass
    url = SETTINGS_URLS.get(kind)
    if url:
        NSWorkspace.sharedWorkspace().openURL_(NSURL.URLWithString_(url))


class _Target(NSObject):
    """Menu target + delegate; thin trampoline into MenuBar."""

    def initWithOwner_(self, owner):
        self = objc.super(_Target, self).init()
        if self is None:
            return None
        self.owner = owner
        return self

    def menuNeedsUpdate_(self, menu):
        try:
            self.owner._rebuild()
        except Exception as e:  # noqa: BLE001
            print("menubar rebuild failed:", repr(e), flush=True)

    def act_(self, sender):
        fn = getattr(sender, "representedObject", lambda: None)()
        try:
            fn = self.owner._actions.get(fn)
            if fn:
                fn()
        except Exception as e:  # noqa: BLE001
            print("menubar action failed:", repr(e), flush=True)


class MenuBar:
    def __init__(self, app):
        self.app = app
        self.ns_app = NSApplication.sharedApplication()
        from lippy import dock
        dock.apply()               # Dock icon (Regular) unless show_in_dock is off
        self.state = getattr(app, "state", AppState.IDLE)
        self.status_text = ""      # latest error / info text
        self.last_pasted = ""
        self.calibrating = False
        self.calib_note = ""
        self.model_note = ""       # first-launch model download progress / error ("" when done)
        self._actions: dict[str, callable] = {}
        self._frame = 0
        self._symbols = pick_symbols()
        self._target = _Target.alloc().initWithOwner_(self)
        self._main_target = _install_main_menu(self.ns_app, self)

        self.item =NSStatusBar.systemStatusBar().statusItemWithLength_(-1)  # variable
        self.menu = NSMenu.alloc().init()
        self.menu.setAutoenablesItems_(False)
        self.menu.setDelegate_(self._target)
        self.item.setMenu_(self.menu)
        self._rebuild()
        self._refresh_icon()
        self._timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            ANIM_S, True, lambda t: self._tick())
        bus.subscribe(self._on_bus)
        threading.Thread(target=_refresh_account_info, daemon=True).start()
        home = _optional("lippy.home")
        if home is not None and hasattr(home, "install_reopen_handler"):
            home.install_reopen_handler(app)   # Dock icon click / reopening Lippy.app -> Home

    # ---------------------------------------------------------------- bus
    def _on_bus(self, ev: dict) -> None:
        k = ev.get("kind")
        if k in ("state", "settings", "pasted", "result", "model"):
            AppHelper.callAfter(self._handle, ev)

    def _handle(self, ev: dict) -> None:
        k = ev["kind"]
        if k == "state":
            try:
                self.state = AppState(ev.get("state"))
            except ValueError:
                return
            self.status_text = ev.get("text", "") if self.state == AppState.ERROR else ""
        elif k == "pasted":
            self.last_pasted = ev.get("text", "")
        elif k == "model":
            self.model_note = ev.get("text", "")
        elif k == "settings":
            try:
                from lippy import dock
                dock.apply()       # show_in_dock may have changed
            except Exception:  # noqa: BLE001
                pass
        self._refresh_icon()

    # --------------------------------------------------------------- icon
    def _enabled(self) -> bool:
        try:
            return bool(self.app.settings().get("enabled", True))
        except Exception:  # noqa: BLE001
            return True

    def _role(self) -> str:
        if not self._enabled():
            return "paused"
        return {AppState.LISTENING: "listening", AppState.THINKING: "thinking",
                AppState.ERROR: "error"}.get(self.state, "idle")

    def _tick(self) -> None:
        if self._role() == "thinking":
            self._frame += 1
            self._refresh_icon()

    def _refresh_icon(self) -> None:
        btn = self.item.button()
        if btn is None:
            return
        role = self._role()
        name = self._symbols.get(role)
        if role == "thinking" and self._frame % 2:
            name = self._symbols.get("idle")  # blink between symbols
        img = _symbol(name) if name else None
        if img is None:
            btn.setImage_(None)
            btn.setTitle_({"listening": "◉ Lippy ●", "error": "◉ Lippy ⚠",
                           "paused": "◌ Lippy"}.get(role, "◉ Lippy"))
        else:
            img.setTemplate_(True)
            btn.setImage_(img)
            btn.setTitle_("")
        try:
            btn.setAppearsDisabled_(role == "paused")
        except Exception:  # noqa: BLE001
            pass

    # --------------------------------------------------------------- menu
    def _add(self, title, key=None, fn=None, enabled=True, state=None, menu=None):
        it = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, "act:" if fn else None, "")
        if fn:
            it.setTarget_(self._target)
            it.setRepresentedObject_(key or title)
            self._actions[key or title] = fn
        it.setEnabled_(bool(enabled and fn))
        if state is not None:
            it.setState_(1 if state else 0)
        (menu or self.menu).addItem_(it)
        return it

    def _status_line(self, s: dict) -> str:
        if self.calibrating:
            return "Calibrating 'Hey Lippy'…"
        if self.calib_note:
            return self.calib_note
        if self.model_note:
            return self.model_note
        if not s.get("enabled", True):
            return "Paused"
        if self.state == AppState.LISTENING:
            return "Reading your lips…"
        if self.state == AppState.THINKING:
            return "Thinking…"
        if self.state == AppState.ERROR:
            return truncate(self.status_text or "Something went wrong", 80)
        if self.state == AppState.PREVIEW:
            return "Nod to paste, shake to discard"
        if self.state == AppState.SENT:
            return "Pasted"
        how = _hotkey_hint()
        if s.get("wake") and s.get("wake_available"):
            return f"Ready — mouth 'Hey Lippy' or {how}"
        return f"Ready — {how}"

    def _submenu(self, title: str) -> NSMenu:
        sub = NSMenu.alloc().init()
        sub.setAutoenablesItems_(False)
        parent = self._add(title, enabled=False)
        parent.setEnabled_(True)
        parent.setSubmenu_(sub)
        return sub

    def _rebuild(self) -> None:
        self._actions.clear()
        self.menu.removeAllItems()
        try:
            s = dict(self.app.settings())
        except Exception:  # noqa: BLE001
            s = {}
        home = _optional("lippy.home")
        if home is not None and _safe_bool(getattr(home, "available", None)):
            it = self._add("Open Lippy", "home", lambda: home.show(self.app))
            _bold(it)
            self.menu.addItem_(NSMenuItem.separatorItem())
        self._add(self._status_line(s), enabled=False)
        if getattr(self.app, "model_failure", None) is not None and hasattr(self.app, "run_action"):
            # The model download gave up (lippy/model_recovery.py): the ways to get it anyway.
            for title, action in (("Download Model in Browser…", "model_manual"),
                                  ("Locate Model File…", "model_locate"),
                                  ("Retry Model Download", "model_retry")):
                self._add(title, action, lambda a=action: self.app.run_action(a))
        if self.last_pasted:
            self._add("Last: " + truncate(self.last_pasted), "last", self._copy_last)
        if hasattr(self.app, "toggle_handsfree"):
            listening = self.state == AppState.LISTENING
            self._add("Stop dictation" if listening else "Start dictation", "handsfree",
                      self.app.toggle_handsfree, enabled=s.get("enabled", True) or listening)
        self._add_history()
        self._add("Lippy On", "on", lambda: self.app.set_enabled(not self._enabled()),
                  state=s.get("enabled", True))
        self.menu.addItem_(NSMenuItem.separatorItem())

        self._add_account()
        it = self._add("Settings…", "settings", self.open_settings)
        it.setKeyEquivalent_(",")
        onboarding = _optional("lippy.onboarding")
        if onboarding is not None and hasattr(onboarding, "show"):
            self._add("Set up Lippy…", "setup", lambda: onboarding.show(self.app))
        local_setup = _optional("lippy.local_setup")
        if local_setup is not None and hasattr(local_setup, "show"):
            self._add("Offline Model…", "offline", lambda: local_setup.show(self.app))
        updater = _optional("lippy.updater")
        if updater is not None and _safe_bool(getattr(updater, "available", None)):
            self._add("Check for Updates…", "updates", updater.check_for_updates)

        help_menu = self._submenu("Help")
        diag = _optional("lippy.diagnostics")
        if diag is not None and hasattr(diag, "copy_diagnostics"):
            self._add("Copy Diagnostics", "diag", lambda: _call_with_app(diag.copy_diagnostics, self.app),
                      menu=help_menu)
        if diag is not None and hasattr(diag, "report_problem"):
            self._add("Report a Problem…", "report", lambda: _call_with_app(diag.report_problem, self.app),
                      menu=help_menu)
        recorder = _optional("lippy.recorder")
        contrib = _optional("lippy.contrib")   # off unless contrib_enabled / LIPPY_CONTRIB=1 (draft consent)
        if recorder is not None and hasattr(recorder, "show") and contrib is not None \
                and _safe_bool(getattr(contrib, "enabled", None)):
            self._add("Help improve Lippy…", "contribute", lambda: recorder.show(self.app), menu=help_menu)
        self._add("Open Log", "log", _open_log, menu=help_menu)
        help_menu.addItem_(NSMenuItem.separatorItem())
        perms = _perm_status()
        for kind, label in PERM_LABELS:
            ok = perms.get(kind)
            mark = "" if ok is None else (" ✓" if ok else " ⚠")
            self._add(f"{label} permission{mark}", "perm-" + kind, lambda k=kind: _open_pane(k),
                      menu=help_menu)

        self.menu.addItem_(NSMenuItem.separatorItem())
        q = self._add("Quit Lippy", "quit", lambda: NSApplication.sharedApplication().terminate_(None))
        q.setKeyEquivalent_("q")

    def open_settings(self, tab: str | None = None) -> None:
        from lippy import settings_window
        settings_window.show(self.app, tab=tab, menubar=self)

    def _add_history(self) -> None:
        """'Recent transcriptions' submenu: click an entry to copy it (includes discarded ones)."""
        try:
            from lippy import history
            items = history.recent(20)
        except Exception:  # noqa: BLE001
            return
        sub = NSMenu.alloc().init()
        sub.setAutoenablesItems_(False)
        if not items:
            self._add("No transcriptions yet", menu=sub)
        for i, h in enumerate(items):
            label = f"{truncate(h['text'], 60)}   · {history.ago(h.get('t', 0))}"
            if h.get("status") and h["status"] != "pasted":
                label += f" · {h['status']}"
            self._add(label, f"hist-{i}", lambda t=h["text"]: self._copy_text(t), menu=sub)
        parent = self._add("Recent transcriptions", enabled=False)
        parent.setEnabled_(True)
        parent.setSubmenu_(sub)

    # ------------------------------------------------------------ account
    def _add_account(self) -> None:
        """'Sign in…', or the signed-in email (+ team) and 'Sign out'. Hidden when no backend
        is configured (then the Claude key lives in Settings > Account)."""
        from lippy import account
        if not account.configured():
            return
        user = account.current_user()
        if user is None:
            self._add("Sign in…", "signin", self._sign_in)
            return
        info = account.account_info(refresh_now=False) or {}
        label = "Signed in as " + (user.get("email") or "you")
        org = (info.get("org") or {}).get("name")
        if org:
            label += f" · {org}"
        self._add(truncate(label, 60), enabled=False)
        status = info.get("subscription_status")
        if info and (not info.get("org") or status not in ("active", "trialing") or not info.get("has_seat", True)):
            why = ("not in a team yet" if not info.get("org") else
                   "no seat" if status in ("active", "trialing") else f"subscription {status}")
            self._add(f"Lippy unavailable: {why} ⚠", enabled=False)
        self._add("Sign out", "signout", self._sign_out)
        self.menu.addItem_(NSMenuItem.separatorItem())

    def _prompt(self, title: str, text: str, placeholder: str) -> str:
        from AppKit import NSTextField
        a = NSAlert.alloc().init()
        a.setMessageText_(title)
        a.setInformativeText_(text)
        a.addButtonWithTitle_("Continue")
        a.addButtonWithTitle_("Cancel")
        field = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 300, 24))
        field.setPlaceholderString_(placeholder)
        a.setAccessoryView_(field)
        a.window().setInitialFirstResponder_(field)
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        try:
            resp = a.runModal()
        finally:
            self._restore_focus()
        return str(field.stringValue()).strip() if resp == 1000 else ""

    def _sign_in(self) -> None:
        from lippy import account
        email = self._prompt("Sign in to Lippy", "Enter your work email. We'll email you a sign-in code.",
                             "you@company.com")
        if not email:
            return

        def work():
            try:
                account.request_code(email)
            except account.AccountError as e:
                AppHelper.callAfter(self._notify, f"Sign-in failed: {e}")
                return
            AppHelper.callAfter(self._ask_code, email)
        threading.Thread(target=work, daemon=True).start()

    def _ask_code(self, email: str) -> None:
        from lippy import account
        code = self._prompt("Check your email", f"Enter the code we sent to {email}.", "123456")
        if not code:
            return

        def work():
            try:
                account.verify_code(email, code)
            except account.AccountError as e:
                AppHelper.callAfter(self._notify, f"Sign-in failed: {e}")
                return
            self._account_changed()
            try:
                account.account_info()
            except Exception:  # noqa: BLE001
                pass
            AppHelper.callAfter(self._notify, f"Signed in as {email}")
        threading.Thread(target=work, daemon=True).start()

    def _sign_out(self) -> None:
        from lippy import account

        def work():
            account.sign_out()
            self._account_changed()
            AppHelper.callAfter(self._notify, "Signed out of Lippy")
        threading.Thread(target=work, daemon=True).start()

    def _account_changed(self) -> None:
        try:  # cleanup.py caches its client; rebuild it for the proxy / direct mode
            from lippy import cleanup
            cleanup.reset_client()
        except Exception:  # noqa: BLE001
            pass

    def _copy_text(self, text: str) -> None:
        pb = NSPasteboard.generalPasteboard()
        pb.clearContents()
        pb.setString_forType_(text, NSPasteboardTypeString)

    # ------------------------------------------------------------ actions
    def _copy_last(self) -> None:
        pb = NSPasteboard.generalPasteboard()
        pb.clearContents()
        pb.setString_forType_(self.last_pasted, NSPasteboardTypeString)

    def calibrate(self) -> None:
        """Run the 'Hey Lippy' calibration (tools/calibrate.py, its own camera window)."""
        self._calibrate()

    def _calibrate(self) -> None:
        if self.calibrating:
            return
        self.calibrating = True
        self.calib_note = ""
        self._refresh_icon()
        threading.Thread(target=self._calibrate_worker, daemon=True).start()

    def _calibrate_worker(self) -> None:
        try:
            cmd = [sys.executable, "tools/calibrate.py", "--wake"]
            cam = getattr(self.app, "camera", None)
            idx = getattr(cam, "opened_index", None)
            if isinstance(idx, int):
                cmd += ["--camera", str(idx)]
            r = subprocess.run(cmd, cwd=str(config.ROOT))
            note = ("Calibration finished" if r.returncode == 0
                    else f"Calibration failed (exit {r.returncode})")
            ok = r.returncode == 0
        except Exception as e:  # noqa: BLE001
            note, ok = f"Calibration failed: {e}", False
        AppHelper.callAfter(self._calibrate_done, ok, note)

    def _calibrate_done(self, ok: bool, note: str) -> None:
        self.calibrating = False
        self.calib_note = note
        if ok:
            try:
                self.app.reload_wake_templates()
            except Exception as e:  # noqa: BLE001
                self.calib_note = f"Calibrated, but reload failed: {e}"
        self._notify(self.calib_note)
        # Clear the note after a while so the status line goes back to normal.
        NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            30.0, False, lambda t: setattr(self, "calib_note", ""))

    def _notify(self, text: str) -> None:
        try:
            subprocess.Popen(["osascript", "-e",
                              f'display notification {_as_str(text)} with title "Lippy"'])
        except Exception:  # noqa: BLE001
            pass

    def _ask_key(self) -> None:
        self._ask_key_for("Claude API key", keystore.VAR, "sk-ant-", "sk-ant-…  (⌘V to paste)",
                          "Claude API key saved ✓")

    def _ask_jev_key(self) -> None:
        self._ask_key_for("Jev (TypeSafe) key", keystore.TYPESAFE_VAR, None, "Jev key  (⌘V to paste)",
                          "Jev key saved ✓")

    def _ask_key_for(self, title: str, var: str, prefix, placeholder: str, saved_msg: str) -> None:
        a = NSAlert.alloc().init()
        a.setMessageText_(title)
        a.setInformativeText_("Stored in ~/Library/Application Support/Lippy/env (readable only by you).")
        a.addButtonWithTitle_("Save")
        a.addButtonWithTitle_("Cancel")
        a.addButtonWithTitle_("Paste from Clipboard")
        field = NSSecureTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 300, 24))
        field.setPlaceholderString_(placeholder)
        a.setAccessoryView_(field)
        a.window().setInitialFirstResponder_(field)
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        try:
            resp = a.runModal()
        finally:
            self._restore_focus()
        if resp == 1002:  # third button: take the key straight from the clipboard
            clip = NSPasteboard.generalPasteboard().stringForType_(NSPasteboardTypeString)
            key = str(clip or "").strip()
        elif resp == 1000:  # NSAlertFirstButtonReturn (Save)
            key = str(field.stringValue()).strip()
        else:
            return
        self._save_key(key, var, prefix, title, saved_msg)

    def _save_key(self, key: str, var: str, prefix, title: str, saved_msg: str) -> bool:
        err = save_key(self.app, key, var, prefix, title)
        if err:
            if key:
                self._notify(err)
            return False
        self._notify(saved_msg)
        return True

    def _restore_focus(self) -> None:
        ns = NSApplication.sharedApplication()
        try:
            ns.deactivate()
        except Exception:  # noqa: BLE001
            ns.hide_(None)


def save_key(app, key: str, var: str = keystore.VAR, prefix="sk-ant-", title: str = "Claude API key"):
    """Save an API key and start using it now. Returns None on success, else a message."""
    import os
    key = (key or "").strip()
    if not key:
        return "No key entered."
    if prefix and not key.startswith(prefix):
        return f"That doesn't look like a {title} (should start with {prefix}). Not saved."
    try:
        keystore.save_api_key(key, var=var)
    except Exception as e:  # noqa: BLE001
        return f"Could not save key: {e}"
    os.environ[var] = key
    if var == keystore.TYPESAFE_VAR:
        try:
            from lippy import judge
            judge.reset_client()
        except Exception:  # noqa: BLE001
            pass
        pub = getattr(app, "_publish_settings", None)
        if callable(pub):
            try:
                pub()
            except Exception:  # noqa: BLE001
                pass
    else:
        try:  # cleanup.py caches its client; drop it so the new key is used
            from lippy import cleanup
            cleanup.reset_client()
        except Exception:  # noqa: BLE001
            pass
    return None


def _hotkey_hint() -> str:
    try:
        from lippy import hotkey
        verb = "tap" if hotkey.is_toggle_mode() else "hold"
        return f"{verb} {hotkey.labels_text()}"      # "hold Right Option or Right Command"
    except Exception:  # noqa: BLE001
        return "hold Right Option"


def _optional(name: str):
    """Import an optional module (written by another part of the app); None if missing/broken."""
    import importlib
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001
        return None


def _bold(item) -> None:
    try:
        from AppKit import NSAttributedString, NSFont, NSFontAttributeName
        font = NSFont.boldSystemFontOfSize_(NSFont.systemFontSize())
        item.setAttributedTitle_(NSAttributedString.alloc().initWithString_attributes_(
            str(item.title()), {NSFontAttributeName: font}))
    except Exception:  # noqa: BLE001
        pass


def _safe_bool(fn) -> bool:
    try:
        return bool(fn()) if callable(fn) else False
    except Exception:  # noqa: BLE001
        return False


def _call_with_app(fn, app):
    try:
        return fn(app=app)
    except TypeError:
        return fn()


LOG_DIR = "~/Library/Logs/Lippy"


def _open_log() -> None:
    """Reveal the newest log file (else the log folder) in Console / Finder."""
    from pathlib import Path
    diag = _optional("lippy.diagnostics")
    d = Path(getattr(diag, "LOG_DIR", None) or Path(LOG_DIR).expanduser())
    logs = sorted((p for p in d.glob("*.log")), key=lambda p: p.stat().st_mtime) if d.exists() else []
    target = logs[-1] if logs else (d if d.exists() else Path(config.USER_DATA_DIR))
    subprocess.Popen(["open", str(target)])


def _refresh_account_info() -> None:
    """Fetch team / subscription status for the menu (background; failures are ignored)."""
    try:
        from lippy import account
        if account.use_proxy():
            account.account_info()
    except Exception:  # noqa: BLE001
        pass


def _install_main_menu(ns_app, owner=None):
    """The app's main menu: Lippy (About, Settings…, Hide, Quit), Edit and Window. Lippy is a
    Dock app, so this is the menu bar while it is active; the Edit menu is also what makes
    ⌘V/C/X/A work in text fields. Returns the target for the custom items (keep it alive)."""
    def item(menu, title, sel, key="", mods=None, target=None, rep=None):
        it = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, sel, key)
        if mods is not None:
            it.setKeyEquivalentModifierMask_(mods)
        if target is not None:
            it.setTarget_(target)
            it.setRepresentedObject_(rep)
        menu.addItem_(it)
        return it

    def submenu(main, title):
        m = NSMenu.alloc().initWithTitle_(title)
        holder = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, None, "")
        holder.setSubmenu_(m)
        main.addItem_(holder)
        return m

    target = None
    try:
        actions = {}
        if owner is not None:
            actions["settings"] = lambda: owner.open_settings()
            home = _optional("lippy.home")
            if home is not None and hasattr(home, "show"):
                actions["home"] = lambda: home.show(owner.app)
        target = _Target.alloc().initWithOwner_(types.SimpleNamespace(_actions=actions))
        cmd, opt, shift = 1 << 20, 1 << 19, 1 << 17
        main = NSMenu.alloc().init()

        appm = submenu(main, "Lippy")
        item(appm, "About Lippy", "orderFrontStandardAboutPanel:")
        appm.addItem_(NSMenuItem.separatorItem())
        if "settings" in actions:
            item(appm, "Settings…", "act:", ",", target=target, rep="settings")
            appm.addItem_(NSMenuItem.separatorItem())
        item(appm, "Hide Lippy", "hide:", "h")
        item(appm, "Hide Others", "hideOtherApplications:", "h", cmd | opt)
        item(appm, "Show All", "unhideAllApplications:")
        appm.addItem_(NSMenuItem.separatorItem())
        item(appm, "Quit Lippy", "terminate:", "q")

        edit = submenu(main, "Edit")
        item(edit, "Undo", "undo:", "z")
        item(edit, "Redo", "redo:", "z", cmd | shift)
        edit.addItem_(NSMenuItem.separatorItem())
        for title, sel, key in (("Cut", "cut:", "x"), ("Copy", "copy:", "c"),
                                ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")):
            item(edit, title, sel, key)

        win = submenu(main, "Window")
        item(win, "Close Window", "performClose:", "w")
        item(win, "Minimize", "performMiniaturize:", "m")
        if "home" in actions:
            win.addItem_(NSMenuItem.separatorItem())
            item(win, "Lippy Home", "act:", "0", target=target, rep="home")
        ns_app.setMainMenu_(main)
        ns_app.setWindowsMenu_(win)
    except Exception as e:  # noqa: BLE001
        print("main menu failed:", repr(e), flush=True)
    return target


def _as_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
