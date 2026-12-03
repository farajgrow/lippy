"""The Home window's bridge methods (docs/HOME_API.md), as plain Python: no AppKit at import time,
so every method is testable with a fake app.

    api = HomeAPI(app, ui)
    api.dispatch({"id": "1", "method": "stats.summary", "params": {}})
      -> {"id": "1", "result": {...}, "error": None}

`app` is the running SilentApp (lippy/app.py); `ui` is the window side (lippy/home.py) for the few
things that need AppKit or the window itself: running something on the main thread, the clipboard,
re-pasting into the previous app, app display names and light/dark. Handlers never raise: every
failure becomes {code, message}.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Optional

from lippy import bus, config

SETTINGS_TABS = {"general": "general", "camera": "camera", "writing": "writing",
                 "vocabulary": "vocab", "vocab": "vocab", "account": "account", "advanced": "advanced"}
SETUP_STEPS = ("welcome", "permissions", "key", "camera", "camera_check", "practice", "try", "tune",
               "done")
STYLE_LABELS = {"prompt": "Prompt (AI tools)", "chat": "Chat", "email": "Email", "doc": "Document"}
HISTORY_MAX = 500


class ApiError(Exception):
    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code = code
        self.message = message or code


class NullUI:
    """Window side for tests / headless use: runs main-thread work inline."""

    def on_main(self, fn: Callable[[], Any]) -> None:
        fn()

    def copy_text(self, text: str) -> None:
        from lippy.output import set_text
        set_text(text)

    def repaste(self, text: str) -> None:
        raise ApiError("unavailable", "Re-paste needs the Home window.")

    def app_name(self, bundle: str) -> str:
        return bundle

    def appearance(self) -> str:
        return "light"


def _need(params: dict, key: str, kind=str) -> Any:
    v = params.get(key)
    if v is None or (kind is str and not str(v).strip()):
        raise ApiError("bad_params", f"missing {key!r}")
    if kind is str:
        return str(v).strip()
    return v


def _optional(name: str):
    import importlib
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001
        return None


def glow_info(appearance: str) -> dict:
    """The pill glow as the page mirrors it: {glow (bool), glow_setting ("auto" / "chromatic" /
    "metallic" / "soft"), glow_style (what is drawn in `appearance`: "chromatic" / "metallic" /
    "soft")}."""
    from lippy import settings
    from lippy.appearance import normalize_glow_style, resolve_glow_style
    try:
        on, setting = bool(settings.get("pill_glow")), normalize_glow_style(settings.get("pill_glow_style"))
    except Exception:  # noqa: BLE001
        on, setting = True, "auto"
    return {"glow": on, "glow_setting": setting,
            "glow_style": resolve_glow_style(setting, appearance == "dark")}


def _contrib_enabled() -> bool:
    """Is "Help improve Lippy" offered (lippy.contrib.enabled)? False when unknown."""
    try:
        from lippy import contrib
        return bool(contrib.enabled())
    except Exception:  # noqa: BLE001
        return False


def _forget_learned(item_id: Optional[str]) -> None:
    """A dictation left History: drop its learned clip (None = History cleared: all of them)."""
    try:
        from lippy import learn
        learn.forget_history(item_id) if item_id else learn.forget_all_history()
    except Exception:  # noqa: BLE001
        pass


def history_item(d: dict) -> dict:
    """A history.py item -> the contract's HistoryItem."""
    return {"id": d.get("id"), "t": d.get("t"), "text": d.get("text", ""), "raw": d.get("raw", ""),
            "status": d.get("status", ""), "app": d.get("app", ""), "words": d.get("words", 0),
            "duration_s": d.get("duration_s"), "edited": bool(d.get("edited", False))}


class HomeAPI:
    def __init__(self, app, ui=None, log: Optional[Callable[[str], None]] = None):
        self.app = app
        self.ui = ui or NullUI()
        self._log_fn = log
        self.methods: dict[str, Callable[[dict], Any]] = {
            "app.info": self.app_info,
            "stats.summary": self.stats_summary,
            "history.list": self.history_list,
            "history.copy": self.history_copy,
            "history.repaste": self.history_repaste,
            "history.delete": self.history_delete,
            "history.clear": self.history_clear,
            "dictionary.list": self.dictionary_list,
            "dictionary.add": self.dictionary_add,
            "dictionary.remove": self.dictionary_remove,
            "learned.forget": self.learned_forget,
            "snippets.list": self.snippets_list,
            "snippets.save": self.snippets_save,
            "snippets.delete": self.snippets_delete,
            "styles.list": self.styles_list,
            "styles.set": self.styles_set,
            "setup.checklist": self.setup_checklist,
            "actions.run": self.actions_run,
            "settings.get": self.settings_get,
            "settings.set": self.settings_set,
            "tune.status": self.tune_status,
            "learn.status": self.learn_status,
        }

    # ------------------------------------------------------------------ dispatch
    def call(self, method: str, params: Optional[dict] = None) -> tuple[Any, Optional[dict]]:
        """-> (result, None) or (None, {code, message})."""
        fn = self.methods.get(str(method or ""))
        if fn is None:
            return None, {"code": "unknown_method", "message": f"unknown method {method!r}"}
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return None, {"code": "bad_params", "message": "params must be an object"}
        try:
            return fn(params), None
        except ApiError as e:
            return None, {"code": e.code, "message": e.message}
        except Exception as e:  # noqa: BLE001  never raise into the page
            self._log(f"home: {method} failed: {e!r}")
            return None, {"code": "internal", "message": f"{type(e).__name__}: {e}"}

    def dispatch(self, msg: Any) -> dict:
        if not isinstance(msg, dict):
            return {"id": None, "result": None,
                    "error": {"code": "bad_request", "message": "expected {id, method, params}"}}
        result, error = self.call(msg.get("method"), msg.get("params"))
        return {"id": msg.get("id"), "result": None if error else result, "error": error}

    def _log(self, msg: str) -> None:
        fn = self._log_fn or getattr(self.app, "_log", None)
        try:
            if fn:
                fn(msg)
        except Exception:  # noqa: BLE001
            pass

    # ---------------------------------------------------------------------- app
    def _app_settings(self) -> dict:
        try:
            return dict(self.app.settings())
        except Exception:  # noqa: BLE001
            return {}

    def app_info(self, p: dict) -> dict:
        import lippy
        from lippy import settings
        try:
            from lippy import hotkey
            hk_label, hk_symbol = hotkey.label(), hotkey.symbol()
        except Exception:  # noqa: BLE001
            hk_label, hk_symbol = config.HOTKEY, config.HOTKEY
        state = getattr(self.app, "state", None)
        ready = getattr(self.app, "reader_ready", None)
        prog = getattr(self.app, "model_progress", None)
        try:
            appearance = self.ui.appearance()
        except Exception:  # noqa: BLE001
            appearance = "light"
        return {
            "version": getattr(lippy, "__version__", ""),
            "state": getattr(state, "value", state) or "idle",
            "enabled": bool(self._app_settings().get("enabled", True)),
            "hotkey_label": hk_label, "hotkey_symbol": hk_symbol,
            "model_ready": bool(ready.is_set()) if ready is not None else False,
            "model_progress": float(prog) if isinstance(prog, (int, float)) else None,
            "onboarding_done": bool(settings.get("onboarding_done")),
            "appearance": appearance if appearance in ("light", "dark") else "light",
            "appearance_setting": str(settings.get("appearance") or "system"),
            "contrib_enabled": _contrib_enabled(),
            "learn_from_use": bool(settings.get("learn_from_use", True)),
            **glow_info(appearance),
        }

    # -------------------------------------------------------------------- stats
    def stats_summary(self, p: dict) -> dict:
        from lippy import history, stats
        return stats.summary(history.all_items())

    # ------------------------------------------------------------------ history
    def history_list(self, p: dict) -> dict:
        from lippy import history
        try:
            limit = int(p.get("limit") or 100)
            before = float(p["before"]) if p.get("before") is not None else None
        except (TypeError, ValueError):
            raise ApiError("bad_params", "limit / before must be numbers") from None
        limit = max(1, min(limit, HISTORY_MAX))
        items = history.query(query=p.get("query") or None, app=p.get("app") or None,
                              status=p.get("status") or None, limit=limit + 1, before=before)
        return {"items": [history_item(d) for d in items[:limit]], "more": len(items) > limit}

    def _item(self, p: dict) -> dict:
        from lippy import history
        d = history.get(_need(p, "id"))
        if d is None:
            raise ApiError("not_found", "That dictation is no longer in your history.")
        return d

    def history_copy(self, p: dict) -> dict:
        d = self._item(p)
        self.ui.copy_text(d["text"])
        return {"ok": True}

    def history_repaste(self, p: dict) -> dict:
        d = self._item(p)
        self.ui.repaste(d["text"])
        from lippy.app import said
        self._log(f"re-pasted from history: {said(d['text'])}")
        return {"ok": True}

    def history_delete(self, p: dict) -> dict:
        from lippy import history
        item_id = _need(p, "id")
        if not history.delete(item_id):
            raise ApiError("not_found", "That dictation is no longer in your history.")
        _forget_learned(item_id)
        bus.publish("stats")
        return {"ok": True}

    def history_clear(self, p: dict) -> dict:
        from lippy import history
        history.clear()
        _forget_learned(None)
        bus.publish("stats")
        return {"ok": True}

    # --------------------------------------------------------------- dictionary
    def _dict_path(self):
        return config.USER_DICTIONARY_FILE

    def dictionary_list(self, p: dict) -> dict:
        from lippy import memory
        from lippy.settings_window import read_dictionary
        learned = [{"from": a, "to": b, "count": n} for a, b, n in memory.corrections()]
        return {"words": read_dictionary(self._dict_path()), "learned": learned}

    def dictionary_add(self, p: dict) -> dict:
        from lippy.settings_window import read_dictionary, write_dictionary
        word = " ".join(_need(p, "word").split())
        words = read_dictionary(self._dict_path())
        if word.lower() not in {w.lower() for w in words}:
            write_dictionary(self._dict_path(), [*words, word])
        return {"ok": True}

    def dictionary_remove(self, p: dict) -> dict:
        from lippy.settings_window import read_dictionary, write_dictionary
        word = " ".join(_need(p, "word").split())
        words = read_dictionary(self._dict_path())
        write_dictionary(self._dict_path(), [w for w in words if w != word])
        return {"ok": True}

    def learned_forget(self, p: dict) -> dict:
        from lippy import memory
        memory.forget_correction(_need(p, "from"))
        return {"ok": True}

    # ----------------------------------------------------------------- snippets
    def _snippets(self, required: bool = True):
        mod = _optional("lippy.snippets")
        if mod is None and required:
            raise ApiError("unavailable", "Snippets are not available in this build.")
        return mod

    def snippets_list(self, p: dict) -> dict:
        mod = self._snippets(required=False)
        if mod is None or not hasattr(mod, "list_snippets"):
            return {"items": []}
        return {"items": list(mod.list_snippets() or [])}

    def snippets_save(self, p: dict) -> dict:
        mod = self._snippets()
        trigger, text = _need(p, "trigger"), _need(p, "text")
        try:
            return mod.save(p.get("id") or None, trigger, text)
        except ValueError as e:
            raise ApiError("bad_params", str(e)) from None

    def snippets_delete(self, p: dict) -> dict:
        mod = self._snippets()
        mod.delete(_need(p, "id"))
        return {"ok": True}

    # ------------------------------------------------------------------- styles
    @staticmethod
    def _merged_styles(overrides: dict) -> dict:
        merged = dict(config.DEFAULT_APP_STYLES)
        for bundle, style in (overrides or {}).items():
            if style in config.STYLE_CHOICES:
                merged[str(bundle)] = style
            elif style in ("", None, "default"):
                merged.pop(str(bundle), None)
        return merged

    def styles_list(self, p: dict) -> dict:
        from lippy import settings
        overrides = settings.get("app_styles") or {}
        merged = self._merged_styles(overrides if isinstance(overrides, dict) else {})
        apps = []
        for bundle, style in merged.items():
            try:
                name = self.ui.app_name(bundle) or bundle
            except Exception:  # noqa: BLE001
                name = bundle
            apps.append({"bundle": bundle, "name": name, "style": style})
        apps.sort(key=lambda a: a["name"].lower())
        return {"apps": apps, "default": config.DEFAULT_STYLE,
                "options": [{"value": s, "label": STYLE_LABELS.get(s, s.capitalize())}
                            for s in config.STYLE_CHOICES]}

    def styles_set(self, p: dict) -> dict:
        from lippy import settings
        bundle, style = _need(p, "bundle"), _need(p, "style")
        if style != "default" and style not in config.STYLE_CHOICES:
            raise ApiError("bad_params", f"unknown style {style!r}")
        cur = settings.get("app_styles") or {}
        overrides = dict(cur) if isinstance(cur, dict) else {}
        if style == "default":
            overrides.pop(bundle, None)          # shipped apps go back to the shipped style
        elif config.DEFAULT_APP_STYLES.get(bundle) == style:
            overrides.pop(bundle, None)          # same as shipped: no override needed
        else:
            overrides[bundle] = style
        settings.set("app_styles", overrides)
        return {"ok": True}

    # -------------------------------------------------------------------- setup
    def setup_checklist(self, p: dict) -> dict:
        from lippy import settings
        items = [
            {"id": "key", "label": "Connect Claude", "done": self._has_key(), "action": "open_setup:key"},
            {"id": "permissions", "label": "Allow Accessibility and Input Monitoring",
             "done": self._perms_ok(), "action": "open_setup:permissions"},
            {"id": "camera", "label": "Check your camera", "done": self._camera_ok(),
             "action": "open_setup:camera"},
            {"id": "practice", "label": "Try your first dictation", "done": self._practiced(settings),
             "action": "open_setup:practice"},
            {"id": "tune", "label": "Tune Lippy to your lips", "done": self._tuned(),
             "action": self._tune_action()},
        ]
        if _contrib_enabled():          # sending clips to the maintainer is off by default
            items.append({"id": "contribute", "label": "Help improve Lippy",
                          "done": self._contributed(), "action": "open_recorder"})
        return {"items": items}

    def _has_key(self) -> bool:
        fn = getattr(self.app, "_has_claude_access", None)
        try:
            if callable(fn):
                return bool(fn())
            from lippy import keystore
            return keystore.has_api_key()
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _perm_status() -> dict:
        try:
            from lippy import permissions
            return dict(permissions.status())
        except Exception:  # noqa: BLE001
            return {}

    def _perms_ok(self) -> bool:
        st = self._perm_status()
        return st.get("accessibility") is True and st.get("input_monitoring") is not False

    def _camera_ok(self) -> bool:
        if self._perm_status().get("camera") is not True:
            return False
        return getattr(self.app, "_cam_problem", None) is None

    @staticmethod
    def _practiced(settings) -> bool:
        if settings.get("practice_done"):
            return True
        from lippy import history
        return any(d.get("status") in ("pasted", "copied") for d in history.recent(50))

    @staticmethod
    def _tuned() -> bool:
        from pathlib import Path
        return (Path(config.USER_DATA_DIR) / "adapter" / "adapter.json").exists()

    @staticmethod
    def _tune_action() -> str:
        """Enough clips recorded: train now; else open setup's Tune step to record them."""
        try:
            from lippy import onboarding
            if onboarding.recorded_tune_clips() >= onboarding.TUNE_MIN:
                return "tune_now"
        except Exception:  # noqa: BLE001
            pass
        return "open_setup:tune"

    @staticmethod
    def _contributed() -> bool:
        try:
            from lippy import contrib
            spk = contrib.current_speaker_id()
            return bool(spk) and bool(contrib.done_stems(spk))
        except Exception:  # noqa: BLE001
            return False

    # ------------------------------------------------------------------ actions
    def actions_run(self, p: dict) -> dict:
        action = _need(p, "action")
        name, _, arg = action.partition(":")
        app = self.app
        if name == "open_settings":
            tab = SETTINGS_TABS.get(arg) if arg else None
            if arg and tab is None:
                raise ApiError("bad_params", f"unknown settings tab {arg!r}")

            def go():
                from lippy import settings_window
                settings_window.show(app, tab=tab, menubar=getattr(app, "menubar", None))
            self.ui.on_main(go)
        elif name == "open_setup":
            if arg and arg not in SETUP_STEPS:
                raise ApiError("bad_params", f"unknown setup step {arg!r}")

            def go():
                from lippy import onboarding
                onboarding.show(app, step=arg or None)
            self.ui.on_main(go)
        elif name == "open_recorder" and not arg:
            def go():
                from lippy import recorder
                recorder.show(app)
            self.ui.on_main(go)
        elif name == "tune_now" and not arg:
            self._tune_now()
        elif name == "practice_words" and not arg:
            def go():
                from lippy import practice_pack
                practice_pack.open_recorder(app)
            self.ui.on_main(go)
        elif name == "tune_rollback" and not arg:
            from lippy import adapter
            if not adapter.rollback(getattr(app, "reader", None), getattr(app, "_reader_lock", None)):
                raise ApiError("unavailable", "There is no earlier tune-up to go back to.")
            bus.publish("tune", progress=1.0, message="Switched back to your previous tune-up.",
                        done=True, improved=True, rollback=True)
        elif name == "toggle_dictation" and not arg:
            fn = getattr(app, "toggle_handsfree", None)
            if not callable(fn):
                raise ApiError("unavailable", "Dictation is not running.")
            self.ui.on_main(fn)
        elif name == "open_log" and not arg:
            def go():
                from lippy.menubar import _open_log
                _open_log()
            self.ui.on_main(go)
        elif name == "copy_diagnostics" and not arg:
            from lippy import diagnostics
            threading.Thread(target=diagnostics.copy_diagnostics, args=(app,), daemon=True).start()
        elif name == "report_problem" and not arg:
            def go():
                from lippy import diagnostics
                diagnostics.report_problem(app)
            self.ui.on_main(go)
        elif name == "check_updates" and not arg:
            from lippy import updater
            if not updater.available():
                raise ApiError("unavailable", "Updates are checked only in release builds.")
            self.ui.on_main(updater.check_for_updates)
        else:
            raise ApiError("bad_params", f"unknown action {action!r}")
        return {"ok": True}

    def _tune_now(self) -> None:
        from lippy import adapter

        def prog(f: float, msg: str) -> None:
            bus.publish("tune", progress=round(float(f), 3), message=msg)

        def done(res) -> None:
            if isinstance(res, Exception):
                bus.publish("tune", progress=0.0, message=f"Tune-up failed: {res}", done=True,
                            improved=False)
            else:
                bus.publish("tune", progress=1.0, message=getattr(res, "message", ""), done=True,
                            improved=bool(getattr(res, "improved", False)))
        try:
            adapter.tune(self.app, on_progress=prog, on_done=done)
        except RuntimeError as e:
            raise ApiError("busy", str(e)) from None

    # ----------------------------------------------------------------- settings
    def settings_get(self, p: dict) -> dict:
        from lippy import settings
        return settings.all()

    def settings_set(self, p: dict) -> dict:
        from lippy import settings
        key = _need(p, "key")
        if key not in settings.DEFAULTS:
            raise ApiError("bad_params", f"unknown setting {key!r}")
        if "value" not in p:
            raise ApiError("bad_params", "missing 'value'")
        value = p["value"]
        default = settings.DEFAULTS[key]
        if isinstance(default, bool) and not isinstance(value, bool):
            raise ApiError("bad_params", f"{key} must be true or false")
        if isinstance(default, float) and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = float(value)
        elif default is not None and not isinstance(default, bool) and not isinstance(value, type(default)):
            raise ApiError("bad_params", f"{key} must be a {type(default).__name__}")
        settings.set(key, value)
        return {"ok": True}

    # --------------------------------------------------------------------- tune
    def tune_status(self, p: dict) -> dict:
        from lippy import adapter
        st = adapter.status()
        try:
            from lippy import learn
            st["learn"] = learn.home_summary()
        except Exception:  # noqa: BLE001
            st["learn"] = None
        return st

    def learn_status(self, p: dict) -> dict:
        from lippy import learn
        return learn.summary()
