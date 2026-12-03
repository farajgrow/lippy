"""Lippy's Home window: a native NSWindow hosting a WKWebView that shows lippy/home_static/index.html
(sidebar, stats, today's dictations, dictionary, snippets, styles, setup). No network: the page
is loaded from disk and talks to Python over one JSON bridge (docs/HOME_API.md):

    JS -> Python   window.webkit.messageHandlers.lippy.postMessage({id, method, params})
    Python -> JS   window.lippyBridge._resolve(id, result, error)      (reply)
                   window.lippyBridge._event(name, payload)           (bus events)

Methods live in lippy/home_api.py (pure Python, tested without AppKit); this module is the window,
the bridge plumbing and the few AppKit hooks the methods need (main thread, clipboard, re-paste
into the app that was frontmost before Home, app names, light/dark).

While Home is open Lippy shows a Dock icon (lippy/dock.py); clicking the Dock icon or opening
Lippy.app again while it runs reopens Home (install_reopen_handler).

    from lippy import home
    home.show(app)          # main thread

LIPPY_HOME_DEVTOOLS=1 enables Safari's Web Inspector on the page (right-click > Inspect Element).
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from lippy import bus

STATIC_DIR = Path(__file__).resolve().parent / "home_static"
INDEX = STATIC_DIR / "index.html"
WIN_W, WIN_H = 1100, 720
MIN_W, MIN_H = 880, 560
DRAG_H = 28                    # top strip that drags the window (the titlebar is transparent)
AUTOSAVE = "LippyHome"
REPASTE_SETTLE_S = 0.35        # after giving focus back, before Cmd+V
FORWARD = ("state", "history", "model", "tune", "stats")


def available() -> bool:
    try:
        import WebKit  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------- ObjC classes (once)
def _classes():
    g = globals()
    if "_HomeHandler" in g:
        return g["_HomeHandler"], g["_HomeWinDelegate"], g["_HomeDragStrip"], g["_HomeObserver"]
    import objc
    from AppKit import NSView
    from Foundation import NSObject

    WKScriptMessageHandler = objc.protocolNamed("WKScriptMessageHandler")
    WKNavigationDelegate = objc.protocolNamed("WKNavigationDelegate")
    WKUIDelegate = objc.protocolNamed("WKUIDelegate")

    # No webView:decidePolicyForNavigationAction:decisionHandler: here: PyObjC can't call that
    # block from Python. Off-page links are caught when they start loading instead.
    class LippyHomeHandler(NSObject, protocols=[WKScriptMessageHandler, WKNavigationDelegate,
                                                WKUIDelegate]):
        owner = None

        def userContentController_didReceiveScriptMessage_(self, ucc, message):
            if self.owner is not None:
                self.owner._on_message(message.body())

        def webView_didStartProvisionalNavigation_(self, wv, nav):
            url = wv.URL()
            if url is not None and _external(url):
                wv.stopLoading()        # the page stays; the link opens in the default browser
                _open_external(url)

        def webView_createWebViewWithConfiguration_forNavigationAction_windowFeatures_(
                self, wv, cfg, action, features):
            url = action.request().URL()
            if url is not None and _external(url):      # target=_blank / window.open
                _open_external(url)
            return None

        def webView_didFinishNavigation_(self, wv, nav):
            if self.owner is not None:
                self.owner._loaded()

        def webViewWebContentProcessDidTerminate_(self, wv):
            _log("home: web content process ended; reloading")
            if self.owner is not None:
                self.owner._load()

    class LippyHomeWinDelegate(NSObject):
        owner = None

        def windowWillClose_(self, note):
            if self.owner is not None:
                self.owner._closed()

    class LippyHomeDragStrip(NSView):
        """Transparent strip over the page's top edge: drag to move, double-click to zoom."""

        def mouseDown_(self, event):
            w = self.window()
            if w is None:
                return
            if event.clickCount() >= 2:
                w.performZoom_(None)
                return
            try:
                w.performWindowDragWithEvent_(event)
            except Exception:  # noqa: BLE001
                pass

        def acceptsFirstMouse_(self, event):
            return True

    class LippyHomeObserver(NSObject):
        owner = None

        def appActivated_(self, note):
            if self.owner is None:
                return
            try:
                from AppKit import NSRunningApplication, NSWorkspaceApplicationKey
                app = note.userInfo().objectForKey_(NSWorkspaceApplicationKey)
                me = NSRunningApplication.currentApplication()
                if app is not None and app.processIdentifier() != me.processIdentifier():
                    self.owner.prev_app = app
            except Exception:  # noqa: BLE001
                pass

    g.update(_HomeHandler=LippyHomeHandler, _HomeWinDelegate=LippyHomeWinDelegate,
             _HomeDragStrip=LippyHomeDragStrip, _HomeObserver=LippyHomeObserver)
    return LippyHomeHandler, LippyHomeWinDelegate, LippyHomeDragStrip, LippyHomeObserver


def _external(url) -> bool:
    return str(url.scheme() or "").lower() in ("http", "https", "mailto")


def _open_external(url) -> None:
    try:
        from AppKit import NSWorkspace
        NSWorkspace.sharedWorkspace().openURL_(url)
    except Exception:  # noqa: BLE001
        pass


def _to_python(body: Any) -> Any:
    """A WKScriptMessage body (NSDictionary / NSString / ...) -> plain Python via JSON."""
    if isinstance(body, str):
        return json.loads(body)
    from Foundation import NSJSONSerialization
    data, err = NSJSONSerialization.dataWithJSONObject_options_error_(body, 0, None)
    if data is None:
        raise ValueError(f"message is not JSON: {err}")
    return json.loads(bytes(data))


def _js(value: Any) -> str:
    # ensure_ascii escapes U+2028/2029 too, so the result is always a valid JS literal
    return json.dumps(value, ensure_ascii=True, default=str)


# ------------------------------------------------------------------------------ window side
class _HomeUI:
    """What home_api needs from the window (see home_api.NullUI)."""

    def __init__(self, ctl: "HomeWindow"):
        self.ctl = ctl

    def on_main(self, fn) -> None:
        from PyObjCTools import AppHelper

        def run():
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                _log(f"home: action failed: {e!r}")
        if threading.current_thread() is threading.main_thread():
            run()
        else:
            AppHelper.callAfter(run)

    def copy_text(self, text: str) -> None:
        from lippy.output import set_text
        done = threading.Event()

        def run():
            try:
                set_text(text)
            finally:
                done.set()
        self.on_main(run)
        done.wait(2.0)

    def repaste(self, text: str) -> None:
        from lippy.home_api import ApiError
        from lippy.output import has_accessibility, paste, set_text
        from lippy.pill import _reactivate
        if not has_accessibility():
            self.copy_text(text)
            raise ApiError("no_accessibility", "Lippy needs Accessibility permission to paste. "
                                               "The text is on your clipboard instead.")
        prev = self.ctl.prev_app
        done = threading.Event()

        def front():
            try:
                _reactivate(prev)
            finally:
                done.set()
        self.on_main(front)
        done.wait(2.0)
        time.sleep(REPASTE_SETTLE_S)
        try:
            paste(text)
        except Exception as e:  # noqa: BLE001
            set_text(text)
            raise ApiError("paste_failed", f"Couldn't paste ({e}). The text is on your clipboard.") from None

    def app_name(self, bundle: str) -> str:
        from lippy.settings_window import app_display_name
        return app_display_name(bundle)

    def appearance(self) -> str:
        """The window's effective light/dark, read on the main thread (it follows NSApp's
        appearance, i.e. the user's Appearance setting, then macOS)."""
        ctl = self.ctl
        done = threading.Event()

        def run():
            try:
                ctl.appearance = _appearance(ctl.win)
            finally:
                done.set()
        self.on_main(run)
        done.wait(1.0)
        return ctl.appearance


class HomeWindow:
    def __init__(self, app, index: Path = INDEX, root: Optional[Path] = None):
        from lippy.home_api import HomeAPI
        self.app = app
        self.index = Path(index)
        self.root = Path(root) if root else self.index.parent
        self.win = None
        self.web = None
        self.handler = None
        self.prev_app = None
        self.appearance = "light"
        self.loaded = False
        self._observer = None
        self._old_win = None
        self._unsub_settings = None
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="home")
        self.api = HomeAPI(app, _HomeUI(self))

    # ------------------------------------------------------------------ build
    def _build(self, offscreen: bool = False) -> None:
        from AppKit import (
            NSBackingStoreBuffered, NSColor, NSViewHeightSizable, NSViewMinYMargin, NSViewWidthSizable,
            NSWindow, NSWindowStyleMaskClosable, NSWindowStyleMaskFullSizeContentView,
            NSWindowStyleMaskMiniaturizable, NSWindowStyleMaskResizable, NSWindowStyleMaskTitled,
        )
        from Foundation import NSMakeRect
        from WebKit import WKUserContentController, WKWebView, WKWebViewConfiguration
        Handler, WinDelegate, DragStrip, _ = _classes()

        mask = (NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
                | NSWindowStyleMaskResizable | NSWindowStyleMaskFullSizeContentView)
        x = -10000 if offscreen else 0
        w = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(x, 0, WIN_W, WIN_H), mask, NSBackingStoreBuffered, False)
        w.setTitle_("Lippy")
        w.setTitlebarAppearsTransparent_(True)
        w.setTitleVisibility_(1)                     # NSWindowTitleHidden
        w.setReleasedWhenClosed_(False)
        w.setContentMinSize_((MIN_W, MIN_H))
        w.setBackgroundColor_(NSColor.windowBackgroundColor())
        if not offscreen:
            w.setFrameAutosaveName_(AUTOSAVE)
            if not w.setFrameUsingName_(AUTOSAVE):
                w.center()
        self.delegate = WinDelegate.alloc().init()
        self.delegate.owner = self
        w.setDelegate_(self.delegate)

        self.handler = Handler.alloc().init()
        self.handler.owner = self
        ucc = WKUserContentController.alloc().init()
        ucc.addScriptMessageHandler_name_(self.handler, "lippy")
        cfg = WKWebViewConfiguration.alloc().init()
        cfg.setUserContentController_(ucc)
        prefs = cfg.preferences()
        if os.environ.get("LIPPY_HOME_DEVTOOLS"):
            try:
                prefs.setValue_forKey_(True, "developerExtrasEnabled")
            except Exception:  # noqa: BLE001
                pass
        content = w.contentView()
        bounds = content.bounds()
        web = WKWebView.alloc().initWithFrame_configuration_(bounds, cfg)
        web.setAutoresizingMask_(NSViewWidthSizable | NSViewHeightSizable)
        web.setNavigationDelegate_(self.handler)
        web.setUIDelegate_(self.handler)
        try:
            web.setValue_forKey_(False, "drawsBackground")   # no white flash before the page paints
        except Exception:  # noqa: BLE001
            pass
        try:
            web.setUnderPageBackgroundColor_(NSColor.clearColor())   # macOS 12+: no grey on overscroll
        except Exception:  # noqa: BLE001
            pass
        try:
            if os.environ.get("LIPPY_HOME_DEVTOOLS"):
                web.setInspectable_(True)
        except Exception:  # noqa: BLE001
            pass
        # Glass: native sidebar vibrancy under the whole (transparent) page. The page paints its
        # main pane opaque and leaves the sidebar clear (html.native in app.css), so the traffic
        # lights and the sidebar sit on real vibrancy. Without it the window background shows.
        try:
            from AppKit import NSVisualEffectView
            fx = NSVisualEffectView.alloc().initWithFrame_(bounds)
            fx.setAutoresizingMask_(NSViewWidthSizable | NSViewHeightSizable)
            fx.setMaterial_(7)          # NSVisualEffectMaterialSidebar
            fx.setBlendingMode_(0)      # NSVisualEffectBlendingModeBehindWindow
            fx.setState_(0)             # NSVisualEffectStateFollowsWindowActiveState
            content.addSubview_(fx)
        except Exception:  # noqa: BLE001
            pass
        content.addSubview_(web)
        strip = DragStrip.alloc().initWithFrame_(
            NSMakeRect(0, bounds.size.height - DRAG_H, bounds.size.width, DRAG_H))
        strip.setAutoresizingMask_(NSViewWidthSizable | NSViewMinYMargin)
        content.addSubview_(strip)
        self.win, self.web, self.ucc = w, web, ucc
        self._load()

    def _load(self) -> None:
        from Foundation import NSURL
        if self.web is None:
            return
        self.loaded = False
        if not self.index.exists():
            self.web.loadHTMLString_baseURL_(
                "<body style='font:14px -apple-system;padding:40px'>Lippy's Home page is missing "
                f"from this build ({self.index.name}).</body>", None)
            return
        url = NSURL.fileURLWithPath_(str(self.index))
        root = NSURL.fileURLWithPath_isDirectory_(str(self.root), True)
        self.web.loadFileURL_allowingReadAccessToURL_(url, root)

    def _loaded(self) -> None:
        self.loaded = True

    # -------------------------------------------------------------- lifecycle
    def is_visible(self) -> bool:
        try:
            return self.win is not None and bool(self.win.isVisible())
        except Exception:  # noqa: BLE001
            return False

    def open(self, offscreen: bool = False) -> None:
        from AppKit import NSApplication
        from lippy import dock
        from lippy.pill import _frontmost_app
        prev = _frontmost_app()
        if prev is not None:
            self.prev_app = prev
        self.appearance = _appearance(self.win)
        if self.win is None:
            self._build(offscreen=offscreen)
            self._start_feeds()
        if offscreen:
            self.win.orderFront_(None)
            return
        dock.want("home", True)
        self.win.makeKeyAndOrderFront_(None)
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)

    def close(self) -> None:
        if self.win is not None:
            self.win.close()

    def _closed(self) -> None:
        from lippy import dock
        self._stop_feeds()
        try:
            self.ucc.removeScriptMessageHandlerForName_("lippy")
        except Exception:  # noqa: BLE001
            pass
        try:
            self.web.stopLoading()
            self.web.setNavigationDelegate_(None)
            self.web.setUIDelegate_(None)
        except Exception:  # noqa: BLE001
            pass
        if self.handler is not None:
            self.handler.owner = None
        # Keep the closing window alive until the next open (it is mid-close right now).
        self._old_win = self.win
        self.win, self.web, self.handler, self.loaded = None, None, None, False
        dock.want("home", False)

    # ------------------------------------------------------------------ bridge
    def _on_message(self, body: Any) -> None:
        try:
            msg = _to_python(body)
        except Exception as e:  # noqa: BLE001
            _log(f"home: bad bridge message: {e!r}")
            return
        self._pool.submit(self._handle, msg)

    def _handle(self, msg: Any) -> None:
        t0 = time.time()
        reply = self.api.dispatch(msg)
        if os.environ.get("LIPPY_HOME_LOG") or reply["error"]:
            method = msg.get("method") if isinstance(msg, dict) else None
            _log(f"home: {method} -> {'error ' + reply['error']['code'] if reply['error'] else 'ok'}"
                 f" ({(time.time() - t0) * 1000:.0f} ms)")
        self._eval(f"window.lippyBridge && window.lippyBridge._resolve("
                   f"{_js(reply['id'])}, {_js(reply['result'])}, {_js(reply['error'])})")

    def send_event(self, name: str, payload: Any) -> None:
        self._eval(f"window.lippyBridge && window.lippyBridge._event({_js(name)}, {_js(payload)})")

    def _eval(self, js: str) -> None:
        """evaluateJavaScript on the main thread (from any thread)."""
        from PyObjCTools import AppHelper

        def run():
            if self.web is not None:
                self.web.evaluateJavaScript_completionHandler_(js, None)
        if threading.current_thread() is threading.main_thread():
            run()
        else:
            AppHelper.callAfter(run)

    # ------------------------------------------------------------------- feeds
    def _start_feeds(self) -> None:
        from AppKit import NSWorkspace, NSWorkspaceDidActivateApplicationNotification
        from lippy import settings
        bus.subscribe(self._on_bus)
        self._unsub_settings = settings.subscribe(self._on_settings)
        Observer = _classes()[3]
        self._observer = Observer.alloc().init()
        self._observer.owner = self
        NSWorkspace.sharedWorkspace().notificationCenter().addObserver_selector_name_object_(
            self._observer, "appActivated:", NSWorkspaceDidActivateApplicationNotification, None)

    def _stop_feeds(self) -> None:
        from AppKit import NSWorkspace
        bus.unsubscribe(self._on_bus)
        if self._unsub_settings:
            self._unsub_settings()
            self._unsub_settings = None
        if self._observer is not None:
            NSWorkspace.sharedWorkspace().notificationCenter().removeObserver_(self._observer)
            self._observer.owner = None
            self._observer = None

    def _on_settings(self, changed: dict) -> None:
        self.send_event("settings", dict(changed))

    def appearance_changed(self) -> None:
        """NSApp's appearance may have changed (lippy.appearance.apply): tell the page. Main thread."""
        self.appearance = _appearance(self.win)
        payload = {"appearance": self.appearance}
        try:
            from lippy.home_api import glow_info
            payload.update(glow_info(self.appearance))   # "auto" may now draw another style
        except Exception as e:  # noqa: BLE001
            _log(f"glow info: {e!r}")
        self.send_event("appearance", payload)

    def _on_bus(self, ev: dict) -> None:
        kind = ev.get("kind")
        if kind not in FORWARD:
            return
        payload = event_payload(ev)
        if payload is not None:
            self.send_event(kind, payload)


def event_payload(ev: dict) -> Optional[dict]:
    """A bus event -> the contract's event payload (None = don't forward)."""
    kind = ev.get("kind")
    data = {k: v for k, v in ev.items() if k not in ("kind", "t")}
    if kind == "history":
        from lippy.home_api import history_item
        item = ev.get("item")
        return history_item(item) if isinstance(item, dict) else None
    if kind == "stats":
        return {}
    if kind == "state":
        data.setdefault("text", "")
        return data
    if kind == "model":
        done, total = ev.get("done"), ev.get("total")
        prog = (float(done) / float(total)) if isinstance(done, (int, float)) and total else None
        return {"phase": ev.get("phase") or "", "progress": prog, "text": ev.get("text", "")}
    return data


def _appearance(win=None) -> str:
    """"light" / "dark": the window's effective appearance (else NSApp's), which follows the
    app's Appearance setting (lippy.appearance) before macOS's. Main thread."""
    try:
        from AppKit import NSAppearanceNameAqua, NSAppearanceNameDarkAqua, NSApplication
        src = win if win is not None else NSApplication.sharedApplication()
        best = src.effectiveAppearance() \
            .bestMatchFromAppearancesWithNames_([NSAppearanceNameAqua, NSAppearanceNameDarkAqua])
        return "dark" if best == NSAppearanceNameDarkAqua else "light"
    except Exception:  # noqa: BLE001
        return "light"


# ------------------------------------------------------------------------------ public API
_controller: Optional[HomeWindow] = None


def show(app) -> None:
    """Open (or bring forward) the Home window. Main thread."""
    global _controller
    if _controller is None:
        _controller = HomeWindow(app)
    _controller.open()


def is_open() -> bool:
    return _controller is not None and _controller.is_visible()


def appearance_changed() -> None:
    """Called by lippy.appearance.apply (main thread): re-theme the page if Home is open."""
    if _controller is not None and _controller.web is not None:
        _controller.appearance_changed()


_reopen_delegate = None


def install_reopen_handler(app) -> bool:
    """Clicking the Dock icon / opening Lippy.app again while it runs shows Home. Sets an
    NSApplication delegate when there is none yet (Lippy has no other app delegate)."""
    global _reopen_delegate
    try:
        import objc  # noqa: F401
        from AppKit import NSApplication
        from Foundation import NSObject
        ns = NSApplication.sharedApplication()
        if ns.delegate() is not None:
            return False
        cls = globals().get("_HomeAppDelegate")
        if cls is None:
            class LippyHomeAppDelegate(NSObject):
                lippy_app = None

                def applicationShouldHandleReopen_hasVisibleWindows_(self, ns_app, has_visible):
                    try:
                        show(self.lippy_app)
                    except Exception as e:  # noqa: BLE001
                        _log(f"home: reopen failed: {e!r}")
                    return False
            cls = globals()["_HomeAppDelegate"] = LippyHomeAppDelegate
        d = cls.alloc().init()
        d.lippy_app = app
        _reopen_delegate = d            # NSApplication.delegate is weak: keep it alive
        ns.setDelegate_(d)
        return True
    except Exception as e:  # noqa: BLE001
        _log(f"home: reopen handler not installed: {e!r}")
        return False
