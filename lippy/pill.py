"""Floating, non-activating status pill (PyObjC / AppKit).

Focus rules:
- Normally the panel ignores the mouse and can never become key: it never takes focus.
- In PREVIEW / CONFIRM the panel accepts mouse clicks (first mouse, no activation), so clicking an
  option fires on_pick while the user's app stays frontmost.
- Only in edit mode may the panel become key. It is a non-activating panel, so it takes the
  keyboard WITHOUT activating Lippy: the user's app stays frontmost and no other Lippy window
  (Home, Settings) is raised. On Enter / Esc focus goes back to the user's app before the handler
  runs. (Only if the panel can't become key do we activate, without raising all windows.)
- Hands-free LISTENING (set_handsfree) also accepts clicks: click anywhere = stop.
- The mini resting pill (bottom centre, shown while the big pill is hidden) is its own
  non-activating panel that never becomes key: left click = on_click, right / ctrl-click = a
  "Recent" history menu popped up without activating Lippy (if the system activates us anyway,
  focus is handed back to the previous app when the menu closes).

Motion (see lippy/pill_anim.py): neither panel ever resizes while it animates. Each is a fixed-size
transparent panel; the pill inside is a shape (a CAShapeLayer mask over the blur, plus a shadow
following the same path) that Core Animation springs between sizes. Content changes crossfade.
Everything continuous (indicator breathing / spinning, loading pulse) is a Core Animation
animation added once, so it runs on the render server even while the main thread is blocked.
No NSTimer drives any animation; timers are only used for one-shot delays (call_later).
Reduce Motion: springs become quick fades.
"""
from __future__ import annotations

import math
import sys
import time
import traceback
from typing import Callable, Optional

import objc
from AppKit import (
    NSApplication, NSApplicationActivationPolicyAccessory, NSBackingStoreBuffered, NSBezierPath,
    NSColor, NSFont, NSMakeRect, NSPanel, NSScreen, NSTextField, NSTextAlignmentCenter,
    NSTextAlignmentLeft, NSTimer, NSView, NSVisualEffectView, NSWorkspace,
    NSRunningApplication, NSTrackingArea, NSScrollView,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary, NSWindowCollectionBehaviorStationary,
    NSWindowStyleMaskBorderless, NSWindowStyleMaskNonactivatingPanel,
    NSLineBreakByWordWrapping, NSLineBreakByTruncatingTail,
    NSMenu, NSMenuItem, NSEvent, NSMutableParagraphStyle,
    NSMutableAttributedString, NSAttributedString, NSForegroundColorAttributeName,
    NSFontAttributeName, NSParagraphStyleAttributeName, NSImage, NSValue,
)
from Foundation import NSObject, NSInsetRect, NSPointInRect, NSOffsetRect
from PyObjCTools import AppHelper
from Quartz import CALayer, CAShapeLayer, CATransaction

from lippy import pill_anim as anim
from lippy.pill_anim import Glow, Indicator, indicator_mode
from lippy.types import AppState

PILL_WIDTH = 600
PAD = 18
CORNER_RADIUS = 22           # max corner radius; compact pills are full capsules (radius = h / 2)
BOTTOM_MARGIN = 90
SHADOW_M = 28                # transparent margin around the widest pill (shadow, spring overshoot)
PANEL_W = PILL_WIDTH + 2 * SHADOW_M
PANEL_EXTRA_H = 220          # panel height = text area max + this (status, rows, hints, button)
MAX_LINES = 0                # no line cap: the pill grows, then scrolls (see _max_text_h)
MAX_TEXT_FRACTION = 0.45     # transcript area can take up to this share of the screen height
SENT_SHOW_S = 0.9
FADE_S = 0.30                # hide: shrink into the mini pill and fade (springs keep settling)
MORPH_S = 0.45               # roughly how long a spring morph takes to settle
CONTENT_FADE_S = 0.18        # new content fades in while the old one (a snapshot) fades out
GHOST_FADE_S = 0.12
# Mini resting pill (Wispr-style): capsule at the bottom centre of the visible frame.
MINI_W, MINI_H = 44, 9            # resting capsule
MINI_HOVER_H = 24                 # hovered capsule height (width fits the label)
MINI_PAD = 5                      # invisible hit margin around the capsule (easier to hover)
MINI_BOTTOM = 10                  # capsule bottom above the visible frame's bottom (above the Dock)
MINI_PANEL_MIN_W = 460            # fixed mini panel width (hovered capsule + margin fits in it)
MINI_PANEL_H = MINI_HOVER_H + 2 * MINI_PAD
MINI_LEAVE_S = 0.25          # pointer must be outside the grown pill this long before it shrinks
MINI_LABEL = "Click to dictate  ·  right-click: history"
HISTORY_MAX = 20
HISTORY_TEXT_CHARS = 60
LISTEN_HANDSFREE = "Reading your lips…  ·  click to stop"   # status text fallback (the icon replaces it)
# Listening pill: just the indicator (a calm breathing lips glyph), like Wispr's bubble.
LISTEN_H = 44
LISTEN_PILL_W = 104
LISTEN_HINT_PILL_W = 150     # with "click to stop" under the icon
ICON_BOX = 30                # indicator size while listening
ICON_INLINE = 18             # indicator size inline with a status line (processing / done)
ICON_GAP = 7
ACTIVITY_HZ = 10             # lip level reaches the indicator at most this often
EYE_STOP_HINT = "click to stop"
SENT_TEXT = "Pasted"
# --- error messages / no-face state (lippy/messages.py) ---
ERROR_BTN_H = 26
ERROR_BTN_PAD_X = 14
FACE_LOST_HINT = "can't see your mouth"
FACE_LOST_PILL_W = 190       # a little wider so the hint fits under the amber icon
NS_EVENT_MODIFIER_CONTROL = 1 << 18
HINT = "⌥ paste  ·  ✕ discard  ·  click to edit"     # the ⌥ follows the chosen hotkey: preview_hint()
CONFIRM_HEADER = "Did you mean…?"
CONFIRM_HINT = "click one to check or fix it  ·  ⌥ paste the first  ·  ✕ discard"
EDIT_HEADER = "Edit, then press Enter"
EDIT_HINT = "Enter = paste  ·  Esc = cancel"
MAX_OPTIONS = 2              # best reading + one alternative; three confused people
OPTION_MAX_LINES = 8
ROW_PAD_X = 12
ROW_PAD_Y = 7
ROW_GAP = 6
EDIT_BTN_W = 30
CLOSE_SIZE = 18
EDIT_MAX_H = 5 * 24
# Delay between re-activating the user's app and calling the handler (so Cmd+V lands there).
REFOCUS_DELAY_S = 0.2
# Ignore resign-key right after entering edit mode (activation shuffles key status briefly).
EDIT_RESIGN_GRACE_S = 0.4
# NSWindowLevel: floating(3) / status(25) / screenSaver(1000). Status shows over fullscreen apps.
PILL_LEVEL = 25
# NSVisualEffectMaterialHUDWindow = 13 (adapts to light/dark)
HUD_MATERIAL = 13
NS_ACTIVATE_IGNORING_OTHER_APPS = 1 << 1
NS_EVENT_MODIFIER_OPTION = 1 << 19
# NSTrackingMouseEnteredAndExited | NSTrackingActiveAlways | NSTrackingInVisibleRect
TRACKING_OPTS = 0x01 | 0x80 | 0x200
# The big panel is fixed-size and mostly transparent, but its shadow / glow pixels are not fully
# transparent, so it must never take the mouse outside the drawn pill. While the pill is
# interactive we follow the pointer (no Accessibility needed for mouse-move monitors) and let the
# panel take the mouse only while the pointer is over the pill's shape.
NS_MOUSE_MOVED_MASK = 1 << 5            # NSEventMaskMouseMoved
NS_LEFT_DRAGGED_MASK = 1 << 6           # NSEventMaskLeftMouseDragged
PASSTHROUGH_INSET = 2.0                 # shrink the hit shape slightly (edges belong to the halo)


def _hotkey_symbol() -> str:
    try:
        from lippy import hotkey
        return hotkey.symbol()
    except Exception:  # noqa: BLE001
        return "⌥"


def preview_hint(symbol: Optional[str] = None) -> str:
    """Hint under a preview, naming the user's hotkey (⌥, ⌘, F13...)."""
    return HINT.replace("⌥", symbol or _hotkey_symbol(), 1)


def confirm_hint(symbol: Optional[str] = None) -> str:
    return CONFIRM_HINT.replace("⌥", symbol or _hotkey_symbol(), 1)


def eye_stop_hint() -> str:
    """While reading lips hands-free: how to stop (toggle mode: the hotkey works too)."""
    try:
        from lippy import config
        if config.HOTKEY_MODE == "toggle":
            return f"{_hotkey_symbol()} or click to stop"
    except Exception:  # noqa: BLE001
        pass
    return EYE_STOP_HINT


def progress_label(fraction: Optional[float], note: str = "") -> str:
    """Short hover text for the model download: 'Downloading model 43% · 430 of 1002 MB'."""
    import re
    if fraction is None:
        return MINI_LABEL
    verb = "Checking" if note.lower().startswith("checking") else "Downloading"
    out = f"{verb} model {int(fraction * 100)}%"
    m = re.search(r"\(([\d,.]+ of [\d,.]+ MB)\)", note or "")
    return out + (f"  ·  {m.group(1)}" if m else "")


def _screen_at(x: float, y: float):
    """The NSScreen containing Cocoa point (x, y), or None."""
    for scr in NSScreen.screens() or []:
        f = scr.frame()
        if f.origin.x <= x < f.origin.x + f.size.width and f.origin.y <= y < f.origin.y + f.size.height:
            return scr
    return None


def target_screen():
    """Where the pills go: the screen with the frontmost app's front window, else the one with
    the mouse, else the main screen. (Window bounds need no Screen Recording permission.)"""
    import os
    try:
        from Quartz import (CGWindowListCopyWindowInfo, kCGNullWindowID,
                            kCGWindowListExcludeDesktopElements, kCGWindowListOptionOnScreenOnly)
        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        pid = int(front.processIdentifier()) if front is not None else 0
        screens = NSScreen.screens() or []
        if pid and pid != os.getpid() and screens:
            primary_h = screens[0].frame().size.height   # CG origin = top-left of the primary screen
            infos = CGWindowListCopyWindowInfo(
                kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements, kCGNullWindowID)
            for w in infos or []:
                if int(w.get("kCGWindowOwnerPID", -1)) != pid or int(w.get("kCGWindowLayer", 1)) != 0:
                    continue
                b = w.get("kCGWindowBounds") or {}
                bw, bh = float(b.get("Width", 0)), float(b.get("Height", 0))
                if bw < 80 or bh < 80:
                    continue
                scr = _screen_at(float(b.get("X", 0)) + bw / 2,
                                 primary_h - (float(b.get("Y", 0)) + bh / 2))
                if scr is not None:
                    return scr
    except Exception:  # noqa: BLE001
        pass
    try:
        p = NSEvent.mouseLocation()
        scr = _screen_at(p.x, p.y)
        if scr is not None:
            return scr
    except Exception:  # noqa: BLE001
        pass
    return NSScreen.mainScreen() or (NSScreen.screens() or [None])[0]


class _ScreenObserver(NSObject):
    """Re-places the pills when displays change or another app comes to the front."""
    pill = None

    def screensChanged_(self, note):
        if self.pill is not None:
            self.pill._replace_on_screen()

    def appActivated_(self, note):
        if self.pill is not None:
            # the new app's windows settle a moment after activation
            self.pill.call_later(0.15, self.pill._replace_on_screen)


def _log(msg: str) -> None:
    print(f"[pill] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------- focus helpers (patchable in tests)
def _frontmost_app():
    """The app the user is typing in, or None if it is Lippy itself / unknown."""
    try:
        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        me = NSRunningApplication.currentApplication()
        if app is None or (me is not None and app.processIdentifier() == me.processIdentifier()):
            return None
        return app
    except Exception:  # noqa: BLE001
        return None


def _activate_self() -> None:
    """Fallback only (the edit panel normally takes the keyboard without activating Lippy).
    Activate WITHOUT NSApplicationActivateAllWindows and without activateIgnoringOtherApps:,
    which brought every Lippy window (Home, Settings) in front of the user's app."""
    try:
        NSRunningApplication.currentApplication().activateWithOptions_(0)
    except Exception:  # noqa: BLE001
        pass


def _reactivate(app) -> None:
    """Give focus back to `app`; if it is gone, just step Lippy aside."""
    try:
        if app is not None and not app.isTerminated():
            if app.activateWithOptions_(NS_ACTIVATE_IGNORING_OTHER_APPS):
                return
    except Exception:  # noqa: BLE001
        pass
    try:
        NSApplication.sharedApplication().deactivate()
    except Exception:  # noqa: BLE001
        pass


def pointer_over_pill(point, shape_rect, inset: float = PASSTHROUGH_INSET) -> bool:
    """True if `point` (screen coords) is over the pill's shape (screen rect), inset a little.
    Corners count as inside: the rect is only a few points larger than the rounded shape."""
    if shape_rect is None:
        return False
    x, y = point[0], point[1]
    return (shape_rect.origin.x + inset <= x <= shape_rect.origin.x + shape_rect.size.width - inset
            and shape_rect.origin.y + inset <= y <= shape_rect.origin.y + shape_rect.size.height - inset)


def _reduce_motion() -> bool:
    try:
        return bool(NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion())
    except Exception:  # noqa: BLE001
        return False


def _glow_settings():
    """('pill_glow', 'pill_glow_style') from settings.json, with safe defaults."""
    try:
        from lippy import settings
        return bool(settings.get("pill_glow")), str(settings.get("pill_glow_style") or "")
    except Exception:  # noqa: BLE001
        return True, anim.DEFAULT_GLOW_STYLE


def _ago(t) -> str:
    try:
        d = max(0.0, time.time() - float(t))
    except Exception:  # noqa: BLE001
        return ""
    if d < 60:
        return "just now"
    if d < 3600:
        return f"{int(d // 60)} min ago"
    if d < 86400:
        return f"{int(d // 3600)} h ago"
    return f"{int(d // 86400)} d ago"


def _truncate(text: str, n: int) -> str:
    t = " ".join(str(text).split())
    return t if len(t) <= n else t[: n - 1].rstrip() + "…"


# ------------------------------------------------------------------------------- AppKit classes
class _NoFocusPanel(NSPanel):
    """Can become key only while `allow_key` is set (edit mode)."""
    allow_key = False

    def canBecomeKeyWindow(self):
        return bool(self.allow_key)

    def canBecomeMainWindow(self):
        return False


class _ClickView(NSView):
    """A clickable area that never activates the app: accepts first mouse, swallows its subviews'
    hits, fires `on_click(option_held)` on mouse-up inside, optional rounded hover background
    (bg / bg_hover: an NSColor, or a callable returning one so it follows light / dark)."""
    on_click = None
    bg = None        # NSColor or None
    bg_hover = None
    hovering = False
    pressed = False
    radius = 8.0

    def acceptsFirstMouse_(self, event):
        return True

    def acceptsFirstResponder(self):
        return False

    def hitTest_(self, point):
        hit = objc.super(_ClickView, self).hitTest_(point)
        return self if hit is not None else None

    def updateTrackingAreas(self):
        for a in list(self.trackingAreas() or []):
            self.removeTrackingArea_(a)
        area = NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
            self.bounds(), TRACKING_OPTS, self, None)
        self.addTrackingArea_(area)
        objc.super(_ClickView, self).updateTrackingAreas()

    def mouseEntered_(self, event):
        self.hovering = True
        self.setNeedsDisplay_(True)

    def mouseExited_(self, event):
        self.hovering = False
        self.pressed = False
        self.setNeedsDisplay_(True)

    scroll_target = None   # an NSScrollView inside us that should receive the scroll wheel

    def scrollWheel_(self, event):
        if self.scroll_target is not None:
            self.scroll_target.scrollWheel_(event)
        else:
            objc.super(_ClickView, self).scrollWheel_(event)

    def mouseDown_(self, event):
        self.pressed = True
        self.setNeedsDisplay_(True)

    def mouseUp_(self, event):
        was = self.pressed
        self.pressed = False
        self.setNeedsDisplay_(True)
        if not was:
            return
        p = self.convertPoint_fromView_(event.locationInWindow(), None)
        b = self.bounds()
        if not (0 <= p.x <= b.size.width and 0 <= p.y <= b.size.height):
            return
        alt = bool(event.modifierFlags() & NS_EVENT_MODIFIER_OPTION)
        if self.on_click is not None:
            self.on_click(alt)

    def drawRect_(self, rect):
        c = self.bg_hover if (self.hovering or self.pressed) and self.bg_hover is not None else self.bg
        if callable(c):
            c = c()     # built now, in the view's appearance (derived colours don't follow it)
        if c is None:
            return
        c.setFill()
        NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            self.bounds(), self.radius, self.radius).fill()


class _MiniView(NSView):
    """Content of the mini resting pill (a fixed-size panel): hosts the capsule layers, tracks hover
    over the capsule's hit area only, routes clicks. Draws nothing itself."""
    pill = None
    pressed = False

    def acceptsFirstMouse_(self, event):
        return True

    def acceptsFirstResponder(self):
        return False

    def _hit_rect(self):
        return self.pill._mini_hit_local() if self.pill is not None else self.bounds()

    def hitTest_(self, point):
        p = self.convertPoint_fromView_(point, self.superview()) if self.superview() is not None else point
        return self if NSPointInRect(p, self._hit_rect()) else None

    def updateTrackingAreas(self):
        for a in list(self.trackingAreas() or []):
            self.removeTrackingArea_(a)
        self.addTrackingArea_(NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
            self._hit_rect(), TRACKING_OPTS & ~0x200, self, None))
        objc.super(_MiniView, self).updateTrackingAreas()

    def mouseEntered_(self, event):
        if self.pill is not None:
            self.pill._mini_hover(True)

    def mouseExited_(self, event):
        self.pressed = False
        if self.pill is not None:
            self.pill._mini_hover(False)

    def mouseDown_(self, event):
        if event.modifierFlags() & NS_EVENT_MODIFIER_CONTROL:
            self.pressed = False
            if self.pill is not None:
                self.pill._show_history_menu()
            return
        self.pressed = True

    def mouseUp_(self, event):
        was, self.pressed = self.pressed, False
        if not was or self.pill is None:
            return
        p = self.convertPoint_fromView_(event.locationInWindow(), None)
        if NSPointInRect(p, self._hit_rect()):
            self.pill._mini_clicked()

    def rightMouseDown_(self, event):
        if self.pill is not None:
            self.pill._show_history_menu()

    def viewDidChangeEffectiveAppearance(self):
        if self.pill is not None:
            self.pill._mini_colors()


class _PillRootView(NSView):
    """Content view of the big (fixed-size, transparent) panel: only its subviews take clicks."""
    pill = None

    def viewDidChangeEffectiveAppearance(self):
        if self.pill is not None:
            self.pill._refresh_appearance()

    def hitTest_(self, point):
        hit = objc.super(_PillRootView, self).hitTest_(point)
        return None if hit is self else hit


class _PillGhostView(NSView):
    """Snapshot of the previous content, faded out over the new one (crossfade). No clicks."""

    def hitTest_(self, point):
        return None


class _MenuTarget(NSObject):
    pill = None

    def pick_(self, sender):
        if self.pill is not None:
            self.pill._history_pick(str(sender.representedObject() or ""))


class _PillDelegate(NSObject):
    """Text-field delegate (Enter / Esc / growth) and panel delegate (lost key = cancel)."""
    pill = None

    @objc.typedSelector(b"Z@:@@:")
    def control_textView_doCommandBySelector_(self, control, textView, sel):
        name = sel.decode() if isinstance(sel, bytes) else str(sel)
        if self.pill is None:
            return False
        if name in ("insertNewline:", "insertLineBreak:"):
            self.pill._finish_edit(True)
            return True
        if name == "cancelOperation:":
            self.pill._finish_edit(False)
            return True
        return False

    def controlTextDidChange_(self, note):
        if self.pill is not None:
            self.pill._layout_edit(keep_text=True)

    def windowDidResignKey_(self, note):
        if self.pill is not None:
            self.pill._edit_lost_key()


# ---------------------------------------------------------------------------------- builders
def _make_panel(rect):
    p = _NoFocusPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        rect, NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
        NSBackingStoreBuffered, False)
    p.setLevel_(PILL_LEVEL)
    p.setOpaque_(False)
    p.setBackgroundColor_(NSColor.clearColor())
    p.setHasShadow_(True)
    p.setIgnoresMouseEvents_(True)
    p.setHidesOnDeactivate_(False)
    p.setFloatingPanel_(True)
    p.setBecomesKeyOnlyIfNeeded_(True)
    p.setReleasedWhenClosed_(False)
    p.setCollectionBehavior_(NSWindowCollectionBehaviorCanJoinAllSpaces
                             | NSWindowCollectionBehaviorFullScreenAuxiliary
                             | NSWindowCollectionBehaviorStationary)
    return p


def _label(size, weight=0.0, color=None, lines=1, align=NSTextAlignmentCenter):
    f = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 10, 10))
    f.setBezeled_(False)
    f.setDrawsBackground_(False)
    f.setEditable_(False)
    f.setSelectable_(False)
    f.setFont_(NSFont.systemFontOfSize_weight_(size, weight))
    f.setTextColor_(color or NSColor.labelColor())
    f.setAlignment_(align)
    f.setLineBreakMode_(NSLineBreakByWordWrapping if lines != 1 else NSLineBreakByTruncatingTail)  # 0 = unlimited
    f.setMaximumNumberOfLines_(lines)
    return f


def _click_view(on_click=None, bg=None, bg_hover=None, radius=8.0):
    v = _ClickView.alloc().initWithFrame_(NSMakeRect(0, 0, 10, 10))
    v.on_click, v.bg, v.bg_hover, v.radius = on_click, bg, bg_hover, radius
    return v


class Pill:
    def __init__(self):
        self.app = NSApplication.sharedApplication()
        from lippy import dock
        dock.apply()   # Regular (Dock icon) unless show_in_dock is off; see lippy/dock.py
        self.state = AppState.IDLE
        self._text = ""
        self._raw = ""
        self._gen = 0
        self._t = 0.0
        self._watching = False
        self._status_override = ""
        # interaction
        self._on_pick: Optional[Callable[[int], None]] = None
        self._on_edit_submit: Optional[Callable[[str], None]] = None
        self._on_cancel: Optional[Callable[[], None]] = None
        self._options: list[str] = []
        self._interactive = False
        self._editing = False        # True from entering edit mode until its handler has run
        self._edit_active = False    # True while the text field is up
        self._edit_started = 0.0
        self._edit_gen = 0
        self._prev_app = None
        self._target_rect = None
        # big pill visibility / animation
        self._big_visible = False      # ordered in (or fading out); False once fully hidden
        self._fading = False
        # hands-free LISTENING (click to stop)
        self._handsfree = False
        self._on_stop: Optional[Callable[[], None]] = None
        # mini resting pill
        self._mini_status = "ready"
        self._mini_progress: Optional[float] = None   # 0..1 while the model downloads, else None
        self._mini_hovered = False
        self._mini_shown = False
        self._on_mini_click: Optional[Callable[[], None]] = None
        self._get_history: Optional[Callable[[], list]] = None
        self._on_history_pick: Optional[Callable[[str], None]] = None
        self._menu_open = False
        # --- error messages / no-face state (lippy/messages.py) ---
        self._err = None             # (title, detail, action_label, on_action) for the ERROR view
        self._err_next = None        # set by show_message, consumed by the next _apply
        self._face_lost = False      # LISTENING but no face seen for a moment: amber icon + hint
        self._listen_note = ""       # long dictation: "still listening · 0:42" under the icon

        self._act_sent = 0.0         # last time a lip level was sent to the main thread
        self._local_rect = NSMakeRect((PANEL_W - PILL_WIDTH) / 2, BOTTOM_MARGIN, PILL_WIDTH, 80)
        self._shape_rect = self._local_rect

        # Big pill: a fixed-size transparent panel. The pill is the blur masked by a rounded-rect
        # path that Core Animation springs between shapes, with a shadow that follows the path.
        self.panel = _make_panel(NSMakeRect(0, 0, PANEL_W, 400))
        self.panel.setHasShadow_(False)          # the window shadow wouldn't follow the shape
        root = _PillRootView.alloc().initWithFrame_(NSMakeRect(0, 0, PANEL_W, 400))
        root.setWantsLayer_(True)
        self.panel.setContentView_(root)
        self.root = root
        sv = NSView.alloc().initWithFrame_(root.bounds())
        sv.setWantsLayer_(True)
        sv.setAutoresizingMask_(18)              # width + height sizable
        # a plain sublayer: AppKit resets shadow properties on a view's own backing layer
        sl = CALayer.layer()
        sl.setAnchorPoint_((0.0, 0.0))
        sv.layer().addSublayer_(sl)
        sl.setShadowColor_(NSColor.blackColor().CGColor())
        sl.setShadowOpacity_(0.28)
        sl.setShadowRadius_(12.0)
        sl.setShadowOffset_((0.0, -4.0))
        self.shadow_layer = sl
        self.shadow_mask = CAShapeLayer.layer()  # the shadow only outside the pill (even-odd)
        self.shadow_mask.setFillRule_("even-odd")
        sl.setMask_(self.shadow_mask)
        root.addSubview_(sv)
        self.shadow_view = sv
        fx = NSVisualEffectView.alloc().initWithFrame_(root.bounds())
        fx.setMaterial_(HUD_MATERIAL)
        fx.setBlendingMode_(0)
        fx.setState_(1)
        fx.setWantsLayer_(True)
        fx.setAutoresizingMask_(18)
        self.mask = CAShapeLayer.layer()
        fx.layer().setMask_(self.mask)
        root.addSubview_(fx)
        self.fx = fx
        self.content = NSView.alloc().initWithFrame_(self._local_rect)   # the pill's own coords
        self.content.setWantsLayer_(True)
        fx.addSubview_(self.content)
        self.ghost = _PillGhostView.alloc().initWithFrame_(self._local_rect)
        self.ghost.setWantsLayer_(True)
        self.ghost.setAlphaValue_(0.0)
        fx.addSubview_(self.ghost)
        # edge glow above the blur (listening / processing / done); see pill_anim.Glow
        enabled, style = _glow_settings()
        self.glow = Glow(root.bounds(), style)
        self.glow.enabled = enabled
        root.addSubview_(self.glow.view)
        self._sync_masks()
        self._shape_to(self._local_rect, False)

        self.delegate = _PillDelegate.alloc().init()
        self.delegate.pill = self
        self.panel.setDelegate_(self.delegate)

        self.status = _label(13, 0.3, NSColor.secondaryLabelColor())
        self.main = _label(20, 0.0, NSColor.labelColor(), MAX_LINES)
        self.rawl = _label(12, 0.0, NSColor.tertiaryLabelColor(), 2)
        self.hint = _label(11, 0.0, NSColor.tertiaryLabelColor())
        # PREVIEW: click the main text to edit it (transparent click target over the label)
        self.main_click = _click_view(
            lambda alt: self._begin_edit(self._text),
            bg=None, bg_hover=lambda: NSColor.labelColor().colorWithAlphaComponent_(0.06), radius=8)
        self.main_scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(0, 0, 10, 10))
        self.main_scroll.setDrawsBackground_(False)
        self.main_scroll.setBorderType_(0)            # NSNoBorder
        self.main_scroll.setHasVerticalScroller_(False)
        self.main_scroll.setAutohidesScrollers_(True)
        self.main_scroll.contentView().setDrawsBackground_(False)
        self.main_scroll.setDocumentView_(self.main)
        self.main_click.addSubview_(self.main_scroll)
        self.main_click.scroll_target = self.main_scroll
        # CONFIRM option rows
        self.rows = []
        for i in range(MAX_OPTIONS):
            row = _click_view(lambda alt, i=i: self._option_clicked(i, alt), radius=9)
            lab = _label(15, 0.0, NSColor.labelColor(), OPTION_MAX_LINES, NSTextAlignmentLeft)
            pen = _click_view(lambda alt, i=i: self._edit_option(i), bg=None,
                              bg_hover=lambda: NSColor.labelColor().colorWithAlphaComponent_(0.10), radius=6)
            pen_l = _label(13, 0.0, NSColor.secondaryLabelColor())
            pen_l.setStringValue_("✎")
            pen_l.setToolTip_("Edit this text")
            pen.addSubview_(pen_l)
            row.addSubview_(lab)
            row.addSubview_(pen)
            row.setHidden_(True)
            self.rows.append((row, lab, pen, pen_l))
        # close (✕): discard
        self.close = _click_view(lambda alt: self._close_clicked(), bg=None,
                                 bg_hover=lambda: NSColor.labelColor().colorWithAlphaComponent_(0.10),
                                 radius=CLOSE_SIZE / 2)
        self.close_l = _label(11, 0.4, NSColor.tertiaryLabelColor())
        self.close_l.setStringValue_("✕")
        self.close.addSubview_(self.close_l)
        self.close.setHidden_(True)
        # edit field
        self.field = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 10, 10))
        self.field.setEditable_(True)
        self.field.setSelectable_(True)
        self.field.setBezeled_(False)
        self.field.setBordered_(False)
        self.field.setDrawsBackground_(True)
        self._field_colors()
        self.field.setTextColor_(NSColor.labelColor())
        self.field.setFont_(NSFont.systemFontOfSize_(18))
        self.field.setUsesSingleLineMode_(False)
        self.field.cell().setWraps_(True)
        self.field.cell().setScrollable_(False)
        self.field.setLineBreakMode_(NSLineBreakByWordWrapping)
        self.field.setDelegate_(self.delegate)
        self.field.setWantsLayer_(True)
        self.field.layer().setCornerRadius_(8)
        self.field.setFocusRingType_(1)          # NSFocusRingTypeNone: the rounded field is enough
        self.field.setHidden_(True)

        # listening / processing / done indicator (pure Core Animation, see pill_anim.Indicator)
        self.ind = Indicator(ICON_BOX)
        self.ind.set_glow_style(self.glow.style)   # metallic: a monochrome listening glyph
        self.indicator = self.ind.view
        self._activity = 0.0          # 0..1 lip movement, fed by the app while reading lips
        c = self.content
        for v in (self.indicator, self.status, self.main_click, self.rawl, self.hint, self.field):
            c.addSubview_(v)
        for row, *_ in self.rows:
            c.addSubview_(row)
        c.addSubview_(self.close)

        # hands-free LISTENING: one click target over the whole pill (added last = on top)
        self.stop_click = _click_view(lambda alt: self._stop_clicked(), bg=None,
                                      bg_hover=lambda: NSColor.labelColor().colorWithAlphaComponent_(0.05),
                                      radius=CORNER_RADIUS)
        self.stop_click.setHidden_(True)
        c.addSubview_(self.stop_click)

        # --- error messages: one action button ("Add key", "Open Settings", ...) ---
        self.err_btn = _click_view(lambda alt: self._err_clicked(),
                                   bg=lambda: NSColor.controlAccentColor().colorWithAlphaComponent_(0.85),
                                   bg_hover=NSColor.controlAccentColor(), radius=ERROR_BTN_H / 2)
        self.err_btn_l = _label(13, 0.4, NSColor.whiteColor())
        self.err_btn.addSubview_(self.err_btn_l)
        self.err_btn.setHidden_(True)
        c.addSubview_(self.err_btn)

        self._build_mini()
        self._menu_target = _MenuTarget.alloc().init()
        self._menu_target.pill = self
        self.root.pill = self        # live light / dark re-tinting (set last: everything exists)

    # ---------------- public API (thread-safe) ----------------
    def set_state(self, state: AppState, text: str = "", raw: str = "") -> None:
        AppHelper.callAfter(self._apply, state, text, raw)

    def set_watching(self, on: bool) -> None:
        """Legacy: camera watching on / off -> mini pill 'ready' / 'paused'."""
        self.set_mini_status("ready" if on else "paused")

    def set_mini_handlers(self, on_click, get_history, on_history_pick) -> None:
        """on_click(): mini pill clicked. get_history() -> list[dict] newest first ({text, status,
        app, t}). on_history_pick(text): a history entry was chosen. All run on the main thread."""
        AppHelper.callAfter(self._set_mini_handlers, on_click, get_history, on_history_pick)

    def set_mini_status(self, status: str) -> None:
        """'ready' | 'paused' | 'loading' | 'error': the look of the mini resting pill."""
        AppHelper.callAfter(self._set_mini_status, str(status or "ready"))

    def set_mini_progress(self, fraction: Optional[float], label: str = "") -> None:
        """First-launch model download: a progress bar in the mini pill (0..1) and `label` as its
        hover text. None removes the bar and restores the normal hover text."""
        f = None if fraction is None else max(0.0, min(1.0, float(fraction)))
        AppHelper.callAfter(self._set_mini_progress, f, str(label or ""))

    def set_activity(self, level: float) -> None:
        """0..1 how much the lips are moving right now; a soft halo behind the listening icon
        brightens with it. Safe from any thread: stores the level and, at most ACTIVITY_HZ times
        a second, asks the main thread to set one layer property (an implicit animation)."""
        try:
            self._activity = max(0.0, min(1.0, float(level)))
        except Exception:  # noqa: BLE001
            return
        now = time.monotonic()
        if now - self._act_sent >= 1.0 / ACTIVITY_HZ:
            self._act_sent = now
            AppHelper.callAfter(self._push_activity)

    def _push_activity(self):
        if self.state == AppState.LISTENING and self._big_visible and not self._fading:
            self.ind.set_level(self._activity)
            self.glow.set_level(self._activity)

    def set_glow_enabled(self, on: bool) -> None:
        """Edge glow on / off (setting 'pill_glow'). Thread-safe."""
        AppHelper.callAfter(self._set_glow, enabled=bool(on))

    def set_glow_style(self, style: str) -> None:
        """'auto' | 'chromatic' | 'metallic' | 'soft' (setting 'pill_glow_style'; 'auto' is
        chromatic in light mode, metallic in dark, re-resolved live). Thread-safe."""
        AppHelper.callAfter(self._set_glow, style=str(style or ""))

    def _set_glow(self, enabled=None, style=None):
        if enabled is not None:
            self.glow.set_enabled(enabled)
        if style is not None:
            self.glow.set_style(style)
            self.ind.set_glow_style(self.glow.style)
        if self._big_visible and not self._fading:
            self.glow.set_mode(self._glow_mode(), _reduce_motion())

    def _glow_mode(self):
        """The edge glow's mode: the ring stays on (flowing, following the morph) through the
        bigger shapes, waiting on a preview / "Did you mean...?" / edit / error, and turns green
        on "Pasted" (see pill_anim.Glow)."""
        if self._editing or self.state in (AppState.PREVIEW, AppState.CONFIRM, AppState.ERROR):
            return "waiting"
        return indicator_mode(self.state, self._face_lost)

    def _refresh_appearance(self):
        """Re-resolve colours we set by hand (system colours differ in light / dark, and Lippy's
        'appearance' setting can flip NSApp.appearance at any time). The views also do this from
        viewDidChangeEffectiveAppearance; calling it on show covers panels that were hidden."""
        self.ind.refresh_colors()
        self.glow.refresh_colors()
        self._mini_colors()
        self._field_colors()
        for v in (self.main_click, self.close, self.err_btn, self.stop_click):
            v.setNeedsDisplay_(True)
        for row, lab, pen, pen_l in self.rows:
            row.setNeedsDisplay_(True)
            pen.setNeedsDisplay_(True)

    def _field_colors(self):
        appearance = self.root.effectiveAppearance() if getattr(self, "root", None) else None
        out = []
        make = lambda: out.append(NSColor.textBackgroundColor().colorWithAlphaComponent_(0.55))  # noqa: E731
        if appearance is not None:
            appearance.performAsCurrentDrawingAppearance_(make)
        else:
            make()
        self.field.setBackgroundColor_(out[0])

    # --- error messages / no-face state (lippy/messages.py) ---
    def show_message(self, title: str, detail: str = "", action_label: Optional[str] = None,
                     on_action: Optional[Callable[[], None]] = None) -> None:
        """ERROR view with a friendly title, a detail line and (optionally) one button; a click on
        the button calls on_action() on the main thread. The app decides how long it stays up."""
        AppHelper.callAfter(self._show_message, str(title or ""), str(detail or ""),
                            action_label or None, on_action)

    def set_face_lost(self, on: bool) -> None:
        """While reading lips: True = no face in view (amber icon + "can't see your mouth")."""
        AppHelper.callAfter(self._set_face_lost, bool(on))

    def set_listen_note(self, note: str) -> None:
        """While LISTENING: a short line under the icon (long dictations: 'still listening · 0:42',
        'stops in 8 s'); "" removes it. Thread-safe."""
        AppHelper.callAfter(self._set_listen_note, str(note or ""))

    def set_handsfree(self, on: bool, on_stop=None) -> None:
        """While on and LISTENING: 'Listening… · click to stop'; a click on the pill calls
        on_stop() on the main thread (no activation)."""
        AppHelper.callAfter(self._set_handsfree, bool(on), on_stop)

    def set_handlers(self, on_pick, on_edit_submit, on_cancel) -> None:
        """on_pick(index), on_edit_submit(text), on_cancel(): called on the main thread, after focus
        is back in the user's app."""
        AppHelper.callAfter(self._set_handlers, on_pick, on_edit_submit, on_cancel)

    def show_choices(self, options: list[str], raw: str = "") -> None:
        """CONFIRM view: 'Did you mean…?' with up to 3 clickable options (0 = best)."""
        opts = [str(o) for o in (options or []) if str(o).strip()][:MAX_OPTIONS]
        AppHelper.callAfter(self._show_choices, opts, raw or "")

    def is_editing(self) -> bool:
        """True from entering edit mode until the submit / cancel handler has been called."""
        return self._editing

    def call_soon(self, fn: Callable[[], None]) -> None:
        AppHelper.callAfter(fn)

    def run(self) -> None:
        AppHelper.runEventLoop(installInterrupt=True)

    # ---------------- main-thread internals ----------------
    def _set_handlers(self, on_pick, on_edit_submit, on_cancel):
        self._on_pick, self._on_edit_submit, self._on_cancel = on_pick, on_edit_submit, on_cancel

    def _call(self, fn, *args):
        if fn is None:
            return
        try:
            fn(*args)
        except Exception:  # noqa: BLE001 - never let a handler kill the run loop
            _log("handler failed:\n" + traceback.format_exc())

    def _set_interactive(self, on):
        """Interactive = the pill has something to click. The panel still only takes the mouse
        while the pointer is over the pill (see _update_passthrough); elsewhere clicks reach the
        windows behind it."""
        self._interactive = bool(on)
        if self._interactive:
            self._watch_pointer(True)
        else:
            self._watch_pointer(False)
        self._update_passthrough()

    def _shape_screen_rect(self):
        r = getattr(self, "_shape_rect", None)
        if r is None:
            return None
        o = self.panel.frame().origin
        return NSOffsetRect(r, o.x, o.y)

    def _update_passthrough(self, point=None):
        """Take the mouse only while interactive AND the pointer is over the pill's shape."""
        take = False
        if self._interactive:
            try:
                pt = point if point is not None else NSEvent.mouseLocation()
                take = pointer_over_pill((pt.x, pt.y) if hasattr(pt, "x") else pt,
                                         self._shape_screen_rect())
            except Exception:  # noqa: BLE001
                take = False
        if bool(self.panel.ignoresMouseEvents()) == take:
            self.panel.setIgnoresMouseEvents_(not take)

    def _watch_pointer(self, on):
        """Mouse-move monitors while the pill is interactive: global (pointer over other apps,
        panel ignoring the mouse) and local (pointer over our panel). Removed when not needed."""
        mons = getattr(self, "_pointer_monitors", None)
        if on and mons is None:
            mask = NS_MOUSE_MOVED_MASK | NS_LEFT_DRAGGED_MASK

            def local(event):
                self._update_passthrough()
                return event
            try:
                self.panel.setAcceptsMouseMovedEvents_(True)
                g = NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
                    mask, lambda e: self._update_passthrough())
                lo = NSEvent.addLocalMonitorForEventsMatchingMask_handler_(mask, local)
                self._pointer_monitors = [m for m in (g, lo) if m is not None]
            except Exception:  # noqa: BLE001 (tests may stand in for NSEvent)
                self._pointer_monitors = []
        elif not on and mons is not None:
            for m in mons:
                try:
                    NSEvent.removeMonitor_(m)
                except Exception:  # noqa: BLE001
                    pass
            self._pointer_monitors = None

    def _wants_mouse(self, state):
        if state == AppState.ERROR and self._err and self._err[3] is not None:
            return True           # the error's action button
        return state == AppState.PREVIEW or (state == AppState.LISTENING and self._handsfree)

    # --- error messages / no-face state ---
    def _show_message(self, title, detail, action_label, on_action):
        self._err_next = (title, detail, action_label if on_action else None,
                          on_action if action_label else None)
        self._apply(AppState.ERROR, detail, "")

    def _err_clicked(self):
        if self.state != AppState.ERROR or not self._err or self._err[3] is None:
            return
        fn = self._err[3]
        self._err = None
        self._set_interactive(False)
        self.err_btn.setHidden_(True)
        self._fade_out_now()
        AppHelper.callAfter(self._call, fn)

    def _fade_out_now(self):
        self._gen += 1
        self.state = AppState.IDLE
        self._fade_out()

    def _set_face_lost(self, on):
        if on == self._face_lost:
            return
        self._face_lost = on
        if self.state == AppState.LISTENING and self._big_visible and not self._fading:
            self._layout()

    def _set_listen_note(self, note):
        if note == self._listen_note:
            return
        self._listen_note = note
        if self.state == AppState.LISTENING and self._big_visible and not self._fading:
            self._layout()

    def _set_handsfree(self, on, on_stop):
        self._handsfree = bool(on)
        self._on_stop = on_stop if on else None
        if self._editing or self.state != AppState.LISTENING:
            return
        self._set_interactive(self._wants_mouse(self.state))
        if self._big_visible and not self._fading:
            self._layout()

    def _stop_clicked(self):
        if not (self._handsfree and self.state == AppState.LISTENING and self._interactive):
            return
        self._set_interactive(False)          # one click = one stop; next LISTENING re-arms
        self.stop_click.setHidden_(True)
        AppHelper.callAfter(self._call, self._on_stop)

    # ---------------- big pill shape / show / hide (morph from / to the mini pill) ----------------
    def _sync_masks(self):
        """Masks match the (fixed) panel size; called when the panel is placed or grows."""
        b = self.root.bounds()
        self._outer = (0.0, 0.0, b.size.width, b.size.height)
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        try:
            self.mask.setFrame_(self.fx.bounds())
            if getattr(self, "glow", None) is not None:
                self.glow.sync_bounds()
            self.shadow_layer.setFrame_(self.shadow_view.bounds())
            self.shadow_mask.setFrame_(self.shadow_view.bounds())
        finally:
            CATransaction.commit()

    @staticmethod
    def _radius(rect):
        return min(CORNER_RADIUS, rect.size.height / 2, rect.size.width / 2)

    def _shape_to(self, rect, animate=True):
        """Spring the pill's shape (blur mask, shadow and its cut-out) to `rect` in panel coords,
        from wherever it is on screen now. The window itself never changes size here."""
        x, y, w, h = rect.origin.x, rect.origin.y, rect.size.width, rect.size.height
        r = self._radius(rect)
        path = anim.rounded_rect_path(x, y, w, h, r)
        cut = anim.rounded_rect_path(x, y, w, h, r, outer=self._outer)
        mk = (lambda f, t: anim.spring("path", f, t)) if animate else None
        mks = (lambda f, t: anim.spring("shadowPath", f, t)) if animate else None
        anim.set_animated(self.mask, "path", path, mk)
        anim.set_animated(self.shadow_layer, "shadowPath", path, mks)
        anim.set_animated(self.shadow_mask, "path", cut, mk)
        if getattr(self, "glow", None) is not None:
            sheen = anim.rounded_rect_path(x + 1.25, y + 1.25, w - 2.5, h - 2.5, max(0.0, r - 1.25))
            self.glow.set_shape(path, (x + w / 2, y + h / 2),
                                anim.MORPH_SPRING if animate else None, sheen_path=sheen)
        self._shape_rect = rect
        if getattr(self, "_interactive", False):
            self._update_passthrough()      # the shape moved under a still pointer

    def _panel_h(self, total=0.0):
        return BOTTOM_MARGIN + max(self._max_text_h() + PANEL_EXTRA_H, total) + SHADOW_M

    def _place_panel(self, total):
        """While hidden: put the fixed-size panel at the bottom centre of the current screen."""
        vf = self._screen().visibleFrame()
        rect = NSMakeRect(round(vf.origin.x + (vf.size.width - PANEL_W) / 2), vf.origin.y,
                          PANEL_W, self._panel_h(total))
        f = self.panel.frame()
        if (f.origin.x, f.origin.y, f.size.width, f.size.height) != \
                (rect.origin.x, rect.origin.y, rect.size.width, rect.size.height):
            self.panel.setFrame_display_(rect, False)
            self._sync_masks()

    def _grow_panel_for(self, total):
        """Visible and a layout needs more height than the panel has (rare: the panel is sized
        for the tallest layout): grow it upward at once. The pill is bottom-anchored, so nothing
        on screen moves."""
        need = BOTTOM_MARGIN + total + SHADOW_M
        f = self.panel.frame()
        if need > f.size.height:
            self.panel.setFrame_display_(NSMakeRect(f.origin.x, f.origin.y, f.size.width, need), True)
            self._sync_masks()

    def _mini_local_rect(self):
        """Where the mini capsule is, in big-panel coords (the big pill grows out of / into it)."""
        cap = self._mini_capsule_rect()
        f = self.panel.frame()
        local = NSOffsetRect(cap, -f.origin.x, -f.origin.y)
        if not (0 <= local.origin.x and local.origin.x + local.size.width <= f.size.width
                and 0 <= local.origin.y and local.origin.y + local.size.height <= f.size.height):
            # the mini pill is on another screen: grow from the same spot on this one
            local = NSMakeRect((f.size.width - cap.size.width) / 2, MINI_BOTTOM,
                               cap.size.width, cap.size.height)
        return local

    def _ghost_content(self):
        """Crossfade, part 1: snapshot the current content and fade the snapshot out on top."""
        c = self.content
        b = c.bounds()
        if b.size.width < 1 or b.size.height < 1:
            return
        try:
            rep = c.bitmapImageRepForCachingDisplayInRect_(b)
            if rep is None:
                return
            c.cacheDisplayInRect_toBitmapImageRep_(b, rep)
            img = NSImage.alloc().initWithSize_(b.size)
            img.addRepresentation_(rep)
        except Exception:  # noqa: BLE001
            return
        self.ghost.setFrame_(c.frame())
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        self.ghost.layer().setContents_(img)
        CATransaction.commit()
        anim.fade_view(self.ghost, 0.0, GHOST_FADE_S, frm=1.0)

    def _fade_in_content(self, delay=0.0):
        """Crossfade, part 2: the new content fades in."""
        anim.fade_view(self.content, 1.0, CONTENT_FADE_S, delay=delay, frm=0.0)

    def _show_big(self):
        """Call after a layout: bring the big pill in (morphing out of the mini pill if hidden)."""
        target = self._local_rect
        from_hidden = not self._big_visible
        was_fading, self._fading = self._fading, False
        self._big_visible = True
        rm = _reduce_motion()
        if from_hidden:
            self._refresh_appearance()
            start = self._mini_local_rect()
            self._hide_mini()
            if rm:
                self._shape_to(target, False)
                anim.fade_view(self.root, 1.0, anim.QUICK_FADE_S, frm=0.0)
                anim.fade_view(self.content, 1.0, 0.0)
            else:
                self._shape_to(start, False)
                self._shape_to(target, True)
                anim.fade_view(self.root, 1.0, 0.12, frm=0.0)
                self._fade_in_content(delay=0.06)
            self.panel.orderFrontRegardless()
        elif was_fading:
            # coming back mid-hide: the shape already springs back (_set_frame); undo the fades
            self._hide_mini()
            self.panel.orderFrontRegardless()
            anim.fade_view(self.root, 1.0, anim.QUICK_FADE_S)
            anim.fade_view(self.content, 1.0, CONTENT_FADE_S)
        else:
            self.panel.orderFrontRegardless()

    def _crossfading(self, new_state):
        return self._big_visible and not self._fading and new_state != self.state

    def _apply(self, state, text, raw):
        if self._editing:
            if state not in (AppState.SENT, AppState.ERROR, AppState.IDLE):
                return
            self._abort_edit()
        if state == AppState.CONFIRM:
            self._show_choices([text] if text else [], raw)
            return
        self._gen += 1
        gen = self._gen
        crossfade = state != AppState.IDLE and self._crossfading(state)
        if crossfade:
            self._ghost_content()
        self._err, self._err_next = (self._err_next if state == AppState.ERROR else None), None
        if state != AppState.LISTENING:
            self._face_lost = False
            self._listen_note = ""
        self.state, self._text, self._raw, self._t = state, text, raw, 0.0
        if state != AppState.THINKING:
            self._status_override = ""
        self._set_interactive(self._wants_mouse(state))
        if state == AppState.IDLE:
            self._fade_out()
            return
        self._layout()
        self._show_big()
        if crossfade:
            self._fade_in_content(delay=0.03)
        if state == AppState.SENT:
            self.call_later(SENT_SHOW_S, lambda: self._hide_if(gen))

    def _show_choices(self, options, raw):
        if self._editing:
            return
        if not options:
            return
        self._gen += 1
        crossfade = self._crossfading(AppState.CONFIRM)
        if crossfade:
            self._ghost_content()
        self.state, self._options, self._raw, self._t = AppState.CONFIRM, list(options), raw, 0.0
        self._text = options[0]
        self._status_override = ""
        self._set_interactive(True)
        self._layout_confirm()
        self._show_big()
        if crossfade:
            self._fade_in_content(delay=0.03)

    def call_later(self, delay, fn):
        NSTimer.scheduledTimerWithTimeInterval_repeats_block_(delay, False, lambda t: fn())

    def _hide_if(self, gen):
        if gen == self._gen:
            self._fade_out()

    def _fade_out(self):
        gen = self._gen
        if not self._big_visible:        # already hidden: just make sure the mini pill is up
            self.panel.orderOut_(None)
            self._update_mini()
            return
        self._fading = True
        anim.fade_view(self.content, 0.0, 0.1)
        if _reduce_motion() or not self.panel.isVisible():
            anim.fade_view(self.root, 0.0, anim.QUICK_FADE_S)
        else:
            # shrink into the (resting) mini capsule, fading out as it lands
            self._shape_to(self._mini_rest_local_rect(), True)
            anim.fade_view(self.root, 0.0, 0.16, delay=FADE_S - 0.16)

        def done():
            if gen == self._gen and self._fading and self.state in (AppState.IDLE, AppState.SENT):
                self.panel.orderOut_(None)
                self._fading = False
                self._big_visible = False
                self.ind.set_mode("off")          # no animations left running while hidden
                self.glow.set_mode("off")
                CATransaction.begin()
                CATransaction.setDisableActions_(True)
                self.ghost.layer().setContents_(None)
                CATransaction.commit()
                self._update_mini()
        self.call_later(FADE_S + 0.05, done)

    def _mini_rest_local_rect(self):
        """The resting (not hovered) mini capsule in big-panel coords: where the pill lands."""
        f = self.panel.frame()      # the panel's bottom is the visible frame's bottom
        return NSMakeRect((f.size.width - MINI_W) / 2, MINI_BOTTOM, MINI_W, MINI_H)

    # ---------------- mini resting pill ----------------
    def _build_mini(self):
        self.mini_label = _label(11, 0.35, NSColor.labelColor())
        self.mini_label.setStringValue_(MINI_LABEL)
        self._mini_label_w = math.ceil(self.mini_label.cell().cellSize().width) + 2
        self._mini_label_h = math.ceil(self.mini_label.cell().cellSize().height)
        W = self._mini_panel_w()
        self.mini = _make_panel(NSMakeRect(0, 0, W, MINI_PANEL_H))
        self.mini.setHasShadow_(False)
        self.mini.setIgnoresMouseEvents_(False)
        mv = _MiniView.alloc().initWithFrame_(NSMakeRect(0, 0, W, MINI_PANEL_H))
        mv.setWantsLayer_(True)
        mv.pill = self
        self.mini_view = mv
        root = mv.layer()

        def lay(parent, anchor=(0.0, 0.0)):
            layer = CALayer.layer()
            layer.setAnchorPoint_(anchor)
            parent.addSublayer_(layer)
            return layer
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        # near-invisible fill on the hit margin so hover / clicks register around the capsule
        # (fully transparent pixels let clicks through to the app below)
        self.m_hit = lay(root, (0.5, 0.0))
        self.m_hit.setBackgroundColor_(NSColor.colorWithCalibratedWhite_alpha_(0.0, 0.01).CGColor())
        self.m_vis = lay(root)            # show / hide fade
        self.m_vis.setFrame_(((0, 0), (W, MINI_PANEL_H)))
        self.m_box = lay(self.m_vis)      # status opacity (paused / loading pulse)
        self.m_box.setFrame_(((0, 0), (W, MINI_PANEL_H)))
        self.m_cap = lay(self.m_box, (0.5, 0.0))
        self.m_cap.setBorderWidth_(1.0)
        self.m_bars = lay(self.m_box, (0.5, 0.5))   # sleeping waveform: a few tiny bars
        heights = (1.5, 2.5, 3.5, 2.5, 1.5)
        bw, gap = 2.0, 2.5
        total = len(heights) * bw + (len(heights) - 1) * gap
        self.m_bars.setBounds_(((0, 0), (total, 4)))
        self._m_bar_layers = []
        x = 0.0
        for h in heights:
            bar = lay(self.m_bars)
            bar.setFrame_(((x, 2 - h / 2), (bw, h)))
            bar.setCornerRadius_(1.0)
            self._m_bar_layers.append(bar)
            x += bw + gap
        self.m_track = lay(self.m_box)    # model download progress
        self.m_track.setCornerRadius_(1.0)
        self.m_fill = lay(self.m_box)
        self.m_fill.setCornerRadius_(1.0)
        CATransaction.commit()
        self.mini_label.setWantsLayer_(True)
        self.mini_label.setAlphaValue_(0.0)
        mv.addSubview_(self.mini_label)
        self.mini.setContentView_(mv)
        self._place_mini_label()
        self._mini_colors()
        self._mini_layout(False)
        self._mini_apply_status()
        self._update_mini()

    def _mini_panel_w(self):
        return max(MINI_PANEL_MIN_W, self._mini_label_w + 26 + 2 * MINI_PAD + 40)

    def _mini_cap_local(self, hovered=None):
        """The capsule in mini-panel coords (bottom edge fixed, centred)."""
        hovered = self._mini_hovered if hovered is None else hovered
        W = self.mini_view.bounds().size.width
        if hovered:
            w, h = self._mini_label_w + 26, MINI_HOVER_H
        else:
            w, h = MINI_W, MINI_H
        return NSMakeRect((W - w) / 2, MINI_PAD, w, h)

    def _mini_hit_local(self):
        return NSInsetRect(self._mini_cap_local(), -MINI_PAD, -MINI_PAD)

    def _mini_hit_screen_rect(self):
        o = self.mini.frame().origin
        return NSOffsetRect(self._mini_hit_local(), o.x, o.y)

    def _mini_layout(self, animate):
        """Capsule, hit area, bars, progress and label for the current hover state."""
        sp = anim.HOVER_SPRING if animate else None
        cap = self._mini_cap_local()
        hit = self._mini_hit_local()
        rect = lambda r: (r.origin.x, r.origin.y, r.size.width, r.size.height)  # noqa: E731
        anim.move_layer(self.m_cap, rect(cap), sp, radius=cap.size.height / 2)
        anim.move_layer(self.m_hit, rect(hit), sp, radius=hit.size.height / 2)
        rest = self._mini_cap_local(False)
        CATransaction.begin()
        CATransaction.setAnimationDuration_(0.12 if animate else 0.0)
        if not animate:
            CATransaction.setDisableActions_(True)
        try:
            self.m_bars.setPosition_((rest.origin.x + rest.size.width / 2,
                                      rest.origin.y + rest.size.height / 2))
            show_bars = not self._mini_hovered and self._mini_progress is None
            self.m_bars.setOpacity_(1.0 if show_bars else 0.0)
        finally:
            CATransaction.commit()
        self._mini_progress_layers(sp)
        self._place_mini_label()
        on = self._mini_hovered
        if animate:
            anim.fade_view(self.mini_label, 1.0 if on else 0.0, 0.16 if on else 0.08,
                           delay=0.05 if on else 0.0)
        else:
            anim.fade_view(self.mini_label, 1.0 if on else 0.0, 0.0)
        self.mini_view.updateTrackingAreas()

    def _mini_progress_layers(self, sp=None):
        show = self._mini_progress is not None
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        self.m_track.setHidden_(not show)
        self.m_fill.setHidden_(not show)
        CATransaction.commit()
        if not show:
            return
        cap = self._mini_cap_local()
        r = cap.size.height / 2
        if self._mini_hovered:   # a thin track under the label
            track = (cap.origin.x + r, cap.origin.y + 2.5, cap.size.width - 2 * r, 2.0)
        else:
            track = (cap.origin.x + 7.0, cap.origin.y + (cap.size.height - 3.0) / 2,
                     cap.size.width - 14.0, 3.0)
        done = (track[0], track[1], max(3.0, track[2] * self._mini_progress), track[3])
        anim.move_layer(self.m_track, track, sp)
        if sp is None:           # progress updates: let the fill glide (implicit animation)
            CATransaction.begin()
            CATransaction.setAnimationDuration_(0.25)
            self.m_fill.setPosition_((done[0], done[1]))
            self.m_fill.setBounds_(((0, 0), (done[2], done[3])))
            CATransaction.commit()
        else:
            anim.move_layer(self.m_fill, done, sp)

    def _mini_colors(self):
        """System colours resolved for the mini pill's appearance (re-run on light / dark change)."""
        v = getattr(self, "mini_view", None)
        if v is None:
            return
        err = self._mini_status == "error"

        def colours():   # built inside the appearance (see pill_anim.cg_list)
            # dark capsule in dark mode, light one in light mode; red when something needs attention
            return [
                NSColor.systemRedColor().colorWithAlphaComponent_(0.80) if err
                else NSColor.windowBackgroundColor().colorWithAlphaComponent_(0.88),
                NSColor.systemRedColor() if err else NSColor.labelColor().colorWithAlphaComponent_(0.28),
                NSColor.whiteColor().colorWithAlphaComponent_(0.85) if err
                else NSColor.labelColor().colorWithAlphaComponent_(0.55),
                NSColor.labelColor().colorWithAlphaComponent_(0.18),
                NSColor.controlAccentColor(),
            ]
        fill, border, bars, track, done = anim.cg_list(colours, v)
        CATransaction.begin()
        CATransaction.setAnimationDuration_(0.2)
        try:
            self.m_cap.setBackgroundColor_(fill)
            self.m_cap.setBorderColor_(border)
            for bar in self._m_bar_layers:
                bar.setBackgroundColor_(bars)
            self.m_track.setBackgroundColor_(track)
            self.m_fill.setBackgroundColor_(done)
        finally:
            CATransaction.commit()

    def _mini_apply_status(self):
        """Dim when paused; a slow Core Animation pulse while loading (no timer)."""
        CATransaction.begin()
        CATransaction.setAnimationDuration_(0.25)
        self.m_box.setOpacity_(self._mini_alpha())
        CATransaction.commit()
        if self._mini_status == "loading":
            if self.m_box.animationForKey_("pulse") is None:
                a = anim.basic("opacity", 0.9, 0.35, 0.9, timing="easeInEaseOut")
                a.setAutoreverses_(True)
                a.setRepeatCount_(anim.INF)
                self.m_box.addAnimation_forKey_(a, "pulse")
        else:
            self.m_box.removeAnimationForKey_("pulse")

    def _screen(self):
        scr = getattr(self, "_cur_screen", None)
        if scr is None or scr not in (NSScreen.screens() or []):
            scr = self._cur_screen = target_screen()
        return scr

    def _watch_screens(self):
        """Follow display changes and the frontmost app (multi-monitor)."""
        if getattr(self, "_screen_obs", None) is not None:
            return
        from Foundation import NSNotificationCenter
        obs = _ScreenObserver.alloc().init()
        obs.pill = self
        NSNotificationCenter.defaultCenter().addObserver_selector_name_object_(
            obs, "screensChanged:", "NSApplicationDidChangeScreenParametersNotification", None)
        NSWorkspace.sharedWorkspace().notificationCenter().addObserver_selector_name_object_(
            obs, "appActivated:", "NSWorkspaceDidActivateApplicationNotification", None)
        self._screen_obs = obs

    def _replace_on_screen(self):
        """Pick the screen again; move the mini pill there (a visible big pill stays put until
        it hides, so it doesn't jump while the user reads it)."""
        self._cur_screen = target_screen()
        if self._mini_shown and not self._mini_hovered and not self._menu_open:
            self.mini.setFrame_display_(self._mini_frame(False), True)

    def _mini_frame(self, hovered=False):
        """Mini panel frame: fixed size, bottom centre (the capsule inside grows / shrinks)."""
        vf = self._screen().visibleFrame()
        W = self._mini_panel_w()
        return NSMakeRect(round(vf.origin.x + (vf.size.width - W) / 2),
                          vf.origin.y + MINI_BOTTOM - MINI_PAD, W, MINI_PANEL_H)

    def _mini_capsule_rect(self):
        """Screen rect of the visible capsule (where the big pill morphs from / to)."""
        o = self.mini.frame().origin if self._mini_shown else self._mini_frame().origin
        return NSOffsetRect(self._mini_cap_local(), o.x, o.y)

    def _place_mini_label(self):
        b = self.mini_view.bounds()
        lw, lh = self._mini_label_w, self._mini_label_h
        self.mini_label.setFrame_(NSMakeRect((b.size.width - lw) / 2,
                                             MINI_PAD + (MINI_HOVER_H - lh) / 2, lw, lh))

    def _mini_alpha(self):
        return {"paused": 0.45, "loading": 0.7}.get(self._mini_status, 1.0)

    def _mini_hover(self, on):
        """Enter: grow now. Exit: shrink only if the pointer is really outside the (grown) pill for
        MINI_LEAVE_S. Resizing the panel makes AppKit send spurious exit/enter events; reacting to
        them directly made the pill grow and shrink in a loop under the pointer."""
        on = bool(on)
        self._mini_leave_gen = getattr(self, "_mini_leave_gen", 0) + 1
        if not on and self._mini_hovered:
            gen = self._mini_leave_gen
            self.call_later(MINI_LEAVE_S, lambda: self._mini_maybe_leave(gen))
            return
        self._mini_set_hover(on)

    def _mini_maybe_leave(self, gen):
        if gen != getattr(self, "_mini_leave_gen", 0) or not self._mini_hovered:
            return
        if self._menu_open or NSPointInRect(NSEvent.mouseLocation(),
                                            NSInsetRect(self._mini_hit_screen_rect(), -2, -2)):
            # still over the pill: check again shortly (no exit event will come while it's static)
            self.call_later(MINI_LEAVE_S, lambda: self._mini_maybe_leave(gen))
            return
        self._mini_set_hover(False)

    def _mini_set_hover(self, on):
        if on == self._mini_hovered or self._menu_open:
            return
        self._mini_hovered = on
        self._mini_layout(animate=self._mini_shown and not _reduce_motion())

    def _update_mini(self):
        """Mini pill is up exactly while the big pill is fully hidden and nothing is being edited."""
        if not self._big_visible and not self._editing:
            if not self._mini_shown:
                self._watch_screens()
                self._cur_screen = target_screen()
                self._mini_hovered = False
                self._mini_colors()          # appearance may have changed while hidden
                self.mini.setFrame_display_(self._mini_frame(False), True)
                self._mini_layout(False)
                self.mini.orderFrontRegardless()
                self._mini_shown = True
                # fade in where the big pill just landed
                CATransaction.begin()
                CATransaction.setDisableActions_(True)
                self.m_vis.setOpacity_(1.0)
                self.m_vis.addAnimation_forKey_(anim.basic("opacity", 0.0, 1.0, 0.18), "show")
                CATransaction.commit()
        else:
            self._hide_mini()

    def _hide_mini(self):
        if self._mini_shown:
            self.mini.orderOut_(None)
            self._mini_shown = False

    def _set_mini_status(self, status):
        if status not in ("ready", "paused", "loading", "error"):
            status = "ready"
        self._mini_status = status
        self._mini_colors()
        self._mini_apply_status()

    def _set_mini_progress(self, fraction, label):
        was = self._mini_progress
        self._mini_progress = fraction
        text = progress_label(fraction, label)
        if text != self.mini_label.stringValue():
            self.mini_label.setStringValue_(text)
            self._mini_label_w = math.ceil(self.mini_label.cell().cellSize().width) + 2
            if self._mini_panel_w() > self.mini.frame().size.width:
                self.mini.setFrame_display_(self._mini_frame(False), True)
            self._mini_layout(False)
        elif (was is None) != (fraction is None):
            self._mini_layout(False)
        else:
            self._mini_progress_layers()

    def _set_mini_handlers(self, on_click, get_history, on_history_pick):
        self._on_mini_click, self._get_history = on_click, get_history
        self._on_history_pick = on_history_pick

    def _mini_clicked(self):
        if not self._mini_shown:
            return
        self._call(self._on_mini_click)

    def _history(self):
        if self._get_history is None:
            return []
        try:
            return [e for e in list(self._get_history() or []) if str(e.get("text", "")).strip()]
        except Exception:  # noqa: BLE001
            _log("get_history failed:\n" + traceback.format_exc())
            return []

    def _build_history_menu(self):
        menu = NSMenu.alloc().initWithTitle_("Recent")
        menu.setAutoenablesItems_(False)
        head = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Recent", None, "")
        head.setEnabled_(False)
        menu.addItem_(head)
        hist = self._history()[:HISTORY_MAX]
        if not hist:
            empty = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                "No transcriptions yet", None, "")
            empty.setEnabled_(False)
            menu.addItem_(empty)
            return menu
        font = NSFont.menuFontOfSize_(13)
        small = NSFont.menuFontOfSize_(11)
        for e in hist:
            text = str(e.get("text", "")).strip()
            short = _truncate(text, HISTORY_TEXT_CHARS)
            bits = [b for b in (_ago(e.get("t")), str(e.get("status") or "")) if b]
            suffix = ("  ·  " + "  ·  ".join(bits)) if bits else ""
            item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(short + suffix, "pick:", "")
            item.setTarget_(self._menu_target)
            item.setRepresentedObject_(text)
            item.setEnabled_(True)
            app = str(e.get("app") or "")
            item.setToolTip_(text + (f"\n\n({app})" if app else ""))
            a = NSMutableAttributedString.alloc().initWithString_attributes_(
                short, {NSFontAttributeName: font})
            if suffix:
                a.appendAttributedString_(NSAttributedString.alloc().initWithString_attributes_(
                    suffix, {NSFontAttributeName: small,
                             NSForegroundColorAttributeName: NSColor.secondaryLabelColor()}))
            item.setAttributedTitle_(a)
            menu.addItem_(item)
        return menu

    def _show_history_menu(self):
        """Pop the 'Recent' menu above the mini pill. Menus track in-process, so this works
        without activating Lippy; if the system activated us anyway, hand focus back after."""
        if not self._mini_shown or self._menu_open:
            return
        menu = self._build_history_menu()
        prev = _frontmost_app()
        self._menu_open = True
        try:
            b = self.mini_view.bounds()
            sz = menu.size()
            loc = (b.size.width / 2 - sz.width / 2, b.size.height + 4 + sz.height)
            menu.popUpMenuPositioningItem_atLocation_inView_(None, loc, self.mini_view)
        except Exception:  # noqa: BLE001
            _log("history menu failed:\n" + traceback.format_exc())
        finally:
            self._menu_open = False
        try:
            if self.app.isActive() and not self._editing:
                _reactivate(prev)
        except Exception:  # noqa: BLE001
            pass
        # the pointer may have left while the menu tracked (no mouseExited was delivered)
        try:
            if not NSPointInRect(NSEvent.mouseLocation(), self._mini_hit_screen_rect()):
                self._mini_hover(False)
        except Exception:  # noqa: BLE001
            pass

    def _history_pick(self, text):
        if text:
            self._call(self._on_history_pick, text)

    # ---------------- clicks ----------------
    def _option_clicked(self, i, alt=False):
        if not self._interactive or self._editing or self.state != AppState.CONFIRM:
            return
        if i >= len(self._options):
            return
        # Any click opens that option for editing, prefilled: Enter pastes it as-is or fixed.
        # (A one-step paste of the first option is still Right Option tap / nod.)
        self._edit_option(i)

    def _edit_option(self, i):
        if self.state == AppState.CONFIRM and i < len(self._options):
            self._begin_edit(self._options[i])

    def _close_clicked(self):
        if not self._interactive or self._editing:
            return
        self._set_interactive(False)
        AppHelper.callAfter(self._call, self._on_cancel)

    # ---------------- edit mode ----------------
    def _begin_edit(self, text):
        if self._editing or not self._interactive:
            return
        if self.state not in (AppState.PREVIEW, AppState.CONFIRM):
            return
        self._prev_app = _frontmost_app()
        self._editing = self._edit_active = True
        self._edit_gen += 1
        self._edit_started = time.monotonic()
        self._gen += 1
        self.panel.allow_key = True
        self._set_interactive(True)
        self._ghost_content()
        self.field.setStringValue_(text or "")
        self._layout_edit()
        self._fade_in_content(delay=0.03)
        self.panel.setAlphaValue_(1.0)
        # A non-activating panel can be key while the user's app stays active: typing works and
        # no other Lippy window (Home, Settings) comes forward. Activating Lippy is a fallback.
        self.panel.makeKeyAndOrderFront_(None)
        if not self.panel.isKeyWindow():
            _activate_self()
            self.panel.makeKeyAndOrderFront_(None)
        self.panel.makeFirstResponder_(self.field)
        ed = self.field.currentEditor()
        if ed is not None:
            ed.setSelectedRange_((len(self.field.stringValue()), 0))  # cursor at end

    def _leave_edit_ui(self):
        """Drop key status / focus; keep `_editing` (caller decides when it ends)."""
        self._edit_active = False
        self.panel.allow_key = False
        try:
            self.panel.makeFirstResponder_(None)
        except Exception:  # noqa: BLE001
            pass
        self.field.setHidden_(True)
        self._set_interactive(False)
        if self.panel.isKeyWindow():
            # canBecomeKeyWindow is now False, so re-ordering it front drops key status.
            self.panel.orderOut_(None)
            self.panel.orderFrontRegardless()

    def _finish_edit(self, submit: bool, reactivate: bool = True):
        if not self._edit_active:
            return
        text = str(self.field.stringValue() or "")
        if submit and not text.strip():
            submit = False
        self._leave_edit_ui()
        prev, self._prev_app = self._prev_app, None
        if submit:
            # "Pasting…" (with the processing arc) until the app reports SENT / ERROR.
            self._gen += 1
            self._ghost_content()
            self.state, self._text, self._raw = AppState.THINKING, text, ""
            self._status_override = "Pasting…"
            self._layout()
            self._fade_in_content(delay=0.03)
        else:
            self._gen += 1
            self.state = AppState.IDLE
            self._fade_out()
        if reactivate:
            _reactivate(prev)
        gen = self._edit_gen

        def fire():
            if gen != self._edit_gen or not self._editing:
                return  # aborted by set_state(SENT/ERROR/IDLE) meanwhile
            self._editing = False
            self._update_mini()
            if submit:
                self._call(self._on_edit_submit, text)
            else:
                self._call(self._on_cancel)
        self.call_later(REFOCUS_DELAY_S, fire)

    def _abort_edit(self):
        """set_state(SENT/ERROR/IDLE) while editing: end editing, no handler."""
        self._edit_gen += 1
        if self._edit_active:
            self._leave_edit_ui()
            prev, self._prev_app = self._prev_app, None
            _reactivate(prev)
        self._editing = False

    def _edit_lost_key(self):
        # User clicked into another app while editing: treat as cancel; they already moved focus.
        if self._edit_active and time.monotonic() - self._edit_started > EDIT_RESIGN_GRACE_S:
            self._finish_edit(False, reactivate=False)

    # ---------------- layout ----------------
    def _status_text(self):
        s = self.state
        if self._status_override and s == AppState.THINKING:
            return self._status_override
        if s == AppState.LISTENING:
            return LISTEN_HANDSFREE if self._handsfree else "Reading your lips…"
        if s == AppState.THINKING:
            return "Thinking…"
        if s == AppState.SENT:
            return SENT_TEXT
        if s == AppState.ERROR:
            return (self._err[0] if self._err and self._err[0] else "Something went wrong")
        return ""

    def _max_text_h(self) -> float:
        """Tallest the transcript area may get before it scrolls."""
        try:
            return max(120.0, self._screen().visibleFrame().size.height * MAX_TEXT_FRACTION)
        except Exception:  # noqa: BLE001
            return 360.0

    def _text_height(self, label, text, width):
        label.setStringValue_(text)
        h = label.cell().cellSizeForBounds_(NSMakeRect(0, 0, width, 10000)).height
        return math.ceil(h)

    def _set_frame(self, total, width=PILL_WIDTH):
        """Lay the pill out at (width, total), bottom centre. Hidden: place the panel (it is about
        to morph in). Visible: the content moves at once and the shape springs to it."""
        if not self._big_visible:   # appearing: go where the user is working now
            self._cur_screen = target_screen()
            self._place_panel(total)
        else:
            self._grow_panel_for(total)
        local = NSMakeRect((self.panel.frame().size.width - width) / 2, BOTTOM_MARGIN, width, total)
        o = self.panel.frame().origin
        self._local_rect = local
        self._target_rect = NSMakeRect(o.x + local.origin.x, o.y + local.origin.y, width, total)
        self.content.setFrame_(local)
        if self._big_visible:
            self._shape_to(local, not _reduce_motion())

    def _hide_interactive_views(self):
        for row, *_ in self.rows:
            row.setHidden_(True)
        self.field.setHidden_(True)
        self.stop_click.setHidden_(True)
        self.err_btn.setHidden_(True)
        self.status.setAlignment_(NSTextAlignmentCenter)

    def _hide_indicator(self):
        self.indicator.setHidden_(True)
        self.ind.set_mode("off")       # the edge glow is separate: see _glow_mode

    def _place_close(self, total, show):
        self.close.setHidden_(not show)
        if show:
            self.close.setFrame_(NSMakeRect(PILL_WIDTH - CLOSE_SIZE - 8, total - CLOSE_SIZE - 8,
                                            CLOSE_SIZE, CLOSE_SIZE))
            self.close_l.setFrame_(NSMakeRect(0, 1, CLOSE_SIZE, CLOSE_SIZE - 3))
            self.close.updateTrackingAreas()

    def _ind_origin_in_fx(self):
        """Where the indicator is on screen (fx coords), to glide it to its new spot."""
        if not self._big_visible or self._fading or self.indicator.isHidden():
            return None
        f, c = self.indicator.frame(), self.content.frame()
        return (c.origin.x + f.origin.x + f.size.width / 2, c.origin.y + f.origin.y + f.size.height / 2)

    def _glide_indicator(self, old):
        if old is None or self.indicator.isHidden() or _reduce_motion():
            return
        f, c = self.indicator.frame(), self.content.frame()
        dx = old[0] - (c.origin.x + f.origin.x + f.size.width / 2)
        dy = old[1] - (c.origin.y + f.origin.y + f.size.height / 2)
        if abs(dx) < 0.5 and abs(dy) < 0.5:
            return
        layer = self.indicator.layer()
        to = layer.position()
        layer.addAnimation_forKey_(anim.spring(
            "position", NSValue.valueWithPoint_((to.x + dx, to.y + dy)), NSValue.valueWithPoint_(to)),
            "glide")

    def _place_indicator(self, x, y, size):
        self.indicator.setFrame_(NSMakeRect(x, y, size, size))
        self.ind.layout()
        self.indicator.setHidden_(False)

    def _status_width(self):
        return math.ceil(self.status.cell().cellSize().width) + 2

    def _layout(self):
        old_ind = self._ind_origin_in_fx()
        self._hide_interactive_views()
        s = self.state
        mode = indicator_mode(s, self._face_lost)
        if s == AppState.LISTENING:
            self._layout_listening()
        elif s == AppState.SENT:
            self._layout_sent()
        else:
            self._layout_text()
        if mode == "off":
            self._hide_indicator()
        else:
            self.ind.set_mode(mode, reduce_motion=_reduce_motion())
            self._glide_indicator(old_ind)
        self.glow.set_mode(self._glow_mode(), _reduce_motion())

    def _layout_listening(self):
        """Compact pill: the breathing lips icon (amber + hint when the face is lost; a 'click to
        stop' hint hands-free). The icon replaces the old 'Listening…' text."""
        for v in (self.status, self.main_click, self.rawl):
            v.setHidden_(True)
        self._place_close(0, False)
        if self._face_lost:
            hint, color, pill_w = FACE_LOST_HINT, NSColor.systemOrangeColor(), FACE_LOST_PILL_W
        elif self._handsfree:
            hint, color, pill_w = eye_stop_hint(), NSColor.tertiaryLabelColor(), LISTEN_HINT_PILL_W
        else:
            hint, color, pill_w = None, None, LISTEN_PILL_W
        if self._listen_note and not self._face_lost:
            hint = f"{self._listen_note}  ·  {hint}" if hint else self._listen_note
            color = NSColor.tertiaryLabelColor()
            self.hint.setStringValue_(hint)
            need = math.ceil(self.hint.cell().cellSize().width) + 24
            pill_w = max(pill_w, LISTEN_HINT_PILL_W, need)
        hh = 15
        total = LISTEN_H + (hh + 3 if hint else 0)
        self._set_frame(total, pill_w)
        icon_y = total - LISTEN_H + (LISTEN_H - ICON_BOX) / 2
        self._place_indicator((pill_w - ICON_BOX) / 2, icon_y, ICON_BOX)
        self.hint.setHidden_(not hint)
        if hint:
            self.hint.setStringValue_(hint)
            self.hint.setTextColor_(color)
            self.hint.setFrame_(NSMakeRect(8, 9, pill_w - 16, hh))
        stop = self._handsfree and self._interactive
        self.stop_click.setHidden_(not stop)
        if stop:
            self.stop_click.setFrame_(NSMakeRect(0, 0, pill_w, total))
            self.stop_click.updateTrackingAreas()

    def _layout_sent(self):
        """Compact 'done' pill: a check mark that pops in, then the pill settles into the mini."""
        for v in (self.main_click, self.rawl, self.hint):
            v.setHidden_(True)
        self._place_close(0, False)
        self.status.setTextColor_(NSColor.secondaryLabelColor())
        self.status.setStringValue_(self._status_text())
        tw = self._status_width()
        row_w = ICON_INLINE + ICON_GAP + tw
        pill_w = max(LISTEN_PILL_W, row_w + 2 * PAD)
        total = LISTEN_H
        self._set_frame(total, pill_w)
        x0 = (pill_w - row_w) / 2
        self._place_indicator(x0, (total - ICON_INLINE) / 2, ICON_INLINE)
        self.status.setAlignment_(NSTextAlignmentLeft)
        self.status.setFrame_(NSMakeRect(x0 + ICON_INLINE + ICON_GAP, (total - 18) / 2 + 1, tw, 18))
        self.status.setHidden_(False)

    def _layout_text(self):
        """THINKING (processing arc + status, then the streaming text), PREVIEW and ERROR."""
        s = self.state
        main_t, raw_t = self._text, self._raw
        show_status = s in (AppState.THINKING, AppState.ERROR)
        inline_icon = s == AppState.THINKING
        # main text colour / content per state
        if s == AppState.ERROR and self._err:
            # friendly message: title in the status line, the detail in normal text
            self.main.setTextColor_(NSColor.labelColor())
            self.status.setTextColor_(NSColor.systemOrangeColor())
        elif s == AppState.ERROR:
            self.main.setTextColor_(NSColor.systemRedColor())
            self.status.setTextColor_(NSColor.systemRedColor())
        else:
            self.main.setTextColor_(NSColor.labelColor() if s == AppState.PREVIEW or self._status_override
                                    else NSColor.secondaryLabelColor())
            self.status.setTextColor_(NSColor.secondaryLabelColor())
        show_main = bool(main_t)
        show_raw = s == AppState.PREVIEW and bool(raw_t)
        show_hint = s == AppState.PREVIEW
        err_action = self._err[2] if s == AppState.ERROR and self._err else None
        self.main.setFont_(NSFont.systemFontOfSize_weight_(20 if s == AppState.PREVIEW else 15, 0.0))
        self.main.setAlignment_(NSTextAlignmentCenter)
        self.main.setMaximumNumberOfLines_(MAX_LINES)

        self._render_status()
        row_w = (ICON_INLINE + ICON_GAP + self._status_width()) if inline_icon else 0
        # compact while there is only a status line (Thinking… before any text streams in)
        pill_w = PILL_WIDTH
        if inline_icon and not show_main:
            pill_w = min(PILL_WIDTH, max(LISTEN_HINT_PILL_W, row_w + 2 * PAD + 8))
        w = pill_w - 2 * PAD
        sh = 18 if show_status else 0
        full_h, overflow = 0, False
        if show_main:
            full_h = self._text_height(self.main, main_t, w)
            overflow = full_h > self._max_text_h()
            if overflow:   # leave room for the scroller and re-measure at the narrower width
                full_h = self._text_height(self.main, main_t, w - 16)
        mh = min(full_h, self._max_text_h()) if show_main else 0
        rh = self._text_height(self.rawl, raw_t, w) if show_raw else 0
        hh = 15 if show_hint else 0
        if show_raw:
            self.rawl.setStringValue_(raw_t)
        if show_hint:
            self.hint.setStringValue_(preview_hint())
            self.hint.setTextColor_(NSColor.tertiaryLabelColor())
        bh = ERROR_BTN_H + 6 if err_action else 0
        gaps = sum(4 for x in (sh, mh, rh, hh) if x)
        total = 2 * PAD - 4 + sh + mh + rh + hh + gaps + bh
        total = max(total, LISTEN_H)
        self._set_frame(total, pill_w)

        cy = total - PAD + 2  # top cursor
        if not show_main and not show_raw and not show_hint and not bh:
            cy = total - (total - sh) / 2     # a lone status line sits in the middle
        for view, h, show in ((self.status, sh, show_status),
                              (self.main_click, mh, show_main),
                              (self.rawl, rh, show_raw), (self.hint, hh, show_hint)):
            view.setHidden_(not show)
            if show:
                cy -= h
                if view is self.main_click:
                    # click target slightly larger than the text, label fills it
                    view.setFrame_(NSMakeRect(PAD - 6, cy - 2, w + 12, h + 4))
                    self.main_scroll.setFrame_(NSMakeRect(6, 2, w, h))
                    self.main_scroll.setHasVerticalScroller_(overflow)
                    self.main.setFrame_(NSMakeRect(0, 0, w - 16 if overflow else w, full_h))
                    view.updateTrackingAreas()
                elif view is self.status and inline_icon:
                    x0 = (pill_w - row_w) / 2
                    self._place_indicator(x0, cy + (h - ICON_INLINE) / 2, ICON_INLINE)
                    self.status.setAlignment_(NSTextAlignmentLeft)
                    view.setFrame_(NSMakeRect(x0 + ICON_INLINE + ICON_GAP, cy, row_w - ICON_INLINE - ICON_GAP, h))
                else:
                    view.setFrame_(NSMakeRect(PAD, cy, w, h))
                cy -= 4
        if show_main:
            self.main.setStringValue_(main_t)
            # Preview: start at the top to read. Streaming (thinking): follow the newest words.
            top_y = max(0.0, full_h - mh) if s == AppState.PREVIEW else 0.0
            self.main_scroll.contentView().scrollToPoint_((0, top_y))
            self.main_scroll.reflectScrolledClipView_(self.main_scroll.contentView())
        if err_action:   # --- error action button, centred under the detail ---
            self.err_btn_l.setStringValue_(err_action)
            bw = math.ceil(self.err_btn_l.cell().cellSize().width) + 2 * ERROR_BTN_PAD_X
            self.err_btn.setFrame_(NSMakeRect((pill_w - bw) / 2, PAD - 6, bw, ERROR_BTN_H))
            self.err_btn_l.setFrame_(NSMakeRect(0, (ERROR_BTN_H - 17) / 2, bw, 17))
            self.err_btn.hovering = self.err_btn.pressed = False
            self.err_btn.setHidden_(False)
            self.err_btn.setNeedsDisplay_(True)
            self.err_btn.updateTrackingAreas()
        self._place_close(total, s == AppState.PREVIEW)

    def _render_status(self):
        """Status line; hands-free LISTENING gets a red recording dot in front."""
        text = self._status_text()
        if not (self.state == AppState.LISTENING and self._handsfree):
            self.status.setStringValue_(text)
            return
        ps = NSMutableParagraphStyle.alloc().init()
        ps.setAlignment_(NSTextAlignmentCenter)
        font = NSFont.systemFontOfSize_weight_(13, 0.3)
        a = NSMutableAttributedString.alloc().initWithString_attributes_(
            "●  ", {NSForegroundColorAttributeName: NSColor.systemRedColor(),
                    NSFontAttributeName: NSFont.systemFontOfSize_(10),
                    NSParagraphStyleAttributeName: ps})
        a.appendAttributedString_(NSAttributedString.alloc().initWithString_attributes_(
            text, {NSForegroundColorAttributeName: NSColor.secondaryLabelColor(),
                   NSFontAttributeName: font, NSParagraphStyleAttributeName: ps}))
        self.status.setAttributedStringValue_(a)

    def _layout_confirm(self):
        self._hide_interactive_views()
        self._hide_indicator()
        self.main_click.setHidden_(True)
        w = PILL_WIDTH - 2 * PAD
        lab_w = w - 2 * ROW_PAD_X - EDIT_BTN_W
        self.status.setTextColor_(NSColor.secondaryLabelColor())
        self.status.setStringValue_(CONFIRM_HEADER)
        heights = []
        for i, opt in enumerate(self._options):
            row, lab, pen, pen_l = self.rows[i]
            primary = i == 0
            lab.setFont_(NSFont.systemFontOfSize_weight_(17 if primary else 15, 0.2 if primary else 0.0))
            lab.setTextColor_(NSColor.labelColor() if primary else NSColor.secondaryLabelColor())
            if primary:
                row.bg = lambda: NSColor.controlAccentColor().colorWithAlphaComponent_(0.20)
                row.bg_hover = lambda: NSColor.controlAccentColor().colorWithAlphaComponent_(0.32)
            else:
                row.bg = lambda: NSColor.labelColor().colorWithAlphaComponent_(0.05)
                row.bg_hover = lambda: NSColor.labelColor().colorWithAlphaComponent_(0.12)
            lh = min(self._text_height(lab, opt, lab_w), OPTION_MAX_LINES * 22, self._max_text_h() / 2)
            heights.append(lh + 2 * ROW_PAD_Y)
        show_raw = bool(self._raw)
        rh = self._text_height(self.rawl, self._raw, w) if show_raw else 0
        sh, hh = 18, 15
        rows_h = sum(heights) + ROW_GAP * (len(heights) - 1)
        parts = [sh, rows_h, rh, hh]
        total = 2 * PAD - 4 + sum(parts) + sum(6 for x in parts if x)
        self._set_frame(total)

        cy = total - PAD + 2
        cy -= sh
        self.status.setHidden_(False)
        self.status.setFrame_(NSMakeRect(PAD, cy, w, sh))
        cy -= 6
        for i, opt in enumerate(self._options):
            row, lab, pen, pen_l = self.rows[i]
            h = heights[i]
            cy -= h
            row.setFrame_(NSMakeRect(PAD, cy, w, h))
            lab.setStringValue_(opt)
            lab.setFrame_(NSMakeRect(ROW_PAD_X, ROW_PAD_Y, lab_w, h - 2 * ROW_PAD_Y))
            pen.setFrame_(NSMakeRect(w - EDIT_BTN_W - 4, (h - 24) / 2, EDIT_BTN_W, 24))
            pen_l.setFrame_(NSMakeRect(0, 2, EDIT_BTN_W, 18))
            row.hovering = row.pressed = False
            row.setHidden_(False)
            row.setNeedsDisplay_(True)
            row.updateTrackingAreas()
            pen.updateTrackingAreas()
            cy -= ROW_GAP
        cy += ROW_GAP - 6
        self.rawl.setHidden_(not show_raw)
        if show_raw:
            cy -= rh
            self.rawl.setStringValue_(self._raw)
            self.rawl.setFrame_(NSMakeRect(PAD, cy, w, rh))
            cy -= 6
        cy -= hh
        self.hint.setHidden_(False)
        self.hint.setStringValue_(confirm_hint())
        self.hint.setFrame_(NSMakeRect(PAD, cy, w, hh))
        self._place_close(total, True)
        self.glow.set_mode(self._glow_mode(), _reduce_motion())

    def _layout_edit(self, keep_text=False):
        if not self._edit_active:
            return
        # Hide the option rows only. Never hide the text field here: this runs on every keystroke,
        # and hiding the field that has keyboard focus ends editing after one character.
        for row, *_ in self.rows:
            row.setHidden_(True)
        self.stop_click.setHidden_(True)
        self.main_click.setHidden_(True)
        self.rawl.setHidden_(True)
        self._hide_indicator()
        self.status.setAlignment_(NSTextAlignmentCenter)
        w = PILL_WIDTH - 2 * PAD
        self.status.setTextColor_(NSColor.secondaryLabelColor())
        self.status.setStringValue_(EDIT_HEADER)
        cell_h = self.field.cell().cellSizeForBounds_(NSMakeRect(0, 0, w - 8, 10000)).height
        fh = max(30, min(math.ceil(cell_h) + 8, self._max_text_h()))
        sh, hh = 18, 15
        total = 2 * PAD - 4 + sh + fh + hh + 3 * 6
        self._set_frame(total)
        cy = total - PAD + 2 - sh
        self.status.setHidden_(False)
        self.status.setFrame_(NSMakeRect(PAD, cy, w, sh))
        cy -= 6 + fh
        self.field.setFrame_(NSMakeRect(PAD, cy, w, fh))
        self.field.setHidden_(False)
        cy -= 6 + hh
        self.hint.setHidden_(False)
        self.hint.setStringValue_(EDIT_HINT)
        self.hint.setFrame_(NSMakeRect(PAD, cy, w, hh))
        self._place_close(total, False)
        self.glow.set_mode(self._glow_mode(), _reduce_motion())
        if keep_text and self.field.currentEditor() is None:
            # Focus slipped (e.g. a relayout): put the cursor back at the end of the text.
            self.panel.makeFirstResponder_(self.field)
            ed = self.field.currentEditor()
            if ed is not None:
                ed.setSelectedRange_((len(self.field.stringValue()), 0))
