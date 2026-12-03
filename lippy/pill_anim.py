"""Core Animation helpers for the pill, and its status indicator.

Everything that moves is a Core Animation animation added once: springs for shape changes,
short fades for content, and repeating (repeatCount = inf) animations for the indicator. Those run
in the render server, so they stay smooth while Python's main thread is busy with camera frames,
MediaPipe or model calls. Nothing here redraws from Python per frame, and no NSTimer is involved.

Indicator modes (see indicator_mode):
  listening   mouthing in progress: a calm lips glyph that breathes slowly; lip movement only
              brightens a soft halo behind it, set at most ~10 times a second
  no_face     the same glyph, amber: we can't see the face
  processing  after release (reading lips / Claude thinking): a small rotating arc
  done        pasted: a green check mark that pops in on a spring
  off         nothing (and no animations left running)
"""
from __future__ import annotations

import math
from typing import Optional

import objc
from AppKit import (
    NSAccessibilityImageRole, NSAppearance, NSBezierPath, NSColor, NSImage,
    NSImageSymbolConfiguration, NSMakeRect, NSScreen, NSValue, NSView,
)
from Quartz import (
    CAAnimationGroup, CABasicAnimation, CACurrentMediaTime, CALayer, CAMediaTimingFunction,
    CAShapeLayer, CASpringAnimation, CATransaction, CGPathAddArc, CGPathAddCurveToPoint,
    CGPathAddLineToPoint, CGPathAddRect, CGPathCloseSubpath, CGPathCreateMutable,
    CGPathMoveToPoint, CGRectMake,
)

from lippy.appearance import (  # noqa: F401  (pure helpers, no AppKit; re-exported for the pill)
    DEFAULT_GLOW_STYLE, DRAWN_GLOW_STYLES, GLOW_STYLE_VALUES as GLOW_STYLES,
    normalize_glow_style, resolve_glow_style,
)

INF = float("inf")

# Springs (mass 1): (stiffness, damping). Damping ratio = damping / (2 * sqrt(stiffness)).
MORPH_SPRING = (280.0, 26.0)   # grow / shrink / morph: ratio ~0.78, ~2 % overshoot, settles ~0.45 s
HOVER_SPRING = (420.0, 34.0)   # mini pill hover: ratio ~0.83, quick and soft
POP_SPRING = (520.0, 17.0)     # check mark pop: ratio ~0.37, a visible bounce
MAX_SPRING_S = 0.9             # cap on CASpringAnimation.settlingDuration

QUICK_FADE_S = 0.15            # Reduce Motion: fades instead of springs
BREATHE_S = 1.4                # one full breath (in + out) of the listening glyph
BREATHE_SCALE = 0.92
BREATHE_OPACITY = 0.72
SPIN_S = 0.9                   # one turn of the processing arc
LEVEL_ANIM_S = 0.15            # implicit animation for lip-level halo updates

MODES = ("off", "listening", "no_face", "processing", "done")
A11Y_LABELS = {
    "off": "",
    "listening": "Listening: reading your lips",
    "no_face": "Can't see your face",
    "processing": "Working on what you said",
    "done": "Pasted",
}
LISTEN_SYMBOLS = ("mouth.fill", "mouth", "waveform")
DONE_SYMBOLS = ("checkmark.circle.fill", "checkmark")


def indicator_mode(state, face_lost: bool = False) -> str:
    """Which indicator an app state shows (pure: no AppKit needed)."""
    v = getattr(state, "value", state)
    if v == "listening":
        return "no_face" if face_lost else "listening"
    if v == "thinking":
        return "processing"
    if v == "sent":
        return "done"
    return "off"


# Metallic: the listening glyph and its halo are monochrome, no indigo. (r, g, b) sRGB.
METAL_GLYPH = {"dark": (0.93, 0.945, 0.965), "light": (0.25, 0.26, 0.285)}


def metal_glyph_color():
    """Dynamic NSColor for the metallic listening glyph: near-white (a faint cool silver) in dark
    mode, dark graphite in light mode. Resolve per appearance with cg()."""
    def pick(appearance):
        try:
            best = appearance.bestMatchFromAppearancesWithNames_(
                ["NSAppearanceNameAqua", "NSAppearanceNameDarkAqua"])
        except Exception:  # noqa: BLE001
            best = None
        rgb = METAL_GLYPH["dark" if best == "NSAppearanceNameDarkAqua" else "light"]
        return NSColor.colorWithSRGBRed_green_blue_alpha_(rgb[0], rgb[1], rgb[2], 1.0)
    try:
        return NSColor.colorWithName_dynamicProvider_("LippyMetalGlyph", pick)
    except Exception:  # noqa: BLE001  (pre-10.15: a plain label colour is close enough)
        return NSColor.labelColor()


def mode_tint(mode: str, style: Optional[str] = None):
    """System colour for a mode (dynamic: resolve per appearance with cg()). `style` is the drawn
    glow style: with "metallic" the listening glyph is monochrome instead of indigo. The
    functional colours (amber no face, green done) never change."""
    if mode == "no_face":
        return NSColor.systemOrangeColor()
    if mode == "done":
        return NSColor.systemGreenColor()
    if mode == "processing":
        return NSColor.secondaryLabelColor()
    if style == "metallic":
        return metal_glyph_color()
    return NSColor.systemIndigoColor()


# ----------------------------------------------------------------------------- small helpers
def cg_list(factory, view=None):
    """CGColors for the NSColors factory() returns, resolved in `view`'s appearance.

    The NSColors are BUILT inside the appearance block on purpose: colorWithAlphaComponent_ on a
    dynamic system colour freezes it to the appearance current at that moment, so a colour made
    outside would never follow a light / dark (or Lippy 'appearance' setting) switch."""
    try:
        appearance = view.effectiveAppearance() if view is not None else None
        if appearance is None:
            appearance = NSAppearance.currentDrawingAppearance()
        out = []
        appearance.performAsCurrentDrawingAppearance_(
            lambda: out.extend(c.CGColor() for c in factory()))
        if out:
            return out
    except Exception:  # noqa: BLE001
        pass
    return [c.CGColor() for c in factory()]


def cg(color, view=None):
    """CGColor for a (possibly dynamic) NSColor in `view`'s appearance. Pass a zero-argument
    callable (e.g. lambda: NSColor.labelColor().colorWithAlphaComponent_(0.3)) when the colour
    is derived from a dynamic one, so it is built inside the appearance (see cg_list)."""
    return cg_list(lambda: [color() if callable(color) else color], view)[0]


def rounded_rect_path(x: float, y: float, w: float, h: float, r: float, outer=None):
    """Rounded-rect CGPath with a fixed element structure (whatever the radius), so Core Animation
    can interpolate between any two of them, spring overshoot included. With `outer` (x, y, w, h)
    the path is that rectangle with the rounded rect cut out (use with the even-odd fill rule)."""
    k = 0.5522847498            # cubic Bezier approximation of a quarter circle
    w, h = max(0.01, float(w)), max(0.01, float(h))
    r = max(0.0, min(float(r), w / 2, h / 2))
    c = k * r
    p = CGPathCreateMutable()
    if outer is not None:
        CGPathAddRect(p, None, CGRectMake(*outer))
    CGPathMoveToPoint(p, None, x + r, y)
    CGPathAddLineToPoint(p, None, x + w - r, y)
    CGPathAddCurveToPoint(p, None, x + w - r + c, y, x + w, y + r - c, x + w, y + r)
    CGPathAddLineToPoint(p, None, x + w, y + h - r)
    CGPathAddCurveToPoint(p, None, x + w, y + h - r + c, x + w - r + c, y + h, x + w - r, y + h)
    CGPathAddLineToPoint(p, None, x + r, y + h)
    CGPathAddCurveToPoint(p, None, x + r - c, y + h, x, y + h - r + c, x, y + h - r)
    CGPathAddLineToPoint(p, None, x, y + r)
    CGPathAddCurveToPoint(p, None, x, y + r - c, x + r - c, y, x + r, y)
    CGPathCloseSubpath(p)
    return p


def presentation(layer):
    """What is on screen right now (mid-animation), else the model layer."""
    try:
        pl = layer.presentationLayer()
    except Exception:  # noqa: BLE001
        pl = None
    return pl if pl is not None else layer


def _timing(name: str):
    return CAMediaTimingFunction.functionWithName_(name)


def spring(key: str, frm, to, params=MORPH_SPRING):
    stiffness, damping = params
    a = CASpringAnimation.animationWithKeyPath_(key)
    a.setMass_(1.0)
    a.setStiffness_(stiffness)
    a.setDamping_(damping)
    a.setInitialVelocity_(0.0)
    a.setFromValue_(frm)
    a.setToValue_(to)
    a.setDuration_(min(float(a.settlingDuration()), MAX_SPRING_S))
    return a


def basic(key: str, frm, to, duration: float, delay: float = 0.0, timing: str = "easeOut"):
    a = CABasicAnimation.animationWithKeyPath_(key)
    a.setFromValue_(frm)
    a.setToValue_(to)
    a.setDuration_(duration)
    a.setTimingFunction_(_timing(timing))
    if delay > 0:
        a.setBeginTime_(CACurrentMediaTime() + delay)
        a.setFillMode_("backwards")      # hold the from-value during the delay
    return a


def set_animated(layer, key: str, to, make=None, anim_key: Optional[str] = None):
    """Set the model value of `key` (no implicit animation, so nothing snaps back when an animation
    ends) and, if `make` is given, add make(on_screen_value, to) under `anim_key` (default `key`),
    starting from wherever the layer is on screen right now (so retargeting never jumps)."""
    frm = presentation(layer).valueForKeyPath_(key)
    CATransaction.begin()
    CATransaction.setDisableActions_(True)
    try:
        layer.setValue_forKeyPath_(to, key)
        if make is not None and frm is not None:
            layer.addAnimation_forKey_(make(frm, to), anim_key or key)
        elif make is None:
            layer.removeAnimationForKey_(anim_key or key)
    finally:
        CATransaction.commit()


def move_layer(layer, rect, spring_params=None, radius: Optional[float] = None) -> None:
    """Put a (non view-backing) layer at `rect` (x, y, w, h in its superlayer), springing there if
    spring_params is given. Works with any anchorPoint."""
    x, y, w, h = rect
    ax, ay = layer.anchorPoint()
    mk = (lambda key: (lambda f, t: spring(key, f, t, spring_params))) if spring_params else (lambda key: None)
    set_animated(layer, "bounds", NSValue.valueWithRect_(NSMakeRect(0, 0, w, h)), mk("bounds"))
    set_animated(layer, "position", NSValue.valueWithPoint_((x + ax * w, y + ay * h)), mk("position"))
    if radius is not None:
        set_animated(layer, "cornerRadius", float(radius), mk("cornerRadius"))


def fade_view(view, to: float, duration: float, delay: float = 0.0, frm: Optional[float] = None) -> None:
    """Fade a layer-backed view's opacity on the render server (model alpha set at once)."""
    view.setWantsLayer_(True)
    layer = view.layer()
    start = float(presentation(layer).opacity()) if frm is None else float(frm)
    view.setAlphaValue_(to)
    if layer is None:
        return
    if duration <= 0 or abs(start - to) < 0.001:
        layer.removeAnimationForKey_("fade")
        return
    layer.addAnimation_forKey_(basic("opacity", start, float(to), duration, delay), "fade")


def backing_scale(view=None) -> float:
    try:
        w = view.window() if view is not None else None
        if w is not None:
            return float(w.backingScaleFactor())
        scr = NSScreen.mainScreen()
        return float(scr.backingScaleFactor()) if scr is not None else 2.0
    except Exception:  # noqa: BLE001
        return 2.0


def symbol_image(names, point_size: float, weight: float = 0.3):
    """First available SF Symbol of `names` at `point_size`, or None (pre-SF-Symbols systems)."""
    for name in names:
        try:
            img = NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, None)
        except Exception:  # noqa: BLE001
            img = None
        if img is None:
            continue
        try:
            cfg = NSImageSymbolConfiguration.configurationWithPointSize_weight_(point_size, weight)
            img = img.imageWithSymbolConfiguration_(cfg) or img
        except Exception:  # noqa: BLE001
            pass
        return img
    return None


def _fallback_image(kind: str, size: float):
    """Hand-drawn stand-ins when SF Symbols are missing: a dot (listening) or a check (done)."""
    img = NSImage.alloc().initWithSize_((size, size))
    img.lockFocus()
    try:
        NSColor.blackColor().set()
        if kind == "done":
            NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(0, 0, size, size)).fill()
            NSColor.clearColor().set()
            p = NSBezierPath.bezierPath()
            p.setLineWidth_(size * 0.12)
            p.moveToPoint_((size * 0.28, size * 0.52))
            p.lineToPoint_((size * 0.44, size * 0.34))
            p.lineToPoint_((size * 0.73, size * 0.68))
            from AppKit import NSCompositingOperationClear, NSGraphicsContext
            NSGraphicsContext.currentContext().setCompositingOperation_(NSCompositingOperationClear)
            p.stroke()
        else:
            d = size * 0.6
            NSBezierPath.bezierPathWithOvalInRect_(
                NSMakeRect((size - d) / 2, (size - d) / 2, d, d)).fill()
    finally:
        img.unlockFocus()
    return img


# ----------------------------------------------------------------------------- the indicator
class _PillIndicatorView(NSView):
    """Hosts the indicator layers. Never takes clicks; re-tints when light / dark mode changes."""
    ctl = None

    def hitTest_(self, point):
        return None

    def viewDidChangeEffectiveAppearance(self):
        if self.ctl is not None:
            self.ctl.refresh_colors()

    def viewDidMoveToWindow(self):
        if self.ctl is not None:
            self.ctl.refresh_images()


class Indicator:
    """Listening / processing / done indicator: pure Core Animation, driven by set_mode()."""

    def __init__(self, size: float = 26.0):
        v = _PillIndicatorView.alloc().initWithFrame_(NSMakeRect(0, 0, size, size))
        v.setWantsLayer_(True)
        v.ctl = self
        try:
            v.setAccessibilityElement_(True)
            v.setAccessibilityRole_(NSAccessibilityImageRole)
        except Exception:  # noqa: BLE001
            pass
        self.view = v
        self.mode = "off"
        self.glow_style = None       # the pill_glow_style setting; "metallic" drawn = monochrome glyph
        self.level = 0.0
        self._image_key = None
        self._size = None
        root = v.layer()
        # halo: a soft disc behind the glyph; lip movement brightens it (set occasionally)
        self.halo_host = CALayer.layer()
        self.halo = CALayer.layer()
        self.halo_host.addSublayer_(self.halo)
        # glyph: the tint colour, masked by the symbol; glyph_host breathes / pops
        self.glyph_host = CALayer.layer()
        self.glyph = CALayer.layer()
        self.glyph_mask = CALayer.layer()
        self.glyph_mask.setContentsGravity_("resizeAspect")
        self.glyph.setMask_(self.glyph_mask)
        self.glyph_host.addSublayer_(self.glyph)
        # processing: a rotating arc
        self.spinner = CAShapeLayer.layer()
        self.spinner.setFillColor_(None)
        self.spinner.setLineCap_("round")
        self.spinner.setStrokeStart_(0.0)
        self.spinner.setStrokeEnd_(0.72)
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        for layer in (self.halo_host, self.glyph_host, self.spinner):
            layer.setHidden_(True)
            root.addSublayer_(layer)
        self.halo_host.setOpacity_(0.0)
        CATransaction.commit()
        self.layout()
        v.setHidden_(True)

    # ---- geometry / look
    def layout(self) -> None:
        """Size the layers to the view (call after changing the view's frame)."""
        b = self.view.bounds()
        s = float(min(b.size.width, b.size.height))
        if s <= 0 or s == self._size:
            return
        self._size = s
        cx, cy = b.size.width / 2.0, b.size.height / 2.0
        g = round(s * 0.8)
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        try:
            for host in (self.halo_host, self.glyph_host):
                host.setBounds_(((0, 0), (s, s)))
                host.setPosition_((cx, cy))
            hs = s * 0.86              # fits inside the view even at the largest lip-level scale
            self.halo.setBounds_(((0, 0), (hs, hs)))
            self.halo.setPosition_((s / 2, s / 2))
            self.halo.setCornerRadius_(hs / 2)
            self.glyph.setBounds_(((0, 0), (g, g)))
            self.glyph.setPosition_((s / 2, s / 2))
            self.glyph_mask.setFrame_(((0, 0), (g, g)))
            self.spinner.setFrame_(((0, 0), (b.size.width, b.size.height)))
            r = s * 0.34
            arc = CGPathCreateMutable()
            CGPathAddArc(arc, None, cx, cy, r, 0.0, 6.283185307, False)
            self.spinner.setPath_(arc)
            self.spinner.setLineWidth_(max(1.6, s * 0.11))
        finally:
            CATransaction.commit()
        self._image_key = None
        self.refresh_images()

    def refresh_images(self) -> None:
        if self.mode not in ("listening", "no_face", "done"):
            return
        kind = "done" if self.mode == "done" else "listen"
        scale = backing_scale(self.view)
        key = (kind, self._size, scale)
        if key == self._image_key:
            return
        self._image_key = key
        g = float(self.glyph.bounds().size.width) or 20.0
        if kind == "done":
            img = symbol_image(DONE_SYMBOLS, g * 0.85, 0.3) or _fallback_image("done", g)
        else:
            img = symbol_image(LISTEN_SYMBOLS, g * 0.9, 0.3) or _fallback_image("listen", g)
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        try:
            try:
                self.glyph_mask.setContents_(img.layerContentsForContentsScale_(scale))
                self.glyph_mask.setContentsScale_(img.recommendedLayerContentsScale_(scale))
            except Exception:  # noqa: BLE001
                self.glyph_mask.setContents_(img)
        finally:
            CATransaction.commit()

    def drawn_style(self) -> Optional[str]:
        """The glow style drawn in this view's appearance right now (None: no setting given)."""
        if self.glow_style is None:
            return None
        return resolve_glow_style(self.glow_style, is_dark(self.view))

    def set_glow_style(self, style) -> None:
        """Follow the glow style setting (re-tints now; appearance changes re-tint on their own)."""
        self.glow_style = style
        self.refresh_colors()

    def refresh_colors(self, animate: bool = False) -> None:
        tint = mode_tint(self.mode if self.mode != "off" else "listening", self.drawn_style())
        CATransaction.begin()
        if animate:
            CATransaction.setAnimationDuration_(0.3)
        else:
            CATransaction.setDisableActions_(True)
        try:
            self.glyph.setBackgroundColor_(cg(tint, self.view))
            self.halo.setBackgroundColor_(cg(lambda: tint.colorWithAlphaComponent_(0.22), self.view))
            self.spinner.setStrokeColor_(cg(tint, self.view))
        finally:
            CATransaction.commit()

    # ---- state
    def set_mode(self, mode: str, reduce_motion: bool = False) -> None:
        """Switch indicator; animations are (re)added only when the mode really changes."""
        if mode not in MODES:
            mode = "off"
        prev = self.mode
        if mode == prev:
            return
        self.mode = mode
        try:
            self.view.setAccessibilityLabel_(A11Y_LABELS.get(mode, ""))
        except Exception:  # noqa: BLE001
            pass
        listen = ("listening", "no_face")
        if prev in listen and mode in listen:
            self.refresh_colors(animate=True)     # same glyph, the tint glides to amber / back
            return
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        try:
            for layer in (self.glyph_host, self.halo_host, self.spinner):
                layer.removeAllAnimations()
            self.glyph_host.setHidden_(mode not in ("listening", "no_face", "done"))
            self.halo_host.setHidden_(mode not in listen)
            self.spinner.setHidden_(mode != "processing")
            self.halo_host.setOpacity_(0.0)
            self.halo_host.setValue_forKeyPath_(0.8, "transform.scale")
            self.level = 0.0
        finally:
            CATransaction.commit()
        self.view.setHidden_(mode == "off")
        if mode == "off":
            return
        self.refresh_images()
        self.refresh_colors()
        if mode in listen:
            if not reduce_motion:
                self.glyph_host.addAnimation_forKey_(self._breathe(), "breathe")
            fade_view(self.view, 1.0, 0.2, frm=0.0)
        elif mode == "processing":
            # rotation is the indicator itself, so it stays even with Reduce Motion (just slower)
            self.spinner.addAnimation_forKey_(self._spin(SPIN_S * (1.6 if reduce_motion else 1.0)), "spin")
            fade_view(self.view, 1.0, 0.2, frm=0.0)
        elif mode == "done":
            if reduce_motion:
                fade_view(self.view, 1.0, QUICK_FADE_S, frm=0.0)
            else:
                self.view.setAlphaValue_(1.0)
                self.glyph_host.addAnimation_forKey_(spring("transform.scale", 0.35, 1.0, POP_SPRING), "pop")
                self.glyph_host.addAnimation_forKey_(basic("opacity", 0.0, 1.0, 0.12), "pop_fade")

    def set_level(self, level: float) -> None:
        """0..1 lip movement: brightens / grows the halo a little. Call at most ~10 times a second;
        each call is one implicit animation, never a redraw."""
        if self.mode not in ("listening", "no_face"):
            return
        level = max(0.0, min(1.0, float(level)))
        if abs(level - self.level) < 0.04:
            return
        self.level = level
        CATransaction.begin()
        CATransaction.setAnimationDuration_(LEVEL_ANIM_S)
        try:
            self.halo_host.setOpacity_(min(1.0, level * 1.6) * 0.9)
            self.halo_host.setValue_forKeyPath_(0.8 + 0.3 * level, "transform.scale")
        finally:
            CATransaction.commit()

    @staticmethod
    def _breathe():
        scale = basic("transform.scale", 1.0, BREATHE_SCALE, BREATHE_S / 2, timing="easeInEaseOut")
        fade = basic("opacity", 1.0, BREATHE_OPACITY, BREATHE_S / 2, timing="easeInEaseOut")
        g = CAAnimationGroup.animation()
        g.setAnimations_([scale, fade])
        g.setDuration_(BREATHE_S / 2)
        g.setAutoreverses_(True)
        g.setRepeatCount_(INF)
        g.setTimingFunction_(_timing("easeInEaseOut"))
        return g

    @staticmethod
    def _spin(period: float):
        a = CABasicAnimation.animationWithKeyPath_("transform.rotation.z")
        a.setFromValue_(0.0)
        a.setToValue_(-6.283185307)          # clockwise in AppKit's y-up layer space
        a.setDuration_(period)
        a.setRepeatCount_(INF)
        a.setTimingFunction_(_timing("linear"))
        return a



# ----------------------------------------------------------------------------- the edge glow

GLOW_MODES = ("off", "listening", "no_face", "processing", "waiting", "done")
# Every mode but "off" is one continuous ring: switching between them keeps the rotation going
# (only its speed changes), glides the colours and lets the rim spring with the pill's shape, so
# the glow never resets or flashes when the pill grows from listening into thinking / preview /
# "Did you mean...?" / edit / error ("waiting") and tints green as it turns into "Pasted" ("done").
GLOW_FLOW = ("listening", "no_face", "processing", "waiting", "done")
# per drawn style: rest opacity, rim width, halo radius, and how much lip level adds to each
GLOW_LOOK = {
    "soft": dict(base=0.5, line=1.5, radius=5.0, d_base=0.5, d_line=1.5, d_radius=5.0),
    "chromatic": dict(base=0.72, line=1.75, radius=2.0, d_base=0.28, d_line=0.9, d_radius=2.0),
    "metallic": dict(base=0.86, line=1.6, radius=1.2, d_base=0.14, d_line=0.7, d_radius=1.6),
}
GLOW_ROTATE_S = {"soft": 7.0, "chromatic": 7.0, "metallic": 9.0}    # one slow turn while listening
GLOW_PROCESS_S = {"soft": 1.5, "chromatic": 2.2, "metallic": 2.6}   # processing: faster
GLOW_BREATHE_TO = {"soft": 0.6, "chromatic": 0.8, "metallic": 0.88}  # breathing low point
GLOW_SPEED_BOOST = 1.2     # lip level 1 -> rotation up to 1 + this times faster
GLOW_BREATHE_S = 2.6
GLOW_FLASH_S = 0.7         # done straight from hidden: a brief green flash
GLOW_WAIT_SPEED = 0.8      # preview / choices / edit / error: the listening flow, a touch calmer
GLOW_DONE_SPEED = 0.8      # pasted: keeps flowing (green) until the pill fades
GLOW_TINT_S = 0.35         # colour glide between modes (metal -> green on accept, amber, ...)
GLOW_SETTLE_S = 0.3        # breathing / lip level ease back to rest when listening ends

# Metallic: neutral metal, a whisper of cool blue. (r, g, b) in sRGB 0..1, per appearance.
# dark: polished titanium / chrome against dark glass; light: brushed aluminium with a darker
# graphite body so the rim still shows on white glass.
METAL_TONES = {
    "dark": dict(deep=(0.27, 0.28, 0.305), graphite=(0.42, 0.435, 0.46), steel=(0.63, 0.65, 0.69),
                 silver=(0.85, 0.865, 0.89), glint=(0.98, 0.99, 1.0)),
    "light": dict(deep=(0.22, 0.23, 0.255), graphite=(0.33, 0.345, 0.37), steel=(0.50, 0.52, 0.56),
                  silver=(0.74, 0.76, 0.795), glint=(0.97, 0.98, 1.0)),
}
# half a turn of the conic rim (repeated twice, so the two speculars sit opposite each other):
# graphite body, a sharp near-white specular with silver shoulders, a softer secondary reflection
METAL_HALF = (
    (0.000, "graphite"), (0.055, "steel"), (0.095, "silver"), (0.125, "glint"), (0.155, "silver"),
    (0.205, "steel"), (0.290, "deep"), (0.370, "steel"), (0.440, "deep"), (0.500, "graphite"),
)
# the machined bevel just inside the rim: lighter along the top, darker along the bottom
METAL_BEVEL = {
    "dark": dict(top=(1.0, 1.0, 1.0, 0.55), bottom=(0.0, 0.0, 0.0, 0.45)),
    "light": dict(top=(1.0, 1.0, 1.0, 0.95), bottom=(0.16, 0.17, 0.19, 0.30)),
}
METAL_TINT = {"done": 0.62, "no_face": 0.55}   # how much green / amber washes over the metal


def _chrome(h: float, s: float = 0.5, b: float = 0.98):
    return NSColor.colorWithCalibratedHue_saturation_brightness_alpha_(h, s, b, 1.0)


def _srgb(rgb, a: float = 1.0):
    return NSColor.colorWithSRGBRed_green_blue_alpha_(rgb[0], rgb[1], rgb[2], a)


def is_dark(view=None) -> bool:
    """True if `view` (else the current drawing appearance / NSApp) is in dark mode."""
    try:
        from AppKit import NSApplication
        ap = view.effectiveAppearance() if view is not None else None
        if ap is None:
            ap = NSApplication.sharedApplication().effectiveAppearance()
        best = ap.bestMatchFromAppearancesWithNames_(["NSAppearanceNameAqua", "NSAppearanceNameDarkAqua"])
        return best == "NSAppearanceNameDarkAqua"
    except Exception:  # noqa: BLE001
        return False


def metal_stops(dark: bool):
    """[(location, (r, g, b))] for the metallic conic rim; first == last so the loop is seamless,
    two near-white speculars exactly half a turn apart."""
    tones = METAL_TONES["dark" if dark else "light"]
    out = [(loc, tones[name]) for loc, name in METAL_HALF]
    out += [(loc + 0.5, tones[name]) for loc, name in METAL_HALF[1:]]
    return out


def glow_locations(mode: str, style: str = "soft", dark: bool = False):
    """Gradient stop locations for glow_colors (None = evenly spaced)."""
    if style == "metallic":
        return [loc for loc, _ in metal_stops(dark)]
    return None


def glow_colors(mode: str, style: str = "soft", dark: bool = False):
    """NSColors for the conic gradient; first == last so the loop is seamless."""
    if style == "metallic":
        stops = [_srgb(rgb) for _, rgb in metal_stops(dark)]
        if mode in METAL_TINT:        # done / no face: the metal takes a green / amber tint
            tint = NSColor.systemGreenColor() if mode == "done" else NSColor.systemOrangeColor()
            try:
                from AppKit import NSColorSpace
                tint = tint.colorUsingColorSpace_(NSColorSpace.sRGBColorSpace()) or tint
            except Exception:  # noqa: BLE001
                pass
            f = METAL_TINT[mode]
            stops = [(c.blendedColorWithFraction_ofColor_(f, tint) or c) for c in stops]
        return stops
    # amber / green use as many stops as the style's own ring, so the colours glide stop for stop
    n = 8 if style == "chromatic" else 5
    if mode == "no_face":                  # amber, no rainbow
        o, y = NSColor.systemOrangeColor(), NSColor.systemYellowColor()
        return _ring([o, y, o, o.colorWithAlphaComponent_(0.6)], n)
    if mode == "done":
        g = NSColor.systemGreenColor()
        return _ring([g, g.colorWithAlphaComponent_(0.7)], n)
    if style == "chromatic":
        # cyan -> blue -> violet -> magenta -> amber -> cyan, desaturated so it reads as chrome;
        # pale stops between them give the metallic glints
        stops = [_chrome(0.52), _chrome(0.60, 0.55), _chrome(0.0, 0.0, 1.0), _chrome(0.74),
                 _chrome(0.86, 0.45), _chrome(0.0, 0.0, 0.92), _chrome(0.10, 0.5), _chrome(0.52)]
        return stops
    if mode == "processing":               # a faint rim with one bright travelling highlight
        dim = NSColor.systemIndigoColor().colorWithAlphaComponent_(0.18)
        return [dim, NSColor.systemTealColor(), NSColor.systemPurpleColor(), dim, dim]
    b, i, v, t = (NSColor.systemBlueColor(), NSColor.systemIndigoColor(),
                  NSColor.systemPurpleColor(), NSColor.systemTealColor())
    return [b, i, v, t, b]


def _ring(pattern, n: int):
    """`pattern` repeated to n stops, the last equal to the first (a seamless conic loop)."""
    out = [pattern[i % len(pattern)] for i in range(n - 1)]
    return out + [out[0]]


def bevel_colors(dark: bool):
    """NSColors (bottom, clear, clear, top) for the metallic inner bevel."""
    k = METAL_BEVEL["dark" if dark else "light"]
    b, t = k["bottom"], k["top"]
    return [_srgb(b[:3], b[3]), _srgb(b[:3], 0.0), _srgb(t[:3], 0.0), _srgb(t[:3], t[3])]


class _PillGlowView(NSView):
    """Hosts the edge glow above the blur. Never takes clicks; re-tints on appearance change."""
    ctl = None

    def hitTest_(self, point):
        return None

    def viewDidChangeEffectiveAppearance(self):
        if self.ctl is not None:
            self.ctl.refresh_colors()


class Glow:
    """A glow around the pill's edge, native Core Animation (no Metal, no per-frame Python).

    A conic CAGradientLayer seen through a mask: the pill path stroked thinly, with a shadow on
    the mask for a soft halo. Drawn styles: "soft" (calm blue-violet halo, VoiceGlow-like),
    "chromatic" (an iridescent chrome ring with a faint outer blur and an inner highlight) and
    "metallic" (a silver / graphite rim with two opposite speculars that sweep round as a glint,
    plus a machined inner bevel: light along the top, dark along the bottom). The setting may
    also be "auto", resolved per effective appearance (chromatic in light, metallic in dark) and
    re-resolved live when the appearance changes. The mask path springs with the pill. Motion (slow rotation, breathing, faster
    processing) is CA animations added once when the ring appears; later mode changes (thinking,
    waiting on a preview / choice / edit / error, done) keep the same rotation and only change its
    speed and glide the colours, so the ring flows on through every morph and turns green on
    "Pasted". Shown straight into done (no ring before it), it gives a brief green flash. Lip level only sets a few
    layer properties (<= ~10 Hz, implicit animations) and the rotation speed, changed with the
    speed / timeOffset trick so the ring never jumps."""

    def __init__(self, frame, style: str = DEFAULT_GLOW_STYLE):
        from Quartz import CAGradientLayer
        v = _PillGlowView.alloc().initWithFrame_(frame)
        v.setWantsLayer_(True)
        v.setAutoresizingMask_(18)
        v.ctl = self
        self.view = v
        self.mode = "off"
        self.enabled = True
        self.style = normalize_glow_style(style)     # the setting ("auto" included)
        self.drawn = self._resolve()                  # what is drawn: chromatic / metallic / soft
        self.level = 0.0
        self.reduce_motion = False
        root = v.layer()

        def lay(cls=CALayer, anchor=(0.0, 0.0)):
            layer = cls.layer()
            layer.setAnchorPoint_(anchor)
            return layer
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        try:
            self.level_layer = lay()                 # intensity, masked to the rim
            self.breathe = lay()                     # breathing / flash
            self.mover = lay(anchor=(0.5, 0.5))      # follows the pill centre (springs)
            self.spinner = lay(anchor=(0.5, 0.5))    # speed changes here (lip level)
            self.grad = lay(CAGradientLayer, (0.5, 0.5))   # the rotating conic gradient
            self.grad.setType_("conic")
            self.grad.setStartPoint_((0.5, 0.5))
            self.grad.setEndPoint_((0.5, 0.0))
            self.mask = lay(CAShapeLayer)
            self.mask.setFillColor_(None)
            self.mask.setStrokeColor_(NSColor.blackColor().CGColor())
            self.mask.setShadowColor_(NSColor.blackColor().CGColor())
            self.mask.setShadowOpacity_(1.0)
            self.mask.setShadowOffset_((0.0, 0.0))
            self.level_layer.setMask_(self.mask)
            self.spinner.addSublayer_(self.grad)
            self.mover.addSublayer_(self.spinner)
            self.breathe.addSublayer_(self.mover)
            self.level_layer.addSublayer_(self.breathe)
            root.addSublayer_(self.level_layer)
            # chromatic: a thin inner highlight just inside the rim (the metallic sheen)
            self.sheen = lay(CAShapeLayer)
            self.sheen.setFillColor_(None)
            self.sheen.setLineWidth_(1.0)
            root.addSublayer_(self.sheen)
            # metallic: a machined bevel just inside the rim (vertical gradient through a thin
            # stroke): lighter on top, darker at the bottom
            self.bevel = lay(CAGradientLayer)
            self.bevel.setStartPoint_((0.5, 0.0))
            self.bevel.setEndPoint_((0.5, 1.0))
            self.bevel_mask = lay(CAShapeLayer)
            self.bevel_mask.setFillColor_(None)
            self.bevel_mask.setStrokeColor_(NSColor.blackColor().CGColor())
            self.bevel_mask.setLineWidth_(0.75)
            self.bevel.setMask_(self.bevel_mask)
            self.bevel.setHidden_(True)
            root.addSublayer_(self.bevel)
            self._bevel_span = (0.0, 1.0)
            self._apply_level_props(0.0)
        finally:
            CATransaction.commit()
        self.sync_bounds()
        v.setHidden_(True)

    def sync_bounds(self):
        b = self.view.bounds()
        side = math.hypot(b.size.width, b.size.height) * 1.05
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        try:
            for layer in (self.level_layer, self.breathe, self.mask, self.sheen, self.bevel, self.bevel_mask):
                layer.setFrame_(b)
            for layer in (self.mover, self.spinner, self.grad):
                layer.setBounds_(((0, 0), (side, side)))
            self.spinner.setPosition_((side / 2, side / 2))
            self.grad.setPosition_((side / 2, side / 2))
        finally:
            CATransaction.commit()

    def set_shape(self, path, center, spring_params=None, sheen_path=None):
        """Follow the pill: the rim path, its highlight and the gradient's centre spring with it."""
        mk = (lambda key: (lambda f, t: spring(key, f, t, spring_params))) if spring_params else (lambda key: None)
        set_animated(self.mask, "path", path, mk("path"))
        inner = sheen_path if sheen_path is not None else path
        set_animated(self.sheen, "path", inner, mk("path"))
        set_animated(self.bevel_mask, "path", inner, mk("path"))
        set_animated(self.mover, "position", NSValue.valueWithPoint_(center), mk("position"))
        self._fit_bevel(path)

    def _fit_bevel(self, path):
        """Pin the bevel's light-to-dark ramp to the pill's own top and bottom edges."""
        try:
            from Quartz import CGPathGetBoundingBox
            box = CGPathGetBoundingBox(path)
            h = float(self.view.bounds().size.height) or 1.0
            lo = max(0.0, min(1.0, box.origin.y / h))
            hi = max(lo + 0.01, min(1.0, (box.origin.y + box.size.height) / h))
        except Exception:  # noqa: BLE001
            lo, hi = 0.0, 1.0
        self._bevel_span = (lo, hi)
        span = hi - lo
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        try:
            self.bevel.setLocations_([lo, lo + span * 0.42, lo + span * 0.58, hi])
        finally:
            CATransaction.commit()

    def _look(self):
        return GLOW_LOOK.get(self.drawn, GLOW_LOOK["soft"])

    def _resolve(self) -> str:
        return resolve_glow_style(self.style, is_dark(getattr(self, "view", None)))

    def _apply_level_props(self, level):
        k = self._look()
        self.level_layer.setOpacity_(min(1.0, k["base"] + k["d_base"] * level))
        self.mask.setLineWidth_(k["line"] + k["d_line"] * level)
        self.mask.setShadowRadius_(k["radius"] + k["d_radius"] * level)

    def _set_speed(self, speed: float):
        """Change rotation speed without a jump: re-base the spinner's local time first."""
        layer = self.spinner
        if abs(float(layer.speed()) - speed) < 0.02:
            return
        now = CACurrentMediaTime()
        local = layer.convertTime_fromLayer_(now, None)
        layer.setTimeOffset_(local)
        layer.setBeginTime_(now)
        layer.setSpeed_(speed)

    def refresh_colors(self, duration: float = 0.3):
        """Re-resolve the colours for the view's appearance (light / dark) and mode, gliding over
        `duration`. With "auto" an appearance change can also switch the drawn style: then the
        mode is re-applied."""
        drawn = self._resolve()
        if drawn != self.drawn:
            self.drawn = drawn
            if self.mode != "off":
                self._restart()
            return
        if self.mode == "off":
            return
        mode, style, dark = self.mode, self.drawn, is_dark(self.view)
        cols = cg_list(lambda: glow_colors(mode, style, dark), self.view)
        locs = glow_locations(mode, style, dark)
        chrome = style == "chromatic" and mode in ("listening", "processing", "waiting")
        sheen = NSColor.whiteColor().colorWithAlphaComponent_(0.35 if chrome else 0.0)
        metal = style == "metallic"
        CATransaction.begin()
        CATransaction.setAnimationDuration_(duration)
        try:
            self.grad.setColors_(cols)
            self.grad.setLocations_(locs)
            self.sheen.setStrokeColor_(cg(sheen, self.view))
            self.bevel.setHidden_(not metal)
            if metal:
                self.bevel.setColors_(cg_list(lambda: bevel_colors(dark), self.view))
        finally:
            CATransaction.commit()

    def set_enabled(self, on: bool):
        self.enabled = bool(on)
        self._restart()

    def set_style(self, style: str):
        """'auto' | 'chromatic' | 'metallic' | 'soft' (anything else -> 'auto')."""
        self.style = normalize_glow_style(style)
        self.drawn = self._resolve()
        self._restart()

    def _restart(self):
        """Re-apply the current mode from scratch (after an enable / style change)."""
        mode, self.mode = self.mode, "_reset"     # never equal to a real mode: always re-applied
        self.set_mode(mode, self.reduce_motion)

    def _mode_speed(self, mode: str) -> float:
        """Rotation speed of `mode` relative to the listening turn (the one rotate animation)."""
        if mode == "processing":
            return GLOW_ROTATE_S[self.drawn] / GLOW_PROCESS_S[self.drawn]
        if mode == "waiting":
            return GLOW_WAIT_SPEED
        if mode == "done":
            return GLOW_DONE_SPEED
        return 1.0

    def set_mode(self, mode: str, reduce_motion: bool = False):
        if mode not in GLOW_MODES or not self.enabled:
            mode = "off"
        self.reduce_motion = bool(reduce_motion)
        prev = self.mode
        if mode == prev:
            return
        drawn = self._resolve()
        if prev in GLOW_FLOW and mode in GLOW_FLOW and drawn == self.drawn:
            self._continue(mode)
            return
        self.mode = mode
        self.drawn = drawn
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        try:
            self.grad.removeAllAnimations()
            self.breathe.removeAllAnimations()
            self.breathe.setOpacity_(1.0)
            self.bevel.removeAllAnimations()
            self.bevel.setOpacity_(1.0)
            self.spinner.setSpeed_(1.0)
            self.spinner.setTimeOffset_(0.0)
            self.spinner.setBeginTime_(0.0)
            self.level = 0.0
            self._apply_level_props(0.0)
        finally:
            CATransaction.commit()
        self.view.setHidden_(mode == "off")
        if mode == "off":
            return
        self.refresh_colors()
        rm = self.reduce_motion
        if mode == "done":
            self.view.setAlphaValue_(1.0)
            if rm:
                return                                   # a static green rim
            # shown straight into "Pasted" (no ring before it): a brief green flash
            from Quartz import CAKeyframeAnimation
            CATransaction.begin()
            CATransaction.setDisableActions_(True)
            self.breathe.setOpacity_(0.0)                # model: gone after the flash
            self.bevel.setOpacity_(0.0)
            CATransaction.commit()
            k = CAKeyframeAnimation.animationWithKeyPath_("opacity")
            k.setValues_([0.0, 1.0, 0.0])
            k.setKeyTimes_([0.0, 0.25, 1.0])
            k.setDuration_(GLOW_FLASH_S)
            k.setTimingFunction_(_timing("easeOut"))
            self.breathe.addAnimation_forKey_(k, "flash")
            if self.drawn == "metallic":
                self.bevel.addAnimation_forKey_(k, "flash")
            return
        if not rm:
            self.grad.addAnimation_forKey_(self._rotate(GLOW_ROTATE_S[self.drawn]), "rotate")
            self._set_speed(self._mode_speed(mode))
            if mode in ("listening", "no_face"):
                self.breathe.addAnimation_forKey_(self._breathe(), "breathe")
        fade_view(self.view, 1.0, 0.2 if mode == "processing" else 0.25, frm=0.0)

    def _continue(self, mode: str):
        """Flow from one visible mode to another without a reset: the rotation keeps its angle
        (only the speed changes), breathing and lip level ease back to rest, the colours glide.
        The rim's path keeps springing with the pill (set_shape), so it follows the morph."""
        prev, self.mode = self.mode, mode
        listen = ("listening", "no_face")
        rm = self.reduce_motion
        self.view.setHidden_(False)
        if self.view.layer() is not None and self.view.layer().animationForKey_("fade") is None:
            self.view.setAlphaValue_(1.0)
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        try:
            for layer in (self.breathe, self.bevel):     # a "flash" from an earlier done
                if layer.animationForKey_("flash") is not None:
                    layer.removeAnimationForKey_("flash")
                    layer.setOpacity_(1.0)
        finally:
            CATransaction.commit()
        if mode in listen and not rm:
            if self.breathe.animationForKey_("breathe") is None:
                self.breathe.addAnimation_forKey_(self._breathe(), "breathe")
        elif self.breathe.animationForKey_("breathe") is not None:
            now = float(presentation(self.breathe).opacity())
            CATransaction.begin()
            CATransaction.setDisableActions_(True)
            try:
                self.breathe.removeAnimationForKey_("breathe")
                self.breathe.setOpacity_(1.0)
                self.breathe.addAnimation_forKey_(basic("opacity", now, 1.0, GLOW_SETTLE_S), "settle")
            finally:
                CATransaction.commit()
        if mode not in listen and self.level > 0.0:      # lips stopped: rim back to rest width
            self.level = 0.0
            CATransaction.begin()
            CATransaction.setAnimationDuration_(GLOW_SETTLE_S)
            try:
                self._apply_level_props(0.0)
            finally:
                CATransaction.commit()
        if not rm:
            if self.grad.animationForKey_("rotate") is None:
                self.grad.addAnimation_forKey_(self._rotate(GLOW_ROTATE_S[self.drawn]), "rotate")
            boost = 1.0 + GLOW_SPEED_BOOST * self.level if mode in listen else 1.0
            self._set_speed(self._mode_speed(mode) * boost)
        listen_pair = prev in listen and mode in listen
        self.refresh_colors(0.3 if listen_pair else GLOW_TINT_S)

    def _breathe(self):
        b = basic("opacity", 1.0, GLOW_BREATHE_TO[self.drawn], GLOW_BREATHE_S / 2, timing="easeInEaseOut")
        b.setAutoreverses_(True)
        b.setRepeatCount_(INF)
        return b

    def set_level(self, level: float):
        """0..1 lip movement: brighter, wider, a little faster. At most ~10 Hz; implicit
        animations and a speed change only."""
        if self.mode not in ("listening", "no_face"):
            return
        level = max(0.0, min(1.0, float(level)))
        if abs(level - self.level) < 0.04:
            return
        self.level = level
        CATransaction.begin()
        CATransaction.setAnimationDuration_(LEVEL_ANIM_S)
        try:
            self._apply_level_props(level)
        finally:
            CATransaction.commit()
        if not self.reduce_motion:
            self._set_speed(self._mode_speed(self.mode) * (1.0 + GLOW_SPEED_BOOST * level))

    @staticmethod
    def _rotate(period):
        a = CABasicAnimation.animationWithKeyPath_("transform.rotation.z")
        a.setFromValue_(0.0)
        a.setToValue_(-6.283185307)
        a.setDuration_(period)
        a.setRepeatCount_(INF)
        a.setTimingFunction_(_timing("linear"))
        return a


__all__ = [
    "Glow", "glow_colors", "glow_locations", "metal_stops", "bevel_colors", "is_dark", "Indicator", "indicator_mode", "mode_tint", "cg", "rounded_rect_path", "presentation", "spring",
    "basic", "set_animated", "move_layer", "fade_view", "MORPH_SPRING", "HOVER_SPRING", "POP_SPRING",
    "QUICK_FADE_S", "BREATHE_S", "INF", "objc",
]
