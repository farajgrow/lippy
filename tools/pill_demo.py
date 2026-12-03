"""Eyeball the pill: opens it and walks through every state, once (or forever with --loop).

  .venv/bin/python tools/pill_demo.py                 one pass through every state, then exit
  .venv/bin/python tools/pill_demo.py --loop          keep cycling
  .venv/bin/python tools/pill_demo.py --slow          hold each state longer
  .venv/bin/python tools/pill_demo.py --shots DIR     also save PNGs of each state to DIR
  .venv/bin/python tools/pill_demo.py --reduce-motion pretend Reduce Motion is on (fades only)
  .venv/bin/python tools/pill_demo.py --glow STYLE    edge glow for the main pass:
                                                      auto | chromatic | metallic | soft | off
  .venv/bin/python tools/pill_demo.py --glow-only     skip the main pass: just the glow walkthrough
  .venv/bin/python tools/pill_demo.py --styles metallic   only these glow styles in the walkthrough

Sequence: mini -> mini hovered -> listening (fake lip levels) -> MAIN THREAD BLOCKED 1 s (the icon
must keep breathing) -> can't see your face (amber) -> hands-free "click to stop" -> processing ->
streaming text -> long preview -> "Did you mean…?" -> edit (checks a dummy regular window, like
Home, is NOT raised) -> error with a button -> done (check) -> back to the mini pill -> loading /
download progress in the mini pill -> edge glow: "chromatic", "metallic" and "soft", each in light
then dark (listening, lips moving, no face, processing, preview mid-morph and settled, "Did you
mean…?", pasted mid-tint and settled, error; with --shots also a contact sheet, glow-sheet.png) -> appearance light -> dark -> system (the app's 'appearance' setting does the
same via NSApp.setAppearance_).

Notes
- Screenshots are taken in-process with CGWindowListCreateImage of our own windows (no Screen
  Recording permission needed). They show the pill's shapes and content; the blur itself samples
  other apps' windows, so in the PNGs it shows as the flat material tint.
- The "main thread blocked" step sleeps on the main thread for 1 s while two captures are taken
  from a background thread; it prints how much the icon changed between them (> 0 = still moving).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from AppKit import NSApplication, NSBackingStoreBuffered, NSMakeRect, NSWindow  # noqa: E402
from PyObjCTools import AppHelper  # noqa: E402

from lippy import pill as pill_mod  # noqa: E402
from lippy.pill import Pill  # noqa: E402
from lippy.types import AppState  # noqa: E402

LONG = ("Can you refactor the roster export so it streams rows instead of loading everything into "
        "memory first, then add a test for the empty roster case, and once that passes open a pull "
        "request with a short summary of the change for the team? Thanks, and keep the old CSV "
        "column order so the payroll import doesn't break.")
CHOICES = ["Run the tests and show me the diff.", "Run the test and show me the diff."]
HISTORY = [{"text": "Run the tests and show me the diff.", "status": "pasted", "app": "Terminal",
            "t": time.time() - 40}]


# ------------------------------------------------------------------------------ screenshots
class Shots:
    def __init__(self, out: str | None):
        self.out = Path(out) if out else None
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
        self.n = 0

    def _image(self, win, rect=None):
        from Quartz import (CGImageCreateWithImageInRect, CGRectMake, CGRectNull,
                            CGWindowListCreateImage, kCGWindowImageBoundsIgnoreFraming,
                            kCGWindowListOptionIncludingWindow)
        img = CGWindowListCreateImage(CGRectNull, kCGWindowListOptionIncludingWindow,
                                      win.windowNumber(), kCGWindowImageBoundsIgnoreFraming)
        if img is None or rect is None:
            return img
        f = win.frame()
        from Quartz import CGImageGetWidth
        scale = CGImageGetWidth(img) / max(1.0, f.size.width)
        x, y, w, h = rect                                   # window coords, y up
        return CGImageCreateWithImageInRect(img, CGRectMake(
            x * scale, (f.size.height - y - h) * scale, w * scale, h * scale))

    def pill_rect(self, p: Pill):
        r = p._local_rect
        m = 24
        return (max(0, r.origin.x - m), max(0, r.origin.y - m),
                r.size.width + 2 * m, r.size.height + 2 * m)

    def save(self, name: str, p: Pill, mini=False):
        """Capture the visible pill (call from any thread)."""
        if not self.out:
            return None
        try:
            from AppKit import NSBitmapImageRep, NSPNGFileType
            win = p.mini if mini else p.panel
            img = self._image(win, None if mini else self.pill_rect(p))
            if img is None:
                print(f"  [shot] {name}: capture failed", flush=True)
                return None
            self.n += 1
            path = self.out / f"{self.n:02d}-{name}.png"
            rep = NSBitmapImageRep.alloc().initWithCGImage_(img)
            rep.representationUsingType_properties_(NSPNGFileType, {}).writeToFile_atomically_(
                str(path), True)
            return img
        except Exception as e:  # noqa: BLE001
            print(f"  [shot] {name}: {e!r}", flush=True)
            return None


def contact_sheet(rows, out: Path, cols_label=None):
    """Grid PNG of captures: rows = [(label, [CGImage or None, ...])] (AppKit only, no PIL)."""
    from AppKit import (NSBitmapImageRep, NSColor, NSFont, NSFontAttributeName,
                        NSForegroundColorAttributeName, NSGraphicsContext, NSImage, NSPNGFileType,
                        NSRectFill)
    from Quartz import CGImageGetHeight, CGImageGetWidth
    imgs = [i for _, r in rows for i in r if i is not None]
    if not imgs:
        return None
    k = 1.0         # captures are in pixels; draw them 1:1
    ncols = max(len(r) for _, r in rows)
    cws = [max([CGImageGetWidth(r[c]) / k for _, r in rows if c < len(r) and r[c] is not None] or [0])
           for c in range(ncols)]
    xs = [sum(cws[:c]) + 10.0 * c for c in range(ncols)]
    ch = max(CGImageGetHeight(i) for i in imgs) / k
    lw, pad, head = 150.0, 10.0, 30.0
    W = lw + sum(cws) + pad * (ncols + 1)
    H = head + len(rows) * (ch + pad) + pad
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, int(W * 2), int(H * 2), 8, 4, True, False, "NSCalibratedRGBColorSpace", 0, 0)
    rep.setSize_((W, H))
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep))
    try:
        NSColor.colorWithWhite_alpha_(0.5, 1.0).set()
        NSRectFill(((0, 0), (W, H)))
        attrs = {NSFontAttributeName: NSFont.systemFontOfSize_(13),
                 NSForegroundColorAttributeName: NSColor.whiteColor()}
        from Foundation import NSString
        for c, name in enumerate(cols_label or []):
            NSString.stringWithString_(name).drawAtPoint_withAttributes_(
                (lw + xs[c] + pad, H - head + 8), attrs)
        for r, (label, row) in enumerate(rows):
            y = H - head - (r + 1) * (ch + pad)
            dark = "dark" in label            # each row on a desktop-ish backdrop of its look
            NSColor.colorWithWhite_alpha_(0.13 if dark else 0.93, 1.0).set()
            NSRectFill(((lw, y - pad / 2), (W - lw, ch + pad)))
            NSString.stringWithString_(label).drawAtPoint_withAttributes_((pad, y + ch / 2 - 8), attrs)
            for c, img in enumerate(row):
                if img is None:
                    continue
                ni = NSImage.alloc().initWithCGImage_size_(
                    img, (CGImageGetWidth(img) / k, CGImageGetHeight(img) / k))
                ni.drawAtPoint_fromRect_operation_fraction_(
                    (lw + xs[c] + pad, y), ((0, 0), (0, 0)), 2, 1.0)
    finally:
        NSGraphicsContext.restoreGraphicsState()
    rep.representationUsingType_properties_(NSPNGFileType, {}).writeToFile_atomically_(str(out), True)
    return out


def _pixels(img):
    """Raw RGBA bytes of a CGImage (for comparing two captures)."""
    from Quartz import CGDataProviderCopyData, CGImageGetDataProvider
    return bytes(CGDataProviderCopyData(CGImageGetDataProvider(img)))


def _icon_rect(p: Pill, win):
    f, c = p.indicator.frame(), p.content.frame()
    return (c.origin.x + f.origin.x - 6, c.origin.y + f.origin.y - 6,
            f.size.width + 12, f.size.height + 12)


# ------------------------------------------------------------------------------ window z-order
def _rank(win):
    """Position of `win` among all on-screen normal windows, front = 0."""
    from Quartz import (CGWindowListCopyWindowInfo, kCGNullWindowID,
                        kCGWindowListOptionOnScreenOnly)
    infos = CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly, kCGNullWindowID) or []
    normal = [w for w in infos if int(w.get("kCGWindowLayer", 1)) == 0]
    for i, w in enumerate(normal):
        if int(w.get("kCGWindowNumber", -1)) == int(win.windowNumber()):
            return i
    return None


def _frontmost():
    from AppKit import NSWorkspace
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    return str(app.localizedName()) if app is not None else "?"


# ------------------------------------------------------------------------------ the script
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--slow", action="store_true")
    ap.add_argument("--shots", default=None)
    ap.add_argument("--reduce-motion", action="store_true")
    ap.add_argument("--glow", default="auto", choices=["auto", "chromatic", "metallic", "soft", "off"])
    ap.add_argument("--glow-only", action="store_true")
    ap.add_argument("--styles", default="chromatic,metallic,soft",
                    help="glow styles for the walkthrough, comma-separated")
    args = ap.parse_args()
    if args.reduce_motion:
        pill_mod._reduce_motion = lambda: True

    NSApplication.sharedApplication()
    p = Pill()
    p.set_glow_enabled(args.glow != "off")
    if args.glow != "off":
        p.set_glow_style(args.glow)
    shots = Shots(args.shots)
    k = 1.6 if args.slow else 1.0
    results = {}

    def main_sync(fn):
        """Run fn on the main thread and wait for it."""
        done, box = threading.Event(), {}

        def run():
            try:
                box["v"] = fn()
            finally:
                done.set()
        AppHelper.callAfter(run)
        done.wait(5)
        return box.get("v")

    def wait(s):
        time.sleep(s * k)

    def say(msg):
        print(f"- {msg}", flush=True)

    # a dummy regular window, standing in for Home: editing in the pill must not raise it
    dummy = {}

    def make_dummy():
        w = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(80, 120, 360, 220), 1 | 2 | 8, NSBackingStoreBuffered, False)
        w.setTitle_("Dummy window (stands in for Lippy Home)")
        w.setReleasedWhenClosed_(False)
        w.orderBack_(None)
        dummy["w"] = w

    p.set_mini_handlers(lambda: say("mini clicked"), lambda: list(HISTORY),
                        lambda t: say(f"history pick {t!r}"))
    p.set_handlers(lambda i: say(f"on_pick({i})"), lambda t: say(f"on_edit_submit({t!r})"),
                   lambda: say("on_cancel()"))

    def lips(stop: threading.Event):
        t0 = time.time()
        while not stop.is_set():
            t = time.time() - t0
            p.set_activity(max(0.0, math.sin(t * 5.0)) * (0.5 + 0.5 * math.sin(t * 1.3)))
            time.sleep(1 / 30)                     # camera frame rate; the pill throttles

    def script():
        if not args.glow_only:
            main_sync(make_dummy)
        while True:
            if not args.glow_only:      # the main pass (skipped with --glow-only)
                say("mini pill")
                p.set_state(AppState.IDLE); wait(1.2)
                shots.save("mini", p, mini=True)
                say("mini pill hovered")
                AppHelper.callAfter(p._mini_hover, True); wait(1.0)
                shots.save("mini-hover", p, mini=True)
                AppHelper.callAfter(p._mini_hover, False); wait(0.6)

                say("listening (fake lip movement)")
                stop = threading.Event()
                threading.Thread(target=lips, args=(stop,), daemon=True).start()
                p.set_state(AppState.LISTENING); wait(1.6)
                shots.save("listening", p)

                say("BLOCKING THE MAIN THREAD FOR 1 s: the icon should keep breathing")
                rect = main_sync(lambda: _icon_rect(p, p.panel))
                AppHelper.callAfter(time.sleep, 1.0)            # the main thread sleeps 1 s
                time.sleep(0.2)
                a = shots._image(p.panel, rect)                  # captured from this thread
                time.sleep(0.45)
                b = shots._image(p.panel, rect)
                if a is not None and b is not None:
                    pa, pb = _pixels(a), _pixels(b)
                    diff = sum(1 for i in range(0, min(len(pa), len(pb)), 4) if pa[i:i + 4] != pb[i:i + 4])
                    results["blocked_diff_pixels"] = diff
                    verdict = ("static by design (Reduce Motion)" if args.reduce_motion
                               else "still animating" if diff else "FROZEN")
                    say(f"  pixels that changed between two captures 0.45 s apart while the main thread "
                        f"was blocked: {diff} ({verdict})")
                time.sleep(0.5)
                wait(0.4)

                say("can't see your face (amber)")
                p.set_face_lost(True); wait(1.8)
                shots.save("no-face", p)
                p.set_face_lost(False); wait(0.8)

                say("hands-free: click to stop")
                p.set_handsfree(True, lambda: say("on_stop()")); wait(1.4)
                shots.save("handsfree", p)
                p.set_handsfree(False)
                stop.set()

                say("processing")
                p.set_state(AppState.THINKING); wait(1.4)
                shots.save("processing", p)
                for t in ("Can you", "Can you refactor the roster", "Can you refactor the roster export so it streams"):
                    p.set_state(AppState.THINKING, t); wait(0.35)
                shots.save("processing-text", p)

                say("preview with long text")
                p.set_state(AppState.PREVIEW, LONG, "can you refactor the roster export so it streams rows"); wait(2.6)
                shots.save("preview-long", p)

                say("did you mean…?")
                p.show_choices(CHOICES, "run the test and show me the dif"); wait(2.4)
                shots.save("did-you-mean", p)

                say("edit in the pill (programmatic click on the first option)")
                p.set_state(AppState.PREVIEW, "Run the tests and show me the diff.", "run the test"); wait(1.0)
                def passthrough():
                    from AppKit import NSEvent
                    loc = NSEvent.mouseLocation()
                    over = pill_mod.pointer_over_pill((loc.x, loc.y), p._shape_screen_rect())
                    return over, bool(p.panel.ignoresMouseEvents())
                over, ignoring = main_sync(passthrough)
                ok_pt = ignoring == (not over)
                results["passthrough_ok"] = ok_pt
                say(f"  panel takes the mouse only over the pill: pointer over pill={over}, panel "
                    f"ignoring the mouse={ignoring}: {'OK' if ok_pt else 'WRONG'}")
                before_rank = main_sync(lambda: _rank(dummy["w"]))
                before_front = _frontmost()
                main_sync(lambda: p.main_click.on_click(False))
                wait(0.8)
                key = main_sync(lambda: bool(p.panel.isKeyWindow()))
                after_rank = main_sync(lambda: _rank(dummy["w"]))
                after_front = _frontmost()
                shots.save("edit", p)
                ok = after_rank == before_rank and after_front == before_front
                results["edit_ok"] = ok
                say(f"  panel key: {key}; dummy window rank {before_rank} -> {after_rank}; frontmost app "
                    f"{before_front!r} -> {after_front!r}: {'OK, nothing raised' if ok else 'RAISED'}")
                main_sync(lambda: p.field.setStringValue_("Run the tests and show me the whole diff."))
                main_sync(lambda: p.delegate.control_textView_doCommandBySelector_(p.field, None, b"cancelOperation:"))
                wait(1.0)

                say("error with an action button")
                p.show_message("Add your Claude key", "Lippy needs your Anthropic key to tidy up the text.",
                               "Add key", lambda: say("error action clicked")); wait(2.2)
                shots.save("error", p)

                say("done: check mark, then back to the mini pill")
                p.set_state(AppState.SENT); wait(0.5)
                shots.save("done", p)
                wait(1.4)

                say("mini: model download progress + loading pulse")
                p.set_mini_status("loading")
                for f in (0.1, 0.35, 0.6, 0.85):
                    p.set_mini_progress(f, f"Downloading lip-reading model… {int(f * 100)}% "
                                           f"({int(f * 1002)} of 1002 MB)"); wait(0.5)
                shots.save("mini-progress", p, mini=True)
                p.set_mini_progress(None)
                p.set_mini_status("ready"); wait(0.6)

            from AppKit import NSAppearance
            sheet = []
            for look, ap_name in (("light", "NSAppearanceNameAqua"), ("dark", "NSAppearanceNameDarkAqua")):
                main_sync(lambda n=ap_name: NSApplication.sharedApplication().setAppearance_(
                    NSAppearance.appearanceNamed_(n)))
                for style in [x.strip() for x in args.styles.split(",") if x.strip()]:
                    tag = f"{style}-{look}"
                    row = []
                    say(f"edge glow: {style!r}, {look}")
                    p.set_glow_enabled(True)
                    p.set_glow_style(style)
                    p.set_state(AppState.LISTENING); wait(1.6)
                    row.append(shots.save(f"glow-{tag}-listening", p))
                    say("  lips moving (brighter, wider, faster glint)")
                    stop = threading.Event()
                    threading.Thread(target=lips, args=(stop,), daemon=True).start()
                    wait(1.8)
                    row.append(shots.save(f"glow-{tag}-lips", p))
                    stop.set()
                    p.set_activity(0.0)
                    say("  no face: amber")
                    p.set_face_lost(True); wait(1.4)
                    row.append(shots.save(f"glow-{tag}-no-face", p))
                    p.set_face_lost(False)
                    say("  processing: faster")
                    p.set_state(AppState.THINKING, "Can you refactor the roster export"); wait(1.6)
                    row.append(shots.save(f"glow-{tag}-processing", p))
                    say("  preview: the ring follows the pill as it grows, still flowing")
                    p.set_state(AppState.PREVIEW, "Can you refactor the roster export so it streams rows?",
                                "can you refactor the roster export"); time.sleep(0.12)   # mid-morph
                    row.append(shots.save(f"glow-{tag}-preview-morph", p))
                    wait(1.2)
                    row.append(shots.save(f"glow-{tag}-preview", p))
                    say("  did you mean…?")
                    p.show_choices(CHOICES, "run the test and show me the dif"); wait(1.4)
                    row.append(shots.save(f"glow-{tag}-did-you-mean", p))
                    say("  accepted: the ring glides to green as it turns into Pasted")
                    p.set_state(AppState.SENT); time.sleep(0.15)      # mid-tint, mid-morph
                    row.append(shots.save(f"glow-{tag}-done-tint", p))
                    time.sleep(0.45)
                    row.append(shots.save(f"glow-{tag}-done", p))
                    wait(1.4)
                    say("  error")
                    p.set_state(AppState.LISTENING); wait(0.8)
                    p.show_message("Add your Claude key", "Lippy needs your Anthropic key to tidy up the text.",
                                   "Add key", lambda: say("error action clicked")); wait(1.4)
                    row.append(shots.save(f"glow-{tag}-error", p))
                    p.set_state(AppState.IDLE); wait(1.0)
                    sheet.append((f"{style} / {look}", row))
            main_sync(lambda: NSApplication.sharedApplication().setAppearance_(None))
            if shots.out:
                out = main_sync(lambda: contact_sheet(
                    sheet, shots.out / "glow-sheet.png",
                    ["listening", "lips moving", "no face", "processing", "preview (morph)", "preview",
                     "did you mean", "pasted (tint)", "pasted", "error"]))
                say(f"contact sheet: {out}")
            p.set_glow_enabled(args.glow != "off")
            if args.glow != "off":
                p.set_glow_style(args.glow)

            if args.glow_only and not args.loop:
                break
            for name, label in (("NSAppearanceNameAqua", "light"), ("NSAppearanceNameDarkAqua", "dark"),
                                (None, "system")):
                say(f"appearance: {label}")
                main_sync(lambda name=name: NSApplication.sharedApplication().setAppearance_(
                    NSAppearance.appearanceNamed_(name) if name else None))
                p.set_state(AppState.LISTENING); wait(1.2)
                shots.save(f"appearance-{label}-listening", p)
                p.set_state(AppState.PREVIEW, "Run the tests and show me the diff.", "run the test"); wait(1.2)
                shots.save(f"appearance-{label}-preview", p)
                p.set_state(AppState.IDLE); wait(0.9)
                shots.save(f"appearance-{label}-mini", p, mini=True)

            if not args.loop:
                break
        say("done" + (f"  (screenshots in {shots.out})" if shots.out else ""))
        print(f"results: {results}", flush=True)
        ok = results.get("edit_ok", True) and results.get("passthrough_ok", True)
        AppHelper.callAfter(lambda: os._exit(0 if ok else 1))

    threading.Thread(target=script, daemon=True).start()
    p.run()


if __name__ == "__main__":
    main()
