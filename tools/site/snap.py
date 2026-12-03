"""Headless screenshots of the website with WKWebView (no browser, never takes focus).

    python tools/site/snap.py URL OUT.png [--width 1280] [--height 800] [--dark] [--full]
                              [--js "script run after load"] [--wait 1.5] [--scale 2]

--full grows the view to the page's height first. The page is rendered at --scale (2 = Retina).
Used to check the site in light / dark at desktop and mobile widths, and to render
site/assets/og.png and poster.jpg from tools/site/og.html and poster.html.
"""
from __future__ import annotations

import argparse
import sys

import objc
from AppKit import (NSApplication, NSApplicationActivationPolicyProhibited, NSAppearance, NSBitmapImageRep,
                    NSMakeRect, NSWindow, NSBackingStoreBuffered, NSWindowStyleMaskBorderless,
                    NSPNGFileType, NSJPEGFileType)
from Foundation import NSURL, NSURLRequest, NSObject, NSDate, NSRunLoop
from WebKit import WKWebView, WKWebViewConfiguration, WKSnapshotConfiguration


def spin(seconds: float) -> None:
    NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(seconds))


class Nav(NSObject):
    done = False

    def webView_didFinishNavigation_(self, wv, nav):
        self.done = True

    def webView_didFailNavigation_withError_(self, wv, nav, err):
        print("navigation failed:", err, file=sys.stderr)
        self.done = True

    def webView_didFailProvisionalNavigation_withError_(self, wv, nav, err):
        print("load failed:", err, file=sys.stderr)
        self.done = True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--dark", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--js", default="")
    ap.add_argument("--wait", type=float, default=1.2)
    ap.add_argument("--scale", type=float, default=2.0)
    a = ap.parse_args()

    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyProhibited)

    rect = NSMakeRect(-20000, -20000, a.width, a.height)
    win = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        rect, NSWindowStyleMaskBorderless, NSBackingStoreBuffered, False)
    appearance = NSAppearance.appearanceNamed_("NSAppearanceNameDarkAqua" if a.dark else "NSAppearanceNameAqua")
    win.setAppearance_(appearance)
    cfg = WKWebViewConfiguration.alloc().init()
    wv = WKWebView.alloc().initWithFrame_configuration_(NSMakeRect(0, 0, a.width, a.height), cfg)
    wv.setAppearance_(appearance)
    nav = Nav.alloc().init()
    wv.setNavigationDelegate_(nav)
    win.setContentView_(wv)
    win.orderBack_(None)          # off-screen; never key, never activates

    wv.loadRequest_(NSURLRequest.requestWithURL_(NSURL.URLWithString_(a.url)))
    for _ in range(300):
        if nav.done:
            break
        spin(0.05)
    spin(a.wait)

    box = {}

    def ev(script):
        box.clear()

        def cb(res, err):
            box["r"], box["e"] = res, err
        wv.evaluateJavaScript_completionHandler_(script, cb)
        for _ in range(200):
            if box:
                break
            spin(0.02)
        if box.get("e"):
            print("js error:", box["e"], file=sys.stderr)
        return box.get("r")

    if a.js:
        r = ev(a.js)
        if r is not None:
            print("js:", r)
        spin(a.wait)
    h = a.height
    if a.full:
        h = int(ev("Math.ceil(document.documentElement.scrollHeight)") or a.height)
        win.setFrame_display_(NSMakeRect(-20000, -20000, a.width, h), True)
        wv.setFrame_(NSMakeRect(0, 0, a.width, h))
        spin(a.wait)

    snap = WKSnapshotConfiguration.alloc().init()
    snap.setRect_(NSMakeRect(0, 0, a.width, h))
    snap.setSnapshotWidth_(a.width * a.scale / win.backingScaleFactor())
    out = {}

    def got(img, err):
        out["img"], out["err"] = img, err
    wv.takeSnapshotWithConfiguration_completionHandler_(snap, got)
    for _ in range(400):
        if out:
            break
        spin(0.05)
    if not out.get("img"):
        print("snapshot failed:", out.get("err"), file=sys.stderr)
        return 1
    img = out["img"]
    tiff = img.TIFFRepresentation()
    rep = NSBitmapImageRep.imageRepWithData_(tiff)
    if a.out.lower().endswith((".jpg", ".jpeg")):
        data = rep.representationUsingType_properties_(NSJPEGFileType, {"NSImageCompressionFactor": 0.86})
    else:
        data = rep.representationUsingType_properties_(NSPNGFileType, {})
    data.writeToFile_atomically_(a.out, True)
    print(a.out, int(rep.pixelsWide()), "x", int(rep.pixelsHigh()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
