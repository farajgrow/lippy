"""Draw Lippy's app icon (the Home sidebar's brand mark, as a macOS app icon) with CoreGraphics.

    .venv/bin/python tools/make_icon.py --iconset build/AppIcon.iconset    every size, for iconutil
    .venv/bin/python tools/make_icon.py --icns build/AppIcon.icns          iconset + iconutil
    .venv/bin/python tools/make_icon.py --preview build/icon-preview       1024/128/32/16 PNGs
    .venv/bin/python tools/make_icon.py --png out.png [--size 1024]        one PNG

The look matches .brand-mark in lippy/home_static/app.css: a chrome conic gradient (the pill's
chromatic stops, lippy/pill_anim.glow_colors, with two white glints) under a soft sheen, and the
filled lips glyph (the same path as the brand mark / ICONS.mouth). Shape and grid follow Apple's
macOS icon template: an 824 px rounded square (continuous corners) centred on a 1024 canvas, with
a drop shadow in the margin. Every size is drawn at its own pixel size (not downsampled) and the
glyph gets bolder, with a wider mouth gap, at 16 and 32 px so it still reads as lips.
"""
from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import Quartz as Q
from Foundation import NSURL

CANVAS = 1024.0
BODY = 824.0                      # Apple's macOS icon grid: 824 x 824 body, 100 px margin
CENTER = CANVAS / 2

# .brand-mark (light theme stops, a touch richer so they hold up at Dock size)
C1, C2, C3, C4, C5 = "#4fd2e6", "#4f8cf0", "#9a5cf0", "#e663d2", "#f0b25a"
GLINT, GLINT2 = "#f4f6fa", "#e9e9ee"
GLYPH = "#1d1d1f"                 # as .brand-mark-lips; --glyph light draws it white instead

# The brand-mark lips (24 x 24 viewBox, y down): upper lip with a cupid's bow, then lower lip.
LIPS_UPPER = ("M2.6 11.9C4.5 8.6 6.9 6.9 8.8 7.2c1 .2 2 .8 3.2.8s2.2-.6 3.2-.8c1.9-.3 4.3 1.4 6.2 "
              "4.7-3-.4-6.2-.6-9.4-.6s-6.4.2-9.4.6z")
LIPS_LOWER = "M2.6 12.9c3-.4 6.2-.4 9.4-.4s6.4 0 9.4.4c-2 3.1-5.4 4.7-9.4 4.7s-7.4-1.6-9.4-4.7z"
LIPS_BOX = (2.6, 7.15, 21.4, 17.6)   # x0, y0, x1, y1 of the glyph in its viewBox

ICONSET = [(16, 1), (16, 2), (32, 1), (32, 2), (128, 1), (128, 2), (256, 1), (256, 2), (512, 1), (512, 2)]


# ------------------------------------------------------------------------------ helpers
def rgba(hex_: str, a: float = 1.0):
    h = hex_.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [a]


def svg_path(d: str, tx, path=None):
    """Tiny SVG path parser (M L H V C S Z, absolute and relative) -> CGMutablePath.
    tx(x, y) maps viewBox points to canvas points."""
    path = path or Q.CGPathCreateMutable()
    toks = re.findall(r"[MmLlHhVvCcSsZz]|-?(?:\d+\.?\d*|\.\d+)", d)
    i, cmd = 0, None
    x = y = sx = sy = 0.0
    lc = None   # last cubic control point (for S)

    def num():
        nonlocal i
        v = float(toks[i]); i += 1
        return v
    while i < len(toks):
        if re.match(r"[A-Za-z]", toks[i]):
            cmd = toks[i]; i += 1
        rel = cmd.islower()
        c = cmd.upper()
        ox, oy = (x, y) if rel else (0.0, 0.0)
        if c == "M":
            x, y = ox + num(), oy + num(); sx, sy = x, y
            Q.CGPathMoveToPoint(path, None, *tx(x, y)); cmd = "l" if rel else "L"; lc = None
        elif c == "L":
            x, y = ox + num(), oy + num(); Q.CGPathAddLineToPoint(path, None, *tx(x, y)); lc = None
        elif c == "H":
            x = (x if rel else 0.0) + num(); Q.CGPathAddLineToPoint(path, None, *tx(x, y)); lc = None
        elif c == "V":
            y = (y if rel else 0.0) + num(); Q.CGPathAddLineToPoint(path, None, *tx(x, y)); lc = None
        elif c in ("C", "S"):
            if c == "C":
                x1, y1 = ox + num(), oy + num()
            else:
                x1, y1 = (2 * x - lc[0], 2 * y - lc[1]) if lc else (x, y)
            x2, y2 = ox + num(), oy + num()
            x, y = ox + num(), oy + num()
            Q.CGPathAddCurveToPoint(path, None, *tx(x1, y1), *tx(x2, y2), *tx(x, y))
            lc = (x2, y2)
        elif c == "Z":
            Q.CGPathCloseSubpath(path); x, y = sx, sy; lc = None
    return path


def squircle(cx: float, cy: float, half: float, radius: float = 185.4, steps: int = 90):
    """Apple's icon shape: a rounded square with continuous ("squircle") corners. Each corner is
    a quarter superellipse spanning 1.528 x radius (Apple's continuous-corner extent), with its
    exponent set so the 45-degree point lands where a plain radius-`radius` arc would; it meets
    the straight edges with zero curvature, so there is no visible kink."""
    span = 1.528 * radius
    inset = radius * (1 - 1 / math.sqrt(2))                 # plain arc's inset at 45 degrees
    n = math.log(2) / -math.log(1 - inset / span)            # superellipse exponent (~3.3)
    p = Q.CGPathCreateMutable()
    first = True
    # corners counterclockwise from the top right: (sign x, sign y, start angle)
    for sx, sy, a0 in ((1, 1, 0.0), (-1, 1, 90.0), (-1, -1, 180.0), (1, -1, 270.0)):
        ox, oy = cx + sx * (half - span), cy + sy * (half - span)   # corner's superellipse centre
        for k in range(steps + 1):
            t = math.radians(a0 + 90.0 * k / steps)
            c, s = math.cos(t), math.sin(t)
            px = ox + span * math.copysign(abs(c) ** (2 / n), c)
            py = oy + span * math.copysign(abs(s) ** (2 / n), s)
            if first:
                Q.CGPathMoveToPoint(p, None, px, py); first = False
            else:
                Q.CGPathAddLineToPoint(p, None, px, py)
    Q.CGPathCloseSubpath(p)
    return p


def gradient(stops):
    """stops: [(location, rgba list)] -> CGGradient (sRGB)."""
    cs = Q.CGColorSpaceCreateWithName(Q.kCGColorSpaceSRGB)
    comps, locs = [], []
    for loc, col in stops:
        comps += col; locs.append(loc)
    return Q.CGGradientCreateWithColorComponents(cs, comps, locs, len(locs))


# ------------------------------------------------------------------------------ drawing
def draw(ctx, px: int) -> None:
    s = px / CANVAS
    Q.CGContextScaleCTM(ctx, s, s)                   # draw in 1024 units, y up
    half = BODY / 2
    shape = squircle(CENTER, CENTER, half)

    # Drop shadow in the margin (Apple's template: soft, slightly below).
    Q.CGContextSaveGState(ctx)
    Q.CGContextSetShadowWithColor(ctx, (0, -10), 22, Q.CGColorCreateSRGB(0, 0, 0, 0.30))
    Q.CGContextAddPath(ctx, shape)
    Q.CGContextSetRGBFillColor(ctx, *rgba(C3))
    Q.CGContextFillPath(ctx)
    Q.CGContextRestoreGState(ctx)

    Q.CGContextSaveGState(ctx)
    Q.CGContextAddPath(ctx, shape)
    Q.CGContextClip(ctx)

    # Chrome: CSS conic-gradient(from 210deg, c1, c2, glint, c3, c4, glint-2, c5, c1).
    # CSS goes clockwise from 12 o'clock; CG's conic goes counterclockwise from +x, so the stops
    # are reversed and the start angle is mirrored.
    css = [C1, C2, GLINT, C3, C4, GLINT2, C5, C1]
    n = len(css) - 1
    stops = [(k / n, rgba(css[n - k])) for k in range(n + 1)]
    start = math.radians(90 - 210)                    # CSS 210deg in CG terms
    # Centre a little high, so the cone's point sits inside the upper lip, not in the mouth gap.
    Q.CGContextDrawConicGradient(ctx, gradient(stops), (CENTER, CENTER + 82), start)

    # Sheen, as .brand-mark::after: linear-gradient(160deg, white .55, transparent 45%, black .08).
    a = math.radians(160)
    reach = half * (abs(math.sin(a)) + abs(math.cos(a)))   # CSS gradient line: corner to corner
    dx, dy = math.sin(a) * reach, -math.cos(a) * reach      # CSS direction, in y-up coordinates
    p0, p1 = (CENTER - dx, CENTER - dy), (CENTER + dx, CENTER + dy)
    sheen = gradient([(0.0, [1, 1, 1, 0.50]), (0.45, [1, 1, 1, 0.0]), (1.0, [0, 0, 0, 0.10])])
    Q.CGContextDrawLinearGradient(ctx, sheen, p0, p1, 3)

    # Rim: a hairline edge and a bright top inner highlight (inset box-shadows of .brand-mark).
    Q.CGContextAddPath(ctx, shape)
    Q.CGContextSetLineWidth(ctx, 2 / s if px <= 64 else 5)
    Q.CGContextSetRGBStrokeColor(ctx, 0, 0, 0, 0.10)
    Q.CGContextStrokePath(ctx)
    if px > 64:
        Q.CGContextSaveGState(ctx)
        Q.CGContextTranslateCTM(ctx, 0, -6)
        inner = squircle(CENTER, CENTER + 6, half - 3, 182.4)
        Q.CGContextAddPath(ctx, inner)
        Q.CGContextSetLineWidth(ctx, 6)
        Q.CGContextReplacePathWithStrokedPath(ctx)
        Q.CGContextClip(ctx)
        Q.CGContextDrawLinearGradient(ctx, gradient([(0, [1, 1, 1, 0.0]), (0.8, [1, 1, 1, 0.0]),
                                                    (1, [1, 1, 1, 0.7])]),
                                      (CENTER, CENTER - half), (CENTER, CENTER + half), 0)
        Q.CGContextRestoreGState(ctx)

    draw_lips(ctx, px)
    Q.CGContextRestoreGState(ctx)


def draw_lips(ctx, px: int) -> None:
    # Glyph width as a share of the body; small sizes get a bigger, bolder glyph and a wider gap.
    share = 0.64 if px >= 64 else (0.70 if px >= 32 else 0.74)
    gap = 0.0 if px >= 128 else (0.5 if px >= 32 else 1.1)      # extra mouth gap, viewBox units
    x0, y0, x1, y1 = LIPS_BOX
    k = BODY * share / (x1 - x0)
    mid_y = (y0 + y1 + 0.5) / 2                                  # optical centre (lower lip is bigger)

    def tx_for(shift):
        return lambda x, y: (CENTER + (x - (x0 + x1) / 2) * k,
                             CENTER - (y + shift - mid_y) * k - BODY * 0.005)
    path = svg_path(LIPS_UPPER, tx_for(-gap / 2))
    svg_path(LIPS_LOWER, tx_for(gap / 2), path)

    Q.CGContextSaveGState(ctx)
    # A faint lift, so the glyph sits on the chrome rather than being cut out of it.
    Q.CGContextSetShadowWithColor(ctx, (0, -4), 10, Q.CGColorCreateSRGB(0, 0, 0, 0.18 if px >= 64 else 0.0))
    Q.CGContextAddPath(ctx, path)
    light = GLYPH.lower() in ("#fff", "#ffffff")
    Q.CGContextSetRGBFillColor(ctx, *rgba(GLYPH, 0.97 if light or px < 64 else 0.92))
    Q.CGContextFillPath(ctx)
    Q.CGContextRestoreGState(ctx)

    # Soft top-down shading inside the glyph (the brand mark's sheen shows through it).
    Q.CGContextSaveGState(ctx)
    Q.CGContextAddPath(ctx, path)
    Q.CGContextClip(ctx)
    top, bot = CENTER + 0.5 * k * (y1 - y0), CENTER - 0.5 * k * (y1 - y0)
    Q.CGContextDrawLinearGradient(ctx, gradient([(0, [1, 1, 1, 0.16]), (0.5, [1, 1, 1, 0.02]),
                                                (1, [1, 1, 1, 0.08])]), (CENTER, top), (CENTER, bot), 0)
    Q.CGContextRestoreGState(ctx)


# ------------------------------------------------------------------------------ output
def render_png(px: int, out: Path) -> None:
    cs = Q.CGColorSpaceCreateWithName(Q.kCGColorSpaceSRGB)
    ctx = Q.CGBitmapContextCreate(None, px, px, 8, 0, cs, Q.kCGImageAlphaPremultipliedLast)
    Q.CGContextSetInterpolationQuality(ctx, Q.kCGInterpolationHigh)
    Q.CGContextSetShouldAntialias(ctx, True)
    draw(ctx, px)
    img = Q.CGBitmapContextCreateImage(ctx)
    out.parent.mkdir(parents=True, exist_ok=True)
    url = NSURL.fileURLWithPath_(str(out))
    dest = Q.CGImageDestinationCreateWithURL(url, "public.png", 1, None)
    Q.CGImageDestinationAddImage(dest, img, None)
    if not Q.CGImageDestinationFinalize(dest):
        raise SystemExit(f"could not write {out}")


def write_iconset(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for size, scale in ICONSET:
        name = f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"
        render_png(size * scale, d / name)


def write_icns(out: Path) -> None:
    with tempfile.TemporaryDirectory() as t:
        iconset = Path(t) / "AppIcon.iconset"
        write_iconset(iconset)
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(out)], check=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iconset", type=Path)
    ap.add_argument("--icns", type=Path)
    ap.add_argument("--preview", type=Path)
    ap.add_argument("--png", type=Path)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--glyph", choices=["dark", "light"], default="dark",
                    help="lips colour: dark, like the Home brand mark (default), or white")
    a = ap.parse_args(argv)
    if a.glyph == "light":
        global GLYPH
        GLYPH = "#ffffff"
    if not (a.iconset or a.icns or a.preview or a.png):
        ap.error("nothing to do: give --iconset, --icns, --preview or --png")
    if a.png:
        render_png(a.size, a.png)
    if a.iconset:
        write_iconset(a.iconset)
    if a.icns:
        write_icns(a.icns)
    if a.preview:
        for px in (1024, 128, 32, 16):
            render_png(px, a.preview / f"icon_{px}.png")


if __name__ == "__main__":
    main(sys.argv[1:])
