#!/usr/bin/env python3
"""Generate every app icon from one vector-style design. Stdlib only.

    python3 scripts/generate-icons.py

Design: a bold white "M" neural path (nodes at the vertices, amber
centre node) on a deep-teal -> indigo rounded square. Rendered with a
small supersampling rasterizer + a zlib PNG writer, so it reproduces
anywhere Python 3 runs -- no PIL / ImageMagick needed.

Outputs (filenames unchanged from the Flutter scaffolds):
  Android  app/android/.../mipmap-{mdpi,hdpi,xhdpi,xxhdpi,xxxhdpi}/
           ic_launcher.png            48/72/96/144/192, rounded, alpha
  iOS      app/ios/.../AppIcon.appiconset/Icon-App-*.png
           sizes from Contents.json, full-bleed opaque (iOS masks
           corners itself and rejects alpha in the marketing icon)
  macOS    app/macos/.../AppIcon.appiconset/app_icon_*.png
           16/32/64/128/256/512/1024, rounded, alpha
  Windows  app/windows/runner/resources/app_icon.ico
           PNG-embedded 16/24/32/48/64/128/256
"""

import math
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- design
TEAL_TOP = (13, 92, 110)       # deep teal
INDIGO_BOT = (27, 32, 94)      # indigo
DISC_TEAL = (18, 116, 133)     # flat accent disc, top-right
DISC_INDIGO = (38, 44, 122)    # flat accent disc, bottom-left
WHITE = (255, 255, 255)
CYAN = (45, 212, 191)
AMBER = (255, 176, 64)

# "M" neural path vertices (unit square, y down) and node colours.
M_POINTS = [(0.255, 0.725), (0.255, 0.285), (0.50, 0.575),
            (0.745, 0.285), (0.745, 0.725)]
NODE_COLOURS = [CYAN, CYAN, AMBER, CYAN, CYAN]
LINE_WIDTH = 0.088             # of icon size; bold enough at 16 px
NODE_R = 0.082
NODE_CORE_R = 0.052


def lerp(a, b, t):
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


class Canvas:
    """RGBA supersample buffer with span fills (fast, no per-pixel bg)."""

    def __init__(self, size, ss):
        self.size, self.ss = size, ss
        self.w = size * ss
        self.buf = bytearray(self.w * self.w * 4)

    def span(self, y, x0, x1, rgba):
        """Fill row y, x in [x0, x1) with an opaque colour."""
        x0, x1 = max(0, x0), min(self.w, x1)
        if x1 <= x0 or not (0 <= y < self.w):
            return
        start = (y * self.w + x0) * 4
        self.buf[start:start + (x1 - x0) * 4] = bytes(rgba) * (x1 - x0)

    def bg_span(self, y, rounded):
        """x-range of the background shape on row y (unit coords in)."""
        w = self.w
        if not rounded:
            return 0, w
        inset, radius = 0.012 * w, 0.215 * w
        cy = y + 0.5
        # distance from row centre to the nearest straight section
        top, bot = inset + radius, w - inset - radius
        if top <= cy <= bot:
            return round(inset), round(w - inset)
        dy = (top - cy) if cy < top else (cy - bot)
        if dy >= radius:
            return 0, 0
        dx = math.sqrt(radius * radius - dy * dy)
        return round(inset + radius - dx), round(w - inset - radius + dx)

    def background(self, rounded):
        w = self.w
        for y in range(w):
            x0, x1 = self.bg_span(y, rounded)
            if x1 > x0:
                colour = lerp(TEAL_TOP, INDIGO_BOT, y / max(1, w - 1))
                self.span(y, x0, x1, colour + (255,))
        # Flat accent discs, clipped to the background shape per row.
        for (cx, cy, r, colour) in [(0.88, 0.10, 0.34, DISC_TEAL),
                                    (0.08, 0.94, 0.36, DISC_INDIGO)]:
            self.disc(cx, cy, r, colour, rounded)

    def disc(self, cx, cy, r, colour, rounded):
        w = self.w
        cx, cy, r = cx * w, cy * w, r * w
        for y in range(max(0, int(cy - r)), min(w, int(cy + r) + 1)):
            dy = y + 0.5 - cy
            if abs(dy) >= r:
                continue
            dx = math.sqrt(r * r - dy * dy)
            bx0, bx1 = self.bg_span(y, rounded)
            self.span(y, max(round(cx - dx), bx0),
                      min(round(cx + dx), bx1), colour + (255,))

    def circle(self, cx, cy, r, colour):
        w = self.w
        cx, cy, r = cx * w, cy * w, r * w
        for y in range(max(0, int(cy - r)), min(w, int(cy + r) + 1)):
            dy = y + 0.5 - cy
            if abs(dy) >= r:
                continue
            dx = math.sqrt(r * r - dy * dy)
            self.span(y, round(cx - dx), round(cx + dx), colour + (255,))

    def thick_line(self, p1, p2, width, colour):
        w = self.w
        x1, y1, x2, y2 = p1[0] * w, p1[1] * w, p2[0] * w, p2[1] * w
        half = width * w / 2
        vx, vy = x2 - x1, y2 - y1
        length2 = vx * vx + vy * vy
        rgba = bytes(colour + (255,))
        for y in range(max(0, int(min(y1, y2) - half)),
                       min(w, int(max(y1, y2) + half) + 1)):
            py = y + 0.5
            for x in range(max(0, int(min(x1, x2) - half)),
                           min(w, int(max(x1, x2) + half) + 1)):
                px = x + 0.5
                t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy)
                                 / length2))
                ddx, ddy = px - (x1 + t * vx), py - (y1 + t * vy)
                if ddx * ddx + ddy * ddy <= half * half:
                    i = (y * w + x) * 4
                    self.buf[i:i + 4] = rgba

    def downsample(self):
        """Box-average SSxSS blocks, premultiplied so transparent
        corners do not darken the rounded edge. Returns RGBA bytes."""
        size, ss, w, buf = self.size, self.ss, self.w, self.buf
        out = bytearray(size * size * 4)
        n = ss * ss
        for oy in range(size):
            for ox in range(size):
                sr = sg = sb = sa = 0
                base = (oy * ss * w + ox * ss) * 4
                for dy in range(ss):
                    i = base + dy * w * 4
                    for _ in range(ss):
                        a = buf[i + 3]
                        sr += buf[i] * a
                        sg += buf[i + 1] * a
                        sb += buf[i + 2] * a
                        sa += a
                        i += 4
                o = (oy * size + ox) * 4
                if sa:
                    out[o] = sr // sa
                    out[o + 1] = sg // sa
                    out[o + 2] = sb // sa
                out[o + 3] = sa // n
        return bytes(out)


def render_rgba(size, rounded):
    ss = 4 if size <= 192 else 2
    canvas = Canvas(size, ss)
    canvas.background(rounded)
    for p1, p2 in zip(M_POINTS, M_POINTS[1:]):
        canvas.thick_line(p1, p2, LINE_WIDTH, WHITE)
    for (cx, cy), colour in zip(M_POINTS, NODE_COLOURS):
        canvas.circle(cx, cy, NODE_R, WHITE)        # ring
        canvas.circle(cx, cy, NODE_CORE_R, colour)  # core
    return canvas.downsample()


# ------------------------------------------------------------------- PNG
def png_bytes(size, rgba, opaque):
    """Encode square RGBA pixels; opaque drops alpha (colour type 2)."""
    stride = size * (3 if opaque else 4)
    raw = bytearray()
    if opaque:
        for y in range(size):
            raw.append(0)  # filter: none
            row = rgba[y * size * 4:(y + 1) * size * 4]
            raw += bytes(b for i in range(0, len(row), 4)
                         for b in row[i:i + 3])
    else:
        for y in range(size):
            raw.append(0)
            raw += rgba[y * stride:(y + 1) * stride]

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2 if opaque else 6,
                       0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + chunk(b"IEND", b""))


_cache = {}


def icon_png(size, rounded):
    key = (size, rounded)
    if key not in _cache:
        _cache[key] = png_bytes(size, render_rgba(size, rounded),
                                opaque=not rounded)
    return _cache[key]


def ico_bytes(sizes):
    """Windows .ico with PNG-embedded entries (Vista+)."""
    images = [icon_png(s, rounded=True) for s in sizes]
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = len(header) + 16 * len(sizes)
    entries, blobs = b"", b""
    for size, png in zip(sizes, images):
        entries += struct.pack(
            "<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32,
            len(png), offset)
        blobs += png
        offset += len(png)
    return header + entries + blobs


# ----------------------------------------------------------------- outputs
ANDROID = {"mipmap-mdpi": 48, "mipmap-hdpi": 72, "mipmap-xhdpi": 96,
           "mipmap-xxhdpi": 144, "mipmap-xxxhdpi": 192}
IOS = {"Icon-App-20x20@1x.png": 20, "Icon-App-20x20@2x.png": 40,
       "Icon-App-20x20@3x.png": 60, "Icon-App-29x29@1x.png": 29,
       "Icon-App-29x29@2x.png": 58, "Icon-App-29x29@3x.png": 87,
       "Icon-App-40x40@1x.png": 40, "Icon-App-40x40@2x.png": 80,
       "Icon-App-40x40@3x.png": 120, "Icon-App-60x60@2x.png": 120,
       "Icon-App-60x60@3x.png": 180, "Icon-App-76x76@1x.png": 76,
       "Icon-App-76x76@2x.png": 152,
       "Icon-App-83.5x83.5@2x.png": 167,
       "Icon-App-1024x1024@1x.png": 1024}
MACOS = {f"app_icon_{s}.png": s
         for s in (16, 32, 64, 128, 256, 512, 1024)}
ICO_SIZES = [16, 24, 32, 48, 64, 128, 256]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"{path.relative_to(ROOT)}  {len(data)} bytes")


def verify_png(path, size):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path}: not a PNG"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (size, size), f"{path}: {w}x{h}, want {size}x{size}"


def main():
    res = ROOT / "app/android/app/src/main/res"
    for folder, size in ANDROID.items():
        path = res / folder / "ic_launcher.png"
        write(path, icon_png(size, rounded=True))
        verify_png(path, size)

    ios = ROOT / "app/ios/Runner/Assets.xcassets/AppIcon.appiconset"
    for name, size in IOS.items():
        write(ios / name, icon_png(size, rounded=False))
        verify_png(ios / name, size)

    macos = ROOT / "app/macos/Runner/Assets.xcassets/AppIcon.appiconset"
    for name, size in MACOS.items():
        write(macos / name, icon_png(size, rounded=True))
        verify_png(macos / name, size)

    ico = ROOT / "app/windows/runner/resources/app_icon.ico"
    write(ico, ico_bytes(ICO_SIZES))
    data = ico.read_bytes()
    reserved, kind, count = struct.unpack("<HHH", data[:6])
    assert (reserved, kind, count) == (0, 1, len(ICO_SIZES)), "bad .ico"
    for i, size in enumerate(ICO_SIZES):
        entry = data[6 + 16 * i:6 + 16 * (i + 1)]
        w, h = entry[0] or 256, entry[1] or 256
        length, offset = struct.unpack("<II", entry[8:16])
        assert (w, h) == (size, size), f".ico entry {i}: {w}x{h}"
        assert data[offset:offset + 8] == b"\x89PNG\r\n\x1a\n", \
            f".ico entry {i}: embedded image is not PNG"
        assert offset + length <= len(data), f".ico entry {i}: truncated"

    print(f"OK: {len(ANDROID) + len(IOS) + len(MACOS)} PNGs + 1 ICO "
          f"({len(ICO_SIZES)} sizes), all dimensions verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
