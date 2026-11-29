"""Monogram lettering and frames.

Layouts
  single  - one initial
  three   - classic three-letter monogram. Enter initials in name order
            (First, Middle, Last, e.g. "AJB" for Anna J. Brown); they are
            sewn First - LAST - Middle with the surname initial larger.
  text    - a line of text (names, short words)

Frames are generated as true satin columns along a centre path (stitches
always run across the border), not traced from pixels.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon, box

from .layers import Layer
from .threads import Thread

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    "/Library/Fonts/Times New Roman Bold.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "C:/Windows/Fonts/timesbd.ttf",
    "C:/Windows/Fonts/georgiab.ttf",
]
LAYOUTS = ("single", "three", "text")
FRAMES = ("none", "circle", "diamond", "square")


def find_font(path: str | None = None) -> str:
    if path:
        if not Path(path).exists():
            raise FileNotFoundError(f"Font not found: {path}")
        return path
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return p
    raise FileNotFoundError("No serif font found. Pass a .ttf/.otf file with --font.")


def _glyph_mask(text: str, cap_px: float, font_path: str) -> np.ndarray:
    probe = ImageFont.truetype(font_path, 200)
    l, t, r, b = probe.getbbox("H")
    size = max(4, round(200 * cap_px / (b - t)))
    font = ImageFont.truetype(font_path, size)
    l, t, r, b = font.getbbox(text)
    pad = 4
    img = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), 0)
    ImageDraw.Draw(img).text((pad - l, pad - t), text, font=font, fill=255)
    arr = np.array(img) > 127
    ys, xs = np.nonzero(arr)
    if len(xs) == 0:
        return np.zeros((1, 1), bool)
    return arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _hstack(masks: list[np.ndarray], gap_px: int, valign: str = "center") -> np.ndarray:
    h = max(m.shape[0] for m in masks)
    w = sum(m.shape[1] for m in masks) + gap_px * (len(masks) - 1)
    out = np.zeros((h, w), bool)
    x = 0
    for m in masks:
        y = (h - m.shape[0]) // 2 if valign == "center" else h - m.shape[0]
        out[y:y + m.shape[0], x:x + m.shape[1]] = m
        x += m.shape[1] + gap_px
    return out


def monogram_layer(text: str, thread: Thread, layout: str, letter_height_mm: float,
                   px_per_mm: float, font_path: str | None = None,
                   spacing_mm: float = 1.5) -> Layer:
    text = text.strip()
    if not text:
        raise ValueError("Monogram text is empty.")
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown layout '{layout}'. Choose from: {', '.join(LAYOUTS)}")
    font = find_font(font_path)
    cap = letter_height_mm * px_per_mm
    gap = round(spacing_mm * px_per_mm)

    if layout == "single":
        mask = _glyph_mask(text[0].upper(), cap, font)
    elif layout == "three":
        letters = [c for c in text.upper() if not c.isspace()]
        if len(letters) != 3:
            raise ValueError("The 'three' layout needs exactly 3 initials (First, Middle, Last).")
        first, middle, last = letters
        side = cap * 0.72
        mask = _hstack([_glyph_mask(first, side, font), _glyph_mask(last, cap, font),
                        _glyph_mask(middle, side, font)], gap)
    else:
        mask = _glyph_mask(text, cap, font)
    return Layer(name="monogram", thread=thread, mask=mask, stitch_hint="auto")


def frame_layer(content_bounds: tuple[float, float, float, float], shape: str, thread: Thread,
                width_mm: float = 2.5, margin_mm: float = 3.0) -> Layer | None:
    """A satin border around content_bounds (minx, miny, maxx, maxy) in mm."""
    if shape == "none":
        return None
    if shape not in FRAMES:
        raise ValueError(f"Unknown frame '{shape}'. Choose from: {', '.join(FRAMES)}")
    x0, y0, x1, y1 = content_bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = (x1 - x0) / 2, (y1 - y0) / 2
    off = margin_mm + width_mm / 2  # centre-line distance from content

    if shape == "circle":
        r = math.hypot(hw, hh) + off
        n = max(64, int(2 * math.pi * r / 0.5))
        path = [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n))
                for i in range(n)]
    else:
        if shape == "diamond":
            a = hw + hh + off * math.sqrt(2)
            poly = Polygon([(cx, cy - a), (cx + a, cy), (cx, cy + a), (cx - a, cy)])
        else:
            poly = box(x0 - off, y0 - off, x1 + off, y1 + off)
        # Round the corners so the satin column turns smoothly.
        r = width_mm
        poly = poly.buffer(-r, join_style="mitre").buffer(r, quad_segs=8)
        path = list(poly.exterior.coords)[:-1]
    return Layer(name=f"frame-{shape}", thread=thread, path=path, column_width=width_mm, closed=True)
