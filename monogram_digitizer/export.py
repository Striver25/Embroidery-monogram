"""Stitch plan -> machine file, preview images and production report."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pyembroidery as pe
from PIL import Image, ImageDraw

from .config import Settings
from .planner import ColorBlock

UNITS_PER_MM = 10.0  # pyembroidery works in 0.1 mm


def _clean(run, min_len):
    out = [run[0]]
    for p in run[1:]:
        if math.dist(out[-1], p) >= min_len:
            out.append(p)
    if len(out) == 1 and len(run) > 1:
        out.append(run[-1])
    return out


def _split(a, b, max_len):
    d = math.dist(a, b)
    n = max(1, math.ceil(d / max_len))
    return [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]


def _tie(at, toward, length):
    d = math.dist(at, toward)
    if d < 1e-6:
        return [at, at]
    ux, uy = (toward[0] - at[0]) / d, (toward[1] - at[1]) / d
    l = min(length, d)
    mid = (at[0] + ux * l, at[1] + uy * l)
    return [mid, at, mid, at]


def build_pattern(blocks: list[ColorBlock], s: Settings) -> pe.EmbPattern:
    """Centre the design on the hoop origin and emit stitch/jump/trim/colour commands."""
    allpts = np.array([p for b in blocks for r in b.runs for p in r])
    cx, cy = (allpts.min(axis=0) + allpts.max(axis=0)) / 2
    pattern = pe.EmbPattern()

    def stitch(p):
        pattern.add_stitch_absolute(pe.STITCH, (p[0] - cx) * UNITS_PER_MM, (p[1] - cy) * UNITS_PER_MM)

    def jump(p):
        pattern.add_stitch_absolute(pe.JUMP, (p[0] - cx) * UNITS_PER_MM, (p[1] - cy) * UNITS_PER_MM)

    for bi, block in enumerate(blocks):
        t = pe.EmbThread()
        t.set_hex_color(block.thread.hex)
        t.description = block.thread.name
        t.catalog_number = block.thread.code
        pattern.add_thread(t)
        if bi > 0:
            pattern.color_change()

        runs = [_clean(r, s.min_stitch_len) for r in block.runs if len(r) > 0]
        last = None
        for ri, run in enumerate(runs):
            start = run[0]
            if last is None or math.dist(last, start) > s.trim_distance:
                if last is not None:
                    pattern.trim()
                jump(start)
                stitch(start)
                for p in _tie(start, run[1] if len(run) > 1 else start, s.tie_len):
                    stitch(p)
            else:
                for p in _split(last, start, s.max_stitch_len):
                    stitch(p)
            prev = start
            for p in run[1:]:
                for q in _split(prev, p, s.max_stitch_len):
                    stitch(q)
                prev = p
            nxt = runs[ri + 1][0] if ri + 1 < len(runs) else None
            if nxt is None or math.dist(prev, nxt) > s.trim_distance:
                for p in _tie(prev, run[-2] if len(run) > 1 else prev, s.tie_len):
                    stitch(p)
            last = prev
        pattern.trim()
    pattern.end()
    return pattern


def write_files(pattern: pe.EmbPattern, out_dir: Path, basename: str, formats: list[str]) -> dict[str, str]:
    out = {}
    for fmt in formats:
        path = out_dir / f"{basename}.{fmt}"
        pe.write(pattern, str(path))
        out[fmt] = str(path)
    return out


def _segments(pattern: pe.EmbPattern):
    """Yield (thread_index, (x0,y0), (x1,y1)) for every sewn stitch, in mm."""
    color, prev = 0, None
    for x, y, cmd in pattern.stitches:
        cmd &= pe.COMMAND_MASK
        p = (x / UNITS_PER_MM, y / UNITS_PER_MM)
        if cmd == pe.STITCH:
            if prev is not None:
                yield color, prev, p
            prev = p
        elif cmd == pe.COLOR_CHANGE:
            color += 1
            prev = None
        elif cmd in (pe.JUMP, pe.TRIM):
            prev = p if cmd == pe.JUMP else None
        elif cmd == pe.END:
            break


def stats(pattern: pe.EmbPattern, blocks: list[ColorBlock], s: Settings) -> dict:
    lengths = [0.0] * len(blocks)
    counts = [0] * len(blocks)
    longest = 0.0
    for c, a, b in _segments(pattern):
        d = math.dist(a, b)
        lengths[c] += d
        counts[c] += 1
        longest = max(longest, d)
    x0, y0, x1, y1 = pattern.bounds()
    total = pattern.count_stitch_commands(pe.STITCH)
    return {
        "size_mm": [round(float(x1 - x0) / UNITS_PER_MM, 1), round(float(y1 - y0) / UNITS_PER_MM, 1)],
        "stitch_count": total,
        "trims": pattern.count_stitch_commands(pe.TRIM),
        "color_changes": max(0, len(blocks) - 1),
        "longest_stitch_mm": round(float(longest), 2),
        "estimated_minutes": round(total / s.stitches_per_minute + 0.3 * len(blocks), 1),
        "colors": [
            {"sequence": i + 1, "code": b.thread.code, "name": b.thread.name, "hex": b.thread.hex,
             "stitches": counts[i],
             # ~1.15 x sewn length for the top thread (take-up through the fabric)
             "thread_m": round(lengths[i] * 1.15 / 1000, 1),
             "stitch_types": b.kinds}
            for i, b in enumerate(blocks)
        ],
    }


def render_preview(pattern: pe.EmbPattern, blocks: list[ColorBlock], path: Path,
                   scale: float = 8.0, fabric_hex: str = "#E9E6E1") -> None:
    x0, y0, x1, y1 = (v / UNITS_PER_MM for v in pattern.bounds())
    margin = 4.0
    w, h = int((x1 - x0 + 2 * margin) * scale), int((y1 - y0 + 2 * margin) * scale)
    img = Image.new("RGB", (max(w, 1), max(h, 1)), fabric_hex)
    draw = ImageDraw.Draw(img)
    rgb = [b.thread.rgb for b in blocks]
    tw = max(2, int(0.38 * scale))

    def px(p):
        return ((p[0] - x0 + margin) * scale, (p[1] - y0 + margin) * scale)

    for c, a, b in _segments(pattern):
        base = rgb[min(c, len(rgb) - 1)]
        dark = tuple(int(v * 0.62) for v in base)
        light = tuple(min(255, int(v + (255 - v) * 0.35)) for v in base)
        pa, pb = px(a), px(b)
        draw.line([pa, pb], fill=dark, width=tw + 1)
        draw.line([pa, pb], fill=base, width=tw)
        draw.line([pa, pb], fill=light, width=1)  # thread sheen
    img.save(path)


def density_map(pattern: pe.EmbPattern, path: Path, s: Settings, scale: int = 8) -> dict:
    """Thread coverage in mm of thread per mm^2 of fabric (1 mm cells, lightly smoothed).

    One satin layer at 0.4 mm spacing is ~5 mm/mm^2, tatami ~2.5. Values above
    ``Settings.density_warn`` mean stacked layers that can pucker the fabric,
    make the design stiff, or break needles.
    """
    samples, weights = [], []
    for _, a, b in _segments(pattern):
        d = math.dist(a, b)
        n = max(1, int(d / 0.25))
        t = (np.arange(n) + 0.5) / n
        samples.append(np.column_stack([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]))
        weights.append(np.full(n, d / n))
    if not samples:
        return {"max_mm_per_mm2": 0.0, "hotspot_mm2": 0}
    pts, w = np.vstack(samples), np.concatenate(weights)
    x0, y0 = np.floor(pts.min(axis=0)) - 2
    nx, ny = int(np.ceil(pts[:, 0].max() - x0)) + 2, int(np.ceil(pts[:, 1].max() - y0)) + 2
    H, _, _ = np.histogram2d(pts[:, 1], pts[:, 0], bins=[ny, nx],
                             range=[[y0, y0 + ny], [x0, x0 + nx]], weights=w)
    H = cv2.GaussianBlur(H.astype(np.float32), (0, 0), 0.7)
    ratio = np.clip(H / s.density_warn, 0, 1.5) / 1.5
    img = np.full(H.shape + (3,), 245, np.uint8)
    used = H > 0.3
    # green (normal) -> amber -> red (over the warning level)
    r = np.clip(ratio * 1.8, 0, 1) * 215 + 25
    g = (1 - np.clip(ratio * 1.8 - 0.9, 0, 1)) * 170 + 35
    b = 70 * (1 - ratio)
    img[used] = np.stack([r, g, b], axis=-1)[used].astype(np.uint8)
    Image.fromarray(img).resize((nx * scale, ny * scale), Image.NEAREST).save(path)
    return {"max_mm_per_mm2": round(float(H.max()), 1), "hotspot_mm2": int((H > s.density_warn).sum())}
