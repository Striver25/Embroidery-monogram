"""Stitch generators. Geometry in mm, y axis pointing down (image convention).

A "run" is a list of (x, y) needle penetrations sewn consecutively.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

Point = tuple[float, float]
Run = list[Point]


# ---------------------------------------------------------------- helpers
def _rotate_pts(pts: list[Point], angle_deg: float) -> list[Point]:
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return [(x * c - y * s, x * s + y * c) for x, y in pts]


def polygons_of(geom: BaseGeometry) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]


def _row_segments(geom: BaseGeometry) -> list[tuple[float, float]]:
    segs = []
    parts = getattr(geom, "geoms", [geom])
    for g in parts:
        if isinstance(g, LineString) and g.length > 1e-6:
            xs = [c[0] for c in g.coords]
            segs.append((min(xs), max(xs)))
        elif hasattr(g, "geoms"):
            segs.extend(_row_segments(g))
    return sorted(segs)


def scan_blocks(poly: BaseGeometry, angle_deg: float, spacing: float):
    """Scan ``poly`` with lines along ``angle_deg``; group the hits into blocks.

    Returns blocks in the rotated frame; each block is a list of (y, x0, x1)
    with consecutive rows, so it can be sewn back and forth without jumps.
    """
    rot = affinity.rotate(poly, -angle_deg, origin=(0, 0))
    if rot.is_empty:
        return []
    minx, miny, maxx, maxy = rot.bounds
    ys = np.arange(miny + spacing / 2, maxy, spacing)
    if len(ys) == 0:
        ys = np.array([(miny + maxy) / 2])
    coords = np.zeros((len(ys), 2, 2))
    coords[:, 0, 0], coords[:, 1, 0] = minx - 1, maxx + 1
    coords[:, :, 1] = ys[:, None]
    shapely.prepare(rot)
    hits = shapely.intersection(shapely.linestrings(coords), rot)

    blocks: list[list[tuple[float, float, float]]] = []
    open_blocks: list[int] = []
    for y, g in zip(ys, hits):
        segs = _row_segments(g)
        used: set[int] = set()
        nxt: list[int] = []
        for x0, x1 in segs:
            match = None
            for bi in open_blocks:
                if bi in used:
                    continue
                _, a0, a1 = blocks[bi][-1]
                if a0 < x1 and x0 < a1:
                    match = bi
                    break
            if match is None:
                blocks.append([])
                match = len(blocks) - 1
            blocks[match].append((float(y), x0, x1))
            used.add(match)
            nxt.append(match)
        open_blocks = nxt
    return blocks


# ---------------------------------------------------------------- tatami fill
def tatami(poly: BaseGeometry, angle_deg: float, spacing: float, stitch_len: float,
           end_margin: float = 0.25) -> list[Run]:
    """Rows of evenly spaced stitches; penetrations staggered by 1/3 per row
    (brick pattern) so no visible lines form in the fill."""
    runs = []
    for block in scan_blocks(poly, angle_deg, spacing):
        pts: Run = []
        for i, (y, x0, x1) in enumerate(block):
            row = round(y / spacing)
            phase = (row % 3) * stitch_len / 3.0
            first = math.ceil((x0 + end_margin * 2 - phase) / stitch_len)
            inner = [k * stitch_len + phase for k in range(first, int(math.floor((x1 - phase) / stitch_len)) + 1)]
            inner = [x for x in inner if x0 + end_margin * 2 < x < x1 - end_margin * 2]
            xs = [x0 + end_margin] + inner + [x1 - end_margin] if x1 - x0 > 2 * end_margin else [(x0 + x1) / 2]
            if i % 2:
                xs.reverse()
            pts.extend((x, y) for x in xs)
        runs.append(_rotate_pts(pts, angle_deg))
    return runs


# ---------------------------------------------------------------- satin
def satin_region(poly: BaseGeometry, angle_deg: float, spacing: float, max_len: float,
                 split_len: float) -> list[Run]:
    """Satin across a region: each stitch spans the shape edge to edge.

    ``spacing`` is the distance between penetrations on the same edge; rows
    are therefore spacing/2 apart and alternate sides (zig-zag). Stitches
    longer than ``max_len`` are split ("split satin") with staggered points.
    """
    runs = []
    for block in scan_blocks(poly, angle_deg, spacing / 2):
        pts: Run = []
        prev = None
        for i, (y, x0, x1) in enumerate(block):
            cur = (x0, y) if i % 2 == 0 else (x1, y)
            if prev is not None:
                span = math.dist(prev, cur)
                if span > max_len:
                    n = math.ceil(span / split_len)
                    # Alternate rows put the split points half a step apart so the
                    # penetrations don't line up into a visible groove.
                    ts = [j / n for j in range(1, n)] if (i // 2) % 2 == 0 \
                        else [(j - 0.5) / n for j in range(1, n + 1)]
                    for t in ts:
                        pts.append((prev[0] + (cur[0] - prev[0]) * t, prev[1] + (cur[1] - prev[1]) * t))
            pts.append(cur)
            prev = cur
        runs.append(_rotate_pts(pts, angle_deg))
    return runs


def best_satin_angle(poly: BaseGeometry, step_deg: float = 15.0) -> float:
    """The direction that gives the shortest stitches (i.e. across the stroke)."""
    best, best_score = 0.0, float("inf")
    for a in np.arange(0, 180, step_deg):
        score = 0.0
        for block in scan_blocks(poly, float(a), 0.5):
            score += sum((x1 - x0) ** 2 for _, x0, x1 in block)
        if score < best_score:
            best, best_score = float(a), score
    return best


# ---------------------------------------------------------------- running stitch
def resample(coords, step: float, closed: bool) -> Run:
    line = LineString(list(coords) + ([coords[0]] if closed else []))
    if line.length == 0:
        return []
    n = max(1, math.ceil(line.length / step))
    return [tuple(line.interpolate(line.length * i / n).coords[0]) for i in range(n + 1)]


def bean(run: Run) -> Run:
    """Triple running stitch: forward, back, forward over every stitch."""
    out: Run = run[:1]
    for a, b in zip(run, run[1:]):
        out.extend([b, a, b])
    return out


def outline_runs(poly: BaseGeometry, step: float) -> list[Run]:
    runs = []
    for p in polygons_of(poly):
        runs.append(resample(list(p.exterior.coords)[:-1], step, closed=True))
        for hole in p.interiors:
            runs.append(resample(list(hole.coords)[:-1], step, closed=True))
    return [r for r in runs if len(r) > 1]


def edge_walk(poly: BaseGeometry, inset: float, step: float) -> list[Run]:
    shrunk = poly.buffer(-inset)
    return outline_runs(shrunk, step) if not shrunk.is_empty else []


# ---------------------------------------------------------------- satin column along a path
def _path_normals(pts: np.ndarray, closed: bool) -> np.ndarray:
    if closed:
        prev, nxt = np.roll(pts, 1, axis=0), np.roll(pts, -1, axis=0)
    else:
        prev = np.vstack([pts[:1], pts[:-1]])
        nxt = np.vstack([pts[1:], pts[-1:]])
    t = nxt - prev
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.stack([-t[:, 1], t[:, 0]], axis=1)


def column(path: list[Point], width: float, spacing: float, closed: bool) -> Run:
    """Satin column: zig-zag perpendicular to the path, ``width`` wide."""
    samples = np.array(resample(path, spacing / 2, closed))
    if closed:
        samples = samples[:-1]
    if len(samples) < 2:
        return []
    normals = _path_normals(samples, closed)
    sign = np.where(np.arange(len(samples)) % 2 == 0, 1.0, -1.0)[:, None]
    pts = samples + normals * sign * (width / 2)
    run = [tuple(p) for p in pts]
    if closed:
        run.append(run[0])
    return run


def column_underlay(path: list[Point], width: float, zigzag: bool, closed: bool) -> list[Run]:
    runs = [resample(path, 2.0, closed)]
    if zigzag and width > 1.5:
        runs.append(column(path, width * 0.6, 2.0, closed))
    return runs
