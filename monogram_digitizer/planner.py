"""Layers -> ordered stitch plan.

For every region: measure its width, choose running / satin / tatami, add
underlay and pull compensation, then order everything to minimise travel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from . import stitches as st
from .config import Settings
from .layers import Layer
from .threads import Thread


# An empty run in a block means "trim here": the next move must not be sewn,
# because a travel stitch would show across open fabric.
TRIM: st.Run = []


def _guard_travel(runs: list[st.Run], geom, tol: float = 0.25) -> list[st.Run]:
    """Insert TRIM markers where the straight move between runs leaves ``geom``."""
    safe = geom.buffer(tol)
    out: list[st.Run] = []
    for r in runs:
        if out and out[-1] and math.dist(out[-1][-1], r[0]) > 0.4 \
                and not safe.contains(LineString([out[-1][-1], r[0]])):
            out.append(TRIM)
        out.append(r)
    return out


@dataclass
class ColorBlock:
    thread: Thread
    runs: list[st.Run] = field(default_factory=list)
    kinds: dict[str, int] = field(default_factory=dict)  # stitch-type usage, for the report
    trim_distance: float | None = None  # override: photo layers trim sooner to hide connectors


# ---------------------------------------------------------------- raster -> vector
def mask_to_polygons(mask: np.ndarray, ppm: float, origin: tuple[float, float],
                     simplify_mm: float = 0.06) -> list[Polygon]:
    contours, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    ox, oy = origin

    def to_mm(c):
        c = c.reshape(-1, 2).astype(float)
        return [((x + 0.5) / ppm + ox, (y + 0.5) / ppm + oy) for x, y in c]

    polys = []
    for i, h in enumerate(hier):
        if h[3] != -1 or len(contours[i]) < 3:
            continue
        holes, child = [], h[2]
        while child != -1:
            if len(contours[child]) >= 3:
                holes.append(to_mm(contours[child]))
            child = hier[child][0]
        p = Polygon(to_mm(contours[i]), holes).buffer(0)
        polys.extend(st.polygons_of(p.simplify(simplify_mm)))
    return [p for p in polys if p.area > 0]


def stroke_width_mm(mask: np.ndarray, ppm: float) -> float:
    """Mean stroke width = 2 * area / perimeter (outer edge plus holes).

    For a stroke of width w and length L: area = w*L and perimeter ~ 2*L, so
    this returns w. Unlike the maximum inscribed circle it is not fooled by
    one wide junction (where a 'B' bowl meets its stem), and unlike medial-
    axis sampling it does not under-measure big blocky shapes.
    """
    m = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    if perimeter <= 0:
        return 0.0
    return 2.0 * float(m.sum()) / perimeter / ppm


def _compactness(mask: np.ndarray) -> float:
    """4*pi*area / perimeter^2: 1 for a disc, near 0 for a thin line."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    c = max(contours, key=cv2.contourArea)
    per = cv2.arcLength(c, True)
    return float(4 * np.pi * cv2.contourArea(c) / per ** 2) if per > 0 else 0.0


def split_by_direction(mask: np.ndarray, bin_deg: float, min_piece_px: int):
    """Split a lettering region into pieces whose strokes share a direction.

    The gradient of the distance transform points across a stroke, which is
    exactly the satin stitch direction. Angles are smoothed (as doubled
    angles, so 0 and 180 deg agree), quantised into bins, and each bin's
    connected pieces are sewn with that angle. This lets an 'O' be stitched
    radially instead of with one fixed angle.
    """
    m = mask.astype(np.uint8)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    gx = cv2.Sobel(dt, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dt, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    theta = np.arctan2(gy, gx)
    sigma = max(1.5, float(dt.max()) * 1.2)
    c = cv2.GaussianBlur(mag * np.cos(2 * theta), (0, 0), sigma)
    s = cv2.GaussianBlur(mag * np.sin(2 * theta), (0, 0), sigma)
    ang = (np.degrees(0.5 * np.arctan2(s, c)) + 180.0) % 180.0
    nbins = int(round(180 / bin_deg))
    bins = np.round(ang / bin_deg).astype(int) % nbins
    labels = np.where(mask, bins, -1)

    # Merge pieces too small to sew nicely into their most common neighbour bin.
    for _ in range(2):
        changed = False
        for b in range(nbins):
            n, cc, stats, _ = cv2.connectedComponentsWithStats((labels == b).astype(np.uint8), connectivity=4)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] >= min_piece_px:
                    continue
                piece = cc == i
                ring = cv2.dilate(piece.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~piece
                neigh = labels[ring]
                neigh = neigh[(neigh >= 0) & (neigh != b)]
                if len(neigh):
                    labels[piece] = np.bincount(neigh).argmax()
                    changed = True
        if not changed:
            break

    pieces = []
    for b in range(nbins):
        sel = labels == b
        if sel.any():
            # one-pixel overlap avoids hairline gaps between neighbouring pieces
            grown = cv2.dilate(sel.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & mask
            pieces.append((grown, b * bin_deg))
    return pieces


# ---------------------------------------------------------------- ordering
def order_runs(runs: list[st.Run], start: st.Point | None) -> list[st.Run]:
    """Greedy nearest-neighbour ordering; runs may be sewn in reverse."""
    remaining = [r for r in runs if r]
    out: list[st.Run] = []
    cur = start
    while remaining:
        if cur is None:
            out.append(remaining.pop(0))
        else:
            best_i, best_d, rev = 0, float("inf"), False
            for i, r in enumerate(remaining):
                for d, is_rev in ((math.dist(cur, r[0]), False), (math.dist(cur, r[-1]), True)):
                    if d < best_d:
                        best_i, best_d, rev = i, d, is_rev
            r = remaining.pop(best_i)
            out.append(r[::-1] if rev else r)
        cur = out[-1][-1]
    return out


# ---------------------------------------------------------------- digitizing
@dataclass
class _Job:
    runs: list[st.Run]
    kind: str

    @property
    def start(self):
        return self.runs[0][0]


def _region_jobs(layer: Layer, s: Settings) -> list[_Job]:
    ppm = s.px_per_mm
    mask = layer.mask
    assert mask is not None
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    jobs: list[_Job] = []
    min_px = s.min_region_area * ppm ** 2
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_px:
            continue
        x, y, w, h = (int(v) for v in stats[i, :4])
        pad = 3
        x0, y0 = max(0, x - pad), max(0, y - pad)
        comp = cc[y0:y + h + pad, x0:x + w + pad] == i
        origin = (layer.origin_mm[0] + x0 / ppm, layer.origin_mm[1] + y0 / ppm)

        width = stroke_width_mm(comp, ppm)
        kind = layer.stitch_hint
        if kind == "auto":
            kind = "run" if width < s.run_max_width else "satin" if width <= s.satin_max_width else "fill"
            if kind == "run" and _compactness(comp) > 0.35:
                # A small dot, not a line: an outline would sew a hollow ring, so fill it.
                kind = "satin"

        polys = mask_to_polygons(comp, ppm, origin)
        if not polys:
            continue
        geom = unary_union(polys)

        if kind == "run":
            runs = st.outline_runs(geom, s.run_stitch_len)
            if s.bean_runs:
                runs = [st.bean(r) for r in runs]
            jobs.append(_Job(order_runs(runs, None), "run"))
            continue

        underlay: list[st.Run] = []
        top: list[st.Run] = []
        if kind == "satin":
            pieces = split_by_direction(comp, s.direction_bin_deg, int(1.5 * ppm ** 2))
            for piece_mask, angle in pieces:
                pg = unary_union(mask_to_polygons(piece_mask, ppm, origin))
                if pg.is_empty:
                    continue
                top += st.satin_region(pg.buffer(s.pull_comp / 2), angle, s.satin_spacing,
                                       s.max_satin_len, s.satin_split_len)
                if s.underlay and s.satin_zigzag_underlay:
                    inner = pg.buffer(-s.underlay_inset)
                    if not inner.is_empty:
                        underlay += st.satin_region(inner, angle, 2.0, s.max_satin_len, s.satin_split_len)
            if s.underlay and width >= 1.6:
                underlay = st.edge_walk(geom, s.underlay_inset, 2.0) + underlay
        else:  # fill
            angle = layer.fill_angle
            if s.underlay:
                inner = geom.buffer(-s.underlay_inset)
                if not inner.is_empty:
                    underlay = st.tatami(inner, angle + 90.0, s.fill_underlay_spacing, 3.0)
            top = st.tatami(geom.buffer(s.pull_comp / 2), angle, s.fill_spacing, s.fill_stitch_len)

        ordered_under = order_runs(underlay, None)
        ordered_top = order_runs(top, ordered_under[-1][-1] if ordered_under else None)
        runs = _guard_travel(ordered_under + ordered_top, geom.buffer(s.pull_comp / 2))
        if runs:
            jobs.append(_Job(runs, kind))
    return jobs


def _column_job(layer: Layer, s: Settings) -> _Job:
    width = layer.column_width + s.pull_comp
    runs = []
    if s.underlay:
        runs += st.column_underlay(layer.path, layer.column_width - 2 * s.underlay_inset,
                                   s.satin_zigzag_underlay, layer.closed)
    runs.append(st.column(layer.path, width, s.satin_spacing, layer.closed))
    return _Job([r for r in runs if r], "satin")


def plan(layers: list[Layer], s: Settings) -> list[ColorBlock]:
    blocks: list[ColorBlock] = []
    cur: st.Point | None = None
    for layer in layers:
        jobs = [_column_job(layer, s)] if layer.is_column else _region_jobs(layer, s)
        jobs = [j for j in jobs if j.runs]
        if not jobs:
            continue
        if blocks and blocks[-1].thread == layer.thread:
            block = blocks[-1]
        else:
            block = ColorBlock(layer.thread)
            blocks.append(block)
        # Order regions nearest-first from where the needle currently is.
        while jobs:
            i = 0 if cur is None else min(range(len(jobs)), key=lambda k: math.dist(cur, jobs[k].start))
            job = jobs.pop(i)
            if block.runs:
                block.runs.append(TRIM)  # separate shapes: never sew a connector across the gap
            block.runs.extend(job.runs)
            block.kinds[job.kind] = block.kinds.get(job.kind, 0) + 1
            cur = job.runs[-1][-1]
    return blocks
