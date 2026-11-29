"""Photo-realistic stitching ("photo stitch").

Flat colour regions make a photo look like a poster. Instead, this module
blends thread colours optically, the way printing blends ink dots:

1. Enhance the photo (local contrast, a touch of sharpening).
2. Pick N thread colours that span the photo's tones (always including a
   near-darkest and near-lightest thread).
3. For every point, express its colour as a mix of the best *pair* of
   threads (e.g. 70 % Skin Medium + 30 % Brown). This gives each thread a
   smooth coverage map from 0 to 1.
4. Sew each thread as a layer of parallel rows at its own angle. Row
   density follows the coverage map: at 100 % every row is sewn, at 50 %
   every other row, and so on (ordered dithering across rows, so rows stay
   long and trims stay few). Layers go light -> dark so shadows and fine
   detail end on top.
5. Optionally, a fine running-stitch detail pass on strong dark edges
   (eyes, lips, outlines) in the darkest thread.

If the fabric colour is allowed to show, it acts as a free "thread": the
highlights are left unstitched, which looks natural and saves stitches.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Settings
from .planner import ColorBlock, order_runs
from .threads import Thread, ThreadMatcher, hex_to_rgb, rgb_to_lab

GRID_PX_PER_MM = 5.0          # resolution of the coverage maps (0.2 mm)
ROW_PERIOD = 8                # tone steps of 1/8 across neighbouring rows
_DITHER = np.array([0, 4, 2, 6, 1, 5, 3, 7])  # bit-reversed: spreads each tone's rows evenly
SHAPES = ("rectangle", "oval", "circle", "cutout")


@dataclass
class PhotoOptions:
    width_mm: float = 80.0
    colors: int = 8
    shape: str = "oval"            # rectangle | oval | circle | cutout (remove background)
    fabric_hex: str | None = None   # let the fabric show through as a colour
    detail: bool = False            # extra running-stitch lines on strong dark edges
    contrast: float = 2.0           # CLAHE clip limit; 0 disables
    angle: float = 0.0              # stitch row direction (0 = horizontal)
    row_spacing: float | None = None
    stitch_len: float = 2.2


# ---------------------------------------------------------------- image prep
def _enhance(rgb: np.ndarray, clip: float) -> np.ndarray:
    if clip <= 0:
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    blur = cv2.GaussianBlur(out, (0, 0), 1.2)
    return cv2.addWeighted(out, 1.35, blur, -0.35, 0)  # gentle unsharp mask


def _shape_mask(h: int, w: int, shape: str, rgba: np.ndarray | None = None) -> np.ndarray:
    if shape == "rectangle":
        return np.ones((h, w), bool)
    if shape in ("oval", "circle"):
        m = np.zeros((h, w), np.uint8)
        if shape == "circle":
            r = min(h, w) // 2 - 1
            cv2.circle(m, (w // 2, h // 2), r, 1, -1)
        else:
            cv2.ellipse(m, (w // 2, h // 2), (w // 2 - 1, h // 2 - 1), 0, 0, 360, 1, -1)
        return m.astype(bool)
    if shape == "cutout":
        from .imaging import foreground_mask
        mask, _ = foreground_mask(rgba)
        return mask
    raise ValueError(f"Unknown photo shape '{shape}'. Choose from: {', '.join(SHAPES)}")


def prepare_photo(rgba: np.ndarray, opt: PhotoOptions):
    """Return (rgb, mask) on the coverage grid (GRID_PX_PER_MM)."""
    if opt.shape == "circle":  # square-crop around the centre first
        h, w = rgba.shape[:2]
        s = min(h, w)
        rgba = rgba[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    h, w = rgba.shape[:2]
    full_mask = _shape_mask(h, w, opt.shape, rgba)
    ys, xs = np.nonzero(full_mask)
    if len(xs) == 0:
        raise ValueError("No photo content found.")
    rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    full_mask = full_mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    nw = max(8, round(opt.width_mm * GRID_PX_PER_MM))
    nh = max(8, round(rgba.shape[0] * nw / rgba.shape[1]))
    interp = cv2.INTER_AREA if nw < rgba.shape[1] else cv2.INTER_CUBIC
    rgb = cv2.resize(np.ascontiguousarray(rgba[..., :3]), (nw, nh), interpolation=interp)
    mask = cv2.resize(full_mask.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA) > 0.5
    return _enhance(rgb, opt.contrast), mask


# ---------------------------------------------------------------- palette + mixing
def _best_pairs(P: np.ndarray, C: np.ndarray):
    """For each Lab pixel in P, the best mix of two colours from C.

    Returns (err, i, j, t): pixel ~ (1-t)*C[i] + t*C[j].
    """
    n, k = len(P), len(C)
    best_err = np.full(n, np.inf)
    bi = np.zeros(n, int)
    bj = np.zeros(n, int)
    bt = np.zeros(n)
    for i in range(k):
        for j in range(i, k):
            d = C[j] - C[i]
            dd = float(d @ d)
            t = np.zeros(n) if dd < 1e-9 else np.clip(((P - C[i]) @ d) / dd, 0, 1)
            err = np.linalg.norm(P - (C[i] + t[:, None] * d), axis=1)
            # Mixing very different threads (orange + blue = grey) is optically
            # right but looks speckled up close: penalise by how far apart they are.
            err += (1.5 + 0.22 * math.sqrt(dd)) * np.minimum(t, 1 - t)
            better = err < best_err
            best_err[better], bi[better], bj[better], bt[better] = err[better], i, j, t[better]
    return best_err, bi, bj, bt


def choose_palette(rgb: np.ndarray, mask: np.ndarray, n: int, matcher: ThreadMatcher,
                   fabric: Thread | None) -> list[Thread]:
    """Greedy: start from the darkest and lightest threads, then keep adding
    the thread that most reduces the picture's colour error when mixed."""
    lab = rgb_to_lab(rgb[mask]).astype(np.float64)
    rng = np.random.default_rng(5)
    P = lab[rng.choice(len(lab), size=min(4000, len(lab)), replace=False)]
    pal = matcher.palette
    pal_lab = rgb_to_lab(np.array([t.rgb for t in pal])).astype(np.float64)
    fixed = [rgb_to_lab(np.array([fabric.rgb]))[0].astype(np.float64)] if fabric else []

    def nearest_idx(c):
        return int(np.argmin(np.linalg.norm(pal_lab - c, axis=1)))

    L = P[:, 0]
    chosen: list[int] = []
    for c in (P[L <= np.percentile(L, 2)].mean(axis=0), P[L >= np.percentile(L, 98)].mean(axis=0)):
        i = nearest_idx(c)
        if i not in chosen and (fabric is None or pal[i].hex.lower() != fabric.hex.lower()):
            chosen.append(i)
    chosen = chosen[:n]
    while len(chosen) < n:
        best_i, best_err = None, np.inf
        for cand in range(len(pal)):
            if cand in chosen:
                continue
            C = np.array([pal_lab[i] for i in chosen + [cand]] + fixed)
            err = float(_best_pairs(P, C)[0].mean())
            if err < best_err:
                best_i, best_err = cand, err
        if best_i is None:
            break
        chosen.append(best_i)
    return [pal[i] for i in chosen]


def coverage_maps(rgb: np.ndarray, mask: np.ndarray, threads: list[Thread],
                  fabric: Thread | None) -> np.ndarray:
    """(k, H, W) coverage per thread; each pixel is a mix of its best thread pair.

    If ``fabric`` is given it joins the mix as an unstitched colour, so its
    share is simply left out of the returned maps.
    """
    colours = threads + ([fabric] if fabric else [])
    C = rgb_to_lab(np.array([t.rgb for t in colours])).astype(np.float64)
    P = rgb_to_lab(rgb[mask]).astype(np.float64)
    _, i, j, t = _best_pairs(P, C)
    k = len(colours)
    maps = np.zeros((k,) + mask.shape, np.float32)
    ys, xs = np.nonzero(mask)
    np.add.at(maps, (i, ys, xs), (1 - t).astype(np.float32))
    np.add.at(maps, (j, ys, xs), t.astype(np.float32))
    # Light smoothing: removes single-pixel noise without blurring features.
    for c in range(k):
        maps[c] = cv2.GaussianBlur(maps[c], (0, 0), 1.3) * mask
    total = maps.sum(axis=0)
    maps /= np.maximum(total, 1e-6)
    return maps[:len(threads)]


# ---------------------------------------------------------------- stitching
def _sample(map_: np.ndarray, xs_mm: np.ndarray, ys_mm: np.ndarray) -> np.ndarray:
    mx = (xs_mm * GRID_PX_PER_MM - 0.5).astype(np.float32)
    my = (ys_mm * GRID_PX_PER_MM - 0.5).astype(np.float32)
    return cv2.remap(map_, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def layer_rows(lo: np.ndarray, hi: np.ndarray, angle: float, spacing: float, step: float = 0.2,
               min_seg: float = 1.0, bridge: float = 0.8):
    """Row segments for one thread on the shared row grid, in the rotated frame.

    Threads are stacked into cumulative bands [lo, hi) per point. Row r has a
    dither threshold; the thread owning that threshold at a point sews that
    point. Every row is therefore covered exactly once (one even layer of
    thread), and a thread with 3/8 coverage gets 3 of every 8 rows.
    """
    h, w = lo.shape
    W, H = w / GRID_PX_PER_MM, h / GRID_PX_PER_MM
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    corners = np.array([(0, 0), (W, 0), (0, H), (W, H)])
    xr = corners[:, 0] * ca + corners[:, 1] * sa
    yr = -corners[:, 0] * sa + corners[:, 1] * ca
    xs_r = np.arange(xr.min(), xr.max() + step, step)
    rows = []
    for y_r in np.arange(yr.min() + spacing / 2, yr.max(), spacing):
        r = int(round((y_r - spacing / 2) / spacing))  # global row index: same grid for every thread
        thr = (_DITHER[r % ROW_PERIOD] + 0.5) / ROW_PERIOD
        X = (xs_r * ca - y_r * sa).reshape(1, -1)
        Y = (xs_r * sa + y_r * ca).reshape(1, -1)
        on = (_sample(lo, X, Y).ravel() <= thr) & (_sample(hi, X, Y).ravel() > thr)
        if not on.any():
            continue
        idx = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
        segs = [(xs_r[s0], xs_r[e - 1] + step) for s0, e in zip(idx[::2], idx[1::2])]
        merged = []
        for sg in segs:
            if merged and sg[0] - merged[-1][1] <= bridge:
                merged[-1] = (merged[-1][0], sg[1])
            else:
                merged.append(sg)
        merged = [sg for sg in merged if sg[1] - sg[0] >= min_seg]
        if merged:
            rows.append((float(y_r), merged))
    return rows


def rows_to_runs(rows, angle: float, spacing: float, stitch_len: float, max_row_gap: int = ROW_PERIOD,
                 max_connect: float = 1.3):
    """Chain overlapping segments of nearby rows into serpentine runs."""
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    blocks: list[list[tuple[float, float, float]]] = []
    open_: list[int] = []
    for y, segs in rows:
        used, nxt = set(), []
        for x0, x1 in segs:
            match = None
            for bi in open_:
                if bi in used:
                    continue
                py, a0, a1 = blocks[bi][-1]
                if y - py <= max_row_gap * spacing + 1e-6 and a0 < x1 and x0 < a1:
                    match = bi
                    break
            if match is None:
                blocks.append([])
                match = len(blocks) - 1
            blocks[match].append((y, x0, x1))
            used.add(match)
            nxt.append(match)
        # keep blocks that might continue after a skipped (dithered-off) row
        open_ = nxt + [b for b in open_ if b not in used and y - blocks[b][-1][0] < max_row_gap * spacing]
    runs = []
    for block in blocks:
        pts: list = []
        forward = True
        for y, x0, x1 in block:
            row = round(y / spacing)
            phase = (row % 3) * stitch_len / 3.0
            first = math.ceil((x0 + 0.3 - phase) / stitch_len)
            inner = [kk * stitch_len + phase for kk in range(first, int(math.floor((x1 - 0.3 - phase) / stitch_len)) + 1)]
            xs = [x0] + inner + [x1]
            if not forward:
                xs.reverse()
            row_pts = [(x, y) for x in xs]
            # The move from the previous row would be a visible diagonal if
            # long: start a new run (trimmed/jumped) instead.
            if pts and math.dist(pts[-1], row_pts[0]) > max_connect:
                if math.dist(pts[-1], row_pts[-1]) <= max_connect:
                    row_pts.reverse()
                    forward = not forward
                else:
                    runs.append(pts)
                    pts = []
            pts.extend(row_pts)
            forward = not forward
        if pts:
            runs.append(pts)
    return [[(x * ca - y * sa, x * sa + y * ca) for x, y in r] for r in runs]


def detail_runs(rgb: np.ndarray, mask: np.ndarray, min_len_mm: float = 5.0, step: float = 1.2):
    """Strong dark edges (eyes, lips, outlines) as short running-stitch lines."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.0)
    edges = cv2.Canny(gray, 110, 220) > 0
    # only thin dark features (eyes, lips, creases): clearly darker than surroundings
    dark = gray < cv2.GaussianBlur(gray, (0, 0), 3.0) - 18
    lines = (edges & cv2.dilate(dark.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
             & cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool))
    contours, _ = cv2.findContours(lines.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    runs = []
    for c in contours:
        pts = c.reshape(-1, 2).astype(float) / GRID_PX_PER_MM
        if cv2.arcLength(c, False) / GRID_PX_PER_MM < 2 * min_len_mm:  # contour goes both ways
            continue
        half = pts[: len(pts) // 2 + 1]  # an open line's contour doubles back; sew one way
        seq = [tuple(half[0])]
        for p in half[1:]:
            if math.dist(seq[-1], p) >= step:
                seq.append(tuple(p))
        if len(seq) >= 3:
            runs.append(seq)
    return runs


def photo_blocks(rgba: np.ndarray, opt: PhotoOptions, matcher: ThreadMatcher, s: Settings,
                 origin_mm: tuple[float, float] = (0.0, 0.0)):
    """Photo -> list of ColorBlocks (already ordered) plus the size in mm."""
    rgb, mask = prepare_photo(rgba, opt)
    fabric = matcher.nearest(hex_to_rgb(opt.fabric_hex)) if opt.fabric_hex else None
    fabric_rgb = Thread("FABRIC", "Fabric", opt.fabric_hex) if opt.fabric_hex else None
    threads = choose_palette(rgb, mask, opt.colors, matcher, fabric)
    maps = coverage_maps(rgb, mask, threads, fabric_rgb)
    spacing = opt.row_spacing or s.fill_spacing

    # Stack coverage bands light -> dark (fabric, if shown, takes its share
    # unstitched), so neighbouring tones sit next to each other in the dither.
    lightness = [rgb_to_lab(np.array([t.rgb]))[0][0] for t in threads]
    order = list(np.argsort(lightness)[::-1])
    fabric_share = np.clip(1.0 - maps.sum(axis=0), 0, 1) * mask
    ox, oy = origin_mm
    angle = opt.angle
    blocks: list[ColorBlock] = []
    cur = None
    lo = fabric_share.copy() if fabric else np.zeros_like(fabric_share)
    for n, ti in enumerate(order):
        hi = lo + maps[ti]
        if maps[ti].max() < 1.0 / ROW_PERIOD:
            lo = hi
            continue
        top = rows_to_runs(layer_rows(lo, hi, angle, spacing), angle, spacing, opt.stitch_len)
        lo = hi
        under: list = []
        if not blocks and s.underlay:
            # Sparse underlay under the stitched area, in the lightest thread:
            # stabilises the fabric so the rows lie flat and stay aligned.
            stitched = cv2.erode((mask & (fabric_share < 0.5)).astype(np.float32), np.ones((5, 5), np.uint8))
            ua = angle + 90.0
            under = order_runs(rows_to_runs(layer_rows(np.zeros_like(stitched), stitched, ua, 2.0),
                                            ua, 2.0, 3.0), cur)
        runs = under + order_runs(top, under[-1][-1] if under else cur)
        runs = [[(x + ox, y + oy) for x, y in r] for r in runs if len(r) > 1]
        if not runs:
            continue
        blocks.append(ColorBlock(threads[ti], runs, {"photo": 1}, trim_distance=1.4))
        cur = runs[-1][-1]

    if opt.detail and blocks:
        darkest = threads[order[-1]]
        det = [[(x + ox, y + oy) for x, y in r] for r in detail_runs(rgb, mask)]
        det = order_runs(det, cur)
        if det:
            if blocks[-1].thread == darkest:
                blocks[-1].runs.extend(det)
                blocks[-1].kinds["detail"] = 1
            else:
                blocks.append(ColorBlock(darkest, det, {"detail": 1}))
    size = (mask.shape[1] / GRID_PX_PER_MM, mask.shape[0] / GRID_PX_PER_MM)
    return blocks, size


def looks_like_photo(rgba: np.ndarray) -> bool:
    """Heuristic for 'auto' mode: flat artwork is well described by 8 colours, photos are not."""
    rgb = np.ascontiguousarray(rgba[..., :3])
    h, w = rgb.shape[:2]
    scale = 160 / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    lab = rgb_to_lab(small.reshape(-1, 3)).astype(np.float32)
    cv2.setRNGSeed(3)
    _, labels, centers = cv2.kmeans(lab, 8, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
                                    2, cv2.KMEANS_PP_CENTERS)
    resid = np.linalg.norm(lab - centers[labels.ravel()], axis=1)
    return float(np.median(resid)) > 4.5
