"""Read an existing cross-stitch embroidery from a photo and turn it into a chart.

Typical use: a customer brings a garment (or a photo of one) and wants the
same motif on new work. The chart can be edited, resized to any stitch size,
recoloured, and sewn on another fabric.

Pipeline
  1. Thread vs fabric: colour clustering in CIELAB. The fabric is the colour
     that dominates the edges of the selection; every other cluster is a
     thread. Each pixel gets a "thread probability".
  2. Straighten: small camera tilt is removed by searching the angle at
     which the stitch grid lines up best with the image axes.
  3. Stitch size: candidate sizes come from the spacing between neighbouring
     cross centres. Each candidate grid is fitted (size and offset from the
     Fourier phase of the stitch lattice), the chart is read, redrawn as
     crosses and compared with the photo. The best match wins, with a small
     penalty for finer grids so blur is not "explained" by extra squares.
  4. Read the chart: a square is stitched when its centre (where the two
     legs cross) is thread. Its thread colour is the nearest thread cluster.
  5. Optional symmetry assist: traditional motifs are usually mirror
     symmetric; when the photo agrees, each square is decided from both
     halves (this also repairs parts that are cut off or in shadow).

If the photo is too small or blurry to resolve the grid automatically, pass
the stitch count (or stitch size in pixels) and only the offset is fitted.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .planner import ColorBlock, order_runs
from .threads import Thread, ThreadMatcher, rgb_to_lab

MAX_WORK_PX = 1400          # longest side of the analysis image after upscaling
MIN_STITCH_PX = 2.0         # in the source photo; below this nothing can be resolved


@dataclass
class Chart:
    """A cross-stitch chart: 0 = empty, k = thread k (1-based) in ``threads``."""

    cells: np.ndarray
    threads: list[Thread]
    fabric_hex: str = "#2E5E3A"
    info: dict = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        return self.cells.shape[1], self.cells.shape[0]

    def trimmed(self) -> "Chart":
        ys, xs = np.nonzero(self.cells)
        if len(xs) == 0:
            return self
        return Chart(self.cells[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy(), self.threads,
                     self.fabric_hex, self.info)

    def to_json(self) -> dict:
        return {
            "rows": ["".join(_CELL_CHARS[v] for v in row) for row in self.cells],
            "threads": [{"code": t.code, "name": t.name, "hex": t.hex} for t in self.threads],
            "fabric_hex": self.fabric_hex,
            "info": self.info,
        }

    @classmethod
    def from_json(cls, data: dict) -> "Chart":
        rows = data["rows"]
        if not rows or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("Chart rows must be non-empty and the same length.")
        if len(rows) > 600 or len(rows[0]) > 600:
            raise ValueError("Chart is too large (max 600 x 600 stitches).")
        threads = [Thread(str(t["code"]), str(t["name"]), str(t["hex"])) for t in data["threads"]]
        try:
            cells = np.array([[_CELL_CHARS.index(ch) for ch in r] for r in rows], np.int16)
        except ValueError:
            raise ValueError("Chart rows may only contain '.', and '1'-'9'.")
        if cells.max() > len(threads):
            raise ValueError("Chart uses a thread number that has no thread.")
        return cls(cells, threads, data.get("fabric_hex", "#2E5E3A"), data.get("info", {}))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Chart":
        return cls.from_json(json.loads(Path(path).read_text()))


_CELL_CHARS = ".123456789"


# ---------------------------------------------------------------- 1. thread vs fabric
def _thread_probability(rgb: np.ndarray, n_threads: int):
    """Per-pixel probability of thread, plus the fabric and thread colours (Lab).

    The fabric colour comes from the selection border (fabric dominates
    there). Distance from it is measured with lightness at half weight, so
    uneven lighting and folds are not mistaken for thread. Thread colours are
    clustered only from confidently-thread pixels, so blurred edge pixels
    (thread mixed with fabric) do not pull the colour toward the fabric.
    """
    lab = rgb_to_lab(rgb.reshape(-1, 3)).reshape(rgb.shape).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    fabric = np.median(border, axis=0)
    w = np.array([0.5, 1.0, 1.0], np.float32)
    df = np.linalg.norm((lab - fabric) * w, axis=2)
    noise = float(np.percentile(np.linalg.norm((border - fabric) * w, axis=1), 90))
    hi = float(np.percentile(df, 97))
    if hi - noise < 6.0:
        raise ValueError("No embroidery found: the selection looks like plain fabric.")
    prob = np.clip((df - noise) / (hi - noise), 0, 1).astype(np.float32)

    thread_px = lab[prob > 0.5].reshape(-1, 3)
    thread_df = df[prob > 0.5].ravel()
    if len(thread_px) < 20:
        thread_px, thread_df = lab[prob > 0].reshape(-1, 3), df[prob > 0].ravel()
    k = max(1, min(n_threads, len(thread_px)))
    if k == 1:
        groups = [np.ones(len(thread_px), bool)]
    else:
        # Group all thread pixels by colour (lightness at half weight, like above)...
        cv2.setRNGSeed(1)
        _, lbl, _ = cv2.kmeans((thread_px * w).astype(np.float32), k, None,
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.3), 4,
                               cv2.KMEANS_PP_CENTERS)
        groups = [lbl.ravel() == i for i in range(k)]
    # ...and take each colour from its purest pixels (top 25 % by distance from
    # the fabric): edge pixels are thread blended with fabric and dull the colour.
    T = []
    for g in groups:
        if not g.any():
            continue
        px_, d_ = thread_px[g], thread_df[g]
        T.append(np.median(px_[d_ >= np.percentile(d_, 75)], axis=0))
    T = np.array(T, np.float32)
    return prob, lab, fabric, T


# ---------------------------------------------------------------- 2-3. grid
def _spacing_votes(P: np.ndarray, min_px: float) -> list[tuple[float, int]]:
    """Cross-centre spacing measured at many blur levels, clustered.

    Returns [(spacing, votes)], most supported first. The true stitch size is
    reported consistently across blur levels; noise (tiny blur) and motif
    repeats (heavy blur) only at a few."""
    found = []
    for sig in np.arange(1.0, 12.0, 0.5):
        b = cv2.GaussianBlur(P, (0, 0), sig)
        k = int(2 * round(1.6 * sig) + 1)
        ys, xs = np.nonzero((b >= cv2.dilate(b, np.ones((k, k), np.uint8))) & (b > 0.5))
        pts = np.column_stack([xs, ys]).astype(float)
        if len(pts) < 12:
            continue
        if len(pts) > 1200:
            pts = pts[np.random.default_rng(0).choice(len(pts), 1200, replace=False)]
        d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        np.fill_diagonal(d, 1e9)
        vec = (pts[np.argsort(d, axis=1)[:, :4]] - pts[:, None]).reshape(-1, 2)
        comps = np.abs(vec[np.abs(vec) > 1.5])
        if len(comps) == 0:
            continue
        hist, edges = np.histogram(comps, bins=np.arange(1.5, P.shape[1] / 3, 0.5))
        if hist.max() == 0:
            continue
        m = edges[hist.argmax()] + 0.25
        near = comps[np.abs(comps - m) < 0.15 * m]
        m = float(np.median(near)) if len(near) else m
        if m >= min_px and m * 2.5 >= sig:   # a spacing far below the blur size is an artifact
            found.append(m)
    clusters: list[list[float]] = []
    for m in sorted(found):
        if clusters and m <= np.median(clusters[-1]) * 1.07:
            clusters[-1].append(m)
        else:
            clusters.append([m])
    out = [(float(np.median(c)), len(c)) for c in clusters]
    out.sort(key=lambda t: (-t[1], t[0]))
    return out


def _fourier_fit(P: np.ndarray, p: float, search: float = 0.03, steps: int = 41):
    """Refine the pitch (x and y) near ``p`` and return candidate phases."""
    H, W = P.shape
    q = (P - P.mean()).astype(np.float64)
    x, y = np.arange(W), np.arange(H)

    def coeffs(px, py):
        ex = np.exp(-2j * np.pi * x / px)
        ey = np.exp(-2j * np.pi * y / py)
        rx = q @ ex
        return rx.sum(), (q.sum(1) * ey).sum(), (rx * ey).sum(), (rx * np.conj(ey)).sum()

    def score(px, py):
        return sum(abs(c) for c in coeffs(px, py))

    # Crosses are square: fit one shared size first, then allow +-2 % per axis
    # for slight camera perspective.
    rng = np.linspace(p * (1 - search), p * (1 + search), steps)
    pc = max(rng, key=lambda a: score(a, a))
    fine = np.linspace(pc * 0.98, pc * 1.02, 17)
    px = max(fine, key=lambda a: score(a, pc))
    py = max(fine, key=lambda b: score(px, b))
    c10, c01, c11, c1m1 = coeffs(px, py)
    u = -(np.angle(c11) + np.angle(c1m1)) / (4 * np.pi)
    v = -(np.angle(c11) - np.angle(c1m1)) / (4 * np.pi)
    phases = [(-np.angle(c10) / (2 * np.pi), -np.angle(c01) / (2 * np.pi)), (u, v), (u + 0.5, v + 0.5)]
    return px, py, phases, score(px, py)


def _grid_points(shape, px, py, u, v):
    H, W = shape
    xs = (u % 1) * px + np.arange(0, W / px + 1) * px
    ys = (v % 1) * py + np.arange(0, H / py + 1) * py
    xs, ys = xs[xs < W], ys[ys < H]
    return np.meshgrid(xs, ys)


def _sample(img: np.ndarray, X, Y):
    return cv2.remap(img, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _read_cells(P, X, Y, px, sensitivity: float = 0.0):
    b = cv2.GaussianBlur(P, (0, 0), max(0.6, px / 16))
    vals = _sample(b, X, Y)
    t, _ = cv2.threshold((np.clip(vals, 0, 1) * 255).astype(np.uint8), 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(np.clip(t / 255 - sensitivity, 0.05, 0.95))
    return vals, vals > thr, thr


def _separation(vals: np.ndarray, thr: float) -> float:
    """Otsu separability of the sampled square centres (1 = clean thread/fabric split)."""
    v = vals.ravel()
    a, b = v[v > thr], v[v <= thr]
    if len(a) < 3 or len(b) < 3 or v.var() == 0:
        return 0.0
    return float(len(a) * len(b) / len(v) ** 2 * (a.mean() - b.mean()) ** 2 / v.var())


def _render(shape, X, Y, grid, px, py):
    R = np.zeros(shape, np.float32)
    th = max(1, int(round(min(px, py) / 4)))
    hx, hy = px * 0.42, py * 0.42
    for r, c in zip(*np.nonzero(grid)):
        x, y = X[r, c], Y[r, c]
        cv2.line(R, (int(x - hx), int(y - hy)), (int(x + hx), int(y + hy)), 1.0, th)
        cv2.line(R, (int(x - hx), int(y + hy)), (int(x + hx), int(y - hy)), 1.0, th)
    return cv2.GaussianBlur(R, (0, 0), max(0.8, min(px, py) / 8))


def _evaluate(P, px, py, phases):
    best = None
    for u, v in phases:
        X, Y = _grid_points(P.shape, px, py, u, v)
        vals, grid, thr = _read_cells(P, X, Y, px)
        if grid.sum() < 3:
            continue
        R = _render(P.shape, X, Y, grid, px, py)
        corr = float(np.corrcoef(R.ravel(), P.ravel())[0, 1])
        if best is None or corr > best[0]:
            best = (corr, u, v)
    return best


def _blockiness(grid: np.ndarray, k: int) -> float:
    """How well the chart is made of solid k x k blocks (best of all k*k offsets).

    A grid k times finer than the real stitches turns each real cross into a
    solid k x k block (all k*k sample points land on its legs), so a chart
    that is almost entirely blocks means the stitch size is k times larger."""
    best = 0.0
    for oy in range(k):
        for ox in range(k):
            g = grid[oy:, ox:]
            h, w = (g.shape[0] // k) * k, (g.shape[1] // k) * k
            if h < 2 * k or w < 2 * k:
                continue
            b = g[:h, :w].reshape(h // k, k, w // k, k).sum(axis=(1, 3))
            touched = b > 0
            if touched.sum() < 6:
                continue
            best = max(best, float((b[touched] == k * k).mean()))
    return best


def _straighten_angle(P: np.ndarray, p: float) -> float:
    """Camera tilt in degrees (the rotation that makes the stitch grid upright).

    Blurred to roughly the stitch size, cross-stitch becomes a field of
    square blobs whose edges run along the grid, so the 4-fold circular mean
    of gradient directions gives the tilt (valid within +-45 deg). Candidates
    from a few blur levels, plus 'no tilt', are each refined by the grid's
    Fourier response and the best one is kept."""
    h, w = P.shape
    cands = {0.0}
    # Spectral peaks of the stitch lattice sit at 0/45/90 deg (+ tilt): 8-fold mean.
    hp = P - cv2.GaussianBlur(P, (0, 0), max(4.0, p))
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    F = np.fft.fftshift(np.abs(np.fft.fft2(hp * win)))
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot((yy - cy) / h, (xx - cx) / w)
    F[rr < 1.5 / max(p, 4.0)] = 0                 # ignore motif-scale structure
    peaks = (F >= cv2.dilate(F.astype(np.float32), np.ones((5, 5), np.uint8))) & (F > 0)
    ys, xs = np.nonzero(peaks)
    if len(xs):
        top = np.argsort(-F[ys, xs])[:40]
        ang = np.arctan2((ys[top] - cy) / h, (xs[top] - cx) / w)
        z = (F[ys[top], xs[top]] * np.exp(8j * ang)).sum()
        t = math.degrees(np.angle(z) / 8)
        cands.update({round(t, 1), round(-t, 1)})
    for div in (6.0, 4.0, 2.5):
        b = cv2.GaussianBlur(P, (0, 0), max(1.0, p / div))
        gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
        z = (np.hypot(gx, gy) * np.exp(4j * np.arctan2(gy, gx))).sum()
        cands.add(round(math.degrees(np.angle(z) / 4), 1))

    def response(a):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        R = cv2.warpAffine(P, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        return _fourier_fit(R, p, search=0.10, steps=21)[3]  # size may be ~10 % off here

    best_a, best_s = 0.0, -1.0
    for c in cands:
        if abs(c) > 15:
            continue
        for a in np.arange(c - 0.75, c + 0.76, 0.25):
            s_ = response(a)
            if s_ > best_s:
                best_a, best_s = float(a), s_
    return best_a


# ---------------------------------------------------------------- 5. symmetry
def _symmetrize(vals: np.ndarray, threshold: float, mode: str):
    """Average each square with its mirror image when the motif is symmetric.

    Returns (vals, info). In 'auto' mode, symmetry is only applied when the
    two halves already agree well (>= 85 % of stitched squares)."""
    info = {"applied": False}
    if mode == "off":
        return vals, info
    stitched = vals > threshold
    ys, xs = np.nonzero(stitched)
    if len(xs) < 10:
        return vals, info
    best = None
    W = vals.shape[1]
    lo, hi = xs.min(), xs.max()
    total = stitched.sum()
    for axis2 in range(2 * lo, 2 * hi + 1):          # mirror axis at axis2/2 (between or on columns)
        cols = np.arange(W)
        mirror = axis2 - cols
        ok = (mirror >= 0) & (mirror < W)
        a = stitched[:, ok]
        b = stitched[:, mirror[ok]]
        # The mirrored region must hold most of the motif, otherwise a line
        # near the edge "agrees" trivially with almost nothing.
        if a.sum() < 0.6 * total:
            continue
        both = (a | b).sum()
        agree = (a & b).sum() / both
        if best is None or agree > best[0]:
            best = (agree, agree, axis2)
    if best is None:
        return vals, info
    _, agree, axis2 = best
    info = {"axis_col": axis2 / 2, "agreement": round(float(agree), 3), "applied": False}
    if mode == "auto" and agree < 0.85:
        return vals, info
    out = vals.copy()
    cols = np.arange(W)
    mirror = axis2 - cols
    ok = (mirror >= 0) & (mirror < W)
    out[:, ok] = (vals[:, ok] + vals[:, mirror[ok]]) / 2
    # columns whose mirror lies outside the photo: copy from the visible side
    info["applied"] = True
    return out, info


def _extend_mirror(cells: np.ndarray, axis_col: float) -> np.ndarray:
    """Complete a motif that is cut off at either photo edge by mirroring."""
    axis2 = int(round(axis_col * 2))
    H, W = cells.shape
    lo, hi = min(0, axis2 - (W - 1)), max(W - 1, axis2)
    out = np.zeros((H, hi - lo + 1), cells.dtype)
    off = -lo
    out[:, off:off + W] = cells
    for c in range(out.shape[1]):
        oc = c - off
        m = axis2 - oc
        if (oc < 0 or oc >= W) and 0 <= m < W:
            out[:, c] = cells[:, m]
    return out


# ---------------------------------------------------------------- public API
def crop_image(rgb: np.ndarray, crop) -> np.ndarray:
    """Crop by (x0, y0, x1, y1) in pixels, or in fractions when all values are <= 1."""
    if not crop:
        return rgb
    H0, W0 = rgb.shape[:2]
    x0, y0, x1, y1 = crop
    if max(crop) <= 1.0:
        x0, x1, y0, y1 = x0 * W0, x1 * W0, y0 * H0, y1 * H0
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(W0, int(math.ceil(x1))), min(H0, int(math.ceil(y1)))
    if x1 - x0 < 10 or y1 - y0 < 10:
        raise ValueError("The selected area is too small.")
    return rgb[y0:y1, x0:x1]


def extract_chart(rgba: np.ndarray, matcher: ThreadMatcher, crop=None, n_threads: int = 1,
                  stitches_across: int | None = None, stitch_px: float | None = None,
                  symmetry: str = "auto", sensitivity: float = 0.0) -> tuple[Chart, dict]:
    """Photo of cross-stitch embroidery -> (Chart, debug images/info)."""
    rgb = crop_image(np.ascontiguousarray(rgba[..., :3]), crop)
    h, w = rgb.shape[:2]
    S = float(np.clip(MAX_WORK_PX / max(h, w), 1.0, 4.0))
    work = cv2.resize(rgb, (round(w * S), round(h * S)), interpolation=cv2.INTER_CUBIC)
    P, lab, fabric_lab, thread_labs = _thread_probability(work, n_threads)

    # stitch size: explicit, or the most consistently measured cross spacing
    explicit = bool(stitches_across or stitch_px)
    votes: list = []
    if stitches_across:
        if stitches_across < 3:
            raise ValueError("Stitches across must be at least 3.")
        p0 = work.shape[1] / stitches_across
    elif stitch_px:
        p0 = stitch_px * S
    else:
        votes = _spacing_votes(P, MIN_STITCH_PX * S)
        if not votes:
            raise ValueError("Could not find a stitch grid. Select the embroidery more tightly, "
                             "use a sharper photo, or enter the number of stitches across.")
        p0 = votes[0][0]

    # straighten, then re-measure the spacing on the upright image
    if not explicit:
        p0 = min([v[0] for v in votes if v[1] >= 2] or [p0])
    angle = _straighten_angle(P, p0)
    if abs(angle) > 0.05:
        M = cv2.getRotationMatrix2D((P.shape[1] / 2, P.shape[0] / 2), angle, 1.0)
        P = cv2.warpAffine(P, M, P.shape[::-1], borderMode=cv2.BORDER_REFLECT)
        lab = cv2.warpAffine(lab, M, P.shape[::-1], borderMode=cv2.BORDER_REFLECT)
        work = cv2.warpAffine(work, M, P.shape[::-1], borderMode=cv2.BORDER_REFLECT)
        if not explicit:
            votes = _spacing_votes(P, MIN_STITCH_PX * S) or votes
            p0 = votes[0][0]
    alternatives = [round(float(v[0] / S), 2) for v in votes[1:4]]

    if not explicit:
        # Start from the finest well-supported spacing; a too-fine reading
        # shows up as solid k x k blocks, so step up until it does not.
        supported = sorted(v[0] for v in votes if v[1] >= 2) or [votes[0][0]]
        p0 = supported[0]
    for _ in range(4):
        px, py, phases, _ = _fourier_fit(P, p0, search=0.03 if explicit else 0.06, steps=61)
        ev = _evaluate(P, px, py, phases)
        if ev is None:
            raise ValueError("Could not read a stitch grid from this photo.")
        corr, u, v = ev
        if explicit:
            break
        X_, Y_ = _grid_points(P.shape, px, py, u, v)
        _, g_, _ = _read_cells(P, X_, Y_, px)
        k_up = next((k for k in (2, 3) if _blockiness(g_, k) >= 0.9), None)
        if k_up is not None and px * k_up <= min(P.shape) / 4:
            p0 = (px + py) / 2 * k_up
            continue
        # Too coarse? Read at half the size: real stitches give a pattern that
        # is not just 2x2 blocks, and a strong lattice signal at that size.
        half = (px + py) / 4
        if half < MIN_STITCH_PX * S:
            break
        hx, hy, hph, _ = _fourier_fit(P, half, search=0.04, steps=41)
        hev = _evaluate(P, hx, hy, hph)
        if hev is None:
            break
        Xh, Yh = _grid_points(P.shape, hx, hy, hev[1], hev[2])
        vh, gh, th_ = _read_cells(P, Xh, Yh, hx)
        vf, gf, tf_ = _read_cells(P, X_, Y_, px)
        if _blockiness(gh, 2) >= 0.75 or _separation(vh, th_) < _separation(vf, tf_) - 0.03:
            break
        p0 = half

    X, Y = _grid_points(P.shape, px, py, u, v)
    vals, grid, thr = _read_cells(P, X, Y, px, sensitivity)
    vals, sym = _symmetrize(vals, thr, symmetry)
    grid = vals > thr

    # thread per stitched square
    if len(thread_labs) == 1:
        cells = grid.astype(np.int16)
    else:
        L = np.stack([_sample(np.ascontiguousarray(lab[..., i]), X, Y) for i in range(3)], -1)
        d = np.stack([np.linalg.norm(L - t, axis=-1) for t in thread_labs], -1)
        cells = np.where(grid, d.argmin(-1) + 1, 0).astype(np.int16)
    if sym.get("applied"):
        cells = _extend_mirror(cells, sym["axis_col"])

    def lab_to_rgb(c):
        px_ = np.array(c, np.float32).reshape(1, 1, 3)
        return tuple(int(v) for v in np.clip(cv2.cvtColor(px_, cv2.COLOR_LAB2RGB)[0, 0] * 255, 0, 255))

    # Colours are measured, not matched to a thread: the operator chooses the threads.
    threads = [Thread(f"C{i}", f"Colour {i}", "#%02X%02X%02X" % lab_to_rgb(t))
               for i, t in enumerate(thread_labs, start=1)]
    fr = lab_to_rgb(fabric_lab)
    chart = Chart(cells, threads, "#%02X%02X%02X" % fr, {
        "stitch_px": [round(float(px / S), 2), round(float(py / S), 2)],
        "straightened_deg": round(float(angle), 2),
        "match": round(float(corr), 3),
        "symmetry": sym,
        "other_sizes_px": alternatives,
    }).trimmed()

    # Overlay for checking: detected stitched squares on the (straightened) photo.
    ov = cv2.cvtColor(work, cv2.COLOR_RGB2BGR).copy()
    for r in range(X.shape[0]):
        for c in range(X.shape[1]):
            x, y = int(X[r, c]), int(Y[r, c])
            if grid[r, c] if r < grid.shape[0] and c < grid.shape[1] else False:
                cv2.circle(ov, (x, y), max(1, int(px / 6)), (0, 0, 255), -1)
            else:
                cv2.circle(ov, (x, y), 1, (255, 255, 255), -1)
    return chart, {"overlay_bgr": ov}


# ---------------------------------------------------------------- chart rendering
def render_chart(chart: Chart, path: str | Path, cell: int = 14, fabric_hex: str | None = None) -> None:
    """Clean chart image: a cross per stitched square on the fabric colour, 10-stitch grid lines."""
    from .threads import hex_to_rgb
    h, w = chart.cells.shape
    fab = hex_to_rgb(fabric_hex or chart.fabric_hex)
    img = np.zeros((h * cell + 1, w * cell + 1, 3), np.uint8)
    img[:] = fab[::-1]
    line = tuple(int(v * 0.8) for v in fab[::-1])
    for i in range(0, h + 1):
        cv2.line(img, (0, i * cell), (w * cell, i * cell), (60, 60, 60) if i % 10 == 0 else line, 1)
    for j in range(0, w + 1):
        cv2.line(img, (j * cell, 0), (j * cell, h * cell), (60, 60, 60) if j % 10 == 0 else line, 1)
    for r, c in zip(*np.nonzero(chart.cells)):
        col = hex_to_rgb(chart.threads[chart.cells[r, c] - 1].hex)[::-1]
        x, y, m = c * cell, r * cell, max(2, cell // 6)
        cv2.line(img, (x + m, y + cell - m), (x + cell - m, y + m), col, max(2, cell // 6), cv2.LINE_AA)
        cv2.line(img, (x + m, y + m), (x + cell - m, y + cell - m), col, max(2, cell // 6), cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def _sheet_font(size: int):
    from PIL import ImageFont
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf",
                 "C:/Windows/Fonts/arial.ttf", "/Library/Fonts/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _draw_symbol(draw, kind: int, x: float, y: float, c: float, ink=(20, 20, 20)):
    """Distinct, printable symbol per colour (drawn as shapes, no special font needed)."""
    m, w = c * 0.22, max(1, int(c / 9))
    x0, y0, x1, y1 = x + m, y + m, x + c - m, y + c - m
    k = kind % 6
    if k == 0:
        draw.line([(x0, y1), (x1, y0)], fill=ink, width=w); draw.line([(x0, y0), (x1, y1)], fill=ink, width=w)
    elif k == 1:
        draw.ellipse([x0, y0, x1, y1], outline=ink, width=w)
    elif k == 2:
        draw.rectangle([x0, y0, x1, y1], fill=ink)
    elif k == 3:
        draw.polygon([((x0 + x1) / 2, y0), (x1, y1), (x0, y1)], fill=ink)
    elif k == 4:
        draw.polygon([((x0 + x1) / 2, y0), (x1, (y0 + y1) / 2), ((x0 + x1) / 2, y1), (x0, (y0 + y1) / 2)], outline=ink, width=w)
    else:
        r = (x1 - x0) / 4
        draw.ellipse([(x0 + x1) / 2 - r, (y0 + y1) / 2 - r, (x0 + x1) / 2 + r, (y0 + y1) / 2 + r], fill=ink)


def render_pattern_sheet(chart: Chart, png_path, pdf_path=None, cross_mm: float | None = None,
                         title: str = "Cross-stitch pattern", cell: int = 18) -> None:
    """Printable pattern: symbol per colour, grid with bold lines and numbers every 10, colour key."""
    from PIL import Image, ImageDraw
    from .threads import hex_to_rgb
    H, W = chart.cells.shape
    font, small, big = _sheet_font(13), _sheet_font(11), _sheet_font(18)
    mx, my = 44, 70
    legend_h = 34 + 22 * len(chart.threads)
    img = Image.new("RGB", (W * cell + 2 * mx, H * cell + my + 30 + legend_h), "white")
    d = ImageDraw.Draw(img)
    size = f"{W} x {H} crosses"
    if cross_mm:
        size += f"  =  {W * cross_mm:.0f} x {H * cross_mm:.0f} mm at {cross_mm:g} mm per cross"
    d.text((mx, 12), title, fill=(0, 0, 0), font=big)
    d.text((mx, 38), size, fill=(60, 60, 60), font=font)
    for r, c in zip(*np.nonzero(chart.cells)):
        k = int(chart.cells[r, c]) - 1
        rgb = hex_to_rgb(chart.threads[k].hex)
        tint = tuple(int(v + (255 - v) * 0.55) for v in rgb)
        x, y = mx + c * cell, my + r * cell
        d.rectangle([x, y, x + cell, y + cell], fill=tint)
        _draw_symbol(d, k, x, y, cell)
    for i in range(W + 1):
        bold = i % 10 == 0
        d.line([(mx + i * cell, my), (mx + i * cell, my + H * cell)], fill=(0, 0, 0) if bold else (190, 190, 190),
               width=2 if bold else 1)
        if bold and i:
            d.text((mx + i * cell - 8, my - 16), str(i), fill=(0, 0, 0), font=small)
    for j in range(H + 1):
        bold = j % 10 == 0
        d.line([(mx, my + j * cell), (mx + W * cell, my + j * cell)], fill=(0, 0, 0) if bold else (190, 190, 190),
               width=2 if bold else 1)
        if bold and j:
            d.text((mx - 26, my + j * cell - 7), str(j), fill=(0, 0, 0), font=small)
    y = my + H * cell + 24
    d.text((mx, y), "Colour key", fill=(0, 0, 0), font=font)
    for k, t in enumerate(chart.threads):
        yy = y + 22 + 22 * k
        rgb = hex_to_rgb(t.hex)
        d.rectangle([mx, yy, mx + 18, yy + 18], fill=tuple(int(v + (255 - v) * 0.55) for v in rgb), outline=(0, 0, 0))
        _draw_symbol(d, k, mx, yy, 18)
        n = int((chart.cells == k + 1).sum())
        d.text((mx + 28, yy + 1), f"{t.code}  {t.name}  ({t.hex})  -  {n} crosses", fill=(0, 0, 0), font=font)
    img.save(png_path)
    if pdf_path:
        img.save(pdf_path, "PDF", resolution=150)


# ---------------------------------------------------------------- stitching
_BL, _TL, _TR, _BR = (0, 1), (0, 0), (1, 0), (1, 1)
_PARTNER = {_BL: _TR, _TR: _BL, _TL: _BR, _BR: _TL}


def _single_cross(start, end, legs: int):
    """One cross from corner ``start`` to a different corner ``end`` (unit square).

    The needle changes legs at the centre, where both legs cross, so no edge
    of the square is ever sewn."""
    C = (0.5, 0.5)
    other = [c for c in (_BL, _TL, _TR, _BR) if c not in (start, _PARTNER[start])]
    if end == _PARTNER[start]:
        o1, o2 = other
        path = [start, C, o1, o2, C, end]
    else:
        far = [c for c in other if c != end][0]
        path = [start, _PARTNER[start], C, far, end]
    return _bold(path, legs)


def _bold(path, legs: int):
    """Repeat every full-diagonal move (there-back-there) for bolder crosses."""
    if legs <= 1:
        return list(path)
    out = [path[0]]
    for a, b in zip(path, path[1:]):
        out.append(b)
        if abs(a[0] - b[0]) == 1 and abs(a[1] - b[1]) == 1:
            for _ in range((legs - 1) // 2):
                out.extend([a, b])
    return out


def _segment_variants(c0: int, c1: int, r: int):
    """Ways to sew one row segment: (start corner, end corner, spec).

    Corners are grid points (x, y) in squares. Multi-square segments have 4
    variants (mirrors of a zig-zag that starts bottom-left and ends top-left).
    A single square can start at any corner and end at any other."""
    out = []
    if c0 == c1:
        for st_ in (_BL, _TL, _TR, _BR):
            for en_ in (_BL, _TL, _TR, _BR):
                if en_ != st_:
                    out.append(((c0 + st_[0], r + st_[1]), (c0 + en_[0], r + en_[1]), ("single", st_, en_)))
        return out
    for hflip in (False, True):
        for vflip in (False, True):
            x = c1 + 1 if hflip else c0
            start = (x, r if vflip else r + 1)
            end = (x, r + 1 if vflip else r)
            out.append((start, end, ("row", hflip, vflip)))
    return out


def _segment_run(c0: int, c1: int, r: int, spec, legs: int) -> list[tuple[float, float]]:
    """Cross stitch for squares c0..c1 of row r (grid units), without edge travel.

    Rows: forward pass sews '/' on even and '\\' on odd squares stepping
    corner to corner, turns through the centre of the last square, and the
    back pass sews the opposite legs."""
    if spec[0] == "single":
        return [(c0 + x, r + y) for x, y in _single_cross(spec[1], spec[2], legs)]
    _, hflip, vflip = spec
    n = c1 - c0 + 1
    pts = [(0, 1)]
    for i in range(n):              # forward
        pts.append((i + 1, 0) if i % 2 == 0 else (i + 1, 1))
    last_slash = (n - 1) % 2 == 0
    # turn inside the last square: via its centre to the far end of its other leg
    pts += [(n - 0.5, 0.5), (n, 1) if last_slash else (n, 0)]
    for i in range(n - 1, -1, -1):  # back
        pts.append((i, 0) if i % 2 == 0 else (i, 1))
    pts = _bold(pts, legs)
    out = []
    for x, y in pts:
        if hflip:
            x = n - x
        if vflip:
            y = 1 - y
        out.append((c0 + x, r + y))
    return out


def chart_blocks(chart: Chart, cell_mm: float = 2.5, bold: bool = True,
                 origin_mm: tuple[float, float] = (0.0, 0.0)) -> tuple[list[ColorBlock], tuple[float, float]]:
    """Chart -> ColorBlocks of machine cross stitch, plus design size in mm.

    Segments are chained corner to corner: diagonal lines of crosses (the
    backbone of most traditional motifs) are sewn without any travel stitch.
    Where no shared corner exists the machine trims instead of sewing a
    connector across the fabric."""
    if not 1.0 <= cell_mm <= 10.0:
        raise ValueError("Cross size must be between 1 and 10 mm.")
    cells = chart.cells
    H, W = cells.shape
    ox, oy = origin_mm
    legs = 3 if bold else 1
    blocks = []
    cur = None
    for k, thread in enumerate(chart.threads, start=1):
        on = cells == k
        if not on.any():
            continue
        segs = []
        for r in range(H):
            c = 0
            while c < W:
                if on[r, c]:
                    c1 = c
                    while c1 + 1 < W and on[r, c1 + 1]:
                        c1 += 1
                    segs.append((c, c1, r))
                    c = c1 + 1
                else:
                    c += 1
        by_start: dict = {}
        for i, sg in enumerate(segs):
            for st_, en_, spec in _segment_variants(*sg):
                by_start.setdefault(st_, []).append((i, en_, spec))
        remaining = set(range(len(segs)))
        runs: list = []
        pos = None if cur is None else (cur[0] / cell_mm, cur[1] / cell_mm)

        def pick(at):
            """A variant starting exactly at 'at', preferring one whose end leads on."""
            best = None
            for i, en_, spec in by_start.get(at, []):
                if i not in remaining:
                    continue
                onward = any(j in remaining and j != i for j, *_ in by_start.get(en_, []))
                if best is None or (onward and not best[0]):
                    best = (onward, i, spec)
            return best

        while remaining:
            choice = pick(pos) if pos is not None else None
            if choice is None:
                # jump: nearest start among remaining (bottom rows first when equal)
                best = None
                for i in remaining:
                    for st_, en_, spec in _segment_variants(*segs[i]):
                        d = 0 if pos is None else math.dist(pos, st_)
                        onward = any(j in remaining and j != i for j, *_ in by_start.get(en_, []))
                        key = (d - (0.5 if onward else 0), -segs[i][2])
                        if best is None or key < best[0]:
                            best = (key, i, spec)
                _, i, spec = best
                if runs:
                    runs.append([])          # forced trim (see planner.TRIM)
            else:
                _, i, spec = choice
            remaining.discard(i)
            c0, c1, r = segs[i]
            run = _segment_run(c0, c1, r, spec, legs)
            runs.append([(x * cell_mm + ox, y * cell_mm + oy) for x, y in run])
            pos = run[-1]
        blocks.append(ColorBlock(thread, runs, {"cross": int(on.sum())}))
        cur = (pos[0] * cell_mm, pos[1] * cell_mm)
    return blocks, (W * cell_mm, H * cell_mm)
