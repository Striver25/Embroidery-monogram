"""Exact trace: redraw any embroidery from a photo, shape for shape.

Where ``extract.py`` interprets cross-stitch as a grid of crosses, this mode
makes no assumption about the stitch type (satin, fill, outlines, chain,
couching...). It separates thread from fabric, splits the thread into the
colours present, and redraws every shape at the real size the operator
measured on the garment. The shapes are then digitized like artwork
(running / satin / tatami chosen per shape by its width).

Thread colours are NOT chosen here: each detected colour is returned as a
neutral placeholder with its measured shade, and the operator assigns the
actual thread.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .extract import MAX_WORK_PX, _thread_probability, crop_image
from .layers import Layer
from .threads import Thread


@dataclass
class Trace:
    masks: list[np.ndarray]          # one boolean mask per colour, at px_per_mm
    colours: list[str]               # measured shade per colour (hex), for reference only
    fabric_hex: str
    size_mm: tuple[float, float]
    px_per_mm: float
    info: dict = field(default_factory=dict)


def placeholder_threads(colours: list[str]) -> list[Thread]:
    """Neutral 'Colour k' threads carrying the measured shade; the operator picks the real thread."""
    return [Thread(f"C{i}", f"Colour {i}", hx) for i, hx in enumerate(colours, start=1)]


def _lab_to_hex(c) -> str:
    px = np.array(c, np.float32).reshape(1, 1, 3)
    r, g, b = (int(v) for v in np.clip(cv2.cvtColor(px, cv2.COLOR_LAB2RGB)[0, 0] * 255, 0, 255))
    return f"#{r:02X}{g:02X}{b:02X}"


def trace_embroidery(rgba: np.ndarray, width_mm: float, px_per_mm: float, crop=None, n_threads: int = 1,
                     detail_mm: float = 0.3, min_area_mm2: float = 0.6) -> Trace:
    """Photo of embroidery -> per-colour shapes at real size.

    ``width_mm`` is the width of the selected embroidery as measured on the
    garment, so the redrawn design comes out the same size as the original.
    ``detail_mm`` smooths the outline: thread texture and photo noise finer
    than this are removed, real shapes are kept.
    """
    if not 5 <= width_mm <= 500:
        raise ValueError("Width on the garment must be between 5 and 500 mm.")
    rgb = crop_image(np.ascontiguousarray(rgba[..., :3]), crop)
    h, w = rgb.shape[:2]
    S = float(np.clip(MAX_WORK_PX / max(h, w), 1.0, 4.0))
    work = cv2.resize(rgb, (round(w * S), round(h * S)), interpolation=cv2.INTER_CUBIC)
    P, lab, fabric_lab, thread_labs = _thread_probability(work, n_threads)

    # The measured width is the embroidery's own width: crop to the stitched
    # area (plus a small margin) and scale that to width_mm.
    rough = cv2.GaussianBlur(P, (0, 0), 2.0) > 0.5
    ys, xs = np.nonzero(rough)
    if len(xs) == 0:
        raise ValueError("No embroidery found in the selection.")
    pad = 4
    y0, y1 = max(0, ys.min() - pad), min(P.shape[0], ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(P.shape[1], xs.max() + 1 + pad)
    stitched_w = xs.max() + 1 - xs.min()
    P, lab = P[y0:y1, x0:x1], lab[y0:y1, x0:x1]
    work_px_per_mm = stitched_w / width_mm

    # Work at the output resolution: px_per_mm in the redrawn design.
    out_w = max(8, round(P.shape[1] / work_px_per_mm * px_per_mm))
    out_h = max(8, round(P.shape[0] / work_px_per_mm * px_per_mm))
    sigma = max(0.6, detail_mm * work_px_per_mm / 2)
    Ps = cv2.GaussianBlur(P, (0, 0), sigma)
    Ps_small = cv2.resize(Ps, (out_w, out_h), interpolation=cv2.INTER_AREA)
    mask = Ps_small > 0.5

    # Colour of each thread pixel: nearest detected thread colour (smoothed so
    # thread sheen and shadows don't split one shape into two colours).
    if len(thread_labs) == 1:
        labels = np.zeros(mask.shape, np.int32)
    else:
        lab_s = np.stack([cv2.GaussianBlur(np.ascontiguousarray(lab[..., i]), (0, 0), sigma) for i in range(3)], -1)
        lab_small = cv2.resize(lab_s, (out_w, out_h), interpolation=cv2.INTER_AREA)
        d = np.stack([np.linalg.norm(lab_small - t, axis=-1) for t in thread_labs], -1)
        labels = d.argmin(-1)
        # mode filter: removes speckles of the other colour inside a shape
        k = max(3, int(round(detail_mm * px_per_mm)) | 1)
        votes = np.stack([cv2.boxFilter((labels == i).astype(np.float32), -1, (k, k)) for i in range(len(thread_labs))])
        labels = votes.argmax(0)

    min_px = min_area_mm2 * px_per_mm ** 2
    masks, colours = [], []
    for i, t in enumerate(thread_labs):
        m = mask & (labels == i)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
        m = keep[cc]
        if m.any():
            masks.append(m)
            colours.append(_lab_to_hex(t))
    if not masks:
        raise ValueError("No embroidery found in the selection.")
    return Trace(masks, colours, _lab_to_hex(fabric_lab), (out_w / px_per_mm, out_h / px_per_mm), px_per_mm,
                 {"photo_px_per_mm": round(float(work_px_per_mm / S), 2), "coverage": round(float(mask.mean()), 3),
                  "colours_found": len(masks)})


def trace_layers(trace: Trace, threads: list[Thread]) -> list[Layer]:
    if len(threads) < len(trace.masks):
        raise ValueError("Choose a thread for every colour.")
    angles = (45.0, 135.0, 0.0, 90.0)
    return [Layer(name=f"trace-colour-{i + 1}", thread=threads[i], mask=m, fill_angle=angles[i % 4])
            for i, m in enumerate(trace.masks)]


def render_trace(trace: Trace, path, threads: list[Thread] | None = None, scale: float = 6.0,
                 fabric_hex: str | None = None) -> None:
    """Clean redrawn pattern: flat colours on the fabric colour, 10 mm grid for measuring."""
    from .threads import hex_to_rgb
    H, W = trace.masks[0].shape
    k = scale / trace.px_per_mm
    out = np.zeros((int(H * k) + 1, int(W * k) + 1, 3), np.uint8)
    out[:] = hex_to_rgb(fabric_hex or trace.fabric_hex)[::-1]
    for i, m in enumerate(trace.masks):
        hx = threads[i].hex if threads else trace.colours[i]
        mm = cv2.resize(m.astype(np.uint8), (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        out[mm] = hex_to_rgb(hx)[::-1]
    step = int(round(10 * scale))
    for x in range(0, out.shape[1], step):
        cv2.line(out, (x, 0), (x, out.shape[0]), (128, 128, 128), 1)
    for y in range(0, out.shape[0], step):
        cv2.line(out, (0, y), (out.shape[1], y), (128, 128, 128), 1)
    cv2.imwrite(str(path), out)
