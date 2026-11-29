"""Picture -> colour-separated region layers.

Steps: load, find the foreground, scale to real size, smooth, reduce to a
small number of colours, map each to a real thread, and clean the masks.
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .layers import Layer
from .threads import ThreadMatcher, rgb_to_lab


def load_rgba(src: str | Path | bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(src)) if isinstance(src, (bytes, bytearray)) else Image.open(src)
        img = ImageOps.exif_transpose(img).convert("RGBA")
    except FileNotFoundError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise ValueError("Could not read the image file. Use a PNG or JPG photo.") from e
    return np.array(img)


def foreground_mask(rgba: np.ndarray, tolerance: float = 28.0, remove_enclosed: bool = False):
    """Return (mask, background_rgb).

    Transparent pixels are background. For opaque images the background
    colour is estimated from the border, and only background-coloured areas
    connected to the border are removed, so an enclosed cream star on a
    white sheet is kept and sewn. ``remove_enclosed`` also drops enclosed
    background-coloured areas (useful for line art with empty interiors).
    """
    alpha = rgba[..., 3]
    if (alpha < 250).mean() > 0.01:
        return alpha >= 128, None
    rgb = rgba[..., :3]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0).astype(np.uint8)
    lab = rgb_to_lab(rgb.reshape(-1, 3)).reshape(rgb.shape)
    bg_like = np.linalg.norm(lab - rgb_to_lab(np.array([bg]))[0], axis=2) <= tolerance
    if remove_enclosed:
        return ~bg_like, tuple(int(v) for v in bg)
    n, cc = cv2.connectedComponents(bg_like.astype(np.uint8), connectivity=4)
    edge_ids = np.unique(np.concatenate([cc[0], cc[-1], cc[:, 0], cc[:, -1]]))
    edge_ids = edge_ids[edge_ids > 0]
    background = np.isin(cc, edge_ids)
    return ~background, tuple(int(v) for v in bg)


def prepare(rgba: np.ndarray, width_mm: float, px_per_mm: float,
            max_height_mm: float | None = None, tolerance: float = 28.0,
            keep_background: bool = False, remove_enclosed: bool = False):
    """Crop to the artwork, resize to the stitched size and denoise.

    Returns (rgb, mask, background_rgb or None)."""
    if keep_background:
        mask, bg = np.ones(rgba.shape[:2], bool), None
    else:
        mask, bg = foreground_mask(rgba, tolerance, remove_enclosed)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("No artwork found in the image (everything looks like background).")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb = rgba[y0:y1, x0:x1, :3]
    mask = mask[y0:y1, x0:x1]

    h, w = mask.shape
    scale = width_mm * px_per_mm / w
    if max_height_mm and h * scale > max_height_mm * px_per_mm:
        scale = max_height_mm * px_per_mm / h
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    rgb = cv2.resize(rgb, (nw, nh), interpolation=interp)
    mask = cv2.resize(mask.astype(np.float32), (nw, nh), interpolation=cv2.INTER_LINEAR) > 0.5

    # Edge-preserving smoothing: flattens gradients/JPEG noise into areas
    # that read well in thread without rounding off sharp logo edges.
    rgb = cv2.bilateralFilter(rgb, 9, 40, 9)
    rgb = cv2.medianBlur(rgb, 3)
    return rgb, mask, bg


def quantize_layers(rgb: np.ndarray, mask: np.ndarray, max_colors: int, matcher: ThreadMatcher,
                    px_per_mm: float, min_area_mm2: float = 0.8, name: str = "image",
                    background_rgb=None) -> list[Layer]:
    pixels = rgb[mask]
    if len(pixels) == 0:
        return []
    lab = rgb_to_lab(pixels).astype(np.float32)
    k = int(max(1, min(max_colors, len(np.unique(pixels.reshape(-1, 3), axis=0)))))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(7)  # deterministic output for the same input
    _, labels, _ = cv2.kmeans(lab, k, None, criteria, 4, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()

    label_img = np.full(mask.shape, -1, np.int32)
    label_img[mask] = labels

    label_img = _remove_blend_clusters(label_img, lab, mask, k, background_rgb)
    # Mode filter on the label image removes salt-and-pepper colour noise.
    label_img = _mode_filter(label_img, k, size=5)

    # Each cluster -> nearest real thread; clusters landing on the same thread merge.
    by_thread: dict = {}
    for c in range(k):
        sel = label_img == c
        if not sel.any():
            continue
        thread = matcher.nearest(tuple(int(v) for v in np.median(rgb[sel], axis=0)))
        by_thread.setdefault(thread, np.zeros(mask.shape, bool))
        by_thread[thread] |= sel

    min_px = min_area_mm2 * px_per_mm ** 2
    layers = []
    for i, (thread, m) in enumerate(sorted(by_thread.items(), key=lambda kv: -kv[1].sum())):
        m = _drop_small(m, min_px)
        if m.any():
            layers.append(Layer(name=f"{name}-{thread.name.lower().replace(' ', '-')}", thread=thread,
                                mask=m, fill_angle=(45.0, 135.0, 0.0, 90.0)[i % 4]))
    return layers


def _remove_blend_clusters(label_img, lab, mask, k, background_rgb, max_share=0.12, tol=9.0):
    """Fold anti-aliasing 'halo' clusters into the colours they blend between.

    A small cluster whose colour lies on the line between two other colours
    (or between a colour and the background) is a blurred edge, not a real
    colour in the artwork. Its pixels go to whichever end colour is closer.
    """
    labels = label_img[mask]
    counts = np.bincount(labels, minlength=k)
    centers = np.array([np.median(lab[labels == c], axis=0) if counts[c] else np.zeros(3) for c in range(k)])
    anchors = {c: centers[c] for c in range(k) if counts[c]}
    if background_rgb is not None:
        anchors[-1] = rgb_to_lab(np.array([background_rgb]))[0]
    share = counts / max(1, counts.sum())
    blends = set()
    for c in sorted(range(k), key=lambda c: share[c]):
        if not counts[c] or share[c] > max_share:
            continue
        others = [a for a in anchors if a != c and a not in blends]
        best = None
        for i, a in enumerate(others):
            for b in others[i + 1:]:
                A, B, C = anchors[a], anchors[b], centers[c]
                ab = B - A
                t = float(np.dot(C - A, ab) / max(np.dot(ab, ab), 1e-9))
                if 0.05 < t < 0.95 and np.linalg.norm(A + t * ab - C) < tol:
                    best = (a, b)
                    break
            if best:
                break
        if best:
            blends.add(c)
            sel = labels == c
            px = lab[sel]
            d = np.stack([np.linalg.norm(px - anchors[e], axis=1) for e in best], axis=1)
            choice = np.array(best)[np.argmin(d, axis=1)]
            labels[sel] = choice  # -1 means "background": drop those pixels
    out = label_img.copy()
    out[mask] = labels
    return out


def _mode_filter(label_img: np.ndarray, k: int, size: int) -> np.ndarray:
    valid = label_img >= 0
    k = max(k, int(label_img.max()) + 1)
    votes = np.stack([cv2.boxFilter((label_img == c).astype(np.float32), -1, (size, size), normalize=False)
                      for c in range(k)])
    out = np.argmax(votes, axis=0).astype(np.int32)
    out[~valid] = -1
    return out


def _drop_small(m: np.ndarray, min_px: float) -> np.ndarray:
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[cc]
