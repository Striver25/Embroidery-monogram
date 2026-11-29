"""Design layers: what to sew, in which thread, with which stitch strategy."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .threads import Thread


@dataclass
class Layer:
    """Either a raster region (``mask``) or a satin column along a path (``path``)."""

    name: str
    thread: Thread
    # Region layers: boolean mask at Settings.px_per_mm, placed at origin_mm (top-left).
    mask: np.ndarray | None = None
    origin_mm: tuple[float, float] = (0.0, 0.0)
    # "auto" picks run / satin / fill from region width.
    stitch_hint: str = "auto"
    fill_angle: float = 45.0
    # Column layers: centre-line path in mm and column width.
    path: list[tuple[float, float]] = field(default_factory=list)
    column_width: float = 0.0
    closed: bool = True

    @property
    def is_column(self) -> bool:
        return bool(self.path)

    def bounds_mm(self, px_per_mm: float) -> tuple[float, float, float, float]:
        if self.is_column:
            pts = np.array(self.path)
            h = self.column_width / 2
            return (pts[:, 0].min() - h, pts[:, 1].min() - h, pts[:, 0].max() + h, pts[:, 1].max() + h)
        assert self.mask is not None
        ys, xs = np.nonzero(self.mask)
        if len(xs) == 0:
            return (0.0, 0.0, 0.0, 0.0)
        ox, oy = self.origin_mm
        return (ox + xs.min() / px_per_mm, oy + ys.min() / px_per_mm,
                ox + (xs.max() + 1) / px_per_mm, oy + (ys.max() + 1) / px_per_mm)

    def translated(self, dx: float, dy: float) -> "Layer":
        if self.is_column:
            self.path = [(x + dx, y + dy) for x, y in self.path]
        else:
            self.origin_mm = (self.origin_mm[0] + dx, self.origin_mm[1] + dy)
        return self
