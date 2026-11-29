"""Thread palette and perceptual colour matching.

The built-in palette uses generic shade names. Replace it with the chart for
the brand you stock (Madeira, Isacord, Robison-Anton, ...) by passing a JSON
file: [{"code": "1801", "name": "Snow White", "hex": "#FFFFFF"}, ...]
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Thread:
    code: str
    name: str
    hex: str

    @property
    def rgb(self) -> tuple[int, int, int]:
        return hex_to_rgb(self.hex)


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    v = value.strip().lstrip("#")
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    if len(v) != 6:
        raise ValueError(f"Invalid hex colour: {value!r}")
    return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


_P = [
    ("T001", "White", "#FFFFFF"), ("T002", "Natural", "#F3EBD9"), ("T003", "Ivory", "#EFE3C2"),
    ("T004", "Silver", "#B9BCC0"), ("T005", "Grey", "#8A8D91"), ("T006", "Charcoal", "#45484D"),
    ("T007", "Black", "#111111"), ("T010", "Lemon", "#F7E64B"), ("T011", "Sunflower", "#F5C518"),
    ("T012", "Gold", "#D4A017"), ("T013", "Old Gold", "#B38B2D"), ("T014", "Tangerine", "#F28C28"),
    ("T015", "Orange", "#E8601C"), ("T016", "Rust", "#A8441F"), ("T020", "Coral", "#F2786B"),
    ("T021", "Red", "#D0202E"), ("T022", "Cardinal", "#A8182A"), ("T023", "Burgundy", "#6E1423"),
    ("T024", "Blush", "#F4C2C2"), ("T025", "Pink", "#EE82A8"), ("T026", "Fuchsia", "#C8217A"),
    ("T027", "Plum", "#6B2D5C"), ("T030", "Lavender", "#B9A3D6"), ("T031", "Purple", "#5E3A8C"),
    ("T032", "Navy", "#1F2A44"), ("T033", "Royal Blue", "#2549A6"), ("T034", "Blue", "#2F6FD0"),
    ("T035", "Sky Blue", "#7FB6E6"), ("T036", "Baby Blue", "#BFD9F0"), ("T037", "Teal", "#167F86"),
    ("T038", "Turquoise", "#2CB5B8"), ("T040", "Mint", "#A8DDBF"), ("T041", "Kelly Green", "#2E9A48"),
    ("T042", "Emerald", "#0F7A4A"), ("T043", "Forest Green", "#1E4D2B"), ("T044", "Olive", "#6B6E2C"),
    ("T045", "Lime", "#9CCB3B"), ("T050", "Tan", "#C9A77C"), ("T051", "Camel", "#A9784A"),
    ("T052", "Brown", "#6A4027"), ("T053", "Chocolate", "#3E2618"), ("T054", "Taupe", "#8D7B6A"),
    ("T055", "Skin Light", "#F1C9A5"), ("T056", "Skin Medium", "#C68E63"), ("T057", "Skin Deep", "#7D4E33"),
]
DEFAULT_PALETTE: list[Thread] = [Thread(*p) for p in _P]


def load_palette(path: str | Path | None) -> list[Thread]:
    if not path:
        return DEFAULT_PALETTE
    data = json.loads(Path(path).read_text())
    return [Thread(str(d["code"]), str(d["name"]), str(d["hex"])) for d in data]


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """(N,3) uint8 RGB -> (N,3) float32 CIE Lab (L 0..100)."""
    arr = np.asarray(rgb, dtype=np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(arr.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    return lab.reshape(-1, 3)


class ThreadMatcher:
    def __init__(self, palette: list[Thread] | None = None):
        self.palette = palette or DEFAULT_PALETTE
        self._lab = rgb_to_lab(np.array([t.rgb for t in self.palette]))

    def nearest(self, rgb) -> Thread:
        lab = rgb_to_lab(np.array([rgb]))[0]
        d = np.linalg.norm(self._lab - lab, axis=1)
        return self.palette[int(np.argmin(d))]

    def resolve(self, value: str) -> Thread:
        """Accept a thread code (e.g. 'T032'), a shade name, or any hex colour."""
        v = value.strip()
        for t in self.palette:
            if v.lower() in (t.code.lower(), t.name.lower()):
                return t
        return self.nearest(hex_to_rgb(v))
