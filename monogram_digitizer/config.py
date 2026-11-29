"""Machine, hoop and fabric presets.

All distances are millimetres. These defaults are conservative starting points;
tune them with test stitch-outs on your own machines and fabrics.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

# Usable sewing field (width, height) in mm for common hoop sizes.
HOOPS: dict[str, tuple[float, float]] = {
    "4x4": (100.0, 100.0),
    "5x7": (130.0, 180.0),
    "6x10": (160.0, 260.0),
    "8x8": (200.0, 200.0),
    "8x12": (200.0, 300.0),
    "cap": (130.0, 60.0),
}

# Output formats supported by the exporter (via pyembroidery).
FORMATS: dict[str, str] = {
    "dst": "Tajima (industrial / most multi-needle machines)",
    "pes": "Brother, Baby Lock",
    "jef": "Janome",
    "exp": "Melco, Bernina",
    "vp3": "Husqvarna Viking, Pfaff",
    "xxx": "Singer",
}


@dataclass(frozen=True)
class Settings:
    """Digitizing parameters. Built from a fabric preset, then overridden."""

    px_per_mm: float = 10.0          # raster resolution used for image analysis

    # Stitch-type selection by region width
    run_max_width: float = 1.0       # narrower than this -> running stitch
    satin_max_width: float = 7.0     # up to this -> satin, wider -> tatami fill

    # Top stitching
    fill_spacing: float = 0.40       # distance between tatami rows
    fill_stitch_len: float = 3.0     # penetration spacing along a tatami row
    satin_spacing: float = 0.40      # distance between same-side satin penetrations
    satin_split_len: float = 4.0     # satin stitches longer than max_satin are split into ~this
    max_satin_len: float = 8.0
    run_stitch_len: float = 2.0
    bean_runs: bool = False          # triple running stitch (for towels / thick pile)
    pull_comp: float = 0.20          # total widening applied to shapes

    # Underlay
    underlay: bool = True
    fill_underlay_spacing: float = 2.0
    satin_zigzag_underlay: bool = False
    underlay_inset: float = 0.45

    # Machine limits / travel
    min_stitch_len: float = 0.3
    max_stitch_len: float = 7.0
    trim_distance: float = 2.5       # jumps longer than this are trimmed
    tie_len: float = 0.5

    # Clean-up
    min_region_area: float = 0.8     # mm^2, smaller specks are dropped
    direction_bin_deg: float = 30.0  # satin angle quantisation for lettering

    # Reporting
    # mm of thread per mm^2. One satin layer at 0.4 mm is ~5, tatami ~2.5;
    # above this, layers are stacking (overlaps) and may pucker or break needles.
    density_warn: float = 8.5
    stitches_per_minute: int = 750

    def with_overrides(self, **kw) -> "Settings":
        kw = {k: v for k, v in kw.items() if v is not None}
        return replace(self, **kw)


FABRICS: dict[str, dict] = {
    # woven cotton, polo pique, twill
    "standard": {},
    # T-shirts, jersey, stretchy knits: lighter density, more pull comp
    "knit": dict(fill_spacing=0.45, satin_spacing=0.45, pull_comp=0.35,
                 fill_underlay_spacing=1.8),
    # towels, robes, fleece: denser, heavier underlay so stitches sit on the pile
    "towel": dict(fill_spacing=0.35, satin_spacing=0.35, pull_comp=0.30,
                  fill_underlay_spacing=1.5, satin_zigzag_underlay=True,
                  bean_runs=True, run_max_width=1.2),
    # silk, satin, fine shirting: light and flat
    "light": dict(fill_spacing=0.50, satin_spacing=0.45, pull_comp=0.15,
                  fill_underlay_spacing=2.5),
    # denim, canvas, caps
    "heavy": dict(fill_spacing=0.40, satin_spacing=0.38, pull_comp=0.20,
                  fill_underlay_spacing=1.8),
}


def settings_for(fabric: str = "standard", **overrides) -> Settings:
    if fabric not in FABRICS:
        raise ValueError(f"Unknown fabric '{fabric}'. Choose from: {', '.join(FABRICS)}")
    return Settings().with_overrides(**FABRICS[fabric]).with_overrides(**overrides)


@dataclass
class Machine:
    needles: int = 1                  # 1 = single-needle home machine
    hoop: str = "5x7"
    formats: list[str] = field(default_factory=lambda: ["dst"])
