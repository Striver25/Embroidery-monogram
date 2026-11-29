"""Machine, hoop and fabric presets.

All distances are millimetres. These defaults are conservative starting points;
tune them with test stitch-outs on your own machines and fabrics.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

# Usable sewing field (width, height) in mm. Round tubular hoops (industrial
# machines such as Tajima) are listed by nominal diameter; their usable
# diameter is taken as nominal - 20 mm to keep the presser foot clear of the
# frame. Check against your own hoops' markings.
HOOPS: dict[str, tuple[float, float]] = {
    "round-9cm": (70.0, 70.0),
    "round-12cm": (100.0, 100.0),
    "round-15cm": (130.0, 130.0),
    "round-18cm": (160.0, 160.0),
    "round-21cm": (190.0, 190.0),
    "round-24cm": (220.0, 220.0),
    "round-30cm": (280.0, 280.0),
    "4x4": (100.0, 100.0),
    "5x7": (130.0, 180.0),
    "6x10": (160.0, 260.0),
    "8x8": (200.0, 200.0),
    "8x12": (200.0, 300.0),
    "cap": (130.0, 60.0),
}

ROUND_HOOPS = {name for name in HOOPS if name.startswith("round-")}
DEFAULT_HOOP = "round-15cm"


def fits_hoop(hoop: str, width: float, height: float, margin: float = 5.0) -> tuple[bool, bool]:
    """(fits as is, fits only when rotated 90 degrees)."""
    hw, hh = HOOPS[hoop]
    if hoop in ROUND_HOOPS:
        ok = (width ** 2 + height ** 2) ** 0.5 <= hw - margin  # design corners must clear the ring
        return ok, False
    fits = width <= hw - margin and height <= hh - margin
    rotated = height <= hw - margin and width <= hh - margin
    return fits, rotated and not fits


# Machine presets: file format and needle count to default to.
MACHINES: dict[str, dict] = {
    "tajima-jcs-t1201": {"label": "Tajima JCS-T1201 (12 needles, 1 head)", "format": "dst", "needles": 12},
    "multi-needle-dst": {"label": "Other industrial multi-needle (DST)", "format": "dst", "needles": 15},
    "brother": {"label": "Brother / Baby Lock (PES)", "format": "pes", "needles": 1},
    "janome": {"label": "Janome (JEF)", "format": "jef", "needles": 1},
    "melco-bernina": {"label": "Melco / Bernina (EXP)", "format": "exp", "needles": 1},
    "husqvarna-pfaff": {"label": "Husqvarna Viking / Pfaff (VP3)", "format": "vp3", "needles": 1},
    "singer": {"label": "Singer (XXX)", "format": "xxx", "needles": 1},
}
DEFAULT_MACHINE = "tajima-jcs-t1201"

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
