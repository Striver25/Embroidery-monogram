"""End-to-end: picture + monogram text -> machine files, previews, report."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import export, imaging, lettering, planner
from .config import FORMATS, HOOPS, settings_for
from .layers import Layer
from .threads import ThreadMatcher, load_palette


@dataclass
class DesignRequest:
    # Picture (optional)
    image: str | bytes | None = None
    image_width_mm: float = 60.0
    max_colors: int = 6
    background_tolerance: float = 28.0
    keep_background: bool = False
    remove_enclosed: bool = False      # also drop enclosed background-coloured areas
    # Monogram (optional)
    text: str = ""
    layout: str = "three"
    letter_height_mm: float = 25.0
    font_path: str | None = None
    text_color: str = "T032"           # thread code, shade name or hex
    # Frame around everything
    frame: str = "none"
    frame_color: str | None = None
    frame_width_mm: float = 2.5
    # Production
    fabric: str = "standard"
    hoop: str = "5x7"
    needles: int = 1
    formats: list[str] = field(default_factory=lambda: ["dst"])
    palette_path: str | None = None
    name: str = "design"
    gap_mm: float = 5.0


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-") or "design"


def _union_bounds(layers: list[Layer], ppm: float):
    bs = [l.bounds_mm(ppm) for l in layers]
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


def build_layers(req: DesignRequest, ppm: float, matcher: ThreadMatcher) -> list[Layer]:
    image_layers: list[Layer] = []
    if req.image is not None:
        rgba = imaging.load_rgba(req.image)
        rgb, mask, bg = imaging.prepare(rgba, req.image_width_mm, ppm, tolerance=req.background_tolerance,
                                        keep_background=req.keep_background,
                                        remove_enclosed=req.remove_enclosed)
        image_layers = imaging.quantize_layers(rgb, mask, req.max_colors, matcher, ppm, background_rgb=bg)

    text_layers: list[Layer] = []
    if req.text.strip():
        text_layers = [lettering.monogram_layer(req.text, matcher.resolve(req.text_color), req.layout,
                                                req.letter_height_mm, ppm, req.font_path)]
    if not image_layers and not text_layers:
        raise ValueError("Nothing to stitch: provide an image, monogram text, or both.")

    # Stack: picture on top, monogram centred underneath.
    def width(ls):
        b = _union_bounds(ls, ppm)
        return b[2] - b[0], b[3] - b[1]

    y = 0.0
    for group in (image_layers, text_layers):
        if not group:
            continue
        w, h = width(group)
        b = _union_bounds(group, ppm)
        for l in group:
            l.translated(-w / 2 - b[0], y - b[1])
        y += h + req.gap_mm

    layers = image_layers + text_layers
    if req.frame != "none":
        color = matcher.resolve(req.frame_color or req.text_color)
        frame = lettering.frame_layer(_union_bounds(layers, ppm), req.frame, color, req.frame_width_mm)
        if frame:
            layers.append(frame)
    return layers


def run(req: DesignRequest, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in req.formats:
        if f not in FORMATS:
            raise ValueError(f"Unsupported format '{f}'. Choose from: {', '.join(FORMATS)}")
    if req.hoop not in HOOPS:
        raise ValueError(f"Unknown hoop '{req.hoop}'. Choose from: {', '.join(HOOPS)}")

    s = settings_for(req.fabric)
    matcher = ThreadMatcher(load_palette(req.palette_path))
    layers = build_layers(req, s.px_per_mm, matcher)
    blocks = planner.plan(layers, s)
    if not blocks:
        raise ValueError("The design produced no stitches (shapes too small?).")

    pattern = export.build_pattern(blocks, s)
    name = _safe_name(req.name)
    files = export.write_files(pattern, out, name, req.formats)
    preview = out / f"{name}-preview.png"
    density = out / f"{name}-density.png"
    export.render_preview(pattern, blocks, preview)
    report = export.stats(pattern, blocks, s)
    report["density"] = export.density_map(pattern, density, s)

    # Production checks
    warnings = []
    hw, hh = HOOPS[req.hoop]
    w, h = report["size_mm"]
    margin = 5.0
    fits = w <= hw - margin and h <= hh - margin
    fits_rotated = h <= hw - margin and w <= hh - margin
    report["hoop"] = {"name": req.hoop, "field_mm": [hw, hh], "fits": bool(fits),
                      "fits_rotated_90": bool(fits_rotated and not fits)}
    if not fits:
        warnings.append(f"Design {w}x{h} mm does not fit the {req.hoop} hoop ({hw}x{hh} mm, 5 mm margin)"
                        + ("; it fits if rotated 90 degrees." if fits_rotated else "; reduce the size."))
    n_threads = len({b.thread for b in blocks})
    if req.needles > 1 and n_threads > req.needles:
        warnings.append(f"{n_threads} thread colours but the machine has {req.needles} needles: "
                        f"the operator must re-thread mid-design.")
    if req.needles == 1 and len(blocks) > 1:
        warnings.append(f"Single-needle machine: it will stop {len(blocks) - 1} time(s) for thread changes.")
    if report["density"]["hotspot_mm2"] > 0:
        warnings.append(f"{report['density']['hotspot_mm2']} mm^2 exceed {s.density_warn} mm of thread per mm^2 "
                        "(red on the density map); check on a test piece.")
    if report["longest_stitch_mm"] > s.max_stitch_len + 0.05:
        warnings.append(f"Longest stitch {report['longest_stitch_mm']} mm exceeds {s.max_stitch_len} mm.")
    report["warnings"] = warnings
    report["fabric"] = req.fabric
    report["needles"] = req.needles
    report["files"] = {k: Path(v).name for k, v in files.items()}
    report["preview"] = preview.name
    report["density_map"] = density.name
    report["report_file"] = f"{name}-report.json"
    req_dump = {k: v for k, v in asdict(req).items() if k != "image"}
    report["request"] = req_dump
    (out / f"{name}-report.json").write_text(json.dumps(report, indent=2))
    return report
