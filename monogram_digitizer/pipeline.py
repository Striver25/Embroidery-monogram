"""End-to-end: picture + monogram text -> machine files, previews, report."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import export, imaging, lettering, photo, planner
from .extract import Chart, chart_blocks, extract_chart, render_chart, render_pattern_sheet
from .trace import placeholder_threads, render_trace, trace_embroidery, trace_layers
from .config import DEFAULT_HOOP, DEFAULT_MACHINE, FORMATS, HOOPS, MACHINES, fits_hoop, settings_for
from .layers import Layer
from .threads import ThreadMatcher, load_palette


@dataclass
class DesignRequest:
    # Picture (optional)
    image: str | bytes | None = None
    image_mode: str = "auto"           # auto | artwork | photo | copy (cross-stitch replica) | trace (exact trace)
    image_width_mm: float = 60.0
    max_colors: int = 6                # artwork colours, or photo thread count
    background_tolerance: float = 28.0
    keep_background: bool = False
    remove_enclosed: bool = False      # also drop enclosed background-coloured areas
    # Photo mode
    photo_shape: str = "oval"          # rectangle | oval | circle | cutout
    photo_finish: str = "clean"        # clean (no visible connectors) | fast (fewer trims)
    photo_angle: float = 0.0
    photo_detail: bool = False
    fabric_color: str | None = None    # hex; photo highlights let this fabric show through
    # Copy an existing cross-stitch embroidery (image_mode="copy"), or sew an edited chart
    chart: dict | None = None          # chart JSON from a previous extraction / the chart editor
    crop: tuple | None = None          # (x0, y0, x1, y1) in pixels, or fractions 0..1
    copy_threads: int = 1              # number of thread colours in the embroidery
    stitches_across: int | None = None # override automatic stitch-size detection
    symmetry: str = "auto"             # auto | on | off
    cross_mm: float = 2.5              # size of one cross on the new work
    original_width_mm: float | None = None  # width measured on the garment: copy/trace at the exact size
    cross_bold: bool = True            # each leg sewn three times (False: once)
    # copy/trace: the operator's thread for colour 1, 2, ... (required: nothing is chosen automatically)
    thread_colors: list[str] = field(default_factory=list)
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
    machine: str = DEFAULT_MACHINE      # key of config.MACHINES (for labels and defaults)
    hoop: str = DEFAULT_HOOP
    needles: int = 12
    formats: list[str] = field(default_factory=lambda: ["dst"])
    palette_path: str | None = None
    name: str = "design"
    gap_mm: float = 5.0


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-") or "design"


def _union_bounds(layers: list[Layer], ppm: float):
    bs = [l.bounds_mm(ppm) for l in layers]
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


IMAGE_MODES = ("auto", "artwork", "photo", "copy", "trace")


def _is_placeholder(t) -> bool:
    return bool(re.fullmatch(r"C\d+", t.code)) and t.name.startswith("Colour ")


def operator_threads(current: list, choices: list[str], matcher: ThreadMatcher) -> list:
    """Threads for copy/trace colours. Measured colours are only placeholders:
    every one must be given a thread by the operator."""
    out = []
    for i, t in enumerate(current):
        v = (choices[i] if i < len(choices) else "") or ""
        if v.strip():
            out.append(matcher.resolve(v))
        elif _is_placeholder(t):
            raise ValueError(f"Choose a thread for colour {i + 1} (measured shade {t.hex}).")
        else:
            out.append(t)  # a chart saved with threads already chosen
    return out
PHOTO_FINISH = {"clean": 1.4, "fast": 2.5}  # connector length that gets sewn instead of trimmed


@dataclass
class Composition:
    layers: list[Layer]                       # artwork, monogram, frame (digitized by the planner)
    photo_blocks: list[planner.ColorBlock]    # photo stitch / cross stitch, already digitized
    mode: str                                 # "artwork", "photo", "copy" or "none"
    chart: Chart | None = None
    chart_debug: dict = field(default_factory=dict)
    trace: object | None = None
    trace_threads: list = field(default_factory=list)


def build(req: DesignRequest, s, matcher: ThreadMatcher) -> Composition:
    ppm = s.px_per_mm
    if req.image_mode not in IMAGE_MODES:
        raise ValueError(f"Unknown image mode '{req.image_mode}'. Choose from: {', '.join(IMAGE_MODES)}")
    if req.photo_finish not in PHOTO_FINISH:
        raise ValueError(f"Unknown photo finish '{req.photo_finish}'. Choose from: {', '.join(PHOTO_FINISH)}")

    image_layers: list[Layer] = []
    photo_blocks: list[planner.ColorBlock] = []
    photo_size = (0.0, 0.0)
    mode = "none"
    chart, chart_debug = None, {}
    if req.symmetry not in ("auto", "on", "off"):
        raise ValueError("Symmetry must be auto, on or off.")
    if req.chart is not None:
        chart, mode = Chart.from_json(req.chart), "copy"
    elif req.image is not None and req.image_mode == "copy":
        chart, chart_debug = extract_chart(imaging.load_rgba(req.image), matcher, crop=req.crop,
                                           n_threads=req.copy_threads, stitches_across=req.stitches_across,
                                           symmetry=req.symmetry)
        mode = "copy"
    trace, trace_threads = None, []
    if chart is not None:
        threads = operator_threads(chart.threads, req.thread_colors, matcher)
        info = dict(chart.info)
        info.setdefault("measured_colours", [t.hex for t in chart.threads])
        chart = Chart(chart.cells, threads, chart.fabric_hex, info)
        cross_mm = req.cross_mm
        if req.original_width_mm:
            # exact replica: same real size as the original
            cross_mm = req.original_width_mm / chart.size[0]
            if not 1.0 <= cross_mm <= 10.0:
                raise ValueError(f"That width gives {cross_mm:.2f} mm per cross; it must be 1-10 mm.")
            req.cross_mm = round(cross_mm, 3)
        photo_blocks, photo_size = chart_blocks(chart, req.cross_mm, req.cross_bold)
    elif req.image is not None and req.image_mode == "trace":
        width = req.original_width_mm or req.image_width_mm
        trace = trace_embroidery(imaging.load_rgba(req.image), width, ppm, crop=req.crop,
                                 n_threads=req.copy_threads)
        trace_threads = operator_threads(placeholder_threads(trace.colours), req.thread_colors, matcher)
        image_layers = trace_layers(trace, trace_threads)
        mode = "trace"
    elif req.image is not None:
        rgba = imaging.load_rgba(req.image)
        mode = req.image_mode
        if mode == "auto":
            mode = "photo" if photo.looks_like_photo(rgba) else "artwork"
        if mode == "photo":
            colors = req.max_colors
            if req.needles > 1:
                # keep needles free for the monogram / frame threads
                reserved = set()
                if req.text.strip():
                    reserved.add(matcher.resolve(req.text_color))
                if req.frame != "none":
                    reserved.add(matcher.resolve(req.frame_color or req.text_color))
                colors = max(1, min(req.max_colors, req.needles - len(reserved)))
            opt = photo.PhotoOptions(width_mm=req.image_width_mm, colors=colors, shape=req.photo_shape,
                                     fabric_hex=req.fabric_color, detail=req.photo_detail,
                                     angle=req.photo_angle)
            photo_blocks, photo_size = photo.photo_blocks(rgba, opt, matcher, s)
            for b in photo_blocks:
                b.trim_distance = PHOTO_FINISH[req.photo_finish]
        else:
            rgb, mask, bg = imaging.prepare(rgba, req.image_width_mm, ppm, tolerance=req.background_tolerance,
                                            keep_background=req.keep_background,
                                            remove_enclosed=req.remove_enclosed)
            image_layers = imaging.quantize_layers(rgb, mask, req.max_colors, matcher, ppm, background_rgb=bg)

    text_layers: list[Layer] = []
    if req.text.strip():
        text_layers = [lettering.monogram_layer(req.text, matcher.resolve(req.text_color), req.layout,
                                                req.letter_height_mm, ppm, req.font_path)]
    if not image_layers and not photo_blocks and not text_layers:
        raise ValueError("Nothing to stitch: provide an image, monogram text, or both.")

    # Stack: picture on top, monogram centred underneath, all centred on x = 0.
    y = 0.0
    bounds = []
    if photo_blocks:
        pw, ph = photo_size
        for b in photo_blocks:
            b.runs = [[(x - pw / 2, yy) for x, yy in r] for r in b.runs]
        bounds.append((-pw / 2, 0.0, pw / 2, ph))
        y = ph + req.gap_mm
    for group in (image_layers, text_layers):
        if not group:
            continue
        b = _union_bounds(group, ppm)
        w, h = b[2] - b[0], b[3] - b[1]
        for l in group:
            l.translated(-w / 2 - b[0], y - b[1])
        bounds.append(_union_bounds(group, ppm))
        y += h + req.gap_mm

    layers = image_layers + text_layers
    if req.frame != "none":
        color = matcher.resolve(req.frame_color or req.text_color)
        allb = (min(b[0] for b in bounds), min(b[1] for b in bounds),
                max(b[2] for b in bounds), max(b[3] for b in bounds))
        frame = lettering.frame_layer(allb, req.frame, color, req.frame_width_mm)
        if frame:
            layers.append(frame)
    return Composition(layers, photo_blocks, mode, chart, chart_debug, trace, trace_threads)


def needle_plan(blocks: list[planner.ColorBlock], needles: int) -> dict:
    """Assign threads to needles in order of first use (what the operator sets on a Tajima panel)."""
    assignment: dict = {}
    sequence = []
    for i, b in enumerate(blocks):
        if i and b.thread == blocks[i - 1].thread:
            continue  # same thread continues: no stop
        if b.thread not in assignment:
            assignment[b.thread] = len(assignment) + 1
        sequence.append(assignment[b.thread])
    over = max(0, len(assignment) - needles) if needles > 1 else 0
    return {
        "needles": [{"needle": n if needles <= 1 or n <= needles else f"{n} (re-thread)",
                     "code": t.code, "name": t.name, "hex": t.hex} for t, n in assignment.items()],
        "sequence": sequence,
        "rethreads": over,
    }


def write_worksheet(path: Path, name: str, report: dict, plan: dict) -> None:
    w, h = report["size_mm"]
    lines = [
        f"DESIGN WORKSHEET - {name}",
        "=" * 48,
        f"Machine:       {report['machine']}",
        f"Size:          {w} x {h} mm   (hoop {report['hoop']['name']})",
        f"Stitches:      {report['stitch_count']:,}",
        f"Trims:         {report['trims']:,}",
        f"Colour stops:  {report['color_changes']}",
        f"Est. sew time: ~{report['estimated_minutes']} min",
        f"Fabric preset: {report['fabric']}",
        f"Files:         {', '.join(report['files'].values())}",
        "",
        "NEEDLE SET-UP (DST files carry no colours: set these on the machine)",
        "-" * 48,
    ]
    for n in plan["needles"]:
        lines.append(f"  Needle {str(n['needle']):<14} {n['code']:<6} {n['name']:<16} {n['hex']}")
    lines += ["", "COLOUR SEQUENCE (needle per stop)", "-" * 48,
              "  " + " -> ".join(str(n) for n in plan["sequence"]), ""]
    if report["warnings"]:
        lines += ["WARNINGS", "-" * 48] + [f"  ! {x}" for x in report["warnings"]] + [""]
    lines.append("Always sew a test piece on the production fabric first.")
    path.write_text("\n".join(lines) + "\n")


def run(req: DesignRequest, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in req.formats:
        if f not in FORMATS:
            raise ValueError(f"Unsupported format '{f}'. Choose from: {', '.join(FORMATS)}")
    if req.hoop not in HOOPS:
        raise ValueError(f"Unknown hoop '{req.hoop}'. Choose from: {', '.join(HOOPS)}")
    if req.machine not in MACHINES:
        raise ValueError(f"Unknown machine '{req.machine}'. Choose from: {', '.join(MACHINES)}")

    s = settings_for(req.fabric)
    matcher = ThreadMatcher(load_palette(req.palette_path))
    comp = build(req, s, matcher)
    blocks = comp.photo_blocks + planner.plan(comp.layers, s)
    if not blocks:
        raise ValueError("The design produced no stitches (shapes too small?).")

    name = _safe_name(req.name)
    pattern = export.build_pattern(blocks, s)
    pattern.metadata("name", name[:16])  # shown on the machine (DST 'LA:' label)
    files = export.write_files(pattern, out, name, req.formats)
    preview = out / f"{name}-preview.png"
    density = out / f"{name}-density.png"
    fabric_preview = req.fabric_color or (comp.chart.fabric_hex if comp.chart is not None
                                          else comp.trace.fabric_hex if comp.trace is not None else "#E9E6E1")
    export.render_preview(pattern, blocks, preview, fabric_hex=fabric_preview)
    report = export.stats(pattern, blocks, s)
    report["density"] = export.density_map(pattern, density, s)

    # Production checks
    warnings = []
    hw, hh = HOOPS[req.hoop]
    w, h = report["size_mm"]
    fits, fits_rotated = fits_hoop(req.hoop, w, h)
    report["hoop"] = {"name": req.hoop, "field_mm": [hw, hh], "fits": bool(fits),
                      "fits_rotated_90": bool(fits_rotated)}
    if not fits:
        shape = f"{hw:g} mm usable diameter" if hw == hh and req.hoop.startswith("round-") else f"{hw:g}x{hh:g} mm"
        warnings.append(f"Design {w}x{h} mm does not fit the {req.hoop} hoop ({shape}, 5 mm margin)"
                        + ("; it fits if rotated 90 degrees." if fits_rotated else "; use a larger hoop or reduce the size."))
    n_threads = len({b.thread for b in blocks})
    if req.needles > 1 and n_threads > req.needles:
        warnings.append(f"{n_threads} thread colours but the machine has {req.needles} needles: "
                        f"the operator must re-thread mid-design.")
    if req.needles == 1 and report["color_changes"] > 0:
        warnings.append(f"Single-needle machine: it will stop {report['color_changes']} time(s) for thread changes.")
    if report["density"]["hotspot_mm2"] > 0:
        warnings.append(f"{report['density']['hotspot_mm2']} mm^2 exceed {s.density_warn} mm of thread per mm^2 "
                        "(red on the density map); check on a test piece.")
    if report["longest_stitch_mm"] > s.max_stitch_len + 0.05:
        warnings.append(f"Longest stitch {report['longest_stitch_mm']} mm exceeds {s.max_stitch_len} mm.")
    if report["trims"] > 400:
        warnings.append(f"{report['trims']} trims (photo stitch): allow ~{round(report['trims'] * 2 / 60)} min "
                        "of trimming; use the 'fast' photo finish to roughly halve this.")
    report["warnings"] = warnings
    report["image_mode"] = comp.mode
    if comp.chart is not None:
        chart_file, chart_png = f"{name}-chart.json", f"{name}-chart.png"
        comp.chart.save(out / chart_file)
        render_chart(comp.chart, out / chart_png, fabric_hex=fabric_preview)
        report["chart"] = {"stitches_wide": comp.chart.size[0], "stitches_high": comp.chart.size[1],
                           "crosses": int((comp.chart.cells > 0).sum()), "cross_mm": req.cross_mm,
                           "file": chart_file, "image": chart_png, **comp.chart.info}
        if "overlay_bgr" in comp.chart_debug:
            import cv2
            cv2.imwrite(str(out / f"{name}-overlay.png"), comp.chart_debug["overlay_bgr"])
            report["chart"]["overlay"] = f"{name}-overlay.png"
        render_pattern_sheet(comp.chart, out / f"{name}-pattern.png", out / f"{name}-pattern.pdf",
                             cross_mm=req.cross_mm, title=f"Cross-stitch pattern - {name}")
        report["chart"]["pattern_sheet"] = [f"{name}-pattern.png", f"{name}-pattern.pdf"]
    if comp.trace is not None:
        render_trace(comp.trace, out / f"{name}-drawing.png", comp.trace_threads, fabric_hex=fabric_preview)
        report["trace"] = {"size_mm": [round(v, 1) for v in comp.trace.size_mm],
                           "measured_colours": comp.trace.colours, "drawing": f"{name}-drawing.png",
                           **comp.trace.info}
    plan = needle_plan(blocks, req.needles)
    report["needle_plan"] = plan
    report["fabric"] = req.fabric
    report["needles"] = req.needles
    report["machine"] = f"{MACHINES[req.machine]['label']}, set to {req.needles} needle(s)"
    report["files"] = {k: Path(v).name for k, v in files.items()}
    report["preview"] = preview.name
    report["density_map"] = density.name
    report["report_file"] = f"{name}-report.json"
    report["worksheet"] = f"{name}-worksheet.txt"
    req_dump = {k: v for k, v in asdict(req).items() if k not in ("image", "chart")}
    report["request"] = req_dump
    (out / f"{name}-report.json").write_text(json.dumps(report, indent=2))
    write_worksheet(out / report["worksheet"], name, report, plan)
    return report
