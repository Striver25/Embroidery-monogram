"""Command line: python -m monogram_digitizer --help"""
from __future__ import annotations

import argparse
import json
import sys

from .config import DEFAULT_HOOP, DEFAULT_MACHINE, FABRICS, FORMATS, HOOPS, MACHINES
from .lettering import FRAMES, LAYOUTS
from .pipeline import DesignRequest, run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="monogram_digitizer",
                                description="Convert a picture and/or monogram into machine embroidery files.")
    p.add_argument("-i", "--image", help="PNG/JPG artwork (logo, crest, line art)")
    p.add_argument("--mode", choices=["auto", "artwork", "photo", "copy", "trace"], default="auto",
                   help="artwork = clean shapes; photo = realistic photo stitch; copy = cross-stitch replica "
                        "of an existing embroidery; trace = exact trace of any embroidery (default: detect)")
    p.add_argument("--width", type=float, default=60.0, help="stitched width of the picture in mm")
    p.add_argument("--colors", type=int, default=6, help="maximum thread colours for the picture")
    p.add_argument("--photo-shape", choices=["rectangle", "oval", "circle", "cutout"], default="oval")
    p.add_argument("--photo-finish", choices=["clean", "fast"], default="clean",
                   help="clean: no visible connectors, more trims; fast: fewer trims")
    p.add_argument("--photo-angle", type=float, default=0.0, help="photo stitch row direction in degrees")
    p.add_argument("--photo-detail", action="store_true", help="extra running stitch on strong dark edges")
    p.add_argument("--fabric-color", help="hex colour of the garment; photo highlights let it show through")
    p.add_argument("--bg-tolerance", type=float, default=28.0, help="background removal tolerance")
    p.add_argument("--keep-background", action="store_true", help="stitch the whole image, background included")
    p.add_argument("--remove-enclosed", action="store_true",
                   help="also remove background-coloured areas enclosed by the artwork")
    g = p.add_argument_group("copy existing embroidery (--mode copy / trace)")
    g.add_argument("--original-width", type=float,
                   help="width of the embroidery measured on the garment (mm): copy at exactly the same size "
                        "(required for --mode trace)")
    g.add_argument("--crop", help="area of the photo to read: x0,y0,x1,y1 in pixels (or fractions 0-1)")
    g.add_argument("--stitches-across", type=int, help="number of crosses across the selected area "
                   "(use when automatic detection picks the wrong size)")
    g.add_argument("--symmetry", choices=["auto", "on", "off"], default="auto",
                   help="mirror-symmetry assist for traditional motifs")
    g.add_argument("--copy-threads", type=int, default=1, help="number of thread colours in the embroidery")
    g.add_argument("--cross-mm", type=float, default=2.5, help="size of one cross on the new work (mm)")
    g.add_argument("--fine", action="store_true", help="sew each cross leg once instead of three times")
    g.add_argument("--chart", help="sew a chart JSON (e.g. one you edited) instead of reading a photo")
    g.add_argument("--thread", action="append", default=[],
                   help="thread for colour 1, 2, ... (code, name or hex), repeat per colour. Required: "
                        "the software does not choose threads for copied embroidery")
    p.add_argument("-t", "--text", default="", help="monogram initials or text")
    p.add_argument("--layout", choices=LAYOUTS, default="three")
    p.add_argument("--letter-height", type=float, default=25.0, help="capital letter height in mm")
    p.add_argument("--font", help="path to a .ttf/.otf font")
    p.add_argument("--text-color", default="T032", help="thread code, name or hex (default Navy)")
    p.add_argument("--frame", choices=FRAMES, default="none")
    p.add_argument("--frame-color")
    p.add_argument("--fabric", choices=list(FABRICS), default="standard")
    p.add_argument("--machine", choices=list(MACHINES), default=DEFAULT_MACHINE,
                   help="sets the default format and needle count (default: Tajima JCS-T1201)")
    p.add_argument("--hoop", choices=list(HOOPS), default=DEFAULT_HOOP)
    p.add_argument("--needles", type=int, help="override the machine's needle count")
    p.add_argument("-f", "--format", action="append", choices=list(FORMATS),
                   help="output format, repeatable (default dst)")
    p.add_argument("--palette", help="JSON thread chart for your brand")
    p.add_argument("-n", "--name", default="design")
    p.add_argument("-o", "--out", default="output")
    a = p.parse_args(argv)

    req = DesignRequest(image=a.image, image_mode=a.mode, image_width_mm=a.width, max_colors=a.colors,
                        photo_shape=a.photo_shape, photo_finish=a.photo_finish, photo_angle=a.photo_angle,
                        photo_detail=a.photo_detail, fabric_color=a.fabric_color,
                        background_tolerance=a.bg_tolerance, keep_background=a.keep_background,
                        remove_enclosed=a.remove_enclosed,
                        text=a.text, layout=a.layout, letter_height_mm=a.letter_height, font_path=a.font,
                        text_color=a.text_color, frame=a.frame, frame_color=a.frame_color, fabric=a.fabric,
                        machine=a.machine, hoop=a.hoop,
                        needles=a.needles or MACHINES[a.machine]["needles"],
                        formats=a.format or [MACHINES[a.machine]["format"]], palette_path=a.palette,
                        name=a.name)
    if a.crop:
        try:
            crop = tuple(float(v) for v in a.crop.split(","))
            assert len(crop) == 4
        except (ValueError, AssertionError):
            print("error: --crop must be x0,y0,x1,y1", file=sys.stderr)
            return 2
        req.crop = crop
    req.copy_threads, req.stitches_across, req.symmetry = a.copy_threads, a.stitches_across, a.symmetry
    req.cross_mm, req.cross_bold, req.thread_colors = a.cross_mm, not a.fine, a.thread
    req.original_width_mm = a.original_width
    if a.chart:
        import json as _json
        req.chart = _json.loads(open(a.chart).read())
        req.image = None
    try:
        report = run(req, a.out)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    summary = {k: report[k] for k in ("image_mode", "size_mm", "stitch_count", "trims", "color_changes",
                                      "estimated_minutes", "files", "warnings")}
    if "chart" in report:
        c = report["chart"]
        summary["chart"] = (f"{c['stitches_wide']} x {c['stitches_high']} crosses, {c['crosses']} stitched, "
                            f"read at {c.get('stitch_px', '?')} px per cross -> {c['file']}, {c['image']}")
    if "trace" in report:
        t = report["trace"]
        summary["trace"] = f"{t['size_mm'][0]} x {t['size_mm'][1]} mm, measured colours {t['measured_colours']} -> {t['drawing']}"
    summary["colors"] = [f"{c['sequence']}. {c['code']} {c['name']} ({c['stitches']} st, ~{c['thread_m']} m)"
                         for c in report["colors"]]
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
