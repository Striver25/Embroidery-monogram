"""Small web front end: upload artwork, type the monogram, get machine files.

Run:  python -m monogram_digitizer.web.app   (then open http://127.0.0.1:5000)
"""
from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from ..config import DEFAULT_HOOP, DEFAULT_MACHINE, FABRICS, FORMATS, HOOPS, MACHINES
from ..lettering import FRAMES, LAYOUTS
from ..photo import SHAPES
from ..extract import Chart, extract_chart, render_chart
from ..imaging import load_rgba
from ..pipeline import DesignRequest, run
from ..trace import render_trace, trace_embroidery
from ..threads import ThreadMatcher
from ..threads import DEFAULT_PALETTE

JOB_RE = re.compile(r"^[0-9a-f]{32}$")
ALLOWED_IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def _hex_or_none(value: str) -> str | None:
    v = value.strip()
    if not v:
        return None
    if not re.fullmatch(r"#?[0-9A-Fa-f]{6}", v):
        raise ValueError("Fabric colour must be a hex colour like #FFFFFF.")
    return v if v.startswith("#") else "#" + v


def _crop_or_none(value: str):
    v = (value or "").strip()
    if not v:
        return None
    try:
        crop = tuple(float(x) for x in v.split(","))
    except ValueError:
        raise ValueError("Invalid selection.")
    if len(crop) != 4 or not all(0.0 <= c <= 1.0 for c in crop) or crop[2] <= crop[0] or crop[3] <= crop[1]:
        raise ValueError("Invalid selection.")
    return crop


def _float_or_none(value: str, lo: float, hi: float, name: str):
    v = (value or "").strip()
    if not v:
        return None
    try:
        x = float(v)
    except ValueError:
        raise ValueError(f"Invalid number for {name}")
    if not lo <= x <= hi:
        raise ValueError(f"{name} must be between {lo:g} and {hi:g} mm.")
    return x


def _int_or_none(value: str, lo: int, hi: int, name: str):
    v = (value or "").strip()
    if not v:
        return None
    try:
        n = int(v)
    except ValueError:
        raise ValueError(f"Invalid number for {name}")
    if not lo <= n <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}.")
    return n


def create_app(jobs_dir: str | Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
    jobs = Path(jobs_dir or os.environ.get("MONOGRAM_JOBS_DIR", "jobs")).resolve()
    jobs.mkdir(parents=True, exist_ok=True)

    @app.get("/")
    def index():
        return render_template("index.html", fabrics=list(FABRICS), hoops=HOOPS, formats=FORMATS,
                               machines=MACHINES, default_machine=DEFAULT_MACHINE, default_hoop=DEFAULT_HOOP,
                               layouts=LAYOUTS, frames=FRAMES, palette=DEFAULT_PALETTE,
                               photo_shapes=SHAPES,
                               palette_json=[{"code": t.code, "name": t.name, "hex": t.hex} for t in DEFAULT_PALETTE])

    @app.post("/api/digitize")
    def digitize():
        f = request.form
        image = None
        upload = request.files.get("image")
        if upload and upload.filename:
            if Path(upload.filename).suffix.lower() not in ALLOWED_IMAGES:
                return jsonify(error="Upload a PNG, JPG, WEBP, BMP or GIF image."), 400
            image = upload.read()

        def num(name, default, cast=float):
            try:
                return cast(f.get(name, default))
            except (TypeError, ValueError):
                raise ValueError(f"Invalid number for {name}")

        try:
            formats = [x for x in f.getlist("formats") if x in FORMATS] or ["dst"]
            chart = None
            if f.get("chart_json"):
                try:
                    chart = json.loads(f["chart_json"])
                except json.JSONDecodeError:
                    raise ValueError("The chart could not be read.")
                Chart.from_json(chart)  # validate early
            req = DesignRequest(
                image=image,
                image_mode=f.get("image_mode", "auto"),
                photo_shape=f.get("photo_shape", "oval"),
                photo_finish=f.get("photo_finish", "clean"),
                fabric_color=_hex_or_none(f.get("fabric_color", "")),
                image_width_mm=num("image_width_mm", 60),
                max_colors=num("max_colors", 6, int),
                remove_enclosed=f.get("remove_enclosed") == "on",
                text=f.get("text", "")[:40],
                layout=f.get("layout", "three"),
                letter_height_mm=num("letter_height_mm", 25),
                text_color=f.get("text_color", "T032"),
                frame=f.get("frame", "none"),
                frame_color=f.get("frame_color") or None,
                fabric=f.get("fabric", "standard"),
                machine=f.get("machine", DEFAULT_MACHINE),
                hoop=f.get("hoop", DEFAULT_HOOP),
                needles=num("needles", 12, int),
                formats=formats,
                name=f.get("name") or "design",
                chart=chart,
                crop=_crop_or_none(f.get("crop", "")),
                copy_threads=_int_or_none(f.get("copy_threads", ""), 1, 6, "Colours") or 1,
                stitches_across=_int_or_none(f.get("stitches_across", ""), 3, 600, "Stitches across"),
                symmetry=f.get("symmetry", "auto"),
                cross_mm=num("cross_mm", 2.5),
                original_width_mm=_float_or_none(f.get("original_width_mm", ""), 5, 500, "Width on the garment"),
                cross_bold=f.get("cross_bold", "on") == "on",
                thread_colors=[f.get(f"thread_color_{i}", "") for i in range(1, 7)],
            )
            if chart is not None:
                req.image = None
            if not (5 <= req.image_width_mm <= 400 and 3 <= req.letter_height_mm <= 200
                    and 1 <= req.max_colors <= 15 and 1 <= req.needles <= 20):
                raise ValueError("A size or count is outside the supported range.")
            job_id = uuid.uuid4().hex
            report = run(req, jobs / job_id)
        except (ValueError, FileNotFoundError) as e:
            return jsonify(error=str(e)), 400
        except Exception as e:  # surface unexpected failures without a stack trace page
            app.logger.exception("digitize failed")
            return jsonify(error=f"Digitizing failed: {e}"), 500
        base = f"/jobs/{job_id}/"
        return jsonify(id=job_id, report=report, preview=base + report["preview"],
                       density=base + report["density_map"], report_url=base + report["report_file"],
                       worksheet_url=base + report["worksheet"],
                       files={k: base + v for k, v in report["files"].items()})

    @app.post("/api/extract")
    def extract():
        """Read a cross-stitch chart from a photo of embroidery (for the chart editor)."""
        f = request.form
        upload = request.files.get("image")
        if not upload or not upload.filename:
            return jsonify(error="Choose a photo of the embroidery first."), 400
        if Path(upload.filename).suffix.lower() not in ALLOWED_IMAGES:
            return jsonify(error="Upload a PNG, JPG, WEBP, BMP or GIF image."), 400
        style = f.get("style", "cross")
        if style == "trace":
            try:
                width = _float_or_none(f.get("original_width_mm", ""), 5, 500, "Width on the garment")
                if not width:
                    raise ValueError("Enter the width of the embroidery as measured on the garment (mm).")
                tr = trace_embroidery(load_rgba(upload.read()), width, 10.0,
                                      crop=_crop_or_none(f.get("crop", "")),
                                      n_threads=_int_or_none(f.get("copy_threads", ""), 1, 6, "Colours") or 1)
            except ValueError as e:
                return jsonify(error=str(e)), 400
            except Exception as e:
                app.logger.exception("trace failed")
                return jsonify(error=f"Reading the embroidery failed: {e}"), 500
            job_id = uuid.uuid4().hex
            (jobs / job_id).mkdir(parents=True)
            render_trace(tr, jobs / job_id / "drawing.png")
            return jsonify(id=job_id, style="trace", colours=tr.colours, fabric_hex=tr.fabric_hex,
                           size_mm=[round(v, 1) for v in tr.size_mm], drawing=f"/jobs/{job_id}/drawing.png")
        try:
            symmetry = f.get("symmetry", "auto")
            if symmetry not in ("auto", "on", "off"):
                raise ValueError("Symmetry must be auto, on or off.")
            chart, dbg = extract_chart(
                load_rgba(upload.read()), ThreadMatcher(), crop=_crop_or_none(f.get("crop", "")),
                n_threads=_int_or_none(f.get("copy_threads", ""), 1, 6, "Colours") or 1,
                stitches_across=_int_or_none(f.get("stitches_across", ""), 3, 600, "Stitches across"),
                symmetry=symmetry)
        except ValueError as e:
            return jsonify(error=str(e)), 400
        except Exception as e:
            app.logger.exception("extract failed")
            return jsonify(error=f"Reading the embroidery failed: {e}"), 500
        job_id = uuid.uuid4().hex
        d = jobs / job_id
        d.mkdir(parents=True)
        import cv2
        cv2.imwrite(str(d / "overlay.png"), dbg["overlay_bgr"])
        render_chart(chart, d / "chart.png")
        return jsonify(id=job_id, style="cross", chart=chart.to_json(), overlay=f"/jobs/{job_id}/overlay.png",
                       chart_image=f"/jobs/{job_id}/chart.png")

    @app.get("/jobs/<job_id>/<path:filename>")
    def job_file(job_id, filename):
        if not JOB_RE.match(job_id):
            abort(404)
        return send_from_directory(jobs / job_id, filename, as_attachment=not filename.endswith((".png", ".txt")))

    return app


if __name__ == "__main__":
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)))
