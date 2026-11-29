"""Small web front end: upload artwork, type the monogram, get machine files.

Run:  python -m monogram_digitizer.web.app   (then open http://127.0.0.1:5000)
"""
from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from ..config import DEFAULT_HOOP, DEFAULT_MACHINE, FABRICS, FORMATS, HOOPS, MACHINES
from ..lettering import FRAMES, LAYOUTS
from ..photo import SHAPES
from ..pipeline import DesignRequest, run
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
                               photo_shapes=SHAPES)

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
            )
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

    @app.get("/jobs/<job_id>/<path:filename>")
    def job_file(job_id, filename):
        if not JOB_RE.match(job_id):
            abort(404)
        return send_from_directory(jobs / job_id, filename, as_attachment=not filename.endswith((".png", ".txt")))

    return app


if __name__ == "__main__":
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)))
