import math

import numpy as np
import pyembroidery as pe
import pytest
from PIL import Image, ImageDraw
from shapely.geometry import box

from monogram_digitizer import stitches as st
from monogram_digitizer.config import settings_for
from monogram_digitizer.imaging import foreground_mask
from monogram_digitizer.pipeline import DesignRequest, run
from monogram_digitizer.planner import stroke_width_mm
from monogram_digitizer.threads import ThreadMatcher


def _logo(path, alpha=False):
    img = Image.new("RGBA" if alpha else "RGB", (400, 300), (0, 0, 0, 0) if alpha else "white")
    d = ImageDraw.Draw(img)
    d.rectangle([40, 40, 360, 260], fill="#1F2A44")       # navy block -> fill
    d.ellipse([140, 90, 260, 210], fill="#F5C518")        # yellow disc
    d.line([60, 250, 340, 250], fill="#D0202E", width=3)  # thin red line -> running
    img.save(path)
    return path


def _sewn(pattern):
    prev = None
    for x, y, cmd in pattern.stitches:
        cmd &= pe.COMMAND_MASK
        if cmd == pe.STITCH:
            if prev is not None:
                yield prev, (x, y)
            prev = (x, y)
        elif cmd in (pe.JUMP, pe.TRIM, pe.COLOR_CHANGE):
            prev = (x, y) if cmd == pe.JUMP else None


@pytest.mark.parametrize("fmt", ["dst", "pes", "jef", "exp", "vp3", "xxx"])
def test_every_format_round_trips(tmp_path, fmt):
    report = run(DesignRequest(text="AJB", layout="three", letter_height_mm=20, formats=[fmt]), tmp_path)
    pattern = pe.read(str(tmp_path / report["files"][fmt]))
    assert pattern is not None and pattern.count_stitch_commands(pe.STITCH) > 500


def test_image_and_monogram_production_limits(tmp_path):
    req = DesignRequest(image=str(_logo(tmp_path / "logo.png")), image_width_mm=50, max_colors=4,
                        text="Lee", layout="text", letter_height_mm=10, frame="square",
                        needles=6, formats=["dst", "pes"])
    report = run(req, tmp_path / "out")
    pattern = pe.read(str(tmp_path / "out" / report["files"]["dst"]))

    longest = max(math.dist(a, b) for a, b in _sewn(pattern)) / 10.0
    assert longest <= 7.05, "stitches must respect the max stitch length"
    assert longest <= 12.1  # hard DST limit

    names = [c["name"] for c in report["colors"]]
    assert {"Navy", "Sunflower", "Red"} <= set(names)
    assert report["hoop"]["fits"]
    w, h = report["size_mm"]
    assert 50 <= w <= 70 and h > 40
    assert (tmp_path / "out" / report["preview"]).exists()


def test_stitch_type_selection(tmp_path):
    report = run(DesignRequest(image=str(_logo(tmp_path / "logo.png")), image_width_mm=50,
                               formats=["dst"]), tmp_path / "out")
    kinds = {c["name"]: c["stitch_types"] for c in report["colors"]}
    assert "fill" in kinds["Navy"]
    assert "fill" in kinds["Sunflower"] or "satin" in kinds["Sunflower"]
    assert "run" in kinds["Red"]


def test_transparent_png_background():
    img = np.zeros((50, 50, 4), np.uint8)
    img[10:40, 10:40] = (200, 0, 0, 255)
    mask, bg = foreground_mask(img)
    assert bg is None and mask.sum() == 30 * 30


def test_enclosed_background_colour_is_kept():
    img = np.full((60, 60, 4), 255, np.uint8)
    img[10:50, 10:50, :3] = (120, 20, 40)
    img[25:35, 25:35, :3] = (250, 248, 240)  # near-white, enclosed
    mask, _ = foreground_mask(img)
    assert mask[30, 30] and not mask[2, 2]
    mask2, _ = foreground_mask(img, remove_enclosed=True)
    assert not mask2[30, 30]


def test_tatami_covers_region_with_short_stitches():
    runs = st.tatami(box(0, 0, 20, 10), 45, 0.4, 3.0)
    pts = [p for r in runs for p in r]
    assert len(pts) > 200
    for r in runs:
        for a, b in zip(r, r[1:]):
            assert math.dist(a, b) < 3.6


def test_satin_column_width():
    path = [(0.0, 0.0), (30.0, 0.0)]
    run_ = st.column(path, 3.0, 0.4, closed=False)
    ys = [abs(y) for _, y in run_]
    assert max(ys) == pytest.approx(1.5, abs=1e-6)


def test_stroke_width_ignores_wide_junctions():
    m = np.zeros((300, 300), bool)
    m[20:280, 100:140] = True   # 4 mm stem at 10 px/mm
    m[120:200, 90:200] = True   # one chunky junction
    assert stroke_width_mm(m, 10) < 6


def test_thread_matching():
    tm = ThreadMatcher()
    assert tm.resolve("navy").code == "T032"
    assert tm.resolve("#ffffff").name == "White"
    assert tm.nearest((210, 30, 45)).name in {"Red", "Cardinal"}


def test_towel_preset_is_denser():
    assert settings_for("towel").fill_spacing < settings_for("standard").fill_spacing
    with pytest.raises(ValueError):
        settings_for("leather")


def test_validation_errors(tmp_path):
    with pytest.raises(ValueError):
        run(DesignRequest(), tmp_path)
    with pytest.raises(ValueError):
        run(DesignRequest(text="AB", layout="three"), tmp_path)
    report = run(DesignRequest(text="M", layout="single", letter_height_mm=120, hoop="4x4"), tmp_path)
    assert not report["hoop"]["fits"] and report["warnings"]
