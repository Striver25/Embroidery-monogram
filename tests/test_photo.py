import math

import numpy as np
import pyembroidery as pe
import pytest
from PIL import Image
from shapely import affinity
from shapely.geometry import Point
from shapely.ops import unary_union

from monogram_digitizer import export, planner
from monogram_digitizer.config import settings_for
from monogram_digitizer.photo import looks_like_photo
from monogram_digitizer.pipeline import DesignRequest, build, run
from monogram_digitizer.threads import ThreadMatcher


def _photo(path):
    """Synthetic 'photo': smooth lit sphere over a gradient, with sensor noise."""
    h, w = 300, 400
    y, x = np.mgrid[0:h, 0:w]
    bg = np.stack([60 + 120 * x / w, 90 + 60 * y / h, 160 - 80 * x / w], axis=-1)
    d = np.hypot(x - 200, y - 150) / 110
    shade = np.clip(1 - d, 0, 1) ** 0.5
    sphere = np.stack([230 * shade, 140 * shade, 60 * shade], axis=-1)
    img = np.where((d < 1)[..., None], sphere, bg)
    img += np.random.default_rng(1).normal(0, 6, img.shape)
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)
    return path


def _sewn(pattern):
    prev = None
    for x, y, cmd in pattern.stitches:
        cmd &= pe.COMMAND_MASK
        if cmd == pe.STITCH:
            if prev is not None:
                yield prev, (x / 10, y / 10)
            prev = (x / 10, y / 10)
        elif cmd in (pe.JUMP, pe.TRIM, pe.COLOR_CHANGE):
            prev = (x / 10, y / 10) if cmd == pe.JUMP else None


def test_auto_detects_photo_and_stitches_realistically(tmp_path):
    img = _photo(tmp_path / "p.png")
    req = DesignRequest(image=str(img), image_width_mm=60, max_colors=6, needles=12,
                        photo_shape="rectangle", formats=["dst"])
    report = run(req, tmp_path / "out")
    assert report["image_mode"] == "photo"
    assert 2 <= len(report["colors"]) <= 6
    assert all("photo" in c["stitch_types"] for c in report["colors"])
    assert report["longest_stitch_mm"] <= 3.5          # no long connectors across the picture
    assert report["density"]["hotspot_mm2"] == 0       # one even layer, no stacking
    pattern = pe.read(str(tmp_path / "out" / report["files"]["dst"]))
    assert pattern.count_stitch_commands(pe.STITCH) > 3000
    assert (tmp_path / "out" / report["worksheet"]).read_text().count("Needle") >= 2


def test_artwork_is_not_mistaken_for_photo(tmp_path):
    img = Image.new("RGB", (300, 300), "white")
    img.paste((30, 60, 160), (50, 50, 250, 250))
    arr = np.array(img)
    arr = np.concatenate([arr, np.full(arr.shape[:2] + (1,), 255, np.uint8)], axis=2)
    assert not looks_like_photo(arr)


def test_fabric_colour_leaves_highlights_unstitched(tmp_path):
    img = _photo(tmp_path / "p.png")
    base = dict(image=str(img), image_mode="photo", image_width_mm=50, max_colors=6,
                photo_shape="rectangle", formats=["dst"])
    full = run(DesignRequest(**base), tmp_path / "a")
    light = run(DesignRequest(**base, fabric_color="#FFFFFF"), tmp_path / "b")
    assert light["stitch_count"] < full["stitch_count"]


def test_fast_finish_has_fewer_trims(tmp_path):
    img = _photo(tmp_path / "p.png")
    base = dict(image=str(img), image_mode="photo", image_width_mm=50, max_colors=6,
                photo_shape="oval", formats=["dst"])
    clean = run(DesignRequest(**base), tmp_path / "a")
    fast = run(DesignRequest(**base, photo_finish="fast"), tmp_path / "b")
    assert fast["trims"] < clean["trims"]


def test_photo_colours_limited_to_needles(tmp_path):
    img = _photo(tmp_path / "p.png")
    report = run(DesignRequest(image=str(img), image_mode="photo", image_width_mm=40, max_colors=10,
                               needles=4, formats=["dst"]), tmp_path)
    assert len(report["colors"]) <= 4 and report["needle_plan"]["rethreads"] == 0


@pytest.mark.parametrize("height", [8.0, 10.0, 12.0])
def test_no_travel_stitches_across_open_fabric(height):
    """Letters like 'E' and gaps between letters must not get connector stitches."""
    s = settings_for("standard")
    comp = build(DesignRequest(text="Eileen", layout="text", letter_height_mm=height), s, ThreadMatcher())
    blocks = planner.plan(comp.layers, s)
    pattern = export.build_pattern(blocks, s)
    allpts = np.array([p for b in blocks if b.runs for r in b.runs for p in r])
    cx, cy = (allpts.min(axis=0) + allpts.max(axis=0)) / 2
    shapes = [poly for layer in comp.layers
              for poly in planner.mask_to_polygons(layer.mask, s.px_per_mm, layer.origin_mm)]
    letters = affinity.translate(unary_union(shapes), -cx, -cy)
    outside = [(a, b) for a, b in _sewn(pattern)
               if math.dist(a, b) > 0.8 and letters.distance(Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)) > 0.3]
    assert not outside, f"{len(outside)} stitches cross open fabric, e.g. {outside[:2]}"


def test_dst_label_and_single_stop_for_same_thread(tmp_path):
    report = run(DesignRequest(text="AB", layout="text", letter_height_mm=15, frame="circle",
                               name="Order 1042 Smith", formats=["dst"]), tmp_path)
    assert report["color_changes"] == 0          # text + frame in the same thread: no stop
    header = (tmp_path / report["files"]["dst"]).read_bytes()[:20]
    assert header.startswith(b"LA:Order-1042-Smit")
