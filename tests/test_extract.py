"""Reading cross-stitch from photos, and sewing charts as machine cross stitch."""
import io
import json
import math

import cv2
import numpy as np
import pyembroidery as pe
import pytest
from PIL import Image

from monogram_digitizer import export
from monogram_digitizer.cli import main
from monogram_digitizer.config import settings_for
from monogram_digitizer.extract import Chart, chart_blocks, extract_chart
from monogram_digitizer.pipeline import DesignRequest, run
from monogram_digitizer.threads import Thread, ThreadMatcher
from monogram_digitizer.web.app import create_app


# ---------------------------------------------------------------- synthetic embroidery photos
def motif(n=31):
    """A tatreez-style test chart: concentric diamonds of single crosses plus a tassel."""
    g = np.zeros((n + 8, n), np.int16)
    c = n // 2
    for y in range(n):
        for x in range(n):
            d = abs(x - c) + abs(y - c)
            if d in (3, 7, 11) or d <= 1:
                g[y, x] = 1
    for y in range(n, n + 8):
        for x in (c - 2, c - 1, c + 1, c + 2):
            g[y, x] = 1
    g[n - 4:n, c] = 1
    return g


def embroidery_photo(chart, pitch, angle=0.0, blur=0.8, seed=0,
                     thread=(205, 160, 105), fabric=(28, 85, 55)):
    """Crosses drawn at ``pitch`` px on textured fabric, tilted, blurred, JPEG-compressed."""
    rng = np.random.default_rng(seed)
    H, W = chart.shape
    m, S = 3 * pitch, 4
    hs, ws = int((H * pitch + 2 * m) * S), int((W * pitch + 2 * m) * S)
    img = np.zeros((hs, ws, 3), np.float32)
    img[:] = fabric
    img += rng.normal(0, 4, img.shape)
    th = max(1, int(pitch * S * 0.22))
    for r, c in zip(*np.nonzero(chart)):
        x0, y0, q = (m + c * pitch) * S, (m + r * pitch) * S, pitch * S
        k = 0.12 * q
        col = np.array(thread, np.float32) * rng.uniform(0.9, 1.08)
        cv2.line(img, (int(x0 + k), int(y0 + q - k)), (int(x0 + q - k), int(y0 + k)), col.tolist(), th, cv2.LINE_AA)
        cv2.line(img, (int(x0 + k), int(y0 + k)), (int(x0 + q - k), int(y0 + q - k)), (col * 1.08).tolist(), th, cv2.LINE_AA)
    img *= np.linspace(0.85, 1.1, ws)[None, :, None]          # uneven light
    img = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (ws // S, hs // S), interpolation=cv2.INTER_AREA)
    if angle:
        M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, img.shape[1::-1], borderMode=cv2.BORDER_REFLECT)
    img = cv2.GaussianBlur(img, (0, 0), blur)
    ok, enc = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
    rgb = cv2.imdecode(enc, 1)[..., ::-1]
    return np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])


def iou(truth, got):
    """Overlap of stitched squares at the best alignment (charts are trimmed)."""
    def trim(a):
        ys, xs = np.nonzero(a)
        return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    t, g = trim(truth > 0).astype(np.uint8), trim(got > 0).astype(np.uint8)
    best = 0.0
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            H = max(t.shape[0], g.shape[0]) + 6
            W = max(t.shape[1], g.shape[1]) + 6
            A, B = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
            A[3:3 + t.shape[0], 3:3 + t.shape[1]] = t
            B[3 + dy:3 + dy + g.shape[0], 3 + dx:3 + dx + g.shape[1]] = g
            best = max(best, (A & B).sum() / max(1, (A | B).sum()))
    return best


# ---------------------------------------------------------------- reading
@pytest.mark.parametrize("pitch,angle,blur", [(9, 0.0, 0.8), (9, 3.0, 0.8), (6, 0.0, 0.8), (12, 2.0, 1.6)])
def test_reads_chart_from_photo(pitch, angle, blur):
    truth = motif()
    chart, _ = extract_chart(embroidery_photo(truth, pitch, angle, blur, seed=pitch), ThreadMatcher(),
                             symmetry="off")
    assert iou(truth, chart.cells) >= 0.95
    assert chart.info["stitch_px"][0] == pytest.approx(pitch, rel=0.04)
    assert abs(chart.info["straightened_deg"] + angle) <= 0.6
    assert chart.threads[0].name in {"Tan", "Camel", "Gold", "Old Gold", "Skin Medium"}


def test_stitch_count_override_and_crop():
    truth = motif()
    img = embroidery_photo(truth, 8, seed=3)
    h, w = img.shape[:2]
    # select exactly the stitched area plus a little fabric; tell it how many crosses that is
    m = 3 * 8
    crop = (m - 4, m - 4, m + truth.shape[1] * 8 + 4, m + truth.shape[0] * 8 + 4)
    chart, _ = extract_chart(img, ThreadMatcher(), crop=crop, stitches_across=truth.shape[1] + 1,
                             symmetry="off")
    assert iou(truth, chart.cells) >= 0.9


def test_symmetry_completes_cut_off_motif():
    truth = motif()
    img = embroidery_photo(truth, 9, seed=9)
    cut = img[:, : int(img.shape[1] * 0.62)]          # right part of the motif out of frame
    chart, _ = extract_chart(cut, ThreadMatcher(), symmetry="on")
    assert chart.info["symmetry"]["applied"]
    assert iou(truth, chart.cells) >= 0.9


def test_plain_fabric_is_rejected():
    plain = np.dstack([np.full((200, 200, 3), (30, 90, 60), np.uint8), np.full((200, 200), 255, np.uint8)])
    with pytest.raises(ValueError):
        extract_chart(plain, ThreadMatcher())


def test_chart_json_round_trip(tmp_path):
    c = Chart(np.array([[0, 1, 2], [1, 0, 0]], np.int16),
              [Thread("T012", "Gold", "#D4A017"), Thread("T001", "White", "#FFFFFF")], "#204131")
    c.save(tmp_path / "c.json")
    d = Chart.load(tmp_path / "c.json")
    assert (d.cells == c.cells).all() and d.threads == c.threads
    with pytest.raises(ValueError):
        Chart.from_json({"rows": [".1", "..."], "threads": []})
    with pytest.raises(ValueError):
        Chart.from_json({"rows": ["3"], "threads": [{"code": "a", "name": "b", "hex": "#000000"}]})


# ---------------------------------------------------------------- sewing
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


@pytest.mark.parametrize("bold", [True, False])
def test_cross_stitch_has_every_leg_and_no_visible_travel(bold):
    cells = motif()
    chart = Chart(cells, [Thread("T001", "White", "#FFFFFF")])
    cell = 2.5
    blocks, size = chart_blocks(chart, cell, bold=bold)
    assert size == (cells.shape[1] * cell, cells.shape[0] * cell)
    on = cells > 0
    legs = set()
    for run_ in blocks[0].runs:
        for a, b in zip(run_, run_[1:]):
            dx, dy = (b[0] - a[0]) / cell, (b[1] - a[1]) / cell
            # every sewn move runs along a cross leg (diagonal) inside a stitched square
            assert abs(abs(dx) - abs(dy)) < 1e-6 and abs(dx) <= 1 + 1e-6, (a, b)
            mx, my = (a[0] + b[0]) / 2 / cell, (a[1] + b[1]) / 2 / cell
            r, c = int(math.floor(my)), int(math.floor(mx))
            assert on[r, c], f"stitch over empty square {(r, c)}"
            legs.add((r, c, "/" if dx * dy < 0 else "\\"))
    for r, c in zip(*np.nonzero(on)):
        assert (r, c, "/") in legs and (r, c, "\\") in legs


def test_diagonal_lines_need_no_trims():
    cells = np.eye(12, dtype=np.int16)[::-1] + np.eye(12, dtype=np.int16)  # an X of single crosses
    cells[cells > 1] = 1
    s = settings_for("standard")
    blocks, _ = chart_blocks(Chart(cells, [Thread("T001", "White", "#FFFFFF")]), 2.5)
    pattern = export.build_pattern(blocks, s)
    # two diagonals crossing: at most a couple of trims, not one per cross
    assert pattern.count_stitch_commands(pe.TRIM) <= 4


# ---------------------------------------------------------------- pipeline, CLI, web
def test_pipeline_copy_recolour(tmp_path):
    img = embroidery_photo(motif(), 9, seed=1)
    path = tmp_path / "emb.jpg"
    Image.fromarray(img[..., :3]).save(path)
    report = run(DesignRequest(image=str(path), image_mode="copy", cross_mm=2.0, thread_colors=["T023"],
                               fabric_color="#F3EBD9", text="Mona", layout="text", letter_height_mm=8,
                               formats=["dst"], name="copy"), tmp_path / "out")
    assert report["image_mode"] == "copy"
    assert report["colors"][0]["name"] == "Burgundy" and "cross" in report["colors"][0]["stitch_types"]
    assert report["chart"]["crosses"] > 100
    for key in ("file", "image", "overlay"):
        assert (tmp_path / "out" / report["chart"][key]).exists()
    stitched_cols = np.nonzero((motif() > 0).any(axis=0))[0]
    width_crosses = stitched_cols.max() - stitched_cols.min() + 1      # 23 crosses wide
    w, h = report["size_mm"]
    assert w == pytest.approx(width_crosses * 2.0, abs=1.0)
    assert pe.read(str(tmp_path / "out" / report["files"]["dst"])).count_stitch_commands(pe.STITCH) > 1000


def test_cli_copy_then_sew_edited_chart(tmp_path, capsys):
    path = tmp_path / "emb.png"
    Image.fromarray(embroidery_photo(motif(), 9, seed=2)[..., :3]).save(path)
    assert main(["-i", str(path), "--mode", "copy", "-n", "a", "-o", str(tmp_path)]) == 0
    capsys.readouterr()
    chart = json.loads((tmp_path / "a-chart.json").read_text())
    chart["rows"][0] = "1" * len(chart["rows"][0])          # edit: fill the top row
    (tmp_path / "edited.json").write_text(json.dumps(chart))
    assert main(["--chart", str(tmp_path / "edited.json"), "--thread", "T001", "--cross-mm", "3",
                 "-n", "b", "-o", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "White" in out["colors"][0]
    sewn = json.loads((tmp_path / "b-chart.json").read_text())
    assert sewn["rows"][0] == chart["rows"][0]


def test_web_extract_then_digitize_chart(tmp_path):
    buf = io.BytesIO()
    Image.fromarray(embroidery_photo(motif(), 9, seed=4)[..., :3]).save(buf, "PNG")
    client = create_app(tmp_path).test_client()
    buf.seek(0)
    res = client.post("/api/extract", data={"image": (buf, "emb.png"), "crop": "0.02,0.02,0.98,0.98",
                                            "symmetry": "off"}, content_type="multipart/form-data")
    assert res.status_code == 200, res.get_json()
    data = res.get_json()
    assert client.get(data["overlay"]).status_code == 200
    res = client.post("/api/digitize", data={"image_mode": "copy", "chart_json": json.dumps(data["chart"]),
                                             "thread_color_1": "T001", "cross_mm": "2.5", "text": "",
                                             "formats": ["dst"]})
    assert res.status_code == 200, res.get_json()
    assert res.get_json()["report"]["image_mode"] == "copy"
    bad = client.post("/api/digitize", data={"image_mode": "copy", "chart_json": "{not json"})
    assert bad.status_code == 400
    bad = client.post("/api/extract", data={"image": (io.BytesIO(b"x"), "a.png"), "crop": "1,2,3"},
                      content_type="multipart/form-data")
    assert bad.status_code == 400
