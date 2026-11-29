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
    # colours are measured, not named: the operator picks the thread
    assert chart.threads[0].name == "Colour 1"
    r, g, b = (int(chart.threads[0].hex[i:i + 2], 16) for i in (1, 3, 5))
    assert r > g > b and r > 140          # a warm gold/tan shade, like the thread drawn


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
    assert main(["-i", str(path), "--mode", "copy", "-n", "a", "-o", str(tmp_path)]) == 2   # no thread chosen
    assert "Choose a thread for colour 1" in capsys.readouterr().err
    assert main(["-i", str(path), "--mode", "copy", "--thread", "T012", "-n", "a", "-o", str(tmp_path)]) == 0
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


# ---------------------------------------------------------------- exact size, pattern sheet, trace, threads
def test_replica_is_exact_size_with_pattern_sheet(tmp_path):
    path = tmp_path / "emb.png"
    Image.fromarray(embroidery_photo(motif(), 9, seed=5)[..., :3]).save(path)
    report = run(DesignRequest(image=str(path), image_mode="copy", original_width_mm=60, thread_colors=["T012"],
                               formats=["dst"], name="rep"), tmp_path)
    assert report["size_mm"][0] == pytest.approx(60, abs=0.6)
    assert report["chart"]["cross_mm"] == pytest.approx(60 / report["chart"]["stitches_wide"], abs=0.01)
    for f in report["chart"]["pattern_sheet"]:
        assert (tmp_path / f).stat().st_size > 1000
    assert (tmp_path / "rep-pattern.pdf").read_bytes()[:4] == b"%PDF"


def _satin_embroidery_photo(width_px=520):
    """A two-colour non-cross-stitch embroidery: a filled gold ring and a red bar, with thread texture."""
    rng = np.random.default_rng(0)
    h = int(width_px * 0.8)
    img = np.zeros((h, width_px, 3), np.float32)
    img[:] = (30, 60, 110)                                   # blue fabric
    ring = np.zeros((h, width_px), np.uint8)
    cv2.circle(ring, (width_px // 3, h // 2), width_px // 5, 1, width_px // 18)
    bar = np.zeros((h, width_px), np.uint8)
    cv2.rectangle(bar, (int(width_px * 0.62), int(h * 0.2)), (int(width_px * 0.82), int(h * 0.8)), 1, -1)
    stripes = (np.sin(np.arange(width_px)[None, :] * 1.3 + np.arange(h)[:, None] * 0.9) * 12)[..., None]
    img = np.where(ring[..., None] > 0, np.array((214, 168, 40), np.float32) + stripes, img)
    img = np.where(bar[..., None] > 0, np.array((170, 25, 35), np.float32) + stripes, img)
    img += rng.normal(0, 3, img.shape)
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (0, 0), 0.8)
    xs = np.nonzero((ring | bar).any(axis=0))[0]
    return img, (xs.max() - xs.min() + 1)


def test_trace_redraws_any_embroidery_at_exact_size(tmp_path):
    img, stitched_px = _satin_embroidery_photo()
    path = tmp_path / "satin.png"
    Image.fromarray(img).save(path)
    with pytest.raises(ValueError, match="Choose a thread"):
        run(DesignRequest(image=str(path), image_mode="trace", copy_threads=2, original_width_mm=80), tmp_path / "x")
    report = run(DesignRequest(image=str(path), image_mode="trace", copy_threads=2, original_width_mm=80,
                               thread_colors=["T012", "T021"], text="", formats=["dst"], name="tr"), tmp_path)
    assert report["image_mode"] == "trace"
    assert report["size_mm"][0] == pytest.approx(80, abs=1.5)        # embroidery width, not selection width
    measured = report["trace"]["measured_colours"]
    assert len(measured) == 2
    reds = [h for h in measured if int(h[1:3], 16) > 2 * int(h[3:5], 16)]
    golds = [h for h in measured if int(h[1:3], 16) > 150 and int(h[3:5], 16) > 110]
    assert reds and golds, measured
    names = {c["name"] for c in report["colors"]}
    assert names == {"Gold", "Red"}
    types = set().union(*(c["stitch_types"] for c in report["colors"]))
    assert types & {"satin", "fill"}
    assert (tmp_path / report["trace"]["drawing"]).exists()


def test_same_thread_may_be_chosen_for_two_colours(tmp_path):
    img, _ = _satin_embroidery_photo()
    path = tmp_path / "satin.png"
    Image.fromarray(img).save(path)
    report = run(DesignRequest(image=str(path), image_mode="trace", copy_threads=2, original_width_mm=60,
                               thread_colors=["T001", "T001"], text="", formats=["dst"]), tmp_path)
    assert {c["name"] for c in report["colors"]} == {"White"}


def test_web_requires_thread_choice_and_traces(tmp_path):
    img, _ = _satin_embroidery_photo()
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    png = buf.getvalue()
    upload = lambda: (io.BytesIO(png), "s.png")         # the test client closes each upload
    client = create_app(tmp_path).test_client()
    res = client.post("/api/extract", data={"image": upload(), "style": "trace", "copy_threads": "2",
                                            "original_width_mm": "80"}, content_type="multipart/form-data")
    assert res.status_code == 200, res.get_json()
    data = res.get_json()
    assert len(data["colours"]) == 2 and client.get(data["drawing"]).status_code == 200
    form = {"image_mode": "trace", "copy_threads": "2", "original_width_mm": "80", "text": "", "formats": ["dst"]}
    res = client.post("/api/digitize", data={**form, "image": upload()}, content_type="multipart/form-data")
    assert res.status_code == 400 and "Choose a thread" in res.get_json()["error"]
    res = client.post("/api/digitize", data={**form, "image": upload(), "thread_color_1": "T012",
                                             "thread_color_2": "T021"}, content_type="multipart/form-data")
    assert res.status_code == 200, res.get_json()
