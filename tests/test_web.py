import io

import pyembroidery as pe
from PIL import Image

from monogram_digitizer.web.app import create_app


def _png():
    buf = io.BytesIO()
    img = Image.new("RGB", (200, 200), "white")
    img.paste((30, 60, 160), (40, 40, 160, 160))
    img.save(buf, "PNG")
    buf.seek(0)
    return buf


def test_digitize_round_trip(tmp_path):
    client = create_app(tmp_path).test_client()
    assert client.get("/").status_code == 200
    res = client.post("/api/digitize", data={
        "image": (_png(), "logo.png"), "image_width_mm": "40", "text": "AJB", "layout": "three",
        "letter_height_mm": "18", "formats": ["dst", "pes"], "name": "order 1042",
    }, content_type="multipart/form-data")
    assert res.status_code == 200, res.get_json()
    data = res.get_json()
    assert set(data["files"]) == {"dst", "pes"}
    dst = client.get(data["files"]["dst"])
    assert dst.status_code == 200
    path = tmp_path / "x.dst"
    path.write_bytes(dst.data)
    assert pe.read(str(path)).count_stitch_commands(pe.STITCH) > 500
    assert client.get(data["preview"]).status_code == 200
    assert client.get(data["report_url"]).status_code == 200


def test_rejects_bad_input(tmp_path):
    client = create_app(tmp_path).test_client()
    assert client.post("/api/digitize", data={"text": ""}).status_code == 400
    assert client.post("/api/digitize", data={"text": "A", "letter_height_mm": "abc"}).status_code == 400
    assert client.post("/api/digitize", data={"image": (io.BytesIO(b"x"), "evil.exe")},
                       content_type="multipart/form-data").status_code == 400
    assert client.get("/jobs/../../etc/passwd").status_code == 404
    assert client.get("/jobs/notanid/x.dst").status_code == 404


def test_photo_upload_and_worksheet(tmp_path):
    import numpy as np
    buf = io.BytesIO()
    y, x = np.mgrid[0:200, 0:260]
    img = np.stack([x * 0.9, y * 1.1, 255 - x * 0.8], axis=-1) + np.random.default_rng(0).normal(0, 8, (200, 260, 3))
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, "PNG")
    buf.seek(0)
    client = create_app(tmp_path).test_client()
    res = client.post("/api/digitize", data={
        "image": (buf, "photo.png"), "image_mode": "photo", "image_width_mm": "50", "max_colors": "6",
        "photo_shape": "circle", "photo_finish": "fast", "fabric_color": "ffffff", "needles": "12",
        "formats": ["dst"], "text": "",
    }, content_type="multipart/form-data")
    assert res.status_code == 200, res.get_json()
    data = res.get_json()
    assert data["report"]["image_mode"] == "photo"
    sheet = client.get(data["worksheet_url"])
    assert sheet.status_code == 200 and b"NEEDLE SET-UP" in sheet.data
    bad = client.post("/api/digitize", data={"text": "A", "fabric_color": "red;"})
    assert bad.status_code == 400
