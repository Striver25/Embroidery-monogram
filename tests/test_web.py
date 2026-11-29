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
