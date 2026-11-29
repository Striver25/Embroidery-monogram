import json

import pytest

from monogram_digitizer.cli import main
from monogram_digitizer.config import DEFAULT_MACHINE, MACHINES, fits_hoop
from monogram_digitizer.pipeline import DesignRequest, run


def test_default_machine_is_tajima_jcs_t1201():
    m = MACHINES[DEFAULT_MACHINE]
    assert DEFAULT_MACHINE == "tajima-jcs-t1201" and m["format"] == "dst" and m["needles"] == 12


def test_cli_uses_machine_defaults(tmp_path, capsys):
    assert main(["-t", "AJB", "-n", "job", "-o", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert list(out["files"]) == ["dst"]
    report = json.loads((tmp_path / "job-report.json").read_text())
    assert report["needles"] == 12 and "JCS-T1201" in report["machine"]
    assert "Tajima JCS-T1201" in (tmp_path / "job-worksheet.txt").read_text()


def test_cli_other_machine(tmp_path, capsys):
    assert main(["-t", "A", "--layout", "single", "--machine", "brother", "-o", str(tmp_path)]) == 0
    assert list(json.loads(capsys.readouterr().out)["files"]) == ["pes"]


@pytest.mark.parametrize("w,h,ok", [(80, 80, True), (100, 70, True), (90, 90, False), (120, 40, False)])
def test_round_hoop_checks_the_corners(w, h, ok):
    # round-15cm: ~130 mm usable diameter, 5 mm margin -> diagonal must be <= 125 mm
    assert fits_hoop("round-15cm", w, h)[0] is ok


def test_round_hoop_warning(tmp_path):
    report = run(DesignRequest(text="M", layout="single", letter_height_mm=110, hoop="round-12cm"), tmp_path)
    assert not report["hoop"]["fits"]
    assert any("usable diameter" in w for w in report["warnings"])


def test_unknown_machine_rejected(tmp_path):
    with pytest.raises(ValueError):
        run(DesignRequest(text="A", machine="nope"), tmp_path)


def test_photo_leaves_needles_for_monogram_thread(tmp_path):
    from tests.test_photo import _photo
    img = _photo(tmp_path / "p.png")
    report = run(DesignRequest(image=str(img), image_mode="photo", image_width_mm=50, max_colors=12,
                               needles=6, text="Ann", layout="text", letter_height_mm=8,
                               text_color="T032", formats=["dst"]), tmp_path / "out")
    assert len({c["code"] for c in report["colors"]}) <= 6
    assert report["needle_plan"]["rethreads"] == 0
    assert not any("re-thread" in w for w in report["warnings"])
