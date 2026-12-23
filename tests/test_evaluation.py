import json

import numpy as np
import pytest

from app.ui.evaluation_view import interval, lung_metrics
from scripts.evaluate_lungs import overlap
from src.models.cxr import FILES, ROOT


def test_overlap():
    reference = np.array([True, True, False])
    assert overlap(reference, reference) == (1, 1)
    assert overlap(~reference, reference) == (0, 0)
    assert overlap(np.array([False, True, True]), reference) == pytest.approx(
        (0.5, 1 / 3)
    )
    with pytest.raises(ValueError):
        overlap(reference, np.zeros_like(reference))
    with pytest.raises(ValueError):
        overlap(reference[:1], reference)


def test_sparse_interval():
    assert interval(0, 0) == "Unavailable"
    assert interval(0, 10).endswith("27.8%")
    assert interval(1, 10).startswith("72.2%")


def test_benchmark_validation(tmp_path):
    path = tmp_path / "metrics.json"
    data = {
        "weights": list(FILES.values())[1],
        "images": 138,
        "resolution": 512,
        "target": "Combined lungs",
        "dice": {"mean": 0.9, "ci95": [0.85, 0.95]},
        "iou": {"mean": 0.8, "ci95": [0.75, 0.85]},
    }
    path.write_text(json.dumps(data))
    assert lung_metrics(path) == data
    for change in [
        {"weights": "stale"},
        {"images": 1},
        {"dice": {"mean": 0.9, "ci95": [0.95, 0.85]}},
    ]:
        path.write_text(json.dumps(data | change))
        with pytest.raises(ValueError):
            lung_metrics(path)


def test_no_gemini_key(monkeypatch):
    from src.reasoning import rag

    monkeypatch.setattr(rag, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        rag.literature_brief("Effusion")


def test_dashboard_modes():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=90).run()
    assert not app.exception
    assert any("Sensitivity 95% CI" in table.value for table in app.dataframe)
    app.sidebar.selectbox[0].select("Synthetic CT viewer").run()
    assert not app.exception and app.slider[0].max == 32
    app.sidebar.selectbox[0].select("DICOM CT viewer").run()
    assert not app.exception and not app.slider
    assert "volume" not in app.session_state
    assert not any(b.label == "Analyze Case" for b in app.button)
    from tests.test_ct_series import make_slice

    if hasattr(app.sidebar, "file_uploader"):
        app.sidebar.file_uploader[0].set_value(
            [
                (f"{z}.dcm", make_slice(z).getvalue(), "application/dicom")
                for z in (2, 1)
            ]
        ).run()
        assert not app.exception and app.slider[0].max == 2
        assert app.session_state["volume"][:, 0, 0].tolist() == [-998, -996]
        app.sidebar.selectbox[0].select("ChestMNIST validation sample").run()
        assert not app.exception and "volume" not in app.session_state
