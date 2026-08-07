from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_ARTIFACTS = (
    PROJECT_ROOT / "data/models/sentence_embeddings/embedding_manifest.json",
    PROJECT_ROOT / "data/models/quality_ranking/rating_statistics_manifest.json",
)


@pytest.mark.skipif(
    not all(path.is_file() for path in REQUIRED_ARTIFACTS),
    reason="Phase 9 real-artifact smoke requires locally generated Phase 4/5 artifacts",
)
def test_streamlit_startup_query_render_and_evaluation_view() -> None:
    app = AppTest.from_file(PROJECT_ROOT / "streamlit_app.py", default_timeout=120)
    app.run(timeout=120)
    assert not app.exception
    assert app.title[0].value == "CineMood"
    assert app.sidebar.radio[0].value == "Recommendations"

    app.text_area[0].set_value("dark atmospheric science fiction")
    app.button[0].click()
    app.run(timeout=120)
    assert not app.exception
    assert len(app.subheader) == 10
    assert app.metric[0].label == "Semantic pool"
    assert any(expander.label == "Why this movie?" for expander in app.expander)

    app.sidebar.radio[0].set_value("Evaluation")
    app.run(timeout=120)
    assert not app.exception
    assert app.title[0].value == "Evaluation"
    assert any("Human relevance metrics are unavailable" in item.value for item in app.warning)
