"""The Streamlit page, driven headless with Streamlit's AppTest. No network."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import app.service as service  # noqa: E402
from app.extract.rule import RuleExtractor  # noqa: E402
from app.extract.tagger import TaggerExtractor  # noqa: E402
from app.suggest import TemplateSuggester  # noqa: E402
from tests.test_service import JD, RESUME, StubEmbedder  # noqa: E402

PAGE = str(Path(__file__).resolve().parents[1] / "app" / "ui" / "streamlit_app.py")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Provide offline for this test."""
    monkeypatch.setattr(service, "session_tools", lambda settings=None: service.SessionTools(
        extractors={"llm_fewshot": RuleExtractor(), "tagger": TaggerExtractor(checkpoint=None),
                    "rule": RuleExtractor()},
        suggester=TemplateSuggester()))
    monkeypatch.setattr(service, "default_embedder", lambda settings=None: StubEmbedder())


def page() -> AppTest:
    """Provide page for this test."""
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def fill(at: AppTest, *, consent: bool, extractor: str = "rule") -> AppTest:
    """Provide fill for this test."""
    at.radio[0].set_value("Paste text")
    at.text_area[0].input(RESUME)
    at.text_area[1].input(JD)
    at.radio[1].set_value(extractor)
    at.checkbox[0].set_value(consent)
    at.button[0].click()
    at.run()
    assert not at.exception
    return at


def test_page_renders_the_form() -> None:
    """Verify page renders the form."""
    at = page()
    assert at.title[0].value.startswith("Resume and job")
    assert len(at.checkbox) == 2 and len(at.text_area) == 2


def test_consent_is_required() -> None:
    """Verify consent is required."""
    at = fill(page(), consent=False)
    assert any("consent" in e.value for e in at.error)
    assert not at.metric


def test_analysis_shows_score_tabs_and_tooltips() -> None:
    """Verify analysis shows score tabs and tooltips."""
    at = fill(page(), consent=True)
    assert [m.label for m in at.metric] == ["Match score", "Skill coverage", "Semantic similarity"]
    assert len(at.tabs) == 3
    html = " ".join(m.value for m in at.markdown)
    assert 'title="' in html and "Kafka" in html  # names with taxonomy tooltips
    assert "If you have used" in html  # a suggestion per gap


def test_llm_without_second_consent_falls_back_visibly() -> None:
    """Verify llm without second consent falls back visibly."""
    at = fill(page(), consent=True, extractor="llm_fewshot")
    assert any("fallback" in w.value for w in at.warning)
    assert any("no consent" in c.value for c in at.caption)
