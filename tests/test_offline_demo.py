"""Exercise the actual rule-only path without weights or gateway access."""

from pathlib import Path

import pytest

from app.core.settings import AppSettings, get_app_settings
from app.extract.tagger import TaggerExtractor
from app.extract.base import ExtractorUnavailable
from app.llm.client import GatewayChatClient
from app.skills import resources, taxonomy
from app import service


RESUME = "Skills: Python, SQL, Docker"
JD = "Required: Python, SQL, Kafka\nNice to have: Docker"


@pytest.fixture(autouse=True)
def use_seed_taxonomy(monkeypatch, tmp_path):
    """Provide use seed taxonomy for this test."""
    monkeypatch.setattr(taxonomy, "ESCO_CSV_PATH", tmp_path / "unused-esco.csv")
    resources.get_resources.cache_clear()
    try:
        yield
    finally:
        resources.get_resources.cache_clear()


def forbidden(*args, **kwargs):
    """Provide forbidden for this test."""
    pytest.fail("A model or gateway was opened in the offline demo")


def test_offline_service_ignores_external_extractor_and_consent(monkeypatch):
    """Verify offline service ignores external extractor and consent."""
    monkeypatch.setattr(service, "default_embedder", forbidden)
    monkeypatch.setattr(service, "spend_guard", forbidden)
    monkeypatch.setattr(service, "_shared_tagger", forbidden)
    monkeypatch.setattr(GatewayChatClient, "__init__", forbidden)
    result = service.analyze(RESUME, JD, "llm_fewshot", consent_external=True,
                             settings=AppSettings(offline_demo=True))
    assert result.extractor_used == "rule"
    assert not result.fallback_used
    assert result.components.semantic is None
    assert result.score == pytest.approx(0.7143)
    assert [gap.name for gap in result.missing] == ["Kafka"]
    assert result.suggestions_source == "template"


def test_demo_ui_uses_real_pipeline(monkeypatch):
    """Verify demo ui uses real pipeline."""
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("APP_OFFLINE_DEMO", "true")
    monkeypatch.setattr(service, "default_embedder", forbidden)
    monkeypatch.setattr(service, "spend_guard", forbidden)
    get_app_settings.cache_clear()
    try:
        entry = Path(__file__).resolve().parents[1] / "app/ui/streamlit_app.py"
        page = testing.AppTest.from_file(str(entry)).run()
        assert not page.exception
        assert len(page.radio) == 1 and len(page.checkbox) == 1
        page.radio[0].set_value("Paste text")
        page.text_area[0].input(RESUME)
        page.text_area[1].input(JD)
        page.checkbox[0].set_value(True)
        page.button[0].click().run()
        assert not page.exception
        assert [metric.value for metric in page.metric] == ["71%", "71%", "n/a"]
        assert any("skill coverage only" in line.value for line in page.caption)
    finally:
        get_app_settings.cache_clear()


def test_absent_checkpoint_is_reported_before_importing_torch(monkeypatch, tmp_path):
    """Verify absent checkpoint is reported before importing torch."""
    import builtins

    import_module = builtins.__import__

    def checked_import(name, *args, **kwargs):
        """Provide checked import for this test."""
        if name == "torch":
            pytest.fail("PyTorch was imported before checking for a checkpoint")
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    with pytest.raises(ExtractorUnavailable, match="checkpoint"):
        TaggerExtractor(checkpoint=tmp_path / "missing").spans("Python")
