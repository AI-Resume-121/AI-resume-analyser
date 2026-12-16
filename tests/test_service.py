"""The analysis service: typed result, fallback chain, gap ranking, inputs.

Synthetic documents only; the LLM is a fake and the embedder a stub.
"""

from __future__ import annotations

import io
import re

import pytest

from app.extract.base import ExtractorUnavailable
from app.extract.llm import LlmExtractor
from app.extract.rule import RuleExtractor
from app.extract.tagger import TaggerExtractor
from app.llm.client import ChatReply, LlmCallFailed
from app.llm.schema import Requirement
from app.service import AnalysisResult, DocumentError, ResumeFile, analyze

RESUME = ("Asha Verma\n"
          "Skills\nPython, SQL, Docker\n"
          "Experience\nBuilt ETL pipelines in Python with Airflow.\n")
JD = ("Data Engineer\n"
      "Requirements\nPython\nSQL\nKafka\n"
      "Nice to have\nKubernetes\nDocker\n")


class WordTokenizer:
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        """Provide call for this test."""
        return {"offset_mapping": [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]}


class StubEmbedder:
    tokenizer = WordTokenizer()

    def encode(self, texts):
        """Provide encode for this test."""
        return [[1.0, 0.0] for _ in texts]


class FakeClient:
    def __init__(self, error=None):
        """Initialize FakeClient with its inputs and dependencies."""
        self.error, self.calls = error, 0

    def chat(self, messages, *, max_tokens):
        """Provide chat for this test."""
        self.calls += 1
        if self.error:
            raise self.error
        document = messages[-1]["content"]
        found = [s for s in ("Python", "SQL", "Docker", "Kafka", "Kubernetes", "Airflow")
                 if s in document.split("<<<DOCUMENT", 1)[1]]
        import json
        return ChatReply(json.dumps({"skills": [{"name": s, "quote": s} for s in found]}),
                         50, 10, "deepseek/deepseek-v4.1-flash-1017")


class FakeBudget:
    def __init__(self, exceeded=False):
        """Initialize FakeBudget with its inputs and dependencies."""
        self.exceeded = exceeded

    def reserve(self, *args):
        """Provide reserve for this test."""
        if self.exceeded:
            from data.gen.spend_ledger import BudgetExceeded
            raise BudgetExceeded("cap")

    def record(self, *args):
        """Provide record for this test."""
        pass


class FailingOnJob(RuleExtractor):
    """Succeeds on the resume, fails on the JD: the fallback must redo both."""

    name = "tagger"

    def extract(self, text, kind):
        """Provide extract for this test."""
        if kind == "job":
            raise ExtractorUnavailable("simulated")
        return super().extract(text, kind)


def backends(client=None, budget=None, tagger=None):
    """Provide backends for this test."""
    return {"llm_fewshot": LlmExtractor(client, budget),
            "tagger": tagger or TaggerExtractor(checkpoint=None),
            "rule": RuleExtractor()}


def run(extractor="rule", consent=True, **kw) -> AnalysisResult:
    """Provide run for this test."""
    return analyze(RESUME, JD, extractor, consent_external=consent,
                   extractors=backends(**kw), embedder=StubEmbedder())


def test_result_is_typed_and_complete() -> None:
    """Verify result is typed and complete."""
    result = run()
    assert isinstance(result, AnalysisResult)
    assert result.extractor_used == "rule" and not result.fallback_used
    assert {"parse", "extract", "coverage", "semantic", "assemble", "suggest",
            "total"} <= set(result.timings_ms)
    assert result.suggestions_source == "template"
    assert {s.skill_id for s in result.suggestions} == {m.skill_id for m in result.missing}
    AnalysisResult.model_validate_json(result.model_dump_json())


def test_matched_missing_extra_and_score() -> None:
    """Verify matched missing extra and score."""
    result = run()
    matched = {m.name: m for m in result.matched}
    assert set(matched) == {"Python", "SQL", "Docker"}
    assert matched["Docker"].requirement is Requirement.NICE_TO_HAVE
    assert all(m.resume_quote in RESUME and m.jd_quote in JD for m in result.matched)
    # weights: Python 1, SQL 1, Kafka 1, Kubernetes 0.5, Docker 0.5 -> matched 2.5 of 4
    assert result.components.coverage == pytest.approx(2.5 / 4, abs=1e-4)
    assert result.score == pytest.approx(0.7 * 2.5 / 4 + 0.3 * 1.0, abs=1e-4)
    assert result.extra and all(e.resume_quote in RESUME for e in result.extra)
    assert not {e.skill_id for e in result.extra} & {m.skill_id for m in result.matched}


def test_missing_skills_are_ranked_by_weight() -> None:
    """Verify missing skills are ranked by weight."""
    missing = run().missing
    assert [(m.rank, m.name, m.weight) for m in missing] == [(1, "Kafka", 1.0), (2, "Kubernetes", 0.5)]
    assert all(m.jd_quote in JD for m in missing)


def test_llm_success_uses_the_llm() -> None:
    """Verify llm success uses the llm."""
    client = FakeClient()
    result = run("llm_fewshot", client=client, budget=FakeBudget())
    assert result.extractor_used == "llm_fewshot" and not result.fallback_used
    assert client.calls == 2  # resume and JD


@pytest.mark.parametrize(("client", "budget", "reason"), [
    (FakeClient(error=LlmCallFailed("LLM call timed out after 30 s")), FakeBudget(), "timed out"),
    (FakeClient(error=LlmCallFailed("LLM gateway returned HTTP 503")), FakeBudget(), "503"),
    (FakeClient(), FakeBudget(exceeded=True), "spend cap"),
    (None, None, "not configured"),
])
def test_llm_failure_falls_back_to_tagger_then_rule(client, budget, reason) -> None:
    """Verify llm failure falls back to tagger then rule."""
    result = run("llm_fewshot", client=client, budget=budget)
    assert result.extractor_used == "rule" and result.fallback_used
    assert any(reason in w for w in result.warnings)
    assert any("tagger extractor unavailable" in w for w in result.warnings)


def test_spend_cap_fallback_makes_no_call() -> None:
    """Verify spend cap fallback makes no call."""
    client = FakeClient()
    run("llm_fewshot", client=client, budget=FakeBudget(exceeded=True))
    assert client.calls == 0


def test_a_backend_failing_on_the_jd_is_not_mixed_with_another() -> None:
    """Verify a backend failing on the jd is not mixed with another."""
    result = run("tagger", tagger=FailingOnJob())
    assert result.extractor_used == "rule" and result.fallback_used


def test_txt_upload_is_parsed_in_memory() -> None:
    """Verify txt upload is parsed in memory."""
    upload = ResumeFile(RESUME.encode("utf-8"), "resume.txt")
    result = analyze(upload, JD, "rule", extractors=backends(), embedder=StubEmbedder())
    assert {m.name for m in result.matched} == {"Python", "SQL", "Docker"}


def test_docx_upload_is_parsed_in_memory() -> None:
    """Verify docx upload is parsed in memory."""
    import docx

    document = docx.Document()
    for line in RESUME.splitlines():
        document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)
    result = analyze(ResumeFile(buffer.getvalue(), "resume.docx"), JD, "rule",
                     extractors=backends(), embedder=StubEmbedder())
    assert {m.name for m in result.matched} == {"Python", "SQL", "Docker"}


#: A one-page PDF with no text layer, as a scanner produces (minus the image).
BLANK_PDF = (b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
             b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
             b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]>>endobj\n"
             b"trailer<</Root 1 0 R>>\n%%EOF\n")


def test_pdf_without_text_layer_is_a_clear_error() -> None:
    """Verify pdf without text layer is a clear error."""
    with pytest.raises(DocumentError, match="no text layer"):
        analyze(ResumeFile(BLANK_PDF, "scan.pdf"), JD, "rule",
                extractors=backends(), embedder=StubEmbedder())


def test_empty_inputs_are_errors() -> None:
    """Verify empty inputs are errors."""
    with pytest.raises(DocumentError):
        analyze(RESUME, "   ", "rule", extractors=backends(), embedder=StubEmbedder())
    with pytest.raises(DocumentError):
        analyze("  \n ", JD, "rule", extractors=backends(), embedder=StubEmbedder())
    with pytest.raises(ValueError):
        analyze(RESUME, JD, "gpt", extractors=backends(), embedder=StubEmbedder())


def test_missing_semantic_model_degrades_to_coverage() -> None:
    """Verify missing semantic model degrades to coverage."""
    from app.scoring import EmbedderUnavailable

    class Broken:
        @property
        def tokenizer(self):
            """Provide tokenizer for this test."""
            raise EmbedderUnavailable("semantic model could not be loaded (OSError)")

        def encode(self, texts):
            """Provide encode for this test."""
            raise AssertionError

    result = analyze(RESUME, JD, "rule", extractors=backends(), embedder=Broken())
    assert result.components.semantic is None
    assert result.score == result.components.coverage
    assert any("semantic" in w for w in result.warnings)


def test_warnings_never_quote_the_documents() -> None:
    """Verify warnings never quote the documents."""
    result = run("llm_fewshot", client=FakeClient(error=LlmCallFailed("x")), budget=FakeBudget())
    text = " ".join(result.warnings)
    assert "Asha" not in text and "Airflow" not in text


def test_without_consent_no_llm_call_is_made() -> None:
    """Verify without consent no llm call is made."""
    client = FakeClient()
    result = run("llm_fewshot", consent=False, client=client, budget=FakeBudget())
    assert client.calls == 0
    assert result.extractor_used == "rule" and result.fallback_used
    assert any("no consent" in w for w in result.warnings)


def test_names_as_written_with_canonical_label_for_the_tooltip() -> None:
    """Verify names as written with canonical label for the tooltip."""
    result = run()
    python = next(m for m in result.matched if m.name == "Python")
    assert python.canonical_label and python.skill_id
    assert all(m.canonical_label for m in [*result.matched, *result.missing, *result.extra])


def test_input_limits() -> None:
    """Verify input limits."""
    from app.core.settings import AppSettings

    small = AppSettings(max_upload_bytes=10, max_jd_chars=20, max_resume_chars=30)
    with pytest.raises(DocumentError, match="larger than"):
        analyze(ResumeFile(RESUME.encode(), "r.txt"), JD, "rule", extractors=backends(),
                embedder=StubEmbedder(), settings=small)
    with pytest.raises(DocumentError, match="job description is longer"):
        analyze("Skills\nPython", JD, "rule", extractors=backends(),
                embedder=StubEmbedder(), settings=small)
    with pytest.raises(DocumentError, match="resume is longer"):
        analyze(RESUME, "Python", "rule", extractors=backends(),
                embedder=StubEmbedder(), settings=small)


def test_pdf_page_cap(monkeypatch) -> None:
    """Verify pdf page cap."""
    import app.service as service
    from app.core.settings import AppSettings

    monkeypatch.setattr(service, "_pdf_pages", lambda data: 40)
    with pytest.raises(DocumentError, match="40 pages"):
        analyze(ResumeFile(b"%PDF-1.4 ...", "r.pdf"), JD, "rule", extractors=backends(),
                embedder=StubEmbedder(), settings=AppSettings(max_pages=10))


def test_logs_carry_no_resume_or_jd_text(caplog) -> None:
    """Verify logs carry no resume or jd text."""
    import logging

    secret_resume = RESUME + "Unique marker zebracorn-4471 lives in Pune.\n"
    with caplog.at_level(logging.DEBUG):
        result = analyze(secret_resume, JD, "llm_fewshot", consent_external=True,
                         extractors=backends(client=FakeClient(), budget=FakeBudget()),
                         embedder=StubEmbedder())
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert result.request_id in logged
    for fragment in ("zebracorn", "Pune", "Asha", "Verma", "Airflow", "ETL", "Kafka"):
        assert fragment not in logged
