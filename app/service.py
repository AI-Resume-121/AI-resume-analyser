"""The analysis service: one call from a resume and a JD to a typed result.

    analyze(resume, jd_text, extractor="llm_fewshot" | "tagger" | "rule")

Pipeline: parse the resume (PDF/DOCX/TXT bytes in memory, or text) and
normalise both documents; extract skills from **both** with one backend;
weight the JD's skills (required 1.0 / preferred 0.5); compute coverage and
MiniLM semantic similarity; build matched, missing (ranked) and extra skills,
each with a verbatim evidence quote.

Fallback: llm_fewshot -> tagger -> rule. A backend is abandoned when it raises
:class:`ExtractorUnavailable` on either document, and the next one redoes
*both*, so a resume and its JD are never compared across two extractors.
``fallback_used`` is set and a warning says why, in words that never quote
the documents.

Suggestions are Stage 2; the field is present and empty.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from app.core.settings import AppSettings, get_app_settings
from app.extract.base import Extractor, ExtractorUnavailable, Mention
from app.jd.requirements import weigh
from app.llm.schema import Requirement
from app.parsing.base import ExtractionError
from app.parsing.dispatch import extract_bytes
from app.parsing.normalizer import normalize_text
from app.scoring import Embedder, EmbedderUnavailable, combine, coverage, semantic_similarity

ExtractorName = Literal["llm_fewshot", "tagger", "rule"]
FALLBACK_CHAIN: dict[str, tuple[str, ...]] = {
    "llm_fewshot": ("llm_fewshot", "tagger", "rule"),
    "tagger": ("tagger", "rule"),
    "rule": ("rule",),
}


class DocumentError(ValueError):
    """The resume could not be read, or holds no text (e.g. a scanned PDF)."""


@dataclass(frozen=True)
class ResumeFile:
    """An uploaded resume, held in memory only."""

    data: bytes
    filename: str


# --- result types -----------------------------------------------------------


class Components(BaseModel):
    coverage: float | None = Field(description="Weighted share of JD skills found, 0-1")
    semantic: float | None = Field(description="MiniLM chunk similarity, 0-1")
    alpha: float
    beta: float


class MatchedSkill(BaseModel):
    skill_id: str
    name: str
    requirement: Requirement
    weight: float
    resume_quote: str
    jd_quote: str


class MissingSkill(BaseModel):
    rank: int
    skill_id: str
    name: str
    requirement: Requirement
    weight: float
    jd_quote: str


class ExtraSkill(BaseModel):
    skill_id: str
    name: str
    resume_quote: str


class Suggestion(BaseModel):
    skill_id: str
    action: Literal["add_if_true", "learn"]
    text: str


class AnalysisResult(BaseModel):
    score: float | None = Field(description="S = alpha*coverage + beta*semantic, 0-1")
    components: Components
    matched: list[MatchedSkill]
    missing: list[MissingSkill]
    extra: list[ExtraSkill]
    suggestions: list[Suggestion] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    extractor_requested: ExtractorName
    extractor_used: ExtractorName
    fallback_used: bool
    timings_ms: dict[str, float]


# --- wiring -------------------------------------------------------------------


def default_extractors(settings: AppSettings | None = None) -> dict[str, Extractor]:
    """The three backends, built lazily; nothing is loaded until first use."""
    from app.extract.llm import LlmExtractor
    from app.extract.rule import RuleExtractor
    from app.extract.tagger import TaggerExtractor
    from app.llm.client import GatewayChatClient, LedgerBudget

    settings = settings or get_app_settings()
    try:
        client = GatewayChatClient(timeout=settings.llm_timeout_seconds)
        budget = LedgerBudget(settings.app_ledger_path, settings.app_spend_cap_inr)
    except Exception:  # unconfigured gateway or unreadable ledger: LLM unavailable
        client = budget = None
    return {
        "llm_fewshot": LlmExtractor(client, budget),
        "tagger": TaggerExtractor(settings.tagger_checkpoint),
        "rule": RuleExtractor(),
    }


_DEFAULT_EMBEDDER: Embedder | None = None


def default_embedder(settings: AppSettings | None = None) -> Embedder:
    global _DEFAULT_EMBEDDER
    if _DEFAULT_EMBEDDER is None:
        from app.scoring import MiniLMEmbedder

        _DEFAULT_EMBEDDER = MiniLMEmbedder((settings or get_app_settings()).embedding_model)
    return _DEFAULT_EMBEDDER


def read_resume(resume: ResumeFile | str) -> str:
    """Normalised resume text. Raises :class:`DocumentError`."""
    if isinstance(resume, str):
        text = resume
    else:
        try:
            raw = extract_bytes(resume.data, resume.filename)
        except ExtractionError as exc:
            raise DocumentError(f"the resume could not be read: {exc}") from None
        if raw.is_empty:
            if raw.meta.get("likely_scanned"):
                raise DocumentError("the PDF has no text layer (it looks scanned); "
                                    "upload a text-based PDF, a DOCX or a TXT file")
            raise DocumentError("no text could be extracted from the resume")
        text = raw.text
    text = normalize_text(text)
    if not text.strip():
        raise DocumentError("the resume is empty")
    return text


def _first_by_key(mentions: list[Mention]) -> dict[str, Mention]:
    first: dict[str, Mention] = {}
    for mention in mentions:
        first.setdefault(mention.key, mention)
    return first


def analyze(
    resume: ResumeFile | str,
    jd_text: str,
    extractor: ExtractorName = "llm_fewshot",
    *,
    extractors: dict[str, Extractor] | None = None,
    embedder: Embedder | None = None,
    settings: AppSettings | None = None,
) -> AnalysisResult:
    """Analyse one resume against one job description.

    Raises:
        DocumentError: If the resume or JD holds no usable text.
        ValueError: If ``extractor`` is not a known backend.
    """
    if extractor not in FALLBACK_CHAIN:
        raise ValueError(f"unknown extractor {extractor!r}")
    settings = settings or get_app_settings()
    timings: dict[str, float] = {}
    warnings: list[str] = []
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        timings[name] = round((now - clock) * 1000, 1)
        clock = now

    resume_text = read_resume(resume)
    jd = normalize_text(jd_text or "")
    if not jd.strip():
        raise DocumentError("the job description is empty")
    lap("parse")

    backends = extractors if extractors is not None else default_extractors(settings)
    used: str | None = None
    for name in FALLBACK_CHAIN[extractor]:
        backend = backends.get(name)
        if backend is None:
            warnings.append(f"{name} extractor is not installed")
            continue
        try:
            resume_mentions = backend.extract(resume_text, "resume")
            jd_mentions = backend.extract(jd, "job")
        except ExtractorUnavailable as exc:
            warnings.append(f"{name} extractor unavailable: {exc}")
            continue
        used = name
        ungrounded = getattr(backend, "last_ungrounded", 0)
        if ungrounded:
            warnings.append(f"{ungrounded} LLM item(s) dropped: their quote was not in the text")
        break
    if used is None:
        raise RuntimeError("no extractor could run")  # rule never raises; defensive
    lap("extract")

    jd_first = _first_by_key(jd_mentions)
    resume_first = _first_by_key(resume_mentions)
    levels = weigh(jd, ((m.key, m.start, m.end) for m in jd_mentions),
                   weight_required=settings.weight_required,
                   weight_preferred=settings.weight_preferred)
    weights = {key: weight for key, (_, weight) in levels.items()}
    cov = coverage(weights, set(resume_first))
    lap("coverage")

    sem = None
    try:
        sem = semantic_similarity(resume_text, jd, embedder or default_embedder(settings),
                                  settings.chunk_tokens, settings.chunk_overlap)
    except EmbedderUnavailable as exc:
        warnings.append(str(exc))
    lap("semantic")

    score = combine(cov, sem, settings.score_alpha, settings.score_beta)
    warnings.extend(score.warnings)

    def label(mention: Mention) -> str:
        # As written in the document: ESCO preferred labels read oddly in a UI
        # ("Python (computer programming)"); identity is carried by skill_id.
        return mention.name

    matched = [
        MatchedSkill(skill_id=key, name=label(m), requirement=levels[key][0],
                     weight=levels[key][1], resume_quote=resume_first[key].quote, jd_quote=m.quote)
        for key, m in jd_first.items() if key in resume_first
    ]
    gaps = sorted((m for key, m in jd_first.items() if key not in resume_first),
                  key=lambda m: (-levels[m.key][1], m.start))
    missing = [
        MissingSkill(rank=i, skill_id=m.key, name=label(m), requirement=levels[m.key][0],
                     weight=levels[m.key][1], jd_quote=m.quote)
        for i, m in enumerate(gaps, start=1)
    ]
    extra = [ExtraSkill(skill_id=key, name=label(m), resume_quote=m.quote)
             for key, m in resume_first.items() if key not in jd_first]
    lap("assemble")
    timings["total"] = round(sum(timings.values()), 1)

    return AnalysisResult(
        score=None if score.value is None else round(score.value, 4),
        components=Components(
            coverage=None if cov is None else round(cov, 4),
            semantic=None if sem is None else round(sem, 4),
            alpha=settings.score_alpha, beta=settings.score_beta),
        matched=matched, missing=missing, extra=extra, warnings=warnings,
        extractor_requested=extractor, extractor_used=used,  # type: ignore[arg-type]
        fallback_used=used != extractor, timings_ms=timings,
    )
