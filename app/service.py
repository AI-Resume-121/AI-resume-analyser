"""The analysis service: one call from a resume and a JD to a typed result.

    analyze(resume, jd_text, extractor="llm_fewshot" | "tagger" | "rule",
            consent_external=..., tools=session_tools())

Pipeline: check input limits; parse the resume (PDF/DOCX/TXT bytes in memory,
or text) and normalise both documents; extract skills from **both** with one
backend; weight the JD's skills (required 1.0 / preferred 0.5); compute
coverage and MiniLM semantic similarity; build matched, missing (ranked) and
extra skills, each with a verbatim evidence quote; write a suggestion per gap.

Fallback: llm_fewshot -> tagger -> rule. A backend is abandoned when it raises
:class:`ExtractorUnavailable` on either document, and the next one redoes
*both*, so a resume and its JD are never compared across two extractors.
``fallback_used`` is set and a warning says why, in words that never quote
the documents. Without ``consent_external`` no LLM call is made at all.

Nothing is persisted. The one log line per analysis carries an id, counts and
timings only (:func:`log_analysis`).
"""

from __future__ import annotations

import io
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from app.core.logging import get_logger
from app.core.settings import AppSettings, get_app_settings
from app.extract.base import Extractor, ExtractorUnavailable, Mention
from app.jd.requirements import weigh
from app.llm.schema import Requirement
from app.parsing.base import ExtractionError
from app.parsing.dispatch import extract_bytes
from app.parsing.normalizer import normalize_text
from app.scoring import Embedder, EmbedderUnavailable, combine, coverage, semantic_similarity
from app.suggest import Evidence, Gap, Suggester, TemplateSuggester

ExtractorName = Literal["llm_fewshot", "tagger", "rule"]
FALLBACK_CHAIN: dict[str, tuple[str, ...]] = {
    "llm_fewshot": ("llm_fewshot", "tagger", "rule"),
    "tagger": ("tagger", "rule"),
    "rule": ("rule",),
}
log = get_logger("app.service")


class DocumentError(ValueError):
    """The input could not be used: unreadable, empty, scanned or too large."""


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
    name: str = Field(description="As written in the JD")
    canonical_label: str = Field(description="Taxonomy label, for a tooltip")
    requirement: Requirement
    weight: float
    resume_quote: str
    jd_quote: str


class MissingSkill(BaseModel):
    rank: int
    skill_id: str
    name: str = Field(description="As written in the JD")
    canonical_label: str
    requirement: Requirement
    weight: float
    jd_quote: str


class ExtraSkill(BaseModel):
    skill_id: str
    name: str = Field(description="As written in the resume")
    canonical_label: str
    resume_quote: str


class Suggestion(BaseModel):
    skill_id: str
    action: Literal["add_if_true", "learn"]
    text: str


class AnalysisResult(BaseModel):
    request_id: str
    score: float | None = Field(description="S = alpha*coverage + beta*semantic, 0-1")
    components: Components
    matched: list[MatchedSkill]
    missing: list[MissingSkill]
    extra: list[ExtraSkill]
    suggestions: list[Suggestion] = Field(default_factory=list)
    suggestions_source: Literal["llm", "template", "none"] = "none"
    warnings: list[str] = Field(default_factory=list)
    extractor_requested: ExtractorName
    extractor_used: ExtractorName
    fallback_used: bool
    timings_ms: dict[str, float]


# --- wiring -------------------------------------------------------------------


@dataclass
class SessionTools:
    """Backends for one session: they share that session's LLM call budget."""

    extractors: dict[str, Extractor]
    suggester: Suggester


_GUARD = None
_GUARD_LOCK = threading.Lock()


def spend_guard(settings: AppSettings | None = None):
    """The process-wide :class:`~app.llm.guard.SpendGuard`."""
    global _GUARD
    from app.llm.guard import SpendGuard

    settings = settings or get_app_settings()
    with _GUARD_LOCK:
        if _GUARD is None:
            _GUARD = SpendGuard(settings.app_ledger_dir, settings.daily_cap_inr,
                                settings.llm_concurrency)
        return _GUARD


def session_tools(settings: AppSettings | None = None) -> SessionTools:
    """Fresh backends for one UI session or one API request.

    Models are not loaded here: the tagger and MiniLM load on first use and are
    shared; only the LLM call budget is per session.
    """
    from app.extract.llm import LlmExtractor
    from app.extract.rule import RuleExtractor
    from app.llm.client import GatewayChatClient
    from app.llm.guard import GuardedClient, SessionBudget
    from app.suggest import LlmSuggester

    settings = settings or get_app_settings()
    if settings.offline_demo:
        return SessionTools(extractors={"rule": RuleExtractor()},
                            suggester=TemplateSuggester())
    try:
        guard = spend_guard(settings)
        client = GuardedClient(GatewayChatClient(timeout=settings.llm_timeout_seconds), guard)
        budget = SessionBudget(guard, settings.session_call_cap)
        extract_budget, suggest_budget = budget.labelled("app_llm_fewshot"), budget.labelled("app_suggest")
    except Exception:  # unconfigured gateway or unusable ledger directory
        client = extract_budget = suggest_budget = None
    return SessionTools(
        extractors={
            "llm_fewshot": LlmExtractor(client, extract_budget),
            "tagger": _shared_tagger(settings),
            "rule": RuleExtractor(),
        },
        suggester=LlmSuggester(client, suggest_budget,
                               settings.suggest_max_output_tokens, settings.suggest_max_gaps),
    )


_TAGGER = None


def _shared_tagger(settings: AppSettings):
    """Reuse one tagger extractor across analysis requests."""
    global _TAGGER
    from app.extract.tagger import TaggerExtractor

    if _TAGGER is None:
        _TAGGER = TaggerExtractor(settings.tagger_checkpoint)
    return _TAGGER


_DEFAULT_EMBEDDER: Embedder | None = None


def default_embedder(settings: AppSettings | None = None) -> Embedder:
    """Lazily create the process-wide semantic embedder."""
    global _DEFAULT_EMBEDDER
    if _DEFAULT_EMBEDDER is None:
        from app.scoring import MiniLMEmbedder

        _DEFAULT_EMBEDDER = MiniLMEmbedder((settings or get_app_settings()).embedding_model)
    return _DEFAULT_EMBEDDER


# --- inputs -------------------------------------------------------------------


def _pdf_pages(data: bytes) -> int:
    """Count PDF pages, translating open failures into a document error."""
    import pdfplumber

    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return len(pdf.pages)
    except Exception:
        raise DocumentError("the PDF could not be opened") from None


def read_resume(resume: ResumeFile | str, settings: AppSettings | None = None) -> str:
    """Normalised resume text within the input limits. Raises :class:`DocumentError`."""
    settings = settings or get_app_settings()
    if isinstance(resume, str):
        text = resume
    else:
        if len(resume.data) > settings.max_upload_bytes:
            raise DocumentError(f"the file is larger than "
                                f"{settings.max_upload_bytes // (1024 * 1024)} MB")
        if resume.data[:5] == b"%PDF-":
            pages = _pdf_pages(resume.data)
            if pages > settings.max_pages:
                raise DocumentError(f"the PDF has {pages} pages; the limit is {settings.max_pages}")
        try:
            raw = extract_bytes(resume.data, resume.filename)
        except ExtractionError:
            raise DocumentError("the resume could not be read; upload a PDF, DOCX or TXT file") from None
        if raw.is_empty:
            if raw.meta.get("likely_scanned"):
                raise DocumentError("the PDF has no text layer (it looks scanned); "
                                    "upload a text-based PDF, a DOCX or a TXT file")
            raise DocumentError("no text could be extracted from the resume")
        text = raw.text
    text = normalize_text(text)
    if not text.strip():
        raise DocumentError("the resume is empty")
    if len(text) > settings.max_resume_chars:
        raise DocumentError(f"the resume is longer than {settings.max_resume_chars} characters")
    return text


def _first_by_key(mentions: list[Mention]) -> dict[str, Mention]:
    """Keep the first mention for each canonical skill key."""
    first: dict[str, Mention] = {}
    for mention in mentions:
        first.setdefault(mention.key, mention)
    return first


def _canonical(key: str, fallback: str) -> str:
    """Resolve a skill's display name, falling back when resources fail."""
    try:
        from app.skills.resources import get_resources

        return get_resources().display_name(key, fallback)
    except Exception:
        return fallback


def log_analysis(result: AnalysisResult, ungrounded: int) -> None:
    """The only log line an analysis writes: an id, counts and timings."""
    log.info(
        "analysis request_id=%s extractor=%s fallback=%s matched=%d missing=%d extra=%d "
        "suggestions=%d suggestions_source=%s warnings=%d ungrounded=%d total_ms=%.1f",
        result.request_id, result.extractor_used, result.fallback_used, len(result.matched),
        len(result.missing), len(result.extra), len(result.suggestions),
        result.suggestions_source, len(result.warnings), ungrounded,
        result.timings_ms.get("total", 0.0),
    )


def analyze(
    resume: ResumeFile | str,
    jd_text: str,
    extractor: ExtractorName = "llm_fewshot",
    *,
    consent_external: bool = False,
    tools: SessionTools | None = None,
    extractors: dict[str, Extractor] | None = None,
    suggester: Suggester | None = None,
    embedder: Embedder | None = None,
    settings: AppSettings | None = None,
) -> AnalysisResult:
    """Analyse one resume against one job description.

    Args:
        consent_external: The user agreed to a PII-scrubbed copy being sent to
            the LLM API. Without it no LLM call is made.
        tools: The session's backends; built fresh when omitted.
        extractors, suggester: Overrides, for tests. Given ``extractors`` and no
            ``suggester``, suggestions are templates.

    Raises:
        DocumentError: If an input is unusable or over a limit.
        ValueError: If ``extractor`` is not a known backend.
    """
    if extractor not in FALLBACK_CHAIN:
        raise ValueError(f"unknown extractor {extractor!r}")
    settings = settings or get_app_settings()
    # Demo mode pins both extraction and suggestions to local, deterministic paths.
    if settings.offline_demo:
        extractor = "rule"
        consent_external = False
        suggester = TemplateSuggester()
    if extractors is not None:
        suggester = suggester or TemplateSuggester()
    else:
        tools = tools or session_tools(settings)
        extractors, suggester = tools.extractors, suggester or tools.suggester
    request_id = uuid.uuid4().hex[:12]
    timings: dict[str, float] = {}
    warnings: list[str] = []
    clock = time.perf_counter()

    def lap(name: str) -> None:
        """Record elapsed milliseconds for the current analysis stage."""
        nonlocal clock
        now = time.perf_counter()
        timings[name] = round((now - clock) * 1000, 1)
        clock = now

    resume_text = read_resume(resume, settings)
    jd = normalize_text(jd_text or "")
    # Reject unusable inputs before invoking any extraction or model backend.
    if not jd.strip():
        raise DocumentError("the job description is empty")
    if len(jd) > settings.max_jd_chars:
        raise DocumentError(f"the job description is longer than {settings.max_jd_chars} characters")
    lap("parse")

    chain = FALLBACK_CHAIN[extractor]
    # External extraction requires explicit consent even when it is in the fallback chain.
    if not consent_external and "llm_fewshot" in chain:
        if extractor == "llm_fewshot":
            warnings.append("llm_fewshot not used: no consent to send a scrubbed copy to the LLM API")
        chain = tuple(n for n in chain if n != "llm_fewshot")
    used: str | None = None
    ungrounded = 0
    # Try backends in priority order and retain the first one that can process both texts.
    for name in chain:
        backend = extractors.get(name)
        if backend is None:
            warnings.append(f"{name} extractor is not installed")
            continue
        try:
            resume_mentions = backend.extract(resume_text, "resume")
            resume_ungrounded = getattr(backend, "last_ungrounded", 0)
            jd_mentions = backend.extract(jd, "job")
        except ExtractorUnavailable as exc:
            warnings.append(f"{name} extractor unavailable: {exc}")
            continue
        used = name
        ungrounded = resume_ungrounded + getattr(backend, "last_ungrounded", 0)
        if ungrounded:
            warnings.append(f"{ungrounded} LLM item(s) dropped: their quote was not in the text")
        break
    if used is None:
        raise RuntimeError("no extractor could run")  # rule never raises; defensive
    lap("extract")

    jd_first = _first_by_key(jd_mentions)
    resume_first = _first_by_key(resume_mentions)
    # Use the JD requirement level as the weight for coverage and gap ranking.
    levels = weigh(jd, ((m.key, m.start, m.end) for m in jd_mentions),
                   weight_required=settings.weight_required,
                   weight_preferred=settings.weight_preferred)
    weights = {key: weight for key, (_, weight) in levels.items()}
    cov = coverage(weights, set(resume_first))
    lap("coverage")

    sem = None
    # Semantic scoring is optional; coverage can still yield a usable score.
    if not settings.offline_demo:
        try:
            sem = semantic_similarity(resume_text, jd, embedder or default_embedder(settings),
                                      settings.chunk_tokens, settings.chunk_overlap)
        except EmbedderUnavailable as exc:
            warnings.append(str(exc))
    lap("semantic")

    score = combine(cov, sem, settings.score_alpha, settings.score_beta)
    warnings.extend(score.warnings)

    # Names as written in the document; the taxonomy label goes in a tooltip.
    matched = [
        MatchedSkill(skill_id=key, name=m.name, canonical_label=_canonical(key, m.name),
                     requirement=levels[key][0], weight=levels[key][1],
                     resume_quote=resume_first[key].quote, jd_quote=m.quote)
        for key, m in jd_first.items() if key in resume_first
    ]
    gaps = sorted((m for key, m in jd_first.items() if key not in resume_first),
                  key=lambda m: (-levels[m.key][1], m.start))
    # Missing skills are ranked by requirement weight, then document order.
    missing = [
        MissingSkill(rank=i, skill_id=m.key, name=m.name, canonical_label=_canonical(m.key, m.name),
                     requirement=levels[m.key][0], weight=levels[m.key][1], jd_quote=m.quote)
        for i, m in enumerate(gaps, start=1)
    ]
    extra = [ExtraSkill(skill_id=key, name=m.name, canonical_label=_canonical(key, m.name),
                        resume_quote=m.quote)
             for key, m in resume_first.items() if key not in jd_first]
    lap("assemble")

    suggested = suggester.suggest(
        [Gap(m.skill_id, m.name, m.requirement.value, m.jd_quote) for m in missing],
        [Evidence(m.name, m.resume_quote) for m in matched],
        use_llm=consent_external and extractor == "llm_fewshot")
    if suggested.warning:
        warnings.append(suggested.warning)
    lap("suggest")
    timings["total"] = round(sum(timings.values()), 1)

    result = AnalysisResult(
        request_id=request_id,
        score=None if score.value is None else round(score.value, 4),
        components=Components(
            coverage=None if cov is None else round(cov, 4),
            semantic=None if sem is None else round(sem, 4),
            alpha=settings.score_alpha, beta=settings.score_beta),
        matched=matched, missing=missing, extra=extra,
        suggestions=[Suggestion(skill_id=s.skill_id, action=s.action, text=s.text)
                     for s in suggested.items],
        suggestions_source=suggested.source, warnings=warnings,
        extractor_requested=extractor, extractor_used=used,  # type: ignore[arg-type]
        fallback_used=used != extractor, timings_ms=timings,
    )
    log_analysis(result, ungrounded)
    return result
