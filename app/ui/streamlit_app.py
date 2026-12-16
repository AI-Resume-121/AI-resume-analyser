"""Streamlit page for the resume / job-description skill match.

    streamlit run app/ui/streamlit_app.py

Privacy: the upload is read into memory, analysed and dropped; nothing is
written to disk or kept in the session except the session's LLM call budget.
Results live only for the page run that produced them. An LLM call is made
only when the second consent box is ticked, and only with a PII-scrubbed copy.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from app.core.logging import configure_logging  # noqa: E402
from app.core.settings import get_app_settings  # noqa: E402
from app.service import (  # noqa: E402
    AnalysisResult,
    DocumentError,
    ResumeFile,
    analyze,
    session_tools,
)

EXTRACTORS = {
    "llm_fewshot": "LLM (few-shot DeepSeek; needs the second consent)",
    "tagger": "Fine-tuned tagger (local)",
    "rule": "Rule matcher (local)",
}
LEVEL = {"must_have": "required", "nice_to_have": "preferred"}
ACTION = {"add_if_true": "Add, if true", "learn": "Learn"}


@st.cache_resource
def _logging_configured() -> bool:
    """Configure application logging once for the UI."""
    configure_logging()
    return True


def skill(name: str, canonical: str) -> str:
    """The skill as written, with the taxonomy label as a hover tooltip."""
    return (f'<span title="{html.escape(canonical, quote=True)}" '
            f'style="border-bottom:1px dotted;cursor:help">{html.escape(name)}</span>')


def table(headers: list[str], rows: list[list[str]]) -> str:
    """Render table headers and rows as HTML."""
    head = "".join(f"<th style='text-align:left'>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table style='width:100%'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def quote(text: str) -> str:
    """Escape text and wrap it in an HTML quotation element."""
    return f"<q>{html.escape(text)}</q>"


def render(result: AnalysisResult) -> None:
    """Display analysis scores, evidence, gaps, and suggestions."""
    c = result.components
    # Show component scores alongside the combined score so users can audit it.
    cols = st.columns(3)
    cols[0].metric("Match score", "n/a" if result.score is None else f"{result.score:.0%}")
    cols[1].metric("Skill coverage", "n/a" if c.coverage is None else f"{c.coverage:.0%}")
    cols[2].metric("Semantic similarity", "n/a" if c.semantic is None else f"{c.semantic:.0%}")
    if c.coverage is not None and c.semantic is not None:
        formula = f"Score = {c.alpha} x coverage + {c.beta} x semantic similarity."
    elif c.coverage is not None:
        formula = "Score = weighted skill coverage only."
    elif c.semantic is not None:
        formula = "Score = semantic similarity only."
    else:
        formula = "No score is available for these inputs."
    st.caption(f"{formula} A guide, not a validated measure of fit. "
               "Hover a skill to see its taxonomy label.")
    used = EXTRACTORS[result.extractor_used].split(" (")[0]
    if result.fallback_used:
        st.warning(f"Skills were extracted with the {used} (fallback).")
    else:
        st.info(f"Skills were extracted with the {used}.")
    for warning in result.warnings:
        st.caption(f"Note: {warning}")

    suggestions = {s.skill_id: s for s in result.suggestions}
    missing, matched, extra = st.tabs([f"Missing ({len(result.missing)})",
                                       f"Matched ({len(result.matched)})",
                                       f"Also on your resume ({len(result.extra)})"])
    with missing:
        if not result.missing:
            st.write("No skill named in the job description is missing from the resume.")
        rows = []
        for m in result.missing:
            s = suggestions.get(m.skill_id)
            rows.append([str(m.rank), skill(m.name, m.canonical_label), LEVEL[m.requirement.value],
                         quote(m.jd_quote),
                         f"<b>{ACTION[s.action]}:</b> {html.escape(s.text)}" if s else ""])
        if rows:
            st.markdown(table(["#", "Skill", "Job lists it as", "Where the job asks for it",
                               "Suggestion"], rows), unsafe_allow_html=True)
            source = {"llm": "written by the LLM and validated",
                      "template": "templates", "none": ""}[result.suggestions_source]
            st.caption(f"Ranked by weight (required first), then by order in the job description. "
                       f"Suggestions: {source}. Only add a skill you actually have.")
    with matched:
        rows = [[skill(m.name, m.canonical_label), LEVEL[m.requirement.value],
                 quote(m.resume_quote), quote(m.jd_quote)] for m in result.matched]
        if rows:
            st.markdown(table(["Skill", "Job lists it as", "Your resume", "The job"], rows),
                        unsafe_allow_html=True)
        else:
            st.write("No skill named in the job description was found in the resume.")
    with extra:
        rows = [[skill(m.name, m.canonical_label), quote(m.resume_quote)] for m in result.extra]
        if rows:
            st.markdown(table(["Skill", "Your resume"], rows), unsafe_allow_html=True)
        else:
            st.write("None.")
    with st.expander("Timings"):
        st.json(result.timings_ms)


def main() -> None:
    """Set up the Streamlit page and run the resume analysis UI."""
    st.set_page_config(page_title="Resume and job skill match", layout="wide")
    _logging_configured()
    settings = get_app_settings()
    if "tools" not in st.session_state:
        # Keep expensive extractor and model instances across Streamlit reruns.
        st.session_state.tools = session_tools(settings)

    st.title("Resume and job description skill match")
    st.write("Every matched and missing skill is shown with the line it was found in, "
             "so you can check each one.")

    if settings.offline_demo:
        st.info("Offline demo: rule-based skills and template suggestions only. "
                "No model downloads or external analysis calls.")

    with st.form("analyze"):
        source = st.radio("Resume", ["Upload a file", "Paste text"], horizontal=True)
        upload = st.file_uploader(
            f"PDF, DOCX or TXT, up to {settings.max_upload_bytes // (1024 * 1024)} MB "
            f"and {settings.max_pages} pages", type=["pdf", "docx", "txt"])
        pasted = st.text_area("Resume text", height=150, max_chars=settings.max_resume_chars)
        jd = st.text_area("Job description", height=220, max_chars=settings.max_jd_chars)
        extractor = ("rule" if settings.offline_demo else
                     st.radio("Skill extractor", list(EXTRACTORS), format_func=EXTRACTORS.get))
        consent = st.checkbox("I agree to my resume being processed for this analysis. "
                              "Nothing is stored: the file is held in memory and discarded.")
        consent_llm = False
        if not settings.offline_demo:
            consent_llm = st.checkbox("Also allow a copy with contact details removed to be sent to "
                                      "the LLM API for skill extraction and suggestions.")
        submitted = st.form_submit_button("Analyse")

    if not submitted:
        return
    if not consent:
        st.error("Please tick the consent box to run the analysis.")
        return
    if source == "Upload a file":
        if upload is None:
            st.error("Please upload a resume file.")
            return
        resume = ResumeFile(upload.getvalue(), upload.name)
    else:
        if not pasted.strip():
            st.error("Please paste the resume text.")
            return
        resume = pasted
    if not jd.strip():
        st.error("Please paste the job description.")
        return

    with st.spinner("Analysing..."):
        try:
            result = analyze(resume, jd, extractor, consent_external=consent_llm,
                             tools=st.session_state.tools, settings=settings)
        except DocumentError as exc:
            st.error(str(exc))
            return
        finally:
            del resume
    render(result)


main()
