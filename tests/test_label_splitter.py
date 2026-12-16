"""Tests for the compound-label splitter.

The splitter edits gold labels, so the risks are: inventing skills nobody
listed, producing two mentions of one concept, and leaving a span that no
longer quotes the document.
"""

from __future__ import annotations

import pytest

from app.skills.evidence import evidence_occurs
from app.skills.resolver import build_concept_index
from data.gen.label_splitter import (
    KEEP_WHOLE,
    SPLITS,
    compound_candidates,
    split_output,
    split_skill,
)


def _skill(name: str, document: str, **extra) -> dict:
    """Provide skill for this test."""
    start = document.index(name)
    return {
        "name": name,
        "canonical_id": "seed:whatever",
        "evidence_span": {"start": start, "end": start + len(name), "text": name},
        "section": "skills",
        "requirement": None,
        "cue": None,
        **extra,
    }


# --- Splitting --------------------------------------------------------------


def test_two_skill_compound_becomes_two_skills() -> None:
    """Verify two skill compound becomes two skills."""
    document = "Skills: JavaScript/TypeScript and Docker"
    parts = split_skill(_skill("JavaScript/TypeScript", document))
    assert [p["name"] for p in parts] == ["JavaScript", "TypeScript"]


def test_split_spans_still_quote_the_document() -> None:
    """Verify split spans still quote the document."""
    document = "Skills: JavaScript/TypeScript and Docker"
    for part in split_skill(_skill("JavaScript/TypeScript", document)):
        span = part["evidence_span"]
        assert document[span["start"] : span["end"]] == span["text"] == part["name"]


def test_split_spans_lie_inside_the_original_span() -> None:
    """Verify split spans lie inside the original span."""
    document = "Tools: AWS (EC2, S3, Lambda, EKS) in production"
    original = _skill("AWS (EC2, S3, Lambda, EKS)", document)
    o = original["evidence_span"]
    for part in split_skill(original):
        span = part["evidence_span"]
        assert o["start"] <= span["start"] < span["end"] <= o["end"]


def test_five_way_compound_splits_fully() -> None:
    """Verify five way compound splits fully."""
    document = "Tools: AWS (EC2, S3, Lambda, EKS) in production"
    parts = split_skill(_skill("AWS (EC2, S3, Lambda, EKS)", document))
    assert [p["name"] for p in parts] == ["AWS", "EC2", "S3", "Lambda", "EKS"]


def test_alias_parenthetical_yields_one_skill_not_two() -> None:
    """Splitting these would make two mentions of a single concept.

    CPython is an alias of python in the alias map, so 'Python (CPython)' must
    narrow to one skill rather than split - the duplicate-concept error the
    templated corpus is tested against.
    """
    document = "Backend in Python (CPython) mostly"
    parts = split_skill(_skill("Python (CPython)", document))
    assert [p["name"] for p in parts] == ["Python"]


def test_no_split_produces_two_parts_with_the_same_canonical_id(taxonomy, alias_map) -> None:
    """Checks the whole allowlist, not one entry."""
    index = build_concept_index(taxonomy, alias_map)
    for compound, parts in SPLITS.items():
        ids = [index.resolve(p) for p in parts]
        resolved = [i for i in ids if i]
        assert len(resolved) == len(set(resolved)), (
            f"{compound!r} splits into parts sharing a canonical id: "
            f"{dict(zip(parts, ids))}"
        )


def test_canonical_id_is_cleared_for_split_parts() -> None:
    """The compound's id described the whole string; a part must re-resolve."""
    document = "Skills: Git/GitHub"
    for part in split_skill(_skill("Git/GitHub", document)):
        assert part["canonical_id"] is None


def test_requirement_and_section_are_inherited() -> None:
    """Verify requirement and section are inherited."""
    document = "Required: JavaScript/TypeScript"
    original = _skill("JavaScript/TypeScript", document, requirement="must_have",
                      section="requirements", cue="Required:")
    for part in split_skill(original):
        assert part["requirement"] == "must_have"
        assert part["section"] == "requirements"
        assert part["cue"] == "Required:"


# --- Not splitting ----------------------------------------------------------


@pytest.mark.parametrize("name", ["CI/CD", "GNU/Linux", "A/B testing", "TCP/IP"])
def test_genuine_single_concepts_are_untouched(name: str) -> None:
    """Verify genuine single concepts are untouched."""
    document = f"Skills: {name} and more"
    assert split_skill(_skill(name, document)) == [_skill(name, document)]


@pytest.mark.parametrize(
    "name",
    [
        "cloud platform (AWS, GCP, or Azure)",
        "orchestration tools (e.g., Airflow or Dagster)",
        "transformer-based models (BERT, GPT, etc.)",
    ],
)
def test_disjunctions_are_never_split(name: str) -> None:
    """One requirement satisfiable several ways is not several requirements.

    Splitting 'a cloud platform (AWS, GCP, or Azure)' would assert the job
    demands all three - one vague label replaced by three false must-haves.
    """
    assert name in KEEP_WHOLE
    document = f"Experience with a {name} required"
    assert len(split_skill(_skill(name, document))) == 1


def test_unknown_name_is_untouched() -> None:
    """Verify unknown name is untouched."""
    document = "Skills: Rust and Go"
    assert split_skill(_skill("Rust", document))[0]["name"] == "Rust"


def test_part_absent_from_the_span_is_dropped_not_guessed() -> None:
    """A part that is not in the quoted text gets no invented offset."""
    document = "Skills: JavaScript only"
    skill = {
        "name": "JavaScript/TypeScript",
        "canonical_id": None,
        # Span quotes text that lacks the TypeScript half.
        "evidence_span": {"start": 8, "end": 18, "text": "JavaScript"},
        "section": "skills",
        "requirement": None,
        "cue": None,
    }
    parts = split_skill(skill)
    assert [p["name"] for p in parts] == ["JavaScript"]
    assert evidence_occurs(document, parts[0]["evidence_span"]["text"])


def test_the_two_lists_do_not_overlap() -> None:
    """Verify the two lists do not overlap."""
    assert not set(SPLITS) & KEEP_WHOLE


# --- Corpus level -----------------------------------------------------------


def test_split_output_reports_net_growth() -> None:
    """Verify split output reports net growth."""
    document = "Skills: JavaScript/TypeScript, Git/GitHub, Python"
    output = {
        "schema_version": "1.0",
        "skills": [
            _skill("JavaScript/TypeScript", document),
            _skill("Git/GitHub", document),
            _skill("Python", document),
        ],
        "experience_years": None,
        "education": [],
    }
    new_output, added = split_output(output)
    assert added == 2  # two compounds each gain one part
    assert len(new_output["skills"]) == 5
    assert output["skills"][0]["name"] == "JavaScript/TypeScript"  # input untouched


def test_committed_corpus_has_no_compound_labels() -> None:
    """The splitter was applied; nothing compound should remain."""
    from app.core.config import PROJECT_ROOT
    from data.gen.instruct_schema import read_jsonl

    path = PROJECT_ROOT / "data" / "instruct" / "raw" / "freeform.jsonl"
    if not path.exists():
        pytest.skip("free-written corpus not generated")
    names = [s["name"] for e in read_jsonl(path) for s in e.output["skills"]]
    assert [n for n in names if n in SPLITS] == []


def test_corpus_compound_candidates_are_all_classified() -> None:
    """A new compound spelling must not pass through unexamined."""
    from app.core.config import PROJECT_ROOT
    from data.gen.instruct_schema import read_jsonl

    path = PROJECT_ROOT / "data" / "instruct" / "raw" / "freeform.jsonl"
    if not path.exists():
        pytest.skip("free-written corpus not generated")
    names = [s["name"] for e in read_jsonl(path) for s in e.output["skills"]]
    assert compound_candidates(names) == []


# --- Unlabelled-mention finder ---------------------------------------------


def test_finds_a_skill_the_gold_label_omits(taxonomy, alias_map) -> None:
    """Verify finds a skill the gold label omits."""
    from app.skills.unlabelled import build_vocabulary, find_unlabelled

    vocab = build_vocabulary(taxonomy, alias_map)
    document = "SKILLS\nPython, Docker\n\nEXPERIENCE\nBuilt pipelines with Kubernetes."
    gold = [
        {
            "name": "Python",
            "canonical_id": "seed:python",
            "evidence_span": {"start": 7, "end": 13, "text": "Python"},
        }
    ]
    found = {extra.surface for extra in find_unlabelled(document, gold, vocab)}
    assert "Kubernetes" in found
    assert "Python" not in found  # already in gold


def test_a_concept_already_in_gold_is_never_reported(taxonomy, alias_map) -> None:
    """Gold holds the alias; the document also spells it out. Not an extra."""
    from app.skills.unlabelled import build_vocabulary, find_unlabelled

    vocab = build_vocabulary(taxonomy, alias_map)
    document = "Ran k8s clusters. Deep Kubernetes experience."
    gold = [
        {
            "name": "k8s",
            "canonical_id": "seed:kubernetes",
            "evidence_span": {"start": 4, "end": 7, "text": "k8s"},
        }
    ]
    assert not [e for e in find_unlabelled(document, gold, vocab)
                if e.canonical_id == "seed:kubernetes"]


def test_a_match_inside_a_gold_span_is_not_an_extra(taxonomy, alias_map) -> None:
    """Verify a match inside a gold span is not an extra."""
    from app.skills.unlabelled import build_vocabulary, find_unlabelled

    vocab = build_vocabulary(taxonomy, alias_map)
    document = "Databases: PostgreSQL only"
    gold = [
        {
            "name": "PostgreSQL",
            "canonical_id": "seed:postgresql",
            "evidence_span": {"start": 11, "end": 21, "text": "PostgreSQL"},
        }
    ]
    # "SQL" lives inside "PostgreSQL" and is not a separate finding.
    assert "SQL" not in {e.surface for e in find_unlabelled(document, gold, vocab)}


def test_degree_field_is_marked_not_body(taxonomy, alias_map) -> None:
    """Regression: 13 of 48 raw hits on the frozen test split were this.

    'M.Sc in Artificial Intelligence' names a field of study, not a skill.
    """
    from app.skills.unlabelled import build_vocabulary, find_unlabelled

    vocab = build_vocabulary(taxonomy, alias_map)
    document = (
        "Backend Developer\n\nEXPERIENCE\nBuilt services.\n\n"
        "EDUCATION\nM.Sc in Artificial Intelligence, Konark Institute, 2022"
    )
    extras = {e.surface: e for e in find_unlabelled(document, [], vocab)}
    assert extras["Artificial intelligence"].context_kind == "education"
    assert not extras["Artificial intelligence"].likely_real


def test_job_title_mention_is_marked_not_body(taxonomy, alias_map) -> None:
    """11 of 48 were a skill word inside a role name ('NLP Engineer')."""
    from app.skills.unlabelled import build_vocabulary, find_unlabelled

    vocab = build_vocabulary(taxonomy, alias_map)
    document = (
        "Acme Corp\nRemote\n\nAbout the role\n"
        "We are hiring a Senior NLP Engineer to join us.\n"
        "You will build services."
    )
    extras = {e.surface: e for e in find_unlabelled(document, [], vocab)}
    if "NLP" in extras:
        assert extras["NLP"].context_kind in {"title", "header"}
        assert not extras["NLP"].likely_real


def test_body_mention_is_marked_likely_real(taxonomy, alias_map) -> None:
    """Verify body mention is marked likely real."""
    from app.skills.unlabelled import build_vocabulary, find_unlabelled

    vocab = build_vocabulary(taxonomy, alias_map)
    document = (
        "Jane Doe\nEngineer\n\nREQUIREMENTS\n"
        "Work with Python is core to this role.\nWe value code review."
    )
    extras = {e.surface: e for e in find_unlabelled(document, [], vocab)}
    assert extras["Python"].context_kind == "body"
    assert extras["Python"].likely_real


def test_short_vocabulary_entries_are_skipped(taxonomy, alias_map) -> None:
    """One- and two-character names match too much to suggest."""
    from app.skills.unlabelled import build_vocabulary

    vocab = build_vocabulary(taxonomy, alias_map)
    assert all(len(surface) >= 3 for surface, _, _ in vocab)


def test_longer_skills_are_searched_first(taxonomy, alias_map) -> None:
    """Verify longer skills are searched first."""
    from app.skills.unlabelled import build_vocabulary

    lengths = [len(s) for s, _, _ in build_vocabulary(taxonomy, alias_map)]
    assert lengths == sorted(lengths, reverse=True)
