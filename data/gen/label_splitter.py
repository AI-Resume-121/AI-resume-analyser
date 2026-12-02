"""Splits gold labels that join two skills into one name.

The teacher sometimes labels two skills as a single mention -
``JavaScript/TypeScript``, ``Prometheus/Grafana``, ``AWS (EC2, S3, Lambda,
EKS)``. Trained on those, the student learns to emit compound names, and a
compound name can never match a taxonomy concept, so every one is also an
unresolved ``canonical_id``.

Most slash-joined names are **not** compounds. ``CI/CD``, ``GNU/Linux``,
``A/B testing`` and ``CI/CD pipelines`` are single concepts that people write
with a slash, and splitting them would invent skills nobody listed. So this is
an explicit allowlist, not a rule: a name is split only if it appears in
:data:`SPLITS`, and :data:`KEEP_WHOLE` records the ones deliberately left alone
so the decision is visible rather than implied by absence.

Each part keeps a real evidence span. The part is located *inside the original
span's text*, and its offsets are the original span's start plus that position,
so a split span still quotes the document exactly and still points at the right
characters. A part that cannot be found inside the original span is left
unsplit rather than given a guessed offset.
"""

from __future__ import annotations

from typing import Final

#: Compound label -> the skills it denotes, in the order they appear in the
#: text. A one-element tuple means "keep one skill, drop the parenthetical":
#: that is the right action when the bracketed text is an *alias* of the same
#: concept, because splitting would yield two mentions resolving to one
#: canonical id - the duplicate-concept error the templated corpus is tested
#: against. `Python (CPython)` and `JavaScript (ES2015)` are this case:
#: `CPython` and `ES2015` are alias entries for `python` and `javascript`.
#:
#: Extend only after checking the parts are genuinely separate concepts.
SPLITS: Final[dict[str, tuple[str, ...]]] = {
    # Two distinct skills.
    "JavaScript/TypeScript": ("JavaScript", "TypeScript"),
    "JavaScript/ECMAScript": ("JavaScript",),
    "Prometheus/Grafana": ("Prometheus", "Grafana"),
    "Git/GitHub": ("Git", "GitHub"),
    "Dart/Flutter": ("Dart", "Flutter"),
    "HTML5/CSS3": ("HTML5", "CSS3"),
    "CSS/SCSS": ("CSS", "SCSS"),
    "React/Node.js": ("React", "Node.js"),
    "Node/Express": ("Node", "Express"),
    "Excel/Sheets modelling": ("Excel", "Sheets"),
    "AWS (EC2, S3, Lambda, EKS)": ("AWS", "EC2", "S3", "Lambda", "EKS"),
    "AWS (S3 and CloudFront)": ("AWS", "S3", "CloudFront"),
    "Kubernetes (EKS)": ("Kubernetes", "EKS"),
    "Python (pandas)": ("Python", "pandas"),
    "Python (pandas, openpyxl)": ("Python", "pandas", "openpyxl"),

    # Parenthetical is an alias or qualifier of the same concept: keep one.
    "Python (CPython)": ("Python",),
    "PostgreSQL (pgsql)": ("PostgreSQL",),
    "JavaScript (ES2015)": ("JavaScript",),
    "JavaScript (ES2015+)": ("JavaScript",),
    "JavaScript (ES6)": ("JavaScript",),
    "JavaScript (ES6+)": ("JavaScript",),
    "JavaScript (ES6, JS)": ("JavaScript",),
    "Kubernetes (K8s)": ("Kubernetes",),
    "Kubernetes (Kube)": ("Kubernetes",),
    "Kube (Kubernetes)": ("Kubernetes",),
    "TF (TensorFlow)": ("TensorFlow",),
    "Docker (containerization)": ("Docker",),
    "Excel (advanced)": ("Excel",),
    "Search engine optimization (SEO)": ("Search engine optimization",),
    "search engine optimization (SEO)": ("search engine optimization",),
    "Linux (Debian/Ubuntu)": ("Linux",),
}

#: Names containing a slash, comma or parenthesis that are ONE label. Listed so
#: the choice to keep them is explicit rather than implied by absence.
#:
#: Two kinds:
#:  * genuine single concepts people write with a slash - CI/CD, GNU/Linux,
#:    A/B testing, TCP/IP, ETL/ELT;
#:  * **disjunctions** - "a cloud platform (AWS, GCP, or Azure)" names one
#:    requirement satisfiable three ways. Splitting it would assert the job
#:    requires all three, turning one vague requirement into three false
#:    must-haves. A vague label is honest; three invented ones are not.
KEEP_WHOLE: Final[frozenset[str]] = frozenset(
    {
        "CI/CD",
        "CI/CD pipelines",
        "CI/CD best practices",
        "GNU/Linux",
        "A/B testing",
        "AI/ML",
        "TCP/IP",
        "and/or",
        "ETL/ELT patterns",
        "cloud platform (AWS, GCP, or Azure)",
        "cloud platforms (AWS, GCP, or Azure)",
        "cloud data warehouse (e.g., Snowflake or BigQuery)",
        "orchestration tools (e.g., Airflow or Dagster)",
        "streaming (e.g., Kafka)",
        "transformer-based models (BERT, GPT, etc.)",
    }
)


def split_skill(skill: dict) -> list[dict]:
    """Return ``skill`` split into its parts, or ``[skill]`` unchanged.

    Args:
        skill: A serialised ``ExtractedSkill`` dict, with an ``evidence_span``
            holding ``start``, ``end`` and ``text``.

    Returns:
        One dict per resulting skill. Each part's span lies inside the original
        span. Parts that cannot be located in the span text are dropped, and if
        none can be located the original skill is returned untouched. A
        one-element mapping narrows the label without adding a mention.
    """
    name = skill["name"]
    parts = SPLITS.get(name)
    if not parts:
        return [skill]

    span = skill["evidence_span"]
    out: list[dict] = []
    for part in parts:
        # Case-sensitive on purpose: the compound was written with these exact
        # spellings, so a case difference means we are looking at the wrong
        # text and a guessed offset would be worse than no split.
        offset = span["text"].find(part)
        if offset == -1:
            continue
        child = dict(skill)
        child["name"] = part
        child["evidence_span"] = {
            "start": span["start"] + offset,
            "end": span["start"] + offset + len(part),
            "text": part,
        }
        # The compound's taxonomy id belonged to the whole string, so it cannot
        # stand for a part. Left None and re-resolved by the caller.
        child["canonical_id"] = None
        out.append(child)

    return out or [skill]


def split_output(output: dict) -> tuple[dict, int]:
    """Split every compound label in one example's ``output``.

    Returns:
        ``(new_output, parts_added)`` - ``parts_added`` is the net growth in
        skill count, so a caller can report before/after totals.
    """
    before = len(output.get("skills", []))
    skills: list[dict] = []
    for skill in output.get("skills", []):
        skills.extend(split_skill(skill))
    new_output = dict(output)
    new_output["skills"] = skills
    return new_output, len(skills) - before


def compound_candidates(names: list[str]) -> list[str]:
    """Names that look compound but are in neither list, for review.

    Keeps the allowlist honest: a new compound spelling shows up here instead
    of passing through silently.
    """
    import re

    return sorted(
        {
            name
            for name in names
            if re.search(r"[(/]|,", name)
            and name not in SPLITS
            and name not in KEEP_WHOLE
        }
    )
