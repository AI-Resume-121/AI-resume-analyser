"""Fixed fact-sets rendered by two different models into paired test documents.

The free-form half of the test split exists to measure extraction on realistic
prose. But if one model writes both the training data and the test documents,
and that same model is evaluation row (e), then row (e) is scored on text in
its own style and the retention ratio F1(d)/F1(e) is inflated.

A *blueprint* separates the facts from the prose. It fixes the skills, role,
employment dates, education and derived experience_years; two models then each
write a document expressing exactly those facts. The pair shares one gold skill
set and differs only in writing, so the per-blueprint F1 difference isolates
author style from task difficulty - which two unrelated document sets could not.

Rendering is validated, not trusted: a document missing a blueprint skill is
rejected rather than silently relabelled, because dropping the skill would make
the two halves of a pair unequal and destroy the pairing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Final

from app.skills.normalizer import canonical_form
from data.gen.placeholders import PROMPT_RULES
from data.gen.skill_pool import SkillPool

#: Share of blueprint skills drawn from the held-out concept pool.
HELDOUT_SKILL_RATIO: Final[float] = 0.3

_ROLES: Final[tuple[str, ...]] = (
    "Backend Developer", "Frontend Developer", "Full Stack Developer",
    "Data Analyst", "Machine Learning Engineer", "DevOps Engineer",
    "Data Engineer", "QA Automation Engineer", "Mobile Developer",
    "Site Reliability Engineer", "NLP Engineer", "Cloud Engineer",
)
#: Seniority is DERIVED from total experience, never drawn independently.
#: Drawing it at random produced documents that contradicted themselves - a
#: "senior" engineer with two years of history - which is both unrealistic and
#: a fair reason for a reviewer to drop the example.
_SENIORITY_BANDS: Final[tuple[tuple[float, str], ...]] = (
    (2.0, "entry-level"),
    (4.0, "junior"),
    (8.0, "mid-level"),
    (float("inf"), "senior"),
)


def seniority_for(years: float) -> str:
    """Return the seniority label consistent with ``years`` of experience."""
    return next(label for threshold, label in _SENIORITY_BANDS if years < threshold)
_DEGREES: Final[tuple[tuple[str, str], ...]] = (
    ("B.Tech", "Computer Science and Engineering"),
    ("B.E.", "Information Technology"),
    ("B.Sc", "Computer Science"),
    ("M.Tech", "Data Science"),
    ("B.C.A", "Computer Applications"),
)

#: How the required/preferred distinction should be worded. Varied so the
#: must-have classifier is not evaluated against one fixed cue vocabulary.
_CUE_STYLES: Final[tuple[str, ...]] = (
    "plain headings such as Required and Preferred",
    "sentence-embedded cues such as you must have and it helps if you have",
    "a bulleted list of essentials versus a separate bonus list",
    "narrative paragraphs stating what is non-negotiable and what is welcome",
)

_COMPANIES: Final[tuple[str, ...]] = (
    "Sablefish Networks", "Quillon Research", "Mirepoix Logistics",
    "Tandem Ironworks", "Halberd Analytics", "Orrery Systems",
)
_INSTITUTIONS: Final[tuple[str, ...]] = (
    "Bhadrachalam University of Technology",
    "Konark Institute of Applied Sciences",
    "Pallava Institute of Engineering",
)


@dataclass(frozen=True, slots=True)
class Employment:
    """One role with explicit years, so experience_years stays derivable."""

    title: str
    company: str
    start_year: int
    end_year: int

    @property
    def years(self) -> int:
        """Duration in whole years."""
        return self.end_year - self.start_year


@dataclass(frozen=True, slots=True)
class Blueprint:
    """A fixed fact-set for one document, rendered by several models."""

    blueprint_id: str
    task: str
    role: str
    seniority: str
    #: (surface form, canonical taxonomy id) pairs.
    skills: tuple[tuple[str, str], ...]
    #: Surfaces that are hard requirements. Job descriptions only.
    must_have: tuple[str, ...]
    employments: tuple[Employment, ...]
    degree: str
    field: str
    institution: str
    graduation_year: int
    cue_style: str
    experience_years: float

    @property
    def is_job(self) -> bool:
        """True for a job description."""
        return self.task == "job_extraction"

    @property
    def surfaces(self) -> tuple[str, ...]:
        """Every skill surface form this document must contain."""
        return tuple(surface for surface, _ in self.skills)

    def canonical_id_for(self, surface: str) -> str | None:
        """Taxonomy ID for a surface form, compared canonically."""
        key = canonical_form(surface)
        for candidate, canonical_id in self.skills:
            if canonical_form(candidate) == key:
                return canonical_id
        return None

    def requirement_for(self, surface: str) -> str:
        """must_have or nice_to_have for a job-description skill."""
        return "must_have" if surface in self.must_have else "nice_to_have"


def _pick_skills(
    rng: random.Random, pool: SkillPool, count: int
) -> tuple[tuple[str, str], ...]:
    """Choose distinct concepts, mostly seen in training with some held out."""
    grouped = pool.mixed_by_concept(heldout_ratio=HELDOUT_SKILL_RATIO)
    chosen_ids = rng.sample(sorted(grouped), k=min(count, len(grouped)))
    return tuple((rng.choice(grouped[cid]).surface, cid) for cid in chosen_ids)


def build_blueprints(
    count: int, pool: SkillPool, *, seed: int = 20260110
) -> list[Blueprint]:
    """Build ``count`` blueprints, alternating resumes and job descriptions.

    Deterministic for a fixed seed, so the same fact-sets can be re-rendered by
    a third model later without disturbing the existing pairs.
    """
    rng = random.Random(seed)
    blueprints: list[Blueprint] = []

    for index in range(count):
        is_job = index % 2 == 1
        skills = _pick_skills(rng, pool, rng.randint(6, 10))

        employments: list[Employment] = []
        end_year = rng.randint(2024, 2026)
        role = rng.choice(_ROLES)
        for _ in range(rng.randint(1, 3)):
            duration = rng.randint(1, 3)
            employments.append(
                Employment(role, rng.choice(_COMPANIES), end_year - duration, end_year)
            )
            end_year = end_year - duration - rng.choice([0, 0, 1])

        degree, field = rng.choice(_DEGREES)
        earliest = min((e.start_year for e in employments), default=2026)
        split_at = max(2, len(skills) * 2 // 3)
        total_years = float(sum(e.years for e in employments))

        blueprints.append(
            Blueprint(
                blueprint_id=f"bp-{index:03d}",
                task="job_extraction" if is_job else "resume_extraction",
                role=role,
                seniority=seniority_for(total_years),
                skills=skills,
                must_have=tuple(s for s, _ in skills[:split_at]) if is_job else (),
                employments=tuple(employments),
                degree=degree,
                field=field,
                institution=rng.choice(_INSTITUTIONS),
                graduation_year=earliest - rng.choice([0, 0, 1]),
                cue_style=rng.choice(_CUE_STYLES),
                experience_years=total_years,
            )
        )

    return blueprints


def render_prompt(blueprint: Blueprint) -> list[dict[str, str]]:
    """Chat messages instructing a model to write this blueprint as prose.

    The model writes only the document - never labels. Labels come from the
    blueprint, with offsets located in whatever text the model produced, so two
    renderings of one blueprint cannot disagree about the facts.
    """
    if blueprint.is_job:
        must = ", ".join(blueprint.must_have)
        nice = ", ".join(s for s in blueprint.surfaces if s not in blueprint.must_have)
        body = (
            f"Write ONE realistic job description for a {blueprint.seniority} "
            f"{blueprint.role}.\n\n"
            "It must mention EVERY one of these skills, spelled EXACTLY as written:\n"
            f"  required:  {must}\n"
            f"  preferred: {nice}\n\n"
            "Also state:\n"
            f"- that {blueprint.experience_years:.0f} years of experience are required\n"
            f"- that a {blueprint.degree} in {blueprint.field} is expected\n\n"
            f"Make the required/preferred distinction clear using {blueprint.cue_style}.\n"
            "Do not mention any other named technology. Vary the layout; do not write\n"
            "a tidy template. Reply with the job description text only - no JSON and\n"
            "no commentary."
        )
    else:
        history = "\n".join(
            f"  - {e.title} at {e.company}, {e.start_year} to {e.end_year}"
            for e in blueprint.employments
        )
        body = (
            f"Write ONE realistic resume for a {blueprint.seniority} {blueprint.role}.\n\n"
            "It must mention EVERY one of these skills, spelled EXACTLY as written:\n"
            f"  {', '.join(blueprint.surfaces)}\n\n"
            "Employment history to express (state the years explicitly):\n"
            f"{history}\n\n"
            f"Education: {blueprint.degree} in {blueprint.field}, "
            f"{blueprint.institution}, graduated {blueprint.graduation_year}.\n\n"
            "Include a contact line with a FICTIONAL name and an email at example.com,\n"
            "and at least one quantified achievement. Do not mention any other named\n"
            "technology. Vary the layout; do not write a tidy template. Reply with the\n"
            "resume text only - no JSON and no commentary."
        )

    return [
        {
            "role": "system",
            "content": (
                "You write realistic synthetic recruitment documents for an academic "
                "dataset. All people, companies and institutions are fictional. You "
                "reply with the document text only."
            ),
        },
        {"role": "user", "content": body},
    ]
