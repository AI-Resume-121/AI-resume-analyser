"""Loads a skill taxonomy from ESCO, or from the development seed.

One interface, two backends. The ESCO CSV requires accepting a licence at
download time so it cannot be vendored; the seed file lets the pipeline run
before ESCO is present, and is marked as non-reportable so seed-based numbers
can never be mistaken for ESCO results.

Download ESCO v1.2.0 (Classification -> CSV -> English) from
https://esco.ec.europa.eu/en/use-esco/download and place ``skills_en.csv`` at
``data/taxonomy/esco/skills_en.csv``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Final

from app.core.config import PROJECT_ROOT
from app.core.logging import get_logger
from app.parsing.normalizer import normalize_text
from app.skills.schema import Skill, Taxonomy, TaxonomySource

logger = get_logger(__name__)

ESCO_CSV_PATH: Final[Path] = PROJECT_ROOT / "data" / "taxonomy" / "esco" / "skills_en.csv"
DEV_SEED_CSV_PATH: Final[Path] = PROJECT_ROOT / "data" / "taxonomy" / "dev_seed_skills.csv"

#: Labels are passed through the document normaliser at load time. ESCO is
#: real-world text: 50 of its 100,650 labels contain a curly apostrophe, a
#: superscript digit or a U+2010 hyphen that the normaliser rewrites. Since
#: generated documents are normalised, an unnormalised label inserted into one
#: shifts every recorded character offset - which is exactly what
#: Document.assert_normalised caught when ESCO was first loaded.

#: ESCO separates alternative labels with newlines inside a quoted CSV field.
_ESCO_ALT_LABEL_SEPARATOR: Final[str] = "\n"

#: Required ESCO columns, matched case-insensitively against the real header.
_ESCO_URI_COLUMNS: Final[tuple[str, ...]] = ("concepturi", "conceptUri".lower())
_ESCO_LABEL_COLUMNS: Final[tuple[str, ...]] = ("preferredlabel",)
_ESCO_ALT_COLUMNS: Final[tuple[str, ...]] = ("altlabels",)

#: ESCO includes non-skill rows and deprecated concepts; both are excluded.
_ESCO_ACTIVE_STATUS: Final[str] = "released"


class TaxonomyNotFoundError(FileNotFoundError):
    """Raised when a requested taxonomy file is absent."""


def _resolve_column(header: list[str], candidates: tuple[str, ...]) -> str | None:
    """Find the real column name matching any of ``candidates``, ignoring case."""
    lowered = {name.strip().lower(): name for name in header}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def load_esco_taxonomy(path: Path = ESCO_CSV_PATH) -> Taxonomy:
    """Load the ESCO skills CSV.

    Args:
        path: Path to ``skills_en.csv``.

    Returns:
        A reportable :class:`Taxonomy`.

    Raises:
        TaxonomyNotFoundError: If ``path`` does not exist.
        ValueError: If the expected columns are absent. The error lists the
            columns actually found, because ESCO's export layout varies between
            releases and a wrong-file mistake should be obvious rather than
            surfacing later as mysteriously poor recall.
    """
    if not path.exists():
        raise TaxonomyNotFoundError(
            f"ESCO CSV not found at {path}. Download ESCO v1.2.0 "
            "(Classification -> CSV -> English) from "
            "https://esco.ec.europa.eu/en/use-esco/download and place "
            "skills_en.csv there. Until then use load_dev_seed_taxonomy(), whose "
            "results are NOT reportable."
        )

    skills: list[Skill] = []
    skipped_inactive = 0
    skipped_blank = 0

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []

        uri_column = _resolve_column(header, _ESCO_URI_COLUMNS)
        label_column = _resolve_column(header, _ESCO_LABEL_COLUMNS)
        alt_column = _resolve_column(header, _ESCO_ALT_COLUMNS)
        status_column = _resolve_column(header, ("status",))

        if uri_column is None or label_column is None:
            raise ValueError(
                f"{path.name} does not look like the ESCO skills export: expected "
                f"conceptUri and preferredLabel columns, found {header}"
            )

        # Exclude retired or incomplete concepts before constructing skill records.
        for row in reader:
            if status_column and row.get(status_column, "").strip().lower() not in (
                "",
                _ESCO_ACTIVE_STATUS,
            ):
                skipped_inactive += 1
                continue

            skill_id = (row.get(uri_column) or "").strip()
            preferred = normalize_text((row.get(label_column) or "").strip())
            if not skill_id or not preferred:
                skipped_blank += 1
                continue

            raw_alts = (row.get(alt_column) or "") if alt_column else ""
            alt_labels = tuple(
                normalize_text(part.strip())
                for part in raw_alts.split(_ESCO_ALT_LABEL_SEPARATOR)
                if part.strip()
            )

            skills.append(
                Skill(
                    skill_id=skill_id,
                    preferred_label=preferred,
                    alt_labels=alt_labels,
                    source=TaxonomySource.ESCO,
                )
            )

    logger.info(
        "loaded ESCO taxonomy",
        extra={
            "concepts": len(skills),
            "skipped_inactive": skipped_inactive,
            "skipped_blank": skipped_blank,
        },
    )
    return Taxonomy(
        skills=tuple(skills),
        source=TaxonomySource.ESCO,
        meta={
            "path": str(path),
            "concepts": len(skills),
            "skipped_inactive": skipped_inactive,
            "skipped_blank": skipped_blank,
        },
    )


def load_dev_seed_taxonomy(path: Path = DEV_SEED_CSV_PATH) -> Taxonomy:
    """Load the hand-authored development seed taxonomy.

    NOT ESCO and not reportable. Exists only so the pipeline and its tests run
    without the licensed download.
    """
    if not path.exists():
        raise TaxonomyNotFoundError(f"development seed taxonomy not found at {path}")

    skills: list[Skill] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            skill_id = (row.get("skill_id") or "").strip()
            preferred = (row.get("preferred_label") or "").strip()
            if not skill_id or not preferred:
                continue
            alt_labels = tuple(
                part.strip() for part in (row.get("alt_labels") or "").split("|") if part.strip()
            )
            skills.append(
                Skill(
                    skill_id=skill_id,
                    preferred_label=preferred,
                    alt_labels=alt_labels,
                    source=TaxonomySource.DEV_SEED,
                )
            )

    return Taxonomy(
        skills=tuple(skills),
        source=TaxonomySource.DEV_SEED,
        meta={"path": str(path), "concepts": len(skills)},
    )


def load_combined_taxonomy(
    esco_path: Path = ESCO_CSV_PATH, seed_path: Path = DEV_SEED_CSV_PATH
) -> Taxonomy:
    """ESCO, plus the seed concepts ESCO does not already cover.

    ESCO is organised around competences rather than products, so it carries no
    label for Jira, Django, Docker, Kubernetes or scikit-learn. Loading ESCO on
    its own therefore *reduced* skill coverage on a test paragraph from 12
    matches to 7, and would have stopped the surrogate substituter protecting
    those tool names from being replaced as if they were people.

    So the two are unioned, and reportability moves to the concept:
    ESCO-backed concepts have ``is_reportable`` True, seed-only concepts False.
    A seed concept is dropped when any of its labels already resolves to an
    ESCO concept, so ESCO always wins a collision and no concept is duplicated.

    Returns:
        A taxonomy whose source is :attr:`TaxonomySource.COMBINED`.
    """
    from app.skills.normalizer import canonical_form

    esco = load_esco_taxonomy(esco_path)
    seed = load_dev_seed_taxonomy(seed_path)

    covered = {
        canonical_form(label)
        for skill in esco.skills
        for label in skill.all_labels
        if canonical_form(label)
    }
    # ESCO takes precedence when a seed label collides with an ESCO label.
    extra = tuple(
        skill for skill in seed.skills
        if not any(canonical_form(label) in covered for label in skill.all_labels)
    )
    logger.info(
        "combined taxonomy built",
        extra={"esco_concepts": len(esco.skills),
               "seed_concepts_kept": len(extra),
               "seed_concepts_covered_by_esco": len(seed.skills) - len(extra)},
    )
    return Taxonomy(skills=(*esco.skills, *extra), source=TaxonomySource.COMBINED)


def load_taxonomy(*, prefer_esco: bool = True, combine_seed: bool = True) -> Taxonomy:
    """Load ESCO if available, otherwise the development seed.

    Args:
        prefer_esco: Use ESCO when its CSV is present.
        combine_seed: Union the seed tool vocabulary in alongside ESCO. On by
            default because ESCO alone loses concrete tool names; pass False
            for a strictly ESCO-only taxonomy.

    Logs a warning on fallback. Callers that publish numbers must check
    :attr:`Skill.is_reportable` per concept rather than assuming every concept
    came from ESCO.
    """
    if prefer_esco and ESCO_CSV_PATH.exists():
        return load_combined_taxonomy() if combine_seed else load_esco_taxonomy()

    logger.warning(
        "ESCO taxonomy absent - falling back to the development seed. "
        "Results from this taxonomy are NOT reportable.",
        extra={"expected_path": str(ESCO_CSV_PATH)},
    )
    return load_dev_seed_taxonomy()
