"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.skills.normalizer import AliasMap, load_alias_map
from app.skills.resolver import ConceptIndex, build_concept_index
from app.skills.schema import Taxonomy
from app.skills.taxonomy import load_taxonomy

#: A resume exercising the awkward cases: decorative bullets, a ligature, an em
#: dash, a hyphenated line break, multiword and abbreviated skills, a contact
#: block, and a skill listed but never evidenced in experience.
MESSY_RESUME = """\
Priya Nair
priya.nair@example.com | +91 98765 43210
Gender: Female | Age: 23

PROFESSIONAL SUMMARY
Backend engineer focused on eﬃcient data pipelines and K8s—based deployments.

TECHNICAL SKILLS
Python, Node.JS, k8s, Amazon Web Services (AWS), scikit-learn, Tableau

WORK EXPERIENCE
Backend Developer, Northwind Systems (2022 - 2024)
• Built ingestion services in Python, cutting nightly runtime by 40%.
• Deployed workloads to k8s across three regions.

PROJECTS
Resume Ranker — a scikit-learn project that ranked 1,200 resumes.

EDUCATION
B.Tech in Computer Scie-
nce, Vellore Institute of Technology, 2022
"""

SAMPLE_JD = """\
Northwind Systems is hiring a Senior Backend Developer.

Responsibilities
Build and operate production services.

Requirements
Required: Python, PostgreSQL, Docker
At least 3 years of professional experience.
B.Tech in Computer Science or equivalent.

Nice to have: Kubernetes, Terraform
"""


@pytest.fixture(scope="session")
def taxonomy() -> Taxonomy:
    """The loaded taxonomy - ESCO when present, otherwise the dev seed."""
    return load_taxonomy()


@pytest.fixture(scope="session")
def alias_map() -> AliasMap:
    """The loaded alias map."""
    return load_alias_map()


@pytest.fixture(scope="session")
def concept_index(taxonomy: Taxonomy, alias_map: AliasMap) -> ConceptIndex:
    """Canonical-form lookup over the taxonomy."""
    return build_concept_index(taxonomy, alias_map)


@pytest.fixture
def messy_resume_text() -> str:
    """Raw (un-normalised) resume text with typographic debris."""
    return MESSY_RESUME


@pytest.fixture
def sample_jd_text() -> str:
    """Raw job-description text."""
    return SAMPLE_JD


@pytest.fixture
def tmp_txt_file(tmp_path: Path, messy_resume_text: str) -> Path:
    """The messy resume written to a UTF-8 .txt file."""
    path = tmp_path / "resume.txt"
    path.write_text(messy_resume_text, encoding="utf-8")
    return path
