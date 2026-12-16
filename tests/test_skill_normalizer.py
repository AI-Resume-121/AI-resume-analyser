"""Tests for skill canonicalisation and the alias map."""

from __future__ import annotations

import pytest

from app.skills.normalizer import AliasMap, canonical_form, load_alias_map
from app.skills.resolver import ConceptIndex


@pytest.mark.parametrize(
    ("surface", "expected"),
    [
        ("Python", "python"),
        ("PYTHON", "python"),
        ("  python  ", "python"),
        ("Node.JS", "nodejs"),
        ("nodejs", "nodejs"),
        ("node.js", "nodejs"),
        ("C++", "c++"),
        ("c#", "c#"),
        ("scikit-learn", "scikit learn"),
        ("scikit learn", "scikit learn"),
        ("Amazon Web Services (AWS)", "amazon web services aws"),
        ("Machine  Learning", "machine learning"),
    ],
)
def test_canonical_form(surface: str, expected: str) -> None:
    """Verify canonical form."""
    assert canonical_form(surface) == expected


def test_dot_is_deleted_not_spaced() -> None:
    # The bug this guards: substituting a space would make these unequal, so
    # "Node.JS" on a resume would never match "NodeJS" in a JD.
    """Verify dot is deleted not spaced."""
    assert canonical_form("Node.JS") == canonical_form("NodeJS")


def test_plus_and_hash_survive_canonicalisation() -> None:
    # Dropping them would merge C, C++ and C# into one concept.
    """Verify plus and hash survive canonicalisation."""
    assert canonical_form("C++") != canonical_form("C")
    assert canonical_form("C#") != canonical_form("C")


def test_case_and_punctuation_insensitive_resolution(alias_map: AliasMap) -> None:
    """Verify case and punctuation insensitive resolution."""
    assert alias_map.resolve("K8S") == "kubernetes"
    assert alias_map.resolve("k8s") == "kubernetes"


@pytest.mark.parametrize(
    ("alias", "target"),
    [
        ("k8s", "kubernetes"),
        ("JS", "javascript"),
        ("AWS", "amazon web services"),
        ("sklearn", "scikit learn"),
        ("ML", "machine learning"),
        ("CI/CD", "continuous integration"),
        ("PySpark", "apache spark"),
    ],
)
def test_known_aliases_resolve(alias_map: AliasMap, alias: str, target: str) -> None:
    """Verify known aliases resolve."""
    assert alias_map.resolve(alias) == target


def test_unknown_surface_passes_through(alias_map: AliasMap) -> None:
    """Verify unknown surface passes through."""
    assert alias_map.resolve("Zzyzx Framework") == "zzyzx framework"


def test_ambiguous_alias_is_absent(alias_map: AliasMap) -> None:
    # Bare "go" is excluded on purpose: "go to market", "go-getter".
    """Verify ambiguous alias is absent."""
    assert "go" not in alias_map.mapping


def test_display_forms_preserve_natural_casing(alias_map: AliasMap) -> None:
    # The data generator writes these into documents verbatim, so "ML" must not
    # have been flattened to "ml".
    """Verify display forms preserve natural casing."""
    assert "ML" in alias_map.display_forms_for("machine learning")
    assert "K8s" in alias_map.display_forms_for("kubernetes")


def test_duplicate_alias_across_targets_is_rejected(tmp_path) -> None:
    """Verify duplicate alias across targets is rejected."""
    path = tmp_path / "aliases.yaml"
    path.write_text(
        "skills:\n  kubernetes: [k8s]\n  docker: [k8s]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mapped to both"):
        load_alias_map(path)


def test_alias_chains_are_flattened(tmp_path) -> None:
    """Verify alias chains are flattened."""
    path = tmp_path / "aliases.yaml"
    path.write_text("skills:\n  kubernetes: [kube]\n  kube: [k8s]\n", encoding="utf-8")
    alias_map = load_alias_map(path)
    assert alias_map.resolve("k8s") == "kubernetes"


def test_alias_cycle_is_rejected(tmp_path) -> None:
    """Verify alias cycle is rejected."""
    path = tmp_path / "aliases.yaml"
    path.write_text("skills:\n  a: [b]\n  b: [a]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cycle"):
        load_alias_map(path)


def test_missing_alias_file_raises() -> None:
    """Verify missing alias file raises."""
    with pytest.raises(FileNotFoundError):
        load_alias_map(__import__("pathlib").Path("does-not-exist.yaml"))


def test_concept_index_resolves_via_alias(concept_index: ConceptIndex) -> None:
    """Verify concept index resolves via alias."""
    resolved = concept_index.resolve("k8s")
    assert resolved is not None
    assert "kubernetes" in resolved.lower()


def test_concept_index_resolves_exact_label(concept_index: ConceptIndex) -> None:
    """Verify concept index resolves exact label."""
    assert concept_index.resolve("Python") is not None


def test_concept_index_returns_none_when_unresolved(concept_index: ConceptIndex) -> None:
    # Returning None rather than guessing is what makes the unresolved rate a
    # usable diagnostic.
    """Verify concept index returns none when unresolved."""
    assert concept_index.resolve("Zzyzx Framework 9000") is None
