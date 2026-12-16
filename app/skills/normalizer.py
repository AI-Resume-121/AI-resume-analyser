"""Canonicalises skill surface forms before matching.

Two distinct jobs, kept separate:

* :func:`canonical_form` is mechanical - case, punctuation, spacing. It makes
  ``"Node.JS"``, ``"node js"`` and ``"NodeJS"`` compare equal.
* :func:`AliasMap` is editorial - a hand-written mapping of abbreviations and
  trade names onto taxonomy labels (``k8s`` -> ``kubernetes``). ESCO does not
  list ``k8s``, so without this layer recall on real resumes collapses.

Both run *before* the PhraseMatcher sees text, so the matcher only ever deals
with one surface form per concept.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import yaml

from app.core.config import PROJECT_ROOT

ALIASES_PATH: Final[Path] = PROJECT_ROOT / "data" / "taxonomy" / "aliases.yaml"

#: '+' and '#' are significant in skill names (C++, C#, F#) and must survive.
_KEEP_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9+# ]+")
_SPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")

#: Dots are *deleted* rather than turned into spaces, so "node.js" and "nodejs"
#: canonicalise identically. Substituting a space instead would make those two
#: spellings of the same skill compare unequal - the exact failure this layer
#: exists to prevent.
_DOT_RE: Final[re.Pattern[str]] = re.compile(r"\.")


def canonical_form(surface: str) -> str:
    """Reduce a surface form to a comparable key.

    Lowercases, deletes dots, replaces remaining punctuation with a space, and
    collapses whitespace. Purely mechanical - no synonym knowledge.

    >>> canonical_form("Node.JS")
    'nodejs'
    >>> canonical_form("  C++  ")
    'c++'
    >>> canonical_form("Amazon Web Services (AWS)")
    'amazon web services aws'
    >>> canonical_form("scikit-learn")
    'scikit learn'
    """
    lowered = surface.lower().strip()
    dotless = _DOT_RE.sub("", lowered)
    stripped = _KEEP_RE.sub(" ", dotless)
    return _SPACE_RE.sub(" ", stripped).strip()


@dataclass(frozen=True, slots=True)
class AliasMap:
    """Maps canonical alias keys onto canonical target labels.

    Attributes:
        mapping: ``canonical_form(alias)`` -> ``canonical_form(target)``.
        display: ``canonical_form(target)`` -> alias spellings exactly as written
            in the YAML. Matching only needs the canonical keys, but the data
            generator needs natural casing: writing ``ml`` or ``js`` into a
            synthetic skills list looks wrong, where ``ML`` and ``JS`` are how
            people actually write them. **Generation only**: it omits the
            ``matching_only`` section on purpose.
        spellings: ``canonical_form(alias)`` -> the alias exactly as written,
            for *every* alias in :attr:`mapping`, both sections. This is what
            matchers must use; see :meth:`matching_forms`.
    """

    mapping: dict[str, str]
    display: dict[str, tuple[str, ...]] = field(default_factory=dict)
    spellings: dict[str, str] = field(default_factory=dict)

    def resolve(self, surface: str) -> str:
        """Return the canonical target for ``surface``, or its canonical form.

        Resolution is single-step by design: chains are flattened at load time,
        so this cannot loop.

        >>> AliasMap({"k8s": "kubernetes"}).resolve("K8s")
        'kubernetes'
        >>> AliasMap({}).resolve("Python")
        'python'
        """
        key = canonical_form(surface)
        return self.mapping.get(key, key)

    def expansions_for(self, target: str) -> tuple[str, ...]:
        """Return every canonicalised alias pointing at ``target``.

        Used to register extra PhraseMatcher patterns for a taxonomy concept.
        """
        key = canonical_form(target)
        return tuple(sorted(alias for alias, mapped in self.mapping.items() if mapped == key))

    def display_forms_for(self, target: str) -> tuple[str, ...]:
        """Return aliases for ``target`` in their original YAML spelling.

        For generating realistic document text, **not for matching**. It omits
        ``matching_only`` aliases, and it is keyed by the alias target, so a
        concept whose preferred label differs from that target gets nothing.
        Matchers built on it silently lost 35 of 108 aliases (D25); use
        :meth:`matching_forms` instead.
        """
        return self.display.get(canonical_form(target), ())

    def matching_forms(self) -> tuple[str, ...]:
        """Every alias :meth:`resolve` knows, in its original spelling.

        The complete set a matcher or a guard must recognise. Original
        spelling matters: short aliases such as ``ML`` or ``Go`` are matched
        case-sensitively under the canonical locator rule, so a lowercased
        form would match the wrong text.
        """
        return tuple(
            self.spellings.get(alias, alias) for alias in sorted(self.mapping)
        )

    def __len__(self) -> int:
        """Return the number of alias mappings."""
        return len(self.mapping)


def _flatten_chains(mapping: dict[str, str], *, max_depth: int = 10) -> dict[str, str]:
    """Resolve alias-to-alias chains so every key maps to a terminal target.

    ``{"k8s": "kube", "kube": "kubernetes"}`` becomes
    ``{"k8s": "kubernetes", "kube": "kubernetes"}``.

    Raises:
        ValueError: If a cycle is detected.
    """
    flattened: dict[str, str] = {}
    # Follow each alias until it reaches a terminal target; reject cycles.
    for alias, target in mapping.items():
        seen = {alias}
        current = target
        for _ in range(max_depth):
            if current not in mapping:
                break
            if current in seen:
                raise ValueError(f"alias cycle involving {alias!r} -> {current!r}")
            seen.add(current)
            current = mapping[current]
        else:
            raise ValueError(f"alias chain from {alias!r} exceeds depth {max_depth}")
        flattened[alias] = current
    return flattened


def load_alias_map(path: Path = ALIASES_PATH) -> AliasMap:
    """Load the alias map from YAML.

    The file maps a canonical target to its list of aliases, which is the
    convenient way to *write* it; this inverts that into alias -> target, which
    is the useful way to *query* it.

    Raises:
        FileNotFoundError: If ``path`` is missing.
        ValueError: If an alias is claimed by two different targets, or a chain
            contains a cycle. Both are editing mistakes that would otherwise
            cause silent, order-dependent misresolution.
    """
    if not path.exists():
        raise FileNotFoundError(f"alias map not found at {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    mapping: dict[str, str] = {}
    owners: dict[str, str] = {}
    display: dict[str, list[str]] = {}
    spellings: dict[str, str] = {}

    # "skills" entries are matched and may be generated; "matching_only" entries
    # are matched but never written into a document.
    sections: list[tuple[dict, bool]] = [
        (raw.get("skills") or {}, True),
        (raw.get("matching_only") or {}, False),
    ]
    for section, generatable in sections:
      for target, aliases in section.items():
          target_key = canonical_form(str(target))
          for alias in aliases or ():
              alias_text = str(alias).strip()
              alias_key = canonical_form(alias_text)
              if not alias_key or alias_key == target_key:
                  continue
              if alias_key in owners and owners[alias_key] != target_key:
                  raise ValueError(
                      f"alias {alias!r} is mapped to both {owners[alias_key]!r} "
                      f"and {target_key!r}"
                  )
              owners[alias_key] = target_key
              mapping[alias_key] = target_key
              spellings.setdefault(alias_key, alias_text)
              if generatable:
                  display.setdefault(target_key, []).append(alias_text)

    return AliasMap(
        mapping=_flatten_chains(mapping),
        display={target: tuple(forms) for target, forms in display.items()},
        spellings=spellings,
    )
