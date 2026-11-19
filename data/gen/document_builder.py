"""Builds document text while tracking exact character offsets.

This is what makes templated labels *exact* rather than annotated: the builder
knows where it placed every skill surface form, so an evidence span is recorded
at write time instead of being recovered afterwards by searching. Searching is
ambiguous whenever a skill is mentioned twice, which on a real resume is the
common case, not the edge case.

The builder emits text that is already normalised - no decorative bullets, no
en dashes, no double spaces, at most one blank line between blocks. That matters
because :func:`app.parsing.normalizer.normalize_text` changes string lengths,
which would invalidate every offset. :meth:`Document.assert_normalised` checks
the invariant holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.llm.schema import EvidenceSpan
from app.parsing.normalizer import normalize_text


@dataclass(slots=True)
class PlacedSkill:
    """A skill surface form written at a known offset."""

    surface: str
    canonical_id: str
    start: int
    end: int

    def to_span(self) -> EvidenceSpan:
        """Return the evidence span for this placement."""
        return EvidenceSpan(start=self.start, end=self.end, text=self.surface)


@dataclass(slots=True)
class Document:
    """Accumulated text plus the skills placed in it."""

    lines: list[str] = field(default_factory=list)
    placed: list[PlacedSkill] = field(default_factory=list)
    _length: int = 0

    @property
    def text(self) -> str:
        """The assembled document."""
        return "\n".join(self.lines)

    def add_line(self, line: str) -> int:
        """Append ``line`` and return its absolute start offset."""
        start = self._length
        self.lines.append(line)
        self._length += len(line) + 1  # +1 for the joining newline
        return start

    def add_blank(self) -> None:
        """Append a blank line, collapsing consecutive blanks.

        Two blank lines in a row would become one during normalisation, shifting
        every subsequent offset - so they are prevented here instead.
        """
        if self.lines and self.lines[-1] == "":
            return
        self.add_line("")

    def add_skill_line(
        self,
        surfaces: list[tuple[str, str]],
        *,
        prefix: str = "",
        separator: str = ", ",
        suffix: str = "",
    ) -> None:
        """Append a line listing skills, recording each one's exact span.

        Args:
            surfaces: ``(surface_form, canonical_id)`` pairs, in order.
            prefix: Text before the list, e.g. ``"Languages: "``.
            separator: Text between entries.
            suffix: Text after the list.
        """
        line_start = self._length
        cursor = len(prefix)
        pieces: list[str] = [prefix]

        for index, (surface, canonical_id) in enumerate(surfaces):
            if index:
                pieces.append(separator)
                cursor += len(separator)
            pieces.append(surface)
            self.placed.append(
                PlacedSkill(
                    surface=surface,
                    canonical_id=canonical_id,
                    start=line_start + cursor,
                    end=line_start + cursor + len(surface),
                )
            )
            cursor += len(surface)

        pieces.append(suffix)
        self.add_line("".join(pieces))

    def add_templated_line(
        self, template: str, substitutions: dict[str, str], *, skill_key: str = "skill",
        canonical_id: str | None = None,
    ) -> None:
        """Append ``template.format(**substitutions)``, spanning the skill slot.

        Computes the skill's offset from the rendered prefix rather than by
        searching the result, so a skill name that also occurs elsewhere in the
        sentence cannot be mislocated.

        Args:
            template: A ``str.format`` template containing ``{<skill_key>}``.
            substitutions: Values for every placeholder in ``template``.
            skill_key: Which placeholder holds the skill surface form.
            canonical_id: Taxonomy ID for the placed skill. When None, the skill
                is written but not recorded as a labelled mention.
        """
        placeholder = "{" + skill_key + "}"
        if placeholder not in template:
            raise ValueError(f"template has no {placeholder!r}: {template!r}")

        head, _, tail = template.partition(placeholder)
        rendered_head = head.format(**substitutions)
        surface = substitutions[skill_key]
        rendered_tail = tail.format(**substitutions)

        line_start = self.add_line(rendered_head + surface + rendered_tail)
        if canonical_id is not None:
            start = line_start + len(rendered_head)
            self.placed.append(
                PlacedSkill(
                    surface=surface,
                    canonical_id=canonical_id,
                    start=start,
                    end=start + len(surface),
                )
            )

    def assert_normalised(self) -> None:
        """Raise if the text would change under normalisation.

        A failure means some template introduced characters the normaliser
        rewrites, which silently shifts every recorded offset. Failing loudly
        here is the difference between a correct dataset and a plausible-looking
        broken one.
        """
        text = self.text
        normalised = normalize_text(text)
        if normalised != text:
            raise ValueError(
                "generated text is not already normalised, so recorded offsets "
                f"would be invalid (len {len(text)} -> {len(normalised)})"
            )

    def assert_spans_exact(self) -> None:
        """Raise if any recorded span does not quote the text it points at."""
        text = self.text
        for skill in self.placed:
            actual = text[skill.start : skill.end]
            if actual != skill.surface:
                raise ValueError(
                    f"span [{skill.start}:{skill.end}] holds {actual!r}, "
                    f"expected {skill.surface!r}"
                )
