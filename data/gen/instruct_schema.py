"""The on-disk format of one instruction-tuning example.

Every example carries full provenance. This is not bookkeeping for its own sake:
the project's central honesty claim is that synthetic data is labelled as
synthetic and that only the hand-verified test split backs a reported number.
That claim is only checkable if each record says where it came from and who
produced its label.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.llm.schema import JobExtraction, ResumeExtraction


class TaskKind(StrEnum):
    """Which extraction task an example trains."""

    RESUME = "resume_extraction"
    JOB = "job_extraction"


class GenerationMethod(StrEnum):
    """How the document text was produced."""

    #: Slot-filled from templates by ``generate_templated.py``. Labels are exact
    #: because the generator knows where it put every skill.
    TEMPLATED = "templated"
    #: Free-written prose from an LLM gateway. Labels are model-proposed and
    #: must be human-corrected before use as ground truth.
    FREEFORM_GATEWAY = "freeform_gateway"
    #: Real text from the Djinni corpus. Labels are hand-written by the author.
    DJINNI_REAL = "djinni_real"


class LabelSource(StrEnum):
    """Who or what produced the gold label, in ascending order of trust."""

    #: No label yet. Used for real CVs, which are deliberately NOT pre-filled:
    #: a pre-filled label anchors the human labeller toward whichever system
    #: produced it, and these CVs exist to measure systems independently.
    UNLABELED = "unlabeled"
    BY_CONSTRUCTION = "by_construction"
    MODEL_PREFILLED = "model_prefilled"
    HUMAN_VERIFIED = "human_verified"


class SplitName(StrEnum):
    """Dataset partition."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    UNASSIGNED = "unassigned"


class GeneratorInfo(BaseModel):
    """Which model produced an example, recorded for reproducibility.

    ``model`` is the string the gateway actually returned, not a value from
    configuration - gateways silently alias and upgrade model names, and the
    dataset must record what really answered.
    """

    model_config = ConfigDict(extra="forbid")

    gateway: str = Field(description='e.g. "aicredits".')
    model: str = Field(description="Model ID as reported by the API response.")
    requested_model: str = Field(description="Model ID we asked for.")
    generated_date: str = Field(description="UTC date, YYYY-MM-DD.")
    temperature: float | None = None


class Provenance(BaseModel):
    """Where an example and its label came from."""

    model_config = ConfigDict(extra="forbid")

    synthetic: bool
    method: GenerationMethod
    label_source: LabelSource
    human_verified: bool = False
    generator: GeneratorInfo | None = None
    template_id: str | None = None
    #: Free-text note, e.g. a licence attribution for real data.
    note: str | None = None
    #: True when this example's text must never leave the machine. Set on
    #: corpora measured to contain real personal information. The evaluation
    #: path that calls a hosted model (row (e)) must refuse these, which
    #: ``app.llm.guards.assert_no_local_only`` enforces - a note in a document
    #: would not have stopped it.
    local_only: bool = False
    #: Set by a person who has READ this document and judged it free of
    #: identifying content. Only then may a local_only document be sent to a
    #: hosted model. No automated step sets this: surrogate substitution
    #: removed 88% of detectable identifiers on a 20-document sample and still
    #: left at least one residual in every document, so a machine pass is not
    #: evidence that a document is safe to send.
    human_cleared: bool = False


class ExampleTags(BaseModel):
    """Stratification and error-analysis handles."""

    model_config = ConfigDict(extra="forbid")

    #: "templated_train" vs "templated_heldout" vs "freeform" - the axis that
    #: exposes template memorisation when reported as separate columns.
    subset: str
    seniority: str | None = None
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    #: Skills present whose surface form never appears in the training pool.
    unseen_skill_count: int = 0
    #: Set on paired test documents: the fact-set both renderings express.
    #: Examples sharing one blueprint_id must stay in the same split, and the
    #: paired bootstrap groups per-document scores by it.
    blueprint_id: str | None = None


class InstructExample(BaseModel):
    """One (instruction, input, output) triple plus provenance."""

    model_config = ConfigDict(extra="forbid")

    id: str
    task: TaskKind
    instruction: str
    #: The document text. Already normalised, so the output's evidence-span
    #: offsets index directly into this string.
    input: str
    output: Annotated[
        dict[str, Any],
        Field(description="A ResumeExtraction or JobExtraction, as a plain dict."),
    ]
    provenance: Provenance
    tags: ExampleTags
    split: SplitName = SplitName.UNASSIGNED

    def content_hash(self) -> str:
        """SHA-256 over task and input text.

        The leakage test compares these across splits. Deliberately excludes
        the label and all metadata: the same document appearing in train and
        test is leakage even if its annotations were edited.
        """
        payload = f"{self.task.value}\x00{self.input}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def parsed_output(self) -> ResumeExtraction | JobExtraction:
        """Validate and return the label.

        Raises:
            pydantic.ValidationError: If the stored label violates the schema.
        """
        if self.task is TaskKind.RESUME:
            return ResumeExtraction.model_validate(self.output)
        return JobExtraction.model_validate(self.output)

    def spans_are_consistent(self) -> bool:
        """True when every evidence span's offsets match its quoted text.

        Templated examples must always pass this; gateway examples that fail are
        rejected at generation time rather than silently carried into training.
        """
        extraction = self.parsed_output()
        return all(
            skill.evidence_span.is_consistent_with(self.input) for skill in extraction.skills
        )


def write_jsonl(examples: list[InstructExample], path: Any) -> int:
    """Write examples as JSON Lines, one per line. Returns the count written."""
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for example in examples:
            handle.write(example.model_dump_json(exclude_none=False))
            handle.write("\n")
    return len(examples)


def read_jsonl(path: Any) -> list[InstructExample]:
    """Read examples from a JSON Lines file, skipping blank lines."""
    from pathlib import Path

    source = Path(path)
    examples: list[InstructExample] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                examples.append(InstructExample.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"{source.name}:{line_number} is not a valid example: {exc}") from exc
    return examples


def dump_output(extraction: ResumeExtraction | JobExtraction) -> dict[str, Any]:
    """Serialise an extraction to the plain dict stored in ``output``."""
    return json.loads(extraction.model_dump_json(exclude_none=False))
