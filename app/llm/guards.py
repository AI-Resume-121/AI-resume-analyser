"""Guards on what may be sent to a hosted model.

Some corpora are measured to contain real personal information and are marked
``provenance.local_only``. The evaluation path that calls a hosted model -
row (e), the teacher scored prompt-only on the test split - would otherwise
send that text to a third party, and a warning in a document would not have
stopped it.

So the check lives in code, on the boundary, and raises rather than filtering:
silently dropping the local-only examples would change the denominator of a
reported metric without saying so.
"""

from __future__ import annotations

from collections.abc import Iterable


class LocalOnlyViolation(RuntimeError):
    """Raised when local-only text would be sent to a hosted model."""


def is_sendable(example: object) -> bool:
    """True when this example may be sent to a hosted model.

    Sendable means either not local-only, or local-only **and** cleared by a
    person who read it. Surrogate substitution is not sufficient on its own: on
    a 20-document sample it removed 88% of detectable identifiers and still
    left at least one residual in every document.
    """
    provenance = getattr(example, "provenance", None)
    # A local-only row is sendable only after a human has cleared it.
    if not getattr(provenance, "local_only", False):
        return True
    return bool(getattr(provenance, "human_cleared", False))


def assert_no_local_only(examples: Iterable[object]) -> None:
    """Raise if any example may not be sent to a hosted model.

    Args:
        examples: Objects with a ``provenance`` carrying ``local_only`` and
            ``human_cleared``, normally
            :class:`~data.gen.instruct_schema.InstructExample`.

    Raises:
        LocalOnlyViolation: Naming the offending ids, so the caller can split
            the corpus deliberately instead of discovering the problem later.
    """
    offenders = [
        getattr(example, "id", repr(example))
        for example in examples
        if not is_sendable(example)
    ]
    if offenders:
        raise LocalOnlyViolation(
            f"{len(offenders)} example(s) are local_only and not human_cleared, "
            f"so they must not be sent to a hosted model: {offenders[:5]}"
            + (" ..." if len(offenders) > 5 else "")
            + ". Either evaluate them with the local model and report them as a "
            "separate column, or have a person read each document and set "
            "provenance.human_cleared."
        )


def partition_sendable(examples: Iterable[object]) -> tuple[list, list]:
    """Split examples into ``(sendable, local_only)``.

    For a caller that legitimately evaluates both, with the local-only part
    scored by a local model and reported as its own column. Splitting is
    explicit here, where it is visible, rather than hidden inside a send.
    """
    sendable, local = [], []
    for example in examples:
        (sendable if is_sendable(example) else local).append(example)
    return sendable, local
