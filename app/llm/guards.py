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


def assert_no_local_only(examples: Iterable[object]) -> None:
    """Raise if any example is marked ``local_only``.

    Args:
        examples: Objects with a ``provenance.local_only`` attribute, normally
            :class:`~data.gen.instruct_schema.InstructExample`.

    Raises:
        LocalOnlyViolation: Naming the offending ids, so the caller can split
            the corpus deliberately instead of discovering the problem later.
    """
    offenders = [
        getattr(example, "id", repr(example))
        for example in examples
        if getattr(getattr(example, "provenance", None), "local_only", False)
    ]
    if offenders:
        raise LocalOnlyViolation(
            f"{len(offenders)} example(s) are marked local_only and must not be "
            f"sent to a hosted model: {offenders[:5]}"
            + (" ..." if len(offenders) > 5 else "")
            + ". Evaluate these with the local model only, and report them as a "
            "separate column."
        )


def partition_sendable(examples: Iterable[object]) -> tuple[list, list]:
    """Split examples into ``(sendable, local_only)``.

    For a caller that legitimately evaluates both, with the local-only part
    scored by a local model and reported as its own column. Splitting is
    explicit here, where it is visible, rather than hidden inside a send.
    """
    sendable, local = [], []
    for example in examples:
        if getattr(getattr(example, "provenance", None), "local_only", False):
            local.append(example)
        else:
            sendable.append(example)
    return sendable, local
