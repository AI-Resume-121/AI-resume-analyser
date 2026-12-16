"""Every committed generated document must carry only unreachable placeholders.

Generated data is committed to a public repository. A plausible-looking phone
number belongs to somebody, so "it looks invented" is not a standard. These
tests hold both generators to reserved ranges only, and scan the committed
corpora so a violation fails the build rather than reaching the repository.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import PROJECT_ROOT
from data.gen.generate_templated import generate
from data.gen.instruct_schema import read_jsonl
from data.gen.placeholders import (
    describe_violations,
    email_violations,
    phone_violations,
    violations,
)

RAW_DIR = PROJECT_ROOT / "data" / "instruct" / "raw"


# --- The rules themselves --------------------------------------------------


@pytest.mark.parametrize(
    "address",
    ["a@example.com", "x.y@example.org", "p@example.net",
     "q@anything.invalid", "r@foo.test", "s@bar.example"],
)
def test_reserved_email_domains_are_accepted(address: str) -> None:
    """Verify reserved email domains are accepted."""
    assert email_violations(f"Contact: {address}") == []


@pytest.mark.parametrize(
    "address",
    ["a@gmail.com", "b@outlook.com", "c@company.co.in", "d@example.company.com"],
)
def test_registrable_email_domains_are_rejected(address: str) -> None:
    """Verify registrable email domains are rejected."""
    assert email_violations(f"Contact: {address}") == [address]


@pytest.mark.parametrize("number", ["555-0142", "555 0199", "(212) 555-0142"])
def test_nanp_fiction_numbers_are_accepted(number: str) -> None:
    # 555-0100..555-0199 is the reserved *exchange and line* range, so the 555
    # must sit in the exchange slot: (212) 555-0142, not (555) 014-2000.
    """Verify nanp fiction numbers are accepted."""
    assert phone_violations(f"Phone: {number}") == []


@pytest.mark.parametrize("number", ["+91 01234 56789", "+1 0555 12345"])
def test_trunk_prefixed_numbers_are_accepted(number: str) -> None:
    # A leading 0 after a country code is a trunk prefix, never a subscriber
    # digit, so the number cannot be dialled.
    """Verify trunk prefixed numbers are accepted."""
    assert phone_violations(f"Phone: {number}") == []


@pytest.mark.parametrize(
    "number",
    ["+91 98765 43210", "9876543210", "(044) 2345 6789", "555-105-0928", "123 456 7890"],
)
def test_dialable_numbers_are_rejected(number: str) -> None:
    """Verify dialable numbers are rejected."""
    assert phone_violations(f"Phone: {number}") == [number]


def test_nanp_three_three_four_numbers_are_detected() -> None:
    """Regression: 555-105-0928 was reported clean.

    The placeholder check reuses the PII scrubber's detector, which did not
    match NANP 3-3-4 numbers at all - a gap in the scrubber, not only here.
    """
    assert phone_violations("call 555-105-0928") == ["555-105-0928"]


def test_a_document_with_no_contact_details_is_clean() -> None:
    """Verify a document with no contact details is clean."""
    assert violations("SKILLS\nPython, Docker\n\nEDUCATION\nB.Tech, 2024") == {}


def test_dates_and_metrics_are_not_mistaken_for_numbers() -> None:
    """Verify dates and metrics are not mistaken for numbers."""
    text = "Backend Developer (2022 - 2024). Raised coverage to 95% across 1,200 users."
    assert violations(text) == {}


def test_describe_violations_is_readable() -> None:
    """Verify describe violations is readable."""
    found = violations("a@gmail.com and +91 98765 43210")
    assert "email" in describe_violations(found)
    assert "phone" in describe_violations(found)


# --- The generators --------------------------------------------------------


def test_templated_generator_emits_only_placeholders() -> None:
    """Verify templated generator emits only placeholders."""
    for example in generate(60, seed=99):
        found = violations(example.input)
        assert not found, f"{example.id}: {describe_violations(found)}"


@pytest.mark.parametrize(
    "path", sorted(RAW_DIR.glob("*.jsonl")) if RAW_DIR.exists() else []
)
def test_committed_generated_corpora_are_clean(path: Path) -> None:
    """Scans every committed *.jsonl of generated documents.

    Parameterised per file so a failure names the corpus, and so new corpora
    are covered automatically as they are added rather than needing a new test.
    """
    offenders: list[str] = []
    for example in read_jsonl(path):
        found = violations(example.input)
        if found:
            offenders.append(f"{example.id}: {describe_violations(found)}")
    assert not offenders, f"{path.name} contains reachable contact details:\n" + "\n".join(
        offenders[:10]
    )


@pytest.mark.parametrize(
    "address",
    ["hiring@nimbusforge.example.com", "a@mail.example.org", "x@sub.domain.invalid"],
)
def test_subdomains_of_reserved_domains_are_accepted(address: str) -> None:
    """Regression: these were rejected, discarding four good generations.

    Nobody but the IANA controls example.com, so no third party can create a
    host under it - a subdomain is as unregistrable as the domain itself.
    """
    assert email_violations(f"Contact: {address}") == []


@pytest.mark.parametrize(
    "address", ["a@notexample.com", "b@example.com.attacker.net", "c@myexample.com"],
)
def test_lookalike_domains_are_still_rejected(address: str) -> None:
    """Verify lookalike domains are still rejected."""
    assert email_violations(f"Contact: {address}") == [address]


# --- local-only send guard --------------------------------------------------


def test_local_only_examples_are_refused_by_the_guard() -> None:
    """A note in a document would not have stopped a send; this does."""
    from app.llm.guards import LocalOnlyViolation, assert_no_local_only
    from data.gen.generate_templated import generate

    example = generate(1, seed=3)[0]
    example.provenance.local_only = True
    with pytest.raises(LocalOnlyViolation, match="local_only"):
        assert_no_local_only([example])


def test_ordinary_examples_pass_the_guard() -> None:
    """Verify ordinary examples pass the guard."""
    from app.llm.guards import assert_no_local_only
    from data.gen.generate_templated import generate

    assert_no_local_only(generate(3, seed=3))


def test_guard_raises_rather_than_filtering() -> None:
    """Silently dropping local-only examples would change a metric's
    denominator without saying so."""
    from app.llm.guards import LocalOnlyViolation, assert_no_local_only
    from data.gen.generate_templated import generate

    examples = generate(3, seed=4)
    examples[1].provenance.local_only = True
    with pytest.raises(LocalOnlyViolation):
        assert_no_local_only(examples)


def test_partition_separates_sendable_from_local_only() -> None:
    """Verify partition separates sendable from local only."""
    from app.llm.guards import partition_sendable
    from data.gen.generate_templated import generate

    examples = generate(4, seed=5)
    examples[0].provenance.local_only = True
    examples[2].provenance.local_only = True
    sendable, local = partition_sendable(examples)
    assert len(sendable) == 2 and len(local) == 2


def test_frozen_test_split_is_sendable() -> None:
    """Row (e) evaluates the frozen split on a hosted model, so it must pass."""
    from app.core.config import PROJECT_ROOT
    from app.llm.guards import assert_no_local_only
    from data.gen.instruct_schema import read_jsonl

    path = PROJECT_ROOT / "data" / "instruct" / "splits" / "test.jsonl"
    if not path.exists():
        pytest.skip("splits not frozen")
    assert_no_local_only(read_jsonl(path))
