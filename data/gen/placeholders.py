"""Rules for contact details in generated documents, and their enforcement.

Generated documents are committed to a public repository, so every email
address and phone number in them must be verifiably incapable of reaching a
real person. "It looks made up" is not good enough: a plausible-looking mobile
number belongs to somebody.

Only reserved ranges are accepted:

* **Email** - domains reserved by RFC 2606 / RFC 6761: ``example.com``,
  ``example.org``, ``example.net``, and any ``.invalid``, ``.example`` or
  ``.test`` domain. These can never be registered.
* **Phone** - either ``555-01xx`` (reserved for fiction in the North American
  Numbering Plan) or ``+91 0...`` (after a country code a leading 0 is a trunk
  prefix, never part of a subscriber number, so the number is undialable by
  construction).

A document with no contact details at all is also fine.

These rules are enforced in two places, because a prompt is a request and not
a guarantee: the renderer is told the rules, and any rendering that breaks them
is rejected. ``tests/test_placeholders.py`` then re-checks every committed
generated document, so a violation fails the build rather than reaching a
public repository.
"""

from __future__ import annotations

import re
from typing import Final

from app.parsing.pii_scrubber import _EMAIL_RE, _PHONE_RE

#: Domains that can never be registered (RFC 2606, RFC 6761).
#:
#: Subdomains count: "hiring@nimbusforge.example.com" is as unregistrable as
#: "a@example.com", because nobody but the IANA controls example.com and so
#: nobody can create that host. An earlier version anchored example.com to the
#: whole domain and rejected these, which threw away four otherwise good
#: generations - the renderer was right and the rule was wrong.
_RESERVED_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"@(?:[\w.-]+\.)?(?:example\.(?:com|org|net)|[\w.-]*\.(?:invalid|example|test))$",
    re.IGNORECASE,
)

#: NANP fiction range 555-0100..555-0199, with any separators or area code.
_FICTION_555_RE: Final[re.Pattern[str]] = re.compile(
    r"555[\s.\-]?01\d{2}(?!\d)"
)

#: "+<country> 0..." - a trunk prefix cannot follow a country code.
_UNDIALABLE_TRUNK_RE: Final[re.Pattern[str]] = re.compile(r"^\+\d{1,3}[\s.\-]?0")

#: Wording appended to a renderer's prompt. Phrased as hard constraints
#: because models treat "prefer" as optional.
PROMPT_RULES: Final[str] = (
    "Contact details must be unreachable placeholders:\n"
    "- any email address must end in @example.com\n"
    "- any phone number must be of the form 555-01XX (e.g. 555-0142), or omit "
    "the phone number entirely\n"
    "- the person's name must be invented, and must not be a well-known person"
)


def email_violations(text: str) -> list[str]:
    """Return email addresses that are not at a reserved domain."""
    return [
        match.group()
        for match in _EMAIL_RE.finditer(text)
        if not _RESERVED_EMAIL_RE.search(match.group())
    ]


def phone_violations(text: str) -> list[str]:
    """Return phone numbers that are neither 555-01xx nor undialable.

    Uses the same detector as the PII scrubber, so anything the scrubber would
    treat as a phone number is held to the placeholder rule - the two cannot
    drift apart and leave a gap.
    """
    violations: list[str] = []
    for match in _PHONE_RE.finditer(text):
        number = match.group()
        if _FICTION_555_RE.search(number) or _UNDIALABLE_TRUNK_RE.match(number):
            continue
        violations.append(number)
    return violations


def violations(text: str) -> dict[str, list[str]]:
    """Return all placeholder-rule violations, keyed by kind. Empty when clean."""
    found = {"email": email_violations(text), "phone": phone_violations(text)}
    return {kind: items for kind, items in found.items() if items}


def describe_violations(found: dict[str, list[str]]) -> str:
    """One-line summary for an error message or a retry instruction."""
    return "; ".join(
        f"{kind}: {', '.join(items[:3])}" for kind, items in sorted(found.items())
    )
