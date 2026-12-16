"""Logging configured so that raw resume text cannot reach a log sink.

Requirement 8 of the specification says raw resume text is never logged. A
convention ("remember not to log text") is not enforcement, so this module
installs a filter that redacts it structurally:

* any ``extra=`` field whose name looks like document content is replaced with a
  fingerprint before formatting;
* any remaining long string is truncated, so an accidental f-string with a whole
  resume in it still cannot leak more than a snippet.

Fingerprints are stable, so two log lines about the same document can still be
correlated without the text being recoverable.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from typing import Any, Final

#: Field names treated as document content and always redacted.
SENSITIVE_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "text",
        "raw_text",
        "resume_text",
        "jd_text",
        "cv",
        "cv_text",
        "content",
        "document",
        "body",
        "snippet",
        "prompt",
        "completion",
        "api_key",
        "authorization",
        "token",
    }
)

#: Longest string allowed through the filter untouched.
MAX_FIELD_CHARS: Final[int] = 120


def text_fingerprint(text: str) -> str:
    """Return a short, stable, non-reversible identifier for ``text``.

    Includes the length because length alone is often the useful diagnostic
    ("did we extract 20 characters or 20,000?").

    >>> text_fingerprint("hello")
    'sha256:2cf24dba5fb0:len=5'
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"sha256:{digest}:len={len(text)}"


def _redact(value: Any) -> Any:
    """Replace a sensitive value with a fingerprint, preserving non-strings."""
    if isinstance(value, str):
        return text_fingerprint(value)
    return f"<redacted:{type(value).__name__}>"


class PIIRedactingFilter(logging.Filter):
    """Redact sensitive ``extra`` fields and truncate over-long messages.

    Returns True always - this filter rewrites records rather than dropping
    them, so a careless log call produces a redacted line instead of silence.
    """

    def __init__(self, max_field_chars: int = MAX_FIELD_CHARS) -> None:
        """Set the maximum length of a logged field."""
        super().__init__()
        self.max_field_chars = max_field_chars

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact sensitive fields and truncate oversized log messages."""
        for key, value in list(record.__dict__.items()):
            if key.lower() in SENSITIVE_FIELDS:
                record.__dict__[key] = _redact(value)

        # Collapse the message itself. record.getMessage() applies args, so this
        # catches both "%s" % text and pre-formatted f-strings.
        message = record.getMessage()
        if len(message) > self.max_field_chars:
            record.msg = f"{message[: self.max_field_chars]}...<truncated {len(message)} chars>"
            record.args = ()
        return True


_FILTER_SENTINEL = "_pii_redacting_filter_installed"


def configure_logging(level: str = "INFO", *, stream: Any | None = None) -> None:
    """Install the redacting filter on the root logger.

    Idempotent: calling this twice does not stack handlers or filters, so it is
    safe to call from both the API lifespan and individual scripts.
    """
    root = logging.getLogger()
    root.setLevel(level.upper())

    if not getattr(root, _FILTER_SENTINEL, False):
        handler = logging.StreamHandler(stream or sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s")
        )
        pii_filter = PIIRedactingFilter()
        # On the handler so it also covers records from third-party loggers, and
        # on the root logger so extra= fields are redacted before any handler.
        handler.addFilter(pii_filter)
        root.addFilter(pii_filter)
        root.addHandler(handler)
        setattr(root, _FILTER_SENTINEL, True)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger. Use ``extra={"doc_id": ...}``, never raw text."""
    return logging.getLogger(name)
