"""Privacy Detection and Masking module for ContextBridge (M6).

Detects and optionally redacts sensitive data patterns from pasted text before
processing. All detection is offline regex-based — no network calls.

Categories detected
-------------------
- api_key    : Generic API keys (sk-, pk-, Bearer tokens, long hex/base64 blobs)
- jwt        : JSON Web Tokens (three base64url segments joined by dots)
- email      : Standard email addresses
- phone      : Phone numbers (E.164, US formats, common international formats)
- ip_address : IPv4 addresses (excludes obvious localhost/link-local)
- password   : Password assignment patterns (password=..., secret=...)
- ssn        : US Social Security Numbers (ddd-dd-dddd)
- credit_card: 13–16 digit card numbers (Luhn check not applied; regex only)

Design principles (per project brief):
- Anti-hallucination: masking replaces the literal matched span verbatim.
  No surrounding context is altered.
- Offline-first: no external services.
- Opt-in redaction: callers choose whether to get the masked text or just warnings.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# Generic API key patterns:
#   - OpenAI / Anthropic style  : sk-[a-zA-Z0-9]{20,}
#   - Stripe / Publishable       : pk_live_ or pk_test_
#   - GitHub personal access     : ghp_, gho_, ghs_, ghu_
#   - Generic long secrets (40+ hex chars or 60+ base64 chars)
API_KEY_PATTERN = re.compile(
    r"\b("
    r"sk-[a-zA-Z0-9_\-]{20,}|"          # OpenAI / Anthropic
    r"pk_(live|test)_[a-zA-Z0-9]{20,}|" # Stripe publishable
    r"gh[pouhs]_[a-zA-Z0-9]{36,}|"      # GitHub PAT
    r"[a-f0-9]{40,}|"                    # Long hex secrets (SHA-1/SHA-256 length)
    r"Bearer\s+[a-zA-Z0-9\-._~+/]{30,}" # Bearer tokens
    r")"
)

# JSON Web Token: three base64url segments  (header.payload.signature)
JWT_PATTERN = re.compile(
    r"eyJ[a-zA-Z0-9_\-]+\.[a-zA-Z0-9_\-]+\.[a-zA-Z0-9_\-]+"
)

# Email addresses
EMAIL_PATTERN = re.compile(
    r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b"
)

# Phone numbers: E.164 (+12345678901), US (555-867-5309), common international
PHONE_PATTERN = re.compile(
    r"(?<!\w)("
    r"\+?1[\s\-.]?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}|"   # US/Canada
    r"\+\d{1,3}[\s\-]?\d{4,14}(?:[\s\-]\d{1,9})*|"           # International E.164
    r"\b\d{3}[\s\-\.]\d{3}[\s\-\.]\d{4}\b"                    # Generic NXX-NXX-XXXX
    r")(?!\w)"
)

# IPv4 addresses — skip 127.x, 192.168.x, 10.x (private RFC1918 less sensitive)
IP_PATTERN = re.compile(
    r"\b(?!(?:127|192\.168|10|172\.(?:1[6-9]|2\d|3[01]))\.)(?:\d{1,3}\.){3}\d{1,3}\b"
)

# Password / secret assignment  (password=secret, SECRET_KEY = "abc123")
PASSWORD_PATTERN = re.compile(
    r"(?i)\b(?:password|passwd|secret(?:_key)?|api_secret|token|auth_token|access_token)"
    r"\s*[=:]\s*[\"']?([a-zA-Z0-9!@#$%^&*()\-_=+\[\]{};:,.<>?/\\|`~]{6,})[\"']?"
)

# US Social Security Number
SSN_PATTERN = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")

# Credit card numbers: 13–16 digits, optionally separated by spaces or dashes
CREDIT_CARD_PATTERN = re.compile(
    r"\b(?:\d[ \-]?){13,16}\b"
)

# Map category name → (compiled pattern, mask placeholder, group_index)
# group_index=None means use full match; an int means use that capture group
_PATTERN_REGISTRY: List[Tuple[str, re.Pattern, str, Optional[int]]] = [
    ("jwt",         JWT_PATTERN,         "[JWT_REDACTED]",         None),
    ("api_key",     API_KEY_PATTERN,     "[API_KEY_REDACTED]",     None),
    ("password",    PASSWORD_PATTERN,    "[SECRET_REDACTED]",      1),
    ("ssn",         SSN_PATTERN,         "[SSN_REDACTED]",         None),
    ("credit_card", CREDIT_CARD_PATTERN, "[CARD_REDACTED]",        None),
    ("email",       EMAIL_PATTERN,       "[EMAIL_REDACTED]",       None),
    ("phone",       PHONE_PATTERN,       "[PHONE_REDACTED]",       None),
    ("ip_address",  IP_PATTERN,          "[IP_REDACTED]",          None),
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class PrivacyMatch:
    """A single detected sensitive data item."""

    category: str          # e.g. "api_key", "email"
    matched_text: str      # exact text found in source
    start: int             # character offset in original text
    end: int               # character offset in original text
    placeholder: str       # replacement placeholder used when redacting


@dataclass
class PrivacyReport:
    """Result of a privacy scan."""

    original_text: str
    redacted_text: str             # text with placeholders substituted
    matches: List[PrivacyMatch] = field(default_factory=list)
    warning_message: str = ""

    @property
    def has_sensitive_data(self) -> bool:
        return bool(self.matches)

    def to_dict(self) -> dict:
        return {
            "has_sensitive_data": self.has_sensitive_data,
            "warning_message": self.warning_message,
            "match_count": len(self.matches),
            "categories_found": list({m.category for m in self.matches}),
            "matches": [
                {
                    "category": m.category,
                    "matched_text": m.matched_text,
                    "placeholder": m.placeholder,
                    "start": m.start,
                    "end": m.end,
                }
                for m in self.matches
            ],
            "redacted_text": self.redacted_text,
        }


# ---------------------------------------------------------------------------
# Core scan function
# ---------------------------------------------------------------------------

def scan_for_sensitive_data(text: str) -> PrivacyReport:
    """Detect sensitive data in text.

    Runs all patterns in priority order (JWT first to avoid its content being
    partially matched by API_KEY or hex patterns). Returns a PrivacyReport
    containing all matches and a pre-built redacted version of the text.

    The redacted_text replaces each matched span with its category placeholder.
    Overlapping matches are resolved by processing from right to left so
    character offsets remain valid.

    Args:
        text: Raw text to scan.

    Returns:
        PrivacyReport with matches list and redacted_text.
    """
    if not text:
        return PrivacyReport(original_text=text, redacted_text=text)

    all_matches: List[PrivacyMatch] = []
    covered_spans: List[Tuple[int, int]] = []  # already-matched intervals

    for category, pattern, placeholder, group_idx in _PATTERN_REGISTRY:
        for m in pattern.finditer(text):
            span_start, span_end = m.start(), m.end()

            # Skip if this span is already covered by a higher-priority match
            if any(s <= span_start and span_end <= e for s, e in covered_spans):
                continue

            # For PASSWORD_PATTERN the sensitive part is group 1 (the value),
            # not the full match (which includes the key name)
            if group_idx is not None and m.group(group_idx):
                matched_text = m.group(group_idx)
                # Adjust span to the captured group
                span_start = m.start(group_idx)
                span_end = m.end(group_idx)
            else:
                matched_text = m.group(0)

            all_matches.append(
                PrivacyMatch(
                    category=category,
                    matched_text=matched_text,
                    start=span_start,
                    end=span_end,
                    placeholder=placeholder,
                )
            )
            covered_spans.append((span_start, span_end))

    # Sort matches by position (right-to-left) so replacements don't shift offsets
    all_matches.sort(key=lambda x: x.start, reverse=True)

    # Build redacted text
    redacted = text
    for match in all_matches:
        redacted = redacted[: match.start] + match.placeholder + redacted[match.end :]

    # Re-sort chronologically for human-readable output
    all_matches.sort(key=lambda x: x.start)

    # Build warning message
    categories = sorted({m.category for m in all_matches})
    warning_msg = ""
    if categories:
        cat_str = ", ".join(c.replace("_", " ") for c in categories)
        warning_msg = (
            f"⚠️ Sensitive data detected ({len(all_matches)} item{'s' if len(all_matches) != 1 else ''}): "
            f"{cat_str}. "
            f"Enable 'Redact before processing' to remove before sending."
        )

    return PrivacyReport(
        original_text=text,
        redacted_text=redacted,
        matches=all_matches,
        warning_message=warning_msg,
    )


def redact_text(text: str) -> str:
    """Convenience function: scan and return the redacted version immediately."""
    return scan_for_sensitive_data(text).redacted_text
