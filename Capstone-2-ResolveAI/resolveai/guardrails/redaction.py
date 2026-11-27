"""Customer-data redaction for an Indian e-commerce support desk.

What a shopper pastes into a support chat is different from banking data: UPI IDs, card numbers
with OTPs or CVVs, delivery addresses, phone numbers and e-mails. Order IDs and product names are
NOT personal data - the agents need them, so they are never redacted.

Each value is replaced by a numbered placeholder (``<UPI_ID_1>``, ``<PHONE_1>``...). The same value
gets the same placeholder within one message, so the LLM can still tell "the card I paid with"
from "a different card" without ever seeing the number.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field


def luhn_valid(digits: str) -> bool:
    """Card numbers carry a Luhn check digit; random 16-digit numbers (tracking IDs) usually do not."""
    nums = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(nums) <= 19:
        return False
    total = 0
    for pos, n in enumerate(nums[::-1]):
        if pos % 2:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


@dataclass(frozen=True)
class Recognizer:
    entity: str
    pattern: re.Pattern
    group: int = 0  # which capture group is the sensitive value (0 = whole match)
    validate: object = None  # optional callable(value) -> bool


# Order matters: the first recognizer that claims a span wins.
RECOGNIZERS: list[Recognizer] = [
    # One-time passwords and CVVs are only recognisable by the word in front of them.
    Recognizer("OTP", re.compile(r"\b(?:otp|one[\s-]time\s+password|pin)\b\D{0,12}?(\d{4,8})\b", re.I), group=1),
    Recognizer("CVV", re.compile(r"\b(?:cvv|cvc|security\s+code)\b\D{0,12}?(\d{3,4})\b", re.I), group=1),
    Recognizer("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
    # UPI virtual payment address: handle@psp with NO dot after the @ (that is what separates it from an e-mail).
    Recognizer("UPI_ID", re.compile(r"\b[A-Za-z0-9][A-Za-z0-9._-]{1,63}@[A-Za-z][A-Za-z0-9]{1,31}\b(?![.@\w])")),
    Recognizer("CARD", re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])"), validate=luhn_valid),
    # Street address: a house/flat marker followed (within one line) by a 6-digit PIN code.
    Recognizer(
        "ADDRESS",
        re.compile(
            r"\b(?:flat|house|h\.?\s?no\.?|door|plot|apt\.?|apartment|block|floor)\b[^\n]{0,100}?\b[1-9]\d{2}\s?\d{3}\b", re.I
        ),
    ),
    Recognizer("PHONE", re.compile(r"(?<![\w-])(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?![\w-])")),
]


@dataclass
class Redaction:
    text: str
    found: dict[str, int] = field(default_factory=dict)  # entity -> number of distinct values

    @property
    def has_pii(self) -> bool:
        return bool(self.found)


def redact(text: str) -> Redaction:
    """Replace every recognised value with a numbered placeholder. Deterministic, no model call."""
    spans: list[tuple[int, int, str, str]] = []  # start, end, entity, value

    def overlaps(start: int, end: int) -> bool:
        return any(start < e and s < end for s, e, _, _ in spans)

    for rec in RECOGNIZERS:
        for m in rec.pattern.finditer(text):
            start, end = m.span(rec.group)
            value = m.group(rec.group)
            if rec.validate and not rec.validate(value):
                continue
            if not overlaps(start, end):
                spans.append((start, end, rec.entity, value))

    numbering: dict[tuple[str, str], str] = {}
    per_entity: Counter = Counter()
    out, cursor = [], 0
    for start, end, entity, value in sorted(spans):
        norm = re.sub(r"\W", "", value).lower()
        key = (entity, norm[-10:] if entity == "PHONE" else norm)  # +91 98290 33445 == 9829033445
        if key not in numbering:
            per_entity[entity] += 1
            numbering[key] = f"<{entity}_{per_entity[entity]}>"
        out.append(text[cursor:start] + numbering[key])
        cursor = end
    out.append(text[cursor:])
    return Redaction("".join(out), dict(per_entity))
