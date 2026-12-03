"""Light PII scrubbing applied to anything sent to the cloud LLM."""
from __future__ import annotations

import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# Sri Lankan style and international phone numbers (7+ digits, optional separators)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s\-]{6,}\d)(?!\w)")
_NIC = re.compile(r"\b\d{9}[vVxX]\b|\b\d{12}\b")  # Sri Lankan national ID formats


def scrub(text: str) -> str:
    text = _EMAIL.sub("[email]", text)
    text = _NIC.sub("[id]", text)
    text = _PHONE.sub("[phone]", text)
    return text
