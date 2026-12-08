"""Answer parsing. The course's official parser was not supplied, so we use two and require them to agree.

strict  : the last non-empty line is exactly `FINAL: <integer>`.
lenient : the last `FINAL: <digits>` anywhere in the text (commas dropped).
Submissions use strict, falling back to lenient. Evaluation reports how often the two disagree;
the target is 0, so our outputs parse the same way under any reasonable official parser.
"""
from __future__ import annotations

import re

_STRICT = re.compile(r"^\s*FINAL:\s*(-?\d+)\s*$")
_LENIENT = re.compile(r"FINAL:\s*(-?[\d,]*\d)")


def parse_strict(text: str) -> int | None:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return None
    m = _STRICT.match(lines[-1])
    return int(m.group(1)) if m else None


def parse_lenient(text: str) -> int | None:
    found = _LENIENT.findall(text)
    if not found:
        return None
    try:
        return int(found[-1].replace(",", ""))
    except ValueError:
        return None


def parse_answer(text: str) -> int | None:
    value = parse_strict(text)
    return value if value is not None else parse_lenient(text)
