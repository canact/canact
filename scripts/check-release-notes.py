#!/usr/bin/env python3
"""Fail notes that claim 0.13.1 request parity without the new stops."""

from __future__ import annotations

import re
import sys
from pathlib import Path

FACTS = (
    (
        "a rate limit stops the rest of the suite",
        lambda low: "rate limit" in low and "stops the rest of the suite" in low,
    ),
    (
        "the streaming probe stops after 180 seconds",
        lambda low: "180 seconds" in low and re.search(r"\bstream", low) is not None,
    ),
    (
        "a named local model is one POST /api/show",
        lambda low: "post /api/show" in low and re.search(r"\bnamed\b", low) is not None,
    ),
)


def claims_same_suite_requests(text: str) -> bool:
    """True when notes say a suite host sends the same requests as 0.13.1."""
    low = text.lower()
    needle = "same requests"
    start = 0
    while True:
        at = low.find(needle, start)
        if at < 0:
            return False
        start = at + len(needle)
        after = low[at + len(needle) : at + len(needle) + 48]
        if "0.13.1" not in after:
            continue
        before = low[max(0, at - 32) : at]
        if re.search(r"\b(not|never|no)\b", before):
            continue
        return True


def missing_facts(text: str) -> list[str]:
    low = text.lower()
    return [label for label, holds in FACTS if not holds(low)]


def check(text: str) -> tuple[int, str]:
    missing = missing_facts(text)
    if claims_same_suite_requests(text) and missing:
        joined = "; ".join(missing)
        return (
            1,
            "FAIL: notes claim a suite host sends the same requests as 0.13.1 "
            f"but do not say: {joined}",
        )
    if not missing:
        return 0, "OK: release notes state the suite stops"
    return 0, "OK: release notes do not claim the same requests as 0.13.1"


def main(argv: list[str]) -> int:
    if len(argv) > 2:
        print("usage: check-release-notes.py [NOTES]", file=sys.stderr)
        return 2
    explicit = len(argv) == 2
    path = Path(argv[1]) if explicit else Path("RELEASE_NOTES.md")
    if not path.is_file():
        if explicit:
            print(f"FAIL: notes file not found: {path}", file=sys.stderr)
            return 1
        print("OK: no RELEASE_NOTES.md, skipping release-note check")
        return 0
    text = path.read_text(encoding="utf-8")
    code, line = check(text)
    print(line)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
