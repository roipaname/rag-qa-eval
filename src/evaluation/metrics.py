"""Deterministic metrics: no LLM involved, so they are cheap, fast and repeatable."""

import re
from pathlib import Path


def normalize(text: str) -> str:
    """Lowercase, drop spaces, markdown symbols and thousands separators: 'R8,000' == 'r8000'."""
    return re.sub(r"[\s*_`,]", "", text.lower())


def source_stem(source: str) -> str:
    return Path(source).stem


def check_key_facts(answer: str, key_facts: list[list[str]], must_not: list[str] = ()):
    """Each inner list is a group of acceptable alternatives; every group must appear once.

    Returns (passed, missing_groups, forbidden_found).
    """
    a = normalize(answer)
    missing = [
        group for group in key_facts if not any(normalize(alt) in a for alt in group)
    ]
    forbidden = [phrase for phrase in must_not if normalize(phrase) in a]
    return (not missing and not forbidden), missing, forbidden


def retrieval_hit(retrieved: list[str], expected: list[str], mode: str = "any") -> bool:
    """mode='any': at least one expected doc retrieved. mode='all': every expected doc retrieved."""
    found = [e for e in expected if e in retrieved]
    return len(found) == len(expected) if mode == "all" else bool(found)


def reciprocal_rank(retrieved: list[str], expected: list[str]) -> float:
    """1 if an expected doc is ranked first, 0.5 if second, ... 0 if absent. Averaged, this is MRR."""
    for rank, source in enumerate(retrieved, start=1):
        if source in expected:
            return 1 / rank
    return 0.0


def mean(values) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None
