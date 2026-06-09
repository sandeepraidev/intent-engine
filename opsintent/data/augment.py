"""Deterministic, seeded text augmentation.

Augmentation widens surface variety (typos, abbreviations, casing, peripheral
time/severity signals) WITHOUT changing the intent label. Peripheral-signal
injection is intentionally label-preserving: the precedence policy guarantees a
core BATCH_FAILURE template stays BATCH_FAILURE even after an SLA time phrase is
appended (matching the spec example).

Every function takes an explicit ``random.Random`` so generation is fully
reproducible for a given seed.
"""

from __future__ import annotations

import random

# Common production-support abbreviations applied as whole-word substitutions.
ABBREVIATIONS: dict[str, str] = {
    "please": "pls",
    "production": "prod",
    "environment": "env",
    "minutes": "mins",
    "without": "w/o",
    "received": "rcvd",
    "acknowledge": "ack",
    "investigating": "investigatin",
    "tomorrow": "tmrw",
    "request": "req",
    "information": "info",
    "documentation": "docs",
    "approximately": "approx",
}

# Light keyboard-neighbour map for realistic typos.
_NEIGHBOURS: dict[str, str] = {
    "a": "s", "s": "a", "e": "r", "r": "e", "o": "i", "i": "o",
    "n": "m", "m": "n", "t": "y", "l": "k", "c": "v", "d": "f",
}

TIME_SUFFIXES: list[str] = [
    "", "", "",  # weight towards no injection
    " — due in 20 mins",
    ", SLA at 9am",
    " before the EOD cutoff",
    " (deadline approaching)",
    " ahead of the morning window",
]

SEVERITY_PREFIXES: list[str] = [
    "", "", "", "",  # weight towards no injection
    "[P1] ",
    "[Sev2] ",
    "URGENT: ",
    "P3 - ",
    "FYI: ",
]


def _typo_word(word: str, rng: random.Random) -> str:
    """Apply at most one character-level perturbation to a word."""
    if len(word) < 4:
        return word
    op = rng.choice(("swap", "drop", "dup", "neighbour"))
    i = rng.randrange(len(word) - 1)
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "drop":
        return word[:i] + word[i + 1:]
    if op == "dup":
        return word[:i] + word[i] + word[i:]
    # neighbour substitution
    ch = word[i].lower()
    if ch in _NEIGHBOURS:
        repl = _NEIGHBOURS[ch]
        return word[:i] + repl + word[i + 1:]
    return word


def introduce_typos(text: str, rng: random.Random, prob: float = 0.15) -> str:
    """Perturb a fraction of words to simulate human typos."""
    words = text.split()
    out = [(_typo_word(w, rng) if rng.random() < prob else w) for w in words]
    return " ".join(out)


def apply_abbreviations(text: str, rng: random.Random, prob: float = 0.5) -> str:
    """Replace whole words with common ops abbreviations."""
    words = text.split()
    out = []
    for w in words:
        key = w.lower().strip(".,!?")
        if key in ABBREVIATIONS and rng.random() < prob:
            out.append(ABBREVIATIONS[key])
        else:
            out.append(w)
    return " ".join(out)


def vary_casing(text: str, rng: random.Random) -> str:
    """Apply a casing style chosen at random."""
    style = rng.choice(("as_is", "as_is", "lower", "title_first", "upper_short"))
    if style == "lower":
        return text.lower()
    if style == "title_first":
        return text[:1].upper() + text[1:]
    if style == "upper_short" and len(text) < 40:
        return text.upper()
    return text


def inject_peripheral_signals(text: str, rng: random.Random) -> str:
    """Optionally prepend a severity tag and/or append a time/SLA phrase.

    LABEL-PRESERVING by design — see module docstring.
    """
    prefix = rng.choice(SEVERITY_PREFIXES)
    suffix = rng.choice(TIME_SUFFIXES)
    return f"{prefix}{text}{suffix}"


def augment(text: str, rng: random.Random) -> str:
    """Full augmentation pipeline applied to one filled template instance."""
    text = inject_peripheral_signals(text, rng)
    text = apply_abbreviations(text, rng, prob=0.4)
    text = introduce_typos(text, rng, prob=0.12)
    text = vary_casing(text, rng)
    return " ".join(text.split())  # normalise whitespace
