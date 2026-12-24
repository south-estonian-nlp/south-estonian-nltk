from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

_VOWELS = frozenset("aeiouõäöü")
_TRANSCRIPTION_STRIP = str.maketrans("", "", "`'ʼ’´+*‿=ʔ")
_VOWEL_HARMONIZE = str.maketrans({"õ": "e", "ä": "a"})
_SPOKEN_GEMINATE_ENDINGS: tuple[tuple[str, str], ...] = (
    ("ss", "s"),
    ("hh", "h"),
    ("ll", "l"),
    ("mm", "m"),
    ("nn", "n"),
    ("rr", "r"),
)
_INTERNAL_LNR_TT = re.compile(r"([lnr])tt([aeiouõäöü])")
_INTERNAL_KK_DIM = re.compile(r"([aeiouõäöü])kk([eõ]n[eõ])$")


@dataclass(frozen=True, slots=True)
class FuzzyMatch:
    """A ranked fuzzy match candidate with raw and dialect-normalized edit distances."""

    candidate: str
    score: float
    raw_distance: int
    dialect_distance: int


def edit_distance(a: str, b: str, *, transposition: bool = False) -> int:
    """Compute Levenshtein distance (or Damerau-Levenshtein when ``transposition=True``)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la

    if not transposition:
        if la < lb:
            a, b = b, a
            la, lb = lb, la
        prev = list(range(lb + 1))
        for i, ca in enumerate(a, start=1):
            curr = [i] + [0] * lb
            for j, cb in enumerate(b, start=1):
                cost = 0 if ca == cb else 1
                curr[j] = min(
                    prev[j] + 1,       # deletion
                    curr[j - 1] + 1,   # insertion
                    prev[j - 1] + cost,  # substitution
                )
            prev = curr
        return prev[lb]

    # Optimal String Alignment (restricted Damerau-Levenshtein)
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j

    for i in range(1, la + 1):
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cb = b[j - 1]
            cost = 0 if ca == cb else 1
            best = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                best = min(best, d[i - 2][j - 2] + 1)
            d[i][j] = best
    return d[la][lb]


def normalized_edit_similarity(a: str, b: str, *, transposition: bool = False) -> float:
    """Return normalized edit similarity in ``[0.0, 1.0]`` (1.0 for identical strings)."""
    if a == b:
        return 1.0
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    dist = edit_distance(a, b, transposition=transposition)
    return max(0.0, 1.0 - dist / max_len)


def jaccard_similarity(a: str, b: str, *, n: int = 3) -> float:
    """Return character n-gram Jaccard similarity in ``[0.0, 1.0]``."""
    if n < 1:
        raise ValueError("n must be >= 1.")
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0

    grams_a = {a[i : i + n] for i in range(len(a) - n + 1)} if len(a) >= n else {a}
    grams_b = {b[i : i + n] for i in range(len(b) - n + 1)} if len(b) >= n else {b}
    union = grams_a | grams_b
    if not union:
        return 1.0
    return len(grams_a & grams_b) / len(union)


def _normalize_dialect_word(token: str, *, harmonize_vowels: bool) -> str:
    s = token.translate(_TRANSCRIPTION_STRIP)
    s = s.replace("y", "õ")

    # Strip trailing Võro glottal stop 'q' (e.g. majaq -> maja, olõ-iq -> olõ-i)
    if len(s) >= 2 and s.endswith("q"):
        s = s[:-1]

    # Collapse common spoken geminates
    if len(s) >= 4:
        for src, dst in _SPOKEN_GEMINATE_ENDINGS:
            if s.endswith(src):
                s = s[: -len(src)] + dst
                break
        s = _INTERNAL_LNR_TT.sub(r"\1t\2", s)
        s = _INTERNAL_KK_DIM.sub(r"\1k\2", s)

    # Normalize South Estonian inessive -hn / -h -> -n (e.g. Võroh / Võrohn -> võron)
    if len(s) >= 5 and s.endswith("hn") and s[-3] in _VOWELS:
        s = s[:-2] + "n"
    elif len(s) >= 4 and s.endswith("h") and s[-2] in _VOWELS:
        s = s[:-1] + "n"

    if harmonize_vowels:
        s = s.translate(_VOWEL_HARMONIZE)
    return s


def dialect_fuzzy_key(text: str, *, harmonize_vowels: bool = False) -> str:
    """Build a dialect- and orthography-normalized comparison key for South Estonian text.

    Applies NFC normalization, casefolding, stripping of palatalization/transcription marks
    and trailing glottal stops (``q``/``’``/``'``/``ʼ``/``ʔ``), mapping ``y`` -> ``õ``,
    collapsing spoken geminates, normalizing final inessive ``-h``/``-hn`` -> ``-n``, and
    optionally harmonizing ``õ``/``e`` and ``ä``/``a`` when ``harmonize_vowels=True``.
    """
    norm = unicodedata.normalize("NFC", text).strip().casefold()
    if not norm:
        return ""
    tokens = norm.split()
    return " ".join(_normalize_dialect_word(tok, harmonize_vowels=harmonize_vowels) for tok in tokens)


def dialect_similarity(a: str, b: str, *, harmonize_vowels: bool = False) -> float:
    """Compute dialect-aware similarity in ``[0.0, 1.0]`` combining raw and dialect-key edit similarity."""
    raw_a = unicodedata.normalize("NFC", a).strip().casefold()
    raw_b = unicodedata.normalize("NFC", b).strip().casefold()
    if raw_a == raw_b:
        return 1.0

    key_a = dialect_fuzzy_key(raw_a, harmonize_vowels=harmonize_vowels)
    key_b = dialect_fuzzy_key(raw_b, harmonize_vowels=harmonize_vowels)

    raw_sim = normalized_edit_similarity(raw_a, raw_b, transposition=True)
    dialect_sim = normalized_edit_similarity(key_a, key_b, transposition=True)
    return max(raw_sim, 0.25 * raw_sim + 0.75 * dialect_sim)


def fuzzy_match(
    query: str,
    candidates: Iterable[str],
    *,
    threshold: float = 0.6,
    limit: int = 5,
    harmonize_vowels: bool = False,
) -> list[FuzzyMatch]:
    """Rank ``candidates`` by dialect-aware similarity to ``query``."""
    if limit <= 0:
        return []
    q_raw = unicodedata.normalize("NFC", query).strip().casefold()
    q_key = dialect_fuzzy_key(q_raw, harmonize_vowels=harmonize_vowels)

    matches: list[FuzzyMatch] = []
    q_raw_len = len(q_raw)
    q_key_len = len(q_key)
    for cand in candidates:
        c_raw = unicodedata.normalize("NFC", cand).strip().casefold()
        c_key = dialect_fuzzy_key(c_raw, harmonize_vowels=harmonize_vowels)
        if q_raw == c_raw:
            raw_dist = 0
            dial_dist = 0
            score = 1.0
        else:
            raw_dist = edit_distance(q_raw, c_raw, transposition=True)
            dial_dist = edit_distance(q_key, c_key, transposition=True)
            raw_max = max(q_raw_len, len(c_raw))
            dial_max = max(q_key_len, len(c_key))
            raw_sim = (1.0 - raw_dist / raw_max) if raw_max else 1.0
            dial_sim = (1.0 - dial_dist / dial_max) if dial_max else 1.0
            score = max(raw_sim, 0.25 * raw_sim + 0.75 * dial_sim)
        if score >= threshold:
            matches.append(
                FuzzyMatch(
                    candidate=cand,
                    score=score,
                    raw_distance=raw_dist,
                    dialect_distance=dial_dist,
                )
            )

    matches.sort(key=lambda m: (-m.score, m.dialect_distance, m.raw_distance, m.candidate))
    return matches[:limit]
