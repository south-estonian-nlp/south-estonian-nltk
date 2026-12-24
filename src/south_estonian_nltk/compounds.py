from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from .nlp import normalize_orthography
from .text import span_tokenize, variety

# Clitic negation suffixes joined by a hyphen in South Estonian (must NOT be split as compounds)
_NEGATION_CLITICS: frozenset[str] = frozenset({
    "i", "iq", "i’", "i'", "iʼ", "iʔ",
    "s", "sq", "s’", "s'",
    "õi", "õiq", "õi’", "õi'", "õiʼ",
    "ei", "es",
})

# Built-in South Estonian compound modifiers & heads (nominative and common genitive combining stems)
BUILTIN_COMPOUND_LEXICON: frozenset[str] = frozenset({
    # Varieties, regions, directions
    "võro", "võru", "seto", "setu", "mulgi", "mulk", "tarto", "tartu", "eesti",
    "lõuna", "põhja", "hummogu", "õdagu", "hummuk", "hummog", "õdak",
    "maa", "maakund", "vald", "valla", "liin", "liina", "külä", "küla",
    "talo", "talu", "maja", "kodo", "kodu", "tarõ", "tuba", "sann", "sanna",
    "riik", "riigi", "piir", "piiri", "kogokund", "selts", "seldsi", "kogo", "kogu",
    # Time, calendar, seasons, holidays
    "kuu", "päiv", "päävä", "päev", "päeva", "aasta", "aastak", "aastaga",
    "aig", "ao", "üü", "öö", "tunn", "tunni", "nätäl", "nädäli",
    "sügüs", "sügüse", "talv", "talvõ", "keväjä", "keväi", "suvi", "suvõ",
    "jõulu", "joulu", "lõikus", "põimu", "rehe", "märte", "mardi",
    "jaan", "jaani", "mihkli", "hinge", "koolja", "püha", "pühä", "pido",
    # Language, culture, education, literature
    "kiil", "keele", "sõna", "kiri", "kirä", "raamat", "raamatu",
    "laul", "laulu", "lugu", "luu", "jutt", "jutu", "muinas", "rahva", "rahvas",
    "kool", "kuul", "kooli", "oppaja", "oppus", "tiidüs", "tark", "targa",
    "pesä", "pesa", "kunst", "tands", "mäng", "mängo", "leht", "lehe",
    # Nature, landscape, weather
    "vesi", "vii", "mõts", "mõtsa", "mets", "metsa", "puu", "kivi",
    "järv", "järve", "jõgi", "jõõ", "mägi", "mäe", "org", "oro",
    "meri", "mere", "rand", "ranna", "saar", "saarõ", "suu", "soo",
    "nurm", "nurmõ", "põld", "põllu", "niit", "niidü", "aid", "aia",
    "hain", "haina", "vili", "vilä", "mari", "marja", "õun", "uibin",
    "tuli", "tulõ", "lumi", "lumõ", "vihm", "vihma", "tuul", "tuulõ",
    "täht", "tähe", "taivas", "taiva", "ilm", "ilma", "päike", "päivä",
    # People, family, body
    "miis", "mehe", "naanõ", "naisõ", "lats", "latsõ", "laps", "lapse",
    "imä", "ema", "esä", "isa", "veli", "sõsar", "rahv", "inemi",
    "süä", "südä", "süäme", "silm", "silmä", "käsi", "käe", "jalg", "jala", "pää", "pea",
    "hing", "vaim", "miil", "meele", "mõtõ", "mõttõ", "elu", "elo", "surm", "surma",
    # Everyday life, food, work, trade
    "tii", "tee", "raha", "tüü", "töö", "leib", "leevä", "piim", "piimä",
    "mahl", "mahla", "mesi", "mee", "süük", "söögi", "juuk", "joogi",
    "kala", "lind", "tsirk", "tsirgu", "pini", "kass", "lehm", "lehmä",
    "hopõn", "hobõsõ", "tsiga", "tsia", "siga", "kana", "muna",
    "sild", "silla", "turg", "turu", "puut", "poodi", "veski", "kirik", "kirigu",
    "sain", "saina", "katus", "akõn", "akna", "laud", "lavva", "ahi", "aho",
    "rohi", "roho", "arst", "arsti", "õnn", "õnnõ", "rahu", "sõda", "sõa",
    # Common adjectival / numeral modifiers
    "vahtsõ", "vahtsõnõ", "vana", "suur", "suurõ", "väiku", "väike", "uus",
    "must", "musta", "valgõ", "verev", "verevä", "hall", "halli",
    "korgõ", "pikk", "kuum", "külm", "külmä", "lämmi", "hää", "hüä",
    "puhas", "puhta", "pümme", "valgus", "pool", "puul", "üts", "kats", "kolm",
})


@dataclass(frozen=True, slots=True)
class CompoundSplit:
    """Result of splitting a South Estonian word into compound components."""

    word: str
    parts: tuple[str, ...]
    method: str
    lang: str

    @property
    def is_compound(self) -> bool:
        return len(self.parts) > 1


def _try_giella_split(word: str, lang: str, giella: Any) -> tuple[str, ...] | None:
    try:
        analyses = giella.analyze(word, lang)
    except Exception:  # noqa: BLE001 - the analyser is optional
        return None
    if not analyses:
        return None

    for analysis in analyses:
        # Prefer Analysis.compound_parts if available
        parts = getattr(analysis, "compound_parts", None)
        if isinstance(parts, (tuple, list)) and len(parts) > 1:
            cleaned = tuple(str(p).strip() for p in parts if str(p).strip())
            if len(cleaned) > 1:
                return cleaned
        # Fallback: inspect lemma and tags directly for '#' compound boundary markers
        lemma = getattr(analysis, "lemma", "")
        tags = getattr(analysis, "tags", ())
        raw = "+".join((str(lemma), *(str(t) for t in tags))) if tags else str(lemma)
        if "#" in raw:
            extracted = tuple(
                seg.split("+")[0].strip()
                for seg in raw.split("#")
                if seg.split("+")[0].strip()
            )
            if len(extracted) > 1:
                return extracted
    return None


def _is_negation_clitic_form(word: str) -> bool:
    if "-" not in word:
        return False
    segments = word.split("-")
    if len(segments) != 2:
        return False
    tail = unicodedata.normalize("NFC", segments[1]).strip().casefold()
    return tail in _NEGATION_CLITICS


def _dp_lexicon_split(
    word: str,
    lex: frozenset[str],
    min_part_len: int,
) -> tuple[str, ...] | None:
    norm = normalize_orthography(word, y_to_otilde=True).casefold()
    n = len(norm)
    if n < 2 * min_part_len or norm in lex:
        return None

    # dp[i] = best (num_parts, split_indices) to cover norm[:i]; fewer parts are preferred.
    dp: list[tuple[int, tuple[int, ...]] | None] = [None] * (n + 1)
    dp[0] = (0, (0,))

    for i in range(n):
        state = dp[i]
        if state is None:
            continue
        count, indices = state
        for j in range(i + min_part_len, n + 1):
            if i == 0 and j == n:
                continue  # require at least 2 parts
            piece = norm[i:j]
            if piece not in lex:
                continue
            cand = (count + 1, (*indices, j))
            best = dp[j]
            if best is None or cand < best:
                dp[j] = cand

    result = dp[n]
    if result is None or result[0] < 2:
        return None

    indices = result[1]
    # Slice original word when lengths match (NFC normalization of word preserves length for standard text)
    src = word if len(word) == n else norm
    return tuple(src[a:b] for a, b in pairwise(indices))


def _prepare_lexicon(lexicon: Iterable[str] | None) -> frozenset[str]:
    if lexicon is None:
        return BUILTIN_COMPOUND_LEXICON
    extra = {
        normalize_orthography(item.strip(), y_to_otilde=True).casefold()
        for item in lexicon
        if item and item.strip()
    }
    return BUILTIN_COMPOUND_LEXICON | extra


def split_compound(
    word: str,
    lang: str = "vro",
    *,
    giella: Any = None,
    lexicon: Iterable[str] | None = None,
    min_part_len: int = 3,
    _prepared_lexicon: frozenset[str] | None = None,
) -> CompoundSplit:
    """Split a South Estonian compound word into constituent parts.

    Strategy order:
    1. If ``giella`` is provided, query ``giella.analyze(word, lang)`` for ``#`` compound boundaries.
    2. Split hyphenated compounds (e.g. ``Vana-Võromaa``, ``Abja-Paluoja``) while preserving
       South Estonian clitic negation (e.g. ``olõ-i``, ``olõ-iq``, ``olõ-s``, ``saa-i``) unsplit.
    3. Zero-dependency dynamic-programming splitter over built-in South Estonian compound
       modifiers/heads plus any user-supplied ``lexicon``.
    """
    if min_part_len < 1:
        raise ValueError("min_part_len must be >= 1.")
    lang_code = variety(lang)
    cleaned = unicodedata.normalize("NFC", word.strip())
    if not cleaned:
        return CompoundSplit(word=cleaned, parts=(), method="none", lang=lang_code)

    # Strategy 1: GiellaLT FST analyzer
    if giella is not None:
        giella_parts = _try_giella_split(cleaned, lang_code, giella)
        if giella_parts:
            return CompoundSplit(word=cleaned, parts=giella_parts, method="giella", lang=lang_code)

    # Strategy 2: Hyphenated compounds (excluding clitic negation)
    if "-" in cleaned:
        if _is_negation_clitic_form(cleaned):
            return CompoundSplit(word=cleaned, parts=(cleaned,), method="none", lang=lang_code)
        raw_parts = tuple(p for p in cleaned.split("-") if p)
        if len(raw_parts) >= 2 and all(len(p) >= 2 for p in raw_parts):
            return CompoundSplit(word=cleaned, parts=raw_parts, method="hyphen", lang=lang_code)

    # Strategy 3: Zero-dependency DP lexicon splitter
    full_lex = _prepared_lexicon if _prepared_lexicon is not None else _prepare_lexicon(lexicon)

    dp_parts = _dp_lexicon_split(cleaned, full_lex, min_part_len)
    if dp_parts:
        return CompoundSplit(word=cleaned, parts=dp_parts, method="lexicon", lang=lang_code)

    return CompoundSplit(word=cleaned, parts=(cleaned,), method="none", lang=lang_code)


def split_compound_text(
    text: str,
    lang: str = "vro",
    *,
    giella: Any = None,
    lexicon: Iterable[str] | None = None,
    min_part_len: int = 3,
    only_compounds: bool = False,
) -> list[CompoundSplit]:
    """Tokenize ``text`` and run :func:`split_compound` on every word token.

    Pass ``only_compounds=True`` to return only tokens that actually split into
    two or more compound parts (``split.is_compound``).
    """
    lang_code = variety(lang)
    prepared_lex = _prepare_lexicon(lexicon)
    tokens = span_tokenize(text, include_punctuation=False)
    results = [
        split_compound(
            tok.text,
            lang=lang_code,
            giella=giella,
            min_part_len=min_part_len,
            _prepared_lexicon=prepared_lex,
        )
        for tok in tokens
        if tok.kind == "word"
    ]
    if only_compounds:
        return [item for item in results if item.is_compound]
    return results
