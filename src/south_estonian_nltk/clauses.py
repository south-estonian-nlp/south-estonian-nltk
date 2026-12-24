"""Rule-based clause segmentation, verb chain detection, and phrase chunking for Võro, Seto, and Mulgi."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .giella import Analysis
from .text import Span, Token, sentence_spans, span_tokenize, variety

# Shared + variety-specific lexicons
_COMMON_SUBORDINATORS = frozenset({
    "et", "ku", "kui", "sest", "kuigi", "kuna", "kuis", "nigu", "nagu",
    "kuni", "kooni", "kooniq", "kooni’", "inne", "enne", "kiä", "kes",
    "mis", "miä", "midä", "mille", "kelle", "kel", "kos", "kohe", "kuhõ",
    "kuimuudu", "ninda", "nõnda", "agu", "sellepärast", "tuuperäst",
})

SUBORDINATORS: dict[str, frozenset[str]] = {
    "vro": _COMMON_SUBORDINATORS | frozenset({"kooniq", "tuuperäst", "kuis", "kiä", "miä", "määnest"}),
    "seto": _COMMON_SUBORDINATORS | frozenset({"kooni’", "kooniq", "tuuperäst", "kuis", "kiä", "miä", "määne"}),
    "mulgi": _COMMON_SUBORDINATORS | frozenset({"kuda", "kudas", "kuida", "kuidas", "mes", "medä", "kes", "selleperäst"}),
}

COORDINATORS = frozenset({
    "ja", "ning", "vai", "või", "ega", "agä", "aga", "a", "kuid", "ent", "siski", "sis", "siis",
})

NEGATION_WORDS = frozenset({
    "ei", "es", "õi", "õs", "ep", "ärä", "är", "äräq", "ärq", "ärä’", "är’", "älä", "ärge", "ärgu",
})

_POSTVERBAL_NEG_RE = re.compile(
    r"^[^\W\d_]+-(?:i|iq|i’|i'|iʼ|iʔ|õi|õiq|õi’|õi'|õiʼ|s|sq|s’|s'|õs|sõ|es)$",
    re.IGNORECASE | re.UNICODE,
)

_NEG_INTERVENING_ADVERBS = frozenset({
    "ka", "jo", "juba", "veel", "viil", "mitte", "küll", "külh", "joht",
    "eski", "inämb", "enämb", "enam", "sugugi", "üldse", "kunagi", "õks", "iks",
})

AUXILIARY_LEMMAS = frozenset({
    "olõma", "olema", "saama", "pidämä", "pidama", "võima", "tahtma",
    "nakkama", "hakkama", "jäämä", "jääma", "tulõma", "tulema",
    "tohtma", "tohtima", "laskma", "mõistma", "oskama", "jõudma", "jõvvama",
})

AUXILIARY_SURFACE_HINTS = frozenset({
    "om", "omm", "on", "olõ", "ole", "oll", "oll'", "oll’", "olli", "oli", "olnu", "olnuq", "olnu’",
    "saa", "sai", "sais", "saanu", "saanuq", "piä", "piät", "pidi", "pidä", "peab", "pidanu",
    "või", "võib", "võis", "võissi", "taht", "tahab", "tahtsõ", "tahtse", "tahtnu",
    "nakas", "nakkas", "nakka", "hakkas", "hakkab", "jääs", "jäi", "jääb",
    "tulõ", "tuli", "tuleb", "tohi", "toht", "mõista", "mõist",
})

# "taha" (want) is also a postposition (behind); only a negation makes it a verb.
NEGATED_ONLY_VERBS = frozenset({"taha", "tahaq"})

INTENSIFIERS = frozenset({
    "väega", "väga", "peris", "päris", "kõgõ", "kõige", "liiga", "küll", "üllä", "hirmus", "tõsõst", "tõesti",
})

POSTPOSITIONS = frozenset({
    "pääl", "pääle", "päält", "peal", "peale", "pealt",
    "all", "alla", "alt", "seen", "seeh", "siseh", "sisse", "seest", "sees",
    "man", "mano", "mant", "manõ", "takan", "takah", "takast", "taha", "taga", "tagant",
    "iin", "iih", "iist", "ette", "ees", "eest",
    "kõrval", "kõrvalõ", "kõrvalt", "kõrva", "vahel", "vaihõl", "vahelt",
    "peräst", "pärast", "jaos", "jaoss", "jaoks", "kotusõl", "otsan", "otsah", "otsast",
    "üten", "üteh", "kuun", "kuuh", "koos", "kotsilõ", "kohta", "vastu", "vasta", "lähkül", "lähedal",
    "ümbre", "ümber", "läbi", "üle", "põhjal", "asõmõl", "asemel", "kaudu", "tõttu",
})

PREPOSITIONS = frozenset({
    "ilma", "inne", "enne", "pääle", "peale", "läbi", "üle", "vastu", "vasta", "keset", "möödä", "mööda",
})

DETERMINERS = frozenset({
    "tuu", "taa", "see", "seo", "nää", "nuu", "need", "üts", "üits", "üks",
    "kõik", "mõni", "mõnõ", "ega", "iga", "mu", "minu", "su", "sinu", "timä", "tema", "mi", "meie", "ti", "teie", "näide", "nende",
})


@dataclass(frozen=True, slots=True)
class Clause:
    span: Span
    text: str
    tokens: tuple[Token, ...]
    clause_type: str  # main | subordinate | coordinate
    conjunction: str | None = None


@dataclass(frozen=True, slots=True)
class VerbChain:
    span: Span
    text: str
    tokens: tuple[Token, ...]
    lemmas: tuple[str, ...]
    polarity: str  # affirmative | negative
    auxiliaries: tuple[str, ...]
    main_verb: str


@dataclass(frozen=True, slots=True)
class Phrase:
    span: Span
    text: str
    kind: str  # NP | AP | PP
    tokens: tuple[Token, ...]
    head: str


def _token_pos(tok: Token, analyses: Mapping[str, Sequence[Analysis]] | None) -> str | None:
    if analyses and tok.text in analyses and analyses[tok.text]:
        return analyses[tok.text][0].pos
    return None


def _token_lemma(tok: Token, analyses: Mapping[str, Sequence[Analysis]] | None) -> str:
    if analyses and tok.text in analyses and analyses[tok.text]:
        return analyses[tok.text][0].lemma
    return tok.text.casefold()


def _is_verb(tok: Token, analyses: Mapping[str, Sequence[Analysis]] | None) -> bool:
    if tok.kind != "word":
        return False
    low = tok.text.casefold()
    if low in NEGATION_WORDS or _POSTVERBAL_NEG_RE.match(low):
        return True
    pos = _token_pos(tok, analyses)
    if pos is not None:
        return pos.upper() in {"V", "VERB", "AUX"}
    if low in AUXILIARY_SURFACE_HINTS:
        return True
    # Lightweight South Estonian infinitive/participle/finite verb suffix heuristic when Giella is absent
    return bool(
        re.search(r"(?:ma|mä|da|dä|ta|tä|lla|llä|nna|nnä|vva|vvä|nu|nü|vat|vät|ti|di)(?:q|’|')?$", low)
        and len(low) >= 4
    )


def _is_auxiliary(tok: Token, analyses: Mapping[str, Sequence[Analysis]] | None) -> bool:
    low = tok.text.casefold()
    if low in AUXILIARY_SURFACE_HINTS:
        return True
    lemma = _token_lemma(tok, analyses).casefold()
    return lemma in AUXILIARY_LEMMAS


def _is_noun_like(tok: Token, analyses: Mapping[str, Sequence[Analysis]] | None) -> bool:
    if tok.kind != "word":
        return False
    pos = _token_pos(tok, analyses)
    if pos is not None:
        return pos.upper() in {"N", "NOUN", "PROPN", "PRON"}
    low = tok.text.casefold()
    if low in POSTPOSITIONS or low in PREPOSITIONS or low in COORDINATORS or low in NEGATION_WORDS:
        return False
    return not _is_verb(tok, analyses)


def _is_adj(tok: Token, analyses: Mapping[str, Sequence[Analysis]] | None) -> bool:
    if tok.kind != "word":
        return False
    pos = _token_pos(tok, analyses)
    if pos is not None:
        return pos.upper() in {"A", "ADJ"}
    low = tok.text.casefold()
    return bool(re.search(r"(?:nõ|ne|linõ|line|lik|tu|tü|vä|va|ik|kõnõ|kene)$", low) and len(low) >= 4)


def segment_clauses(
    text: str,
    lang: str = "vro",
    *,
    analyses: Mapping[str, Sequence[Analysis]] | None = None,
) -> list[Clause]:
    """Segment text into main, subordinate, and coordinate clauses using rules + optional morphology."""
    code = variety(lang)
    sub_set = SUBORDINATORS.get(code, _COMMON_SUBORDINATORS)
    tokens = span_tokenize(text)
    clauses: list[Clause] = []

    tok_iter = iter(tokens)
    cur_tok = next(tok_iter, None)

    for sent_span in sentence_spans(text, tokens):
        sent_tokens: list[Token] = []
        while cur_tok is not None and cur_tok.start < sent_span.end:
            sent_tokens.append(cur_tok)
            cur_tok = next(tok_iter, None)
        if not sent_tokens:
            continue

        # Find split indices inside the sentence
        split_points: list[tuple[int, str, str | None]] = [(0, "main", None)]
        for i, tok in enumerate(sent_tokens):
            if i == 0:
                continue
            low = tok.text.casefold()
            prev = sent_tokens[i - 1]
            # Strong punctuation boundary (; : — –)
            if prev.text in {";", ":", "—", "–"}:
                ctype = "subordinate" if low in sub_set else "coordinate"
                split_points.append((i, ctype, low if low in (sub_set | COORDINATORS) else None))
            # Comma followed by subordinator or coordinator
            elif prev.text == ",":
                if low in sub_set:
                    split_points.append((i, "subordinate", low))
                elif low in COORDINATORS:
                    split_points.append((i, "coordinate", low))
                else:
                    # Split at comma if both left and right sides contain a verb
                    left_has_v = any(_is_verb(t, analyses) for t in sent_tokens[split_points[-1][0]:i])
                    right_has_v = any(_is_verb(t, analyses) for t in sent_tokens[i:])
                    if left_has_v and right_has_v:
                        split_points.append((i, "coordinate", None))
            # Subordinator without comma (common in spoken/informal South Estonian)
            elif low in sub_set and i >= 2:
                left_has_v = any(_is_verb(t, analyses) for t in sent_tokens[split_points[-1][0]:i])
                if left_has_v:
                    split_points.append((i, "subordinate", low))

        for idx, (start_i, ctype, conj) in enumerate(split_points):
            end_i = split_points[idx + 1][0] if idx + 1 < len(split_points) else len(sent_tokens)
            slice_toks = sent_tokens[start_i:end_i]
            # Strip trailing boundary comma/semicolon from the clause span
            while len(slice_toks) > 1 and slice_toks[-1].text in {",", ";", ":", "—", "–"}:
                slice_toks = slice_toks[:-1]
            if not slice_toks:
                continue
            span = Span(slice_toks[0].start, slice_toks[-1].end)
            clauses.append(
                Clause(
                    span=span,
                    text=span.extract(text),
                    tokens=tuple(slice_toks),
                    clause_type=ctype,
                    conjunction=conj,
                )
            )

    return clauses


def _is_connegative_verb(
    tok: Token,
    analyses: Mapping[str, Sequence[Analysis]] | None,
    sub_set: frozenset[str],
) -> bool:
    """Detect connegative verbs (including glottal-marked `olõq`, `tiiq`, `tulõq`) after negation particles."""
    if tok.kind != "word":
        return False
    pos = _token_pos(tok, analyses)
    if pos is not None:
        return pos.upper() in {"V", "VERB", "AUX"}
    low = tok.text.casefold()
    if low in NEGATION_WORDS or low in COORDINATORS or low in sub_set:
        return False
    if low in NEGATED_ONLY_VERBS:
        return True
    if low in POSTPOSITIONS or low in PREPOSITIONS or low in DETERMINERS or low in INTENSIFIERS:
        return False
    if low in _NEG_INTERVENING_ADVERBS:
        return False
    if _is_verb(tok, analyses):
        return True
    bare = low.rstrip("q’'ʼʔ")
    if bare in AUXILIARY_SURFACE_HINTS:
        return True
    return len(bare) >= 2


def extract_verb_chains(
    text: str,
    lang: str = "vro",
    *,
    analyses: Mapping[str, Sequence[Analysis]] | None = None,
) -> list[VerbChain]:
    """Detect affirmative and negative verb chains (including Võro/Seto postverbal `-i`/`-s` negation)."""
    code = variety(lang)
    sub_set = SUBORDINATORS.get(code, _COMMON_SUBORDINATORS)
    chains: list[VerbChain] = []

    for clause in segment_clauses(text, code, analyses=analyses):
        toks = clause.tokens
        i = 0
        n = len(toks)
        while i < n:
            tok = toks[i]
            low = tok.text.casefold()
            is_neg_word = low in NEGATION_WORDS
            is_post_neg = bool(_POSTVERBAL_NEG_RE.match(low))
            is_v = _is_verb(tok, analyses)

            if not (is_neg_word or is_post_neg or is_v):
                i += 1
                continue

            chain_toks: list[Token] = [tok]
            polarity = "negative" if (is_neg_word or is_post_neg) else "affirmative"
            j = i + 1
            # Extend chain across adjacent auxiliaries, negation particles, or infinitive/participle complements
            # allowing at most 1 short intervening adverb (e.g. `ei tiiä joht`, `om jo käünü`)
            skipped_adv = 0
            while j < n:
                nxt = toks[j]
                nxt_low = nxt.text.casefold()
                if nxt.kind != "word":
                    break
                prev_is_neg = chain_toks[-1].text.casefold() in NEGATION_WORDS
                if nxt_low in NEGATION_WORDS or _POSTVERBAL_NEG_RE.match(nxt_low):
                    polarity = "negative"
                    chain_toks.append(nxt)
                    j += 1
                elif prev_is_neg and _is_connegative_verb(nxt, analyses, sub_set) or _is_verb(nxt, analyses) and (
                    is_neg_word or _is_auxiliary(chain_toks[-1], analyses) or is_post_neg
                ):
                    chain_toks.append(nxt)
                    j += 1
                elif (
                    skipped_adv == 0
                    and j + 1 < n
                    and nxt_low not in COORDINATORS
                    and nxt_low not in sub_set
                    and (
                        (prev_is_neg and _is_connegative_verb(toks[j + 1], analyses, sub_set))
                        or (
                            _is_verb(toks[j + 1], analyses)
                            and toks[j + 1].text.casefold() not in NEGATION_WORDS
                            and (is_neg_word or _is_auxiliary(chain_toks[-1], analyses))
                        )
                    )
                ):
                    # Allow one intervening adverb like `jo`, `veel`, `ka`, `mitte`
                    if _token_pos(nxt, analyses) in {None, "Adv", "ADV"} and (
                        nxt_low in _NEG_INTERVENING_ADVERBS
                    ):
                        skipped_adv += 1
                        j += 1
                        continue
                    break
                else:
                    break

            lemmas = tuple(_token_lemma(t, analyses) for t in chain_toks)
            aux = tuple(
                t.text for t in chain_toks[:-1]
                if t.text.casefold() in NEGATION_WORDS | NEGATED_ONLY_VERBS or _is_auxiliary(t, analyses)
            )
            main_verb = lemmas[-1]
            span = Span(chain_toks[0].start, chain_toks[-1].end)
            chains.append(
                VerbChain(
                    span=span,
                    text=span.extract(text),
                    tokens=tuple(chain_toks),
                    lemmas=lemmas,
                    polarity=polarity,
                    auxiliaries=aux,
                    main_verb=main_verb,
                )
            )
            i = max(j, i + 1)

    return chains


def extract_phrases(
    text: str,
    lang: str = "vro",
    *,
    analyses: Mapping[str, Sequence[Analysis]] | None = None,
) -> list[Phrase]:
    """Extract rule-based adjective phrases (AP), adpositional phrases (PP), and noun phrases (NP)."""
    variety(lang)
    phrases: list[Phrase] = []

    for clause in segment_clauses(text, lang, analyses=analyses):
        toks = clause.tokens
        n = len(toks)
        i = 0
        while i < n:
            tok = toks[i]
            low = tok.text.casefold()

            # 1. Prepositional phrase: PREP + (optional modifier) + NOUN
            if low in PREPOSITIONS and i + 1 < n and _is_noun_like(toks[i + 1], analyses):
                end_i = i + 2
                if end_i < n and _is_adj(toks[i + 1], analyses) and _is_noun_like(toks[end_i], analyses):
                    end_i += 1
                slice_toks = toks[i:end_i]
                span = Span(slice_toks[0].start, slice_toks[-1].end)
                phrases.append(Phrase(span, span.extract(text), "PP", tuple(slice_toks), slice_toks[0].text))
                i = end_i
                continue

            # 2. Postpositional phrase: (optional DET/ADJ) + NOUN + POSTP
            if i + 1 < n and toks[i + 1].text.casefold() in POSTPOSITIONS and _is_noun_like(tok, analyses):
                slice_toks = toks[i:i + 2]
                span = Span(slice_toks[0].start, slice_toks[-1].end)
                phrases.append(Phrase(span, span.extract(text), "PP", tuple(slice_toks), slice_toks[-1].text))
                i += 2
                continue

            # 3. Adjective phrase: INTENSIFIER + ADJ
            if low in INTENSIFIERS and i + 1 < n and _is_adj(toks[i + 1], analyses):
                slice_toks = toks[i:i + 2]
                span = Span(slice_toks[0].start, slice_toks[-1].end)
                phrases.append(Phrase(span, span.extract(text), "AP", tuple(slice_toks), slice_toks[-1].text))
                i += 2
                continue

            # 4. Multi-word Noun Phrase: (DET | ADJ)+ + NOUN
            if (low in DETERMINERS or _is_adj(tok, analyses)) and i + 1 < n:
                j = i + 1
                while j < n and _is_adj(toks[j], analyses):
                    j += 1
                if j < n and _is_noun_like(toks[j], analyses) and toks[j].text.casefold() not in POSTPOSITIONS:
                    # Check if followed by postposition -> emit PP instead
                    if j + 1 < n and toks[j + 1].text.casefold() in POSTPOSITIONS:
                        slice_toks = toks[i:j + 2]
                        span = Span(slice_toks[0].start, slice_toks[-1].end)
                        phrases.append(Phrase(span, span.extract(text), "PP", tuple(slice_toks), slice_toks[-1].text))
                        i = j + 2
                        continue
                    slice_toks = toks[i:j + 1]
                    span = Span(slice_toks[0].start, slice_toks[-1].end)
                    phrases.append(Phrase(span, span.extract(text), "NP", tuple(slice_toks), slice_toks[-1].text))
                    i = j + 1
                    continue

            i += 1

    return phrases
