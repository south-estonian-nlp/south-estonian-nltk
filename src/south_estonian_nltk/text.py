from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

VARIETIES = {
    "vro": "Võro", "seto": "Seto", "mulgi": "Mulgi", "tartu": "Tartu",
    "leivu": "Leivu", "lutsi": "Lutsi", "kraasna": "Kraasna",
    "old_south_estonian": "Old South Estonian",
}
ALIASES = {"võro": "vro", "voro": "vro", "võru": "vro", "voru": "vro", "setu": "seto",
           "mulk": "mulgi", "tarto": "tartu", "old_se": "old_south_estonian",
           "vana-lõunaeesti": "old_south_estonian", "vana_lounaeesti": "old_south_estonian"}
WORD_JOINERS = set("'-’‘ʼ´‐‑")
CLOSING = set('\"”’»)]}')
CLOSING_QUOTES = set('\"”’»\'')
LIST_ABBREVIATIONS = {"jt", "jne", "jm"}
ABBREVIATIONS = {
    "a", "al", "ans", "dr", "gen", "hr", "jaosk", "jm", "jne", "joh", "jt",
    "khk", "lk", "nn", "nom", "nr", "nt", "os", "part", "pl", "pr", "prof",
    "ptk", "pähtük", "s.o", "sg", "sh", "sm", "st", "u", "ung", "vrd", "vt", "www",
}
EDITORIAL_UNCERTAINTY = re.compile(r"\[\?\s+[^\[\]]+\]|\(\?\s+[^()]+\)")
PARAGRAPH_BREAK = re.compile(r"(?:\r?\n)[^\S\r\n]*(?:\r?\n)+")
NUMBER = re.compile(r"\d+(?:[.,:/−-]\d+)*")
WEB = re.compile(r"(?:https?://|ftp://|www\.)[^\s<>\"«»]+", re.IGNORECASE)
EMAIL = re.compile(r"[\w.!#$%&'*+/=?^~`{}|_-]+@[\w.-]+\.[^\W\d_]{2,}", re.UNICODE)
BOUNDARY = re.compile(r"[.!?…]+")


def variety(lang: str) -> str:
    code = unicodedata.normalize("NFC", lang).strip().casefold()
    code = ALIASES.get(code, code)
    if code not in VARIETIES:
        raise ValueError(f"Unknown South Estonian variety {lang!r}. Choose from {', '.join(VARIETIES)}.")
    return code


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int

    def __post_init__(self):
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"Invalid span {self.start}:{self.end}")

    def extract(self, text: str) -> str:
        return text[self.start:self.end]


@dataclass(frozen=True, slots=True)
class Token:
    text: str
    span: Span
    kind: str

    @property
    def start(self) -> int:
        return self.span.start

    @property
    def end(self) -> int:
        return self.span.end


def word_character(char: str) -> bool:
    return char.isalpha() and char not in WORD_JOINERS


def span_tokenize(text: str, *, include_punctuation: bool = True) -> list[Token]:
    """Return original surface slices with half-open Python string offsets."""
    if not isinstance(text, str):
        raise TypeError(f"Expected a str, got {type(text).__name__}.")
    tokens: list[Token] = []
    index = 0
    while index < len(text):
        if text[index].isspace():
            index += 1
            continue
        start = index
        web = WEB.match(text, index)
        email = EMAIL.match(text, index) if not web else None
        number = NUMBER.match(text, index) if not (web or email) and text[index].isdecimal() else None
        if web:
            value = web.group().rstrip(".,!?:;")
            for opening, closing in (("(", ")"), ("[", "]"), ("{", "}")):
                while value.endswith(closing) and value.count(closing) > value.count(opening):
                    value = value[:-1]
            index, kind = start + len(value), "url"
        elif email:
            index, kind = email.end(), "email"
        elif number:
            index, kind = number.end(), "number"
        elif word_character(text[index]):
            index, kind = word_end(text, index), "word"
        else:
            index += 1
            kind = "punctuation" if unicodedata.category(text[start]).startswith("P") else "symbol"
        if include_punctuation or kind not in {"punctuation", "symbol"}:
            tokens.append(Token(text[start:index], Span(start, index), kind))
    return tokens


def word_end(text: str, index: int) -> int:
    while index < len(text):
        char = text[index]
        if word_character(char) or unicodedata.category(char).startswith("M"):
            index += 1
        elif char in WORD_JOINERS:
            next_letter = index + 1
            while next_letter < len(text) and text[next_letter] in WORD_JOINERS - {"-", "‐", "‑"}:
                next_letter += 1
            if next_letter < len(text) and word_character(text[next_letter]):
                index = next_letter
            else:
                return index + 1 if char in {"'", "’", "ʼ", "´"} else index
        else:
            break
    return index


def trimmed(text: str, start: int, end: int) -> Span | None:
    part = text[start:end]
    if not part.strip():
        return None
    return Span(start + len(part) - len(part.lstrip()), start + len(part.rstrip()))


def paragraphs(text: str) -> list[Span]:
    ranges = tuple((m.start(), m.end()) for m in PARAGRAPH_BREAK.finditer(text))
    starts = (0, *(end for _, end in ranges))
    ends = (*(start for start, _ in ranges), len(text))
    return [span for start, end in zip(starts, ends) if (span := trimmed(text, start, end))]


def word_tokenize(text: str, language: str | None = None, *, include_punctuation: bool = True) -> list[str]:
    """NLTK-style word tokenizer returning surface token strings.

    ``language`` is accepted so that NLTK code runs unchanged; it has no effect.
    """
    return [tok.text for tok in span_tokenize(text, include_punctuation=include_punctuation)]


def sent_tokenize(text: str, language: str | None = None) -> list[str]:
    """NLTK-style sentence tokenizer returning sentence strings."""
    return [span.extract(text) for span in sentence_spans(text, span_tokenize(text))]


def sentence_spans(text: str, tokens: list[Token] | tuple[Token, ...]) -> list[Span]:
    spans = []
    protected = {i for t in tokens if t.kind in {"number", "url", "email"}
                 for i in range(t.start, t.end) if text[i] in ".!?…"}
    for paragraph in paragraphs(text):
        start = paragraph.start
        uncertainty_marks = {
            m.start() + 1 for m in EDITORIAL_UNCERTAINTY.finditer(text, paragraph.start, paragraph.end)
        }
        for mark in BOUNDARY.finditer(text, start, paragraph.end):
            if (mark.start() < start
                    or mark.start() in uncertainty_marks
                    or any(i in protected for i in range(mark.start(), mark.end()))):
                continue
            end = mark.end()
            while end < paragraph.end and text[end] in CLOSING:
                end += 1
            if end < paragraph.end and not text[end].isspace():
                continue
            following = text[end:paragraph.end].lstrip()
            # Embedded quoted exclamation/question followed by lowercase continuation
            # (e.g. 'ja „Kaeq perrä!” vastussõst...') stays inside the enclosing sentence.
            if (end > mark.end()
                    and any(ch in CLOSING_QUOTES for ch in text[mark.end():end])
                    and set(mark.group()) <= {"!", "?"}
                    and following and following[0].islower()):
                continue
            if mark.group() == "." and end < paragraph.end:
                # Ordinal numbers before lowercase (e.g. '5. märtsil', '1990. a.') stay joined,
                # while sentence-final numbers before capitalized starts ('18. Sis') split.
                if re.search(r"\d+$", text[start:mark.start()]) and (not following or not following[0].isupper()):
                    continue
                previous = re.search(r"([^\W\d_]+(?:\.[^\W\d_]+)*)$", text[start:mark.start()])
                if previous:
                    word = previous.group()
                    folded = word.casefold()
                    sentence_final_list = (
                        folded in LIST_ABBREVIATIONS and bool(following) and following[0].isupper()
                    )
                    if (folded in ABBREVIATIONS and not sentence_final_list) or (len(word) == 1 and word.isupper()):
                        continue
            if span := trimmed(text, start, end):
                spans.append(span)
            start = end
        if span := trimmed(text, start, paragraph.end):
            spans.append(span)
    return spans
