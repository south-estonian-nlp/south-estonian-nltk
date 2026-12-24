"""Find Standard Estonian words in South Estonian text.

A word is reported when the variety gives it no support (the GiellaLT analyser does not
know it and the word list does not have it) and something points to Estonian: an
Estonian-looking ending or the language identification model.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

from .corpus.corpora import WordBagReader
from .giella import Giella, ResourceUnavailable
from .langid import LanguageClassifier
from .text import variety, word_tokenize


@dataclass(frozen=True, slots=True)
class EstonianWord:
    text: str
    count: int
    evidence: tuple[str, ...]  # "ending", "language_id"


@lru_cache(maxsize=8)
def _rules(lang: str) -> tuple[tuple[re.Pattern[str], frozenset[str]], ...]:
    data = json.loads((files(__package__) / "data" / "estonian_rules" / f"{lang}.json").read_text("utf-8"))
    return tuple(
        (re.compile(r["regex"]), frozenset(w.casefold() for w in r.get("allowlist", [])))
        for r in data["rules"]
        if r["severity"] in ("warning", "error")
    )


def find_estonian_words(
    text: str,
    lang: str = "vro",
    *,
    giella: Giella | None = None,
    classifier: LanguageClassifier | None = None,
    wordbag: WordBagReader | None = None,
) -> tuple[EstonianWord, ...]:
    """Return suspected Estonian words, the best supported and most frequent first.

    Only the endings are checked unless you pass more: ``classifier`` adds a second kind
    of evidence, ``giella`` and ``wordbag`` remove words that the variety does have.
    Recent loans can be flagged by mistake, and words shared with Estonian are not found.
    """
    lang = variety(lang)
    rules = _rules(lang)
    tokens = [t for t in word_tokenize(text) if any(c.isalpha() for c in t)]
    counts = Counter(t.casefold() for t in tokens)
    words: dict[str, str] = {}
    for token in tokens:
        if token.casefold() not in words or token.islower():
            words[token.casefold()] = token

    estonian: set[str] = set()
    if classifier:
        for span in classifier.spans(text):
            if span.lang == "et":
                estonian.update(t.casefold() for t in word_tokenize(text[span.span.start:span.span.end]))
    if giella:
        try:
            known = giella.analyze_many(words.values(), lang)
            words = {key: word for key, word in words.items() if not known[word]}
        except ResourceUnavailable:
            if "analyze" in giella.capabilities(lang):
                raise  # There is an analyser and it failed; its absence is fine.
    if wordbag:
        words = {key: word for key, word in words.items() if wordbag.freq(key, lang) < 3}

    found = []
    for key, word in words.items():
        ending = any(key not in allowed and regex.fullmatch(word) for regex, allowed in rules)
        evidence = ("ending",) * ending + ("language_id",) * (key in estonian)
        if evidence:
            found.append(EstonianWord(word, counts[key], evidence))
    return tuple(sorted(found, key=lambda w: (-len(w.evidence), -w.count)))
