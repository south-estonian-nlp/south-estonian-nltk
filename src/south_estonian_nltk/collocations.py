"""Corpus-level collocations and frequency lists for Võro, Seto, and Mulgi.

Tracks raw counts alongside distinct document (`doc_count`) and source (`source_count`)
coverage, which is essential for smaller varieties like Mulgi where one repeated text
can otherwise dominate rankings.
"""
from __future__ import annotations

import math
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .text import span_tokenize, variety


@dataclass(frozen=True, slots=True)
class Collocation:
    items: tuple[str, str]
    count: int
    doc_count: int
    source_count: int
    pmi: float
    t_score: float
    dice: float
    examples: tuple[str, ...] = ()

    @property
    def phrase(self) -> str:
        return f"{self.items[0]} {self.items[1]}"


@dataclass(frozen=True, slots=True)
class FrequencyItem:
    item: str
    count: int
    doc_count: int
    source_count: int
    rel_freq: float
    examples: tuple[str, ...] = ()


def _coerce_record(record: Any, index: int) -> tuple[str, str, str]:
    """Extract `(text, doc_id, source_slug)` from a string, dict, or CorpusUnit."""
    if isinstance(record, str):
        return record, f"doc:{index}", "unknown"
    if isinstance(record, dict):
        text = str(record.get("text", ""))
        doc_id = str(record.get("doc_id") or f"doc:{index}")
        source = str(record.get("source_slug") or record.get("source") or "unknown")
        return text, doc_id, source
    text = str(getattr(record, "text", ""))
    doc_id = str(getattr(record, "doc_id", None) or getattr(record, "unit_id", None) or f"doc:{index}")
    source = str(getattr(record, "source_slug", None) or "unknown")
    return text, doc_id, source


def _tokenize_words(text: str, *, lowercase: bool = True, min_len: int = 2) -> list[str]:
    words: list[str] = []
    for tok in span_tokenize(text, include_punctuation=False):
        if tok.kind != "word":
            continue
        w = tok.text.casefold() if lowercase else tok.text
        if len(w) >= min_len:
            words.append(w)
    return words


def _iter_tokenized_records(
    records: Iterable[Any],
    *,
    lowercase: bool,
    min_len: int,
    lemmatize: Callable[[Sequence[str]], dict[str, str]] | None,
) -> tuple[Iterable[tuple[str, str, str, list[str]]], dict[str, str]]:
    if lemmatize is None:
        def _stream():
            for idx, rec in enumerate(records):
                text, doc_id, source = _coerce_record(rec, idx)
                if not text.strip():
                    continue
                words = _tokenize_words(text, lowercase=lowercase, min_len=min_len)
                if words:
                    yield (text, doc_id, source, words)
        return _stream(), {}

    materialized: list[tuple[str, str, str, list[str]]] = []
    vocab: set[str] = set()
    for idx, rec in enumerate(records):
        text, doc_id, source = _coerce_record(rec, idx)
        if not text.strip():
            continue
        words = _tokenize_words(text, lowercase=lowercase, min_len=min_len)
        if words:
            materialized.append((text, doc_id, source, words))
            vocab.update(words)
    lemma_map = lemmatize(sorted(vocab)) if lemmatize and vocab else {}
    return materialized, lemma_map


def extract_frequencies(
    records: Iterable[Any],
    *,
    stopwords: Iterable[str] = (),
    lemmatize: Callable[[Sequence[str]], dict[str, str]] | None = None,
    lowercase: bool = True,
    min_len: int = 2,
    min_count: int = 1,
    min_docs: int = 1,
    limit: int | None = 100,
    max_examples: int = 3,
) -> list[FrequencyItem]:
    """Compute ranked token/lemma frequency list with doc_count, source_count, and examples."""
    stop = {s.casefold() for s in stopwords}
    stream, lemma_map = _iter_tokenized_records(
        records, lowercase=lowercase, min_len=min_len, lemmatize=lemmatize
    )

    counts: Counter[str] = Counter()
    docs_by_item: dict[str, set[str]] = defaultdict(set)
    sources_by_item: dict[str, set[str]] = defaultdict(set)
    examples_by_item: dict[str, list[str]] = defaultdict(list)
    total_tokens = 0
    collect_examples = max_examples > 0

    for text, doc_id, source, words in stream:
        for w in words:
            if lemma_map:
                mapped = lemma_map.get(w, w)
                key = mapped.casefold() if lowercase else mapped
                if len(key) < min_len or key in stop:
                    continue
            else:
                key = w
                if key in stop:
                    continue
            counts[key] += 1
            total_tokens += 1
            docs_by_item[key].add(doc_id)
            sources_by_item[key].add(source)
            if collect_examples:
                ex = examples_by_item[key]
                if len(ex) < max_examples and text not in ex:
                    ex.append(text)

    if total_tokens == 0:
        return []

    items: list[FrequencyItem] = []
    for key, cnt in counts.most_common():
        dc = len(docs_by_item[key])
        if cnt < min_count or dc < min_docs:
            continue
        items.append(
            FrequencyItem(
                item=key,
                count=cnt,
                doc_count=dc,
                source_count=len(sources_by_item[key]),
                rel_freq=cnt / total_tokens,
                examples=tuple(examples_by_item[key]) if collect_examples else (),
            )
        )
        if limit is not None and len(items) >= limit:
            break
    return items


def extract_collocations(
    records: Iterable[Any],
    *,
    window: int = 2,
    stopwords: Iterable[str] = (),
    lemmatize: Callable[[Sequence[str]], dict[str, str]] | None = None,
    lowercase: bool = True,
    min_len: int = 2,
    min_count: int = 2,
    min_docs: int = 1,
    sort_by: str = "pmi",
    limit: int | None = 100,
    max_examples: int = 3,
) -> list[Collocation]:
    """Extract ranked word/lemma collocations with PMI, t-score, Dice, doc/source counts, and examples.

    `window=2` extracts strictly adjacent bigrams; `window>2` extracts ordered pairs within
    `window - 1` positions (e.g., `window=3` allows 1 intervening word).
    `sort_by` may be `'pmi'`, `'t_score'`, `'dice'`, or `'count'`.
    """
    if window < 2:
        raise ValueError("window must be >= 2.")
    if sort_by not in {"pmi", "t_score", "dice", "count"}:
        raise ValueError("sort_by must be one of 'pmi', 't_score', 'dice', 'count'.")

    stop = {s.casefold() for s in stopwords}
    stream, lemma_map = _iter_tokenized_records(
        records, lowercase=lowercase, min_len=min_len, lemmatize=lemmatize
    )

    unigrams: Counter[str] = Counter()
    bigrams: Counter[tuple[str, str]] = Counter()
    docs_by_pair: dict[tuple[str, str], set[str]] = defaultdict(set)
    sources_by_pair: dict[tuple[str, str], set[str]] = defaultdict(set)
    examples_by_pair: dict[tuple[str, str], list[str]] = defaultdict(list)
    total_tokens = 0
    total_pairs = 0
    collect_examples = max_examples > 0

    for text, doc_id, source, words in stream:
        if lemma_map:
            mapped = [
                (lemma_map.get(w, w).casefold() if lowercase else lemma_map.get(w, w))
                for w in words
            ]
        else:
            mapped = words
        n = len(mapped)
        seen_in_doc: set[tuple[str, str]] | None = set() if collect_examples else None
        for i, w1 in enumerate(mapped):
            unigrams[w1] += 1
            total_tokens += 1
            if w1 in stop or len(w1) < min_len:
                continue
            max_j = min(n, i + window)
            for j in range(i + 1, max_j):
                w2 = mapped[j]
                if w2 in stop or len(w2) < min_len:
                    continue
                pair = (w1, w2)
                bigrams[pair] += 1
                total_pairs += 1
                docs_by_pair[pair].add(doc_id)
                sources_by_pair[pair].add(source)
                if collect_examples and seen_in_doc is not None and pair not in seen_in_doc:
                    seen_in_doc.add(pair)
                    ex = examples_by_pair[pair]
                    if len(ex) < max_examples and text not in ex:
                        ex.append(text)

    if total_tokens == 0 or total_pairs == 0:
        return []

    results: list[Collocation] = []
    for pair, cnt in bigrams.items():
        dc = len(docs_by_pair[pair])
        if cnt < min_count or dc < min_docs:
            continue
        c1 = unigrams[pair[0]]
        c2 = unigrams[pair[1]]
        p12 = cnt / total_pairs
        p1 = c1 / total_tokens
        p2 = c2 / total_tokens
        expected = p1 * p2
        pmi = math.log2(p12 / expected) if expected > 0 else 0.0
        t_score = (cnt - expected * total_pairs) / math.sqrt(cnt) if cnt > 0 else 0.0
        dice = (2.0 * cnt) / (c1 + c2) if (c1 + c2) > 0 else 0.0
        results.append(
            Collocation(
                items=pair,
                count=cnt,
                doc_count=dc,
                source_count=len(sources_by_pair[pair]),
                pmi=round(pmi, 4),
                t_score=round(t_score, 4),
                dice=round(dice, 4),
                examples=tuple(examples_by_pair[pair]) if collect_examples else (),
            )
        )

    results.sort(key=lambda c: (getattr(c, sort_by), c.doc_count, c.count), reverse=True)
    if limit is not None:
        results = results[:limit]
    return results


def iter_sqlite_corpus(
    db_path: str | Path,
    lang: str,
    *,
    unit_level: str = "sentence",
    limit: int | None = None,
) -> Iterable[dict[str, str]]:
    """Stream `(text, doc_id, source_slug)` rows for `lang` from `south_estonian_public.db`."""
    code = variety(lang)
    con = sqlite3.connect(str(Path(db_path).expanduser()))
    con.row_factory = sqlite3.Row
    try:
        sql = "SELECT text, doc_id, source_slug FROM corpus_units WHERE lang = ? AND unit_level = ?"
        params: list[Any] = [code, unit_level]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        for row in con.execute(sql, params):
            yield {"text": row["text"], "doc_id": row["doc_id"], "source_slug": row["source_slug"]}
    finally:
        con.close()
