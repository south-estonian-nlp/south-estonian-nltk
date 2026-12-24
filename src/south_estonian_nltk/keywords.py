"""Keyword and keyphrase extraction for South Estonian text.

Provides zero-dependency implementations of RAKE, TextRank (with adjacent
keyword phrase merging), and TF-IDF using South Estonian tokenization, sentence
segmentation, and variety-specific stopword lists.
"""
from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .corpus.stopwords import stopwords
from .text import sent_tokenize, span_tokenize, variety


@dataclass(frozen=True, slots=True)
class Keyword:
    """An extracted keyword or keyphrase with its relevance score and count."""

    phrase: str
    score: float
    count: int
    method: str


def _norm(token: str) -> str:
    return unicodedata.normalize("NFC", token).strip().casefold()


def _build_stopwords(
    lang_code: str,
    extra_stopwords: Iterable[str] | None = None,
) -> frozenset[str]:
    base = stopwords.word_set(lang_code)
    if not extra_stopwords:
        return base
    extras = {_norm(w) for w in extra_stopwords if _norm(w)}
    return base | extras


def _content_words(
    text: str,
    stop: frozenset[str],
    *,
    min_char_len: int = 2,
) -> list[str]:
    words: list[str] = []
    for tok in span_tokenize(text, include_punctuation=False):
        if tok.kind != "word":
            continue
        w = _norm(tok.text)
        if len(w) >= min_char_len and w not in stop:
            words.append(w)
    return words


def _extract_keywords_rake(
    text: str,
    lang: str = "vro",
    *,
    top_n: int = 10,
    max_words: int = 3,
    min_char_len: int = 2,
    extra_stopwords: Iterable[str] | None = None,
) -> list[Keyword]:
    """Extract keyphrases using RAKE (Rapid Automatic Keyword Extraction).

    Splits text into candidate phrases on punctuation, non-word tokens, and
    South Estonian stopwords, then scores words by `degree / frequency` and
    phrases by the sum of their constituent word scores.
    """
    lang_code = variety(lang)
    if top_n <= 0 or max_words <= 0 or not text.strip():
        return []

    stop = _build_stopwords(lang_code, extra_stopwords)
    raw_phrases: list[list[str]] = []

    for sent in sent_tokenize(text):
        current: list[str] = []
        for tok in span_tokenize(sent, include_punctuation=True):
            if tok.kind == "word":
                w = _norm(tok.text)
                if len(w) >= min_char_len and w not in stop:
                    current.append(w)
                    continue
            if current:
                raw_phrases.append(current)
                current = []
        if current:
            raw_phrases.append(current)

    if not raw_phrases:
        return []

    # Respect max_words: keep phrases <= max_words directly, and slide windows
    # over longer runs so stopword-free stretches still yield valid candidates.
    candidates: list[tuple[str, ...]] = []
    for phrase in raw_phrases:
        if len(phrase) <= max_words:
            candidates.append(tuple(phrase))
        else:
            for start in range(len(phrase) - max_words + 1):
                candidates.append(tuple(phrase[start : start + max_words]))

    word_freq: Counter[str] = Counter()
    word_degree: Counter[str] = Counter()
    for phrase in candidates:
        degree = len(phrase)
        for w in phrase:
            word_freq[w] += 1
            word_degree[w] += degree

    word_score = {w: word_degree[w] / freq for w, freq in word_freq.items()}

    phrase_counts: Counter[tuple[str, ...]] = Counter(candidates)
    scored: list[Keyword] = []
    for phrase, count in phrase_counts.items():
        score = sum(word_score[w] for w in phrase)
        scored.append(
            Keyword(
                phrase=" ".join(phrase),
                score=score,
                count=count,
                method="rake",
            )
        )

    scored.sort(key=lambda kw: (-kw.score, -kw.count, kw.phrase))
    return scored[:top_n]


def _extract_keywords_textrank(
    text: str,
    lang: str = "vro",
    *,
    top_n: int = 10,
    window: int = 4,
    damping: float = 0.85,
    iterations: int = 30,
    extra_stopwords: Iterable[str] | None = None,
) -> list[Keyword]:
    """Extract keywords and merged keyphrases using graph-based TextRank.

    Builds an undirected co-occurrence graph over non-stopword tokens within a
    sliding window, runs weighted PageRank, and merges adjacent top-ranked
    keywords into multi-word keyphrases.
    """
    lang_code = variety(lang)
    if top_n <= 0 or not text.strip():
        return []
    window = max(window, 2)

    stop = _build_stopwords(lang_code, extra_stopwords)
    graph: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    nodes: set[str] = set()
    word_counts: Counter[str] = Counter()
    sentence_token_streams: list[list[str | None]] = []

    for sent in sent_tokenize(text):
        sent_words: list[str] = []
        stream: list[str | None] = []
        for tok in span_tokenize(sent, include_punctuation=True):
            if tok.kind == "word":
                w = _norm(tok.text)
                if len(w) >= 2 and w not in stop:
                    sent_words.append(w)
                    stream.append(w)
                    nodes.add(w)
                    word_counts[w] += 1
                    continue
            stream.append(None)
        sentence_token_streams.append(stream)

        for i, src in enumerate(sent_words):
            upper = min(len(sent_words), i + window)
            for j in range(i + 1, upper):
                dst = sent_words[j]
                if src != dst:
                    graph[src][dst] += 1.0
                    graph[dst][src] += 1.0

    if not nodes:
        return []

    scores: dict[str, float] = {node: 1.0 for node in nodes}
    out_weights = {node: sum(graph[node].values()) for node in nodes}

    for _ in range(max(1, iterations)):
        next_scores: dict[str, float] = {}
        for node in nodes:
            rank_sum = 0.0
            for neighbor, weight in graph[node].items():
                denom = out_weights[neighbor]
                if denom > 0.0:
                    rank_sum += (weight / denom) * scores[neighbor]
            next_scores[node] = (1.0 - damping) + damping * rank_sum
        scores = next_scores

    ranked_words = sorted(nodes, key=lambda w: (-scores[w], -word_counts[w], w))
    merge_limit = max(top_n, math.ceil(len(nodes) / 3))
    top_set = set(ranked_words[:merge_limit])

    phrase_counts: Counter[tuple[str, ...]] = Counter()
    for stream in sentence_token_streams:
        run: list[str] = []
        for item in stream:
            if item is not None and item in top_set:
                run.append(item)
            else:
                if run:
                    phrase_counts[tuple(run)] += 1
                    run = []
        if run:
            phrase_counts[tuple(run)] += 1

    results: dict[str, Keyword] = {}
    for phrase_tuple, count in phrase_counts.items():
        phrase_str = " ".join(phrase_tuple)
        phrase_score = sum(scores[w] for w in phrase_tuple)
        results[phrase_str] = Keyword(
            phrase=phrase_str,
            score=phrase_score,
            count=count,
            method="textrank",
        )

    # Ensure unmerged ranked words are available if merging reduced the pool below top_n.
    if len(results) < top_n:
        for w in ranked_words:
            if w not in results:
                results[w] = Keyword(
                    phrase=w,
                    score=scores[w],
                    count=word_counts[w],
                    method="textrank",
                )

    ordered = sorted(results.values(), key=lambda kw: (-kw.score, -kw.count, kw.phrase))
    return ordered[:top_n]


def _extract_keywords_tfidf(
    text: str,
    lang: str = "vro",
    *,
    corpus_docs: Iterable[str] | None = None,
    idf: Mapping[str, float] | None = None,
    default_idf: float | str = 1.0,
    top_n: int = 10,
    extra_stopwords: Iterable[str] | None = None,
) -> list[Keyword]:
    """Extract keywords using TF-IDF.

    Uses a caller-provided `idf` mapping if given, otherwise computes smooth IDF
    from `corpus_docs`, and falls back to sentence-level IDF over `text` when
    neither is supplied.
    """
    lang_code = variety(lang)
    if top_n <= 0 or not text.strip():
        return []

    stop = _build_stopwords(lang_code, extra_stopwords)
    words = _content_words(text, stop)
    if not words:
        return []

    counts = Counter(words)
    total_words = len(words)

    idf_scores: dict[str, float] = {}
    if idf is not None:
        if default_idf == "max":
            oov_idf = max((float(v) for v in idf.values()), default=1.0)
        elif isinstance(default_idf, (int, float)):
            oov_idf = float(default_idf)
        else:
            raise ValueError("default_idf must be a float or 'max'.")
        fallback_norm: dict[str, float] | None = None
        for w in counts:
            val = idf.get(w)
            if val is not None:
                idf_scores[w] = float(val)
            else:
                if fallback_norm is None:
                    fallback_norm = {_norm(k): float(v) for k, v in idf.items()}
                idf_scores[w] = fallback_norm.get(w, oov_idf)
    else:
        doc_freq: Counter[str] = Counter()
        doc_count = 0
        if corpus_docs is not None:
            for doc in corpus_docs:
                doc_count += 1
                for term in set(_content_words(doc, stop)):
                    doc_freq[term] += 1

        if doc_count == 0:
            for sent in sent_tokenize(text):
                sent_terms = set(_content_words(sent, stop))
                if sent_terms:
                    doc_count += 1
                    for term in sent_terms:
                        doc_freq[term] += 1

        for w in counts:
            idf_scores[w] = math.log((doc_count + 1) / (doc_freq.get(w, 0) + 1)) + 1.0

    scored = [
        Keyword(
            phrase=w,
            score=(count / total_words) * idf_scores[w],
            count=count,
            method="tfidf",
        )
        for w, count in counts.items()
    ]
    scored.sort(key=lambda kw: (-kw.score, -kw.count, kw.phrase))
    return scored[:top_n]


def extract_keywords(
    text: str,
    lang: str = "vro",
    *,
    method: str = "rake",
    top_n: int = 10,
    **kwargs: Any,
) -> list[Keyword]:
    """Extract keywords using `'rake'`, `'textrank'`, or `'tfidf'`."""
    key = method.strip().casefold()
    if key == "rake":
        return _extract_keywords_rake(text, lang=lang, top_n=top_n, **kwargs)
    if key == "textrank":
        return _extract_keywords_textrank(text, lang=lang, top_n=top_n, **kwargs)
    if key == "tfidf":
        return _extract_keywords_tfidf(text, lang=lang, top_n=top_n, **kwargs)
    raise ValueError(
        f"Unknown keyword extraction method {method!r}. Choose from 'rake', 'textrank', 'tfidf'."
    )
