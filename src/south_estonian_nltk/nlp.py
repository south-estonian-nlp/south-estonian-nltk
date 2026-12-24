from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Any, TypeVar

T = TypeVar("T")

GLOTTAL_TRAILING = re.compile(r"([^\W\d_])['’ʼ´ʔˀ](?=$|[\s.,!?;:)\]}»\"”])", re.UNICODE)
GLOTTAL_TRAILING_WITH_Q = re.compile(r"([^\W\d_])(?:['’ʼ´ʔˀ]|[qQ])(?=$|[\s.,!?;:)\]}»\"”])", re.UNICODE)


def normalize_orthography(text: str, *, glottal: str | None = None, y_to_otilde: bool = False) -> str:
    """Normalize South Estonian text to NFC and optionally harmonize glottal stops or Võro `y`.

    `glottal` may be:
    - `None`: preserve existing glottal stop markers.
    - `'q'`: normalize trailing apostrophe/saltillo/IPA glottal markers to `'q'`.
    - `'ʼ'`: normalize trailing apostrophe/saltillo/IPA/`q` glottal markers to U+02BC (`ʼ`).
    - `''`: strip trailing apostrophe/saltillo/IPA/`q` glottal markers.
    """
    out = unicodedata.normalize("NFC", text)
    if glottal is not None:
        if glottal not in {"q", "ʼ", ""}:
            raise ValueError("glottal must be None, 'q', 'ʼ', or ''.")
        pattern = GLOTTAL_TRAILING if glottal == "q" else GLOTTAL_TRAILING_WITH_Q
        out = pattern.sub(rf"\1{glottal}", out)
    if y_to_otilde:
        out = out.replace("y", "õ").replace("Y", "Õ")
    return out


_DIALECT_STRIP = str.maketrans("", "", "`'ʼ’´+*‿=")
_WORD_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)
_DIALECT_CHUNK_RE = re.compile(r"[^\s.,!?;:()\[\]{}«»\"”]+")
_LNR_TT_RE = re.compile(r"([lnrLNR])tt([aeiouõäöüAEIOUÕÄÖÜ])")
_KK_DIM_RE = re.compile(r"([aeiouõäöüAEIOUÕÄÖÜ])kk([eõ]n[eõ])$")
_SPOKEN_GEMINATE_ENDINGS = (
    ("ss", "s"),
    ("hh", "h"),
    ("ll", "l"),
    ("mm", "m"),
    ("nn", "n"),
    ("rr", "r"),
)


def _clean_dialect_token(token: str, *, target_lang: str | None, collapse_geminates: bool) -> str:
    s = token.translate(_DIALECT_STRIP)
    s = s.replace("y", "õ").replace("Y", "Õ")
    if collapse_geminates and len(s) >= 4:
        low = s.lower()
        for src, dst in _SPOKEN_GEMINATE_ENDINGS:
            if low.endswith(src):
                s = s[:-len(src)] + (dst.upper() if s[-1].isupper() else dst)
                break
        s = _LNR_TT_RE.sub(r"\1t\2", s)
        s = _KK_DIM_RE.sub(r"\1k\2", s)
    if target_lang == "seto":
        if s.endswith(("q", "Q", "ʔ")) and len(s) >= 2:
            s = s[:-1] + "’"
    elif target_lang == "vro":
        if s.endswith("ʔ") and len(s) >= 2:
            s = s[:-1] + "q"
    elif target_lang in {"mulgi", "tartu"}:
        if s.endswith("ʔ") and len(s) >= 2:
            s = s[:-1]
    else:
        s = s.replace("ʔ", "q")
    return s


def normalize_dialect_transcription(
    text: str,
    lang: str | None = None,
    *,
    collapse_geminates: bool = False,
) -> str:
    """Normalize simplified phonetic dialect transcriptions (e.g. Murdekorpus, EKI Kiiker)
    to approximate South Estonian orthography.

    Strips Q3 (`` ` ``), palatalization (`'`, `’`, `ʼ`), compound (`+`), tie-bar (`‿`),
    and uncertainty (`*`, `=`) markers, maps `y → õ`, and harmonizes trailing glottal stops
    for `lang` (`'seto'` → `’`, `'vro'` → `'q'`, `'mulgi'`/`'tartu'` → stripped `ʔ`).
    When `collapse_geminates=True`, also collapses common spoken lengthenings (`majahh → majah`,
    `puhtass → puhtas`, `pantti → panti`).
    """
    out = unicodedata.normalize("NFC", text)
    # Strip transcription markers around/inside words while keeping punctuation & spacing intact
    # First normalize word-like chunks that may contain internal markers (`'`, `` ` ``, `+`, `ʔ`)
    return _DIALECT_CHUNK_RE.sub(
        lambda m: _clean_dialect_token(
            m.group(0), target_lang=lang, collapse_geminates=collapse_geminates
        ),
        out,
    )


class FreqDist(Counter):
    """NLTK-style frequency distribution over tokens."""

    def N(self) -> int:
        """Total number of token occurrences."""
        return sum(self.values())

    def B(self) -> int:
        """Number of distinct token types (bins)."""
        return len(self)

    def freq(self, sample) -> float:
        total = self.N()
        return (self[sample] / total) if total else 0.0

    def hapaxes(self) -> list:
        """Return token types that occur exactly once."""
        return [item for item, count in self.items() if count == 1]

    def max(self):
        """Return the most frequent sample."""
        if not self:
            raise ValueError("A FreqDist must have at least one sample before max is defined.")
        return self.most_common(1)[0][0]

    def tabulate(self, limit: int | None = None) -> None:
        """Print samples and their counts, most frequent first."""
        rows = self.most_common(limit)
        width = max((len(str(sample)) for sample, _ in rows), default=0)
        for sample, count in rows:
            print(f"{sample!s:<{width}} {count:>7}")

    def plot(self, limit: int | None = 30, *, title: str = "", show: bool = True):
        """Plot the most frequent samples. Needs matplotlib, as in NLTK."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError("FreqDist.plot needs matplotlib: pip install matplotlib") from exc
        rows = self.most_common(limit)
        _, ax = plt.subplots()
        ax.plot([str(sample) for sample, _ in rows], [count for _, count in rows])
        ax.set(title=title, xlabel="Samples", ylabel="Counts")
        ax.tick_params(axis="x", rotation=90)
        if show:
            plt.show()
        return ax


def ngrams(
    sequence: Iterable[T],
    n: int,
    pad_left: bool = False,
    pad_right: bool = False,
    left_pad_symbol: Any = None,
    right_pad_symbol: Any = None,
) -> Iterator[tuple[Any, ...]]:
    """Yield contiguous n-grams from `sequence`, optionally padded at the ends as in NLTK."""
    if n < 1:
        raise ValueError("n must be >= 1.")
    left = [left_pad_symbol] * (n - 1) if pad_left else []
    right = [right_pad_symbol] * (n - 1) if pad_right else []
    buf: list[Any] = []
    for item in chain(left, sequence, right):
        buf.append(item)
        if len(buf) == n:
            yield tuple(buf)
            buf.pop(0)


def bigrams(sequence: Iterable[T], **kwargs: Any) -> Iterator[tuple[Any, ...]]:
    """Yield contiguous 2-grams. Takes the padding options of `ngrams`."""
    return ngrams(sequence, 2, **kwargs)


def trigrams(sequence: Iterable[T], **kwargs: Any) -> Iterator[tuple[Any, ...]]:
    """Yield contiguous 3-grams. Takes the padding options of `ngrams`."""
    return ngrams(sequence, 3, **kwargs)


@dataclass(frozen=True, slots=True)
class ConcordanceLine:
    left: str
    match: str
    right: str
    text: str


def concordance(texts: Iterable[str], query: str, *, window: int = 40,
                limit: int = 20, case_sensitive: bool = False) -> list[ConcordanceLine]:
    """Return KWIC concordance lines matching `query` across an iterable of texts."""
    if not query:
        raise ValueError("Provide a non-empty concordance query.")
    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = re.compile(re.escape(query), flags)
    results: list[ConcordanceLine] = []
    for text in texts:
        for hit in pattern.finditer(text):
            left = text[max(0, hit.start() - window):hit.start()]
            right = text[hit.end():hit.end() + window]
            results.append(ConcordanceLine(left=left, match=hit.group(), right=right, text=text))
            if len(results) >= limit:
                return results
    return results


def chrf(hypothesis: str, reference: str, *, max_order: int = 6, beta: float = 2.0) -> float:
    """Compute character n-gram F-score (chrF, 0.0 to 100.0) without external dependencies."""
    hyp = "".join(hypothesis.split())
    ref = "".join(reference.split())
    if not hyp or not ref:
        return 0.0
    total_p = 0.0
    total_r = 0.0
    orders = 0
    for n in range(1, max_order + 1):
        if len(hyp) < n and len(ref) < n:
            continue
        hyp_ng = Counter(hyp[i:i + n] for i in range(max(0, len(hyp) - n + 1)))
        ref_ng = Counter(ref[i:i + n] for i in range(max(0, len(ref) - n + 1)))
        overlap = sum((hyp_ng & ref_ng).values())
        hyp_total = sum(hyp_ng.values())
        ref_total = sum(ref_ng.values())
        total_p += (overlap / hyp_total) if hyp_total else 0.0
        total_r += (overlap / ref_total) if ref_total else 0.0
        orders += 1
    if not orders:
        return 0.0
    avg_p = total_p / orders
    avg_r = total_r / orders
    beta_sq = beta * beta
    denom = beta_sq * avg_p + avg_r
    if denom == 0.0:
        return 0.0
    return 100.0 * (1.0 + beta_sq) * avg_p * avg_r / denom
