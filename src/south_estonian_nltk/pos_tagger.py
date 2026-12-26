"""Zero-dependency pure-Python Averaged Perceptron POS tagger for South Estonian.

Supports Võro (``vro``), Seto (``seto``), Mulgi (``mulgi``), and Tartu (``tartu``)
using only the Python 3.11+ standard library, with South Estonian morphological
and phonological features (glottal stop, vowel harmony, negation clitics,
suffixes/prefixes, and variety conditioning). Integrates directly with
:class:`south_estonian_nltk.pipeline.Pipeline` as an :class:`Annotation` backend.
"""
from __future__ import annotations

import gzip
import importlib.resources
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import _packed
from .conllu import ConlluRow, ConlluSentence, format_conllu
from .pipeline import Annotation
from .text import NUMBER, Span, Token, sentence_spans, span_tokenize, variety

_START_TOKENS = ("-START-", "-START2-")
_END_TOKENS = ("-END-", "-END2-")

_GLOTTAL_CHARS = frozenset("'’ʼ´`")
_FRONT_VOWELS = frozenset("äöü")
_BACK_VOWELS = frozenset("aouõy")
_NEUTRAL_VOWELS = frozenset("ei")
_CLITIC_NEG_SUFFIXES = ("-iq", "-i'", "-i’", "-i", "-es", "-s", "-ki", "-gi", "-ka", "-ga")
_UPOS_CORE = frozenset({"NOUN", "VERB", "ADJ", "ADV", "PRON", "AUX"})

_DEFAULT_MODEL_NAME = "pos_tagger.bin"
_PRIVATE_STRING = re.compile(r"@|https?:|www\.|\d{5,}")


@dataclass(frozen=True, slots=True)
class POSToken:
    """A single POS-tagged surface token with exact character offsets."""

    text: str
    upos: str
    span: Span
    confidence: float

    @property
    def start(self) -> int:
        return self.span.start

    @property
    def end(self) -> int:
        return self.span.end


def _normalize_word(word: str) -> str:
    """Normalize orthography while preserving South Estonian vowel and glottal cues."""
    text = unicodedata.normalize("NFC", word).casefold()
    if text and text[-1] in _GLOTTAL_CHARS:
        text = text[:-1] + "q"
    return text


def _has_glottal(word: str) -> bool:
    if not word:
        return False
    lower = word.casefold()
    return lower.endswith("q") or any(ch in _GLOTTAL_CHARS for ch in lower)


def _vowel_harmony_class(lower: str) -> str:
    has_front = False
    has_back = False
    for ch in lower:
        if ch in _FRONT_VOWELS:
            has_front = True
        elif ch in _BACK_VOWELS:
            has_back = True
    if has_front and has_back:
        return "mixed"
    if has_front:
        return "front"
    if has_back:
        return "back"
    return "neutral"


def _clitic_negation_tag(lower: str) -> str:
    if "-" not in lower:
        if lower.endswith(("eiq", "es", "ki", "gi")):
            return "suf:" + lower[-2:]
        return ""
    for suffix in _CLITIC_NEG_SUFFIXES:
        if lower.endswith(suffix):
            return "clitic:" + suffix
    return "hyphen"


def _is_pure_punctuation(token: str) -> bool:
    return bool(token) and all(unicodedata.category(ch).startswith("P") for ch in token)


def _is_pure_number(token: str) -> bool:
    return bool(token) and bool(NUMBER.fullmatch(token)) and any(ch.isdecimal() for ch in token)


def _word_shape(word: str) -> str:
    out: list[str] = []
    prev = ""
    for ch in word:
        if ch.isupper():
            sym = "X"
        elif ch.islower():
            sym = "x"
        elif ch.isdecimal():
            sym = "d"
        else:
            sym = ch
        if sym != prev:
            out.append(sym)
            prev = sym
    return "".join(out[:6])


class AveragedPerceptron:
    """Pure-Python multi-class averaged perceptron classifier."""

    def __init__(self, classes: Iterable[str] = ()) -> None:
        self.weights: dict[str, dict[str, float]] | _packed.PackedWeights = {}
        self.classes: set[str] = set(classes)
        self._sorted_classes: tuple[str, ...] = tuple(sorted(self.classes))
        self._totals: dict[tuple[str, str], float] = defaultdict(float)
        self._tstamps: dict[tuple[str, str], int] = defaultdict(int)
        self.i: int = 0

    def _sync_classes(self) -> None:
        if len(self._sorted_classes) != len(self.classes):
            self._sorted_classes = tuple(sorted(self.classes))

    def score(self, features: Mapping[str, float]) -> dict[str, float]:
        """Compute raw dot-product scores for each class."""
        scores: dict[str, float] = {}
        weights = self.weights
        for feat, value in features.items():
            if not value:
                continue
            f_weights = weights.get(feat)
            if not f_weights:
                continue
            if value == 1.0:
                for label, weight in f_weights.items():
                    scores[label] = scores.get(label, 0.0) + weight
            else:
                for label, weight in f_weights.items():
                    scores[label] = scores.get(label, 0.0) + value * weight
        return scores

    def predict(self, features: Mapping[str, float]) -> str:
        """Return the highest-scoring class label."""
        self._sync_classes()
        if not self._sorted_classes:
            raise ValueError("AveragedPerceptron has no classes.")
        scores = self.score(features)
        best_label = self._sorted_classes[0]
        best_score = scores.get(best_label, 0.0)
        for label in self._sorted_classes[1:]:
            s = scores.get(label, 0.0)
            if s > best_score:
                best_score = s
                best_label = label
        return best_label

    def predict_with_confidence(self, features: Mapping[str, float]) -> tuple[str, float]:
        """Return ``(best_label, softmax_confidence)``."""
        self._sync_classes()
        if not self._sorted_classes:
            raise ValueError("AveragedPerceptron has no classes.")
        scores = self.score(features)
        best_label = self._sorted_classes[0]
        best_score = scores.get(best_label, 0.0)
        for label in self._sorted_classes[1:]:
            s = scores.get(label, 0.0)
            if s > best_score:
                best_score = s
                best_label = label
        denom = 0.0
        for label in self._sorted_classes:
            diff = scores.get(label, 0.0) - best_score
            if diff > -60.0:
                denom += math.exp(diff)
        confidence = 1.0 / denom if denom > 0.0 else 1.0
        return best_label, round(confidence, 4)

    def update(self, truth: str, guess: str, features: Mapping[str, float]) -> None:
        """Update feature weights given ground-truth and predicted labels."""
        self.i += 1
        if truth == guess:
            return
        self.classes.add(truth)
        if guess:
            self.classes.add(guess)
        self._sorted_classes = tuple(sorted(self.classes))
        step = self.i
        totals = self._totals
        tstamps = self._tstamps
        weights = self.weights

        for feat, value in features.items():
            if not value:
                continue
            f_weights = weights.setdefault(feat, {})
            # Update truth class (+value)
            key_t = (feat, truth)
            w_t = f_weights.get(truth, 0.0)
            totals[key_t] += (step - tstamps[key_t]) * w_t
            tstamps[key_t] = step
            f_weights[truth] = w_t + value
            # Update guess class (-value)
            if guess:
                key_g = (feat, guess)
                w_g = f_weights.get(guess, 0.0)
                totals[key_g] += (step - tstamps[key_g]) * w_g
                tstamps[key_g] = step
                f_weights[guess] = w_g - value

    def average_weights(self) -> None:
        """Average weights over all training updates."""
        if self.i <= 0:
            return
        step = self.i
        totals = self._totals
        tstamps = self._tstamps
        new_weights: dict[str, dict[str, float]] = {}
        for feat, f_weights in self.weights.items():
            averaged: dict[str, float] = {}
            for label, weight in f_weights.items():
                key = (feat, label)
                total = totals[key] + (step - tstamps[key]) * weight
                avg = total / float(step)
                if avg != 0.0:
                    averaged[label] = avg
            if averaged:
                new_weights[feat] = averaged
        self.weights = new_weights
        self._totals.clear()
        self._tstamps.clear()

    def prune(self, min_weight: float = 0.05) -> int:
        """Remove weights with ``abs(w) < min_weight``. Returns count removed."""
        removed = 0
        pruned: dict[str, dict[str, float]] = {}
        for feat, f_weights in self.weights.items():
            kept: dict[str, float] = {}
            for label, weight in f_weights.items():
                if abs(weight) >= min_weight:
                    kept[label] = round(weight, 4)
                else:
                    removed += 1
            if kept:
                pruned[feat] = kept
        self.weights = pruned
        return removed

    def to_dict(self) -> dict[str, Any]:
        """Serialize model weights and classes to a JSON-compatible dict."""
        self._sync_classes()
        compact_weights = {
            feat: {label: round(weight, 4) for label, weight in f_weights.items() if weight != 0.0}
            for feat, f_weights in self.weights.items()
        }
        compact_weights = {k: v for k, v in compact_weights.items() if v}
        return {
            "classes": list(self._sorted_classes),
            "weights": compact_weights,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AveragedPerceptron:
        """Deserialize an :class:`AveragedPerceptron` from a dict."""
        model = cls(classes=data.get("classes", ()))
        raw_weights = data.get("weights", {})
        model.weights = {
            str(feat): {str(label): float(w) for label, w in f_weights.items()}
            for feat, f_weights in raw_weights.items()
        }
        model._sync_classes()
        return model


def _extract_features(
    index: int,
    raw_tokens: Sequence[str],
    norm_tokens: Sequence[str],
    lower_tokens: Sequence[str],
    prev_tag: str,
    prev2_tag: str,
    lang: str,
) -> dict[str, float]:
    """Extract South Estonian morphological, phonological, and contextual features."""
    # Padded index: index is 0-based into raw_tokens; padded arrays have 2 start tokens.
    p = index + 2
    raw = raw_tokens[index]
    word = norm_tokens[p]
    lower = lower_tokens[p]
    prev_word = norm_tokens[p - 1]
    prev2_word = norm_tokens[p - 2]
    next_word = norm_tokens[p + 1]
    next2_word = norm_tokens[p + 2]

    feats: dict[str, float] = {
        "bias": 1.0,
        f"w={word}": 1.0,
        f"l={lower}": 1.0,
        f"lang={lang}": 1.0,
        f"lw={lang}|{word}": 1.0,
        # Suffixes (-1, -2, -3, -4)
        f"s1={word[-1:]}": 1.0,
        f"s2={word[-2:]}": 1.0,
        f"s3={word[-3:]}": 1.0,
        f"s4={word[-4:]}": 1.0,
        # Prefixes (1, 2, 3)
        f"p1={word[:1]}": 1.0,
        f"p2={word[:2]}": 1.0,
        f"p3={word[:3]}": 1.0,
        # Contextual words & suffixes
        f"pw={prev_word}": 1.0,
        f"ps3={prev_word[-3:]}": 1.0,
        f"p2w={prev2_word}": 1.0,
        f"nw={next_word}": 1.0,
        f"ns3={next_word[-3:]}": 1.0,
        f"n2w={next2_word}": 1.0,
        # Tag history
        f"pt={prev_tag}": 1.0,
        f"p2t={prev2_tag}": 1.0,
        f"pt2={prev2_tag}+{prev_tag}": 1.0,
        f"ptw={prev_tag}+{word}": 1.0,
        f"ptpw={prev_tag}+{prev_word}": 1.0,
        f"ptnw={prev_tag}+{next_word}": 1.0,
        f"ptl={lang}|{prev_tag}": 1.0,
        # South Estonian phonology & morphology
        f"vh={_vowel_harmony_class(lower)}": 1.0,
        f"sh={_word_shape(raw)}": 1.0,
    }

    if _has_glottal(raw):
        feats["glottal=1"] = 1.0
        feats[f"glottal_s2={word[-2:]}"] = 1.0

    clitic = _clitic_negation_tag(lower)
    if clitic:
        feats[f"clitic={clitic}"] = 1.0

    if raw[:1].isupper():
        feats["cap=init" if index == 0 else "cap=mid"] = 1.0
    if raw.isupper() and len(raw) > 1:
        feats["all_upper=1"] = 1.0
    if any(ch.isdecimal() for ch in raw):
        feats["has_digit=1"] = 1.0
        if raw.isdecimal():
            feats["is_digit=1"] = 1.0
    if _is_pure_punctuation(raw):
        feats["is_punct=1"] = 1.0
    if "-" in raw:
        feats["has_hyphen=1"] = 1.0
    if len(word) <= 2:
        feats[f"short={len(word)}"] = 1.0

    return feats


def _unpack_training_sentences(
    sentences: Iterable[Any],
    default_lang: str = "vro",
) -> list[tuple[str, list[tuple[str, str]]]]:
    """Normalize input sentences into ``[(lang, [(word, tag), ...]), ...]``."""
    unpacked: list[tuple[str, list[tuple[str, str]]]] = []
    for item in sentences:
        if (
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], str)
            and not isinstance(item[1], str)
        ):
            lang = variety(item[0])
            pairs = [(str(w), str(t)) for w, t in item[1]]
        else:
            lang = variety(default_lang)
            pairs = [(str(w), str(t)) for w, t in item]
        if pairs:
            unpacked.append((lang, pairs))
    return unpacked


class POSTagger:
    """Zero-dependency Averaged Perceptron POS tagger for South Estonian."""

    def __init__(
        self,
        model: AveragedPerceptron,
        tagdict: dict[str, str] | None = None,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.tagdict: dict[str, str] = dict(tagdict) if tagdict else {}
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}
        self._is_ud_upos = bool(_UPOS_CORE.intersection(self.model.classes))

    def _tag_sentence_with_confidence(
        self,
        tokens: Sequence[str],
        lang: str,
    ) -> list[tuple[str, str, float]]:
        if not tokens:
            return []
        norm_lang = variety(lang)
        norm_tokens = [*_START_TOKENS, *(_normalize_word(t) for t in tokens), *_END_TOKENS]
        lower_tokens = [*_START_TOKENS, *(t.casefold() for t in tokens), *_END_TOKENS]

        prev_tag, prev2_tag = _START_TOKENS[0], _START_TOKENS[1]
        results: list[tuple[str, str, float]] = []
        tagdict = self.tagdict
        model = self.model
        is_ud = self._is_ud_upos

        for i, raw in enumerate(tokens):
            norm = norm_tokens[i + 2]
            tag = tagdict.get(norm)
            if tag is not None:
                confidence = 1.0
            elif is_ud and _is_pure_punctuation(raw):
                tag = "PUNCT"
                confidence = 1.0
            elif is_ud and _is_pure_number(raw) and "NUM" in model.classes:
                tag = "NUM"
                confidence = 1.0
            else:
                feats = _extract_features(
                    i, tokens, norm_tokens, lower_tokens, prev_tag, prev2_tag, norm_lang
                )
                tag, confidence = model.predict_with_confidence(feats)
            results.append((raw, tag, confidence))
            prev2_tag = prev_tag
            prev_tag = tag
        return results


    def tag(self, text_or_tokens: str | Sequence[str], lang: str = "vro") -> list[tuple[str, str]]:
        """Tag a text, or one tokenized sentence, and return ``[(word, upos), ...]``."""
        if isinstance(text_or_tokens, str):
            return [(t.text, t.upos) for t in self.tag_spans(text_or_tokens, lang=lang)]
        return [(tok, tag) for tok, tag, _ in self._tag_sentence_with_confidence(text_or_tokens, lang)]

    def tag_spans(self, text: str, lang: str = "vro") -> list[POSToken]:
        """Like :meth:`tag`, but keep character offsets and confidence for each token."""
        if not text or not text.strip():
            return []
        norm_lang = variety(lang)
        all_tokens = span_tokenize(text)
        if not all_tokens:
            return []
        spans = sentence_spans(text, all_tokens)

        tok_iter = iter(all_tokens)
        current = next(tok_iter, None)
        tagged: list[POSToken] = []
        for sent_span in spans:
            bucket: list[Token] = []
            while current is not None and current.start < sent_span.end:
                bucket.append(current)
                current = next(tok_iter, None)
            if not bucket:
                continue
            preds = self._tag_sentence_with_confidence([t.text for t in bucket], norm_lang)
            for token, (_, upos, conf) in zip(bucket, preds):
                tagged.append(POSToken(token.text, upos, token.span, conf))
        # Handle any trailing tokens outside spans (defensive)
        if current is not None:
            trailing: list[Token] = [current, *tok_iter]
            preds = self._tag_sentence_with_confidence([t.text for t in trailing], norm_lang)
            for token, (_, upos, conf) in zip(trailing, preds):
                tagged.append(POSToken(token.text, upos, token.span, conf))
        return tagged

    def __call__(self, text: str, lang: str = "vro") -> Annotation:
        """Pipeline ``Backend`` interface returning CoNLL-U ``Annotation`` with UPOS tags."""
        if not text or not text.strip():
            return Annotation()
        norm_lang = variety(lang)
        all_tokens = span_tokenize(text)
        if not all_tokens:
            return Annotation()
        spans = sentence_spans(text, all_tokens)

        tok_iter = iter(all_tokens)
        current = next(tok_iter, None)
        conllu_sentences: list[ConlluSentence] = []
        sent_idx = 0
        for sent_span in spans:
            bucket: list[Token] = []
            while current is not None and current.start < sent_span.end:
                bucket.append(current)
                current = next(tok_iter, None)
            if not bucket:
                continue
            sent_idx += 1
            preds = self._tag_sentence_with_confidence([t.text for t in bucket], norm_lang)
            rows: list[ConlluRow] = []
            for num, (token, (_, upos, _)) in enumerate(zip(bucket, preds), 1):
                misc = f"TokenRange={token.start}:{token.end}"
                if num < len(bucket) and bucket[num].start == token.end:
                    misc += "|SpaceAfter=No"
                rows.append(ConlluRow(str(num), token.text, "_", upos, misc=misc))
            line = sent_span.extract(text).replace("\r", " ").replace("\n", " ").replace("\t", " ")
            conllu_sentences.append(
                ConlluSentence((f"# sent_id = {sent_idx}", f"# text = {line}"), tuple(rows))
            )
        if not conllu_sentences:
            return Annotation()
        return Annotation(conllu=format_conllu(conllu_sentences))

    @classmethod
    def train(
        cls,
        sentences: Iterable[Any],
        *,
        epochs: int = 5,
        seed: int = 42,
        min_weight: float = 0.05,
        freq_thresh: int = 20,
        ambiguity_thresh: float = 0.97,
    ) -> POSTagger:
        """Train an Averaged Perceptron POS tagger.

        ``sentences`` may be either an iterable of ``[(word, tag), ...]`` sentences
        or an iterable of ``(lang, [(word, tag), ...])`` pairs for multi-variety
        training.
        """
        data = _unpack_training_sentences(sentences)
        if not data:
            raise ValueError("Cannot train POSTagger on an empty dataset.")

        counts: dict[str, Counter[str]] = defaultdict(Counter)
        classes: set[str] = set()
        for _, pairs in data:
            for word, tag in pairs:
                counts[_normalize_word(word)][tag] += 1
                classes.add(tag)

        tagdict: dict[str, str] = {}
        if freq_thresh > 0:
            for norm_word, tag_counts in counts.items():
                top_tag, top_freq = tag_counts.most_common(1)[0]
                total = sum(tag_counts.values())
                if total >= freq_thresh and (top_freq / total) >= ambiguity_thresh:
                    tagdict[norm_word] = top_tag

        model = AveragedPerceptron(classes=classes)
        rng = random.Random(seed)
        indices = list(range(len(data)))

        for _ in range(epochs):
            rng.shuffle(indices)
            for idx in indices:
                lang, pairs = data[idx]
                raw_tokens = [w for w, _ in pairs]
                norm_tokens = [*_START_TOKENS, *(_normalize_word(w) for w in raw_tokens), *_END_TOKENS]
                lower_tokens = [*_START_TOKENS, *(w.casefold() for w in raw_tokens), *_END_TOKENS]
                prev_tag, prev2_tag = _START_TOKENS[0], _START_TOKENS[1]
                for i, (_, truth) in enumerate(pairs):
                    norm = norm_tokens[i + 2]
                    guess = tagdict.get(norm)
                    if guess is None:
                        feats = _extract_features(
                            i, raw_tokens, norm_tokens, lower_tokens, prev_tag, prev2_tag, lang
                        )
                        guess = model.predict(feats)
                        model.update(truth, guess, feats)
                    prev2_tag = prev_tag
                    prev_tag = guess

        model.average_weights()
        if min_weight > 0.0:
            model.prune(min_weight=min_weight)

        # Web text holds addresses and phone numbers; none of them may end up in a saved model.
        model.weights = {f: w for f, w in model.weights.items() if not _PRIVATE_STRING.search(f)}
        tagdict = {w: t for w, t in tagdict.items() if not _PRIVATE_STRING.search(w)}

        varieties = sorted({lang for lang, _ in data})
        metadata = {
            "version": 1,
            "epochs": epochs,
            "seed": seed,
            "min_weight": min_weight,
            "varieties": varieties,
            "train_sentences": len(data),
            "train_tokens": sum(len(pairs) for _, pairs in data),
        }
        return cls(model, tagdict, metadata=metadata)

    def evaluate(
        self,
        sentences: Iterable[Any],
        *,
        lang: str = "vro",
    ) -> dict[str, float]:
        """Evaluate token-level and sentence-level accuracy on tagged sentences."""
        data = _unpack_training_sentences(sentences, default_lang=lang)
        total_tokens = 0
        correct_tokens = 0
        total_sentences = 0
        correct_sentences = 0

        for sent_lang, pairs in data:
            words = [w for w, _ in pairs]
            gold = [t for _, t in pairs]
            preds = [t for _, t in self.tag(words, lang=sent_lang)]
            total_sentences += 1
            sent_ok = True
            for g, p in zip(gold, preds):
                total_tokens += 1
                if g == p:
                    correct_tokens += 1
                else:
                    sent_ok = False
            if sent_ok:
                correct_sentences += 1

        return {
            "token_accuracy": correct_tokens / total_tokens if total_tokens else 0.0,
            "sentence_accuracy": correct_sentences / total_sentences if total_sentences else 0.0,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata,
            "tagdict": self.tagdict,
            "model": self.model.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> POSTagger:
        model = AveragedPerceptron.from_dict(data["model"])
        tagdict = {str(k): str(v) for k, v in data.get("tagdict", {}).items()}
        metadata = dict(data.get("metadata", {}))
        return cls(model, tagdict, metadata=metadata)

    def save(self, path: str | Path) -> Path:
        """Save the tagger to a ``.json`` or ``.json.gz`` file, or to a ``.bin`` file, which loads much faster."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix == ".bin":
            model = self.model.to_dict()
            _packed.write(target, model["classes"], model["weights"],
                          {"metadata": self.metadata, "tagdict": self.tagdict})
            return target
        payload = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))
        if target.suffix == ".gz" or target.name.endswith(".json.gz"):
            with gzip.open(target, "wt", encoding="utf-8", compresslevel=9) as fh:
                fh.write(payload)
        else:
            target.write_text(payload, encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> POSTagger:
        """Load a tagger from a ``.json``, ``.json.gz`` or ``.bin`` file."""
        source = Path(path)
        if source.suffix == ".bin":
            head, weights = _packed.read(source.read_bytes())
            model = AveragedPerceptron(head["classes"])
            model.weights = weights
            return cls(model, head["tagdict"], metadata=head["metadata"])
        if source.suffix == ".gz" or source.name.endswith(".json.gz"):
            with gzip.open(source, "rt", encoding="utf-8") as fh:
                data = json.load(fh)
        else:
            data = json.loads(source.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    @lru_cache(maxsize=1)
    def default(cls) -> POSTagger:
        """Load the bundled South Estonian POS tagger model (cached)."""
        local_path = Path(__file__).parent / "data" / _DEFAULT_MODEL_NAME
        if local_path.is_file():
            return cls.load(local_path)
        resource = importlib.resources.files("south_estonian_nltk").joinpath("data", _DEFAULT_MODEL_NAME)
        with importlib.resources.as_file(resource) as path:
            return cls.load(path)


def pos_tag(
    text_or_tokens: str | Sequence[str],
    lang: str = "vro",
    *,
    tagger: POSTagger | None = None,
) -> list[tuple[str, str]]:
    """Tag a text or a list of tokens and return ``[(word, upos), ...]``, as ``nltk.pos_tag`` does."""
    return (tagger or POSTagger.default()).tag(text_or_tokens, lang=lang)
