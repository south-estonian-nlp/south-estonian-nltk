"""Neural tagging, parsing, names, word senses and spelling. Needs the ``[neural]`` extra."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .conllu import ConlluRow, ConlluSentence, format_conllu
from .giella import ResourceUnavailable
from .pipeline import Annotation, Document, Entity
from .pos_tagger import POSToken
from .proofing import Speller
from .text import Span, sentence_spans, span_tokenize, variety

if TYPE_CHECKING:
    from .corpus.wordnet import Synset

_FILES = ("config.json", "tokenizer.json", "model.safetensors")
_LANGS = ("vro", "seto", "mulgi")
_WORDNET_POS = {"NOUN": "n", "PROPN": "n", "VERB": "v", "AUX": "v", "ADJ": "a", "ADV": "b"}
_LETTERS = re.compile(r"[^\W\d_]")


class NeuralTagger:
    """Tag words, lemmas, names and dependencies with the South Estonian EstRoBERTa model.

    Works wherever a :class:`POSTagger` does, for example ``pos_tag(text, tagger=tagger)``.
    ``model_dir`` is a folder holding the model; :meth:`from_hub` downloads it.
    """

    def __init__(self, model_dir: str | Path, *, device: str = "cpu"):
        self.model_dir = Path(model_dir).expanduser()
        self.device = device
        self._net: Any = None
        self._last: tuple[Any, Any] = (None, None)

    @classmethod
    def from_hub(cls, *, token: str | None = None, repo_id: str | None = None, device: str = "cpu") -> NeuralTagger:
        """Load the published model, downloading it (about 260 MB) the first time."""
        from .hub import resolve_resource
        for name in _FILES:
            path = resolve_resource("neural", filename=name, token=token, repo_id=repo_id, auto_download=True)
        return cls(path.parent, device=device)

    @classmethod
    def default(cls) -> NeuralTagger:
        """Return the published model on the CPU, loaded once."""
        return _default_tagger()

    @property
    def network(self):
        """The PyTorch model."""
        if self._net is None:
            missing = [name for name in _FILES if not (self.model_dir / name).is_file()]
            if missing:
                raise ResourceUnavailable(f"No {missing[0]} in {self.model_dir}. Use NeuralTagger.from_hub().")
            try:
                from ._encoder import Encoder
                self._net = Encoder.load(self.model_dir, self.device)
            except ImportError as exc:
                raise ResourceUnavailable("Install south-estonian-nltk[neural] to use the neural tools.") from exc
        return self._net

    def _rows(self, sentences: list[list[str]], lang: str) -> list[list[dict[str, Any]]]:
        return self.network.tag(sentences, lang if lang in _LANGS else None)

    def _analyse(self, text: str, lang: str):
        """Return (sentence span, its tokens, one row per token) for each sentence."""
        key = text, variety(lang)
        if self._last[0] != key:
            tokens = span_tokenize(text)
            groups = [(span, [t for t in tokens if span.start <= t.start < span.end])
                      for span in sentence_spans(text, tokens)]
            groups = [(span, bucket) for span, bucket in groups if bucket]
            rows = self._rows([[t.text for t in bucket] for _, bucket in groups], key[1]) if groups else []
            self._last = key, [(*group, row) for group, row in zip(groups, rows)]
        return self._last[1]

    def tag(self, text: str | Sequence[str] | Document, lang: str = "vro"):
        """Tag a text or one tokenized sentence and return ``[(word, upos), ...]``, as NLTK taggers do.

        A :class:`Document` gets the layers ``pos``, ``ner`` and ``syntax`` and is returned,
        as EstNLTK taggers do.
        """
        if isinstance(text, Document):
            return text.tag_layer("pos", "ner", "syntax", tagger=self)
        if isinstance(text, str):
            return [(t.text, t.upos) for t in self.tag_spans(text, lang)]
        return [(row["form"], row["upos"]) for row in self._rows([list(text)], variety(lang))[0]] if text else []

    def tag_spans(self, text: str, lang: str = "vro") -> list[POSToken]:
        """Like :meth:`tag`, but keep character offsets and confidence for each token."""
        return [POSToken(token.text, row["upos"], token.span, row["confidence"])
                for _, tokens, rows in self._analyse(text, lang) for token, row in zip(tokens, rows)]

    def lemmatize(self, text: str, lang: str = "vro") -> list[tuple[str, str]]:
        """Return ``[(word, lemma), ...]``. The lemma depends on ``lang`` and on the sentence."""
        return [(row["form"], row["lemma"]) for *_, rows in self._analyse(text, lang) for row in rows]

    def extract(self, text: str, lang: str = "vro") -> list[Entity]:
        """Return the names in a text, labelled PER, LOC, ORG or MISC."""
        found: list[Entity] = []
        for _, tokens, rows in self._analyse(text, lang):
            start = end = 0
            label = ""
            for token, name in [*zip(tokens, (row["name"] for row in rows)), (None, "O")]:
                kind = name[2:]
                if label and token and name.startswith("I-") and kind == label:
                    end = token.end
                    continue
                if label:
                    found.append(Entity(label, Span(start, end), text[start:end]))
                label = kind
                if token and kind:
                    start, end = token.start, token.end
        return found

    def __call__(self, text: str, lang: str = "vro") -> Annotation:
        """``Pipeline`` backend: ``Pipeline("seto", annotation=tagger)``."""
        sentences = []
        for index, (span, tokens, rows) in enumerate(self._analyse(text, lang), 1):
            lines = []
            for i, (token, row) in enumerate(zip(tokens, rows)):
                misc = f"TokenRange={token.start}:{token.end}"
                if i + 1 < len(tokens) and tokens[i + 1].start == token.end:
                    misc += "|SpaceAfter=No"
                lines.append(ConlluRow(str(i + 1), token.text, row["lemma"], row["upos"], "_", row["feats"],
                                       str(row["head"]), row["deprel"], misc=misc))
            line = re.sub(r"\s", " ", span.extract(text))
            sentences.append(ConlluSentence((f"# sent_id = {index}", f"# text = {line}"), tuple(lines)))
        return Annotation(format_conllu(sentences) if sentences else None, tuple(self.extract(text, lang)))


@lru_cache(maxsize=1)
def _default_tagger() -> NeuralTagger:
    return NeuralTagger.from_hub()


def word_sense(context_sentence: str | Iterable[str], ambiguous_word: str, lang: str = "vro", *,
               pos: str | None = None, synsets: Iterable[Synset] | None = None,
               lemma: str | None = None, tagger: NeuralTagger | None = None) -> Synset | None:
    """Return the synset that fits a word in its sentence, as ``nltk.wsd.lesk`` does.

    ``ambiguous_word`` is the word as written in the sentence. Without ``synsets`` the choices
    are the WordNet senses of its lemma that come from dictionaries. Give ``lemma`` if you know
    it, because the tagger can get it wrong. Returns ``None`` when WordNet has no sense.
    """
    text = context_sentence if isinstance(context_sentence, str) else " ".join(context_sentence)
    tagger, lang = tagger or NeuralTagger.default(), variety(lang)
    start = _find_word(text, ambiguous_word)
    end = start + len(ambiguous_word)
    row = next(row for _, tokens, rows in tagger._analyse(text, lang)
               for token, row in zip(tokens, rows) if token.start <= start < token.end)
    names = [lemma] if lemma else [row["lemma"], ambiguous_word]
    if synsets is None:
        lemma, choices = _senses(names, lang, (pos,) if pos else (_WORDNET_POS.get(row["upos"]), None))
    else:
        lemma, choices = names[0], [s for s in synsets if not pos or s.pos == pos]
    defined = [s for s in choices if s.definitions.get("et")]  # the model reads Estonian definitions
    if len(defined) < 2:
        return (defined or choices or [None])[0]
    scores = tagger.network.sense_scores(text, start, end, lemma, [s.definitions["et"] for s in defined])
    return defined[max(range(len(defined)), key=scores.__getitem__)]


def _find_word(text: str, word: str) -> int:
    """Return where a word starts in a text, preferring a whole word."""
    for pattern in (rf"(?<!\w){re.escape(word)}(?!\w)", re.escape(word)):
        match = re.search(pattern, text, re.IGNORECASE) if word.strip() else None
        if match:
            return match.start() + len(word) - len(word.lstrip())
    raise ValueError(f"{word!r} is not in the sentence.")


def _plain(lemma: str) -> str:
    """Spelling without case, palatalisation marks and the final glottal stop."""
    lemma = unicodedata.normalize("NFC", unicodedata.normalize("NFD", lemma.casefold()).replace("\u0301", ""))
    return re.sub("['’ʼ´`]", "", lemma).rstrip("q")


@lru_cache(maxsize=len(_LANGS))
def _spellings(lang: str) -> dict[str, list[str]]:
    """WordNet lemmas of a variety by their plain spelling."""
    from .corpus import wordnet
    found: dict[str, list[str]] = {}
    for lemma in wordnet.all_lemmas(lang):
        found.setdefault(_plain(lemma), []).append(lemma)
    return found


def _senses(names: Iterable[str], lang: str, kinds: Iterable[str | None]) -> tuple[str, list[Synset]]:
    """Return the first name that WordNet knows and its senses, dictionary senses before others."""
    from .corpus import wordnet
    names, kinds = list(names), list(dict.fromkeys(kinds))
    for dictionary_only in (True, False):
        for name in names:
            for kind in kinds:
                found = {}
                for lemma in _spellings(lang).get(_plain(name), ()):
                    for synset in wordnet.synsets(lemma, lang, pos=kind):
                        listed = any(item.lemma == lemma and item.source and item.source != "corpus-attested"
                                     for item in synset.lemmas())
                        if listed or not dictionary_only:
                            found[synset.id] = synset
                if found:
                    return name, list(found.values())
    return names[0], []


@dataclass(frozen=True, slots=True)
class SpellingFix:
    """A word that looks misspelt, with corrections, best first."""

    text: str
    span: Span
    suggestions: tuple[str, ...]
    confidence: float


def correct_spelling(text: str, lang: str = "vro", *, min_confidence: float = 0.5,
                     speller: Speller | None = None, tagger: NeuralTagger | None = None) -> list[SpellingFix]:
    """Find words that look misspelt in their sentence and rank corrections for them.

    The corrections come from the GiellaLT speller, downloaded the first time. Raise
    ``min_confidence`` for fewer false alarms.
    """
    tagger, lang = tagger or NeuralTagger.default(), variety(lang)
    if speller is None and lang in _LANGS:
        speller = _default_speller()
    found = []
    for sentence in sentence_spans(text, span_tokenize(text)):
        line = sentence.extract(text)
        flagged = [(start, end, p) for start, end, p in tagger.network.misspelt(line)
                   if p >= min_confidence and _LETTERS.match(line[start:end])]
        for start, end, p in flagged:
            word = line[start:end]
            options = _corrections(word, lang, speller) if speller and lang in speller.langs() else []
            if options:
                scores = tagger.network.rank_spellings(line, start, end, [word, *options])
                order = sorted(range(len(scores)), key=lambda i: -scores[i])
                if order[0] == 0:  # the word as written fits best
                    continue
                options = [options[i - 1] for i in order if i]
            found.append(SpellingFix(word, Span(sentence.start + start, sentence.start + end), tuple(options), p))
    return found


@lru_cache(maxsize=1)
def _default_speller() -> Speller:
    try:
        return Speller.from_env()
    except ResourceUnavailable:
        pass
    return Speller.from_hub()


def _corrections(word: str, lang: str, speller: Speller) -> list[str]:
    options = list(speller.suggest(word, lang, max_suggestions=8))
    halves = [(word[:i], word[i:]) for i in range(2, len(word) - 1)]
    if halves:  # two words written together
        known = speller.check_many({part for pair in halves for part in pair}, lang, max_suggestions=0)
        pairs = [pair for pair in halves if known[pair[0]].correct and known[pair[1]].correct]
        options += [" ".join(pair) for pair in sorted(pairs, key=lambda pair: -min(map(len, pair)))[:3]]
    return [option for option in dict.fromkeys(options) if option != word]
