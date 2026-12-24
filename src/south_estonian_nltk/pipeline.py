from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Protocol

from .conllu import ConlluRow, ConlluSentence, format_conllu, parse_conllu
from .giella import Analysis
from .text import Span, Token, paragraphs, sentence_spans, span_tokenize, variety

if TYPE_CHECKING:
    from .clauses import Clause, Phrase, VerbChain
    from .pos_tagger import POSToken
    from .sentiment import SentimentScore


# Giella word classes, used in CoNLL-U output when no POS tagger ran.
_GIELLA_UPOS = {"N": "NOUN", "V": "VERB", "A": "ADJ", "Adv": "ADV", "Pron": "PRON", "Num": "NUM",
                "Po": "ADP", "Pr": "ADP", "CC": "CCONJ", "CS": "SCONJ", "Interj": "INTJ", "Pcle": "PART"}

_BASE_LAYERS = ("words", "tokens", "sentences", "paragraphs")

_LAYER_ALIASES: dict[str, str] = {
    **{name: name for name in _BASE_LAYERS},
    "morph_analysis": "morph_analysis",
    "analyses": "morph_analysis",
    "pos": "pos",
    "pos_tags": "pos",
    "ner": "ner",
    "entities": "ner",
    "rule_entities": "rule_entities",
    "clauses": "clauses",
    "verb_chains": "verb_chains",
    "phrases": "phrases",
    "sentiment": "sentiment",
    "syntax": "syntax",
}


def _merge_entities(entities: Iterable[Entity]) -> tuple[Entity, ...]:
    """Deduplicate and order entities deterministically by span start (longest first)."""
    seen: set[tuple[int, int, str]] = set()
    ordered = sorted(entities, key=lambda e: (e.span.start, -e.span.end, e.label))
    merged: list[Entity] = []
    for ent in ordered:
        key = (ent.span.start, ent.span.end, ent.label)
        if key not in seen:
            seen.add(key)
            merged.append(ent)
    return tuple(merged)


@dataclass(frozen=True, slots=True)
class Entity:
    label: str
    span: Span
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def start(self) -> int:
        return self.span.start

    @property
    def end(self) -> int:
        return self.span.end


@dataclass(frozen=True, slots=True)
class Annotation:
    conllu: str | None = None
    entities: tuple[Entity, ...] = ()


class Backend(Protocol):
    def __call__(self, text: str, lang: str) -> Annotation: ...


class Analyzer(Protocol):
    def analyze_many(self, words: Iterable[str], lang: str) -> dict[str, tuple[Analysis, ...]]: ...


@dataclass(frozen=True, slots=True)
class Sentence:
    span: Span
    tokens: tuple[Token, ...]


class Layer(list):
    """The items of one annotation layer. ``layer.text`` lists their surface strings, as in EstNLTK."""

    @property
    def text(self) -> list[str]:
        return [item.text for item in self]


@dataclass(slots=True)
class Document:
    text: str
    lang: str
    paragraphs: tuple[Span, ...]
    sentences: tuple[Sentence, ...]
    analyses: dict[str, tuple[Analysis, ...]] = field(default_factory=dict)
    syntax: tuple[ConlluSentence, ...] | None = None
    entities: tuple[Entity, ...] = ()
    findings: tuple[dict[str, Any], ...] = ()
    pos_tags: tuple[POSToken, ...] = ()
    clauses: tuple[Clause, ...] = ()
    verb_chains: tuple[VerbChain, ...] = ()
    phrases: tuple[Phrase, ...] = ()
    sentiment: SentimentScore | None = None

    @classmethod
    def from_text(cls, text: str, lang: str = "vro", **pipeline_kwargs: Any) -> Document:
        """Build a Document directly from any string (a single word, sentence, or full text)."""
        return Pipeline(lang, **pipeline_kwargs)(text)

    @property
    def tokens(self) -> tuple[Token, ...]:
        return tuple(token for sentence in self.sentences for token in sentence.tokens)

    @property
    def words(self) -> tuple[str, ...]:
        """Surface strings of all tokens, punctuation included, as in NLTK and EstNLTK."""
        return tuple(token.text for token in self.tokens)

    @property
    def sents(self) -> tuple[str, ...]:
        """Surface strings for all segmented sentences."""
        return tuple(sentence.span.extract(self.text) for sentence in self.sentences)

    @property
    def lemmas(self) -> tuple[str, ...]:
        """Best available lemma per token: GiellaLT analysis, then the syntax layer, then the word itself."""
        parsed = {item.start: item.lemma for item in self._syntax_layer() if item.lemma != "_"}
        out: list[str] = []
        for token in self.tokens:
            readings = self.analyses.get(token.text, ())
            out.append(readings[0].lemma if readings else parsed.get(token.start, token.text))
        return tuple(out)

    @property
    def layers(self) -> tuple[str, ...]:
        """Return the names of populated annotation layers on this Document."""
        active = ["paragraphs", "sentences", "tokens"]
        if self.analyses:
            active.append("analyses")
        if self.pos_tags:
            active.append("pos_tags")
        if self.syntax is not None:
            active.append("syntax")
        if self.entities:
            active.append("entities")
        if self.clauses:
            active.append("clauses")
        if self.verb_chains:
            active.append("verb_chains")
        if self.phrases:
            active.append("phrases")
        if self.sentiment is not None:
            active.append("sentiment")
        if self.findings:
            active.append("findings")
        return tuple(active)

    def __repr__(self) -> str:
        text = self.text if len(self.text) <= 60 else self.text[:57] + "..."
        return f"Document({text!r}, lang={self.lang!r}, layers={list(self.layers)})"

    def __getitem__(self, name: str) -> Layer:
        """Return a layer by name, e.g. ``doc["words"]`` or ``doc["ner"]``."""
        key = _LAYER_ALIASES.get(name)
        if key in ("words", "tokens"):
            return Layer(self.tokens)
        if key in ("sentences", "paragraphs"):
            spans = [s.span for s in self.sentences] if key == "sentences" else self.paragraphs
            return Layer(Token(s.extract(self.text), s, key) for s in spans)
        if key == "morph_analysis" and self.analyses:
            return Layer(
                SimpleNamespace(text=t.text, start=t.start, end=t.end,
                                analyses=self.analyses.get(t.text, ()),
                                lemma=next((a.lemma for a in self.analyses.get(t.text, ())), t.text))
                for t in self.tokens
            )
        if key == "syntax" and self.syntax is not None:
            return self._syntax_layer()
        tagged = {"pos": self.pos_tags, "ner": self.entities, "rule_entities": self.entities,
                  "clauses": self.clauses, "verb_chains": self.verb_chains, "phrases": self.phrases}
        if tagged.get(key):
            return Layer(tagged[key])
        raise KeyError(f"No {name!r} layer. Add it with doc.tag_layer({name!r}).")

    def _syntax_layer(self) -> Layer:
        """One item per word, with the attribute names of EstNLTK's syntax layers."""
        layer, cursor = Layer(), 0
        for sentence in self.syntax or ():
            items = {}
            for row in sentence.rows:
                if not row.id.isdigit():
                    continue
                offsets = re.search(r"TokenRange=(\d+):(\d+)", row.misc)
                start = int(offsets[1]) if offsets else self.text.find(row.form, cursor)
                if start < 0:
                    raise ValueError(f"Syntax word {row.form!r} is not in the text.")
                cursor = int(offsets[2]) if offsets else start + len(row.form)
                feats = dict(part.split("=", 1) for part in row.feats.split("|") if "=" in part)
                items[row.id] = SimpleNamespace(
                    text=self.text[start:cursor], start=start, end=cursor, id=int(row.id), lemma=row.lemma,
                    upostag=row.upos, feats=feats, head=int(row.head) if row.head.isdigit() else None,
                    deprel=row.deprel, parent_span=None)
            for item in items.values():
                parent = items.get(str(item.head))
                item.parent_span = Span(parent.start, parent.end) if parent else None
            layer.extend(items.values())
        return layer

    def tag_layer(self, *names: str, tagger: Any = None) -> Document:
        """Add layers to this document and return it, as EstNLTK's ``Text.tag_layer`` does.

        Layers: ``'pos'``, ``'ner'``, ``'rule_entities'``, ``'clauses'``, ``'verb_chains'``,
        ``'phrases'``, ``'sentiment'``, ``'morph_analysis'`` (needs GiellaLT) and ``'syntax'``
        (needs ``[neural]``). Words and sentences are always there. Without names, adds ``'pos'``
        and ``'ner'``. ``tagger``, such as a ``NeuralTagger``, makes the pos, ner and syntax layers.
        """
        keys = []
        for name in names or ("pos", "ner"):
            key = _LAYER_ALIASES.get(name.strip().casefold())
            if key is None:
                raise ValueError(f"Unknown Document layer {name!r}. Choose from: {', '.join(sorted(_LAYER_ALIASES))}.")
            keys.append(key)

        entities = list(self.entities)
        for key in keys:
            if key == "morph_analysis" and not self.analyses:
                from .giella import Giella
                words = tuple(dict.fromkeys(t.text for t in self.tokens if t.kind == "word"))
                self.analyses = Giella.from_env().analyze_many(words, self.lang)
            elif key == "pos":
                from .pos_tagger import POSTagger
                self.pos_tags = tuple((tagger or POSTagger.default()).tag_spans(self.text, lang=self.lang))
            elif key == "syntax":
                from .neural import NeuralTagger
                parser = tagger or NeuralTagger.default()
                self.syntax = tuple(parse_conllu(parser(self.text, self.lang).conllu or ""))
            elif key == "ner":
                from .ner import extract_named_entities
                extract = tagger.extract if tagger else extract_named_entities
                entities.extend(extract(self.text, self.lang))
            elif key == "rule_entities":
                from .extractors import extract_rule_entities
                entities.extend(extract_rule_entities(self.text, self.lang))
            elif key == "clauses":
                from .clauses import segment_clauses
                self.clauses = tuple(segment_clauses(self.text, self.lang, analyses=self.analyses or None))
            elif key == "verb_chains":
                from .clauses import extract_verb_chains
                self.verb_chains = tuple(extract_verb_chains(self.text, self.lang, analyses=self.analyses or None))
            elif key == "phrases":
                from .clauses import extract_phrases
                self.phrases = tuple(extract_phrases(self.text, self.lang, analyses=self.analyses or None))
            elif key == "sentiment":
                from .sentiment import analyze_sentiment
                self.sentiment = analyze_sentiment(self.text, self.lang)
        self.entities = _merge_entities(entities)
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def to_html(self) -> str:
        """Render the document's entities and populated structural layers as HTML."""
        from .viz import render_document_html
        return render_document_html(
            self,
            clauses=self.clauses or None,
            verb_chains=self.verb_chains or None,
            phrases=self.phrases or None,
        )

    def _repr_html_(self) -> str:
        return self.to_html()

    def to_conllu(self) -> str:
        """Use configured syntax output or export tokens with POS/lemma/offset columns."""
        if self.syntax is not None:
            return format_conllu(self.syntax)
        pos_by_span = {(pt.start, pt.end): pt.upos for pt in self.pos_tags}
        sentences = []
        for index, sentence in enumerate(self.sentences, 1):
            rows = []
            for number, token in enumerate(sentence.tokens, 1):
                readings = self.analyses.get(token.text, ())
                lemmas = {item.lemma for item in readings}
                misc = f"TokenRange={token.start}:{token.end}"
                if number < len(sentence.tokens) and sentence.tokens[number].start == token.end:
                    misc += "|SpaceAfter=No"
                upos = pos_by_span.get((token.start, token.end)) or {
                    "punctuation": "PUNCT", "symbol": "SYM"
                }.get(token.kind) or _GIELLA_UPOS.get(readings[0].pos if readings else None, "_")
                rows.append(ConlluRow(str(number), token.text, next(iter(lemmas)) if len(lemmas) == 1 else "_",
                                      upos, misc=misc))
            line = sentence.span.extract(self.text).replace("\r", " ").replace("\n", " ").replace("\t", " ")
            sentences.append(ConlluSentence((f"# sent_id = {index}", f"# text = {line}"), tuple(rows)))
        return format_conllu(sentences)


class Pipeline:
    def __init__(
        self,
        lang: str = "vro",
        *,
        pos: bool | Any = False,
        ner: bool | Any = False,
        clauses: bool = False,
        verb_chains: bool = False,
        phrases: bool = False,
        sentiment: bool | Any = False,
        morphology: Analyzer | None = None,
        annotation: Backend | Iterable[Backend] | None = None,
        lint: Callable[[str, str], Iterable[dict[str, Any]]] | None = None,
    ):
        self.lang = variety(lang)
        self.pos = pos
        self.ner = ner
        self.clauses = clauses
        self.verb_chains = verb_chains
        self.phrases = phrases
        self.sentiment = sentiment
        self.morphology = morphology
        if annotation is None:
            self.annotations: tuple[Backend, ...] = ()
        elif callable(annotation):
            self.annotations = (annotation,)
        else:
            self.annotations = tuple(annotation)
        self.annotation = annotation
        self.lint = lint

    def __call__(self, text: str) -> Document:
        tokenized = span_tokenize(text)
        tokens = iter(tokenized)
        first = next(tokens, None)
        sentences = []
        for span in sentence_spans(text, tokenized):
            bucket = []
            while first is not None and first.start < span.end:
                bucket.append(first)
                first = next(tokens, None)
            sentences.append(Sentence(span, tuple(bucket)))
        words = tuple(dict.fromkeys(t.text for s in sentences for t in s.tokens if t.kind == "word"))
        analyses = self.morphology.analyze_many(words, self.lang) if self.morphology and words else {}

        all_entities: list[Entity] = []
        syntax: tuple[ConlluSentence, ...] | None = None
        if text.strip():
            for backend in self.annotations:
                ann = backend(text, self.lang)
                if any(e.span.end > len(text) or e.span.extract(text) != e.text for e in ann.entities):
                    raise ValueError("Annotation backend returned a misaligned entity.")
                all_entities.extend(ann.entities)
                if syntax is None and ann.conllu is not None:
                    syntax = tuple(parse_conllu(ann.conllu))

        pos_tags: tuple[Any, ...] = ()
        if self.pos and text.strip():
            from .pos_tagger import POSTagger
            tagger = POSTagger.default() if self.pos is True else self.pos
            pos_tags = tuple(tagger.tag_spans(text, lang=self.lang))

        if self.ner and text.strip():
            if self.ner is True:
                from .ner import extract_named_entities
                all_entities.extend(extract_named_entities(text, self.lang))
            elif hasattr(self.ner, "extract"):
                all_entities.extend(self.ner.extract(text, self.lang))
            else:
                ann = self.ner(text, self.lang)
                all_entities.extend(ann.entities)

        doc_clauses: tuple[Any, ...] = ()
        if self.clauses and text.strip():
            from .clauses import segment_clauses
            doc_clauses = tuple(segment_clauses(text, self.lang, analyses=analyses or None))

        doc_verb_chains: tuple[Any, ...] = ()
        if self.verb_chains and text.strip():
            from .clauses import extract_verb_chains
            doc_verb_chains = tuple(extract_verb_chains(text, self.lang, analyses=analyses or None))

        doc_phrases: tuple[Any, ...] = ()
        if self.phrases and text.strip():
            from .clauses import extract_phrases
            doc_phrases = tuple(extract_phrases(text, self.lang, analyses=analyses or None))

        doc_sentiment: Any = None
        if self.sentiment and text.strip():
            if self.sentiment is True:
                from .sentiment import analyze_sentiment
                doc_sentiment = analyze_sentiment(text, self.lang, giella=self.morphology)
            else:
                doc_sentiment = self.sentiment.analyze(text, self.lang)

        findings = tuple(self.lint(text, self.lang)) if self.lint else ()
        return Document(
            text=text,
            lang=self.lang,
            paragraphs=tuple(paragraphs(text)),
            sentences=tuple(sentences),
            analyses=analyses,
            syntax=syntax,
            entities=_merge_entities(all_entities),
            findings=findings,
            pos_tags=pos_tags,
            clauses=doc_clauses,
            verb_chains=doc_verb_chains,
            phrases=doc_phrases,
            sentiment=doc_sentiment,
        )


def redact(
    text: str,
    entities: Iterable[Entity] | None = None,
    *,
    lang: str = "vro",
    labels: Iterable[str] | None = None,
) -> str:
    """Replace names, places, e-mails, phone numbers, IBANs, ID codes and addresses with their labels.

    Without ``entities`` the named entity recogniser finds names and places. Contact details and
    addresses are always looked for. ``labels`` limits what gets replaced. Recognition is rule
    based, so check the result before you share sensitive text.
    """
    from .extractors import extract_addresses, extract_contacts
    from .ner import extract_named_entities

    found = list(extract_named_entities(text, lang) if entities is None else entities)
    found += extract_contacts(text)
    found += [Entity("ADDRESS", a.span, a.text) for a in extract_addresses(text, lang)]
    allowed = set(labels) if labels is not None else None
    selected = sorted((e for e in found if allowed is None or e.label in allowed),
                      key=lambda item: (item.span.start, -item.span.end))
    parts, cursor = [], 0
    for entity in selected:
        if entity.span.end > len(text) or entity.span.extract(text) != entity.text:
            raise ValueError("Redaction entity does not match the original text.")
        if entity.span.start < cursor:
            # Overlapping entities extend the redacted interval where needed.
            cursor = max(cursor, entity.span.end)
            continue
        parts.extend((text[cursor:entity.span.start], f"[{entity.label}]"))
        cursor = entity.span.end
    return "".join((*parts, text[cursor:]))
