"""Optional EstNLTK multi-layer Tagger integrations for Võro, Seto, and Mulgi."""
from __future__ import annotations

from datetime import date

from estnltk import Layer
from estnltk.taggers import Tagger

from .clauses import extract_phrases, extract_verb_chains, segment_clauses
from .extractors import extract_addresses, extract_dates_and_times
from .ner import GazetteerNER, extract_named_entities
from .pipeline import Pipeline
from .pos_tagger import POSTagger
from .text import variety


class SouthEstonianTagger(Tagger):
    """Tag an EstNLTK Text with source spans and optional GiellaLT readings."""

    conf_param = ("pipeline",)
    input_layers = ()
    output_layer = "south_estonian"
    output_attributes = ("kind", "analyses", "lemma", "pos")

    def __init__(self, pipeline: Pipeline | None = None, *, output_layer: str = "south_estonian"):
        self.pipeline = pipeline or Pipeline()
        self.output_layer = output_layer

    def _make_layer_template(self):
        return Layer(name=self.output_layer, attributes=self.output_attributes, ambiguous=False)

    def _make_layer(self, text, layers, status):
        layer = self._make_layer_template()
        layer.text_object = text
        doc = self.pipeline(text.text)
        for token in doc.tokens:
            readings = doc.analyses.get(token.text, ())
            analyses = tuple((a.lemma, a.tags, a.weight) for a in readings)
            lemma = readings[0].lemma if readings else token.text
            pos = readings[0].pos if readings else None
            layer.add_annotation((token.start, token.end), kind=token.kind, analyses=analyses, lemma=lemma, pos=pos)
        return layer


class SouthEstonianClausesTagger(Tagger):
    """Tag South Estonian clauses (`main`, `subordinate`, `coordinate`) on an EstNLTK Text."""

    conf_param = ("lang", "pipeline")
    input_layers = ()
    output_layer = "se_clauses"
    output_attributes = ("clause_type", "conjunction")

    def __init__(self, lang: str = "vro", *, pipeline: Pipeline | None = None, output_layer: str = "se_clauses"):
        self.lang = variety(lang)
        self.pipeline = pipeline
        self.output_layer = output_layer

    def _make_layer_template(self):
        return Layer(name=self.output_layer, attributes=self.output_attributes, ambiguous=False)

    def _make_layer(self, text, layers, status):
        layer = self._make_layer_template()
        layer.text_object = text
        analyses = self.pipeline(text.text).analyses if self.pipeline else None
        for clause in segment_clauses(text.text, self.lang, analyses=analyses):
            layer.add_annotation((clause.span.start, clause.span.end), clause_type=clause.clause_type, conjunction=clause.conjunction)
        return layer


class SouthEstonianVerbChainsTagger(Tagger):
    """Tag South Estonian affirmative/negative verb chains on an EstNLTK Text."""

    conf_param = ("lang", "pipeline")
    input_layers = ()
    output_layer = "se_verb_chains"
    output_attributes = ("polarity", "lemmas", "main_verb")

    def __init__(self, lang: str = "vro", *, pipeline: Pipeline | None = None, output_layer: str = "se_verb_chains"):
        self.lang = variety(lang)
        self.pipeline = pipeline
        self.output_layer = output_layer

    def _make_layer_template(self):
        return Layer(name=self.output_layer, attributes=self.output_attributes, ambiguous=False)

    def _make_layer(self, text, layers, status):
        layer = self._make_layer_template()
        layer.text_object = text
        analyses = self.pipeline(text.text).analyses if self.pipeline else None
        for vc in extract_verb_chains(text.text, self.lang, analyses=analyses):
            layer.add_annotation((vc.span.start, vc.span.end), polarity=vc.polarity, lemmas=vc.lemmas, main_verb=vc.main_verb)
        return layer


class SouthEstonianPhrasesTagger(Tagger):
    """Tag South Estonian NP, AP, and PP phrases on an EstNLTK Text."""

    conf_param = ("lang", "pipeline")
    input_layers = ()
    output_layer = "se_phrases"
    output_attributes = ("kind", "head")

    def __init__(self, lang: str = "vro", *, pipeline: Pipeline | None = None, output_layer: str = "se_phrases"):
        self.lang = variety(lang)
        self.pipeline = pipeline
        self.output_layer = output_layer

    def _make_layer_template(self):
        return Layer(name=self.output_layer, attributes=self.output_attributes, ambiguous=False)

    def _make_layer(self, text, layers, status):
        layer = self._make_layer_template()
        layer.text_object = text
        analyses = self.pipeline(text.text).analyses if self.pipeline else None
        for ph in extract_phrases(text.text, self.lang, analyses=analyses):
            layer.add_annotation((ph.span.start, ph.span.end), kind=ph.kind, head=ph.head)
        return layer


class SouthEstonianDatesTagger(Tagger):
    """Tag South Estonian dates, times, weekdays, and relative dates on an EstNLTK Text."""

    conf_param = ("lang", "reference_date")
    input_layers = ()
    output_layer = "se_dates"
    output_attributes = ("kind", "normalized")

    def __init__(self, lang: str = "vro", *, reference_date: date | None = None, output_layer: str = "se_dates"):
        self.lang = variety(lang)
        self.reference_date = reference_date
        self.output_layer = output_layer

    def _make_layer_template(self):
        return Layer(name=self.output_layer, attributes=self.output_attributes, ambiguous=False)

    def _make_layer(self, text, layers, status):
        layer = self._make_layer_template()
        layer.text_object = text
        for item in extract_dates_and_times(text.text, self.lang, reference_date=self.reference_date):
            layer.add_annotation((item.span.start, item.span.end), kind=item.kind, normalized=item.normalized)
        return layer


class SouthEstonianAddressesTagger(Tagger):
    """Tag South Estonian street addresses, postal codes, admin units, and places on an EstNLTK Text."""

    conf_param = ("lang", "include_places")
    input_layers = ()
    output_layer = "se_addresses"
    output_attributes = ("kind", "components")

    def __init__(self, lang: str = "vro", *, include_places: bool = False, output_layer: str = "se_addresses"):
        self.lang = variety(lang)
        self.include_places = include_places
        self.output_layer = output_layer

    def _make_layer_template(self):
        return Layer(name=self.output_layer, attributes=self.output_attributes, ambiguous=False)

    def _make_layer(self, text, layers, status):
        layer = self._make_layer_template()
        layer.text_object = text
        for item in extract_addresses(text.text, self.lang, include_places=self.include_places):
            layer.add_annotation((item.span.start, item.span.end), kind=item.kind, components=item.components)
        return layer


class SouthEstonianPOSTagger(Tagger):
    """Tag South Estonian UPOS tags using the bundled zero-dependency Averaged Perceptron tagger."""

    conf_param = ("lang", "tagger")
    input_layers = ()
    output_layer = "se_pos"
    output_attributes = ("upostag", "confidence")

    def __init__(self, lang: str = "vro", *, tagger: POSTagger | None = None, output_layer: str = "se_pos"):
        self.lang = variety(lang)
        self.tagger = tagger
        self.output_layer = output_layer

    def _make_layer_template(self):
        return Layer(name=self.output_layer, attributes=self.output_attributes, ambiguous=False)

    def _make_layer(self, text, layers, status):
        layer = self._make_layer_template()
        layer.text_object = text
        active = self.tagger if self.tagger is not None else POSTagger.default()
        for tok in active.tag_spans(text.text, lang=self.lang):
            layer.add_annotation((tok.start, tok.end), upostag=tok.upos, confidence=tok.confidence)
        return layer


class SouthEstonianNERTagger(Tagger):
    """Tag South Estonian named entities (LOC, ORG, PER) using the bundled Gazetteer + rule NER."""

    conf_param = ("lang", "ner")
    input_layers = ()
    output_layer = "se_ner"
    output_attributes = ("label", "canonical", "category")

    def __init__(self, lang: str = "vro", *, ner: GazetteerNER | None = None, output_layer: str = "se_ner"):
        self.lang = variety(lang)
        self.ner = ner
        self.output_layer = output_layer

    def _make_layer_template(self):
        return Layer(name=self.output_layer, attributes=self.output_attributes, ambiguous=False)

    def _make_layer(self, text, layers, status):
        layer = self._make_layer_template()
        layer.text_object = text
        entities = self.ner.extract(text.text, self.lang) if self.ner is not None else extract_named_entities(text.text, self.lang)
        for ent in entities:
            layer.add_annotation(
                (ent.span.start, ent.span.end),
                label=ent.label,
                canonical=ent.metadata.get("canonical"),
                category=ent.metadata.get("category"),
            )
        return layer


def tag_estnltk_text(
    text,
    *,
    lang: str = "vro",
    pipeline: Pipeline | None = None,
    reference_date: date | None = None,
    include_pos: bool = True,
    include_ner: bool = True,
):
    """Attach all South Estonian rule, POS, NER, and morphology layers to an EstNLTK `Text` object."""
    pipe = pipeline or Pipeline(lang)
    SouthEstonianTagger(pipe).tag(text)
    if include_pos:
        SouthEstonianPOSTagger(lang).tag(text)
    if include_ner:
        SouthEstonianNERTagger(lang).tag(text)
    SouthEstonianClausesTagger(lang, pipeline=pipe).tag(text)
    SouthEstonianVerbChainsTagger(lang, pipeline=pipe).tag(text)
    SouthEstonianPhrasesTagger(lang, pipeline=pipe).tag(text)
    SouthEstonianDatesTagger(lang, reference_date=reference_date).tag(text)
    SouthEstonianAddressesTagger(lang).tag(text)
    return text
