from __future__ import annotations

import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from .giella import ResourceUnavailable
from .pipeline import Annotation, Entity
from .text import Span, span_tokenize, variety


class ConlluCommand:
    """Run a local command that accepts UTF-8 text and prints CoNLL-U."""

    def __init__(self, command: Sequence[str], *, timeout: float = 120):
        if isinstance(command, str) or not command:
            raise ValueError("Provide the command as an argument sequence.")
        self.command = tuple(command)
        self.timeout = timeout

    def __call__(self, text: str, lang: str = "vro") -> Annotation:
        command = [value.replace("{lang}", lang) for value in self.command]
        try:
            result = subprocess.run(command, input=text, encoding="utf-8", capture_output=True,
                                    check=True, timeout=self.timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ResourceUnavailable("The configured CoNLL-U command failed.") from exc
        return Annotation(conllu=result.stdout)


class StanzaBackend:
    """Wrap a configured Stanza pipeline and preserve its tokenization and entity offsets."""

    def __init__(self, pipeline: Callable, *, include_syntax: bool = True, lang: str | None = None):
        self.pipeline = pipeline
        self.include_syntax = include_syntax
        self.lang = variety(lang) if lang else None

    @classmethod
    def from_directory(cls, model_dir: str | Path, *, model_lang: str,
                       processors: str | dict[str, str] = "tokenize,mwt,pos,lemma,depparse",
                       include_syntax: bool = True, variety_code: str | None = None,
                       **settings) -> StanzaBackend:
        try:
            import stanza
        except ImportError as exc:
            raise ResourceUnavailable("Install south-estonian-nltk[ud] or [ner] to use Stanza.") from exc
        settings.pop("download_method", None)
        pipeline = stanza.Pipeline(lang=model_lang, dir=str(Path(model_dir).expanduser()),
                                   processors=processors, download_method=None, **settings)
        return cls(pipeline, include_syntax=include_syntax, lang=variety_code)

    def __call__(self, text: str, lang: str = "vro") -> Annotation:
        if self.lang and lang != self.lang:
            raise ResourceUnavailable(f"This Stanza backend is configured for {self.lang}.")
        result = self.pipeline(text)
        entities = tuple(Entity(entity.type, Span(entity.start_char, entity.end_char),
                                text[entity.start_char:entity.end_char]) for entity in result.ents)
        return Annotation(format(result, "C") if self.include_syntax else None, entities)


def email_entities(text: str) -> list[Entity]:
    return [Entity("EMAIL", token.span, token.text) for token in span_tokenize(text) if token.kind == "email"]
