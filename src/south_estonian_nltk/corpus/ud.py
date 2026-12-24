from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from ..conllu import ConlluSentence, read_conllu
from ..giella import ResourceUnavailable
from ..hub import resolve_resource
from ..text import variety


class UDCorpusReader:
    """NLTK-style reader for South Estonian Universal Dependencies CoNLL-U treebanks."""

    def __init__(self, path: str | Path | None = None, *, workspace: str | Path | None = None,
                 token: str | None = None, repo_id: str | None = None,
                 scope: str | None = None, auto_download: bool = True,
                 resource: str = "ud"):
        self._explicit_path = Path(path).expanduser() if path is not None else None
        self._workspace = workspace
        self._token = token
        self._repo_id = repo_id
        self._scope = scope
        self._auto_download = auto_download
        self._resource = resource
        self._root: Path | None = None

    @property
    def root(self) -> Path:
        if self._root is None:
            self._root = resolve_resource(
                self._resource,
                path=self._explicit_path,
                workspace=self._workspace,
                token=self._token,
                repo_id=self._repo_id,
                scope=self._scope,
                auto_download=self._auto_download,
            )
        return self._root

    @staticmethod
    def _conllu_stem(path: Path) -> str:
        name = path.name
        if name.endswith(".conllu.gz"):
            return name[: -len(".conllu.gz")]
        if name.endswith(".conllu"):
            return name[: -len(".conllu")]
        return path.stem

    def files(self, lang: str | None = None, *, split: str | None = None) -> tuple[Path, ...]:
        lang_code = variety(lang) if lang is not None else None
        candidates = sorted(
            [*self.root.glob("*.conllu"), *self.root.glob("*.conllu.gz")],
            key=lambda p: p.name,
        )
        matches = []
        for path in candidates:
            stem = self._conllu_stem(path)
            if lang_code is not None and not stem.startswith(f"{lang_code}-"):
                continue
            if split is not None and not stem.endswith(f"-{split}"):
                continue
            matches.append(path)
        return tuple(matches)

    def splits(self, lang: str = "vro") -> tuple[str, ...]:
        lang_code = variety(lang)
        prefix = f"{lang_code}-ud-"
        found = []
        for path in self.files(lang=lang_code):
            stem = self._conllu_stem(path)
            if stem.startswith(prefix):
                split_name = stem[len(prefix):]
            else:
                split_name = stem.rsplit("-", 1)[-1]
            if split_name not in found:
                found.append(split_name)
        return tuple(found)

    def parsed_sents(self, lang: str = "vro", *, split: str | None = None) -> Iterator[ConlluSentence]:
        files = self.files(lang=lang, split=split)
        if not files:
            raise ResourceUnavailable(f"No UD CoNLL-U files found for lang={lang!r}, split={split!r} in {self.root}.")
        for path in files:
            yield from read_conllu(path)

    def sents(self, lang: str = "vro", *, split: str | None = None) -> Iterator[tuple[str, ...]]:
        for sentence in self.parsed_sents(lang, split=split):
            yield tuple(row.form for row in sentence.rows if "-" not in row.id and "." not in row.id)

    def words(self, lang: str = "vro", *, split: str | None = None) -> Iterator[str]:
        for sent in self.sents(lang, split=split):
            yield from sent

    def tagged_words(self, lang: str = "vro", *, split: str | None = None) -> Iterator[tuple[str, str]]:
        for sentence in self.parsed_sents(lang, split=split):
            for row in sentence.rows:
                if "-" not in row.id and "." not in row.id:
                    yield (row.form, row.upos)

    def tagged_sents(self, lang: str = "vro", *, split: str | None = None) -> Iterator[list[tuple[str, str]]]:
        """Yield sentences as NLTK-style ``[(form, upos), ...]`` lists (directly feeds ``POSTagger.train``)."""
        for sentence in self.parsed_sents(lang, split=split):
            yield [
                (row.form, row.upos)
                for row in sentence.rows
                if "-" not in row.id and "." not in row.id
            ]

    def lemmas(self, lang: str = "vro", *, split: str | None = None) -> Iterator[tuple[str, str, str]]:
        for sentence in self.parsed_sents(lang, split=split):
            for row in sentence.rows:
                if "-" not in row.id and "." not in row.id:
                    yield (row.form, row.lemma, row.upos)


ud = UDCorpusReader()
ud_silver = UDCorpusReader(resource="ud-silver")
