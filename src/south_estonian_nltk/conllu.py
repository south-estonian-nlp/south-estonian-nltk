from __future__ import annotations

import gzip
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ID = re.compile(r"(?:[1-9][0-9]*(?:-[1-9][0-9]*)?|(?:0|[1-9][0-9]*)\.[1-9][0-9]*)")


@dataclass(frozen=True, slots=True)
class ConlluRow:
    id: str
    form: str
    lemma: str = "_"
    upos: str = "_"
    xpos: str = "_"
    feats: str = "_"
    head: str = "_"
    deprel: str = "_"
    deps: str = "_"
    misc: str = "_"

    def __post_init__(self):
        if not ID.fullmatch(self.id):
            raise ValueError(f"Invalid CoNLL-U ID {self.id!r}")
        if any(not value or any(ch in value for ch in "\t\r\n") for value in self.columns()):
            raise ValueError("CoNLL-U columns must be nonempty and fit on one line.")

    def columns(self) -> tuple[str, ...]:
        return (self.id, self.form, self.lemma, self.upos, self.xpos, self.feats,
                self.head, self.deprel, self.deps, self.misc)


@dataclass(frozen=True, slots=True)
class ConlluSentence:
    comments: tuple[str, ...]
    rows: tuple[ConlluRow, ...]

    def comment(self, name: str) -> str | None:
        prefix = f"# {name} = "
        return next((line[len(prefix):] for line in self.comments if line.startswith(prefix)), None)


def parse_conllu(text: str) -> list[ConlluSentence]:
    """Parse ten-column CoNLL-U, preserving comments, multiword rows and empty nodes."""
    sentences, comments, rows = [], [], []
    for number, line in enumerate(text.split("\n"), 1):
        line = line.removesuffix("\r")
        if not line.strip():
            if rows:
                sentences.append(ConlluSentence(tuple(comments), tuple(rows)))
                comments, rows = [], []
        elif line.startswith("#"):
            if rows:
                raise ValueError(f"Comment after token rows at line {number}")
            comments.append(line)
        else:
            fields = line.split("\t")
            if len(fields) != 10:
                raise ValueError(f"Expected 10 columns at line {number}")
            try:
                rows.append(ConlluRow(*fields))
            except ValueError as exc:
                raise ValueError(f"Line {number}: {exc}") from exc
    if comments and not rows:
        raise ValueError("CoNLL-U ends with a comment block without rows.")
    if rows:
        sentences.append(ConlluSentence(tuple(comments), tuple(rows)))
    return sentences


def read_conllu(path: str | Path) -> list[ConlluSentence]:
    file_path = Path(path)
    if file_path.suffix == ".gz":
        with gzip.open(file_path, "rt", encoding="utf-8") as fh:
            return parse_conllu(fh.read())
    return parse_conllu(file_path.read_text(encoding="utf-8"))


def format_conllu(sentences: Iterable[ConlluSentence]) -> str:
    sections = []
    for sentence in sentences:
        if not sentence.rows or any(not c.startswith("#") or "\n" in c or "\r" in c for c in sentence.comments):
            raise ValueError("A CoNLL-U sentence requires token rows and valid comments.")
        sections.append("\n".join((*sentence.comments, *("\t".join(row.columns()) for row in sentence.rows))))
    return "\n\n".join(sections) + ("\n\n" if sections else "")
