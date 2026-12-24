from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..giella import ResourceUnavailable
from ..hub import resolve_resource
from ..text import variety

ANNOTATION_TASKS: tuple[str, ...] = (
    "compound_split",
    "coref_srl",
    "dialect_features",
    "dialect_paraphrase",
    "entity_link",
    "genre_register",
    "lang_span",
    "lexicon_oov",
    "mwe",
    "ner",
    "orth_norm",
    "qa_nli",
    "sentiment",
    "temporal",
    "topic_kw",
    "train_quality",
    "train_quality_doc",
    "wsd",
)


SPLITS = ("train", "dev", "test")
DEFAULT_MODEL = "muse-ember-1.1"
DEFAULT_TIER = "silver"
# Tasks whose input is the text split at spaces, unless the record has its own tokens.
_TOKEN_TASKS = frozenset({
    "dialect_features", "dialect_paraphrase", "lang_span", "ner", "orth_norm", "sentiment", "temporal",
})
# Word tasks: the prefix of their document ID and the list their words come from.
_WORD_TASKS = {
    "compound_split": ("compound", "word_frequencies"),
    "lexicon_oov": ("oov", "word_frequencies"),
    "mwe": ("mwe", "corpus_collocations"),
}


def _expected_ids(task: str, lang: str, row: dict[str, Any]) -> dict[str, str]:
    """Return the IDs and source that a record has unless it says otherwise."""
    if task in _WORD_TASKS:
        prefix, source = _WORD_TASKS[task]
        folded = row["text"].casefold()
        digest = hashlib.sha1(folded.encode("utf-8")).hexdigest()[:12]
        return {"item_id": f"{task}:{lang}:{digest}", "doc_id": f"{prefix}:{lang}:{folded}", "source_slug": source}
    item_id = f"{task}:{lang}:{row.get('unit_id', '')}"
    source = str(row.get("doc_id") or row.get("unit_id") or "").partition(":")[0]
    return {"item_id": item_id, "source_slug": source}


def compact_annotation(row: dict[str, Any]) -> dict[str, Any]:
    """Drop everything `restore_annotation` can rebuild from the file path and the rest of the record."""
    result = dict(row)
    task, lang = result.pop("task"), result.pop("lang")
    result.pop("created_at", None)
    prefix = f"{task}:{lang}:"
    if task not in _WORD_TASKS and row["item_id"].startswith(prefix):
        result = {"unit_id": row["item_id"][len(prefix):], **result}
    for key, value in _expected_ids(task, lang, result).items():
        if row.get(key) == value:
            result.pop(key, None)
    if row.get("model") == DEFAULT_MODEL:
        result.pop("model")
    if row.get("tier") == DEFAULT_TIER:
        result.pop("tier")
    given = row.get("input")
    if task in _WORD_TASKS:
        result.pop("input", None)  # repeats the text, and can hold a pooled count
    elif given == ({"tokens": row["text"].split()} if task in _TOKEN_TASKS else {}):
        result.pop("input")
    if isinstance(row.get("output"), dict):
        result["output"] = {
            k: v for k, v in row["output"].items()
            if not (k in ("item_id", "confidence") and v == row.get(k))
        }
    return result


def restore_annotation(row: dict[str, Any], task: str, lang: str) -> dict[str, Any]:
    """Undo `compact_annotation`. Full records pass through unchanged."""
    if "task" in row:
        return row
    row.setdefault("task", task)
    row.setdefault("lang", lang)
    for key, value in _expected_ids(task, lang, row).items():
        row.setdefault(key, value)
    row.setdefault("model", DEFAULT_MODEL)
    row.setdefault("tier", DEFAULT_TIER)
    if "input" not in row and task in _TOKEN_TASKS:
        row["input"] = {"tokens": row["text"].split()}
    return row


def _normalize_str_set(value: str | Iterable[str] | None) -> set[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return {value}
    return set(value)


@dataclass(frozen=True, slots=True)
class AnnotationRecord:
    item_id: str
    task: str
    lang: str
    doc_id: str
    source_slug: str
    split: str
    text: str
    input: Any
    output: Any
    confidence: float = 0.0
    tier: str = "silver"
    model: str = ""
    created_at: str = ""


class AnnotationReader:
    """Lazy reader for South Estonian silver multi-task NLP annotations.

    Resolves ``annotations/{task}/{split}/{lang}.jsonl.gz`` files on demand
    from a local directory, ``SE_DATA_DIR``, or Hugging Face Hub
    (default: gated public dataset ``south-estonian-nlp/south-estonian-annotations-silver``).
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        token: str | None = None,
        repo_id: str | None = None,
        auto_download: bool = True,
    ):
        self._explicit_path = Path(path).expanduser() if path is not None else None
        self._token = token
        self._repo_id = repo_id
        self._auto_download = auto_download

    def _resolve_root(self) -> Path | None:
        if self._explicit_path is not None:
            cand = self._explicit_path / "annotations"
            return cand if cand.is_dir() else self._explicit_path
        try:
            return resolve_resource(
                "annotations",
                token=self._token,
                repo_id=self._repo_id,
                auto_download=False,
            )
        except ResourceUnavailable:
            return None

    def _resolve_files(
        self, task: str, lang: str, splits: set[str] | None,
    ) -> list[tuple[str | None, Path]]:
        """Return the files to read with the split each one holds.

        An older bundle has one file per variety and the split in every row; its split is None."""
        lang_code = variety(lang)
        wanted = [s for s in SPLITS if splits is None or s in splits]
        if self._explicit_path is None:
            found = []
            for split in wanted:
                try:
                    found.append((split, resolve_resource(
                        "annotations",
                        filename=f"{task}/{split}/{lang_code}.jsonl.gz",
                        token=self._token,
                        repo_id=self._repo_id,
                        auto_download=self._auto_download,
                    )))
                except ResourceUnavailable:
                    if not found and split == wanted[-1]:
                        raise
            return found
        for root in (self._explicit_path / "annotations" / task, self._explicit_path / task):
            for suffix in (".jsonl.gz", ".jsonl"):
                if (whole := root / f"{lang_code}{suffix}").is_file():
                    return [(None, whole)]
                if any((root / s / f"{lang_code}{suffix}").is_file() for s in SPLITS):
                    return [(s, p) for s in wanted if (p := root / s / f"{lang_code}{suffix}").is_file()]
        raise ResourceUnavailable(
            f"Annotation file for task={task!r}, lang={lang_code!r} not found under {self._explicit_path}."
        )

    def tasks(self) -> tuple[str, ...]:
        """Return available annotation tasks (discovered locally, or the canonical task list)."""
        root = self._resolve_root()
        if root is not None and root.is_dir():
            found = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
            if found:
                return tuple(found)
        return ANNOTATION_TASKS

    def langs(self, task: str | None = None) -> tuple[str, ...]:
        """Return locally available varieties for a task (or across all tasks)."""
        root = self._resolve_root()
        if root is None or not root.is_dir():
            return ()
        dirs = [root / task] if task else [p for p in root.iterdir() if p.is_dir()]
        found: set[str] = set()
        for d in dirs:
            if not d.is_dir():
                continue
            for f in d.rglob("*"):
                if f.name.endswith(".jsonl.gz"):
                    found.add(f.name[: -len(".jsonl.gz")])
                elif f.name.endswith(".jsonl"):
                    found.add(f.name[: -len(".jsonl")])
        return tuple(sorted(found))

    def _rows(self, task: str, lang: str, splits: set[str] | None) -> Iterator[dict[str, Any]]:
        for file_split, path in self._resolve_files(task, lang, splits):
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = restore_annotation(json.loads(line), task, variety(lang))
                    if file_split is not None:
                        row["split"] = file_split
                    if splits is None or row.get("split") in splits:
                        yield row

    def iter(
        self,
        task: str,
        lang: str = "vro",
        *,
        split: str | Iterable[str] | None = None,
        source: str | Iterable[str] | None = None,
        min_confidence: float | None = None,
        tier: str | Iterable[str] | None = None,
        model: str | Iterable[str] | None = None,
        limit: int | None = None,
    ) -> Iterator[AnnotationRecord]:
        """Stream ``AnnotationRecord`` objects for a single task and South Estonian variety."""
        splits = _normalize_str_set(split)
        sources = _normalize_str_set(source)
        tiers = _normalize_str_set(tier)
        models = _normalize_str_set(model)

        yielded = 0
        for row in self._rows(task, lang, splits):
            if sources is not None and row.get("source_slug") not in sources:
                continue
            if tiers is not None and row.get("tier") not in tiers:
                continue
            if models is not None and row.get("model") not in models:
                continue
            conf = float(row.get("confidence") or 0.0)
            if min_confidence is not None and conf < min_confidence:
                continue
            yield AnnotationRecord(
                item_id=str(row["item_id"]),
                task=str(row.get("task") or task),
                lang=str(row.get("lang") or variety(lang)),
                doc_id=str(row.get("doc_id") or ""),
                source_slug=str(row.get("source_slug") or ""),
                split=str(row.get("split") or ""),
                text=str(row.get("text") or ""),
                input=row.get("input"),
                output=row.get("output"),
                confidence=conf,
                tier=str(row.get("tier") or "silver"),
                model=str(row.get("model") or ""),
                created_at=str(row.get("created_at") or ""),
            )
            yielded += 1
            if limit is not None and yielded >= limit:
                return

    def records(
        self,
        task: str,
        lang: str = "vro",
        *,
        split: str | Iterable[str] | None = None,
        source: str | Iterable[str] | None = None,
        min_confidence: float | None = None,
        tier: str | Iterable[str] | None = None,
        model: str | Iterable[str] | None = None,
        limit: int | None = None,
    ) -> list[AnnotationRecord]:
        """Return a list of matching ``AnnotationRecord`` objects."""
        return list(
            self.iter(
                task,
                lang,
                split=split,
                source=source,
                min_confidence=min_confidence,
                tier=tier,
                model=model,
                limit=limit,
            )
        )


annotations = AnnotationReader()
