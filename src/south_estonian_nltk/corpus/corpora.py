from __future__ import annotations

import gzip
import itertools
import json
import os
import re
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..giella import ResourceUnavailable
from ..hub import resolve_resource
from ..text import span_tokenize, variety

CORPUS_LEVEL_DIRS = {
    "document": "documents",
    "documents": "documents",
    "paragraph": "paragraphs",
    "paragraphs": "paragraphs",
    "sentence": "sentences",
    "sentences": "sentences",
    "utterance": "utterances",
    "utterances": "utterances",
}

CANONICAL_PARALLEL_LEVELS = {
    "document": "document",
    "documents": "document",
    "paragraph": "paragraph",
    "paragraphs": "paragraph",
    "sentence": "sentence",
    "sentences": "sentence",
    "utterance": "utterance",
    "utterances": "utterance",
    "lexical": "lexical",
    "published_translation": "sentence",
    "published_example_translation": "sentence",
}


def _normalize_str_set(value: str | Iterable[str] | None) -> set[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return {value}
    return set(value)


def _normalize_folded_set(value: str | Iterable[str] | None) -> set[str] | None:
    raw = _normalize_str_set(value)
    if raw is None:
        return None
    return {item.strip().casefold() for item in raw if item and item.strip()}


# Short names for engines that are stored under one long name per variety.
ENGINE_ALIASES = {
    "smugri3": ("local-tartuNLP/smugri3_14-finno-ugric-nmt",
                "local-tartuNLP/smugri3_14-finno-ugric-nmt-seto-via-vro"),
}


def _expand_engines(value: str | Iterable[str] | None) -> set[str] | None:
    names = _normalize_str_set(value)
    return None if names is None else {full for name in names for full in ENGINE_ALIASES.get(name, (name,))}


def _canonical_parallel_level(level: str | None) -> str:
    if not level:
        return "sentence"
    key = level.strip().casefold()
    return CANONICAL_PARALLEL_LEVELS.get(key, key.rstrip("s"))


@dataclass(frozen=True, slots=True)
class SourceMeta:
    slug: str
    name: str = ""
    langs: tuple[str, ...] = ()
    kind: str | None = None
    license: str | None = None
    url: str | None = None
    scope: str | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DocMeta:
    doc_id: str
    lang: str
    source_slug: str
    title: str | None = None
    author: str | None = None
    source_url: str | None = None
    year: int | None = None
    year_min: int | None = None
    year_max: int | None = None
    localities: tuple[str, ...] = ()
    char_count: int | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CorpusUnit:
    unit_id: str
    lang: str
    source_slug: str
    text: str
    doc_id: str | None = None
    parent_id: str | None = None
    idx: int = 0
    unit_level: str | None = None
    release: str | None = None
    locality: str | None = None
    lid_lang: str | None = None
    lid_conf: float | None = None
    duplicate_of: str | None = None


@dataclass(frozen=True, slots=True)
class WordEntry:
    form: str
    lang: str
    freq: int
    lookup_key: str
    sources: tuple[str, ...] = ()
    example_sent_id: str | None = None


@dataclass(frozen=True, slots=True)
class EngineMeta:
    engine: str
    origin: str = ""
    family: str | None = None
    base_model: str | None = None
    pivot_lang: str | None = None
    notes: str | None = None


@dataclass(frozen=True, slots=True)
class ParallelPair:
    unit_id: str
    lang: str
    target_lang: str
    source_text: str
    target_text: str
    origin: str
    unit_level: str = "sentence"
    source_slug: str = ""
    engine: str | None = None
    doc_id: str | None = None
    reliability: int | None = None
    q_overall: float | None = None
    duplicate_of: str | None = None


@dataclass(frozen=True, slots=True)
class QualityRubric:
    unit_id: str
    engine: str | None
    lang: str
    target_lang: str
    origin: str = ""
    q_overall: float | None = None
    scores: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ParallelConcordanceHit:
    pair: ParallelPair
    matched_side: str
    match: str


def _open_jsonl(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _source_of(rec: Mapping[str, Any]) -> str:
    """Return the source, which starts every ID when the field itself is left out."""
    if rec.get("source_slug"):
        return str(rec["source_slug"])
    head, sep, _ = str(rec.get("doc_id") or rec.get("unit_id") or "").partition(":")
    return head if sep else ""


def _file_stem(path: Path) -> str:
    return path.name.removesuffix(".gz").removesuffix(".jsonl")


def _open_pairs(path: Path) -> Iterator[dict]:
    """Yield translation records. Files are named `{lang}_{target_lang}.jsonl.gz`."""
    lang, _, target = _file_stem(path).rpartition("_")
    for rec in _open_jsonl(path):
        rec.setdefault("lang", lang)
        rec.setdefault("target_lang", target)
        yield rec


def _env_sqlite_db() -> Path | None:
    env_path = os.environ.get("SE_SOUTH_ESTONIAN_DB")
    if env_path:
        candidate = Path(env_path).expanduser()
        if candidate.is_file():
            return candidate
    return None


class _MetaStore:
    """Lazy loader for shared `meta/sources.json` and `meta/documents/{lang}.jsonl.gz`."""

    def __init__(self, *, explicit_root: Path | None = None, workspace: str | Path | None = None,
                 token: str | None = None, repo_id: str | None = None,
                 scope: str | None = None, auto_download: bool = False):
        self._explicit_root = explicit_root
        self._workspace = workspace
        self._token = token
        self._repo_id = repo_id
        self._scope = scope
        self._auto_download = auto_download
        self._sources: dict[str, SourceMeta] | None = None
        self._docs: dict[str, dict[str, DocMeta]] = {}

    def _find_meta_dir(self, *, filename: str | None = None) -> Path | None:
        if self._explicit_root is not None:
            base = self._explicit_root if self._explicit_root.is_dir() else self._explicit_root.parent
            for cand in (base / "meta", base.parent / "meta"):
                if cand.is_dir():
                    if filename is None:
                        return cand
                    target = cand / filename
                    if target.exists():
                        return target
        try:
            return resolve_resource(
                "meta",
                workspace=self._workspace,
                filename=filename,
                token=self._token,
                repo_id=self._repo_id,
                scope=self._scope,
                auto_download=self._auto_download,
            )
        except ResourceUnavailable:
            return None

    def sources(self) -> dict[str, SourceMeta]:
        if self._sources is not None:
            return self._sources
        path = self._find_meta_dir(filename="sources.json")
        result: dict[str, SourceMeta] = {}
        if path is not None and path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            items = raw.items() if isinstance(raw, dict) else [(r["slug"], r) for r in raw if isinstance(r, dict) and "slug" in r]
            for slug, info in items:
                if not isinstance(info, dict):
                    continue
                extra = {
                    k: v for k, v in info.items()
                    if k not in {"slug", "name", "langs", "kind", "license", "url", "scope"}
                }
                langs_raw = info.get("langs") or ()
                if isinstance(langs_raw, str):
                    langs_raw = (langs_raw,)
                result[slug] = SourceMeta(
                    slug=slug,
                    name=str(info.get("name") or ""),
                    langs=tuple(langs_raw),
                    kind=info.get("kind"),
                    license=info.get("license"),
                    url=info.get("url"),
                    scope=info.get("scope"),
                    meta=extra,
                )
        self._sources = result
        return result

    def docs(self, lang: str | None) -> dict[str, DocMeta]:
        key = lang or "*"
        if key in self._docs:
            return self._docs[key]
        result: dict[str, DocMeta] = {}
        if lang is not None:
            files: list[Path] = []
            for fname in (f"documents/{lang}.jsonl.gz", f"documents/{lang}.jsonl"):
                found = self._find_meta_dir(filename=fname)
                if found is not None and found.is_file():
                    files.append(found)
                    break
        else:
            meta_dir = self._find_meta_dir()
            docs_dir = (meta_dir / "documents") if meta_dir is not None else None
            files = (
                sorted(list(docs_dir.glob("*.jsonl.gz")) + list(docs_dir.glob("*.jsonl")))
                if docs_dir is not None and docs_dir.is_dir()
                else []
            )
        for path in files:
            stem = _file_stem(path)
            for rec in _open_jsonl(path):
                doc_id = rec.get("doc_id")
                if not doc_id:
                    continue
                locs_raw = rec.get("localities") or ()
                if isinstance(locs_raw, str):
                    locs_raw = (locs_raw,)
                extra = dict(rec.get("meta") or {})
                for k, v in rec.items():
                    if k not in {
                        "doc_id", "lang", "source_slug", "title", "author", "source_url",
                        "year", "year_min", "year_max", "localities", "char_count", "meta",
                    }:
                        extra[k] = v
                result[str(doc_id)] = DocMeta(
                    doc_id=str(doc_id),
                    lang=str(rec.get("lang") or lang or stem),
                    source_slug=_source_of(rec),
                    title=rec.get("title"),
                    author=rec.get("author"),
                    source_url=rec.get("source_url"),
                    year=int(rec["year"]) if rec.get("year") is not None else None,
                    year_min=int(rec["year_min"]) if rec.get("year_min") is not None else None,
                    year_max=int(rec["year_max"]) if rec.get("year_max") is not None else None,
                    localities=tuple(str(x) for x in locs_raw if x),
                    char_count=int(rec["char_count"]) if rec.get("char_count") is not None else None,
                    meta=extra,
                )
        self._docs[key] = result
        return result

    def meta_fields(self, lang: str | None = None) -> tuple[str, ...]:
        fields: set[str] = set()
        for doc in self.docs(lang).values():
            fields.update(doc.meta.keys())
        return tuple(sorted(fields))


def _matches_year(doc: DocMeta | None, year: int | tuple[int, int] | None) -> bool:
    if year is None:
        return True
    if doc is None:
        return False
    lo = doc.year_min if doc.year_min is not None else doc.year
    hi = doc.year_max if doc.year_max is not None else doc.year
    if lo is None and hi is None:
        return False
    if lo is None:
        lo = hi
    if hi is None:
        hi = lo
    assert lo is not None and hi is not None
    if isinstance(year, int):
        return lo <= year <= hi
    start, end = year
    return hi >= start and lo <= end


def _matches_locality(unit_locality: str | None, doc: DocMeta | None,
                      wanted: set[str] | None) -> bool:
    if wanted is None:
        return True
    candidates: list[str] = []
    if unit_locality:
        candidates.append(unit_locality.casefold())
    if doc is not None:
        candidates.extend(loc.casefold() for loc in doc.localities)
    if not candidates:
        return False
    return any(w in cand or cand == w for w in wanted for cand in candidates)


_GENRE_ALIASES: dict[str, frozenset[str]] = {
    "newspaper": frozenset({"newspaper", "newspaper_article", "newspaper_articles", "press", "periodical"}),
    "dictionary": frozenset({"dictionary", "dictionary_entry", "bilingual_lexicon", "lexicon", "wordlist"}),
    "folklore": frozenset({"folklore", "folklore_item", "folklore_text", "folk_song", "regilaul"}),
    "book": frozenset({"book", "books", "fiction", "literature", "historical_book_page", "dialect_book_page", "almanac"}),
    "dialect": frozenset({"dialect", "dialect_texts", "dialect_transcription", "dialect_comparison", "dialect_book_page", "spoken", "audio_with_human_transcript"}),
    "wiki": frozenset({"wiki", "wikipedia"}),
    "bible": frozenset({"bible", "historical_bible_book", "religious"}),
    "web": frozenset({"web", "blog", "social", "forum", "website"}),
}


def _expand_genre_aliases(wanted: set[str] | None) -> set[str] | None:
    if wanted is None:
        return None
    expanded = set(wanted)
    for w in wanted:
        if w in _GENRE_ALIASES:
            expanded.update(_GENRE_ALIASES[w])
    return expanded


def _matches_genre(source_meta: SourceMeta | None, doc: DocMeta | None,
                   wanted: set[str] | None) -> bool:
    if wanted is None:
        return True
    expanded = _expand_genre_aliases(wanted)
    assert expanded is not None
    candidates: list[str] = []
    if source_meta is not None and source_meta.kind:
        candidates.append(source_meta.kind.casefold())
    if doc is not None and doc.meta.get("genre"):
        candidates.append(str(doc.meta["genre"]).casefold())
    return any(c in expanded for c in candidates)


def _matches_extra_meta(doc: DocMeta | None, meta: Mapping[str, Any] | None) -> bool:
    if not meta:
        return True
    if doc is None:
        return False
    for key, expected in meta.items():
        actual = doc.meta.get(key)
        if actual is None:
            return False
        if isinstance(expected, (list, tuple, set, frozenset)):
            exp_set = {str(v).casefold() for v in expected}
            if isinstance(actual, (list, tuple, set, frozenset)):
                if not any(str(a).casefold() in exp_set for a in actual):
                    return False
            elif str(actual).casefold() not in exp_set:
                return False
        else:
            if isinstance(actual, (list, tuple, set, frozenset)):
                if str(expected).casefold() not in {str(a).casefold() for a in actual}:
                    return False
            elif str(actual).casefold() != str(expected).casefold():
                return False
    return True


class TextCorpusReader:
    """NLTK-style reader for South Estonian corpora split cleanly by level and variety."""

    def __init__(self, path: str | Path | None = None, *, workspace: str | Path | None = None,
                 token: str | None = None, repo_id: str | None = None,
                 scope: str | None = None, auto_download: bool = True):
        self._explicit_path = Path(path).expanduser() if path is not None else None
        self._workspace = workspace
        self._token = token
        self._repo_id = repo_id
        self._scope = scope
        self._auto_download = auto_download
        self._meta = _MetaStore(
            explicit_root=self._explicit_path,
            workspace=workspace,
            token=token,
            repo_id=repo_id,
            scope=scope,
            auto_download=auto_download,
        )

    def _resolve_source(self, *, filename: str | None = None) -> Path:
        if self._explicit_path is not None:
            if self._explicit_path.exists():
                if (
                    self._explicit_path.is_dir()
                    and (self._explicit_path / "corpora").is_dir()
                    and not any((self._explicit_path / d).is_dir() for d in ("sentences", "documents", "paragraphs", "utterances"))
                ):
                    return self._explicit_path / "corpora"
                return self._explicit_path
            raise ResourceUnavailable(f"Corpus path does not exist: {self._explicit_path}")
        try:
            return resolve_resource(
                "corpora",
                workspace=self._workspace,
                filename=filename,
                token=self._token,
                repo_id=self._repo_id,
                scope=self._scope,
                auto_download=False,
            )
        except ResourceUnavailable:
            db = _env_sqlite_db()
            if db is not None:
                return db
            if self._auto_download:
                return resolve_resource(
                    "corpora",
                    workspace=self._workspace,
                    filename=filename,
                    token=self._token,
                    repo_id=self._repo_id,
                    scope=self._scope,
                    auto_download=True,
                )
            raise

    def langs(self) -> tuple[str, ...]:
        """Return available South Estonian variety codes in this corpus."""
        root = self._resolve_source()
        if root.is_file() and root.suffix == ".db":
            con = sqlite3.connect(f"file:{root}?mode=ro", uri=True)
            try:
                rows = con.execute("SELECT DISTINCT lang FROM corpus_sentences ORDER BY lang").fetchall()
                return tuple(r[0] for r in rows if r[0])
            finally:
                con.close()
        found: set[str] = set()
        for d in ("sentences", "documents", "paragraphs", "utterances"):
            subdir = root / d
            if subdir.is_dir():
                for p in list(subdir.glob("*.jsonl.gz")) + list(subdir.glob("*.jsonl")):
                    stem = p.name.removesuffix(".jsonl.gz").removesuffix(".jsonl")
                    if stem:
                        found.add(stem)
        return tuple(sorted(found))

    def _iter_jsonl_files(self, root: Path, lang_code: str | None, level: str | None) -> list[Path]:
        if root.is_file():
            return [root]
        if level is not None:
            subdir = root / CORPUS_LEVEL_DIRS[level]
            search_root = subdir if subdir.is_dir() else root
        else:
            sents_dir = root / "sentences"
            search_root = sents_dir if sents_dir.is_dir() else root
        files = sorted(list(search_root.glob("*.jsonl.gz")) + list(search_root.glob("*.jsonl")))
        if lang_code is not None:
            filtered = [p for p in files if p.name == f"{lang_code}.jsonl.gz" or p.name == f"{lang_code}.jsonl"]
            if filtered:
                return filtered
        return files

    def levels(self) -> tuple[str, ...]:
        """Return available corpus levels (e.g. documents, paragraphs, sentences, utterances)."""
        src = self._resolve_source()
        if src.is_dir():
            found = [name for name in ("documents", "paragraphs", "sentences", "utterances") if (src / name).is_dir()]
            if found:
                return tuple(found)
        return ("sentences",)

    def source_info(self, slug: str | None = None) -> SourceMeta | dict[str, SourceMeta] | None:
        """Return metadata (license, kind, URL, langs) for one source slug or all sources."""
        all_sources = self._meta.sources()
        if slug is None:
            return dict(all_sources)
        return all_sources.get(slug)

    def doc_meta(self, doc_id: str, lang: str | None = None) -> DocMeta | None:
        """Return document metadata (year, localities, title, author, char_count, extra meta)."""
        lang_code = variety(lang) if lang is not None else None
        return self._meta.docs(lang_code).get(doc_id)

    def meta_fields(self, lang: str | None = None) -> tuple[str, ...]:
        """List extensible document-level metadata keys available for filtering via `meta={...}`."""
        lang_code = variety(lang) if lang is not None else None
        return self._meta.meta_fields(lang_code)

    def source_counts(self, lang: str | None = None, *, level: str = "sentence",
                      deduplicate: bool = False) -> dict[str, int]:
        """Return `{source_slug: count}` sorted by descending unit count for source discovery."""
        counts: Counter[str] = Counter()
        for unit in self.units(lang=lang, level=level, deduplicate=deduplicate):
            if unit.source_slug:
                counts[unit.source_slug] += 1
        return dict(counts.most_common())

    def sources(self, lang: str | None = None, *, level: str = "sentence") -> tuple[str, ...]:
        """List distinct source slugs available in the corpus."""
        lang_code = variety(lang) if lang is not None else None
        filename = f"{CORPUS_LEVEL_DIRS[level]}/{lang_code}.jsonl.gz" if lang_code is not None else None
        src = self._resolve_source(filename=filename)
        if src.suffix in {".db", ".sqlite"}:
            con = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
            try:
                if lang_code is not None:
                    rows = con.execute(
                        "SELECT DISTINCT source_slug FROM corpus_units WHERE lang = ? ORDER BY source_slug",
                        (lang_code,),
                    ).fetchall()
                else:
                    rows = con.execute("SELECT DISTINCT source_slug FROM corpus_units ORDER BY source_slug").fetchall()
                return tuple(r[0] for r in rows if r[0])
            finally:
                con.close()
        return tuple(sorted(self.source_counts(lang=lang_code, level=level)))

    def units(self, lang: str | None = None, *, level: str = "sentence",
              source: str | Iterable[str] | None = None,
              year: int | tuple[int, int] | None = None,
              locality: str | Iterable[str] | None = None,
              genre: str | Iterable[str] | None = None,
              meta: Mapping[str, Any] | None = None,
              deduplicate: bool | None = None,
              limit: int | None = None) -> Iterator[CorpusUnit]:
        """Yield `CorpusUnit` records filtered by variety, level, source, year, locality, genre, and extra meta.

        When `deduplicate` is None, cross-source duplicates (`duplicate_of != None`) are skipped
        automatically unless an explicit `source` filter is provided.
        """
        if level not in CORPUS_LEVEL_DIRS:
            raise ValueError(f"Unknown corpus level {level!r}. Choose from document, paragraph, sentence, utterance.")
        norm_level = level.rstrip("s")
        lang_code = variety(lang) if lang is not None else None
        allowed_sources = _normalize_str_set(source)
        wanted_localities = _normalize_folded_set(locality)
        wanted_genres = _normalize_folded_set(genre)
        should_dedup = (allowed_sources is None) if deduplicate is None else deduplicate
        needs_doc_meta = (year is not None) or (wanted_localities is not None) or (wanted_genres is not None) or bool(meta)
        needs_source_meta = wanted_genres is not None
        docs_index = self._meta.docs(lang_code) if needs_doc_meta else {}
        sources_index = self._meta.sources() if needs_source_meta else {}

        filename = f"{CORPUS_LEVEL_DIRS[level]}/{lang_code}.jsonl.gz" if lang_code is not None else None
        src = self._resolve_source(filename=filename)
        count = 0

        if src.suffix in {".db", ".sqlite"}:
            con = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
            try:
                clauses, params = ["u.unit_level = ?"], [norm_level]
                if lang_code is not None:
                    clauses.append("u.lang = ?")
                    params.append(lang_code)
                if allowed_sources is not None:
                    placeholders = ",".join("?" for _ in allowed_sources)
                    clauses.append(f"u.source_slug IN ({placeholders})")
                    params.extend(sorted(allowed_sources))
                where = " WHERE " + " AND ".join(clauses)
                sql = (
                    "SELECT u.unit_id, u.lang, u.source_slug, u.text, u.doc_id, u.unit_idx, u.unit_level, "
                    "u.lid_lang, u.lid_conf "
                    f"FROM corpus_units u{where}"
                )
                for row in con.execute(sql, params):
                    if not row[3]:
                        continue
                    doc_id = row[4]
                    src_slug = row[2] or ""
                    if needs_doc_meta:
                        doc = docs_index.get(doc_id) if doc_id else None
                        if not _matches_year(doc, year):
                            continue
                        if not _matches_locality(None, doc, wanted_localities):
                            continue
                        if not _matches_genre(sources_index.get(src_slug), doc, wanted_genres):
                            continue
                        if not _matches_extra_meta(doc, meta):
                            continue
                    yield CorpusUnit(
                        unit_id=str(row[0]),
                        lang=row[1],
                        source_slug=src_slug,
                        text=row[3],
                        doc_id=doc_id,
                        parent_id=None,
                        idx=int(row[5] or 0),
                        unit_level=row[6],
                        lid_lang=row[7] or None,
                        lid_conf=float(row[8]) / 1000.0 if row[8] is not None else None,
                    )
                    count += 1
                    if limit is not None and count >= limit:
                        return
            finally:
                con.close()
            return

        for path in self._iter_jsonl_files(src, lang_code, level):
            for rec in _open_jsonl(path):
                rec_lang = rec.get("lang") or _file_stem(path)
                if lang_code is not None and rec_lang != lang_code:
                    continue
                src_slug = _source_of(rec)
                if allowed_sources is not None and src_slug not in allowed_sources:
                    continue
                dup_of = rec.get("duplicate_of")
                if should_dedup and dup_of:
                    continue
                text = rec.get("text", "")
                if not text:
                    continue
                doc_id = rec.get("doc_id") or (rec.get("unit_id") if "lang" not in rec else None)
                unit_loc = rec.get("locality")
                if needs_doc_meta:
                    doc = docs_index.get(doc_id) if doc_id else None
                    if not _matches_year(doc, year):
                        continue
                    if not _matches_locality(unit_loc, doc, wanted_localities):
                        continue
                    if not _matches_genre(sources_index.get(src_slug), doc, wanted_genres):
                        continue
                    if not _matches_extra_meta(doc, meta):
                        continue
                yield CorpusUnit(
                    unit_id=str(rec.get("unit_id", "")),
                    lang=rec_lang,
                    source_slug=src_slug,
                    text=text,
                    doc_id=doc_id,
                    parent_id=rec.get("parent_id"),
                    idx=int(rec.get("idx", 0) or 0),
                    unit_level=rec.get("unit_level", norm_level),
                    release=rec.get("release"),
                    locality=unit_loc,
                    lid_lang=rec.get("lid_lang"),
                    lid_conf=float(rec["lid_conf"]) if rec.get("lid_conf") is not None else None,
                    duplicate_of=dup_of,
                )
                count += 1
                if limit is not None and count >= limit:
                    return

    def documents(self, lang: str | None = None, *, source: str | Iterable[str] | None = None,
                  year: int | tuple[int, int] | None = None,
                  locality: str | Iterable[str] | None = None,
                  genre: str | Iterable[str] | None = None,
                  meta: Mapping[str, Any] | None = None,
                  deduplicate: bool | None = None,
                  limit: int | None = None) -> Iterator[CorpusUnit]:
        """Yield full preprocessed documents."""
        yield from self.units(
            lang=lang, level="document", source=source, year=year, locality=locality,
            genre=genre, meta=meta, deduplicate=deduplicate, limit=limit,
        )

    def paragraphs(self, lang: str | None = None, *, source: str | Iterable[str] | None = None,
                   year: int | tuple[int, int] | None = None,
                   locality: str | Iterable[str] | None = None,
                   genre: str | Iterable[str] | None = None,
                   meta: Mapping[str, Any] | None = None,
                   deduplicate: bool | None = None,
                   limit: int | None = None) -> Iterator[str]:
        """Yield preprocessed paragraph texts."""
        for unit in self.units(
            lang=lang, level="paragraph", source=source, year=year, locality=locality,
            genre=genre, meta=meta, deduplicate=deduplicate, limit=limit,
        ):
            yield unit.text

    def sents(self, lang: str | None = None, *, source: str | Iterable[str] | None = None,
              year: int | tuple[int, int] | None = None,
              locality: str | Iterable[str] | None = None,
              genre: str | Iterable[str] | None = None,
              meta: Mapping[str, Any] | None = None,
              deduplicate: bool | None = None,
              limit: int | None = None) -> Iterator[str]:
        """Yield preprocessed sentence texts."""
        for unit in self.units(
            lang=lang, level="sentence", source=source, year=year, locality=locality,
            genre=genre, meta=meta, deduplicate=deduplicate, limit=limit,
        ):
            yield unit.text

    def utterances(self, lang: str | None = None, *, source: str | Iterable[str] | None = None,
                   year: int | tuple[int, int] | None = None,
                   locality: str | Iterable[str] | None = None,
                   genre: str | Iterable[str] | None = None,
                   meta: Mapping[str, Any] | None = None,
                   deduplicate: bool | None = None,
                   limit: int | None = None) -> Iterator[str]:
        """Yield spoken dialect corpus utterance texts."""
        for unit in self.units(
            lang=lang, level="utterance", source=source, year=year, locality=locality,
            genre=genre, meta=meta, deduplicate=deduplicate, limit=limit,
        ):
            yield unit.text

    def words(self, lang: str | None = None, *, level: str = "sentence",
              source: str | Iterable[str] | None = None,
              year: int | tuple[int, int] | None = None,
              locality: str | Iterable[str] | None = None,
              genre: str | Iterable[str] | None = None,
              meta: Mapping[str, Any] | None = None,
              deduplicate: bool | None = None,
              include_punctuation: bool = False,
              limit: int | None = None) -> Iterator[str]:
        """Tokenize corpus texts into words."""
        for unit in self.units(
            lang=lang, level=level, source=source, year=year, locality=locality,
            genre=genre, meta=meta, deduplicate=deduplicate, limit=limit,
        ):
            for token in span_tokenize(unit.text, include_punctuation=include_punctuation):
                yield token.text


class WordBagReader:
    """NLTK-style reader for precomputed South Estonian bag-of-words / frequency wordlists."""

    def __init__(self, path: str | Path | None = None, *, workspace: str | Path | None = None,
                 token: str | None = None, repo_id: str | None = None,
                 scope: str | None = None, auto_download: bool = True):
        self._explicit_path = Path(path).expanduser() if path is not None else None
        self._workspace = workspace
        self._token = token
        self._repo_id = repo_id
        self._scope = scope
        self._auto_download = auto_download
        self._index: dict[str, dict[str, WordEntry]] = {}

    def _resolve_lang_file(self, lang_code: str) -> Path:
        if self._explicit_path is not None:
            if self._explicit_path.is_file():
                return self._explicit_path
            for name in (f"{lang_code}.jsonl.gz", f"{lang_code}.jsonl"):
                candidate = self._explicit_path / name
                if candidate.is_file():
                    return candidate
            raise ResourceUnavailable(f"No word bag file found for {lang_code!r} in {self._explicit_path}.")
        return resolve_resource(
            "words",
            workspace=self._workspace,
            filename=f"{lang_code}.jsonl.gz",
            token=self._token,
            repo_id=self._repo_id,
            scope=self._scope,
            auto_download=self._auto_download,
        )

    def _load_lang(self, lang: str) -> dict[str, WordEntry]:
        lang_code = variety(lang)
        if lang_code in self._index:
            return self._index[lang_code]
        path = self._resolve_lang_file(lang_code)
        table: dict[str, WordEntry] = {}
        for rec in _open_jsonl(path):
            form = rec.get("form") or rec.get("text") or ""
            if not form:
                continue
            key = unicodedata.normalize("NFC", form).casefold()
            entry = WordEntry(
                form=form,
                lang=rec.get("lang", lang_code),
                freq=int(rec.get("freq", 1) or 1),
                lookup_key=rec.get("lookup_key") or key,
                sources=tuple(rec.get("sources") or ()),
                example_sent_id=rec.get("example_sent_id"),
            )
            prev = table.get(key)
            if prev is None or entry.freq > prev.freq:
                table[key] = entry
        self._index[lang_code] = table
        return table

    def langs(self) -> tuple[str, ...]:
        """Return available variety codes in the word bag directory."""
        if self._explicit_path is not None:
            base = self._explicit_path
            if base.is_dir() and (base / "corpora" / "words").is_dir():
                base = base / "corpora" / "words"
            elif base.is_dir() and (base / "words").is_dir():
                base = base / "words"
            if base.is_dir():
                found = {
                    p.name.removesuffix(".jsonl.gz").removesuffix(".jsonl")
                    for p in list(base.glob("*.jsonl.gz")) + list(base.glob("*.jsonl"))
                }
                return tuple(sorted(found))
            return ()
        words_dir = resolve_resource(
            "words",
            workspace=self._workspace,
            token=self._token,
            repo_id=self._repo_id,
            scope=self._scope,
            auto_download=self._auto_download,
        )
        found = {
            p.name.removesuffix(".jsonl.gz").removesuffix(".jsonl")
            for p in list(words_dir.glob("*.jsonl.gz")) + list(words_dir.glob("*.jsonl"))
        }
        return tuple(sorted(found))

    def top(self, lang: str = "vro", n: int = 50, *, min_freq: int = 1) -> tuple[WordEntry, ...]:
        """Return the top `n` most frequent word entries for `lang`."""
        if n <= 0:
            return ()
        return self.entries(lang, min_freq=min_freq)[:n]

    def entries(self, lang: str = "vro", *, min_freq: int = 1) -> tuple[WordEntry, ...]:
        """Return word entries sorted by descending frequency."""
        table = self._load_lang(lang)
        items = [e for e in table.values() if e.freq >= min_freq]
        items.sort(key=lambda e: (-e.freq, e.form))
        return tuple(items)

    def words(self, lang: str = "vro", *, min_freq: int = 1) -> tuple[str, ...]:
        """Return attested surface forms for `lang` (like `nltk.corpus.words.words()`)."""
        return tuple(e.form for e in self.entries(lang, min_freq=min_freq))

    def exists(self, word: str, lang: str = "vro") -> bool:
        """Check whether `word` is attested in the corpus bag of words."""
        key = unicodedata.normalize("NFC", word).strip().casefold()
        return key in self._load_lang(lang)

    def freq(self, word: str, lang: str = "vro") -> int:
        """Return corpus frequency of `word` in `lang` (0 if unattested)."""
        key = unicodedata.normalize("NFC", word).strip().casefold()
        entry = self._load_lang(lang).get(key)
        return entry.freq if entry is not None else 0


class ParallelCorpusReader:
    """NLTK-style reader for South Estonian parallel corpora with the same level & metadata controls as `corpora`."""

    def __init__(self, path: str | Path | None = None, *, workspace: str | Path | None = None,
                 token: str | None = None, repo_id: str | None = None,
                 scope: str | None = None, auto_download: bool = True):
        self._explicit_path = Path(path).expanduser() if path is not None else None
        self._workspace = workspace
        self._token = token
        self._repo_id = repo_id
        self._scope = scope
        self._auto_download = auto_download
        self._meta = _MetaStore(
            explicit_root=self._explicit_path,
            workspace=workspace,
            token=token,
            repo_id=repo_id,
            scope=scope,
            auto_download=auto_download,
        )
        self._engines: dict[str, EngineMeta] | None = None

    def _resolve_resource_path(self, resource: str, *, filename: str | None = None,
                               allow_download: bool | None = None) -> Path | None:
        if self._explicit_path is not None:
            if resource == "parallel":
                if self._explicit_path.exists():
                    return self._explicit_path
                raise ResourceUnavailable(f"Parallel corpus path does not exist: {self._explicit_path}")
            base = self._explicit_path if self._explicit_path.is_dir() else self._explicit_path.parent
            cand = base.parent / resource
            if filename:
                target = cand / filename
                return target if target.exists() else None
            return cand if cand.exists() else None

        dl = self._auto_download if allow_download is None else allow_download
        try:
            return resolve_resource(
                resource,
                workspace=self._workspace,
                filename=filename,
                token=self._token,
                repo_id=self._repo_id,
                scope=self._scope,
                auto_download=False,
            )
        except ResourceUnavailable:
            if resource == "parallel":
                db = _env_sqlite_db()
                if db is not None:
                    return db
            if dl:
                try:
                    return resolve_resource(
                        resource,
                        workspace=self._workspace,
                        filename=filename,
                        token=self._token,
                        repo_id=self._repo_id,
                        scope=self._scope,
                        auto_download=True,
                    )
                except ResourceUnavailable:
                    if resource != "parallel":
                        return None
                    raise
            if resource != "parallel":
                return None
            raise

    def langs(self) -> tuple[str, ...]:
        """Return available South Estonian variety codes in the parallel corpus."""
        src = self._resolve_resource_path("parallel", allow_download=self._auto_download)
        if src is None:
            return ()
        if src.is_file() and src.suffix in {".db", ".sqlite"}:
            con = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
            try:
                rows = con.execute("SELECT DISTINCT lang FROM corpus_translations ORDER BY lang").fetchall()
                return tuple(str(r[0]) for r in rows if r[0])
            finally:
                con.close()
        base = src if src.is_dir() else src.parent
        found: set[str] = set()
        for p in list(base.glob("*.jsonl.gz")) + list(base.glob("*.jsonl")):
            stem = p.name.removesuffix(".jsonl.gz").removesuffix(".jsonl")
            if "_" in stem:
                found.add(stem.rsplit("_", 1)[0])
        return tuple(sorted(found))

    def sources(self, lang: str | None = None) -> tuple[str, ...]:
        """Return sorted source slugs from `meta/sources.json`, optionally filtered by variety."""
        lang_code = variety(lang) if lang is not None else None
        all_sources = self._meta.sources()
        slugs = [
            s.slug for s in all_sources.values()
            if lang_code is None or lang_code in s.langs
        ]
        slugs.sort()
        return tuple(slugs)

    def source_info(self, slug: str | None = None) -> SourceMeta | dict[str, SourceMeta] | None:
        """Return `SourceMeta` metadata for a source slug, or all sources if `slug` is omitted."""
        sources = self._meta.sources()
        if slug is None:
            return dict(sources)
        return sources.get(slug)

    def engines(self) -> dict[str, EngineMeta]:
        """Return metadata for translation engines from `parallel/engines.json`."""
        if self._engines is not None:
            return dict(self._engines)
        path = self._resolve_resource_path("parallel", filename="engines.json", allow_download=self._auto_download)
        if path is not None and path.is_dir():
            path = path / "engines.json"
        result: dict[str, EngineMeta] = {}
        if path is not None and path.is_file() and path.suffix not in {".db", ".sqlite"}:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for eng, info in raw.items():
                    if not isinstance(info, dict):
                        continue
                    result[eng] = EngineMeta(
                        engine=eng,
                        origin=str(info.get("origin") or ""),
                        family=info.get("family"),
                        base_model=info.get("base_model"),
                        pivot_lang=info.get("pivot_lang"),
                        notes=info.get("notes"),
                    )
        self._engines = result
        return dict(result)

    def quality_scores(self, lang: str | None = None, *, target_lang: str | None = None,
                       engine: str | Iterable[str] | None = None,
                       limit: int | None = None) -> Iterator[QualityRubric]:
        """Stream fine-grained 4-decimal translation quality rubric records from `parallel-quality`."""
        lang_code = variety(lang) if lang is not None else None
        allowed_engines = _normalize_str_set(engine)
        filename = f"{lang_code}_{target_lang}.jsonl.gz" if (lang_code and target_lang) else None
        src = self._resolve_resource_path("parallel-quality", filename=filename, allow_download=self._auto_download)
        if src is None:
            raise ResourceUnavailable(
                "Translation quality rubric pack 'parallel-quality' is not available locally. "
                "Run `south_estonian_nltk.download('parallel-quality')`."
            )
        files = [src] if src.is_file() else sorted(list(src.glob("*.jsonl.gz")) + list(src.glob("*.jsonl")))
        count = 0
        for path in files:
            for rec in _open_pairs(path):
                if lang_code is not None and rec.get("lang") != lang_code:
                    continue
                if target_lang is not None and rec.get("target_lang") != target_lang:
                    continue
                rec_engine = rec.get("engine")
                if allowed_engines is not None and rec_engine not in allowed_engines:
                    continue
                scores = {k: round(float(v), 4) for k, v in (rec.get("scores") or {}).items() if v is not None}
                q_ov = round(float(rec["q_overall"]), 4) if rec.get("q_overall") is not None else None
                yield QualityRubric(
                    unit_id=str(rec.get("unit_id", "")),
                    engine=rec_engine,
                    lang=str(rec.get("lang", "")),
                    target_lang=str(rec.get("target_lang", "")),
                    origin=str(rec.get("origin", "")),
                    q_overall=q_ov,
                    scores=scores,
                )
                count += 1
                if limit is not None and count >= limit:
                    return

    def _names_mt(self, engines: set[str]) -> bool:
        """Is one of these engines a machine translation model?"""
        if any(engines & set(full) for full in ENGINE_ALIASES.values()):
            return True
        try:
            known = self.engines()
        except ResourceUnavailable:
            return False
        return any(e in known and known[e].origin == "mt" for e in engines)

    def _preferred(self, prefer: str | Iterable[str], include_mt: bool, limit: int | None,
                   filters: dict[str, Any]) -> Iterator[ParallelPair]:
        """Yield one translation per text: the one whose origin or engine comes first in `prefer`."""
        order = [_expand_engines(name) or set() for name in ([prefer] if isinstance(prefer, str) else prefer)]
        named = set().union(*order)
        origins = _normalize_str_set(filters["origin"])
        if (origins is None or "mt" in origins) and ("mt" in named or self._names_mt(named)):
            filters["origin"] = origins or {"human", "llm", "mt"}
        best: dict[tuple[str, str, str], tuple[int, ParallelPair]] = {}
        for pair in self.pairs(include_mt=include_mt, **filters):
            rank = next((i for i, names in enumerate(order) if names & {pair.origin, pair.engine}), len(order))
            key = (pair.lang, pair.target_lang, pair.unit_id)
            if key not in best or rank < best[key][0]:
                best[key] = (rank, pair)
        for _rank, pair in itertools.islice(best.values(), limit):
            yield pair

    def pairs(self, lang: str | None = None, *, target_lang: str | None = None,
              level: str | Iterable[str] | None = None,
              origin: str | Iterable[str] | None = None,
              engine: str | Iterable[str] | None = None,
              source: str | Iterable[str] | None = None,
              year: int | tuple[int, int] | None = None,
              locality: str | Iterable[str] | None = None,
              genre: str | Iterable[str] | None = None,
              meta: Mapping[str, Any] | None = None,
              min_quality: float | None = None,
              max_problem_prob: float | None = None,
              min_reliability: int | None = None,
              deduplicate: bool | None = None,
              include_mt: bool = False,
              prefer: str | Iterable[str] | None = None,
              limit: int | None = None) -> Iterator[ParallelPair]:
        """Yield `ParallelPair` records with full corpus + translation-layer filtering.

        - `origin`: `'human'`, `'llm'`, `'mt'`, or an iterable of them.
        - `engine`: engine names from `engines()`, or the short name `'smugri3'`.
        - `prefer`: origins or engines, best first, such as `("human", "gpt-6-astra", "smugri3")`. Yields one
          translation per text. Texts with none of these still yield another translation; use `origin` or
          `engine` to leave those out. Reads all matching pairs before yielding the first.
        - `level`: `'sentence'`, `'paragraph'`, `'utterance'`, `'document'`, `'lexical'`, or an iterable.
        - `min_quality`: minimum quality score (`1.0 - q_overall` when `q_overall` is a problem probability in `[0, 1]`).
        - `max_problem_prob`: maximum `q_overall` problem probability.
        - `include_mt`: also stream from the optional `parallel-mt` pack (automatic if `origin`, `engine` or `prefer` names machine translation).
        """
        if prefer is not None:
            yield from self._preferred(prefer, include_mt, limit, {
                "lang": lang, "target_lang": target_lang, "level": level, "origin": origin, "engine": engine,
                "source": source, "year": year, "locality": locality, "genre": genre, "meta": meta,
                "min_quality": min_quality, "max_problem_prob": max_problem_prob,
                "min_reliability": min_reliability, "deduplicate": deduplicate,
            })
            return
        lang_code = variety(lang) if lang is not None else None
        origins = _normalize_str_set(origin)
        allowed_engines = _expand_engines(engine)
        allowed_sources = _normalize_str_set(source)
        allowed_levels = (
            {_canonical_parallel_level(lv) for lv in ([level] if isinstance(level, str) else level)}
            if level is not None
            else None
        )
        wanted_localities = _normalize_folded_set(locality)
        wanted_genres = _normalize_folded_set(genre)
        should_dedup = (allowed_sources is None) if deduplicate is None else deduplicate
        needs_doc_meta = (year is not None) or (wanted_localities is not None) or (wanted_genres is not None) or bool(meta)
        needs_source_meta = wanted_genres is not None
        docs_index = self._meta.docs(lang_code) if needs_doc_meta else {}
        sources_index = self._meta.sources() if needs_source_meta else {}

        # Asking for MT by name must find it or fail; `include_mt` only adds it when it is there.
        named_mt = "mt" in origins if origins is not None else bool(allowed_engines and self._names_mt(allowed_engines))
        want_mt = include_mt or named_mt
        only_mt = origins == {"mt"}
        filename = f"{lang_code}_{target_lang}.jsonl.gz" if (lang_code and target_lang) else None

        sources_to_read: list[Path] = []
        if not only_mt:
            primary = self._resolve_resource_path("parallel", filename=filename)
            if primary is not None:
                sources_to_read.append(primary)
        if want_mt:
            mt_src = self._resolve_resource_path(
                "parallel-mt",
                filename=filename,
                allow_download=self._auto_download if named_mt else False,
            )
            if mt_src is not None and mt_src not in sources_to_read:
                sources_to_read.append(mt_src)
            elif named_mt and mt_src is None and not any(p.suffix in {".db", ".sqlite"} for p in sources_to_read):
                # Only fall back to primary when it is a SQLite DB that may contain mt rows
                if self._explicit_path is not None and self._explicit_path.suffix in {".db", ".sqlite"}:
                    primary = self._resolve_resource_path("parallel", filename=filename)
                    if primary is not None and primary not in sources_to_read:
                        sources_to_read.append(primary)
                else:
                    raise ResourceUnavailable(
                        "Machine-translated parallel pack 'parallel-mt' is not available locally. "
                        "Run `south_estonian_nltk.download('parallel-mt')` or pass an explicit path."
                    )

        count = 0

        for src in sources_to_read:
            if src.suffix in {".db", ".sqlite"}:
                con = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
                try:
                    clauses, params = [], []
                    if lang_code is not None:
                        clauses.append("t.lang = ?")
                        params.append(lang_code)
                    if target_lang is not None:
                        clauses.append("t.target_lang = ?")
                        params.append(target_lang)
                    if origins is not None:
                        placeholders = ",".join("?" for _ in origins)
                        clauses.append(f"t.origin IN ({placeholders})")
                        params.extend(sorted(origins))
                    if allowed_engines is not None:
                        placeholders = ",".join("?" for _ in allowed_engines)
                        clauses.append(f"t.engine IN ({placeholders})")
                        params.extend(sorted(allowed_engines))
                    if allowed_sources is not None:
                        placeholders = ",".join("?" for _ in allowed_sources)
                        clauses.append(f"u.source_slug IN ({placeholders})")
                        params.extend(sorted(allowed_sources))
                    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
                    sql = (
                        "SELECT u.unit_id, t.lang, t.target_lang, u.text, t.translated_text, "
                        "t.origin, u.unit_level, u.source_slug, t.engine, u.doc_id, t.reliability, t.q_overall "
                        "FROM corpus_translations t JOIN corpus_units u ON u.id = t.unit_rowid"
                        f"{where}"
                    )
                    for row in con.execute(sql, params):
                        if not row[3] or not row[4]:
                            continue
                        norm_lvl = _canonical_parallel_level(row[6])
                        if allowed_levels is not None and norm_lvl not in allowed_levels:
                            continue
                        rel_val = int(row[10]) if row[10] is not None else None
                        q_raw = row[11]
                        q_prob = (round(float(q_raw) / 1000.0, 4) if q_raw > 1 else round(float(q_raw), 4)) if q_raw is not None else None
                        if min_reliability is not None and (rel_val is None or rel_val < min_reliability):
                            continue
                        if max_problem_prob is not None and (q_prob is None or q_prob > max_problem_prob):
                            continue
                        if min_quality is not None and (q_prob is None or (1.0 - q_prob) < min_quality):
                            continue
                        doc_id = row[9]
                        src_slug = row[7] or ""
                        if needs_doc_meta:
                            doc = docs_index.get(doc_id) if doc_id else None
                            if not _matches_year(doc, year):
                                continue
                            if not _matches_locality(None, doc, wanted_localities):
                                continue
                            if not _matches_genre(sources_index.get(src_slug), doc, wanted_genres):
                                continue
                            if not _matches_extra_meta(doc, meta):
                                continue
                        yield ParallelPair(
                            unit_id=str(row[0]),
                            lang=row[1],
                            target_lang=row[2],
                            source_text=row[3],
                            target_text=row[4],
                            origin=row[5] or "",
                            unit_level=norm_lvl,
                            source_slug=src_slug,
                            engine=row[8] or (src_slug if (row[5] or "") == "human" and src_slug else None),
                            doc_id=doc_id,
                            reliability=rel_val,
                            q_overall=q_prob,
                        )
                        count += 1
                        if limit is not None and count >= limit:
                            return
                finally:
                    con.close()
                continue

            files = [src] if src.is_file() else sorted(list(src.glob("*.jsonl.gz")) + list(src.glob("*.jsonl")))
            for path in files:
                for rec in _open_pairs(path):
                    if lang_code is not None and rec.get("lang") != lang_code:
                        continue
                    if target_lang is not None and rec.get("target_lang") != target_lang:
                        continue
                    if origins is not None and rec.get("origin") not in origins:
                        continue
                    src_slug = _source_of(rec)
                    eff_engine = rec.get("engine") or (src_slug if rec.get("origin") == "human" and src_slug else None)
                    if allowed_engines is not None and eff_engine not in allowed_engines:
                        continue
                    if allowed_sources is not None and src_slug not in allowed_sources:
                        continue
                    norm_lvl = _canonical_parallel_level(rec.get("unit_level"))
                    if allowed_levels is not None and norm_lvl not in allowed_levels:
                        continue
                    dup_of = rec.get("duplicate_of")
                    if should_dedup and dup_of:
                        continue
                    if not rec.get("source_text") or not rec.get("target_text"):
                        continue
                    rel_val = int(rec["reliability"]) if rec.get("reliability") is not None else None
                    q_prob = round(float(rec["q_overall"]), 4) if rec.get("q_overall") is not None else None
                    if min_reliability is not None and (rel_val is None or rel_val < min_reliability):
                        continue
                    if max_problem_prob is not None and (q_prob is None or q_prob > max_problem_prob):
                        continue
                    if min_quality is not None and (q_prob is None or (1.0 - q_prob) < min_quality):
                        continue
                    doc_id = rec.get("doc_id")
                    if needs_doc_meta:
                        doc = docs_index.get(doc_id) if doc_id else None
                        if not _matches_year(doc, year):
                            continue
                        if not _matches_locality(rec.get("locality"), doc, wanted_localities):
                            continue
                        if not _matches_genre(sources_index.get(src_slug), doc, wanted_genres):
                            continue
                        if not _matches_extra_meta(doc, meta):
                            continue
                    yield ParallelPair(
                        unit_id=str(rec.get("unit_id", "")),
                        lang=rec.get("lang", ""),
                        target_lang=rec.get("target_lang", ""),
                        source_text=rec["source_text"],
                        target_text=rec["target_text"],
                        origin=rec.get("origin", ""),
                        unit_level=norm_lvl,
                        source_slug=src_slug,
                        engine=eff_engine,
                        doc_id=doc_id,
                        reliability=rel_val,
                        q_overall=q_prob,
                        duplicate_of=dup_of,
                    )
                    count += 1
                    if limit is not None and count >= limit:
                        return

    def sents(self, lang: str | None = None, *, target_lang: str | None = None, **kwargs: Any) -> Iterator[ParallelPair]:
        """Yield sentence-level parallel pairs (same controls as `corpora.sents` + translation filters)."""
        yield from self.pairs(lang=lang, target_lang=target_lang, level="sentence", **kwargs)

    def paragraphs(self, lang: str | None = None, *, target_lang: str | None = None, **kwargs: Any) -> Iterator[ParallelPair]:
        """Yield paragraph-level parallel pairs."""
        yield from self.pairs(lang=lang, target_lang=target_lang, level="paragraph", **kwargs)

    def utterances(self, lang: str | None = None, *, target_lang: str | None = None, **kwargs: Any) -> Iterator[ParallelPair]:
        """Yield spoken utterance-level parallel pairs."""
        yield from self.pairs(lang=lang, target_lang=target_lang, level="utterance", **kwargs)

    def documents(self, lang: str | None = None, *, target_lang: str | None = None, **kwargs: Any) -> Iterator[ParallelPair]:
        """Yield document-level parallel pairs."""
        yield from self.pairs(lang=lang, target_lang=target_lang, level="document", **kwargs)

    def concordance(self, query: str, *, lang: str | None = None, target_lang: str | None = None,
                    level: str | Iterable[str] | None = None,
                    origin: str | Iterable[str] | None = None,
                    engine: str | Iterable[str] | None = None,
                    source: str | Iterable[str] | None = None,
                    year: int | tuple[int, int] | None = None,
                    locality: str | Iterable[str] | None = None,
                    search_in: str = "source", limit: int = 20,
                    case_sensitive: bool = False) -> tuple[ParallelConcordanceHit, ...]:
        """Search aligned parallel pairs on the source, target, or both sides."""
        if not query:
            raise ValueError("Provide a non-empty concordance query.")
        if search_in not in {"source", "target", "both"}:
            raise ValueError("search_in must be 'source', 'target', or 'both'.")
        pattern = re.compile(re.escape(query), 0 if case_sensitive else re.IGNORECASE)
        hits: list[ParallelConcordanceHit] = []
        for pair in self.pairs(
            lang=lang, target_lang=target_lang, level=level, origin=origin,
            engine=engine, source=source, year=year, locality=locality,
        ):
            match_src = pattern.search(pair.source_text) if search_in in {"source", "both"} else None
            match_tgt = pattern.search(pair.target_text) if search_in in {"target", "both"} else None
            if match_src:
                hits.append(ParallelConcordanceHit(pair=pair, matched_side="source", match=match_src.group()))
            elif match_tgt:
                hits.append(ParallelConcordanceHit(pair=pair, matched_side="target", match=match_tgt.group()))
            if len(hits) >= limit:
                break
        return tuple(hits)


corpora = TextCorpusReader()
parallel = ParallelCorpusReader()
words = WordBagReader()
