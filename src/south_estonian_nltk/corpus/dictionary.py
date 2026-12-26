from __future__ import annotations

import json
import os
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from ..giella import ResourceUnavailable
from ..hub import resolve_resource, unpacked
from ..text import variety


def _norm_key(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip().casefold()


def _parse_json_tuple(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    text = raw.strip()
    if not text:
        return ()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return tuple(str(x).strip() for x in parsed if str(x).strip())
        except json.JSONDecodeError:
            pass
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _normalize_sources(source: str | Iterable[str] | None) -> set[str] | None:
    if source is None:
        return None
    if isinstance(source, str):
        return {source}
    return set(source)


@dataclass(frozen=True, slots=True)
class DictDefinition:
    target_lang: str
    text: str
    sense: str | None = None


@dataclass(frozen=True, slots=True)
class DictExample:
    source_text: str
    target_text: str | None = None
    target_lang: str | None = None
    locality: str | None = None


@dataclass(frozen=True, slots=True)
class DictInflection:
    form: str
    lookup_key: str
    grammatical_tag: str | None = None
    notation: str | None = None


@dataclass(frozen=True, slots=True)
class DictEntry:
    entry_id: str
    lang: str
    headword: str
    lookup_key: str
    pos: str | None = None
    homonym: str | None = None
    inflection_type: str | None = None
    variants: tuple[str, ...] = ()
    localities: tuple[str, ...] = ()
    cross_references: tuple[str, ...] = ()
    notes: str | None = None
    source_slug: str = ""
    source_url: str | None = None
    definitions: tuple[DictDefinition, ...] = ()
    examples: tuple[DictExample, ...] = ()
    inflections: tuple[DictInflection, ...] = ()


@dataclass(frozen=True, slots=True)
class DictCognate:
    concept_key: str
    concept_lang: str
    lang: str
    entry_id: str
    headword: str
    pos: str | None = None
    definition_text: str = ""


def _env_sqlite_db() -> Path | None:
    env_path = os.environ.get("SE_SOUTH_ESTONIAN_DB")
    if env_path:
        cand = Path(env_path).expanduser()
        if cand.is_file():
            return cand
    return None


class DictionaryReader:
    """NLTK-style read-only SQLite reader for the combined 7-variety South Estonian dictionary."""

    def __init__(self, path: str | Path | None = None, *,
                 token: str | None = None, repo_id: str | None = None,
                 auto_download: bool = True):
        self._explicit_path = Path(path).expanduser() if path is not None else None
        self._token = token
        self._repo_id = repo_id
        self._auto_download = auto_download
        self._con: sqlite3.Connection | None = None
        self._con_path: Path | None = None
        self._tables: frozenset[str] | None = None
        self._any_lang: dict[str, str] = {}

    def close(self) -> None:
        """Close the cached read-only SQLite connection if open."""
        if self._con is not None:
            try:
                self._con.close()
            finally:
                self._con = None
                self._con_path = None
                self._tables = None
                self._any_lang = {}

    def __del__(self) -> None:
        self.close()

    def _resolve_db(self) -> Path:
        if self._explicit_path is not None:
            if self._explicit_path.is_file():
                return self._explicit_path
            raise ResourceUnavailable(f"Dictionary SQLite path does not exist: {self._explicit_path}")
        try:
            return resolve_resource(
                "dictionary",
                token=self._token,
                repo_id=self._repo_id,
                auto_download=False,
            )
        except ResourceUnavailable:
            env_db = _env_sqlite_db()
            if env_db is not None:
                return env_db
            if self._auto_download:
                return resolve_resource(
                    "dictionary",
                    token=self._token,
                    repo_id=self._repo_id,
                    auto_download=True,
                )
            raise

    def _connect(self) -> sqlite3.Connection:
        db_path = unpacked(self._resolve_db())
        if self._con is not None and self._con_path == db_path:
            return self._con
        self.close()
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        self._con = con
        self._con_path = db_path
        self._tables = frozenset(
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
            if r[0]
        )
        return con

    def _has_table(self, con: sqlite3.Connection, name: str) -> bool:
        if self._tables is not None and con is self._con:
            return name in self._tables
        row = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?",
            (name,),
        ).fetchone()
        return row is not None

    def _in_any_lang(self, con: sqlite3.Connection, table: str) -> str:
        """Return a condition that is always true, "AND lang IN (every language of the table)".

        The indexes start with the language. Without it SQLite reads all of an index to find a word.
        """
        if table not in self._any_lang:
            try:
                langs = [r[0] for r in con.execute(f"SELECT DISTINCT lang FROM {table}")]
            except sqlite3.OperationalError:  # a dictionary of the user's own may lack the column
                langs = []
            usable = langs and all(isinstance(lang, str) for lang in langs)
            quoted = ",".join("'" + lang.replace("'", "''") + "'" for lang in langs) if usable else ""
            self._any_lang[table] = f" AND lang IN ({quoted})" if usable else ""
        return self._any_lang[table]

    def _hydrate_entries(self, con: sqlite3.Connection, entry_rows: list[tuple]) -> tuple[DictEntry, ...]:
        if not entry_rows:
            return ()
        rowids = [int(r[0]) for r in entry_rows]
        placeholders = ",".join("?" for _ in rowids)

        defs_by_id: dict[int, list[DictDefinition]] = {rid: [] for rid in rowids}
        if self._has_table(con, "dict_definitions"):
            for erid, tgt_lang, def_txt, sense in con.execute(
                f"SELECT entry_rowid, target_lang, definition_text, sense "
                f"FROM dict_definitions WHERE entry_rowid IN ({placeholders}) ORDER BY id",
                rowids,
            ):
                if def_txt:
                    defs_by_id[int(erid)].append(DictDefinition(tgt_lang or "", def_txt, sense))

        exs_by_id: dict[int, list[DictExample]] = {rid: [] for rid in rowids}
        if self._has_table(con, "dict_examples"):
            for erid, src_txt, tgt_txt, tgt_lang, loc in con.execute(
                f"SELECT entry_rowid, source_text, target_text, target_lang, locality "
                f"FROM dict_examples WHERE entry_rowid IN ({placeholders}) ORDER BY id",
                rowids,
            ):
                if src_txt:
                    exs_by_id[int(erid)].append(DictExample(src_txt, tgt_txt, tgt_lang, loc))

        infl_by_id: dict[int, list[DictInflection]] = {rid: [] for rid in rowids}
        if self._has_table(con, "dict_inflections"):
            for erid, form, lkey, gtag, notation in con.execute(
                f"SELECT entry_rowid, form, lookup_key, grammatical_tag, notation "
                f"FROM dict_inflections WHERE entry_rowid IN ({placeholders}) ORDER BY id",
                rowids,
            ):
                if form:
                    infl_by_id[int(erid)].append(DictInflection(form, lkey or _norm_key(form), gtag, notation))

        results: list[DictEntry] = []
        for row in entry_rows:
            erid = int(row[0])
            results.append(DictEntry(
                entry_id=str(row[1]),
                lang=str(row[2]),
                headword=str(row[3]),
                lookup_key=str(row[4]),
                homonym=row[5],
                pos=row[6],
                inflection_type=row[7],
                variants=_parse_json_tuple(row[8]),
                localities=_parse_json_tuple(row[9]),
                cross_references=_parse_json_tuple(row[10]),
                notes=row[11],
                source_slug=str(row[12] or ""),
                source_url=row[13],
                definitions=tuple(defs_by_id[erid]),
                examples=tuple(exs_by_id[erid]),
                inflections=tuple(infl_by_id[erid]),
            ))
        return tuple(results)

    def langs(self) -> tuple[str, ...]:
        """Return distinct South Estonian varieties present in the dictionary."""
        con = self._connect()
        rows = con.execute("SELECT DISTINCT lang FROM dict_entries ORDER BY lang").fetchall()
        return tuple(r[0] for r in rows if r[0])

    def sources(self, lang: str | None = None) -> tuple[str, ...]:
        """Return distinct dictionary source slugs."""
        lang_code = variety(lang) if lang is not None else None
        con = self._connect()
        if lang_code is not None:
            rows = con.execute(
                "SELECT DISTINCT source_slug FROM dict_entries WHERE lang = ? ORDER BY source_slug",
                (lang_code,),
            ).fetchall()
        else:
            rows = con.execute("SELECT DISTINCT source_slug FROM dict_entries ORDER BY source_slug").fetchall()
        return tuple(r[0] for r in rows if r[0])

    def headwords(self, lang: str | None = None, *, source: str | None = None) -> tuple[str, ...]:
        """Return distinct sorted headwords, optionally filtered by variety (`lang`) and `source` slug."""
        lang_code = variety(lang) if lang is not None else None
        con = self._connect()
        clauses, params = ["headword IS NOT NULL", "headword != ''"], []
        if lang_code is not None:
            clauses.append("lang = ?")
            params.append(lang_code)
        if source is not None:
            clauses.append("source_slug = ?")
            params.append(source)
        sql = f"SELECT DISTINCT headword FROM dict_entries WHERE {' AND '.join(clauses)} ORDER BY headword"
        return tuple(r[0] for r in con.execute(sql, params).fetchall())

    def iter_entries(self, lang: str | None = None, *, source: str | None = None,
                     batch_size: int = 500) -> Iterator[DictEntry]:
        """Stream hydrated `DictEntry` records in batches, optionally filtered by `lang` and `source`."""
        lang_code = variety(lang) if lang is not None else None
        con = self._connect()
        clauses, params = [], []
        if lang_code is not None:
            clauses.append("lang = ?")
            params.append(lang_code)
        if source is not None:
            clauses.append("source_slug = ?")
            params.append(source)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT id, entry_id, lang, headword, lookup_key, homonym, pos, inflection_type, "
            "variants, localities, cross_references, notes, source_slug, source_url "
            f"FROM dict_entries{where} ORDER BY id"
        )
        cur = con.execute(sql, params)
        while True:
            batch = cur.fetchmany(batch_size)
            if not batch:
                break
            yield from self._hydrate_entries(con, batch)

    def entry(self, entry_id: str) -> DictEntry | None:
        """Fetch a single dictionary entry by its upstream `entry_id` (e.g. linked from WordNet)."""
        con = self._connect()
        rows = con.execute(
            "SELECT id, entry_id, lang, headword, lookup_key, homonym, pos, inflection_type, "
            "variants, localities, cross_references, notes, source_slug, source_url "
            "FROM dict_entries WHERE entry_id = ? LIMIT 1",
            (entry_id,),
        ).fetchall()
        entries = self._hydrate_entries(con, rows)
        return entries[0] if entries else None

    def _stored_key(self, con: sqlite3.Connection, key: str) -> str:
        """Headwords written with a stress dot, "(.)word", are stored without the dot."""
        any_lang = self._in_any_lang(con, "dict_entries")
        for candidate in dict.fromkeys((key, key.replace(".", ""), f"(){key}")):
            if con.execute(f"SELECT 1 FROM dict_entries WHERE lookup_key = ?{any_lang} LIMIT 1", (candidate,)).fetchone():
                return candidate
        return key

    def exists(self, word: str, lang: str | None = None, *, include_inflections: bool = True) -> bool:
        """Fast membership check without hydrating definitions/examples/inflections."""
        key = _norm_key(word)
        key = self._stored_key(self._connect(), key)
        if not key:
            return False
        lang_code = variety(lang) if lang is not None else None
        con = self._connect()
        if lang_code is not None:
            row = con.execute(
                "SELECT 1 FROM dict_entries WHERE lookup_key = ? AND lang = ? LIMIT 1",
                (key, lang_code),
            ).fetchone()
        else:
            row = con.execute(
                f"SELECT 1 FROM dict_entries WHERE lookup_key = ?{self._in_any_lang(con, 'dict_entries')} LIMIT 1",
                (key,),
            ).fetchone()
        if row is not None:
            return True
        if include_inflections and self._has_table(con, "dict_inflections"):
            any_lang = self._in_any_lang(con, "dict_inflections")
            if lang_code is not None:
                row = con.execute(
                    "SELECT 1 FROM dict_inflections i JOIN dict_entries e ON e.id = i.entry_rowid "
                    f"WHERE i.lookup_key = ?{any_lang.replace('lang', 'i.lang', 1)} AND e.lang = ? LIMIT 1",
                    (key, lang_code),
                ).fetchone()
            else:
                row = con.execute(
                    f"SELECT 1 FROM dict_inflections WHERE lookup_key = ?{any_lang} LIMIT 1",
                    (key,),
                ).fetchone()
            return row is not None
        return False

    def lookup_many(
        self,
        words: Iterable[str],
        lang: str | None = None,
        *,
        include_inflections: bool = True,
    ) -> dict[str, tuple[DictEntry, ...]]:
        """Batch lookup mapping each normalized word key to its matching `DictEntry` tuple."""
        keys = list(dict.fromkeys(_norm_key(w) for w in words if _norm_key(w)))
        if not keys:
            return {}
        return {
            key: self.lookup(key, lang=lang, include_inflections=include_inflections)
            for key in keys
        }

    def lookup(self, word: str, lang: str | None = None, *, pos: str | None = None,
               source: str | Iterable[str] | None = None,
               locality: str | None = None,
               include_inflections: bool = True,
               limit: int = 50) -> tuple[DictEntry, ...]:
        """Look up dictionary entries by normalized headword (and optionally stored inflected forms)."""
        key = self._stored_key(self._connect(), _norm_key(word))
        if not key:
            return ()
        lang_code = variety(lang) if lang is not None else None
        allowed_sources = _normalize_sources(source)
        loc_fold = locality.strip().casefold() if locality else None

        con = self._connect()
        clauses = ["e.lookup_key = ?"]
        params: list[object] = [key]
        if lang_code is None:
            clauses[0] += self._in_any_lang(con, "dict_entries").replace("lang", "e.lang", 1)
        else:
            clauses.append("e.lang = ?")
            params.append(lang_code)
        if pos is not None:
            clauses.append("lower(e.pos) = ?")
            params.append(pos.strip().casefold())
        if allowed_sources is not None:
            placeholders = ",".join("?" for _ in allowed_sources)
            clauses.append(f"e.source_slug IN ({placeholders})")
            params.extend(sorted(allowed_sources))

        sql = (
            "SELECT e.id, e.entry_id, e.lang, e.headword, e.lookup_key, e.homonym, e.pos, "
            "e.inflection_type, e.variants, e.localities, e.cross_references, e.notes, "
            "e.source_slug, e.source_url "
            "FROM dict_entries e WHERE " + " AND ".join(clauses) + " ORDER BY e.id"
        )
        rows = list(con.execute(sql, params).fetchall())
        seen_ids = {int(r[0]) for r in rows}

        if include_inflections and len(rows) < limit and self._has_table(con, "dict_inflections"):
            infl_clauses = ["i.lookup_key = ?" + self._in_any_lang(con, "dict_inflections").replace("lang", "i.lang", 1)]
            infl_params: list[object] = [key]
            if lang_code is not None:
                infl_clauses.append("e.lang = ?")
                infl_params.append(lang_code)
            if pos is not None:
                infl_clauses.append("lower(e.pos) = ?")
                infl_params.append(pos.strip().casefold())
            if allowed_sources is not None:
                placeholders = ",".join("?" for _ in allowed_sources)
                infl_clauses.append(f"e.source_slug IN ({placeholders})")
                infl_params.extend(sorted(allowed_sources))
            infl_sql = (
                "SELECT DISTINCT e.id, e.entry_id, e.lang, e.headword, e.lookup_key, e.homonym, e.pos, "
                "e.inflection_type, e.variants, e.localities, e.cross_references, e.notes, "
                "e.source_slug, e.source_url "
                "FROM dict_inflections i JOIN dict_entries e ON e.id = i.entry_rowid "
                "WHERE " + " AND ".join(infl_clauses) + " ORDER BY e.id"
            )
            for r in con.execute(infl_sql, infl_params):
                if int(r[0]) not in seen_ids:
                    rows.append(r)
                    seen_ids.add(int(r[0]))
                    if len(rows) >= limit * 2:
                        break

        entries = self._hydrate_entries(con, rows)
        if loc_fold is not None:
            entries = tuple(
                e for e in entries
                if any(loc_fold in loc.casefold() for loc in e.localities)
            )
        return entries[:limit]

    def search_definitions(self, query: str, lang: str | None = None, *,
                           target_lang: str | None = None,
                           source: str | Iterable[str] | None = None,
                           limit: int = 25) -> tuple[DictEntry, ...]:
        """Reverse-search dictionary glosses/definitions (uses FTS5 when present, else LIKE)."""
        q = query.strip()
        if not q:
            return ()
        lang_code = variety(lang) if lang is not None else None
        allowed_sources = _normalize_sources(source)

        con = self._connect()
        rowids: list[int] = []
        if self._has_table(con, "dict_definitions_fts"):
            fts_q = '"' + q.replace('"', '""') + '"'
            clauses = ["dict_definitions_fts MATCH ?"]
            params: list[object] = [fts_q]
            if lang_code is not None:
                clauses.append("d.lang = ?")
                params.append(lang_code)
            if target_lang is not None:
                clauses.append("d.target_lang = ?")
                params.append(target_lang)
            sql = (
                "SELECT DISTINCT d.entry_rowid "
                "FROM dict_definitions_fts f "
                "JOIN dict_definitions d ON d.id = f.rowid "
                "WHERE " + " AND ".join(clauses) + " LIMIT ?"
            )
            params.append(limit * 3)
            try:
                rowids = [int(r[0]) for r in con.execute(sql, params)]
            except sqlite3.OperationalError:
                rowids = []

        if not rowids:
            clauses = ["lower(d.definition_text) LIKE ?"]
            params = [f"%{q.casefold()}%"]
            if lang_code is not None:
                clauses.append("d.lang = ?")
                params.append(lang_code)
            if target_lang is not None:
                clauses.append("d.target_lang = ?")
                params.append(target_lang)
            sql = (
                "SELECT DISTINCT d.entry_rowid FROM dict_definitions d "
                "WHERE " + " AND ".join(clauses) + " LIMIT ?"
            )
            params.append(limit * 3)
            rowids = [int(r[0]) for r in con.execute(sql, params)]

        if not rowids:
            return ()
        placeholders = ",".join("?" for _ in rowids)
        entry_clauses = [f"e.id IN ({placeholders})"]
        entry_params: list[object] = list(rowids)
        if allowed_sources is not None:
            sp = ",".join("?" for _ in allowed_sources)
            entry_clauses.append(f"e.source_slug IN ({sp})")
            entry_params.extend(sorted(allowed_sources))
        rows = con.execute(
            "SELECT e.id, e.entry_id, e.lang, e.headword, e.lookup_key, e.homonym, e.pos, "
            "e.inflection_type, e.variants, e.localities, e.cross_references, e.notes, "
            "e.source_slug, e.source_url "
            "FROM dict_entries e WHERE " + " AND ".join(entry_clauses) + " ORDER BY e.id LIMIT ?",
            (*entry_params, limit),
        ).fetchall()
        return self._hydrate_entries(con, rows)

    def cognates(self, query: str, lang: str | None = None, *, limit: int = 50) -> tuple[DictCognate, ...]:
        """Find cross-variety cognates sharing a concept key or matching a headword."""
        key = _norm_key(query)
        if not key:
            return ()
        lang_code = variety(lang) if lang is not None else None
        con = self._connect()
        if not self._has_table(con, "dict_cognates"):
            return ()
        concept_keys = [
            r[0] for r in con.execute(
                "SELECT DISTINCT concept_key FROM dict_cognates "
                "WHERE lower(concept_key) = ? OR lower(headword) = ? LIMIT 20",
                (key, key),
            )
        ]
        if not concept_keys:
            return ()
        placeholders = ",".join("?" for _ in concept_keys)
        clauses = [f"c.concept_key IN ({placeholders})"]
        params: list[object] = list(concept_keys)
        if lang_code is not None:
            clauses.append("c.lang = ?")
            params.append(lang_code)
        rows = con.execute(
            "SELECT c.concept_key, c.concept_lang, c.lang, COALESCE(e.entry_id, CAST(c.entry_rowid AS TEXT)), "
            "c.headword, c.pos, c.definition_text "
            "FROM dict_cognates c LEFT JOIN dict_entries e ON e.id = c.entry_rowid "
            "WHERE " + " AND ".join(clauses) + " ORDER BY c.concept_key, c.lang, c.headword LIMIT ?",
            (*params, limit),
        ).fetchall()
        return tuple(
            DictCognate(
                concept_key=str(r[0]),
                concept_lang=str(r[1]),
                lang=str(r[2]),
                entry_id=str(r[3]),
                headword=str(r[4]),
                pos=r[5],
                definition_text=str(r[6] or ""),
            )
            for r in rows
        )

    def all_cognates(self, lang: str | None = None) -> tuple[DictCognate, ...]:
        """Return all cognate rows (optionally filtered by variety) for corpus-scale dialectometry."""
        lang_code = variety(lang) if lang is not None else None
        con = self._connect()
        if not self._has_table(con, "dict_cognates"):
            return ()
        if lang_code is not None:
            rows = con.execute(
                "SELECT c.concept_key, c.concept_lang, c.lang, COALESCE(e.entry_id, CAST(c.entry_rowid AS TEXT)), "
                "c.headword, c.pos, c.definition_text "
                "FROM dict_cognates c LEFT JOIN dict_entries e ON e.id = c.entry_rowid "
                "WHERE c.lang = ? ORDER BY c.concept_key, c.lang, c.headword",
                (lang_code,),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT c.concept_key, c.concept_lang, c.lang, COALESCE(e.entry_id, CAST(c.entry_rowid AS TEXT)), "
                "c.headword, c.pos, c.definition_text "
                "FROM dict_cognates c LEFT JOIN dict_entries e ON e.id = c.entry_rowid "
                "ORDER BY c.concept_key, c.lang, c.headword"
            ).fetchall()
        return tuple(
            DictCognate(
                concept_key=str(r[0]),
                concept_lang=str(r[1]),
                lang=str(r[2]),
                entry_id=str(r[3]),
                headword=str(r[4]),
                pos=r[5],
                definition_text=str(r[6] or ""),
            )
            for r in rows
        )

    def all_localities(self, lang: str | None = None) -> dict[str, int]:
        """Count distinct entries per geographic locality/parish across the entire dictionary."""
        lang_code = variety(lang) if lang is not None else None
        con = self._connect()
        if lang_code is not None:
            rows = con.execute(
                "SELECT localities FROM dict_entries WHERE lang = ? AND localities IS NOT NULL AND localities != ''",
                (lang_code,),
            )
        else:
            rows = con.execute(
                "SELECT localities FROM dict_entries WHERE localities IS NOT NULL AND localities != ''"
            )
        counts: Counter[str] = Counter()
        for (raw,) in rows:
            for loc in set(_parse_json_tuple(raw)):
                counts[loc] += 1
        return dict(counts.most_common())

    def localities(self, word: str, lang: str | None = None) -> dict[str, int]:
        """Count geographic locality/parish attestations for a word across dictionary entries."""
        counts: Counter[str] = Counter()
        for entry in self.lookup(word, lang=lang, include_inflections=True, limit=500):
            for loc in set(entry.localities):
                counts[loc] += 1
            for ex in entry.examples:
                if ex.locality:
                    counts[ex.locality] += 1
        return dict(counts.most_common())


dictionary = DictionaryReader()
