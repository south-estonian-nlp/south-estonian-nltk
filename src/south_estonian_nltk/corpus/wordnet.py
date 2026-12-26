from __future__ import annotations

import gc
import json
import math
import os
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from ..hub import resolve_resource, unpacked, unpacked_name
from ..text import variety

DC_NS = "{http://purl.org/dc/elements/1.1/}"
POS_ALIASES = {
    "n": "n", "noun": "n",
    "v": "v", "verb": "v",
    "a": "a", "adj": "a", "adjective": "a", "s": "a",
    "b": "b", "r": "b", "adv": "b", "adverb": "b",
}


_INDEXES = ("_by_lemma", "_by_ili", "_by_source", "_reverse_hypernyms")


@contextmanager
def _no_gc():
    """Pause the garbage collector: it goes over half a million new objects again and again."""
    running = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if running:
            gc.enable()


def _norm_pos(pos: str | None) -> str | None:
    if pos is None:
        return None
    key = pos.strip().casefold()
    if key not in POS_ALIASES:
        raise ValueError(f"Unknown WordNet POS {pos!r}. Choose from n, v, a, b (or r).")
    return POS_ALIASES[key]


def _norm_lemma(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip().casefold()


@dataclass(frozen=True, slots=True)
class LemmaSense:
    lemma: str
    lang: str
    pos: str
    synset_id: str
    confidence: float | None = None
    source: str | None = None


class Synset:
    """A South Estonian WordNet synset with NLTK-style navigation methods."""

    __slots__ = ("_lemmas", "_relations", "_wn", "definitions", "id", "ili", "lang", "pos", "source")

    def __init__(self, wn: WordNetReader, synset_id: str, lang: str, pos: str, ili: str,
                 source: str | None, definitions: dict[str, str],
                 lemmas: tuple[LemmaSense, ...], relations: tuple[tuple[str, str], ...]):
        self._wn = wn
        self.id = synset_id
        self.lang = lang
        self.pos = pos
        self.ili = ili
        self.source = source
        self.definitions = definitions
        self._lemmas = lemmas
        self._relations = relations

    def __repr__(self) -> str:
        head = self._lemmas[0].lemma if self._lemmas else "?"
        return f"Synset({self.id!r}, {head!r})"

    def definition(self, lang: str = "en") -> str | None:
        """Return the synset definition in `lang` (falling back to any available language)."""
        if lang in self.definitions:
            return self.definitions[lang]
        for fallback in ("en", "et"):
            if fallback in self.definitions:
                return self.definitions[fallback]
        return next(iter(self.definitions.values()), None)

    def lemmas(self) -> tuple[LemmaSense, ...]:
        return self._lemmas

    def lemma_names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.lemma for item in self._lemmas))

    def relations(self, rel_type: str | None = None) -> tuple[Synset, ...]:
        results = []
        for kind, target_id in self._relations:
            if rel_type is not None and kind != rel_type:
                continue
            target = self._wn.synset(target_id)
            if target is not None:
                results.append(target)
        return tuple(results)

    def hypernyms(self) -> tuple[Synset, ...]:
        return self.relations("hypernym")

    def hyponyms(self) -> tuple[Synset, ...]:
        return self.relations("hyponym")

    def similar(self) -> tuple[Synset, ...]:
        return self.relations("similar")

    def translations(self, target_lang: str | None = None) -> tuple[Synset, ...]:
        """Find equivalent synsets in other South Estonian varieties via ILI or EstWN link."""
        target_code = variety(target_lang) if target_lang is not None else None
        matches: list[Synset] = []
        if self.ili:
            matches = list(self._wn.by_ili(self.ili, lang=target_code))
        elif self.source:
            matches = list(self._wn.by_source(self.source, lang=target_code))
        return tuple(s for s in matches if s.id != self.id)

    def _hypernym_paths(self, visited: frozenset[str]) -> list[list[Synset]]:
        seen_parents: set[str] = set()
        parents: list[Synset] = []
        for parent in self.hypernyms():
            if parent.id not in visited and parent.id not in seen_parents:
                seen_parents.add(parent.id)
                parents.append(parent)
        if not parents:
            return [[self]]
        paths: list[list[Synset]] = []
        for parent in parents:
            for sub_path in parent._hypernym_paths(visited | {parent.id}):
                paths.append([*sub_path, self])
        return paths

    def hypernym_paths(self) -> list[list[Synset]]:
        """Return all paths from taxonomy roots to `self` via `hypernym` relations (cycle-safe)."""
        return self._hypernym_paths(frozenset({self.id}))

    def min_depth(self) -> int:
        """Minimum edge depth from a taxonomy root to `self` (0 for a root)."""
        return min(len(path) - 1 for path in self.hypernym_paths())

    def max_depth(self) -> int:
        """Maximum edge depth from a taxonomy root to `self` (0 for a root)."""
        return max(len(path) - 1 for path in self.hypernym_paths())

    def _upward_distances(self) -> dict[str, int]:
        """Shortest upward edge distance from `self` to each hypernym ancestor (including `self`)."""
        distances: dict[str, int] = {self.id: 0}
        queue: deque[tuple[Synset, int]] = deque([(self, 0)])
        while queue:
            node, dist = queue.popleft()
            for parent in node.hypernyms():
                if parent.id not in distances:
                    distances[parent.id] = dist + 1
                    queue.append((parent, dist + 1))
        return distances

    def lowest_common_hypernyms(self, other: Synset) -> tuple[Synset, ...]:
        """Return the deepest common hypernym synset(s) of `self` and `other`."""
        if self.id == other.id:
            return (self,)
        self_ancestors: dict[str, Synset] = {}
        for path in self.hypernym_paths():
            for syn in path:
                self_ancestors.setdefault(syn.id, syn)
        other_ancestors: set[str] = {
            syn.id for path in other.hypernym_paths() for syn in path
        }
        common = [syn for sid, syn in self_ancestors.items() if sid in other_ancestors]
        if not common:
            return ()
        depths = {syn.id: syn.max_depth() for syn in common}
        best_depth = max(depths.values())
        return tuple(syn for syn in common if depths[syn.id] == best_depth)

    def shortest_path_distance(self, other: Synset) -> int | None:
        """Shortest edge distance between `self` and `other` via hypernym/hyponym links."""
        if self.id == other.id:
            return 0
        visited: set[str] = {self.id}
        queue: deque[tuple[Synset, int]] = deque([(self, 0)])
        while queue:
            node, dist = queue.popleft()
            next_dist = dist + 1
            neighbors: list[Synset] = list(node.hypernyms())
            neighbors.extend(node.hyponyms())
            for child_id in self._wn._reverse_hypernyms.get(node.id, ()):
                child = self._wn.synset(child_id)
                if child is not None:
                    neighbors.append(child)
            for nb in neighbors:
                if nb.id == other.id:
                    return next_dist
                if nb.id not in visited:
                    visited.add(nb.id)
                    queue.append((nb, next_dist))
        return None

    def path_similarity(self, other: Synset) -> float | None:
        """Path-based semantic similarity: `1 / (shortest_path_distance + 1)`."""
        dist = self.shortest_path_distance(other)
        if dist is None:
            return None
        return 1.0 / (dist + 1)

    def wup_similarity(self, other: Synset) -> float | None:
        """Wu-Palmer similarity using 1-based depth (root=1), matching NLTK convention."""
        if self.id == other.id:
            return 1.0
        lchs = self.lowest_common_hypernyms(other)
        if not lchs:
            return None
        lcs = lchs[0]
        lcs_depth = lcs.max_depth() + 1
        d1_up = self._upward_distances().get(lcs.id)
        d2_up = other._upward_distances().get(lcs.id)
        if d1_up is None or d2_up is None:
            return None
        depth1 = d1_up + lcs_depth
        depth2 = d2_up + lcs_depth
        return (2.0 * lcs_depth) / (depth1 + depth2)

    def lch_similarity(self, other: Synset, *, max_depth: int | None = None) -> float | None:
        """Leacock-Chodorow similarity `-log((dist + 1) / (2 * D))` for same-POS synsets."""
        if self.pos != other.pos:
            return None
        dist = self.shortest_path_distance(other)
        if dist is None:
            return None
        if max_depth is not None:
            if max_depth <= 0:
                raise ValueError("max_depth must be positive.")
            depth = float(max_depth)
        else:
            depth = float(self._wn._taxonomy_depth(self.lang, self.pos))
        return -math.log((dist + 1.0) / (2.0 * depth))


class WordNetReader:
    """Reader for South Estonian WordNet (LE-WordNet WN-LMF XML)."""

    def __init__(self, path: str | Path | None = None, *,
                 token: str | None = None, repo_id: str | None = None,
                 auto_download: bool = True):
        self._explicit_path = Path(path).expanduser() if path is not None else None
        self._token = token
        self._repo_id = repo_id
        self._auto_download = auto_download
        self._loaded = False
        self._path: Path | None = None
        self._synsets: dict[str, Synset] = {}
        self._by_lemma: dict[str, list[str]] = defaultdict(list)
        self._by_lang_lemma: dict[tuple[str, str], list[str]] = defaultdict(list)
        self._by_ili: dict[str, list[str]] = defaultdict(list)
        self._by_source: dict[str, list[str]] = defaultdict(list)
        self._reverse_hypernyms: dict[str, list[str]] = defaultdict(list)
        self._max_depth_cache: dict[tuple[str, str], int] = {}
        self._langs: set[str] = set()

    @property
    def path(self) -> Path:
        self._ensure_loaded()
        assert self._path is not None
        return self._path

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        resolved = resolve_resource(
            "wordnet",
            path=self._explicit_path,
            token=self._token,
            repo_id=self._repo_id,
            auto_download=self._auto_download,
        )
        self._path = resolved
        # Reading the XML takes seconds, so what was read from a download is kept next to it.
        saved = unpacked_name(resolved) if resolved.suffix in (".gz", ".xz") else None
        saved = saved and saved.with_name(f"{saved.name}.v1.json")
        with _no_gc():
            if not (saved and self._load_saved(saved)):
                self._load_xml(unpacked(resolved))
                if saved:
                    self._save(saved)
        self._loaded = True

    def _load_saved(self, path: Path) -> bool:
        try:
            data = json.loads(path.read_bytes())
            synsets = {
                sid: Synset(self, sid, lang, pos, ili, source, defs,
                            tuple([LemmaSense(*sense) for sense in senses]), tuple([(k, t) for k, t in rels]))
                for sid, lang, pos, ili, source, defs, senses, rels in data["synsets"]
            }
            by_lang = {(lang, norm): sids for lang, norm, sids in data["by_lang_lemma"]}
            indexes = [data[name] for name in _INDEXES]
            langs = set(data["langs"])
        except (OSError, ValueError, KeyError, TypeError):
            return False  # not saved yet, or damaged: read the XML again
        self._synsets, self._langs = synsets, langs
        self._by_lang_lemma = defaultdict(list, by_lang)
        for name, index in zip(_INDEXES, indexes, strict=True):
            setattr(self, name, defaultdict(list, index))
        return True

    def _save(self, path: Path) -> None:
        data = {
            "synsets": [
                (s.id, s.lang, s.pos, s.ili, s.source, s.definitions,
                 [(x.lemma, x.lang, x.pos, x.synset_id, x.confidence, x.source) for x in s.lemmas()], s._relations)
                for s in self._synsets.values()
            ],
            "by_lang_lemma": [(*key, sids) for key, sids in self._by_lang_lemma.items()],
            "langs": sorted(self._langs),
            **{name: getattr(self, name) for name in _INDEXES},
        }
        with suppress(OSError):  # it only saves time
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
                tmp.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
            os.replace(tmp.name, path)

    def _load_xml(self, xml_path: Path) -> None:
        raw_synsets: dict[str, tuple[str, str, str, str | None, dict[str, str], list[tuple[str, str]]]] = {}
        synset_lemmas: dict[str, list[LemmaSense]] = defaultdict(list)
        current_lang = ""

        with xml_path.open("rb") as fh:
            for event, elem in ET.iterparse(fh, events=("start", "end")):
                tag = elem.tag
                if event == "start" and tag == "Lexicon":
                    current_lang = elem.attrib.get("language", "").strip().casefold()
                    if current_lang:
                        self._langs.add(current_lang)
                elif event == "end" and tag == "LexicalEntry":
                    lemma_el = elem.find("Lemma")
                    if lemma_el is not None:
                        written = lemma_el.attrib.get("writtenForm", "").strip()
                        pos = lemma_el.attrib.get("partOfSpeech", "").strip()
                        norm = _norm_lemma(written)
                        for sense_el in elem.findall("Sense"):
                            sid = sense_el.attrib.get("synset", "").strip()
                            if not sid:
                                continue
                            conf_raw = sense_el.attrib.get("confidenceScore")
                            try:
                                conf = float(conf_raw) if conf_raw is not None else None
                            except ValueError:
                                conf = None
                            sense = LemmaSense(
                                lemma=written,
                                lang=current_lang,
                                pos=pos,
                                synset_id=sid,
                                confidence=conf,
                                source=sense_el.attrib.get(f"{DC_NS}source"),
                            )
                            synset_lemmas[sid].append(sense)
                            if sid not in self._by_lemma[norm]:
                                self._by_lemma[norm].append(sid)
                            if current_lang and sid not in self._by_lang_lemma[(current_lang, norm)]:
                                self._by_lang_lemma[(current_lang, norm)].append(sid)
                    elem.clear()
                elif event == "end" and tag == "Synset":
                    sid = elem.attrib.get("id", "").strip()
                    if sid:
                        pos = elem.attrib.get("partOfSpeech", "").strip()
                        ili = elem.attrib.get("ili", "").strip()
                        source = elem.attrib.get(f"{DC_NS}source")
                        defs: dict[str, str] = {}
                        for def_el in elem.findall("Definition"):
                            dlang = def_el.attrib.get("language", "en")
                            text = (def_el.text or "").strip()
                            if text and dlang not in defs:
                                defs[dlang] = text
                        rels = [
                            (rel.attrib.get("relType", ""), rel.attrib.get("target", ""))
                            for rel in elem.findall("SynsetRelation")
                            if rel.attrib.get("relType") and rel.attrib.get("target")
                        ]
                        raw_synsets[sid] = (current_lang, pos, ili, source, defs, rels)
                    elem.clear()

        for sid, (lang, pos, ili, source, defs, rels) in raw_synsets.items():
            synset = Synset(
                self, sid, lang, pos, ili, source, defs,
                tuple(synset_lemmas.get(sid, ())), tuple(rels),
            )
            self._synsets[sid] = synset
            if ili:
                self._by_ili[ili].append(sid)
            if source:
                self._by_source[source].append(sid)
            for kind, target_id in rels:
                if kind == "hypernym" and sid not in self._reverse_hypernyms[target_id]:
                    self._reverse_hypernyms[target_id].append(sid)

    def _taxonomy_depth(self, lang: str, pos: str) -> int:
        key = (lang, pos)
        cached = self._max_depth_cache.get(key)
        if cached is not None:
            return cached
        max_d = 0
        for syn in self._synsets.values():
            if syn.lang == lang and syn.pos == pos:
                d = syn.max_depth()
                max_d = max(max_d, d)
        depth = max_d + 1
        self._max_depth_cache[key] = depth
        return depth

    def langs(self) -> tuple[str, ...]:
        self._ensure_loaded()
        return tuple(sorted(self._langs))

    def synset(self, synset_id: str) -> Synset | None:
        self._ensure_loaded()
        return self._synsets.get(synset_id)

    def synsets(self, lemma: str, lang: str | None = None, *, pos: str | None = None) -> tuple[Synset, ...]:
        """Look up synsets for `lemma`, optionally filtered by South Estonian variety and POS."""
        self._ensure_loaded()
        norm = _norm_lemma(lemma)
        pos_filter = _norm_pos(pos)
        if lang is not None:
            lang_code = variety(lang)
            sids = self._by_lang_lemma.get((lang_code, norm), ())
        else:
            sids = self._by_lemma.get(norm, ())
        results = [self._synsets[sid] for sid in sids if sid in self._synsets]
        if pos_filter is not None:
            results = [s for s in results if s.pos == pos_filter]
        return tuple(results)

    def by_ili(self, ili: str, lang: str | None = None) -> tuple[Synset, ...]:
        self._ensure_loaded()
        lang_code = variety(lang) if lang is not None else None
        return tuple(
            self._synsets[sid]
            for sid in self._by_ili.get(ili.strip(), ())
            if sid in self._synsets and (lang_code is None or self._synsets[sid].lang == lang_code)
        )

    def by_source(self, source: str, lang: str | None = None) -> tuple[Synset, ...]:
        self._ensure_loaded()
        lang_code = variety(lang) if lang is not None else None
        return tuple(
            self._synsets[sid]
            for sid in self._by_source.get(source.strip(), ())
            if sid in self._synsets and (lang_code is None or self._synsets[sid].lang == lang_code)
        )

    def all_synsets(self, lang: str | None = None, *, pos: str | None = None) -> Iterator[Synset]:
        """Yield all synsets, optionally filtered by South Estonian variety (`lang`) and `pos`."""
        self._ensure_loaded()
        lang_code = variety(lang) if lang is not None else None
        pos_filter = _norm_pos(pos)
        for synset in self._synsets.values():
            if lang_code is not None and synset.lang != lang_code:
                continue
            if pos_filter is not None and synset.pos != pos_filter:
                continue
            yield synset

    def all_lemmas(self, lang: str | None = None, *, pos: str | None = None) -> tuple[str, ...]:
        """Return unique lemma strings, optionally filtered by variety (`lang`) and `pos`."""
        seen: dict[str, None] = {}
        for synset in self.all_synsets(lang=lang, pos=pos):
            for name in synset.lemma_names():
                seen[name] = None
        return tuple(seen)

    def stats(self) -> dict[str, dict[str, int]]:
        self._ensure_loaded()
        counts: dict[str, dict[str, int]] = {}
        for lang in self.langs():
            syns = [s for s in self._synsets.values() if s.lang == lang]
            lemmas = {l.lemma for s in syns for l in s.lemmas()}
            counts[lang] = {"synsets": len(syns), "lemmas": len(lemmas)}
        return counts


wordnet = WordNetReader()
