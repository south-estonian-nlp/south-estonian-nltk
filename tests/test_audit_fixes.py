"""Regression and performance unit tests for P0 & P1 SDK audit fixes."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

from south_estonian_nltk.collocations import extract_collocations, extract_frequencies
from south_estonian_nltk.compounds import split_compound_text
from south_estonian_nltk.corpus.corpora import TextCorpusReader, WordBagReader
from south_estonian_nltk.corpus.dictionary import DictionaryReader
from south_estonian_nltk.corpus.stopwords import stopwords
from south_estonian_nltk.extractors import extract_dates_and_times
from south_estonian_nltk.keywords import extract_keywords
from south_estonian_nltk.ner import GazetteerNER
from south_estonian_nltk.nlp import (
    normalize_dialect_transcription,
    normalize_orthography,
)
from south_estonian_nltk.similarity import fuzzy_match


class TestP0CorrectnessFixes(unittest.TestCase):
    def test_mullo_pronoun_not_tagged_as_prev_year(self) -> None:
        # "mullõ" ("to me") must not be extracted as RELATIVE_DATE, while "mullu" ("last year") still is
        hits_pronoun = extract_dates_and_times("Anna mullõ üts raamat.", "vro")
        self.assertEqual(hits_pronoun, [])

        hits_mullu = extract_dates_and_times("Mullu oll' illos suvi.", "vro")
        self.assertEqual(len(hits_mullu), 1)
        self.assertEqual(hits_mullu[0].kind, "RELATIVE_DATE")
        self.assertEqual(hits_mullu[0].normalized, "PREV_YEAR")

    def test_normalize_orthography_glottal_q_and_ipa(self) -> None:
        self.assertEqual(normalize_orthography("majaq", glottal=""), "maja")
        self.assertEqual(normalize_orthography("majaq", glottal="ʼ"), "majaʼ")
        self.assertEqual(normalize_orthography("majaʔ", glottal="q"), "majaq")
        self.assertEqual(normalize_orthography("ärˀ", glottal=""), "är")
        self.assertEqual(normalize_orthography("Täʼ om siin'!", glottal="q"), "Täq om siinq!")

    def test_gazetteer_ner_populates_canonical_metadata_and_blocks_single_initials(self) -> None:
        ner = GazetteerNER()
        ents = ner.extract("Võromaal ja Setomaal kõnõldas kiilt. V A käve liinah.", "vro")
        by_text = {e.text: e for e in ents}
        self.assertIn("Võromaal", by_text)
        self.assertEqual(by_text["Võromaal"].metadata.get("canonical"), "Võromaa")
        self.assertEqual(by_text["Võromaal"].metadata.get("lang"), "vro")
        self.assertEqual(by_text["Võromaal"].metadata.get("category"), "region")
        self.assertNotIn("V A", by_text)

    def test_tfidf_oov_words_not_penalized_below_invocab(self) -> None:
        # With default_idf="max", rare OOV words get max(idf) instead of 1.0
        idf = {"tavalinõ": 2.0, "sõna": 2.5}
        kws = extract_keywords("tavalinõ haruldanõsõna", "vro", method="tfidf", idf=idf, default_idf="max", top_n=5)
        scores = {kw.phrase: kw.score for kw in kws}
        self.assertGreaterEqual(scores["haruldanõsõna"], scores["tavalinõ"])

    def test_text_corpus_reader_accepts_dataset_snapshot_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "corpora" / "sentences").mkdir(parents=True)
            (root / "meta").mkdir(parents=True)
            (root / "meta" / "sources.json").write_text(
                json.dumps({"umaleht": {"name": "Uma Leht", "langs": ["vro"], "kind": "newspaper"}}),
                encoding="utf-8",
            )
            (root / "corpora" / "sentences" / "vro.jsonl").write_text(
                json.dumps({"unit_id": "u1", "lang": "vro", "source_slug": "umaleht", "text": "Mi kõnõlõ kiilt."}) + "\n",
                encoding="utf-8",
            )
            reader = TextCorpusReader(root, auto_download=False)
            self.assertEqual(reader.langs(), ("vro",))
            self.assertEqual(reader.sources("vro"), ("umaleht",))
            self.assertEqual(list(reader.sents("vro")), ["Mi kõnõlõ kiilt."])

    def test_word_bag_reader_langs_and_top(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "vro.jsonl").write_text(
                "\n".join([
                    json.dumps({"form": "kiil", "freq": 100}),
                    json.dumps({"form": "kala", "freq": 50}),
                    json.dumps({"form": "maja", "freq": 10}),
                ]) + "\n",
                encoding="utf-8",
            )
            wb = WordBagReader(root, auto_download=False)
            self.assertEqual(wb.langs(), ("vro",))
            top2 = wb.top("vro", 2)
            self.assertEqual([e.form for e in top2], ["kiil", "kala"])


class TestP1PerformanceAndDictionaryFixes(unittest.TestCase):
    def test_stopwords_cached_word_set(self) -> None:
        s1 = stopwords.word_set("vro")
        s2 = stopwords.word_set("vro")
        self.assertIs(s1, s2)
        self.assertTrue(stopwords.is_stopword("om", "vro"))

    def test_split_compound_text_large_custom_lexicon_is_fast(self) -> None:
        big_lex = [f"sõna{i}" for i in range(10000)] + ["suur", "maja", "kala", "miis"]
        text = " ".join(["suurmaja kalamiis"] * 50)
        t0 = time.perf_counter()
        splits = split_compound_text(text, lang="vro", lexicon=big_lex)
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(splits), 100)
        self.assertEqual(splits[0].parts, ("suur", "maja"))
        self.assertLess(elapsed, 1.0)

    def test_fuzzy_match_preserves_scores_without_redundant_dp(self) -> None:
        matches = fuzzy_match("Võroh", ["Võron", "Võro", "Tarto"], threshold=0.5, limit=3)
        self.assertEqual(matches[0].candidate, "Võron")
        self.assertEqual(matches[0].dialect_distance, 0)
        self.assertGreater(matches[0].score, 0.9)

    def test_collocations_streaming_and_zero_examples(self) -> None:
        docs = (f"Võro kiil om hää {i}" for i in range(5))
        colls = extract_collocations(docs, min_count=3, max_examples=0)
        phrases = {c.phrase for c in colls}
        self.assertIn("võro kiil", phrases)
        for c in colls:
            self.assertEqual(c.examples, ())

        freqs = extract_frequencies((f"Võro kiil {i}" for i in range(3)), max_examples=0)
        self.assertTrue(any(f.item == "võro" and f.count == 3 for f in freqs))

    def test_dictionary_persistent_connection_exists_bulk_and_dedup_localities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "dict.sqlite"
            con = sqlite3.connect(db_path)
            con.executescript(
                """
                CREATE TABLE dict_entries (
                    id INTEGER PRIMARY KEY,
                    entry_id TEXT,
                    lang TEXT,
                    headword TEXT,
                    lookup_key TEXT,
                    homonym TEXT,
                    pos TEXT,
                    inflection_type TEXT,
                    variants TEXT,
                    localities TEXT,
                    cross_references TEXT,
                    notes TEXT,
                    source_slug TEXT,
                    source_url TEXT
                );
                CREATE TABLE dict_cognates (
                    concept_key TEXT,
                    concept_lang TEXT,
                    lang TEXT,
                    entry_rowid INTEGER,
                    headword TEXT,
                    pos TEXT,
                    definition_text TEXT
                );
                INSERT INTO dict_entries VALUES
                    (1, 'e1', 'vro', 'kiil', 'kiil', NULL, 'N', NULL, '[]', '["Har", "Har", "Rõu"]', '[]', NULL, 'synaq', NULL),
                    (2, 'e2', 'seto', 'kiil', 'kiil', NULL, 'N', NULL, '[]', '["Se"]', '[]', NULL, 'seto', NULL);
                INSERT INTO dict_cognates VALUES
                    ('keel', 'et', 'vro', 1, 'kiil', 'N', 'keel'),
                    ('keel', 'et', 'seto', 2, 'kiil', 'N', 'keel');
                """
            )
            con.commit()
            con.close()

            reader = DictionaryReader(db_path, auto_download=False)
            try:
                self.assertTrue(reader.exists("kiil", lang="vro"))
                self.assertFalse(reader.exists("olematu", lang="vro"))

                # Duplicate "Har" on entry 1 must be counted once
                locs = reader.localities("kiil", lang="vro")
                self.assertEqual(locs["Har"], 1)
                self.assertEqual(locs["Rõu"], 1)

                all_locs = reader.all_localities()
                self.assertEqual(all_locs["Har"], 1)
                self.assertEqual(all_locs["Se"], 1)

                all_cogs = reader.all_cognates()
                self.assertEqual(len(all_cogs), 2)

                batch = reader.lookup_many(["kiil", "olematu"], lang="vro")
                self.assertEqual(len(batch["kiil"]), 1)
                self.assertEqual(len(batch["olematu"]), 0)
            finally:
                reader.close()

    def test_normalize_dialect_transcription_precompiled(self) -> None:
        self.assertEqual(
            normalize_dialect_transcription("majahh pantti", lang="vro", collapse_geminates=True),
            "majah panti",
        )


class TestTranslationForensicsAuditFixes(unittest.TestCase):
    def test_extract_verb_chains_connegatives_coordinators_and_glottal_clitics(self) -> None:
        from south_estonian_nltk.clauses import extract_verb_chains

        vcs = extract_verb_chains("Tämbä ei olõq miil nii hää, a hummõn saa-i inämb halva.", "vro")
        self.assertEqual([(v.text, v.polarity, v.main_verb) for v in vcs], [
            ("ei olõq", "negative", "olõq"),
            ("saa-i", "negative", "saa-i"),
        ])

        vcs_coord = extract_verb_chains("Ma ei tiiäq, kas tä tulõ vai ei tulõq.", "vro")
        self.assertEqual([(v.text, v.polarity, v.main_verb) for v in vcs_coord], [
            ("ei tiiäq", "negative", "tiiäq"),
            ("tulõ", "affirmative", "tulõ"),
            ("ei tulõq", "negative", "tulõq"),
        ])

        vcs_clitic = extract_verb_chains("Tä olõ-i’ koton ja taha-õiq tullaq.", "seto")
        self.assertEqual([(v.text, v.polarity, v.main_verb) for v in vcs_clitic], [
            ("olõ-i’", "negative", "olõ-i’"),
            ("taha-õiq tullaq", "negative", "tullaq"),
        ])

    def test_split_compound_text_only_compounds(self) -> None:
        all_items = split_compound_text("Võro keele instituut ja kodomaa", lang="vro")
        only_items = split_compound_text("Võro keele instituut ja kodomaa", lang="vro", only_compounds=True)
        self.assertGreater(len(all_items), len(only_items))
        self.assertEqual([c.parts for c in only_items], [("kodo", "maa")])
        self.assertTrue(all(c.is_compound for c in only_items))

    def test_parallel_reader_langs_sources_genre_aliases_human_engine_and_missing_mt(self) -> None:
        import gzip

        from south_estonian_nltk.corpus.corpora import ParallelCorpusReader
        from south_estonian_nltk.giella import ResourceUnavailable

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "meta").mkdir()
            (root / "parallel").mkdir()
            (root / "meta" / "sources.json").write_text(
                json.dumps({
                    "umaleht": {"slug": "umaleht", "name": "Uma Leht", "langs": ["vro"], "kind": "newspaper_article"},
                    "smugri4_seto_dictionary": {"slug": "smugri4_seto_dictionary", "name": "Seto Dict", "langs": ["seto"], "kind": "dictionary_entry"},
                }),
                encoding="utf-8",
            )
            with gzip.open(root / "parallel" / "vro_et.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "unit_id": "umaleht:d1:s1", "lang": "vro", "target_lang": "et",
                    "unit_level": "sentence", "source_slug": "umaleht", "doc_id": "umaleht:d1",
                    "source_text": "Mi kõnõlõ kiilt.", "target_text": "Me räägime keelt.",
                    "origin": "human", "engine": None,
                }) + "\n")

            reader = ParallelCorpusReader(root / "parallel", auto_download=False)
            self.assertEqual(reader.langs(), ("vro",))
            self.assertEqual(reader.sources("vro"), ("umaleht",))
            self.assertEqual(reader.source_info("umaleht").kind, "newspaper_article")

            pairs = list(reader.pairs(lang="vro", genre="newspaper"))
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0].engine, "umaleht")

            filtered = list(reader.pairs(lang="vro", engine="umaleht"))
            self.assertEqual(len(filtered), 1)

            with self.assertRaises(ResourceUnavailable):
                list(reader.pairs(lang="vro", origin="mt"))

    def test_dictionary_headwords_iter_entries_and_wordnet_positional_lang(self) -> None:
        from south_estonian_nltk.corpus.dictionary import DictionaryReader
        from south_estonian_nltk.corpus.wordnet import WordNetReader

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "dict.sqlite"
            con = sqlite3.connect(db_path)
            con.executescript(
                """
                CREATE TABLE dict_entries (
                    id INTEGER PRIMARY KEY, entry_id TEXT, lang TEXT, headword TEXT, lookup_key TEXT,
                    homonym TEXT, pos TEXT, inflection_type TEXT, variants TEXT, localities TEXT,
                    cross_references TEXT, notes TEXT, source_slug TEXT, source_url TEXT
                );
                CREATE TABLE dict_definitions (id INTEGER PRIMARY KEY, entry_rowid INTEGER, target_lang TEXT, definition_text TEXT, sense INTEGER);
                CREATE TABLE dict_examples (id INTEGER PRIMARY KEY, entry_rowid INTEGER, source_text TEXT, target_text TEXT, target_lang TEXT, locality TEXT);
                INSERT INTO dict_entries VALUES
                    (1, 'e1', 'vro', 'kiil', 'kiil', '', 'N', '', '[]', '[]', '[]', '', 'synaq', ''),
                    (2, 'e2', 'mulgi', 'keel', 'keel', '', 'N', '', '[]', '[]', '[]', '', 'mulgi_dict', '');
                """
            )
            con.commit()
            con.close()

            dreader = DictionaryReader(db_path, auto_download=False)
            try:
                self.assertEqual(dreader.headwords("vro"), ("kiil",))
                self.assertEqual(dreader.headwords(), ("keel", "kiil"))
                entries = list(dreader.iter_entries("vro"))
                self.assertEqual([e.headword for e in entries], ["kiil"])
            finally:
                dreader.close()

            wn_path = Path(tmp) / "wn.xml"
            wn_path.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<LexicalResource xmlns:dc="http://purl.org/dc/elements/1.1/">
  <Lexicon id="lewn-vro" label="Võro" language="vro" email="x" license="x" version="0.1">
    <LexicalEntry id="le1"><Lemma writtenForm="kiil" partOfSpeech="n"/><Sense id="s1" synset="ss1"/></LexicalEntry>
    <Synset id="ss1" ili="i1" partOfSpeech="n"><Definition>language</Definition></Synset>
  </Lexicon>
</LexicalResource>""",
                encoding="utf-8",
            )
            wn = WordNetReader(wn_path, auto_download=False)
            self.assertEqual([s.id for s in wn.all_synsets("vro")], ["ss1"])
            self.assertEqual(wn.all_lemmas("vro"), ("kiil",))


if __name__ == "__main__":
    unittest.main()
