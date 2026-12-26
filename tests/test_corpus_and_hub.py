import gzip
import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from south_estonian_nltk import (
    FreqDist,
    Giella,
    ResourceUnavailable,
    Speller,
    concordance,
    download,
    list_resources,
    ngrams,
    normalize_orthography,
)
from south_estonian_nltk.corpus import (
    DictionaryReader,
    ParallelCorpusReader,
    TextCorpusReader,
    UDCorpusReader,
    WordBagReader,
    WordNetReader,
    stopwords,
)
from south_estonian_nltk.hub import DEFAULT_DATA_REPO, hf_token
from south_estonian_nltk.nlp import chrf

SAMPLE_WN_XML = """<?xml version='1.0' encoding='utf-8'?>
<LexicalResource xmlns:dc="http://purl.org/dc/elements/1.1/">
  <Lexicon id="lewn-vro" language="vro" version="0.1">
    <LexicalEntry id="w-vro-1">
      <Lemma writtenForm="kiil" partOfSpeech="n" />
      <Sense id="s-vro-1-1" synset="vro-estwn-1-n" confidenceScore="0.95" />
    </LexicalEntry>
    <LexicalEntry id="w-vro-2">
      <Lemma writtenForm="suhtlusvahend" partOfSpeech="n" />
      <Sense id="s-vro-2-1" synset="vro-estwn-2-n" confidenceScore="0.90" />
    </LexicalEntry>
    <Synset id="vro-estwn-1-n" ili="i100" partOfSpeech="n" dc:source="estwn-1-n">
      <Definition language="et">inimeste suhtlusvahend</Definition>
      <Definition language="en">system of communication</Definition>
      <SynsetRelation relType="hypernym" target="vro-estwn-2-n" />
    </Synset>
    <Synset id="vro-estwn-2-n" ili="i200" partOfSpeech="n" dc:source="estwn-2-n">
      <Definition language="en">means of communication</Definition>
      <SynsetRelation relType="hyponym" target="vro-estwn-1-n" />
    </Synset>
  </Lexicon>
  <Lexicon id="lewn-seto" language="seto" version="0.1">
    <LexicalEntry id="w-seto-1">
      <Lemma writtenForm="kiil'" partOfSpeech="n" />
      <Sense id="s-seto-1-1" synset="seto-estwn-1-n" confidenceScore="0.92" />
    </LexicalEntry>
    <Synset id="seto-estwn-1-n" ili="i100" partOfSpeech="n" dc:source="estwn-1-n">
      <Definition language="en">system of communication</Definition>
    </Synset>
  </Lexicon>
</LexicalResource>
"""


class WordNetAndCorpusTests(unittest.TestCase):
    def test_wordnet_reader_and_cross_variety_translations(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = Path(tmp) / "lewn.xml"
            xml_path.write_text(SAMPLE_WN_XML, encoding="utf-8")
            wn = WordNetReader(xml_path, auto_download=False)
            self.assertEqual(wn.langs(), ("seto", "vro"))
            syns = wn.synsets("kiil", lang="vro", pos="n")
            self.assertEqual(len(syns), 1)
            syn = syns[0]
            self.assertEqual(syn.definition("en"), "system of communication")
            self.assertEqual(syn.definition("et"), "inimeste suhtlusvahend")
            self.assertEqual([h.id for h in syn.hypernyms()], ["vro-estwn-2-n"])
            self.assertEqual([t.lang for t in syn.translations()], ["seto"])
            self.assertEqual(syn.translations("seto")[0].lemma_names(), ("kiil'",))

    def test_corpora_and_parallel_jsonl_gz(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("documents", "paragraphs", "sentences", "utterances", "words"):
                (root / sub).mkdir()
            with gzip.open(root / "sentences/vro.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({"unit_id": "1", "lang": "vro", "source_slug": "umaleht", "text": "Mi kõnõlõ kiilt."}) + "\n")
                fh.write(json.dumps({"unit_id": "2", "lang": "vro", "source_slug": "wiki", "text": "Kala ujoss."}) + "\n")
            with gzip.open(root / "documents/old_south_estonian.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({"unit_id": "d1", "lang": "old_south_estonian", "source_slug": "vle", "text": "Meije Esä taiwan."}) + "\n")
            with gzip.open(root / "words/vro.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({"form": "kiil", "lang": "vro", "freq": 42, "lookup_key": "kiil", "sources": ["umaleht"]}) + "\n")
                fh.write(json.dumps({"form": "kala", "lang": "vro", "freq": 10, "lookup_key": "kala", "sources": ["wiki"]}) + "\n")

            reader = TextCorpusReader(root, auto_download=False)
            self.assertEqual(reader.levels(), ("documents", "paragraphs", "sentences", "utterances"))
            self.assertEqual(reader.sources("vro"), ("umaleht", "wiki"))
            self.assertEqual(reader.source_counts("vro"), {"umaleht": 1, "wiki": 1})
            self.assertEqual(list(reader.sents("vro", source="umaleht")), ["Mi kõnõlõ kiilt."])
            self.assertEqual(list(reader.sents("vro", source=["umaleht", "wiki"])), ["Mi kõnõlõ kiilt.", "Kala ujoss."])
            self.assertEqual(list(reader.words("vro", source="wiki")), ["Kala", "ujoss"])
            docs = list(reader.documents("old_south_estonian"))
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].text, "Meije Esä taiwan.")

            wb = WordBagReader(root / "words", auto_download=False)
            self.assertTrue(wb.exists("KIIL", "vro"))
            self.assertEqual(wb.freq("kiil", "vro"), 42)
            self.assertEqual(wb.words("vro"), ("kiil", "kala"))

            par_file = root / "vro_et.jsonl.gz"
            with gzip.open(par_file, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "unit_id": "1", "lang": "vro", "target_lang": "et",
                    "source_text": "Mi kõnõlõ kiilt.", "target_text": "Me räägime keelt.",
                    "origin": "human", "source_slug": "paraleelkorpus",
                }) + "\n")
                fh.write(json.dumps({
                    "unit_id": "2", "lang": "vro", "target_lang": "et",
                    "source_text": "Kala ujoss.", "target_text": "Kala ujub.",
                    "origin": "mt", "source_slug": "smugri4_vro",
                }) + "\n")
            par = ParallelCorpusReader(par_file, auto_download=False)
            human_only = list(par.pairs("vro", target_lang="et", origin="human"))
            self.assertEqual(len(human_only), 1)
            self.assertEqual(human_only[0].target_text, "Me räägime keelt.")
            hits = par.concordance("keelt", lang="vro", target_lang="et", search_in="target")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].matched_side, "target")
            self.assertEqual(hits[0].pair.source_text, "Mi kõnõlõ kiilt.")

    def test_ud_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "vro-ud-dev.conllu").write_text(
                "# sent_id = 1\n# text = Kala ujoss.\n"
                "1\tKala\tkala\tNOUN\t_\t_\t2\tnsubj\t_\t_\n"
                "2\tujoss\tujoma\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No\n"
                "3\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_\n\n",
                encoding="utf-8",
            )
            reader = UDCorpusReader(root, auto_download=False)
            self.assertEqual(reader.splits("vro"), ("dev",))
            self.assertEqual(list(reader.sents("vro", split="dev")), [("Kala", "ujoss", ".")])
            self.assertEqual(list(reader.tagged_words("vro", split="dev")), [("Kala", "NOUN"), ("ujoss", "VERB"), (".", "PUNCT")])
            self.assertEqual(list(reader.lemmas("vro", split="dev"))[1], ("ujoss", "ujoma", "VERB"))

    def test_corpora_and_parallel_metadata_dedup_engines_and_quality(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            for rel in (
                "meta/documents",
                "corpora/sentences",
                "parallel",
                "parallel-mt",
                "parallel-quality",
            ):
                (bundle / rel).mkdir(parents=True)

            (bundle / "meta/sources.json").write_text(
                json.dumps({
                    "umaleht": {"slug": "umaleht", "name": "Uma Leht", "kind": "newspaper_article", "license": "CC-BY", "scope": "public"},
                    "smugri4_vro": {"slug": "smugri4_vro", "name": "SMUGRI 4", "kind": "aggregator", "license": "CC-BY", "scope": "public"},
                }),
                encoding="utf-8",
            )
            with gzip.open(bundle / "meta/documents/vro.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "doc_id": "umaleht:d1", "lang": "vro", "source_slug": "umaleht",
                    "year": 2024, "localities": ["Rõuge"], "char_count": 420,
                    "meta": {"edition": "spring"},
                }) + "\n")
                fh.write(json.dumps({
                    "doc_id": "smugri4_vro:d2", "lang": "vro", "source_slug": "smugri4_vro",
                    "year": 2015, "localities": ["Võru"], "char_count": 1200,
                }) + "\n")

            with gzip.open(bundle / "corpora/sentences/vro.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "unit_id": "umaleht:d1:s1", "doc_id": "umaleht:d1", "lang": "vro",
                    "source_slug": "umaleht", "text": "Mi kõnõlõ võro kiilt egä päiv.",
                }) + "\n")
                fh.write(json.dumps({
                    "unit_id": "smugri4_vro:d2:s1", "doc_id": "smugri4_vro:d2", "lang": "vro",
                    "source_slug": "smugri4_vro", "text": "Mi kõnõlõ võro kiilt egä päiv!",
                    "duplicate_of": "umaleht:d1:s1",
                }) + "\n")

            reader = TextCorpusReader(bundle / "corpora", auto_download=False)
            # Auto-dedup skips secondary aggregator duplicate when querying all sources
            self.assertEqual(len(list(reader.sents("vro"))), 1)
            # Explicit source returns full source even if marked duplicate_of
            self.assertEqual(len(list(reader.sents("vro", source="smugri4_vro"))), 1)
            # Metadata filtering: year, locality, genre, extensible meta
            self.assertEqual(list(reader.sents("vro", year=(2020, 2025))), ["Mi kõnõlõ võro kiilt egä päiv."])
            self.assertEqual(list(reader.sents("vro", year=2010)), [])
            self.assertEqual(list(reader.sents("vro", locality="rõuge")), ["Mi kõnõlõ võro kiilt egä päiv."])
            self.assertEqual(list(reader.sents("vro", genre="newspaper_article")), ["Mi kõnõlõ võro kiilt egä päiv."])
            self.assertEqual(list(reader.sents("vro", meta={"edition": "spring"})), ["Mi kõnõlõ võro kiilt egä päiv."])
            self.assertEqual(reader.meta_fields("vro"), ("edition",))
            self.assertEqual(reader.source_info("umaleht").license, "CC-BY")
            self.assertEqual(reader.doc_meta("umaleht:d1", "vro").char_count, 420)

            (bundle / "parallel/engines.json").write_text(
                json.dumps({
                    "gpt-5.6-terra": {"origin": "llm", "family": "llm"},
                    "local-smugri-mt": {"origin": "mt", "family": "neural-mt", "pivot_lang": "vro"},
                }),
                encoding="utf-8",
            )
            with gzip.open(bundle / "parallel/vro_et.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "unit_id": "umaleht:d1:s1", "doc_id": "umaleht:d1", "lang": "vro", "target_lang": "et",
                    "unit_level": "published_translation", "source_slug": "umaleht",
                    "source_text": "Mi kõnõlõ võro kiilt egä päiv.", "target_text": "Me räägime võru keelt iga päev.",
                    "origin": "llm", "engine": "gpt-5.6-terra", "reliability": 90, "q_overall": 0.081234,
                }) + "\n")
                fh.write(json.dumps({
                    "unit_id": "umaleht:d1:p1", "doc_id": "umaleht:d1", "lang": "vro", "target_lang": "et",
                    "unit_level": "paragraph", "source_slug": "umaleht",
                    "source_text": "Lõik.", "target_text": "Lõik.",
                    "origin": "human", "engine": "umaleht", "reliability": 100, "q_overall": 0.02,
                }) + "\n")
            with gzip.open(bundle / "parallel-mt/vro_et.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "unit_id": "smugri4_vro:d2:s1", "doc_id": "smugri4_vro:d2", "lang": "vro", "target_lang": "et",
                    "unit_level": "sentence", "source_slug": "smugri4_vro",
                    "source_text": "Kala ujoss.", "target_text": "Kala ujub.",
                    "origin": "mt", "engine": "local-smugri-mt", "reliability": 60, "q_overall": 0.45,
                }) + "\n")
            with gzip.open(bundle / "parallel-quality/vro_et.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "unit_id": "umaleht:d1:s1", "lang": "vro", "target_lang": "et",
                    "origin": "llm", "engine": "gpt-5.6-terra", "q_overall": 0.081234,
                    "scores": {"meaning_correspondence": 0.03126, "omission": 0.01},
                }) + "\n")

            par = ParallelCorpusReader(bundle / "parallel", auto_download=False)
            self.assertIn("gpt-5.6-terra", par.engines())
            self.assertEqual(par.engines()["local-smugri-mt"].pivot_lang, "vro")
            sents = list(par.sents("vro", target_lang="et", year=(2020, 2025), locality="Rõuge", min_quality=0.9))
            self.assertEqual(len(sents), 1)
            self.assertEqual(sents[0].unit_level, "sentence")
            self.assertEqual(sents[0].q_overall, 0.0812)
            self.assertEqual(len(list(par.paragraphs("vro", target_lang="et"))), 1)
            mt_only = list(par.sents("vro", target_lang="et", origin="mt"))
            self.assertEqual(len(mt_only), 1)
            self.assertEqual(mt_only[0].engine, "local-smugri-mt")
            rubrics = list(par.quality_scores("vro", target_lang="et"))
            self.assertEqual(len(rubrics), 1)
            self.assertEqual(rubrics[0].q_overall, 0.0812)
            self.assertEqual(rubrics[0].scores["meaning_correspondence"], 0.0313)

    def test_plain_engine_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "parallel").mkdir()
            (Path(tmp) / "parallel-mt").mkdir()
            with gzip.open(Path(tmp) / "parallel-mt/seto_et.jsonl.gz", "wt", encoding="utf-8") as fh:
                for i, engine in enumerate(("smugri3", "smugri3-via-vro", "tartunlp-v2")):
                    fh.write(json.dumps({"unit_id": f"wiki:{i}:s0", "source_text": "a", "target_text": "b",
                                         "origin": "mt", "engine": engine}) + "\n")
            pairs = ParallelCorpusReader(Path(tmp) / "parallel", auto_download=False).pairs(lang="seto", engine="smugri3", include_mt=True)
            self.assertEqual([p.engine for p in pairs], ["smugri3", "smugri3-via-vro"])

    def test_choose_translation_engine(self):
        smugri = "local-tartuNLP/smugri3_14-finno-ugric-nmt"

        def row(unit, text, origin, engine):
            return json.dumps({"unit_id": f"w:{unit}", "source_text": "Tere.", "target_text": text,
                               "origin": origin, "engine": engine}) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pack, rows in {
                "parallel": [row("a", "human", "human", None), row("b", "ember", "llm", "muse-ember-1.1"),
                             row("c", "astra", "llm", "gpt-6-astra")],
                "parallel-mt": [row("b", "mt-b", "mt", smugri), row("c", "mt-c", "mt", smugri),
                                row("d", "mt-d", "mt", smugri)],
            }.items():
                (root / pack).mkdir()
                with gzip.open(root / pack / "vro_et.jsonl.gz", "wt", encoding="utf-8") as fh:
                    fh.writelines(rows)
            par = ParallelCorpusReader(root / "parallel", auto_download=False)

            def texts(**kw):
                return [p.target_text for p in par.pairs("vro", target_lang="et", **kw)]
            self.assertEqual(texts(), ["human", "ember", "astra"])
            self.assertEqual(texts(engine="smugri3"), ["mt-b", "mt-c", "mt-d"])
            self.assertEqual(texts(engine=smugri), ["mt-b", "mt-c", "mt-d"])
            self.assertEqual(texts(prefer=("human", "gpt-6-astra", "smugri3")), ["human", "mt-b", "astra", "mt-d"])
            self.assertEqual(texts(prefer=("human", "llm", "mt")), ["human", "ember", "astra", "mt-d"])
            self.assertEqual(texts(prefer="mt", limit=2), ["human", "mt-b"])
            self.assertEqual(texts(prefer="smugri3", origin="llm"), ["ember", "astra"])
            (root / "parallel-mt/vro_et.jsonl.gz").unlink()
            (root / "parallel-mt").rmdir()
            for kw in ({"engine": "smugri3"}, {"prefer": ("human", "smugri3")}, {"origin": ("llm", "mt")}):
                with self.assertRaises(ResourceUnavailable):
                    texts(**kw)

    def test_language_with_only_machine_translations(self):
        from unittest.mock import patch

        from south_estonian_nltk.hub import NotPublished
        with tempfile.TemporaryDirectory() as tmp:
            mt = Path(tmp) / "parallel-mt/seto_en.jsonl.gz"
            mt.parent.mkdir()
            with gzip.open(mt, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({"unit_id": "wiki:a:s0", "source_text": "Tere.", "target_text": "Hello.",
                                     "origin": "mt", "engine": "smugri3-via-vro"}) + "\n")
            par = ParallelCorpusReader(auto_download=False)

            def texts(error, **kw):
                def resolve(resource, **_):
                    if resource == "parallel":
                        raise error("no file")
                    return mt
                with patch.object(par, "_resolve_resource_path", side_effect=resolve):
                    return [p.target_text for p in par.pairs("seto", target_lang="en", **kw)]

            for kw in ({"engine": "smugri3"}, {"include_mt": True}, {"origin": "mt"}, {"prefer": ("human", "smugri3")}):
                self.assertEqual(texts(NotPublished, **kw), ["Hello."])
            with self.assertRaisesRegex(NotPublished, "origin='mt'"):
                texts(NotPublished)
            with self.assertRaises(ResourceUnavailable):  # a failed download must not hide human translations
                texts(ResourceUnavailable, prefer=("human", "smugri3"))

    def test_sqlite_holds_machine_translations_too(self):
        import sqlite3
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "corpus.db"
            con = sqlite3.connect(db)
            con.execute("CREATE TABLE corpus_units(id, unit_id, text, unit_level, source_slug, doc_id)")
            con.execute("CREATE TABLE corpus_translations(unit_rowid, lang, target_lang, translated_text, origin, engine, reliability, q_overall)")
            con.execute("INSERT INTO corpus_units VALUES (1, 'w:a', 'Tere.', 'sentence', 'w', 'w')")
            con.executemany("INSERT INTO corpus_translations VALUES (1, 'vro', 'et', ?, ?, ?, NULL, NULL)",
                            [("llm", "llm", "m"), ("mt", "mt", "local-tartuNLP/smugri3_14-finno-ugric-nmt")])
            con.commit()
            con.close()
            par = ParallelCorpusReader(auto_download=False)
            with patch.object(par, "_resolve_resource_path",
                              side_effect=lambda resource, **_: db if resource == "parallel" else None):
                for kw, expected in (({"origin": ("llm", "mt")}, ["llm", "mt"]), ({"engine": "smugri3"}, ["mt"]),
                                     ({"prefer": "smugri3"}, ["mt"])):
                    self.assertEqual([p.target_text for p in par.pairs("vro", target_lang="et", **kw)], expected)

    def test_slim_public_files(self):
        """Public files leave out what the path and IDs already say."""
        def write(path, *rows):
            path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(path, "wt", encoding="utf-8") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "corpora/sentences/vro.jsonl.gz",
                  {"unit_id": "wiki:a:s1", "doc_id": "wiki:a", "parent_id": "wiki:a:p0", "idx": 1, "text": "Tere."},
                  {"unit_id": "smugri:b", "text": "Kala ujoss."})
            write(root / "corpora/documents/vro.jsonl.gz", {"unit_id": "wiki:a", "text": "Tere."})
            write(root / "meta/documents/vro.jsonl.gz", {"doc_id": "wiki:a", "year": 2024})
            write(root / "parallel/vro_et.jsonl.gz",
                  {"unit_id": "wiki:a:s1", "doc_id": "wiki:a", "source_text": "Tere.", "target_text": "Tere.",
                   "origin": "llm", "engine": "m"},
                  {"unit_id": "smugri:b", "source_text": "Kala ujoss.", "target_text": "Kala ujub.", "origin": "human"})
            reader = TextCorpusReader(root, auto_download=False)
            first, second = reader.units("vro")
            self.assertEqual((first.lang, first.source_slug, first.doc_id, first.parent_id, first.idx, first.unit_level),
                             ("vro", "wiki", "wiki:a", "wiki:a:p0", 1, "sentence"))
            self.assertEqual((second.source_slug, second.doc_id, second.idx), ("smugri", "smugri:b", 0))
            self.assertEqual(next(reader.documents("vro")).doc_id, "wiki:a")
            self.assertEqual([u.unit_id for u in reader.units("vro", year=2024)], ["wiki:a:s1"])
            self.assertEqual(reader.doc_meta("wiki:a", "vro").source_slug, "wiki")
            self.assertEqual(len(list(reader.units())), 2)
            one, two = ParallelCorpusReader(root / "parallel", auto_download=False).pairs("vro", target_lang="et")
            self.assertEqual((one.lang, one.target_lang, one.source_slug, one.engine), ("vro", "et", "wiki", "m"))
            self.assertEqual((two.source_slug, two.engine, two.unit_level), ("smugri", "smugri", "sentence"))

    def test_compressed_resources_are_unpacked_once(self):
        import lzma
        from unittest.mock import patch

        from south_estonian_nltk.hub import unpacked
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"SE_DATA_DIR": tmp}):
            packed = Path(tmp) / "lewn.xml.xz"
            packed.write_bytes(lzma.compress(SAMPLE_WN_XML.encode()))
            self.assertEqual(WordNetReader(packed, auto_download=False).langs(), ("seto", "vro"))
            self.assertEqual(unpacked(packed), unpacked(packed))
            # The unpacked XML, and what the reader made of it.
            self.assertEqual(len(list((Path(tmp) / "unpacked").iterdir())), 2)
            self.assertEqual(unpacked(Path(tmp)), Path(tmp))

    def test_wordnet_is_read_from_xml_only_once(self):
        import lzma
        from unittest.mock import patch

        def everything(reader):
            return ([(s.id, s.lang, s.pos, s.ili, s.source, s.definitions, s.lemmas(), s._relations)
                     for s in reader.all_synsets()], reader.stats(), reader._by_lemma, reader._by_lang_lemma,
                    reader._by_ili, reader._by_source, reader._reverse_hypernyms)

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"SE_DATA_DIR": tmp}):
            packed = Path(tmp) / "lewn.xml.xz"
            packed.write_bytes(lzma.compress(SAMPLE_WN_XML.encode()))
            first = everything(WordNetReader(packed, auto_download=False))
            self.assertTrue(first[0])
            with patch.object(WordNetReader, "_load_xml", side_effect=AssertionError("read again")):
                self.assertEqual(everything(WordNetReader(packed, auto_download=False)), first)
            # A damaged copy is made again.
            saved = next((Path(tmp) / "unpacked").glob("*.json"))
            for damage in (b"", b"{}", b"[]", saved.read_bytes()[:-9], b'{"synsets": [[1]]}'):
                saved.write_bytes(damage)
                self.assertEqual(everything(WordNetReader(packed, auto_download=False)), first)
            # A new download is read.
            packed.write_bytes(lzma.compress(SAMPLE_WN_XML.replace('language="seto"', 'language="mulgi"').encode()))
            self.assertEqual(WordNetReader(packed, auto_download=False).langs(), ("mulgi", "vro"))

    def test_dictionary_sqlite_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "dictionary.sqlite"
            con = sqlite3.connect(str(db))
            con.executescript("""
                CREATE TABLE dict_entries (
                    id INTEGER PRIMARY KEY, entry_id TEXT, lang TEXT, headword TEXT, lookup_key TEXT,
                    homonym TEXT, pos TEXT, inflection_type TEXT, variants TEXT, localities TEXT,
                    cross_references TEXT, notes TEXT, source_slug TEXT, source_url TEXT
                );
                CREATE TABLE dict_definitions (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, lang TEXT, target_lang TEXT,
                    definition_text TEXT, norm_def TEXT, sense TEXT
                );
                CREATE TABLE dict_inflections (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, lang TEXT, form TEXT,
                    lookup_key TEXT, grammatical_tag TEXT, notation TEXT
                );
                CREATE TABLE dict_examples (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, lang TEXT, source_text TEXT,
                    target_text TEXT, target_lang TEXT, locality TEXT
                );
                CREATE TABLE dict_cognates (
                    id INTEGER PRIMARY KEY, concept_key TEXT, concept_lang TEXT, lang TEXT,
                    entry_rowid INTEGER, headword TEXT, pos TEXT, definition_text TEXT
                );
                INSERT INTO dict_entries VALUES
                    (1, 'synaq:kiil', 'vro', 'kiil', 'kiil', NULL, 'n', '12', '["kiil"]', '["Rõuge","Hargla"]', '[]', NULL, 'synaq', 'https://synaq.org');
                INSERT INTO dict_definitions VALUES (1, 1, 'vro', 'et', 'keel; kõne', 'keel', '1');
                INSERT INTO dict_inflections VALUES (1, 1, 'vro', 'kiilt', 'kiilt', 'Sg+Par', NULL);
                INSERT INTO dict_examples VALUES (1, 1, 'vro', 'Mi kõnõlõ kiilt.', 'Me räägime keelt.', 'et', 'Rõuge');
                INSERT INTO dict_cognates VALUES (1, 'keel', 'et', 'vro', 1, 'kiil', 'n', 'keel');
                CREATE VIRTUAL TABLE dict_definitions_fts USING fts5(
                    definition_text, content='dict_definitions', content_rowid='id'
                );
                INSERT INTO dict_definitions_fts(dict_definitions_fts) VALUES('rebuild');
            """)
            con.commit()
            con.close()

            dr = DictionaryReader(db, auto_download=False)
            self.assertEqual(dr.langs(), ("vro",))
            self.assertEqual(dr.sources("vro"), ("synaq",))
            by_head = dr.lookup("kiil", lang="vro")
            self.assertEqual(len(by_head), 1)
            self.assertEqual(by_head[0].definitions[0].text, "keel; kõne")
            self.assertEqual(dr.lookup("kiilt", lang="vro")[0].entry_id, "synaq:kiil")
            self.assertEqual(dr.entry("synaq:kiil").headword, "kiil")
            self.assertEqual(dr.search_definitions("keel", lang="vro")[0].entry_id, "synaq:kiil")
            self.assertEqual(dr.cognates("keel")[0].headword, "kiil")
            self.assertEqual(dr.localities("kiil", lang="vro"), {"Rõuge": 2, "Hargla": 1})
            dr.close()  # Windows cannot delete an open file


class HubAuthAndNLPTests(unittest.TestCase):
    def test_hub_token_resolution_and_stdlib_download(self):
        self.assertIn("wordnet", list_resources())
        self.assertIn("dictionary", list_resources())
        self.assertIn("meta", list_resources())
        self.assertIn("parallel-mt", list_resources())
        self.assertIn("parallel-quality", list_resources())
        self.assertIn("giella", list_resources())
        self.assertEqual(list_resources()["corpora"].default_repo, DEFAULT_DATA_REPO)
        with patch.dict(os.environ, {"HF_TOKEN": "hf_env_test"}, clear=False):
            self.assertEqual(hf_token(), "hf_env_test")
            self.assertEqual(hf_token("hf_explicit"), "hf_explicit")

        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(os.environ, {"SE_DATA_DIR": tmp}, clear=False), \
                patch("builtins.__import__", side_effect=self._block_hf_hub):
            with patch("south_estonian_nltk.hub._open") as opener:
                opener.return_value.__enter__.return_value = io.BytesIO(b"<LexicalResource/>")
                path = download("wordnet", token="hf_secret_123")
                self.assertTrue(path.is_file())
                first = opener.call_args_list[0]  # the licence files follow
                self.assertEqual(first.kwargs["token"], "hf_secret_123")
                self.assertIn("/datasets/south-estonian-nlp/south-estonian-wordnet/resolve/main/lewn-public.xml.xz", first.args[0])

            unauthorized = HTTPError("https://hf", 401, "Unauthorized", {}, None)
            with patch("south_estonian_nltk.hub._open", side_effect=unauthorized), \
                    self.assertRaisesRegex(ResourceUnavailable, "Authentication required"):
                download("wordnet", token="hf_bad", force=True)

    def test_download_says_the_terms_once_and_keeps_the_licence_files(self):
        from south_estonian_nltk import hub
        def answer(url, *, token=None, timeout=None):
            if broken and "NOTICE" in url:
                raise HTTPError(url, 404, "Missing", {}, None)
            return io.BytesIO(url.encode())
        for broken in (False, True):
            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"SE_DATA_DIR": tmp}), \
                    patch.object(hub, "_terms_shown", set()), patch("sys.stderr", new_callable=io.StringIO) as err, \
                    patch("builtins.__import__", side_effect=self._block_hf_hub), \
                    patch("south_estonian_nltk.hub._open", side_effect=answer):
                self.assertTrue(download("dictionary").is_file())
                download("meta", filename="sources.json")
                self.assertEqual(err.getvalue().count("noncommercial use only"), 1)
                root = Path(tmp) / "dataset" / DEFAULT_DATA_REPO.replace("/", "--")
                self.assertEqual((root / "NOTICE").is_file(), not broken)
                self.assertEqual((root / "LICENSE-NC-SA").is_file(), not broken)
                self.assertIn(f"huggingface.co/datasets/{DEFAULT_DATA_REPO}" if broken else str(root / "NOTICE"), err.getvalue())
                before = err.getvalue()
                download("dictionary", repo_id="someone/else")
                self.assertEqual(err.getvalue(), before)

    @staticmethod
    def _block_hf_hub(name, *args, **kwargs):
        if name == "huggingface_hub":
            raise ImportError("blocked in test")
        return __import__(name, *args, **kwargs)

    def test_nlp_utilities(self):
        self.assertEqual(normalize_orthography("Täʼ om siin'!", glottal="q"), "Täq om siinq!")
        self.assertEqual(normalize_orthography("so\u0303na", glottal=""), "sõna")
        self.assertEqual(normalize_orthography("syna", y_to_otilde=True), "sõna")

        fd = FreqDist(["kala", "kiil", "kala"])
        self.assertEqual(fd.N(), 3)
        self.assertEqual(fd.B(), 2)
        self.assertAlmostEqual(fd.freq("kala"), 2 / 3)
        self.assertEqual(fd.hapaxes(), ["kiil"])
        self.assertEqual(list(ngrams(["a", "b", "c"], 2)), [("a", "b"), ("b", "c")])
        hits = concordance(["Mi kõnõlõ kiilt.", "Kala ujoss."], "kiilt")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].match, "kiilt")

        self.assertEqual(chrf("Me räägime keelt.", "Me räägime keelt."), 100.0)
        self.assertGreater(chrf("Me räägime keelt", "Me räägime keelest"), 60.0)
        self.assertEqual(chrf("", "kala"), 0.0)

        self.assertEqual(len(stopwords.langs()), 8)
        self.assertTrue(stopwords.is_stopword("om", "vro"))
        self.assertTrue(stopwords.is_stopword("ninck", "old_south_estonian"))
        self.assertEqual(stopwords.remove(["Ma", "om", "kala", "ja", "kiil"], "vro"), ["kala", "kiil"])


class OptionalEnvIntegrationTests(unittest.TestCase):
    def test_optional_local_giella_and_speller(self):
        if not os.getenv("SE_GIELLA_ROOT"):
            self.skipTest("Set SE_GIELLA_ROOT to run GiellaLT and Speller integration tests")

        giella = Giella.from_env()
        if "analyze" in giella.capabilities("vro"):
            self.assertEqual(giella.lemmatize("kiilu", "vro", pos="N"), "kiil")

        speller = Speller.from_env()
        if "vro" in speller.langs():
            self.assertTrue(speller.is_correct("kiil", "vro"))
            bad = speller.check("kiill", "vro")
            self.assertFalse(bad.correct)
            self.assertIn("kiil", bad.suggestions)
