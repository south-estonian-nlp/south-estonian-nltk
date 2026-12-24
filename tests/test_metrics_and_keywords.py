from __future__ import annotations

import dataclasses
import math
import tempfile
import unittest

from south_estonian_nltk.corpus.stopwords import stopwords
from south_estonian_nltk.giella import Giella, ResourceUnavailable
from south_estonian_nltk.keywords import Keyword, extract_keywords
from south_estonian_nltk.metrics import (
    LexicalDiversityReport,
    ReadabilityReport,
    lexical_diversity,
    readability,
)

VORO_TEXT = (
    "Võro kiil om vana lõunaeesti kiil, midä kõnõldas Lõuna-Eestin. "
    "Võro Instituut uur võro kiilt ja kultuuri egä päiv. "
    "Uma Leht kirotas võro keelen külaelost, kirändüsest ja luudusõst. "
    "Haanja korgõq mäeq ja suuri mõtso vaihõl olõvaq järveq ommaq ilosaq."
)

SETO_TEXT = (
    "Seto leelo om UNESCO vaimsõ kultuuriperändi nimekiräh. "
    "Setomaa rahvas hoit umma kiilt, rahvarõivit ja vano kombit. "
    "Kuningriigipäiv tuu kokko hulga seto lauljit ja käsitüümeistrit."
)

MULGI_TEXT = (
    "Mulgi kiil ja kultuur om tähtis osa Lõuna-Eesti perändist. "
    "Mulgimaa talupojaq pidäsive vanast suuri talusid ja kasvatasive lina. "
    "Mulgi pudru tegemine om siiäni avvu seen."
)


class MetricsTests(unittest.TestCase):
    def test_empty_and_punctuation_only_inputs(self) -> None:
        for sample in ("", "   \n\t  ", "... !? — , ; :", "123 45.67"):
            rep = readability(sample, lang="vro")
            self.assertIsInstance(rep, ReadabilityReport)
            self.assertEqual(rep.lang, "vro")
            self.assertEqual(rep.sentences, 0)
            self.assertEqual(rep.words, 0)
            self.assertEqual(rep.long_words, 0)
            self.assertEqual(rep.syllables, 0)
            self.assertEqual(rep.avg_sentence_length, 0.0)
            self.assertEqual(rep.long_word_ratio, 0.0)
            self.assertEqual(rep.avg_syllables_per_word, 0.0)
            self.assertEqual(rep.polysyllable_ratio, 0.0)
            self.assertEqual(rep.lix, 0.0)
            self.assertEqual(rep.lix_level, "very_easy")

            div = lexical_diversity(sample, lang="seto")
            self.assertIsInstance(div, LexicalDiversityReport)
            self.assertEqual(div.lang, "seto")
            self.assertEqual(div.tokens, 0)
            self.assertEqual(div.types, 0)
            self.assertEqual(div.ttr, 0.0)
            self.assertEqual(div.root_ttr, 0.0)
            self.assertEqual(div.mtld, 0.0)
            self.assertEqual(div.hapax_count, 0)
            self.assertEqual(div.hapax_ratio, 0.0)

    def test_lix_calculation_accuracy(self) -> None:
        # Sentence 1: 4 words ("Kass"(4), "magas"(5), "suurõn"(6), "tarõn"(5)) -> 0 long words
        # Sentence 2: 4 words ("Pini"(4), "joosõs"(6), "korgõmbast"(10), "mäest"(5)) -> 1 long word
        # Total: 8 words, 2 sentences -> avg_sentence_length = 4.0
        # long_words = 1 -> 100 * (1 / 8) = 12.5
        # LIX = 4.0 + 12.5 = 16.5
        text = "Kass magas suurõn tarõn. Pini joosõs korgõmbast mäest."
        rep = readability(text, lang="võro")
        self.assertEqual(rep.lang, "vro")
        self.assertEqual(rep.sentences, 2)
        self.assertEqual(rep.words, 8)
        self.assertEqual(rep.long_words, 1)
        self.assertAlmostEqual(rep.avg_sentence_length, 4.0, places=6)
        self.assertAlmostEqual(rep.long_word_ratio, 0.125, places=6)
        self.assertAlmostEqual(rep.lix, 16.5, places=6)
        self.assertEqual(rep.lix_level, "very_easy")

    def test_syllable_statistics(self) -> None:
        text = "Kass magas suurõn tarõn. Pini joosõs korgõmbast mäest."
        with tempfile.TemporaryDirectory() as empty:
            rep = readability(text, giella=Giella(empty))
        self.assertIsNone(rep.syllables)
        self.assertIsNone(rep.avg_syllables_per_word)
        self.assertIsNone(rep.polysyllable_ratio)
        try:
            giella = Giella.from_env()
        except ResourceUnavailable:
            self.skipTest("Set SE_GIELLA_ROOT to count syllables")
        rep = readability(text, giella=giella)
        self.assertEqual(rep.syllables, 15)
        self.assertAlmostEqual(rep.avg_syllables_per_word, 15 / 8)
        self.assertAlmostEqual(rep.polysyllable_ratio, 1 / 8)

    def test_readability_across_varieties(self) -> None:
        for text, lang, expected_code in (
            (VORO_TEXT, "vro", "vro"),
            (SETO_TEXT, "setu", "seto"),
            (MULGI_TEXT, "mulk", "mulgi"),
        ):
            rep = readability(text, lang=lang)
            self.assertEqual(rep.lang, expected_code)
            self.assertGreater(rep.sentences, 0)
            self.assertGreater(rep.words, 10)
            self.assertGreater(rep.lix, 0.0)
            self.assertIn(rep.lix_level, {"very_easy", "easy", "medium", "difficult", "very_difficult"})

        with self.assertRaises(ValueError):
            readability(VORO_TEXT, lang="unknown_variety")

    def test_lexical_diversity_formulas(self) -> None:
        text = "mõts järv mõts mägi tii järv küla talo mõts"
        # 9 tokens, 6 types: mõts(3), järv(2), mägi(1), tii(1), küla(1), talo(1) -> 4 hapax
        div = lexical_diversity(text, lang="vro")
        self.assertEqual(div.tokens, 9)
        self.assertEqual(div.types, 6)
        self.assertAlmostEqual(div.ttr, 6 / 9, places=6)
        self.assertAlmostEqual(div.root_ttr, 6 / math.sqrt(9), places=6)
        self.assertAlmostEqual(div.hapax_ratio, 4 / 9, places=6)

    def test_mtld_stability_and_bounds(self) -> None:
        # All identical tokens -> every 2 tokens TTR hits 0.5 <= 0.72 -> MTLD = 2.0
        self.assertAlmostEqual(lexical_diversity(" ".join(["kiil"] * 40)).mtld, 2.0, places=6)

        # All unique tokens -> factors = 0 -> MTLD equals sequence length
        unique_words = [
            "kala", "maja", "mõts", "järv", "mägi", "talo", "külä", "liin",
            "päiv", "aig", "sõna", "kiil", "laul", "raamat", "kivi",
        ]
        self.assertAlmostEqual(lexical_diversity(" ".join(unique_words)).mtld, 15.0, places=6)

        # Length stability: repeating a varied passage yields far more stable MTLD than TTR
        div1 = lexical_diversity(f"{VORO_TEXT} {SETO_TEXT} {MULGI_TEXT}", lang="vro")
        div3 = lexical_diversity(
            f"{VORO_TEXT} {SETO_TEXT} {MULGI_TEXT} " * 3,
            lang="vro",
        )
        # TTR drops sharply when length triples, while MTLD remains in a close band
        self.assertLess(div3.ttr, div1.ttr * 0.5)
        self.assertGreater(div3.mtld, 10.0)
        self.assertLess(abs(div3.mtld - div1.mtld) / div1.mtld, 0.35)

        with self.assertRaises(ValueError):
            lexical_diversity("kala maja", mtld_threshold=0.0)
        with self.assertRaises(ValueError):
            lexical_diversity("kala maja", mtld_threshold=1.0)

    def test_lexical_diversity_case_sensitivity(self) -> None:
        text = "Võro võro Kiil kiil"
        rep_lower = lexical_diversity(text, lang="vro", lowercase=True)
        rep_cased = lexical_diversity(text, lang="vro", lowercase=False)
        self.assertEqual(rep_lower.tokens, 4)
        self.assertEqual(rep_lower.types, 2)
        self.assertEqual(rep_cased.types, 4)

    def test_dataclasses_frozen_and_slotted(self) -> None:
        rep = readability(VORO_TEXT)
        div = lexical_diversity(VORO_TEXT)
        self.assertTrue(dataclasses.is_dataclass(rep))
        self.assertTrue(dataclasses.is_dataclass(div))
        self.assertFalse(hasattr(rep, "__dict__"))
        self.assertFalse(hasattr(div, "__dict__"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rep.words = 999  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            div.tokens = 999  # type: ignore[misc]


class KeywordsTests(unittest.TestCase):
    def test_empty_and_stopword_only_inputs(self) -> None:
        for method in ("rake", "textrank", "tfidf"):
            self.assertEqual(extract_keywords("", method=method), [])
            self.assertEqual(extract_keywords("   ... !? ", method=method), [])
            self.assertEqual(extract_keywords("om ja ku sis ei", lang="vro", method=method), [])
            self.assertEqual(extract_keywords(VORO_TEXT, method=method, top_n=0), [])

    def test_rake_extracts_phrases_and_filters_stopwords(self) -> None:
        vro_stops = stopwords.word_set("vro")
        kws = extract_keywords(VORO_TEXT, lang="vro", method="rake", top_n=10, max_words=3)
        self.assertTrue(kws)
        self.assertLessEqual(len(kws), 10)
        for kw in kws:
            self.assertIsInstance(kw, Keyword)
            self.assertEqual(kw.method, "rake")
            self.assertGreater(kw.score, 0.0)
            self.assertGreaterEqual(kw.count, 1)
            parts = kw.phrase.split()
            self.assertLessEqual(len(parts), 3)
            for part in parts:
                self.assertNotIn(part, vro_stops)

        # Verify scores are non-increasing
        scores = [kw.score for kw in kws]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_rake_exact_scoring_and_extra_stopwords(self) -> None:
        # "vana võro kiil" (len 3) and "võro kultuur" (len 2) separated by stopword "ja"
        text = "vana võro kiil ja võro kultuur."
        kws = extract_keywords(text, lang="vro", method="rake", top_n=5, max_words=3)
        by_phrase = {kw.phrase: kw for kw in kws}
        self.assertIn("vana võro kiil", by_phrase)
        self.assertIn("võro kultuur", by_phrase)
        # word scores: vana=3/1=3, kiil=3/1=3, võro=(3+2)/2=2.5, kultuur=2/1=2
        self.assertAlmostEqual(by_phrase["vana võro kiil"].score, 8.5, places=6)
        self.assertAlmostEqual(by_phrase["võro kultuur"].score, 4.5, places=6)

        filtered = extract_keywords(
            text,
            lang="vro",
            method="rake",
            extra_stopwords=["võro"],
        )
        for kw in filtered:
            self.assertNotIn("võro", kw.phrase.split())

    def test_rake_long_stopword_free_run_respects_max_words(self) -> None:
        text = "vana roheline korgõ haanja mõts"
        kws = extract_keywords(text, lang="vro", method="rake", max_words=2, top_n=10)
        self.assertTrue(kws)
        for kw in kws:
            self.assertLessEqual(len(kw.phrase.split()), 2)

    def test_textrank_across_varieties_and_merging(self) -> None:
        # Repeated adjacent content words should merge into keyphrases
        text = (
            "Seto leelo om väega tähtis. "
            "Seto leelo kõlas kuningriigipääväl. "
            "Seto leelo ja rahvarõivaq hoitvaq Setomaa kultuuri."
        )
        kws = extract_keywords(text, lang="seto", method="textrank", top_n=8, window=4)
        self.assertTrue(kws)
        seto_stops = stopwords.word_set("seto")
        phrases = [kw.phrase for kw in kws]
        self.assertIn("seto leelo", phrases)
        for kw in kws:
            self.assertEqual(kw.method, "textrank")
            self.assertGreater(kw.score, 0.0)
            for word in kw.phrase.split():
                self.assertNotIn(word, seto_stops)

        # Mulgi text
        mulgi_kws = extract_keywords(MULGI_TEXT, lang="mulgi", method="textrank", top_n=5)
        self.assertTrue(mulgi_kws)
        mulgi_stops = stopwords.word_set("mulgi")
        for kw in mulgi_kws:
            for word in kw.phrase.split():
                self.assertNotIn(word, mulgi_stops)

    def test_tfidf_with_idf_corpus_docs_and_fallback(self) -> None:
        # 1. Explicit IDF mapping
        custom_idf = {"leelo": 5.0, "seto": 1.0, "kuningriigipäiv": 4.0}
        kws_idf = extract_keywords(SETO_TEXT, lang="seto", method="tfidf", idf=custom_idf, top_n=5)
        self.assertTrue(kws_idf)
        for kw in kws_idf:
            self.assertEqual(kw.method, "tfidf")
        by_phrase = {kw.phrase: kw for kw in kws_idf}
        self.assertIn("leelo", by_phrase)

        # 2. Corpus docs iterable (generator)
        corpus = (doc for doc in (VORO_TEXT, SETO_TEXT, MULGI_TEXT))
        kws_corpus = extract_keywords(
            MULGI_TEXT,
            lang="mulgi",
            method="tfidf",
            corpus_docs=corpus,
            top_n=8,
        )
        self.assertTrue(kws_corpus)
        mulgi_stops = stopwords.word_set("mulgi")
        for kw in kws_corpus:
            self.assertNotIn(kw.phrase, mulgi_stops)
            self.assertGreater(kw.score, 0.0)

        # 3. Sentence-level IDF fallback
        kws_fallback = extract_keywords(VORO_TEXT, lang="vro", method="tfidf", top_n=8)
        self.assertTrue(kws_fallback)
        vro_stops = stopwords.word_set("vro")
        for kw in kws_fallback:
            self.assertNotIn(kw.phrase, vro_stops)
            self.assertGreater(kw.score, 0.0)

        # 4. Extra stopwords
        kws_filtered = extract_keywords(
            VORO_TEXT,
            lang="vro",
            method="tfidf",
            extra_stopwords=["võro"],
            top_n=10,
        )
        self.assertNotIn("võro", {kw.phrase for kw in kws_filtered})

    def test_unified_dispatcher_and_errors(self) -> None:
        self.assertTrue(extract_keywords(VORO_TEXT, lang="vro", method="rake", top_n=5))
        self.assertTrue(extract_keywords(VORO_TEXT, lang="vro", method="TextRank", top_n=5, window=3))
        self.assertTrue(extract_keywords(VORO_TEXT, lang="vro", method="TFIDF", top_n=5))
        with self.assertRaises(ValueError):
            extract_keywords(VORO_TEXT, method="bm25")

    def test_keyword_dataclass_frozen_and_slotted(self) -> None:
        kw = Keyword(phrase="võro kiil", score=4.2, count=2, method="rake")
        self.assertFalse(hasattr(kw, "__dict__"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            kw.score = 1.0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
