from __future__ import annotations

import unittest

from south_estonian_nltk.compounds import (
    CompoundSplit,
    split_compound,
    split_compound_text,
)
from south_estonian_nltk.giella import Analysis
from south_estonian_nltk.similarity import (
    FuzzyMatch,
    dialect_fuzzy_key,
    dialect_similarity,
    edit_distance,
    fuzzy_match,
    jaccard_similarity,
    normalized_edit_similarity,
)


class _FakeGiella:
    def __init__(self, results: dict[str, tuple[Analysis, ...]], *, fail: bool = False) -> None:
        self._results = results
        self._fail = fail

    def analyze(self, word: str, lang: str = "vro"):
        if self._fail:
            raise RuntimeError("HFST unavailable")
        return self._results.get(word, ())


class TestCompounds(unittest.TestCase):
    def test_lexicon_dp_compounds(self) -> None:
        res1 = split_compound("vahtsõaastakuu", lang="vro")
        self.assertIsInstance(res1, CompoundSplit)
        self.assertEqual(res1.parts, ("vahtsõ", "aasta", "kuu"))
        self.assertEqual(res1.method, "lexicon")
        self.assertTrue(res1.is_compound)

        res2 = split_compound("keelepesä", lang="vro")
        self.assertEqual(res2.parts, ("keele", "pesä"))
        self.assertEqual(res2.method, "lexicon")

        # Case preservation; an inflected final part needs GiellaLT
        self.assertEqual(split_compound("Keelepesä", lang="vro").parts, ("Keele", "pesä"))
        self.assertEqual(split_compound("Keelepesäh", lang="vro").parts, ("Keelepesäh",))

        res4 = split_compound("rahvalaul", lang="seto")
        self.assertEqual(res4.parts, ("rahva", "laul"))

        res5 = split_compound("Võromaa", lang="vro")
        self.assertEqual(res5.parts, ("Võro", "maa"))

    def test_hyphenated_compounds_vs_clitic_negation(self) -> None:
        vv = split_compound("Vana-Võromaa", lang="vro")
        self.assertEqual(vv.parts, ("Vana", "Võromaa"))
        self.assertEqual(vv.method, "hyphen")
        self.assertTrue(vv.is_compound)

        ap = split_compound("Abja-Paluoja", lang="mulgi")
        self.assertEqual(ap.parts, ("Abja", "Paluoja"))
        self.assertEqual(ap.method, "hyphen")

        # Clitic negation MUST NOT be split
        for neg in ("olõ-i", "olõ-iq", "olõ-i’", "olõ-s", "saa-i", "tiiä-i"):
            with self.subTest(neg=neg):
                res = split_compound(neg, lang="vro")
                self.assertEqual(res.parts, (neg,))
                self.assertEqual(res.method, "none")
                self.assertFalse(res.is_compound)

    def test_giella_priority_and_graceful_fallback(self) -> None:
        giella_ok = _FakeGiella({
            "keelepesä": (Analysis("kiil#pesä", ("N", "Sg", "Nom")),),
        })
        res = split_compound("keelepesä", lang="vro", giella=giella_ok)
        self.assertEqual(res.parts, ("kiil", "pesä"))
        self.assertEqual(res.method, "giella")

        # When Giella raises an exception, fall back cleanly to lexicon DP
        giella_fail = _FakeGiella({}, fail=True)
        res_fb = split_compound("keelepesä", lang="vro", giella=giella_fail)
        self.assertEqual(res_fb.parts, ("keele", "pesä"))
        self.assertEqual(res_fb.method, "lexicon")

    def test_custom_lexicon_and_text_splitting(self) -> None:
        custom = split_compound("tsirgupesä", lang="vro", lexicon=["tsirgu", "pesä"])
        self.assertEqual(custom.parts, ("tsirgu", "pesä"))
        self.assertEqual(custom.method, "lexicon")

        text_splits = split_compound_text("Vana-Võromaa keelepesä olõ-i väiku.", lang="vro")
        by_word = {s.word: s for s in text_splits}
        self.assertEqual(by_word["Vana-Võromaa"].parts, ("Vana", "Võromaa"))
        self.assertEqual(by_word["keelepesä"].parts, ("keele", "pesä"))
        self.assertEqual(by_word["olõ-i"].parts, ("olõ-i",))
        self.assertEqual(by_word["väiku"].parts, ("väiku",))


class TestSimilarity(unittest.TestCase):
    def test_edit_distance_and_normalized(self) -> None:
        self.assertEqual(edit_distance("võro", "võro"), 0)
        self.assertEqual(edit_distance("võro", "võru"), 1)
        self.assertEqual(edit_distance("", "maa"), 3)
        # Adjacent transposition: Levenshtein = 2, Damerau-Levenshtein = 1
        self.assertEqual(edit_distance("laul", "lual", transposition=False), 2)
        self.assertEqual(edit_distance("laul", "lual", transposition=True), 1)
        self.assertAlmostEqual(normalized_edit_similarity("võro", "võru"), 0.75)
        self.assertEqual(normalized_edit_similarity("", ""), 1.0)

    def test_jaccard_similarity(self) -> None:
        self.assertEqual(jaccard_similarity("võro", "võro", n=3), 1.0)
        self.assertEqual(jaccard_similarity("om", "om", n=3), 1.0)
        self.assertEqual(jaccard_similarity("", "maa", n=3), 0.0)
        self.assertAlmostEqual(jaccard_similarity("võro", "võru", n=3), 1 / 3)
        with self.assertRaises(ValueError):
            jaccard_similarity("a", "b", n=0)

    def test_dialect_fuzzy_key_cross_variety_variants(self) -> None:
        # Inessive -h / -hn / -n across Võro, Seto, Mulgi, Tartu
        self.assertEqual(dialect_fuzzy_key("Võroh"), "võron")
        self.assertEqual(dialect_fuzzy_key("Võrohn"), "võron")
        self.assertEqual(dialect_fuzzy_key("Võron"), "võron")

        # Glottal stops q / ’ / ' / ʼ / ʔ
        self.assertEqual(dialect_fuzzy_key("olõ-iq"), "olõ-i")
        self.assertEqual(dialect_fuzzy_key("olõ-i’"), "olõ-i")
        self.assertEqual(dialect_fuzzy_key("olõ-i'"), "olõ-i")
        self.assertEqual(dialect_fuzzy_key("olõ-iʼ"), "olõ-i")
        self.assertEqual(dialect_fuzzy_key("majaʔ"), "maja")

        # Võro y -> õ, palatalization stripping, spoken geminate collapse
        self.assertEqual(dialect_fuzzy_key("kyik"), "kõik")
        self.assertEqual(dialect_fuzzy_key("pal'lo"), "pallo")
        self.assertEqual(dialect_fuzzy_key("majahh"), "majan")
        self.assertEqual(dialect_fuzzy_key("puhtass"), "puhtas")

        # Optional vowel harmonization (õ/e, ä/a)
        self.assertEqual(
            dialect_fuzzy_key("elämä", harmonize_vowels=True),
            dialect_fuzzy_key("elama", harmonize_vowels=True),
        )
        self.assertEqual(
            dialect_fuzzy_key("tõnõ", harmonize_vowels=True),
            dialect_fuzzy_key("tene", harmonize_vowels=True),
        )

    def test_dialect_similarity_and_fuzzy_match(self) -> None:
        self.assertEqual(dialect_similarity("Võron", "Võron"), 1.0)
        sim_voro = dialect_similarity("Võroh", "Võron")
        self.assertGreater(sim_voro, 0.9)
        sim_neg = dialect_similarity("olõ-iq", "olõ-i’")
        self.assertGreater(sim_neg, 0.9)
        self.assertGreater(sim_voro, dialect_similarity("Võroh", "Tarto"))

        matches = fuzzy_match(
            "Võroh",
            ["Tarto", "Võron", "Võrohn", "Võru", "Mulgi"],
            threshold=0.6,
            limit=3,
        )
        self.assertTrue(all(isinstance(m, FuzzyMatch) for m in matches))
        self.assertGreaterEqual(len(matches), 2)
        self.assertEqual(matches[0].dialect_distance, 0)
        self.assertIn(matches[0].candidate, {"Võron", "Võrohn"})
        self.assertEqual(fuzzy_match("Võroh", ["Võron"], limit=0), [])


if __name__ == "__main__":
    unittest.main()
