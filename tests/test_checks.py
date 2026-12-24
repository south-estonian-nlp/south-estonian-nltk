import unittest
from pathlib import Path

from south_estonian_nltk import check_grammar, find_estonian_words
from south_estonian_nltk.giella import Analysis
from south_estonian_nltk.grammar import _divvun_findings


class FakeGiella:
    root = Path("missing")

    def analyze_many(self, words, lang="vro"):
        verb = Analysis("olema" if lang == "mulgi" else "olõma", ("V", "Act", "Ind", "Prs", "Sg3"))
        return {word: (verb,) if word == "om" else () for word in words}


class CheckTests(unittest.TestCase):
    def test_copula_agreement_in_all_three_varieties(self):
        for lang, fix in (("vro", "olõ"), ("seto", "olõ"), ("mulgi", "ole")):
            (finding,) = check_grammar("Tä om. Ma om kodon.", lang, giella=FakeGiella())
            self.assertEqual((finding.text, finding.span.start, finding.suggestions), ("om", 10, (fix,)))

    def test_other_variety_is_rejected(self):
        with self.assertRaises(ValueError):
            check_grammar("Ma om.", "leivu", giella=FakeGiella())

    def test_divvun_offsets_are_converted(self):
        output = (
            '{"errs":[["xx",3,5,"typo","The word \\"xx\\" is not in the dictionary.",["yy"],"Spelling error"]],'
            '"text":"\U0001F600 xx"}\n'
        )
        (finding,) = _divvun_findings("a\n\U0001F600 xx\n", output)
        self.assertEqual("a\n\U0001F600 xx"[finding.span.start:finding.span.end], "xx")
        self.assertEqual(finding.code, "typo")
        self.assertEqual(finding.message, 'The word "xx" is not in the dictionary.')
        self.assertEqual(finding.suggestions, ("yy",))

    def test_native_divvun_grammar_all_three_varieties(self):
        from south_estonian_nltk import Giella

        local_root = Path(__file__).resolve().parents[2] / "giellalt-south-estonian-dict"
        if not local_root.is_dir():
            self.skipTest("local GiellaLT checkout unavailable")
        giella = Giella(local_root)
        for lang, text, expected_code, expected_fix in (
            ("vro", "Ma taha laulma.", "infinitive-da", "lauldaq"),
            ("seto", "Ma om kodon.", "agreement", "olõ"),
            ("mulgi", "Mia om kodun.", "agreement", "ole"),
            ("mulgi", "Ma ole sääl olnud.", "participle-ending", "olnu"),
        ):
            if "grammar" not in giella.capabilities(lang):
                self.skipTest(f"native grammar checker unavailable for {lang}")
            with self.subTest(lang=lang):
                findings = check_grammar(text, lang, giella=giella)
                matched = [f for f in findings if f.code == expected_code]
                self.assertEqual(len(matched), 1)
                self.assertIn(expected_fix, matched[0].suggestions)
                self.assertTrue(matched[0].message)

    def test_estonian_endings(self):
        found = find_estonian_words("Ta on tulnud. Tulnud!", "vro")
        self.assertEqual([(w.text, w.count, w.evidence) for w in found], [("tulnud", 2, ("ending",))])


if __name__ == "__main__":
    unittest.main()
