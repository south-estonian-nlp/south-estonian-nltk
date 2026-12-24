import json
import sys
import unittest

from south_estonian_nltk import (
    Entity,
    Giella,
    Pipeline,
    ResourceUnavailable,
    Span,
    Token,
    format_conllu,
    parse_conllu,
    redact,
    span_tokenize,
)
from south_estonian_nltk.adapters import ConlluCommand, email_entities
from south_estonian_nltk.pipeline import Annotation


class TextTests(unittest.TestCase):
    def test_native_orthography_and_offsets(self):
        text = "  Olõ-i, Claude’ile! Täʼ kõnõlõ kiilt ja so\u0303nna.\n\nMa 3,14: vala."
        doc = Pipeline("võro")(text)
        self.assertEqual(doc.lang, "vro")
        self.assertEqual(len(doc.paragraphs), 2)
        self.assertEqual(len(doc.sentences), 3)
        self.assertEqual([t.text for t in doc.tokens[:5]], ["Olõ-i", ",", "Claude’ile", "!", "Täʼ"])
        self.assertIn("so\u0303nna", [t.text for t in doc.tokens])
        self.assertTrue(all(t.span.extract(text) == t.text for t in doc.tokens))
        self.assertEqual(json.loads(doc.to_json())["text"], text)
        rows = parse_conllu(doc.to_conllu())[0].rows
        self.assertEqual(rows[0].misc, "TokenRange=2:7|SpaceAfter=No")
        self.assertEqual(rows[-1].upos, "PUNCT")

    def test_urls_emails_and_numbers(self):
        text = "Kae www.example.org. Telli: võro@example.org! 2.50."
        doc = Pipeline()(text)
        self.assertEqual([t.kind for t in doc.tokens if t.text in {"www.example.org", "võro@example.org", "2.50"}],
                         ["url", "email", "number"])
        self.assertEqual(len(doc.sentences), 3)
        self.assertEqual(redact(text, email_entities(text)), "Kae www.example.org. Telli: [EMAIL]! 2.50.")

    def test_whitespace_and_redaction_alignment(self):
        self.assertEqual(Pipeline()(" \n  ").to_conllu(), "")
        self.assertEqual(span_tokenize(" ⸺ "), [Token("⸺", Span(1, 2), "punctuation")])
        self.assertEqual(redact("Võro liin", [Entity("LOC", Span(0, 4), "Võro")]), "[LOC] liin")
        with self.assertRaises(ValueError):
            Pipeline(annotation=lambda *args: Annotation(entities=(Entity("LOC", Span(0, 4), "x"),)))("Võro liin")
        with self.assertRaises(ValueError):
            Pipeline("estonian")

    def test_south_estonian_sentence_boundary_rules(self):
        def sents(text: str) -> list[str]:
            doc = Pipeline()(text)
            return [s.span.extract(doc.text) for s in doc.sentences]

        # 1. List abbreviations close a sentence before uppercase, stay joined before lowercase
        self.assertEqual(
            sents("Õunad, pirnid jne. Järgmine lause. Muud jne. asjad."),
            ["Õunad, pirnid jne.", "Järgmine lause.", "Muud jne. asjad."],
        )
        # 2. Diplomatic uncertainty markers [? ...] and (? ...) do not split
        self.assertEqual(
            sents("Taa [? sõna] ja (? tõõnõ) om hää."),
            ["Taa [? sõna] ja (? tõõnõ) om hää."],
        )
        # 3. Embedded quoted exclamation/question followed by lowercase stays joined
        self.assertEqual(
            sents("Ta ütel „Kaeq perrä!” vastussõst. Järgmine."),
            ["Ta ütel „Kaeq perrä!” vastussõst.", "Järgmine."],
        )
        # 4. Ordinals before lowercase stay joined, sentence-final numbers before uppercase split
        self.assertEqual(
            sents("5. märtsil 1990. a. sündü. Ta oli 18. Sis läts edesi."),
            ["5. märtsil 1990. a. sündü.", "Ta oli 18.", "Sis läts edesi."],
        )
        # 5. 'om.' (verb 'is') is NOT treated as an abbreviation in prose
        self.assertEqual(
            sents("Taa hää om. Päiv paistus."),
            ["Taa hää om.", "Päiv paistus."],
        )


class InterchangeTests(unittest.TestCase):
    def test_roundtrip_mwt_and_empty_node(self):
        sample = ("# newdoc id = one\n# sent_id = 12\n"
                  "1-2\tcan't\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No\n"
                  "1\tca\tcan\tAUX\t_\t_\t0\troot\t_\t_\n"
                  "2\tn't\tnot\tPART\t_\t_\t1\tadvmod\t_\t_\n"
                  "2.1\tcan\tcan\tAUX\t_\t_\t_\t_\t1:dep\t_\n\n")
        parsed = parse_conllu(sample.replace("\n", "\r\n"))
        self.assertEqual(parsed[0].comment("sent_id"), "12")
        self.assertEqual(parsed[0].rows[-1].id, "2.1")
        self.assertEqual(format_conllu(parsed), sample)
        with self.assertRaisesRegex(ValueError, "10 columns"):
            parse_conllu("1\tkiil\n")

    def test_command_adapter(self):
        program = "import sys; print('1\\t' + sys.stdin.read() + '\\t_\\t_\\t_\\t_\\t0\\troot\\t_\\t_')"
        doc = Pipeline(annotation=ConlluCommand([sys.executable, "-c", program]))("Kala")
        self.assertEqual(doc.syntax[0].rows[0].deprel, "root")


class GiellaTests(unittest.TestCase):
    def setUp(self):
        try:
            self.giella = Giella.from_env()
        except ResourceUnavailable:
            self.skipTest("Set SE_GIELLA_ROOT to run GiellaLT integration tests")
        if "analyze" not in self.giella.capabilities("vro"):
            self.skipTest("Build the GiellaLT transducers first")

    def test_voro_lookup_generate_and_hyphenation(self):
        analyses = self.giella.analyze("kiilu")
        self.assertIn(("N", "Sg", "Gen"), {a.tags for a in analyses if a.lemma == "kiil"})
        self.assertIn("kiilu", self.giella.generate("kiil", ("N", "Sg", "Gen")))
        if "hyphenate" in self.giella.capabilities("vro"):
            self.assertEqual(self.giella.syllabify("mõistma"), ("mõist", "ma"))
        self.assertEqual(self.giella.analyze("zzzzqqwwqqzz"), ())
        with self.assertRaises(ResourceUnavailable):
            self.giella.analyze("kiil", "kraasna")

    def test_seto_and_mulgi_lookups(self):
        for lang in ("seto", "mulgi"):
            if "generate" not in self.giella.capabilities(lang):
                continue
            with self.subTest(lang=lang):
                self.assertIn("kala", self.giella.generate("kala", "N+Sg+Nom", lang))
