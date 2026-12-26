import tempfile
import unittest
from pathlib import Path

from south_estonian_nltk.pipeline import Annotation, Pipeline
from south_estonian_nltk.pos_tagger import (
    AveragedPerceptron,
    POSTagger,
    POSToken,
    pos_tag,
)


class POSTaggerTests(unittest.TestCase):
    def test_default_model_loads_and_is_cached(self):
        t1 = POSTagger.default()
        t2 = POSTagger.default()
        self.assertIs(t1, t2)
        self.assertIsInstance(t1, POSTagger)
        self.assertGreaterEqual(len(t1.model.classes), 10)
        self.assertGreater(len(t1.model.weights), 1000)

    def test_packed_model_equals_the_readable_one(self):
        source = Path(__file__).resolve().parents[1] / "training" / "pos_tagger.json.gz"
        if not source.is_file():
            self.skipTest("the readable model is only in the repository")
        readable, packed = POSTagger.load(source), POSTagger.default()
        self.assertEqual(len(readable.model.weights), len(packed.model.weights))
        self.assertEqual((readable.tagdict, readable.metadata), (packed.tagdict, packed.metadata))
        self.assertEqual(readable.model._sorted_classes, packed.model._sorted_classes)
        for feature in list(readable.model.weights)[::11]:
            self.assertEqual(packed.model.weights.get(feature), readable.model.weights[feature], feature)

    def test_packed_files(self):
        tagger = POSTagger.train([("vro", [("Ma", "PRON"), ("olõ", "AUX"), ("koton", "NOUN")])] * 5, epochs=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = tagger.save(Path(tmp) / "small.bin")
            restored = POSTagger.load(path)
            for text in ("Ma olõ koton", "\ud800 olõ", ""):
                self.assertEqual(restored.tag_spans(text), tagger.tag_spans(text))
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                POSTagger.load(path)
            path.write_bytes(b"something else")
            with self.assertRaises(ValueError):
                POSTagger.load(path)
        with self.assertRaisesRegex(TypeError, "packed"):
            restored.to_dict()

    def test_tag_across_four_varieties_and_exact_offsets(self):
        tagger = POSTagger.default()
        samples = [
            ("vro", "Ma käve Võroh ja näi suurt järve."),
            ("seto", "Miiq lätsimi Verskahe ja laulimi ütehkuuh."),
            ("mulgi", "Tämbä om illos ilm, a eile sadas vihma."),
            ("tartu", "Tuu oli hää päiv ja rahvas tull kokko."),
        ]
        for lang, text in samples:
            with self.subTest(lang=lang):
                tokens = tagger.tag_spans(text, lang=lang)
                self.assertGreater(len(tokens), 4)
                for tok in tokens:
                    self.assertIsInstance(tok, POSToken)
                    self.assertEqual(text[tok.span.start:tok.span.end], tok.text)
                    self.assertEqual(tok.span.extract(text), tok.text)
                    self.assertEqual(tok.start, tok.span.start)
                    self.assertEqual(tok.end, tok.span.end)
                    self.assertGreater(tok.confidence, 0.0)
                    self.assertLessEqual(tok.confidence, 1.0)
                # Sentence-final period should be PUNCT
                self.assertEqual(tokens[-1].text, ".")
                self.assertEqual(tokens[-1].upos, "PUNCT")
                # Check common conjunctions and pronouns are sensibly tagged
                by_lower = {t.text.casefold(): t.upos for t in tokens}
                if "ja" in by_lower:
                    self.assertEqual(by_lower["ja"], "CCONJ")
                if "ma" in by_lower:
                    self.assertEqual(by_lower["ma"], "PRON")
                if "om" in by_lower:
                    self.assertEqual(by_lower["om"], "AUX")

    def test_numbers_punctuation_and_empty_input(self):
        tagger = POSTagger.default()
        self.assertEqual(tagger.tag("", "vro"), [])
        self.assertEqual(tagger.tag("   \n\t ", "vro"), [])
        self.assertEqual(tagger.tag([], "vro"), [])

        tokens = tagger.tag_spans("Aastal 2026 oll' 3 päivä!", "vro")
        by_text = {t.text: t.upos for t in tokens}
        self.assertEqual(by_text["2026"], "NUM")
        self.assertEqual(by_text["3"], "NUM")
        self.assertEqual(by_text["!"], "PUNCT")

    def test_tag_tokens_and_tag_pos_convenience(self):
        pairs = POSTagger.default().tag(["Ma", "olõ", "koton"], lang="vro")
        self.assertEqual(len(pairs), 3)
        self.assertEqual([w for w, _ in pairs], ["Ma", "olõ", "koton"])
        self.assertEqual(pairs[0][1], "PRON")
        self.assertEqual(pairs[1][1], "AUX")

        res = pos_tag("Ma olõ koton.", lang="Võro")
        self.assertEqual(len(res), 4)
        self.assertEqual(res[0], ("Ma", "PRON"))
        self.assertEqual(res[-1], (".", "PUNCT"))

    def test_pipeline_integration(self):
        tagger = POSTagger.default()
        text = "Ma käve Võroh. Sääl oll' hää ilm!"
        ann = tagger(text, "vro")
        self.assertIsInstance(ann, Annotation)
        self.assertIsNotNone(ann.conllu)
        self.assertEqual(tagger("   ", "vro"), Annotation())

        pipe = Pipeline("vro", annotation=tagger)
        doc = pipe(text)
        self.assertEqual(doc.lang, "vro")
        self.assertIsNotNone(doc.syntax)
        assert doc.syntax is not None
        self.assertEqual(len(doc.syntax), 2)
        all_rows = [row for sent in doc.syntax for row in sent.rows]
        self.assertEqual([r.form for r in all_rows], [t.text for t in doc.tokens])
        self.assertTrue(all(r.upos != "_" for r in all_rows))
        self.assertEqual(all_rows[-1].upos, "PUNCT")
        conllu_text = doc.to_conllu()
        self.assertIn("TokenRange=", conllu_text)
        self.assertIn("\tPUNCT\t", conllu_text)

    def test_train_evaluate_prune_and_save_load_roundtrip(self):
        train_sents = [
            ("vro", [("Ma", "PRON"), ("näi", "VERB"), ("suurt", "ADJ"), ("kassiq", "NOUN")]),
            ("vro", [("Sa", "PRON"), ("näit", "VERB"), ("väikut", "ADJ"), ("piniq", "NOUN")]),
            ("seto", [("Ma", "PRON"), ("süü", "VERB"), ("hüvvä", "ADJ"), ("leibä", "NOUN")]),
            ("mulgi", [("Ta", "PRON"), ("lääb", "VERB"), ("suurt", "ADJ"), ("tiid", "NOUN")]),
            ("tartu", [("Ma", "PRON"), ("käi", "VERB"), ("hää", "ADJ"), ("maja", "NOUN")]),
        ] * 8

        custom = POSTagger.train(train_sents, epochs=5, seed=7, min_weight=0.05)
        metrics = custom.evaluate(train_sents[:5])
        self.assertGreaterEqual(metrics["token_accuracy"], 0.95)
        self.assertGreaterEqual(metrics["sentence_accuracy"], 0.80)

        # Also test plain [(word, tag), ...] input format
        plain = [[("Ma", "PRON"), ("süü", "VERB"), ("leibä", "NOUN")]] * 4
        custom_plain = POSTagger.train(plain, epochs=3, seed=1, min_weight=0.01)
        self.assertEqual(custom_plain.evaluate(plain)["token_accuracy"], 1.0)

        # Save & load roundtrip for both .json and .json.gz
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "tiny.json"
            gz_path = Path(tmp) / "tiny.json.gz"
            custom.save(json_path)
            custom.save(gz_path)
            self.assertTrue(json_path.is_file())
            self.assertTrue(gz_path.is_file())
            self.assertLess(gz_path.stat().st_size, json_path.stat().st_size)

            loaded_json = POSTagger.load(json_path)
            loaded_gz = POSTagger.load(gz_path)
            sample = ["Ma", "näi", "suurt", "kassiq"]
            expected = custom.tag(sample, lang="vro")
            self.assertEqual(loaded_json.tag(sample, lang="vro"), expected)
            self.assertEqual(loaded_gz.tag(sample, lang="vro"), expected)
            self.assertEqual(
                [u for _, u in pos_tag("Ma näi suurt kassiq", lang="vro", tagger=loaded_gz)],
                [u for _, u in expected],
            )

    def test_averaged_perceptron_prune_and_serialization(self):
        ap = AveragedPerceptron(classes=("A", "B"))
        ap.update("A", "B", {"f1": 1.0, "f2": 0.01})
        ap.update("A", "A", {"f1": 1.0})
        ap.average_weights()
        removed = ap.prune(min_weight=0.05)
        self.assertGreaterEqual(removed, 1)
        self.assertIn("f1", ap.weights)
        self.assertNotIn("f2", ap.weights)

        restored = AveragedPerceptron.from_dict(ap.to_dict())
        self.assertEqual(restored.classes, ap.classes)
        self.assertEqual(restored.predict({"f1": 1.0}), "A")


if __name__ == "__main__":
    unittest.main()
