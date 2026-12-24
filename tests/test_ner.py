import json
import tempfile
import unittest
from pathlib import Path

from south_estonian_nltk.ner import (
    DEFAULT_GAZETTEER,
    GazetteerEntry,
    GazetteerNER,
    extract_named_entities,
)
from south_estonian_nltk.pipeline import Annotation, Entity, Pipeline, redact


class GazetteerNERTests(unittest.TestCase):
    def setUp(self):
        self.ner = GazetteerNER()

    def test_default_gazetteer_coverage(self):
        loc_entries = [e for e in DEFAULT_GAZETTEER if e.label == "LOC"]
        org_entries = [e for e in DEFAULT_GAZETTEER if e.label == "ORG"]
        per_entries = [e for e in DEFAULT_GAZETTEER if e.label == "PER"]
        self.assertGreaterEqual(len(loc_entries), 120)
        self.assertGreaterEqual(len(org_entries), 25)
        self.assertGreaterEqual(len(per_entries), 14)

    def test_loc_exact_and_inflected_across_varieties(self):
        samples = [
            ("vro", "Ma käve Võroh, Rõugõh ja Põlvah, sis lätsi Võrollõ ja Tamulal.", {
                "Võroh", "Rõugõh", "Põlvah", "Võrollõ", "Tamulal",
            }),
            ("vro", "Võrol, Võron, Võrost ja Võrohe om lühkü tii.", {
                "Võrol", "Võron", "Võrost", "Võrohe",
            }),
            ("tartu", "Tartost sõidimi Tartoh ja Tarton käünüq rahvagaq.", {
                "Tartost", "Tartoh", "Tarton",
            }),
            ("seto", "Setomaal, Verskah ja Obinitsah peeti pito, Setomaalt tuldi Setomaalõ.", {
                "Setomaal", "Verskah", "Obinitsah", "Setomaalt", "Setomaalõ",
            }),
            ("mulgi", "Mulgimaal, Karksi-Nuiast ja Abja-Paluojal om illos elo.", {
                "Mulgimaal", "Karksi-Nuiast", "Abja-Paluojal",
            }),
            ("vro", "Suur Munamägi om korgõ, a Suurõl Munamäel puhk tuul.", {
                "Suur Munamägi", "Suurõl Munamäel",
            }),
        ]
        for lang, text, expected in samples:
            with self.subTest(lang=lang, text=text):
                entities = self.ner.extract(text, lang)
                loc_texts = {e.text for e in entities if e.label == "LOC"}
                self.assertTrue(expected.issubset(loc_texts), f"Missing {expected - loc_texts} in {loc_texts}")
                for e in entities:
                    self.assertEqual(text[e.span.start:e.span.end], e.text)
                    self.assertEqual(e.span.extract(text), e.text)

    def test_glottal_and_y_orthography_normalization(self):
        text = "Vyroh ja S’aksamaal kõnõldi Võrogaq."
        entities = self.ner.extract(text, "vro")
        by_text = {e.text: e.label for e in entities}
        self.assertEqual(by_text.get("Vyroh"), "LOC")
        self.assertEqual(by_text.get("S’aksamaal"), "LOC")
        self.assertEqual(by_text.get("Võrogaq"), "LOC")

    def test_org_gazetteer_and_rule_patterns(self):
        text = (
            "Võro Instituut ja Rõugõ Rahvamaja tegeväq kuuntüüd. "
            "Võro Instituudih kõnõldi, et MTÜ Seto Käsitüü Kogo tulõ küllä."
        )
        entities = self.ner.extract(text, "vro")
        by_text = {e.text: e.label for e in entities}
        self.assertEqual(by_text.get("Võro Instituut"), "ORG")
        self.assertEqual(by_text.get("Rõugõ Rahvamaja"), "ORG")
        self.assertEqual(by_text.get("Võro Instituudih"), "ORG")
        self.assertEqual(by_text.get("MTÜ Seto Käsitüü Kogo"), "ORG")
        # Ensure longer ORG spans won over inner LOC tokens
        self.assertNotIn("Rõugõ", by_text)
        self.assertNotIn("Võro", by_text)

    def test_per_gazetteer_title_and_generic_rules(self):
        text = (
            "Seto Kuningriigih kõnõl ülembsootska Rein Järvelill. "
            "Kauksi Ülle ja dr. Hurt olliq kah jutus. "
            "Põlvah eläs Mari Tamm."
        )
        entities = self.ner.extract(text, "seto")
        by_text = {e.text: e.label for e in entities}
        self.assertEqual(by_text.get("Seto Kuningriigih"), "ORG")
        self.assertEqual(by_text.get("Rein Järvelill"), "PER")
        self.assertEqual(by_text.get("Kauksi Ülle"), "PER")
        self.assertEqual(by_text.get("Hurt"), "PER")
        self.assertEqual(by_text.get("Põlvah"), "LOC")
        self.assertEqual(by_text.get("Mari Tamm"), "PER")

    def test_no_false_positive_per_on_stopwords_or_loc_adjacent(self):
        text = "Tämbä Võrol käve rahvas. Eelä Tartoh oll' hää ilm."
        entities = self.ner.extract(text, "vro")
        self.assertEqual([(e.label, e.text) for e in entities], [("LOC", "Võrol"), ("LOC", "Tartoh")])

    def test_loc_suffix_rules_for_unlisted_places(self):
        text = "Kiviküläh ja Mõtsamäel kasussõq pedäjäq, a Kodomaa om kallis."
        entities = self.ner.extract(text, "vro")
        by_text = {e.text: e.label for e in entities}
        self.assertEqual(by_text.get("Kiviküläh"), "LOC")
        self.assertEqual(by_text.get("Mõtsamäel"), "LOC")
        self.assertNotIn("Kodomaa", by_text)

    def test_pipeline_end_to_end_integration(self):
        text = "Kauksi Ülle käve Võro Instituudih ja sõit' Tartost Setomaalõ."
        ner = GazetteerNER()
        ann = ner(text, "vro")
        self.assertIsInstance(ann, Annotation)

        pipe = Pipeline("vro", annotation=ner)
        doc = pipe(text)
        self.assertEqual(doc.lang, "vro")
        self.assertGreaterEqual(len(doc.entities), 4)
        for e in doc.entities:
            self.assertIsInstance(e, Entity)
            self.assertEqual(text[e.span.start:e.span.end], e.text)
            self.assertEqual(e.span.extract(text), e.text)

        labels_and_texts = [(e.label, e.text) for e in doc.entities]
        self.assertEqual(
            labels_and_texts,
            [
                ("PER", "Kauksi Ülle"),
                ("ORG", "Võro Instituudih"),
                ("LOC", "Tartost"),
                ("LOC", "Setomaalõ"),
            ],
        )

        redacted = redact(text, doc.entities)
        self.assertEqual(redacted, "[PER] käve [ORG] ja sõit' [LOC] [LOC].")
        self.assertIn("<mark", doc.to_html())

    def test_convenience_function(self):
        text = "Võrol ja Mulgimaal om uma kiil."
        ents = extract_named_entities(text, "vro")
        self.assertEqual([(e.label, e.text) for e in ents], [("LOC", "Võrol"), ("LOC", "Mulgimaal")])

    def test_custom_add_entry_and_from_jsonl(self):
        custom = GazetteerNER(include_defaults=False, enable_rules=False)
        custom.add_entry(GazetteerEntry("Tsirguliina", "LOC", ("Tsirgulinna",), "vro", "village"))
        ents = custom.extract("Tsirguliinah ja Võrol om rong.", "vro")
        self.assertEqual([(e.label, e.text) for e in ents], [("LOC", "Tsirguliinah")])

        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "knab_sample.jsonl"
            records = [
                {"canonical": "Sännä", "label": "LOC", "aliases": ["Sänna"], "lang": "vro", "category": "village"},
                {"name": "Sännä Kultuurimõis", "label": "ORG", "lang": "vro", "category": "institution"},
            ]
            jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

            loaded = GazetteerNER.from_jsonl(jsonl_path, include_defaults=False, enable_rules=False)
            text = "Sännäh om Sännä Kultuurimõis."
            ents2 = loaded.extract(text, "vro")
            self.assertEqual(
                [(e.label, e.text) for e in ents2],
                [("LOC", "Sännäh"), ("ORG", "Sännä Kultuurimõis")],
            )

    def test_surname_first_and_given_first_person_names(self):
        text = (
            "Kuslapuu Kaisa, Vabarna Anne, Hargla Indrek, Kauksi Ülle ja Kõivupuu Marju "
            "kõnõliq Kuslapuu Kaisaga. Kaisa Kuslapuu ja Marju Kõivupuu saadiq kirä Kaisa Kuslapuulõ."
        )
        ents = self.ner.extract(text, "vro")
        by_text = {e.text: e for e in ents}

        for sf_name in (
            "Kuslapuu Kaisa",
            "Vabarna Anne",
            "Hargla Indrek",
            "Kauksi Ülle",
            "Kõivupuu Marju",
            "Kuslapuu Kaisaga",
        ):
            self.assertIn(sf_name, by_text, f"Missing surname-first PER: {sf_name}")
            self.assertEqual(by_text[sf_name].label, "PER")
            self.assertEqual(by_text[sf_name].metadata.get("order"), "surname_first")

        for gf_name in ("Kaisa Kuslapuu", "Marju Kõivupuu", "Kaisa Kuslapuulõ"):
            self.assertIn(gf_name, by_text, f"Missing given-first PER: {gf_name}")
            self.assertEqual(by_text[gf_name].label, "PER")
            self.assertNotEqual(by_text[gf_name].metadata.get("order"), "surname_first")

    def test_common_word_name_ambiguity_guards(self):
        # Standalone common-word names must NEVER be tagged as PER
        for sentence in (
            "Mai om illos kuu.",
            "Lohe lindas üle mäe.",
            "Karu eläs mõtsah.",
            "Kivi om raskõ.",
            "Kuslapuu om illos puhm.",
        ):
            with self.subTest(sentence=sentence):
                ents = self.ner.extract(sentence, "vro")
                per_ents = [e for e in ents if e.label == "PER"]
                self.assertEqual(per_ents, [], f"Unexpected PER in {sentence!r}: {per_ents}")

        # Paired with a known given name or surname -> MUST be tagged as PER
        paired = self.ner.extract("Kuslapuu Kaisa käve Võroh. Mai Tamm, Tamm Mai ja Lohe Jaan tulliq kah.", "vro")
        by_text = {e.text: e for e in paired}
        self.assertEqual(by_text["Kuslapuu Kaisa"].label, "PER")
        self.assertEqual(by_text["Kuslapuu Kaisa"].metadata.get("order"), "surname_first")
        self.assertEqual(by_text["Võroh"].label, "LOC")
        self.assertEqual(by_text["Mai Tamm"].label, "PER")
        self.assertEqual(by_text["Tamm Mai"].label, "PER")
        self.assertEqual(by_text["Tamm Mai"].metadata.get("order"), "surname_first")
        self.assertEqual(by_text["Lohe Jaan"].label, "PER")
        self.assertEqual(by_text["Lohe Jaan"].metadata.get("order"), "surname_first")

        # Preceded by an explicit person title/role -> MUST be tagged as PER
        titled = self.ner.extract("pr Mai kõnõli, kiränik Lohe kirot' ja oppaja Karu kullõl'.", "vro")
        titled_per = [e.text for e in titled if e.label == "PER"]
        self.assertEqual(titled_per, ["Mai", "Lohe", "Karu"])

    def test_expanded_gazetteer_vrowiki_wikidata_and_multilingual_aliases(self):
        # Bundled gazetteer.jsonl.gz should expand total entries well past DEFAULT_GAZETTEER
        self.assertGreaterEqual(len(self.ner.entries), 2000)

        text = (
            "Himmaküläh, Joosuh ja Vana-Koiolah ommaq vanaküläq. "
            "Puiga Põhikuul, Võromaa Muusõum ja Kanepi vald tegeväq kuuntüüd. "
            "Pskov, Pechory, Izborsk, Moscow, Saint Petersburg, Estonia, Latvia ja Finland ommaq kaardil."
        )
        ents = self.ner.extract(text, "vro")
        by_text = {e.text: e.label for e in ents}

        for loc in (
            "Himmaküläh", "Joosuh", "Vana-Koiolah",
            "Pskov", "Pechory", "Izborsk", "Moscow", "Saint Petersburg",
            "Estonia", "Latvia", "Finland",
        ):
            self.assertEqual(by_text.get(loc), "LOC", f"Expected LOC for {loc!r}, got {by_text}")

        for org in ("Puiga Põhikuul", "Võromaa Muusõum", "Kanepi vald"):
            self.assertEqual(by_text.get(org), "ORG", f"Expected ORG for {org!r}, got {by_text}")


if __name__ == "__main__":
    unittest.main()
