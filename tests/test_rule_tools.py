import unittest
from datetime import date
from pathlib import Path

from south_estonian_nltk import (
    Giella,
    Pipeline,
    extract_addresses,
    extract_collocations,
    extract_dates_and_times,
    extract_numbers,
    extract_phrases,
    extract_verb_chains,
    hyphenate,
    segment_clauses,
    syllabify,
)
from south_estonian_nltk.collocations import extract_frequencies, iter_sqlite_corpus
from south_estonian_nltk.extractors import extract_rule_entities
from south_estonian_nltk.viz import render_document_html


class SyllabificationAndCG3Tests(unittest.TestCase):
    def test_hyphenator_all_three_varieties(self):
        try:
            g = Giella.from_env()
        except Exception:  # noqa: BLE001 - any setup failure skips
            self.skipTest("Set SE_GIELLA_ROOT to run GiellaLT integration tests")

        for lang in ("vro", "seto", "mulgi"):
            with self.subTest(lang=lang):
                self.assertTrue(g._model("hyphenate", lang))
                self.assertEqual(syllabify("kala", lang, giella=g), ["ka", "la"])
                self.assertEqual(syllabify("järveh", lang, giella=g), ["jär", "veh"])
                self.assertEqual(syllabify("tulnu’", lang, giella=g), ["tul", "nu’"])
                self.assertEqual(syllabify("kõnõlõma", lang, giella=g), ["kõ", "nõ", "lõ", "ma"])
                self.assertEqual(syllabify("latsõga", lang, giella=g), ["lat", "sõ", "ga"])
                self.assertEqual(syllabify("pall'o", lang, giella=g), ["pal", "l'o"])
                self.assertEqual(syllabify("Vana-Võromaa", lang, giella=g), ["Va", "na", "Võ", "ro", "maa"])
                self.assertEqual(hyphenate("mulgimaa", lang, giella=g), "mul-gi-maa")
                self.assertEqual(syllabify("армия", lang, giella=g), ["армия"])
                self.assertEqual(syllabify("", lang, giella=g), [])
        # Varieties without their own hyphenator use the Võro one.
        self.assertEqual(syllabify("pǟlè", "lutsi", giella=g), ["pǟ", "lè"])

    def test_giella_cg3_all_three_varieties(self):
        try:
            g = Giella.from_env()
        except Exception:  # noqa: BLE001 - any setup failure skips
            self.skipTest("Set SE_GIELLA_ROOT to run GiellaLT integration tests")

        samples = {
            "vro": "Kala ujos järven.",
            "seto": "Kala ujos järveh.",
            "mulgi": "Kala ujus järven.",
        }
        for lang, sent in samples.items():
            if "cg3" not in g.capabilities(lang):
                self.skipTest(f"CG3 not available for {lang}")
            tokens = g.disambiguate(sent, lang)
            self.assertGreaterEqual(len(tokens), 3)
            self.assertEqual(tokens[0].form, "Kala")
            # Ensure no self-loop dependencies survive
            for tok in tokens:
                for r in tok.readings:
                    if r.dep_id is not None and r.dep_head is not None:
                        self.assertNotEqual(r.dep_id, r.dep_head)


class CollocationAndFrequencyTests(unittest.TestCase):
    def test_collocations_and_frequencies_track_doc_and_source_counts(self):
        records = [
            {"text": "Vana imä käve mõtsah seenil.", "doc_id": "d1", "source_slug": "s1"},
            {"text": "Vana imä tegi kuuma suppi.", "doc_id": "d2", "source_slug": "s2"},
            {"text": "Vana imä tegi hääd leibä.", "doc_id": "d2", "source_slug": "s2"},
            {"text": "Mulgimaa rahvas pidi pito.", "doc_id": "d3", "source_slug": "s3"},
        ]
        freqs = extract_frequencies(records, min_count=2)
        by_item = {f.item: f for f in freqs}
        self.assertIn("vana", by_item)
        self.assertEqual(by_item["vana"].count, 3)
        self.assertEqual(by_item["vana"].doc_count, 2)
        self.assertEqual(by_item["vana"].source_count, 2)

        colls = extract_collocations(records, min_count=2, min_docs=2)
        self.assertTrue(any(c.items == ("vana", "imä") and c.doc_count == 2 and c.source_count == 2 for c in colls))
        # Pair occurring twice in only one doc ("imä tegi") must be filtered when min_docs=2
        self.assertFalse(any(c.items == ("imä", "tegi") for c in colls))

    def test_public_sqlite_stream_mulgi_if_present(self):
        import os
        env_db = os.environ.get("SE_SOUTH_ESTONIAN_DB")
        if not env_db or not Path(env_db).is_file():
            self.skipTest("Set SE_SOUTH_ESTONIAN_DB to run SQLite streaming integration test")
        db = Path(env_db)
        rows = list(iter_sqlite_corpus(db, "mulgi", limit=200))
        self.assertGreater(len(rows), 50)
        colls = extract_collocations(rows, min_count=2, min_docs=2, limit=10)
        self.assertIsInstance(colls, tuple)


class ExtractorTests(unittest.TestCase):
    def test_dates_times_relative_and_numbers_three_varieties(self):
        ref = date(2025, 7, 15)
        vro_text = "Tämbä kell 14.30 ja 12. hainakuul 2025 oll' riidi, kokko 12,5 km ja üts puu."
        temps = extract_dates_and_times(vro_text, "vro", reference_date=ref)
        kinds = {t.kind for t in temps}
        self.assertTrue({"RELATIVE_DATE", "TIME", "DATE", "WEEKDAY"}.issubset(kinds))
        by_text = {t.text.casefold(): t.normalized for t in temps}
        self.assertEqual(by_text["tämbä"], "2025-07-15")
        self.assertEqual(by_text["kell 14.30"], "14:30")
        self.assertEqual(by_text["12. hainakuul 2025"], "2025-07-12")

        nums = extract_numbers(vro_text, "vro")
        self.assertTrue(any(n.kind == "QUANTITY" and n.value == 12.5 and n.unit == "km" for n in nums))
        self.assertTrue(any(n.kind == "NUMBER_WORD" and n.value == 1 for n in nums))

        seto_text = "Eeläq 3. märtekuul kell 8.00."
        seto_temps = extract_dates_and_times(seto_text, "seto", reference_date=ref)
        self.assertTrue(any(t.normalized == "2025-07-14" for t in seto_temps))
        self.assertTrue(any(t.normalized == "XXXX-11-03" for t in seto_temps))

        mulgi_text = "Hummen 1998. aastal kell 18:15, kaits eurot."
        mulgi_temps = extract_dates_and_times(mulgi_text, "mulgi", reference_date=ref)
        self.assertTrue(any(t.normalized == "2025-07-16" for t in mulgi_temps))
        self.assertTrue(any(t.normalized == "1998" for t in mulgi_temps))

    def test_addresses_and_places(self):
        text = "Kontor om Jüri tn 12, 65609 Võro, Obinitsa külä ja Karksi-Nuia lähkül."
        addrs = extract_addresses(text, "vro", include_places=True)
        kinds = {a.kind for a in addrs}
        self.assertTrue({"STREET_ADDRESS", "POSTAL_ADDRESS", "ADMIN_UNIT", "PLACE"}.issubset(kinds))

        entities = extract_rule_entities(text, "vro")
        self.assertTrue(any(e.label == "ADDRESS" for e in entities))
        self.assertTrue(any(e.label == "LOC" for e in entities))


class ClausesPhrasesAndVizTests(unittest.TestCase):
    def test_clauses_verb_chains_and_phrases(self):
        vro = "Ma olõ-i täämbä liinah käünü, ku vihma nakas sadama."
        clauses = segment_clauses(vro, "vro")
        self.assertEqual(len(clauses), 2)
        self.assertEqual(clauses[0].clause_type, "main")
        self.assertEqual(clauses[1].clause_type, "subordinate")
        self.assertEqual(clauses[1].conjunction, "ku")

        chains = extract_verb_chains(vro, "vro")
        self.assertTrue(any(c.polarity == "negative" and "olõ-i" in c.text for c in chains))
        self.assertTrue(any(c.polarity == "affirmative" and "nakas sadama" in c.text for c in chains))

        mulgi = "Väega illos maja om mäe pääl, aga mi ei saa tulla."
        phrases = extract_phrases(mulgi, "mulgi")
        self.assertTrue(any(p.kind == "PP" and "pääl" in p.text for p in phrases))
        mulgi_chains = extract_verb_chains(mulgi, "mulgi")
        self.assertTrue(any(c.polarity == "negative" and "ei saa tulla" in c.text for c in mulgi_chains))

    def test_html_visualization(self):
        text = "Tämbä kell 14.30 Võro liinah."
        doc = Pipeline("vro")(text)
        html_out = render_document_html(
            doc,
            temporals=extract_dates_and_times(text, "vro"),
            addresses=extract_addresses(text, "vro"),
        )
        self.assertIn("<mark", html_out)
        self.assertIn("TIME", html_out)
        self.assertIn("Võro", html_out)
        self.assertIn("<div", doc.to_html())


if __name__ == "__main__":
    unittest.main()
