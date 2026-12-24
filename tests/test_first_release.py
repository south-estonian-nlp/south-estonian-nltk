"""NLTK/EstNLTK habits, redaction, extractors and the download token."""
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import south_estonian_nltk as se
from south_estonian_nltk.hub import _open

TEXT = ("Jaan Kask elli Tartoh, Riia 23, ja telefon om +372 5123 4567. "
        "Hind oll' 25 eurot. Saada kiri jaan@example.ee.")


class NltkHabits(unittest.TestCase):
    def test_pos_tag_returns_pairs_with_proper_nouns(self):
        tags = dict(se.pos_tag("Mari ja Jüri lätsiq Tarto."))
        self.assertEqual((tags["Mari"], tags["ja"], tags["Tarto"]), ("PROPN", "CCONJ", "PROPN"))
        self.assertEqual([w for w, _ in se.pos_tag(["Mi", "kõnõlõ"])], ["Mi", "kõnõlõ"])

    def test_bad_input_is_rejected(self):
        with self.assertRaises(ValueError):
            se.pos_tag("x", "xx")
        with self.assertRaises(TypeError):
            se.word_tokenize(None)

    def test_freqdist(self):
        fd = se.FreqDist("aab")
        self.assertEqual((fd.max(), fd.N(), fd["a"]), ("a", 3, 2))


class EstnltkHabits(unittest.TestCase):
    def test_tag_layer_changes_the_document(self):
        doc = se.Document.from_text("Võro Instituut om Võro liinah.")
        self.assertIs(doc.tag_layer("ner", "pos"), doc)
        self.assertEqual(doc["ner"].text, ["Võro Instituut", "Võro"])
        self.assertEqual(doc["words"].text[-1], ".")
        self.assertEqual(doc["words"][0].start, 0)
        self.assertEqual(len(doc["sentences"]), 1)
        with self.assertRaises(KeyError):
            doc["sentiment"]


class Extraction(unittest.TestCase):
    def test_redact_covers_contacts_and_addresses(self):
        out = se.redact(TEXT)
        for secret in ("Jaan Kask", "Riia 23", "5123 4567", "jaan@example.ee"):
            self.assertNotIn(secret, out)
        self.assertIn("25 eurot", out)

    def test_redact_phone_and_iban_forms(self):
        for text, expected in {
            "Helistä 53123456.": "Helistä [PHONE].",
            "vai 5312345, 53 12 34 56": "vai [PHONE], [PHONE]",
            "003725123456 / +37251234567": "[PHONE] / [PHONE]",
            "tel: 7831234": "tel: [PHONE]",
            "Konto EE382200221020145685.": "Konto [IBAN].",
            "EE38 2200 2210 2014 5685 5000 eurot": "[IBAN] 5000 eurot",
            "DE89 3704 0044 0532 0130 00 ja": "[IBAN] ja",
            "55000000 eurot, 1905 inemist, AB12 KODO MAJA PUU": "55000000 eurot, 1905 inemist, AB12 KODO MAJA PUU",
        }.items():
            with self.subTest(text):
                self.assertEqual(se.redact(text, []), expected)

    def test_numbers_skip_phone_digits(self):
        self.assertEqual([n.text for n in se.extract_numbers(TEXT)], ["25 eurot"])

    def test_number_values(self):
        for text, expected in {
            "1 000 eurot": [1000], "12 500,50 eurot": [12500.5], "2020 500 eurot": [500],
            "2 kilo leibä": [2], "50% vai 5 €.": [50, 5], "12,5 km": [12.5],
            "katskümmend viis": [25], "viistõist": [15], "sada kolmkümmend kats": [132],
            "kats tuhat viissada": [2500], "kats sada": [200], "tuhat ütesäsada": [1900],
            "kolm neli": [3, 4], "viis, kuus": [5, 6], "kümme viis": [10, 5], "null": [0],
        }.items():
            with self.subTest(text):
                self.assertEqual([n.value for n in se.extract_numbers(text)], expected)

    def test_addresses_are_addresses(self):
        self.assertEqual([a.text for a in se.extract_addresses(TEXT)], ["Riia 23"])

    def test_negated_want_keeps_the_verb(self):
        chain = se.extract_verb_chains("Ma ei taha minna.")[0]
        self.assertEqual(chain.lemmas, ("ei", "taha", "minna"))


class Translation(unittest.TestCase):
    def test_unsupported_direction_and_missing_model(self):
        translator = se.SmugriTranslator("/nonexistent")
        with self.assertRaises(ValueError):
            translator.translate("Tere", source="et", target="seto")
        with self.assertRaises(se.ResourceUnavailable):
            translator.translate("Tere", source="et", target="vro")


class Token(unittest.TestCase):
    def test_token_is_not_sent_to_another_host(self):
        seen = {}

        class Target(BaseHTTPRequestHandler):
            def do_GET(self):
                seen["auth"] = self.headers.get("Authorization")
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        class Origin(Target):
            def do_GET(self):
                if not self.headers.get("Authorization"):
                    seen["anonymous_first"] = True
                    self.send_response(401)
                else:
                    self.send_response(302)
                    self.send_header("Location", f"http://localhost:{target.server_port}/f")
                self.end_headers()

        target, origin = HTTPServer(("127.0.0.1", 0), Target), HTTPServer(("127.0.0.1", 0), Origin)
        for server in (target, origin):
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
        with _open(f"http://127.0.0.1:{origin.server_port}/r", token="FAKE", timeout=5):
            pass
        self.assertEqual(seen, {"anonymous_first": True, "auth": None})


if __name__ == "__main__":
    unittest.main()
