import importlib.util
import unittest

from south_estonian_nltk import ResourceUnavailable, Translator, list_resources
from south_estonian_nltk.translation import (
    MODELS,
    _frame,
    _pack,
    _plain,
    _repeats,
    _unframe,
)


def words(text):
    return len(text.split())


class TestTranslator(unittest.TestCase):
    def test_registered(self):
        for model, resource in MODELS.items():
            spec = list_resources()[resource]
            self.assertEqual((spec.default_repo, spec.tier), (f"south-estonian-nlp/{model}", "model"))
        with self.assertRaises(ValueError):
            Translator.from_hub("keskmine-vanker")

    def test_wrong_input_and_missing_model(self):
        translator = Translator("nowhere")
        for source, target in (("et", "et"), ("fi", "vro"), ("et", "xx")):
            with self.assertRaises(ValueError):
                translator.translate("Tere", source=source, target=target)
        with self.assertRaises(ResourceUnavailable):
            translator.translate("Tere", source="et", target="vro")
        with self.assertRaises(ValueError):
            Translator("nowhere", max_tokens=2000)

    def test_pack_keeps_every_word(self):
        text = "Üts kats kolm. Neli viis. " + " ".join(f"s{i}" for i in range(25)) + ". Lõpp."
        pieces = _pack(text, 8, words)
        self.assertEqual(" ".join(pieces), text)
        self.assertTrue(all(words(piece) <= 8 for piece in pieces))
        self.assertEqual(pieces[0], "Üts kats kolm. Neli viis.")

    def test_pack_one_endless_word(self):
        self.assertEqual("".join(_pack("a" * 30, 16, len)), "a" * 30)

    def test_repeats(self):
        self.assertTrue(_repeats("laulu, " * 40, "Nad laulsid."))
        self.assertFalse(_repeats("Mi lätsi kuuli ja tulli kodo.", "Läksime kooli ja tulime koju."))
        self.assertFalse(_repeats("ha" * 20, "ha" * 20))

    def test_frame(self):
        for text, framed in (("tulin koju ja magasin", "Tulin koju ja magasin."), ("Tulin koju täna", "Tulin koju täna."),
                             ("tulin koju täna!", "Tulin koju täna!"), ("Tulin koju täna.", "Tulin koju täna."),
                             ("ilus koer", "ilus koer")):
            self.assertEqual(_frame(text)[0], framed)
            self.assertEqual(_unframe(*_frame(text)), text)
        self.assertEqual(_unframe("ERR tulõ.", True, True), "ERR tulõ")
        self.assertEqual(_unframe("", True, True), "")

    def test_transcription_marks(self):
        self.assertEqual(_plain("tul'l'i `ruttu kodo = ja (.) lät's'i `laud+`päält ol'l'", "tulin koju"),
                         "tull'i ruttu kodo ja läts'i laudpäält oll'")
        self.assertEqual(_plain("a = b, 2+2 ja `kuud`", "a = b, 2+2 ja `kood`"), "a = b, 2+2 ja `kuud`")
        self.assertEqual(_plain("oll' tel'man 2+2", "oli 2+2"), "oll' tel'man 2+2")


class Fake(Translator):
    """Upper-cases each piece, and gets stuck on pieces of more than one sentence that say 'loop'."""

    def __init__(self):
        super().__init__("nowhere")
        self.seen = []

    def _ids(self, text):
        return text.split()

    def _generate(self, pieces, source, target):
        self.seen += pieces
        return [("", True) if "loop" in piece and piece.count(".") > 1 else (piece.upper(), False) for piece in pieces]


class TestFlow(unittest.TestCase):
    def test_lines_quotes_and_retry(self):
        fake = Fake()
        text = "Üks „kaks”.\n\nSiin on loop. Teine lause. Kolmas lause.\n"
        self.assertEqual(fake.translate(text, "et", "vro"),
                         'ÜKS "KAKS".\n\nSIIN ON LOOP. TEINE LAUSE. KOLMAS LAUSE.')
        self.assertIn("Siin on loop.", fake.seen)
        self.assertEqual(fake.translate("  \n ", "et", "vro"), "")

    def test_unpunctuated_text(self):
        fake = Fake()
        self.assertEqual(fake.translate("tulin täna koju", "et", "seto"), "TULIN TÄNA KOJU")
        fake.translate("tulli täämbä kodo", "seto", "et")
        self.assertEqual(fake.seen, ["Tulin täna koju.", "tulli täämbä kodo"])


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "transformers", "tokenizers")), "needs the [mt] extra")
class TestSmallNetwork(unittest.TestCase):
    def test_batches_do_not_change_the_result(self):
        """A tiny random network: padding must not matter, and the output stops at the limit."""
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import M2M100Config, M2M100ForConditionalGeneration

        from south_estonian_nltk.translation import _CODES
        vocab = ["<s>", "<pad>", "</s>", "<unk>", *_CODES.values(), "kuul", "om", "kass", "."]
        tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        torch.manual_seed(1)
        model = M2M100ForConditionalGeneration(M2M100Config(
            vocab_size=len(vocab), d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
            decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16, max_position_embeddings=64)).eval()
        translator = Translator("nowhere")
        translator._net = torch, tokenizer, model, {k: vocab.index(v) for k, v in _CODES.items()}
        pieces = ["kuul om", "kass om kuul . kass", "om"]
        together = translator._generate(pieces, "vro", "et")
        translator.batch_size = 1
        for (first, _), (second, _) in zip(together, translator._generate(pieces, "vro", "et")):
            short, long = sorted((first, second), key=len)  # alone, a piece has a lower output limit
            self.assertTrue(short and long.startswith(short))


if __name__ == "__main__":
    unittest.main()
