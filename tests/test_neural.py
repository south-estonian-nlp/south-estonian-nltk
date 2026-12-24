import tempfile
import unittest

from south_estonian_nltk import (
    Document,
    NeuralTagger,
    Pipeline,
    ResourceUnavailable,
    correct_spelling,
    pos_tag,
    word_sense,
)
from south_estonian_nltk.text import span_tokenize

WORDS = {  # lemma, upos, features, head, relation, name
    "Mari": ("Mari", "PROPN", "Case=Nom|Number=Sing", 2, "nsubj", "B-PER"),
    "Kask": ("Kask", "PROPN", "_", 1, "flat", "I-PER"),
    "läts": ("minemä", "VERB", "Tense=Past", 0, "root", "O"),
    "Tarto": ("Tarto", "PROPN", "_", 2, "obl", "B-LOC"),
}


class Network:
    """Stands in for the PyTorch model."""

    def __init__(self):
        self.calls = []

    def tag(self, sentences, lang):
        self.calls.append(lang)
        keys = ("lemma", "upos", "feats", "head", "deprel", "name")
        return [[{"form": w, "confidence": 0.9, **dict(zip(keys, WORDS.get(w, (w, "PUNCT", "_", 2, "punct", "O"))))}
                 for w in words] for words in sentences]

    def misspelt(self, text):
        return [(t.start, t.end, 0.9 if t.text in ("leibbä", "läts", ".") else 0.1) for t in span_tokenize(text)]

    def rank_spellings(self, text, start, end, options):
        return [{"leibä": 0.8, "läts": 0.9}.get(option, 0.1) for option in options]

    def sense_scores(self, text, start, end, lemma, definitions):
        return [float("mets" in d) for d in definitions]


class Result:
    def __init__(self, correct):
        self.correct = correct


class FakeSpeller:
    def langs(self):
        return ("vro",)

    def suggest(self, word, lang, *, max_suggestions):
        return ("laiba", "leibä")

    def check_many(self, words, lang, *, max_suggestions):
        return {word: Result(word in ("lei", "bbä")) for word in words}


class Sense:
    def __init__(self, name, pos, definition):
        self.name, self.pos, self.definitions = name, pos, {"et": definition} if definition else {}


class NeuralTests(unittest.TestCase):
    text = "Mari läts Tarto."

    def setUp(self):
        self.tagger = NeuralTagger("unused")
        self.tagger._net = Network()

    def test_tags_like_an_nltk_tagger(self):
        expected = [("Mari", "PROPN"), ("läts", "VERB"), ("Tarto", "PROPN")]
        self.assertEqual(pos_tag(["Mari", "läts", "Tarto"], tagger=self.tagger), expected)
        self.assertEqual(pos_tag(self.text, tagger=self.tagger), [*expected, (".", "PUNCT")])
        self.assertEqual(self.tagger.lemmatize(self.text)[1], ("läts", "minemä"))
        self.assertEqual(self.tagger.tag([]), [])
        self.assertEqual(self.tagger.tag(""), [])

    def test_adds_layers_to_a_document(self):
        doc = self.tagger.tag(Document.from_text(self.text))
        self.assertEqual(doc["ner"].text, ["Mari", "Tarto"])
        self.assertEqual(doc["pos"][1].upos, "VERB")
        self.assertEqual(doc.lemmas, ("Mari", "minemä", "Tarto", "."))
        first = doc["syntax"][0]
        self.assertEqual((first.text, first.upostag, first.head, first.deprel), ("Mari", "PROPN", 2, "nsubj"))
        self.assertEqual(first.feats, {"Case": "Nom", "Number": "Sing"})
        self.assertEqual(first.parent_span.extract(self.text), "läts")
        self.assertIsNone(doc["syntax"][1].parent_span)
        self.assertIn("\tminemä\tVERB\t", doc.to_conllu())

    def test_layers_can_be_chosen(self):
        doc = Document.from_text(self.text).tag_layer("syntax", tagger=self.tagger)
        self.assertEqual(doc["syntax"].text, ["Mari", "läts", "Tarto", "."])
        with self.assertRaises(KeyError):
            doc["pos"]

    def test_pipeline_runs_the_network_once_per_text(self):
        pipe = Pipeline("seto", pos=self.tagger, ner=self.tagger, annotation=self.tagger)
        doc = pipe(self.text)
        self.assertEqual(doc["ner"].text, ["Mari", "Tarto"])
        self.assertEqual(self.tagger._net.calls, ["seto"])
        self.assertIsNone(pipe("")["syntax"] if pipe("").syntax else None)

    def test_language_is_passed_on_only_when_the_model_knows_it(self):
        self.tagger.tag("Mari", "võro")
        self.tagger.tag("Mari", "tartu")
        self.assertEqual(self.tagger._net.calls, ["vro", None])

    def test_names_can_have_several_words(self):
        names = self.tagger.extract("Mari Kask läts Tarto.")
        self.assertEqual([(n.label, n.text) for n in names], [("PER", "Mari Kask"), ("LOC", "Tarto")])

    def test_word_sense_picks_from_the_given_synsets(self):
        senses = [Sense("a", "n", "vaim"), Sense("b", "n", "mets"), Sense("c", "v", "mets"), Sense("d", "n", None)]
        self.assertEqual(word_sense(self.text, "tarto", synsets=senses[:3], pos="n", tagger=self.tagger).name, "b")
        self.assertEqual(word_sense(["Mari", "läts"], "läts", synsets=senses[3:], tagger=self.tagger).name, "d")
        self.assertIsNone(word_sense(self.text, "Tarto", synsets=[], tagger=self.tagger))
        with self.assertRaises(ValueError):
            word_sense(self.text, "kala", synsets=senses, tagger=self.tagger)

    def test_spelling_corrections_are_ranked_in_place(self):
        text = "Mari läts.  Osti leibbä."
        fixes = correct_spelling(text, speller=FakeSpeller(), tagger=self.tagger)
        self.assertEqual([fix.text for fix in fixes], ["leibbä"])  # "läts" fits best as it is
        self.assertEqual(fixes[0].span.extract(text), "leibbä")
        self.assertEqual(fixes[0].suggestions, ("leibä", "laiba", "lei bbä"))
        self.assertEqual(correct_spelling(text, min_confidence=0.95, speller=FakeSpeller(), tagger=self.tagger), [])

    def test_missing_model_is_explained(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ResourceUnavailable):
            NeuralTagger(folder).tag("Mari")


if __name__ == "__main__":
    unittest.main()
