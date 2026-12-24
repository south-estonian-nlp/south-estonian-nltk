import json
import tempfile
import unittest
from pathlib import Path

from south_estonian_nltk import LanguageClassifier, ResourceUnavailable

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy is not installed")
class LanguageClassifierTests(unittest.TestCase):
    """A tiny model that answers `vro` for words with õ and `et` for others."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        buckets, dim, hidden = 1 << 16, 1, 1
        config = {"labels": ["et", "vro"], "buckets": buckets, "dim": dim, "hidden": hidden, "scale": 1.0, "temperature": 1.0}
        (self.folder / "config.json").write_text(json.dumps(config))
        pieces = np.zeros((buckets, dim), np.int8)
        for before in " abcdefghijklmnopqrstuvwxyzõäöü":
            pieces[(31 * ord(before) + ord("õ")) % buckets] = 100
        blocks = [[1.0], [0.0], [0.0] * 5, [0.0], [0.0] * 5, [0.0], [-1.0, 1.0], [2.0, -2.0], [-1.0, 1.0], [2.0, -2.0]]
        (self.folder / "model.bin").write_bytes(pieces.tobytes() + b"".join(np.array(b, "<f4").tobytes() for b in blocks))
        self.model = LanguageClassifier(self.folder)

    def test_ranks_languages_and_marks_spans(self) -> None:
        self.assertEqual(self.model.classify("võõõ õõõ")[0].lang, "vro")
        self.assertAlmostEqual(sum(s.confidence for s in self.model.classify("maja")), 1.0, places=5)
        text = "õõ õõ, maja maja."
        self.assertEqual([(s.lang, s.span.extract(text)) for s in self.model.spans(text, change_cost=0.1)],
                         [("vro", "õõ õõ"), ("et", "maja maja")])
        self.assertEqual(len(self.model.spans(text, change_cost=1000)), 1)

    def test_empty_text_and_bad_input(self) -> None:
        self.assertEqual(self.model.classify("  12 !"), ())
        self.assertEqual(self.model.spans(""), ())
        self.assertEqual(self.model.classify_many(["maja", ""])[1], ())
        with self.assertRaises(ValueError):
            self.model.classify("maja", top_k=0)
        with self.assertRaises(ResourceUnavailable):
            LanguageClassifier(self.folder / "missing")


if __name__ == "__main__":
    unittest.main()
