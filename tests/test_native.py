"""The C searches must give the same answers as the Python ones, in the same order."""
import copy
import os
import pickle
import random
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from test_hfst import transducer

from south_estonian_nltk import _hfst
from south_estonian_nltk._hfst import Transducer, ZhfstSpeller

FLAGS = ["@P.A.x@", "@P.B.y@", "@N.A.x@", "@C.A@", "@R.A.x@", "@R.B@", "@D.A.x@", "@D.B@", "@U.A.x@", "@U.A.y@",
         "@U.B.x@", "@P.A@", "@N.B@", "@U.B@"]


def random_model(rng, letters):
    """A small transducer in which every arc leads to a later state, so that none loops without reading."""
    symbols = ["@_EPSILON_SYMBOL_@", *letters, *rng.sample(FLAGS, rng.randint(0, 6)),
               *["@_IDENTITY_SYMBOL_@", "@_UNKNOWN_SYMBOL_@"][:rng.randint(0, 2)]]
    states, arcs = rng.randint(3, 8), []
    for _ in range(states * 5):
        start, symbol = rng.randrange(states - 1), rng.randrange(len(symbols))
        reads = symbol and not symbols[symbol].startswith("@")
        target = rng.randrange(1, states) if reads else rng.randrange(start + 1, states)
        arcs.append((start, symbol, rng.choice([symbol, 0, rng.randrange(len(symbols))]), target,
                     rng.choice([0.0, 0.5, 1.25, rng.random()])))
    return transducer(symbols, arcs, {state: rng.random() for state in range(1, states) if rng.random() < 0.6})


def write_speller(path, lexicon, errors):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("acceptor.default.hfst", lexicon)
        archive.writestr("errmodel.default.hfst", errors)


@unittest.skipIf(os.environ.get("SE_EXPECT_NATIVE") != "1", "only where the C module must be there")
class NativeIsBuiltTests(unittest.TestCase):
    def test_module_is_built(self):
        self.assertIsNotNone(_hfst._fst)


@unittest.skipIf(_hfst._fst is None, "the C module is not built here")
class NativeTests(unittest.TestCase):
    def both(self, make):
        with patch.object(_hfst, "_fst", None):
            python = make()
        return python, make()

    def test_same_answers_as_python(self):
        rng = random.Random(7)
        answers = 0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.zhfst"
            for number in range(250):
                letters = ["a", "b", "õ", "ab"][:rng.randint(2, 4)]
                lexicon, errors = random_model(rng, letters), random_model(rng, letters)
                python, native = self.both(lambda data=lexicon: Transducer(data))
                self.assertIsNone(python.native)
                self.assertIsNotNone(native.native)
                write_speller(path, lexicon, errors)
                python_speller, native_speller = self.both(lambda: ZhfstSpeller(path))
                for word in ["", *("".join(rng.choices("abõz", k=rng.randint(1, 4))) for _ in range(5))]:
                    with self.subTest(number=number, word=word):
                        found = list(python.lookup(word).items())
                        self.assertEqual(found, list(native.lookup(word).items()))
                        self.assertEqual(python_speller.is_correct(word), native_speller.is_correct(word))
                        near = python_speller.suggest(word, 4, max_steps=2000)
                        self.assertEqual(near, native_speller.suggest(word, 4, max_steps=2000))
                        answers += bool(found) + bool(near)
        self.assertGreater(answers, 200)

    def test_damaged_files_are_refused_not_read_past_the_end(self):
        data = transducer(["", "a"], [(0, 1, 1, 1, 0.0), (1, 1, 1, 2, 0.0)], {2: 0.0})
        self.assertEqual(Transducer(data).lookup("aa"), {"aa": 0.0})
        for size in range(len(data) - 60, len(data)):
            try:
                Transducer(data[:size]).lookup("aa")
            except ValueError:
                pass
        with self.assertRaises(ValueError):
            Transducer(data[:-24]).lookup("aa")

    def test_copies_and_pickles(self):
        data = transducer(["", "a"], [(0, 1, 1, 1, 0.0)], {1: 0.5})
        model = Transducer(data)
        for other in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model)):
            self.assertEqual(other.lookup("a"), {"a": 0.5})
            self.assertIsNotNone(other.native)

    def test_threads(self):
        model = Transducer(random_model(random.Random(3), ["a", "b"]))
        words = ["".join(random.Random(i).choices("ab", k=4)) for i in range(400)]
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(model.lookup, words)), [model.lookup(word) for word in words])


if __name__ == "__main__":
    unittest.main()
