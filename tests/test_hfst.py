import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

from south_estonian_nltk import Giella, ResourceUnavailable, Speller
from south_estonian_nltk._hfst import Transducer, ZhfstSpeller

NONE = 0xFFFF
TARGETS = 1 << 31


def transducer(symbols, arcs, finals):
    """Pack states 0..n into HFST's weighted optimized-lookup format. State 0 has no way in."""
    states = 1 + max([0, *(a[3] for a in arcs)])
    rows, at = [], {}
    for state in range(states):
        at[state] = len(rows)
        rows.append((NONE, NONE, 1, finals[state]) if state in finals else (NONE, NONE, 0xFFFFFFFF, 0.0))
        rows += sorted((a[1:] for a in arcs if a[0] == state), key=lambda a: a[0])
    rows.append((NONE, NONE, 0xFFFFFFFF, 0.0))
    table = [row if row[0] == NONE else (row[0], row[1], TARGETS + at[row[2]], row[3]) for row in rows]
    index = [(NONE, 0xFFFFFFFF)]
    if 0 in finals:
        index[0] = NONE, struct.unpack("<I", struct.pack("<f", finals[0]))[0]
    for symbol in range(len(symbols)):
        first = next((i for i in range(1, at.get(1, len(rows))) if rows[i][0] == symbol), None)
        index.append((NONE, 0xFFFFFFFF) if first is None else (symbol, TARGETS + first))
    header = struct.pack("<HHIIII9I", len(symbols), len(symbols), len(index), len(table), states, len(arcs), 1, *[0] * 8)
    return (b"HFST\0" + struct.pack("<H", 0) + b"\0" + header + b"".join(s.encode() + b"\0" for s in symbols)
            + b"".join(struct.pack("<HI", *row) for row in index) + b"".join(struct.pack("<HHIf", *row) for row in table))


class ZhfstTests(unittest.TestCase):
    """The lexicon has "kala" and "kalu"; the error model changes u to a, or keeps letters."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        lexicon = transducer(["@_EPSILON_SYMBOL_@", "a", "k", "l", "u"],
                             [(0, 2, 2, 1, 0.0), (1, 1, 1, 2, 0.0), (2, 3, 3, 3, 0.0), (3, 1, 1, 4, 0.5), (3, 4, 4, 4, 0.0)],
                             {4: 0.0})
        letters = [(0, i, i, 1, 0.0) for i in range(1, 5)] + [(1, i, i, 1, 0.0) for i in range(1, 5)]
        errors = transducer(["@_EPSILON_SYMBOL_@", "k", "a", "l", "u", "o"],
                            [*letters, (1, 5, 2, 1, 2.0), (1, 5, 4, 1, 1.0)], {1: 0.0})
        path = self.root / "lang-vro/tools/spellcheckers/vro.zhfst"
        path.parent.mkdir(parents=True)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("acceptor.default.hfst", lexicon)
            archive.writestr("errmodel.default.hfst", errors)
        self.path = path

    def test_checks_words(self):
        speller = ZhfstSpeller(self.path)
        for word, correct in (("kala", True), ("kalu", True), ("kal", False), ("kalo", False), ("kalaa", False), ("öö", False)):
            self.assertEqual(speller.is_correct(word), correct, word)

    def test_suggests_the_cheapest_first(self):
        speller = ZhfstSpeller(self.path)
        self.assertEqual(speller.suggest("kalo"), [("kalu", 1.0), ("kala", 2.5)])
        self.assertEqual(speller.suggest("kalo", 1), [("kalu", 1.0)])
        self.assertEqual(speller.suggest("xyz"), [])

    def test_speller_needs_no_program(self):
        speller = Speller(self.root)
        self.assertEqual(speller.langs(), ("vro",))
        self.assertEqual(speller.suggest("kalo"), ("kalu", "kala"))
        self.assertTrue(speller.is_correct(" kala "))
        self.assertTrue(speller.check("").correct)
        with self.assertRaises(ResourceUnavailable):
            speller.check("kala", "seto")

    def test_giella_needs_no_program(self):
        """"kala" is a noun, or a verb at a higher weight. "@P.X.A@" and "@R.X.B@" never go together."""
        symbols = ["@_EPSILON_SYMBOL_@", "a", "k", "l", "+N", "+V", "@P.X.A@", "@R.X.B@"]
        arcs = [(0, 2, 2, 1, 0.0), (1, 1, 1, 2, 0.0), (2, 3, 3, 3, 0.0), (3, 1, 1, 4, 0.0), (4, 0, 5, 5, 2.0),
                (4, 0, 4, 5, 1.0), (4, 6, 6, 6, 0.0), (6, 7, 7, 5, 0.0), (5, 0, 0, 5, 0.0)]
        data = transducer(symbols, arcs, {5: 0.5})
        self.assertEqual(Transducer(data).lookup("kala"), {"kala+N": 1.5, "kala+V": 2.5})
        self.assertEqual(Transducer(data).lookup("kalu"), {})
        path = self.root / "lang-vro/src/fst/analyser-gt-norm.hfstol"
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        giella = Giella(self.root)
        self.assertEqual(giella.capabilities("vro"), ("analyze",))
        self.assertEqual([(a.lemma, a.pos, a.weight) for a in giella.analyze(" kala ")], [("kala", "N", 1.5), ("kala", "V", 2.5)])
        self.assertEqual(giella.lemmatize("öö"), "öö")
        with self.assertRaises(ResourceUnavailable):
            giella.generate("kala", "N")


if __name__ == "__main__":
    unittest.main()
