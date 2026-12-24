import math
import tempfile
import unittest
from pathlib import Path

from south_estonian_nltk.corpus import WordNetReader
from south_estonian_nltk.sentiment import (
    SentimentAnalyzer,
    SentimentEntry,
    SentimentLexicon,
    SentimentScore,
    analyze_sentiment,
)

TAXONOMY_WN_XML = """<?xml version='1.0' encoding='utf-8'?>
<LexicalResource xmlns:dc="http://purl.org/dc/elements/1.1/">
  <Lexicon id="lewn-vro" language="vro" version="0.1">
    <LexicalEntry id="w1"><Lemma writtenForm="asi" partOfSpeech="n" /><Sense id="s1" synset="vro-root-n" /></LexicalEntry>
    <LexicalEntry id="w2"><Lemma writtenForm="elläi" partOfSpeech="n" /><Sense id="s2" synset="vro-animal-n" /></LexicalEntry>
    <LexicalEntry id="w3"><Lemma writtenForm="kasv" partOfSpeech="n" /><Sense id="s3" synset="vro-plant-n" /></LexicalEntry>
    <LexicalEntry id="w4"><Lemma writtenForm="pini" partOfSpeech="n" /><Sense id="s4" synset="vro-dog-n" /></LexicalEntry>
    <LexicalEntry id="w5"><Lemma writtenForm="kass" partOfSpeech="n" /><Sense id="s5" synset="vro-cat-n" /></LexicalEntry>
    <LexicalEntry id="w6"><Lemma writtenForm="hübriid" partOfSpeech="n" /><Sense id="s6" synset="vro-hybrid-n" /></LexicalEntry>
    <LexicalEntry id="w7"><Lemma writtenForm="saar" partOfSpeech="n" /><Sense id="s7" synset="vro-island-n" /></LexicalEntry>
    <LexicalEntry id="w8"><Lemma writtenForm="juuskma" partOfSpeech="v" /><Sense id="s8" synset="vro-run-v" /></LexicalEntry>
    <LexicalEntry id="w9"><Lemma writtenForm="tsõõr1" partOfSpeech="n" /><Sense id="s9" synset="vro-cyc1-n" /></LexicalEntry>
    <LexicalEntry id="w10"><Lemma writtenForm="tsõõr2" partOfSpeech="n" /><Sense id="s10" synset="vro-cyc2-n" /></LexicalEntry>
    <LexicalEntry id="w11"><Lemma writtenForm="hää" partOfSpeech="a" /><Sense id="s11" synset="vro-good-a" /></LexicalEntry>
    <LexicalEntry id="w12"><Lemma writtenForm="halv" partOfSpeech="a" /><Sense id="s12" synset="vro-bad-a" /></LexicalEntry>

    <Synset id="vro-root-n" ili="i1" partOfSpeech="n">
      <Definition language="en">entity</Definition>
    </Synset>
    <Synset id="vro-animal-n" ili="i2" partOfSpeech="n">
      <Definition language="en">animal</Definition>
      <SynsetRelation relType="hypernym" target="vro-root-n" />
    </Synset>
    <Synset id="vro-plant-n" ili="i3" partOfSpeech="n">
      <Definition language="en">plant</Definition>
      <SynsetRelation relType="hypernym" target="vro-root-n" />
    </Synset>
    <Synset id="vro-dog-n" ili="i4" partOfSpeech="n">
      <Definition language="en">dog</Definition>
      <SynsetRelation relType="hypernym" target="vro-animal-n" />
    </Synset>
    <Synset id="vro-cat-n" ili="i5" partOfSpeech="n">
      <Definition language="en">cat</Definition>
      <SynsetRelation relType="hypernym" target="vro-animal-n" />
    </Synset>
    <!-- Unequal-depth diamond: hybrid -> dog -> animal -> root (depth 3) AND hybrid -> root (depth 1) -->
    <Synset id="vro-hybrid-n" ili="i6" partOfSpeech="n">
      <Definition language="en">hybrid entity</Definition>
      <SynsetRelation relType="hypernym" target="vro-dog-n" />
      <SynsetRelation relType="hypernym" target="vro-root-n" />
    </Synset>
    <!-- Disconnected noun -->
    <Synset id="vro-island-n" ili="i7" partOfSpeech="n">
      <Definition language="en">disconnected island</Definition>
    </Synset>
    <!-- Verb (different POS) -->
    <Synset id="vro-run-v" ili="i8" partOfSpeech="v">
      <Definition language="en">run</Definition>
    </Synset>
    <!-- Cycle: cyc1 <-> cyc2 -->
    <Synset id="vro-cyc1-n" ili="i9" partOfSpeech="n">
      <SynsetRelation relType="hypernym" target="vro-cyc2-n" />
    </Synset>
    <Synset id="vro-cyc2-n" ili="i10" partOfSpeech="n">
      <SynsetRelation relType="hypernym" target="vro-cyc1-n" />
    </Synset>
    <!-- Sentiment synsets for ILI projection -->
    <Synset id="vro-good-a" ili="i1000" partOfSpeech="a">
      <Definition language="en">good</Definition>
    </Synset>
    <Synset id="vro-bad-a" ili="i2000" partOfSpeech="a">
      <Definition language="en">bad</Definition>
    </Synset>
  </Lexicon>
  <Lexicon id="lewn-seto" language="seto" version="0.1">
    <LexicalEntry id="ws1"><Lemma writtenForm="hüä" partOfSpeech="a" /><Sense id="ss1" synset="seto-good-a" /></LexicalEntry>
    <Synset id="seto-good-a" ili="i1000" partOfSpeech="a">
      <Definition language="en">good</Definition>
    </Synset>
  </Lexicon>
</LexicalResource>
"""


class WordNetSimilarityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        xml_path = Path(self._tmp.name) / "lewn.xml"
        xml_path.write_text(TAXONOMY_WN_XML, encoding="utf-8")
        self.wn = WordNetReader(xml_path, auto_download=False)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_hypernym_paths_and_depths(self) -> None:
        root = self.wn.synset("vro-root-n")
        animal = self.wn.synset("vro-animal-n")
        dog = self.wn.synset("vro-dog-n")
        hybrid = self.wn.synset("vro-hybrid-n")

        self.assertEqual([[s.id for s in p] for p in root.hypernym_paths()], [["vro-root-n"]])
        self.assertEqual(root.min_depth(), 0)
        self.assertEqual(root.max_depth(), 0)

        self.assertEqual(
            [[s.id for s in p] for p in dog.hypernym_paths()],
            [["vro-root-n", "vro-animal-n", "vro-dog-n"]],
        )
        self.assertEqual(dog.min_depth(), 2)
        self.assertEqual(dog.max_depth(), 2)

        hybrid_paths = [[s.id for s in p] for p in hybrid.hypernym_paths()]
        self.assertEqual(len(hybrid_paths), 2)
        self.assertIn(["vro-root-n", "vro-animal-n", "vro-dog-n", "vro-hybrid-n"], hybrid_paths)
        self.assertIn(["vro-root-n", "vro-hybrid-n"], hybrid_paths)
        self.assertEqual(hybrid.min_depth(), 1)
        self.assertEqual(hybrid.max_depth(), 3)
        self.assertEqual(animal.min_depth(), 1)

    def test_cycle_safety(self) -> None:
        cyc1 = self.wn.synset("vro-cyc1-n")
        cyc2 = self.wn.synset("vro-cyc2-n")
        paths = cyc1.hypernym_paths()
        self.assertEqual([[s.id for s in p] for p in paths], [["vro-cyc2-n", "vro-cyc1-n"]])
        self.assertEqual(cyc1.min_depth(), 1)
        self.assertEqual(cyc1.shortest_path_distance(cyc2), 1)
        self.assertAlmostEqual(cyc1.path_similarity(cyc2), 0.5)

    def test_lch_distance_path_wup_and_leacock_chodorow(self) -> None:
        root = self.wn.synset("vro-root-n")
        animal = self.wn.synset("vro-animal-n")
        plant = self.wn.synset("vro-plant-n")
        dog = self.wn.synset("vro-dog-n")
        cat = self.wn.synset("vro-cat-n")
        island = self.wn.synset("vro-island-n")
        run_v = self.wn.synset("vro-run-v")

        # Lowest common hypernyms
        self.assertEqual([s.id for s in dog.lowest_common_hypernyms(cat)], ["vro-animal-n"])
        self.assertEqual([s.id for s in dog.lowest_common_hypernyms(plant)], ["vro-root-n"])
        self.assertEqual([s.id for s in dog.lowest_common_hypernyms(dog)], ["vro-dog-n"])
        self.assertEqual(dog.lowest_common_hypernyms(island), ())

        # Shortest path distance (even without explicit hyponym edges in XML)
        self.assertEqual(dog.shortest_path_distance(dog), 0)
        self.assertEqual(dog.shortest_path_distance(animal), 1)
        self.assertEqual(dog.shortest_path_distance(cat), 2)
        self.assertEqual(dog.shortest_path_distance(plant), 3)
        self.assertIsNone(dog.shortest_path_distance(island))

        # Path similarity
        self.assertAlmostEqual(dog.path_similarity(dog), 1.0)
        self.assertAlmostEqual(dog.path_similarity(animal), 0.5)
        self.assertAlmostEqual(dog.path_similarity(cat), 1.0 / 3.0)
        self.assertIsNone(dog.path_similarity(island))

        # Wu-Palmer similarity (1-based depths: root=1, animal=2, dog=3, cat=3, plant=2)
        self.assertAlmostEqual(dog.wup_similarity(dog), 1.0)
        # dog & cat -> lcs=animal (depth 2), 2*2 / (3+3) = 2/3
        self.assertAlmostEqual(dog.wup_similarity(cat), 2.0 / 3.0)
        # dog & plant -> lcs=root (depth 1), 2*1 / (3+2) = 0.4
        self.assertAlmostEqual(dog.wup_similarity(plant), 0.4)
        # animal & root -> lcs=root (depth 1), 2*1 / (2+1) = 2/3
        self.assertAlmostEqual(animal.wup_similarity(root), 2.0 / 3.0)
        self.assertIsNone(dog.wup_similarity(island))

        # Leacock-Chodorow similarity
        # Max depth for vro nouns is hybrid=3 -> 1-based D = 4
        expected_dog_cat = -math.log((2 + 1) / (2 * 4))
        self.assertAlmostEqual(dog.lch_similarity(cat), expected_dog_cat)
        self.assertGreater(dog.lch_similarity(dog), dog.lch_similarity(cat))
        self.assertGreater(dog.lch_similarity(cat), dog.lch_similarity(plant))
        # Explicit max_depth
        self.assertAlmostEqual(dog.lch_similarity(cat, max_depth=10), -math.log(3.0 / 20.0))
        # Cross-POS and disconnected return None
        self.assertIsNone(dog.lch_similarity(run_v))
        self.assertIsNone(dog.lch_similarity(island))
        with self.assertRaises(ValueError):
            dog.lch_similarity(cat, max_depth=0)


class SentimentTests(unittest.TestCase):
    def test_lexicon_default_and_inflection_lookup(self) -> None:
        lex = SentimentLexicon.default("vro")
        self.assertGreaterEqual(len(lex), 180)
        self.assertIn("hää", lex)
        self.assertEqual(lex.lookup("hääd", "vro").lemma, "hää")
        self.assertEqual(lex.lookup("halva", "vro").lemma, "halv")
        self.assertEqual(lex.lookup("rõõmsalt", "vro").lemma, "rõõmsa")
        self.assertEqual(lex.lookup("kurvast", "vro").lemma, "kurb")
        self.assertEqual(lex.lookup("õnnõlikult", "vro").lemma, "õnnõlik")
        self.assertEqual(lex.lookup("haigõt", "vro").lemma, "haigõ")
        # Custom add / extend
        lex.add(SentimentEntry("superhää", 0.95, ("joy",), "vro"))
        self.assertEqual(lex.lookup("superhää", "vro").polarity, 0.95)
        with self.assertRaises(ValueError):
            SentimentEntry("badval", 1.5)

    def test_voro_seto_mulgi_polarities_and_neutral(self) -> None:
        # Võro positive / negative / neutral
        pos_vro = analyze_sentiment("Täämbä om väega hää ja rõõmsa päiv!", lang="vro")
        self.assertIsInstance(pos_vro, SentimentScore)
        self.assertEqual(pos_vro.label, "positive")
        self.assertGreater(pos_vro.compound, 0.5)
        self.assertIn("joy", pos_vro.emotions)
        self.assertGreater(pos_vro.positive, pos_vro.negative)

        neg_vro = analyze_sentiment("Tuu olliq halv ja kurb päiv.", lang="vro")
        self.assertEqual(neg_vro.label, "negative")
        self.assertLess(neg_vro.compound, -0.5)
        self.assertIn("sadness", neg_vro.emotions)

        neu_vro = analyze_sentiment("Pini istus tarõ man.", lang="vro")
        self.assertEqual(neu_vro.label, "neutral")
        self.assertEqual(neu_vro.compound, 0.0)
        self.assertEqual(neu_vro.neutral, 1.0)
        self.assertEqual(neu_vro.matches, ())

        # Seto
        pos_seto = analyze_sentiment("Täämbä om hüä ja iloline päiv.", lang="seto")
        self.assertEqual(pos_seto.label, "positive")
        self.assertGreater(pos_seto.compound, 0.5)
        neg_seto = analyze_sentiment("Süä om kurvaline ja halu om suur.", lang="seto")
        self.assertEqual(neg_seto.label, "negative")
        self.assertLess(neg_seto.compound, -0.5)

        # Mulgi
        pos_mulgi = analyze_sentiment("Täämbä om ää ja rõõmus päiv.", lang="mulgi")
        self.assertEqual(pos_mulgi.label, "positive")
        self.assertGreater(pos_mulgi.compound, 0.5)
        neg_mulgi = analyze_sentiment("Tuu om alv ja aige lugu.", lang="mulgi")
        self.assertEqual(neg_mulgi.label, "negative")
        self.assertLess(neg_mulgi.compound, -0.5)

    def test_pre_verbal_and_post_verbal_negation(self) -> None:
        # Post-verbal clitic negation
        clitic = analyze_sentiment("Tuu olõ-i hää", lang="vro")
        self.assertEqual(clitic.label, "negative")
        self.assertLess(clitic.compound, 0.0)
        self.assertEqual(len(clitic.matches), 1)
        self.assertTrue(clitic.matches[0].negated)
        self.assertEqual(clitic.emotions, {})

        clitic_past = analyze_sentiment("Tuu olõ-s hää.", lang="vro")
        self.assertEqual(clitic_past.label, "negative")
        self.assertTrue(clitic_past.matches[0].negated)

        clitic_q = analyze_sentiment("Tuu olõ-iq hää.", lang="vro")
        self.assertEqual(clitic_q.label, "negative")
        self.assertTrue(clitic_q.matches[0].negated)

        # Verb-attached clitic negation
        verb_neg = analyze_sentiment("Mulle tuu miildü-i.", lang="vro")
        self.assertEqual(verb_neg.label, "negative")
        self.assertTrue(verb_neg.matches[0].negated)

        # Pre-verbal negation
        pre_neg = analyze_sentiment("Tuu ei olõq hää.", lang="vro")
        self.assertEqual(pre_neg.label, "negative")
        self.assertTrue(pre_neg.matches[0].negated)

        pre_neg_flip = analyze_sentiment("Tuu ei olõq halv.", lang="vro")
        self.assertEqual(pre_neg_flip.label, "positive")
        self.assertTrue(pre_neg_flip.matches[0].negated)

    def test_intensifiers_downtoners_caps_and_exclamation(self) -> None:
        base_pos = analyze_sentiment("Tuu om hää.", lang="vro")
        boosted_pos = analyze_sentiment("Tuu om väega hää.", lang="vro")
        self.assertGreater(boosted_pos.compound, base_pos.compound)
        self.assertGreater(boosted_pos.matches[0].intensity, 1.0)

        # Dual-use intensifier: "hirmus hää" is strongly positive, standalone "hirmus" is negative
        hirmus_pos = analyze_sentiment("Tuu om hirmus hää.", lang="vro")
        self.assertEqual(hirmus_pos.label, "positive")
        self.assertGreater(hirmus_pos.compound, base_pos.compound)
        hirmus_alone = analyze_sentiment("Tuu om hirmus.", lang="vro")
        self.assertEqual(hirmus_alone.label, "negative")

        # Downtoner
        base_neg = analyze_sentiment("Tuu om halv.", lang="vro")
        damp_neg = analyze_sentiment("Tuu om veidüq halv.", lang="vro")
        self.assertEqual(damp_neg.label, "negative")
        self.assertGreater(damp_neg.compound, base_neg.compound)  # closer to 0
        self.assertLess(damp_neg.matches[0].intensity, 1.0)

        # Exclamation & ALL-CAPS emphasis
        excl_pos = analyze_sentiment("Tuu om hää!!!", lang="vro")
        self.assertGreater(excl_pos.compound, base_pos.compound)
        caps_pos = analyze_sentiment("Tuu om HÄÄ.", lang="vro")
        self.assertGreater(caps_pos.compound, base_pos.compound)

    def test_from_wordnet_ili_projection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = Path(tmp) / "lewn.xml"
            xml_path.write_text(TAXONOMY_WN_XML, encoding="utf-8")
            wn = WordNetReader(xml_path, auto_download=False)

            ili_scores = {
                "i1000": (0.85, ("joy", "trust")),
                "i2000": -0.75,
            }
            lex_all = SentimentLexicon.from_wordnet(wn, ili_scores)
            self.assertAlmostEqual(lex_all.lookup("hää", "vro").polarity, 0.85)
            self.assertEqual(lex_all.lookup("hää", "vro").emotions, ("joy", "trust"))
            self.assertAlmostEqual(lex_all.lookup("hüä", "seto").polarity, 0.85)
            self.assertAlmostEqual(lex_all.lookup("halv", "vro").polarity, -0.75)

            lex_vro_only = SentimentLexicon.from_wordnet(wn, ili_scores, lang="vro")
            self.assertEqual(len(lex_vro_only.entries("seto")), 0)
            self.assertEqual(len(lex_vro_only.entries("vro")), 2)


    def test_homonym_collisions_and_length_normalized_scores(self) -> None:
        lex = SentimentLexicon.default("vro")
        # Neutral homonyms must NOT trigger false-positive sentiment
        for form in ("kool", "kooli", "koolin", "koolirahu", "tüütämä", "tüütäs", "riide", "riidest", "riidi", "hellü", "õnnõ", "jälki"):
            self.assertIsNone(lex.lookup(form, "vro"), f"{form!r} should not match sentiment lexicon")
        # Hand-curated MIT consonant-gradation & irregular paradigms must match without runtime stemming
        for form, expected in (
            ("häti", "hädä"),
            ("pelädä", "pelgämä"),
            ("ilosamb", "illos"),
            ("häie", "hää"),
            ("naariva", "naardma"),
            ("kitt", "kitmä"),
            ("sõa", "sõda"),
            ("lauluga", "laul"),
            ("koolnuq", "koolma"),
        ):
            hit = lex.lookup(form, "vro")
            self.assertIsNotNone(hit, f"{form!r} should match {expected!r}")
            self.assertEqual(hit.lemma, expected)
        # Mulgi/Seto "jälle" ("again") must not inherit Võro "jälle" ("disgusting")
        self.assertIsNone(lex.lookup("jälle", "mulgi"))
        self.assertIsNone(lex.lookup("jälle", "seto"))
        # Genuine Võro "jälle" ("disgusting") and "koolma" ("to die") still match
        self.assertEqual(lex.lookup("jälle", "vro").lemma, "jälle")
        self.assertEqual(lex.lookup("koolma", "vro").lemma, "koolma")
        self.assertEqual(lex.lookup("õnn", "vro").lemma, "õnn")

        # Length-normalized metrics stay invariant when text length scales
        short = analyze_sentiment("Täämbä om hää päiv koolin.", lang="vro")
        long = analyze_sentiment(" ".join(["Täämbä om hää päiv koolin."] * 10), lang="vro")
        self.assertEqual(short.word_count, 5)
        self.assertEqual(long.word_count, 50)
        self.assertEqual(len(short.matches), 1)
        self.assertEqual(short.matches[0].lemma, "hää")
        self.assertAlmostEqual(short.net_valence_per_100w, long.net_valence_per_100w, places=3)
        self.assertAlmostEqual(short.mean_match_polarity, long.mean_match_polarity, places=3)
        self.assertGreater(long.compound, short.compound)

    def test_cached_giella_and_lemma_cache(self) -> None:
        class _CountingGiella:
            def __init__(self) -> None:
                self.calls = 0

            def lemmatize_many(self, words, lang):
                self.calls += 1
                mapping = {"koolin": "kool", "koolnuq": "koolma", "hääd": "hää"}
                return {w: mapping.get(w.casefold(), w.casefold()) for w in words}

        fake = _CountingGiella()
        sa = SentimentAnalyzer(lang="vro", giella=fake)
        scores = sa.analyze_many(["Lats om koolin.", "Hääd päivä!", "Vana miis om koolnuq."])
        # analyze_many must batch-lemmatize unique tokens in ONE call across all documents
        self.assertEqual(fake.calls, 1)
        self.assertEqual(scores[0].label, "neutral")
        self.assertEqual(scores[1].label, "positive")
        self.assertEqual(scores[2].label, "negative")
        self.assertEqual(scores[2].matches[0].lemma, "koolma")

        # Precomputed lemma_cache works with zero GiellaLT calls
        sa_cached = SentimentAnalyzer(lang="vro", lemma_cache={"koolnuq": "koolma", "koolin": "kool"})
        self.assertEqual(sa_cached.analyze("Lats om koolin.").label, "neutral")
        self.assertEqual(sa_cached.analyze("Vana miis om koolnuq.").label, "negative")


if __name__ == "__main__":
    unittest.main()
