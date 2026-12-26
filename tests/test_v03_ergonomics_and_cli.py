"""Tests for v0.3.0 SDK contract fixes, NLTK ergonomics, Pipeline layers, and CLI."""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import south_estonian_nltk as se
from south_estonian_nltk import (
    Entity,
    GazetteerNER,
    Pipeline,
    POSTagger,
    ResourceUnavailable,
    SentimentAnalyzer,
    Span,
    bigrams,
    hyphenate,
    pos_tag,
    sent_tokenize,
    split_compound,
    syllabify,
    trigrams,
    word_tokenize,
)
from south_estonian_nltk.__main__ import main as cli_main
from south_estonian_nltk.hub import resolve_resource
from south_estonian_nltk.pipeline import Annotation


class TestNLTKErgonomicsAndSignatures(unittest.TestCase):
    def test_word_and_sent_tokenize(self) -> None:
        text = "Mi kõnõlõ kiilt. Tä om siin!"
        self.assertEqual(sent_tokenize(text), ["Mi kõnõlõ kiilt.", "Tä om siin!"])
        self.assertEqual(word_tokenize("Mi kõnõlõ kiilt."), ["Mi", "kõnõlõ", "kiilt", "."])
        self.assertEqual(word_tokenize("Mi kõnõlõ kiilt.", include_punctuation=False), ["Mi", "kõnõlõ", "kiilt"])

    def test_ngram_padding(self) -> None:
        pad = {"pad_left": True, "pad_right": True, "left_pad_symbol": "<s>", "right_pad_symbol": "</s>"}
        self.assertEqual(list(bigrams(["mi", "om"], **pad)), [("<s>", "mi"), ("mi", "om"), ("om", "</s>")])
        self.assertEqual(list(trigrams(["mi"], **pad)), [("<s>", "<s>", "mi"), ("<s>", "mi", "</s>"), ("mi", "</s>", "</s>")])
        self.assertEqual(list(bigrams(["mi"], pad_left=True)), [(None, "mi")])

    def test_bigrams_and_trigrams(self) -> None:
        toks = ["mi", "kõnõlõ", "võro", "kiilt"]
        self.assertEqual(list(bigrams(toks)), [("mi", "kõnõlõ"), ("kõnõlõ", "võro"), ("võro", "kiilt")])
        self.assertEqual(list(trigrams(toks)), [("mi", "kõnõlõ", "võro"), ("kõnõlõ", "võro", "kiilt")])

    def test_pos_tag_unified(self) -> None:
        # Pre-tokenized sequence -> NLTK-style [(token, upos), ...]
        tagged = pos_tag(["Mi", "kõnõlõ", "kiilt", "."], "vro")
        self.assertEqual(len(tagged), 4)
        self.assertEqual([w for w, _ in tagged], ["Mi", "kõnõlõ", "kiilt", "."])
        self.assertEqual(tagged[-1][1], "PUNCT")

        # Raw text gives the same pairs
        self.assertEqual(pos_tag("Mi kõnõlõ kiilt.", "vro"), tagged)

        # Document.from_text works on a single word as well as full text
        word_doc = se.Document.from_text("kiilt", "vro", pos=True)
        self.assertEqual(word_doc.words, ("kiilt",))
        self.assertEqual(len(word_doc.pos_tags), 1)

    def test_hyphenation_without_models_says_what_to_do(self) -> None:
        with tempfile.TemporaryDirectory() as empty, patch.dict(os.environ, {"SE_GIELLA_ROOT": empty}):
            for call in (syllabify, hyphenate):
                with self.assertRaises(ResourceUnavailable):
                    call("mulgimaa")

    def test_split_compound(self) -> None:
        res = split_compound("kodomaa", "vro")
        self.assertEqual(res.parts, ("kodo", "maa"))
        self.assertTrue(res.is_compound)

    def test_positional_lang_on_sentiment_and_lemmatize_giella(self) -> None:
        analyzer = SentimentAnalyzer()
        score = analyzer("Võro kiil om väega hää!", "vro")
        self.assertEqual(score.label, "positive")
        many = analyzer.analyze_many(["Hää päiv!", "Halv ilm."], "vro")
        self.assertEqual(len(many), 2)

        class _FakeGiella:
            def lemmatize(self, word: str, lang: str = "vro") -> str:
                return "kiil" if word == "kiilt" and lang == "vro" else word



class TestContractAndHubFixes(unittest.TestCase):
    def test_resolve_resource_uses_data_dir_and_respects_se_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            wn = ws / "lewn-public.xml.xz"
            wn.write_text("<LexicalResource/>", encoding="utf-8")
            with patch.dict(os.environ, {"SE_DATA_DIR": tmp}, clear=False):
                resolved = resolve_resource("wordnet", auto_download=False)
            self.assertEqual(resolved, wn)

        with tempfile.TemporaryDirectory() as empty_cache, \
                patch.dict(os.environ, {"SE_OFFLINE": "1", "SE_DATA_DIR": empty_cache, "HF_HUB_CACHE": empty_cache}, clear=False), \
                self.assertRaises(ResourceUnavailable):
            resolve_resource("wordnet", repo_id="nonexistent-org/nonexistent-repo", auto_download=True)


class TestPipelineAndDocumentLayers(unittest.TestCase):
    def test_composable_pipeline_with_zero_dep_layers_and_multi_backends(self) -> None:
        text = "Võro Instituut om Võro liinah ja ilm om väega hää!"
        pipe = Pipeline("vro", pos=True, ner=True, clauses=True, verb_chains=True, phrases=True, sentiment=True)
        doc = pipe(text)

        self.assertIn("pos_tags", doc.layers)
        self.assertIn("entities", doc.layers)
        self.assertIn("clauses", doc.layers)
        self.assertIn("sentiment", doc.layers)
        self.assertGreater(len(doc.pos_tags), 5)
        self.assertTrue(any(e.label == "ORG" for e in doc.entities))
        self.assertIsNotNone(doc.sentiment)
        self.assertEqual(doc.sentiment.label, "positive")
        self.assertEqual(doc.sents, (text,))
        self.assertIn("Võro", doc.words)

        conllu = doc.to_conllu()
        self.assertIn("\tPUNCT\t", conllu)
        self.assertNotIn("\t_\t_\t_\t_\t_\t_\tTokenRange=0:4", conllu)  # UPOS populated from pos_tags

        # Multi-backend annotation composition
        custom_backend = lambda t, l: Annotation(entities=(Entity("CUSTOM", Span(0, 4), t[0:4]),))
        multi_doc = Pipeline("vro", annotation=[POSTagger.default(), GazetteerNER(), custom_backend])(text)
        self.assertIsNotNone(multi_doc.syntax)
        labels = {e.label for e in multi_doc.entities}
        self.assertIn("ORG", labels)
        self.assertIn("CUSTOM", labels)

    def test_document_chainable_tag_layer(self) -> None:
        text = "Võro Instituut om Võro liinah. Ilm om väega hää!"
        doc = Pipeline("vro")(text)
        self.assertEqual(doc.pos_tags, ())
        self.assertEqual(doc.entities, ())

        enriched = doc.tag_layer("pos", "ner", "clauses", "sentiment")
        self.assertTrue(enriched.pos_tags)
        self.assertTrue(enriched.entities)
        self.assertTrue(enriched.clauses)
        self.assertIsNotNone(enriched.sentiment)
        with self.assertRaises(ValueError):
            doc.tag_layer("nonexistent_layer")


class TestZeroDepCLI(unittest.TestCase):
    def _run_cli(self, *args: str) -> str:
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main(list(args))
        return buf.getvalue()

    def test_cli_zero_dep_commands(self) -> None:
        self.assertEqual(se.__version__, "0.2.0")

        toks = json.loads(self._run_cli("tokenize", "Mi kõnõlõ kiilt."))
        self.assertEqual(toks, ["Mi", "kõnõlõ", "kiilt", "."])
        tok_spans = json.loads(self._run_cli("tokenize", "--spans", "Mi kõnõlõ."))
        self.assertEqual(tok_spans[0]["text"], "Mi")
        self.assertEqual(tok_spans[0]["span"], {"start": 0, "end": 2})

        sents = json.loads(self._run_cli("sents", "Mi kõnõlõ kiilt. Tä om siin!"))
        self.assertEqual(sents, ["Mi kõnõlõ kiilt.", "Tä om siin!"])

        pos = json.loads(self._run_cli("pos", "--lang", "vro", "Mi kõnõlõ kiilt."))
        self.assertEqual(len(pos), 4)
        self.assertEqual(pos[-1], [".", "PUNCT"])

        ner = json.loads(self._run_cli("ner", "--lang", "vro", "Võro Instituut om Võro liinah."))
        self.assertTrue(any(e["label"] == "ORG" for e in ner))

        sent = json.loads(self._run_cli("sentiment", "--lang", "vro", "Võro kiil om väega hää!"))
        self.assertEqual(sent["label"], "positive")

        metrics = json.loads(self._run_cli("metrics", "--lang", "vro", "Mi kõnõlõ võro kiilt."))
        self.assertIn("readability", metrics)
        self.assertIn("lexical_diversity", metrics)

        redacted = json.loads(self._run_cli("redact", "Kirota jaan@example.ee"))
        self.assertEqual(redacted, "Kirota [EMAIL]")

        # Pipeline with --pos --ner
        pipe_out = json.loads(self._run_cli("pipeline", "--lang", "vro", "--pos", "--ner", "Võro Instituut om siin."))
        self.assertTrue(pipe_out["pos_tags"])
        self.assertTrue(pipe_out["entities"])


if __name__ == "__main__":
    unittest.main()
