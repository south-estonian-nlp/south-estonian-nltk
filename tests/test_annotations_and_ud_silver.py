from __future__ import annotations

import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path

from south_estonian_nltk.conllu import read_conllu
from south_estonian_nltk.corpus import (
    AnnotationReader,
    UDCorpusReader,
    annotations,
    ud_silver,
)
from south_estonian_nltk.hub import (
    DEFAULT_ANNOTATIONS_REPO,
    RESOURCES,
)

SAMPLE_CONLLU = """# sent_id = vro-1
# text = Ma käve Võroh.
1\tMa\tmina\tPRON\t_\tCase=Nom|Number=Sing|Person=1|PronType=Prs\t2\tnsubj\t_\t_
2\tkäve\tkäümä\tVERB\t_\tMood=Ind|Number=Sing|Person=1|Tense=Past|VerbForm=Fin\t0\troot\t_\t_
3\tVõroh\tVõro\tPROPN\t_\tCase=Ine|Number=Sing\t2\tobl\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_

"""


class TestAnnotationsAndUdSilver(unittest.TestCase):
    def test_compact_annotations_round_trip(self):
        from south_estonian_nltk.corpus.annotations import compact_annotation

        def full(task, lang, unit, doc, source, text, given, **extra):
            key = f"{task}:{lang}:{unit}"
            return dict(item_id=key, task=task, lang=lang, doc_id=doc, source_slug=source, split="test",
                        text=text, input=given, output={"item_id": key, "confidence": 0.85, "label": "x"},
                        confidence=0.85, tier="silver", model="muse-ember-1.1", created_at="2026-12-01", **extra)

        word = full("compound_split", "kraasna", "e6ffa8c28d8b", "compound:kraasna:kangast",
                    "word_frequencies", "Kangast", {"form": "Kangast", "freq": 3})
        sent = full("sentiment", "vro", "fiu_vrowiki:a1:s0", "fiu_vrowiki:a1", "fiu_vrowiki",
                    "Tere, ilm!", {"tokens": ["Tere,", "ilm!"]})
        ner = full("ner", "vro", "fiu_vrowiki:a1:s0", "fiu_vrowiki:a1", "fiu_vrowiki",
                   "Tere, ilm!", {"tokens": ["Tere", ",", "ilm", "!"]})
        genre = full("genre_register", "vro", "fiu_vrowiki:a1", "fiu_vrowiki:a1", "fiu_vrowiki",
                     "Tere, ilm!", {"tokens": ["Tere,", "ilm!"]})
        topic = full("topic_kw", "vro", "fiu_vrowiki:a1:p0", "fiu_vrowiki:a1", "fiu_vrowiki", "Tere", {})
        odd = dict(word, item_id=word["item_id"] + ":2", model="other", tier="gold")

        self.assertEqual(set(compact_annotation(word)), {"text", "split", "confidence", "output"})
        self.assertEqual(set(compact_annotation(sent)),
                         {"unit_id", "doc_id", "text", "split", "confidence", "output"})
        self.assertEqual(compact_annotation(sent)["output"], {"label": "x"})
        for row in (word, sent, ner, genre, topic, odd):
            with self.subTest(row["item_id"]), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / row["task"]
                folder.mkdir()
                (folder / f"{row['lang']}.jsonl").write_text(
                    "\n".join(map(json.dumps, [row, compact_annotation(row)])), encoding="utf-8")
                old, new = AnnotationReader(tmp).records(row["task"], row["lang"], source=row["source_slug"])
                for field in ("item_id", "task", "lang", "doc_id", "source_slug", "split", "text",
                              "confidence", "tier", "model"):
                    self.assertEqual(getattr(new, field), getattr(old, field), field)
                if row["task"] == "compound_split":
                    self.assertIsNone(new.input)
                elif row["task"] != "topic_kw":
                    self.assertEqual(new.input, old.input)

    def test_hub_resource_registration_and_repos(self) -> None:
        self.assertIn("annotations", RESOURCES)
        self.assertIn("ud-silver", RESOURCES)

        ann_spec = RESOURCES["annotations"]
        ud_spec = RESOURCES["ud-silver"]
        self.assertEqual(ann_spec.tier, "extended")
        self.assertEqual(ud_spec.tier, "extended")
        self.assertEqual(ann_spec.default_repo, DEFAULT_ANNOTATIONS_REPO)
        self.assertEqual(ud_spec.default_repo, DEFAULT_ANNOTATIONS_REPO)

        old_pub = os.environ.get("SE_HF_ANNOTATIONS_REPO")
        try:
            os.environ["SE_HF_ANNOTATIONS_REPO"] = "org/custom-ann"
            self.assertEqual(ann_spec.default_repo, "org/custom-ann")
        finally:
            if old_pub is None:
                os.environ.pop("SE_HF_ANNOTATIONS_REPO", None)
            else:
                os.environ["SE_HF_ANNOTATIONS_REPO"] = old_pub

    def test_annotation_reader_local_gzip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ner_dir = root / "annotations" / "ner"
            ner_dir.mkdir(parents=True)
            rows = [
                {
                    "item_id": "ner:vro:1",
                    "task": "ner",
                    "lang": "vro",
                    "doc_id": "fiu_vrowiki:1",
                    "source_slug": "fiu_vrowiki",
                    "split": "train",
                    "text": "Ma käve Võroh.",
                    "input": {"text": "Ma käve Võroh."},
                    "output": {"entities": [{"text": "Võroh", "label": "LOC", "start": 8, "end": 13}]},
                    "confidence": 0.92,
                    "tier": "silver",
                    "model": "muse-ember-1.1",
                    "created_at": "2026-12-13T00:00:00Z",
                },
                {
                    "item_id": "ner:vro:2",
                    "task": "ner",
                    "lang": "vro",
                    "doc_id": "fiu_vrowiki:2",
                    "source_slug": "fiu_vrowiki",
                    "split": "dev",
                    "text": "Tämbä om hää päiv.",
                    "input": {"text": "Tämbä om hää päiv."},
                    "output": {"entities": []},
                    "confidence": 0.65,
                    "tier": "silver",
                    "model": "muse-ember-1.1",
                    "created_at": "2026-12-13T00:00:00Z",
                },
            ]
            with gzip.open(ner_dir / "vro.jsonl.gz", "wt", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

            reader = AnnotationReader(root, auto_download=False)
            self.assertEqual(reader.tasks(), ("ner",))
            self.assertEqual(reader.langs("ner"), ("vro",))
            all_recs = reader.records("ner", "vro")
            self.assertEqual(len(all_recs), 2)
            self.assertEqual(all_recs[0].item_id, "ner:vro:1")
            self.assertEqual(all_recs[0].output["entities"][0]["label"], "LOC")

            high = reader.records("ner", "vro", split="train", min_confidence=0.9)
            self.assertEqual([r.item_id for r in high], ["ner:vro:1"])

    def test_annotation_reader_split_folders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for split, text in (("train", "Tere"), ("dev", "Hüvvä"), ("test", "Aituma")):
                folder = Path(tmp) / "annotations" / "sentiment" / split
                folder.mkdir(parents=True)
                with gzip.open(folder / "vro.jsonl.gz", "wt", encoding="utf-8") as fh:
                    fh.write(json.dumps({"unit_id": f"fiu_vrowiki:{split}:s0", "doc_id": f"fiu_vrowiki:{split}",
                                         "text": text, "output": {}, "confidence": None}) + "\n")
            reader = AnnotationReader(tmp, auto_download=False)
            self.assertEqual(reader.langs("sentiment"), ("vro",))
            self.assertEqual([(r.split, r.text) for r in reader.iter("sentiment", "vro")],
                             [("train", "Tere"), ("dev", "Hüvvä"), ("test", "Aituma")])
            (row,) = reader.records("sentiment", "vro", split="dev")
            self.assertEqual((row.item_id, row.source_slug, row.confidence),
                             ("sentiment:vro:fiu_vrowiki:dev:s0", "fiu_vrowiki", 0.0))

    def test_ud_reader_supports_conllu_gz(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ud_dir = Path(tmp) / "ud"
            ud_dir.mkdir(parents=True)
            gz_path = ud_dir / "vro-ud-train.conllu.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
                fh.write(SAMPLE_CONLLU)

            parsed = read_conllu(gz_path)
            self.assertEqual(len(parsed), 1)
            self.assertEqual(parsed[0].rows[1].lemma, "käümä")

            reader = UDCorpusReader(ud_dir, resource="ud-silver", auto_download=False)
            self.assertEqual(reader.splits("vro"), ("train",))
            sents = list(reader.sents("vro", split="train"))
            self.assertEqual(sents, [("Ma", "käve", "Võroh", ".")])

        self.assertIsInstance(annotations, AnnotationReader)
        self.assertIsInstance(ud_silver, UDCorpusReader)


if __name__ == "__main__":
    unittest.main()
