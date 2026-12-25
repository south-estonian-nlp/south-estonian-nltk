import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from south_estonian_nltk import Embedder, ResourceUnavailable, list_resources

HAS_NEURAL = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "tokenizers", "safetensors"))


class TestWithoutModel(unittest.TestCase):
    def test_size_and_missing_files(self):
        with self.assertRaises(ValueError):
            Embedder("nowhere", size=100)
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ResourceUnavailable):
            Embedder(folder)._load()

    def test_registered(self):
        spec = list_resources()["embeddings"]
        self.assertEqual((spec.default_repo, spec.tier), ("south-estonian-nlp/south-estonian-embeddings", "model"))


@unittest.skipUnless(HAS_NEURAL, "needs the [neural] extra")
class TestSmallNetwork(unittest.TestCase):
    """A tiny random network: checks shapes, padding and that words see what comes after them."""

    @classmethod
    def setUpClass(cls):
        import torch
        from safetensors.torch import save_file
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import Qwen3Config, Qwen3Model
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.folder = Path(cls.tmp.name)
        words = ["?", *["Represent", "the", "query", "document", "for", "retrieving", "retrieval", "supporting", "documents", ":", "kuul", "om", "kass"]]
        tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="?"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.save(str(cls.folder / "tokenizer.json"))
        config = {"hidden_size": 16, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
                      "num_key_value_heads": 2, "head_dim": 8, "vocab_size": len(words)}
        (cls.folder / "config.json").write_text(json.dumps(config))
        torch.manual_seed(1)
        weights = {f"model.{k}": v.contiguous() for k, v in Qwen3Model(Qwen3Config(**config)).state_dict().items()}
        save_file({**weights, "linear.weight": torch.randn(2048, 16)}, str(cls.folder / "model.safetensors"))

    def test_encode(self):
        import numpy as np
        embedder = Embedder(self.folder, size=256)
        texts = ["kuul om kass kuul", "kass", "kuul"]
        rows = embedder.encode(texts)
        self.assertEqual(rows.shape, (3, 256))
        np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1, atol=1e-5)
        for text, row in zip(texts, rows, strict=True):  # padding in a batch changes nothing
            np.testing.assert_allclose(embedder.encode(text), row, atol=1e-5)
        self.assertFalse(np.allclose(embedder.encode("kass", query=True), rows[1]))
        self.assertEqual(embedder.encode([]).shape, (0, 256))

    def test_search(self):
        embedder = Embedder(self.folder)
        texts = ["kuul", "kass", "om"]
        hits = embedder.search("kass", texts, top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertGreaterEqual(hits[0][1], hits[1][1])
        self.assertEqual([i for i, _ in hits], [i for i, _ in embedder.search("kass", embedder.encode(texts), top_k=2)])
        self.assertEqual(embedder.search("kass", []), [])
        self.assertAlmostEqual(embedder.similarity("kuul", "kuul"), 1, places=4)


if __name__ == "__main__":
    unittest.main()
