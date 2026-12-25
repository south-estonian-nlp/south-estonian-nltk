"""Sentence embeddings for search and comparison. Needs the ``[neural]`` extra."""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .giella import ResourceUnavailable

if TYPE_CHECKING:
    import numpy as np

_FILES = ("config.json", "tokenizer.json", "model.safetensors")
_PROMPTS = {True: "Represent the query for retrieving supporting documents: ",
            False: "Represent the document for retrieval: "}
SIZES = (2048, 1024, 512, 256)


class Embedder:
    """Turn Võro, Seto, Mulgi, Estonian and English texts into vectors that are close when the meanings are.

    ``model_dir`` is a folder holding the model; :meth:`from_hub` downloads it. ``size`` is the length of
    the vectors: 2048, 1024, 512 or 256. Texts are cut after ``max_tokens`` word pieces.
    """

    def __init__(self, model_dir: str | Path, *, device: str = "cpu", size: int = 2048, max_tokens: int = 512):
        if size not in SIZES:
            raise ValueError(f"size must be one of {SIZES}, not {size}.")
        self.model_dir = Path(model_dir).expanduser()
        self.device, self.size, self.max_tokens = device, size, max_tokens
        self._net: Any = None

    @classmethod
    def from_hub(cls, *, token: str | None = None, repo_id: str | None = None, device: str = "cpu",
                 size: int = 2048, max_tokens: int = 512) -> Embedder:
        """Load the published model, downloading it (about 700 MB) the first time."""
        from .hub import resolve_resource
        for name in _FILES:
            path = resolve_resource("embeddings", filename=name, token=token, repo_id=repo_id, auto_download=True)
        return cls(path.parent, device=device, size=size, max_tokens=max_tokens)

    def _load(self):
        if self._net is None:
            missing = [name for name in _FILES if not (self.model_dir / name).is_file()]
            if missing:
                raise ResourceUnavailable(f"No {missing[0]} in {self.model_dir}. Use Embedder.from_hub().")
            try:
                import torch
                from safetensors.torch import load_file
                from tokenizers import Tokenizer
                from transformers import Qwen3Config, Qwen3Model
            except ImportError as exc:
                raise ResourceUnavailable("Install south-estonian-nltk[neural] to use Embedder.") from exc
            config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
            for name in ("auto_map", "architectures", "torch_dtype", "dtype"):
                config.pop(name, None)
            config = Qwen3Config(**config, attn_implementation="sdpa")
            with torch.device("meta"):
                last = torch.nn.Linear(config.hidden_size, SIZES[0], bias=False)
            weights = {k: v.float() for k, v in load_file(str(self.model_dir / "model.safetensors")).items()}
            last.load_state_dict({"weight": weights.pop("linear.weight")}, assign=True)
            model = Qwen3Model(config)
            model.load_state_dict({k.removeprefix("model."): v for k, v in weights.items()})
            tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
            tokenizer.no_padding()
            tokenizer.enable_truncation(self.max_tokens)
            self._net = model.to(self.device).eval(), last.to(self.device), tokenizer
        return self._net

    def encode(self, texts: str | Sequence[str], *, query: bool = False, batch_size: int = 32) -> np.ndarray:
        """Return one vector of length 1 per text, as rows. A single string gives a single vector.

        Set ``query=True`` for questions and search words, and leave it out for the texts you search in.
        """
        import numpy as np
        if isinstance(texts, str):
            return self.encode([texts], query=query)[0]
        rows = np.zeros((len(texts), self.size), dtype="float32")
        if not len(texts):
            return rows
        model, last, tokenizer = self._load()
        import torch
        ids = [e.ids for e in tokenizer.encode_batch([_PROMPTS[query] + text for text in texts])]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        with torch.inference_mode():
            for at in range(0, len(order), batch_size):
                batch = order[at:at + batch_size]
                width = len(ids[batch[-1]])
                x = torch.tensor([ids[i] + [0] * (width - len(ids[i])) for i in batch], device=self.device)
                real = torch.tensor([[j < len(ids[i]) for j in range(width)] for i in batch], device=self.device)
                # Every word sees the whole text. Qwen3 itself would only look back.
                mask = real[:, None, None, :].expand(-1, 1, width, -1)
                hidden = last(model(input_ids=x, attention_mask={"full_attention": mask},
                                    use_cache=False).last_hidden_state)
                mean = (hidden * real[..., None]).sum(1) / real.sum(1, keepdim=True)
                rows[batch] = torch.nn.functional.normalize(mean[:, :self.size], dim=-1).cpu().numpy()
        return rows

    def similarity(self, first: str, second: str) -> float:
        """Compare the meanings of two texts: about 1 for the same meaning, lower for less related ones."""
        a, b = self.encode([first, second])
        return float(a @ b)

    def search(self, query: str, documents: Sequence[str] | np.ndarray, *, top_k: int = 5) -> list[tuple[int, float]]:
        """Return (index, score) of the ``top_k`` documents nearest to ``query``, best first.

        ``documents`` are texts, or their vectors from :meth:`encode` if you search them more than once.
        """
        import numpy as np
        vectors = documents if isinstance(documents, np.ndarray) else self.encode(documents)
        if not len(vectors):
            return []
        scores = vectors @ self.encode(query, query=True)
        return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")[:top_k]]
