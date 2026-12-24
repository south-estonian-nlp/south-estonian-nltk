from __future__ import annotations

import json
import os
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .giella import ResourceUnavailable
from .text import Span

# A word is letters plus the marks used inside South Estonian words.
_WORD = re.compile(r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f'’ʼ´`‿](?=[^\W\d_]))*['’ʼ´]?")


@dataclass(frozen=True, slots=True)
class LanguageScore:
    lang: str
    confidence: float


@dataclass(frozen=True, slots=True)
class LanguageSpan:
    lang: str
    span: Span


class LanguageClassifier:
    """Rank the languages of a text and mark which part is in which language.

    `model` is a folder with `model.bin` and `config.json`, or the path of `model.bin`.
    """

    def __init__(self, model: str | Path):
        folder = Path(model).expanduser()
        if folder.is_file():
            folder = folder.parent
        weights, config = folder / "model.bin", folder / "config.json"
        for path in (weights, config):
            if not path.is_file():
                raise ResourceUnavailable(f"Language identification model file is missing: {path}")
        try:
            import numpy as np
        except ImportError as exc:
            raise ResourceUnavailable("Install south-estonian-nltk[lid] to classify a variety.") from exc
        settings = json.loads(config.read_text(encoding="utf-8"))
        self.labels: tuple[str, ...] = tuple(settings["labels"])
        self._buckets, dim, hidden = settings["buckets"], settings["dim"], settings["hidden"]
        self._scale, self._temperature = settings["scale"], settings["temperature"]
        data, n = weights.read_bytes(), len(self.labels)
        self._pieces = np.frombuffer(data, np.int8, self._buckets * dim).reshape(self._buckets, dim)
        rest, at = np.frombuffer(data, "<f4", offset=self._buckets * dim), 0

        def take(*shape: int):
            nonlocal at
            size = int(np.prod(shape))
            at += size
            return rest[at - size:at].reshape(shape)

        self._word = take(hidden, dim), take(hidden)
        self._layers = [(step, take(hidden, hidden, 5), take(hidden)) for step in (1, 2)]
        self._tag = take(n, hidden), take(n)
        self._sentence = take(n, hidden), take(n)

    @classmethod
    def from_env(cls) -> LanguageClassifier:
        """Load the model that SE_LID_MODEL points to."""
        model = os.environ.get("SE_LID_MODEL")
        if not model:
            raise ResourceUnavailable("Set SE_LID_MODEL to the model folder, or use LanguageClassifier.from_hub().")
        return cls(model)

    @classmethod
    def from_hub(cls, *, token: str | None = None, repo_id: str | None = None) -> LanguageClassifier:
        """Load the published model, downloading it the first time."""
        from .hub import resolve_resource
        for name in ("config.json", "model.bin"):
            path = resolve_resource("lid", filename=name, token=token, repo_id=repo_id, auto_download=True)
        return cls(path)

    def _piece_ids(self, word: str) -> list[int]:
        codes = [ord(c) for c in f" {unicodedata.normalize('NFC', word).lower()} "]
        ids = []
        for i in range(len(codes) - 1):
            value = codes[i]
            for code in codes[i + 1:i + 5]:
                value = (31 * value + code) % self._buckets
                ids.append(value)
        value = 7
        for code in codes:
            value = (131 * value + code) % self._buckets
        return [*ids, value][:160]

    def _run(self, words: list[str]):
        """Return the hidden values of each word."""
        import numpy as np
        x = np.stack([self._pieces[self._piece_ids(w)].mean(0, dtype=np.float32) for w in words]) * self._scale
        weight, bias = self._word
        x = np.maximum(x @ weight.T + bias, 0)
        for step, weight, bias in self._layers:
            wide = np.pad(x, ((2 * step, 2 * step), (0, 0)))
            total = sum(wide[k * step:k * step + len(x)] @ weight[:, :, k].T for k in range(5))
            x = x + np.maximum(total + bias, 0)
        return x

    def classify(self, text: str, *, top_k: int = 4) -> tuple[LanguageScore, ...]:
        """Return the most likely languages, best first."""
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100.")
        words = _WORD.findall(text)
        if not words:
            return ()
        import numpy as np
        weight, bias = self._sentence
        scores = (self._run(words).mean(0) @ weight.T + bias) / self._temperature
        scores = np.exp(scores - scores.max())
        scores /= scores.sum()
        return tuple(LanguageScore(self.labels[i], float(scores[i])) for i in np.argsort(-scores)[:top_k])

    def classify_many(self, texts: Sequence[str], *, top_k: int = 4) -> list[tuple[LanguageScore, ...]]:
        return [self.classify(text, top_k=top_k) for text in texts]

    def spans(self, text: str, *, change_cost: float = 3.0) -> tuple[LanguageSpan, ...]:
        """Split a text where its language changes. A higher `change_cost` gives fewer, longer spans."""
        found = list(_WORD.finditer(text))
        if not found:
            return ()
        import numpy as np
        weight, bias = self._tag
        scores = self._run([m[0] for m in found]) @ weight.T + bias
        scores = scores - np.logaddexp.reduce(scores, axis=1, keepdims=True)
        best, steps = scores[0], []
        for row in scores[1:]:
            top = int(best.argmax())
            stay = best >= best[top] - change_cost
            steps.append(np.where(stay, np.arange(len(best)), top))
            best = np.where(stay, best, best[top] - change_cost) + row
        path = [int(best.argmax())]
        for step in reversed(steps):
            path.append(int(step[path[-1]]))
        result: list[LanguageSpan] = []
        for match, label in zip(found, reversed(path)):
            lang, start = self.labels[label], match.start()
            if result and result[-1].lang == lang:
                start = result.pop().span.start
            result.append(LanguageSpan(lang, Span(start, match.end())))
        return tuple(result)
