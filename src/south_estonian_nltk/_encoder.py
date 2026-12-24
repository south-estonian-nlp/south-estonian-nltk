"""The South Estonian EstRoBERTa network: tags, lemmas, trees, names, word senses and spelling.

Self-contained, so the model repository on Hugging Face ships the same file as ``encoder.py``.
Needs torch, transformers, tokenizers and safetensors.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

LANGS = {"vro": 1, "seto": 2, "mulgi": 3}  # 0: not given
_LETTERS = 12  # the lemma part also reads the last letters of the word
_SPELL_TOKEN = re.compile(r"[^\W\d_]+(?:['’´-][^\W\d_]+)*['’´]?|\S")


def apply_lemma_rule(form: str, rule: str) -> str:
    """Rules look like ``keep capital|letters to cut|ending to add``."""
    capital, cut, ending = rule.split("|", 2)
    form = form if capital == "1" else form.lower()
    return form[:max(0, len(form) - int(cut))] + ending


def best_tree(scores: list[list[float]]) -> list[int]:
    """Return the best head for each word (0 is the root), as a tree with one root.

    ``scores[d][h]`` is the score of head ``h`` for word ``d + 1``.
    """
    n = len(scores)
    table = [[-1e9] * (n + 1)] + [list(row) for row in scores]

    def solve(sc, nodes):
        best = {d: max((h for h in nodes if h != d), key=lambda h: sc[d][h]) for d in nodes if d}
        for start in best:
            path, v = [], start
            while v and v not in path:
                path.append(v)
                v = best[v]
            if not v:
                continue
            # Contract the cycle to one node, solve the rest, then open it again.
            cycle = path[path.index(v):]
            c, rest = max(nodes) + 1, [x for x in nodes if x not in cycle]
            total = sum(sc[x][best[x]] for x in cycle)
            new = {d: dict(sc[d]) if isinstance(sc[d], dict) else dict(enumerate(sc[d])) for d in nodes}
            enter, leave = {}, {}
            new[c] = {}
            for h in rest:
                x = max(cycle, key=lambda x: sc[x][h] - sc[x][best[x]])
                enter[h], new[c][h] = x, total + sc[x][h] - sc[x][best[x]]
            for d in rest:
                if d:
                    x = max(cycle, key=lambda x: sc[d][x])
                    leave[d], new[d][c] = x, sc[d][x]
            found = solve(new, [*rest, c])
            heads = {x: best[x] for x in cycle}
            h = found.pop(c)
            heads[enter[h]] = h
            for d, k in found.items():
                heads[d] = leave[d] if k == c else k
            return heads
        return best

    heads = solve(table, list(range(n + 1)))
    if sum(h == 0 for h in heads.values()) != 1:
        options = []
        for root in sorted(range(1, n + 1), key=lambda d: -table[d][0])[:4]:
            fixed = [[-1e9 if h == 0 and d != root else v for h, v in enumerate(row)] for d, row in enumerate(table)]
            options.append(solve(fixed, list(range(n + 1))))
        heads = max(options, key=lambda t: sum(table[d][h] for d, h in t.items()))
    return [heads[d] for d in range(1, n + 1)]


class _Adapted(nn.Module):
    """A linear layer with small per-task additions, of which at most one is active."""

    def __init__(self, base: nn.Linear, tasks, rank: int):
        super().__init__()
        self.base, self.active = base, None
        self.A = nn.ParameterDict({t: nn.Parameter(torch.zeros(rank, base.in_features)) for t in tasks})
        self.B = nn.ParameterDict({t: nn.Parameter(torch.zeros(base.out_features, rank)) for t in tasks})
        self.scale = 32 / rank

    def forward(self, x):
        out = self.base(x)
        if self.active:
            out = out + x @ self.A[self.active].T @ self.B[self.active].T * self.scale
        return out


class Encoder(nn.Module):
    """Load with ``Encoder.load(folder)``."""

    def __init__(self, config: dict, tokenizer):
        from transformers import XLMRobertaConfig, XLMRobertaModel
        super().__init__()
        size, labels = config["encoder"]["hidden_size"], config["labels"]
        self.config, self.tokenizer, self.labels = config, tokenizer, labels
        self._piece = {token: i for i, token in enumerate(config["pieces"])}
        self._letter = {char: i + 2 for i, char in enumerate(config["letters"])}
        self.enc = XLMRobertaModel(XLMRobertaConfig(**config["encoder"]), add_pooling_layer=False)
        self.u, self.f = nn.Linear(size, len(labels["upos"])), nn.Linear(size, len(labels["feats"]))
        self.n = nn.Linear(size, len(labels["names"]))
        self.ce = nn.Embedding(len(config["letters"]) + 2, 48, padding_idx=0)
        self.le = nn.Embedding(4, size + 48 * _LETTERS)
        self.lm = nn.Sequential(nn.Linear(size + 48 * _LETTERS, 768), nn.GELU(), nn.Identity(),
                                nn.Linear(768, len(labels["lemma"])))
        self.h, self.m, self.b = nn.Linear(size, 256), nn.Linear(size, 256), nn.Linear(256, 1)
        self.root, self.U = nn.Parameter(torch.zeros(256)), nn.Parameter(torch.zeros(256, 256))
        self.rh, self.rm_, self.rr = nn.Linear(size, 128), nn.Linear(size, 128), nn.Parameter(torch.zeros(128))
        self.r = nn.Linear(256, len(labels["deprel"]))
        self.sense = nn.Sequential(nn.Linear(size * 4, 256), nn.GELU(), nn.Linear(256, 1))
        self.fix, self.wrong = nn.Linear(size, 1), nn.Linear(size, 2)
        for layer in self.enc.encoder.layer:
            attention = layer.attention.self
            for owner, name in ((attention, "query"), (attention, "value"),
                                (layer.intermediate, "dense"), (layer.output, "dense")):
                setattr(owner, name, _Adapted(getattr(owner, name), ("sense", "spelling"), config["adapter_rank"]))

    @classmethod
    def load(cls, folder: str | Path, device: str = "cpu") -> Encoder:
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        net = cls(config, Tokenizer.from_file(str(folder / "tokenizer.json")))
        weights = load_file(str(folder / "model.safetensors"))
        net.load_state_dict({name: value.float() for name, value in weights.items()})
        return net.to(device).eval()

    # --- running the network -------------------------------------------------------------

    @property
    def device(self):
        return self.root.device

    def ids(self, text: str) -> list[int]:
        return [self._piece.get(i, 3) for i in self.tokenizer.encode(text, add_special_tokens=False).ids]

    def _run(self, rows: list[list[int]], task: str | None = None):
        for module in self.enc.modules():
            if isinstance(module, _Adapted):
                module.active = task
        width = max(map(len, rows))
        x = torch.tensor([row + [1] * (width - len(row)) for row in rows], device=self.device)
        return self.enc(input_ids=x, attention_mask=x.ne(1).long()).last_hidden_state

    # --- tags, lemmas, trees and names ---------------------------------------------------

    def _pieces(self, word: str) -> list[int]:
        return self.ids(word)[:12] or [3]

    def _parts(self, words: list[str]) -> list[list[str]]:
        """Cut a sentence that is too long for the network."""
        parts, used = [[]], 0
        for word in words:
            size = len(self._pieces(word))
            if parts[-1] and (used + size > 500 or len(parts[-1]) >= 200):
                parts.append([])
                used = 0
            parts[-1].append(word)
            used += size
        return parts

    @torch.inference_mode()
    def tag(self, sentences: list[list[str]], lang: str | None = None) -> list[list[dict]]:
        """Tag tokenised sentences. Give ``lang`` (vro, seto or mulgi): lemmas depend on it."""
        parts = [(i, part) for i, words in enumerate(sentences) if words for part in self._parts(words)]
        done = {}
        order = sorted(range(len(parts)), key=lambda k: len(parts[k][1]))
        for at in range(0, len(order), 16):
            batch = order[at:at + 16]
            for k, rows in zip(batch, self._tag([parts[k][1] for k in batch], lang), strict=True):
                done[k] = rows
        result = [[] for _ in sentences]
        for k, (i, _) in enumerate(parts):
            shift = len(result[i])
            result[i] += [{**row, "head": row["head"] and row["head"] + shift} for row in done[k]]
        return result

    def _tag(self, sentences, lang):
        rows, first = [], []
        for words in sentences:
            row, starts = [0], []
            for word in words:
                starts.append(len(row))
                row += self._pieces(word)
            rows.append([*row, 2])
            first.append(starts)
        hidden, language = self._run(rows), torch.tensor(LANGS.get(lang, 0), device=self.device)
        labels, out = self.labels, []
        for h, starts, words in zip(hidden, first, sentences, strict=True):
            h = h[starts]
            letters = torch.zeros(len(words), _LETTERS, dtype=torch.long)
            for i, word in enumerate(words):
                last = [self._letter.get(c, 1) for c in word.lower()[-_LETTERS:]]
                letters[i, _LETTERS - len(last):] = torch.tensor(last)
            lemma = torch.cat([h, self.ce(letters.to(self.device)).flatten(1)], -1) + self.le(language)
            heads = torch.cat([self.root[None], F.gelu(self.h(h))])
            arcs = F.gelu(self.m(h)) @ self.U @ heads.T + self.b(heads).T
            arcs[torch.arange(len(words)), torch.arange(1, len(words) + 1)] = -1e4
            head = best_tree(arcs.tolist())
            pair = torch.cat([torch.cat([self.rr[None], self.rh(h)])[head], self.rm_(h)], -1)
            upos = self.u(h).softmax(-1).max(-1)
            picks = [x.argmax(-1).tolist() for x in (self.f(h), self.lm(lemma), self.r(F.gelu(pair)), self.n(h))]
            out.append([
                {"form": word, "upos": labels["upos"][u], "confidence": p,
                 "lemma": word if labels["upos"][u] == "PUNCT" else apply_lemma_rule(word, labels["lemma"][k]),
                 "feats": labels["feats"][f], "head": d, "deprel": labels["deprel"][r], "name": labels["names"][e]}
                for word, u, p, f, k, d, r, e in zip(words, upos[1].tolist(), upos[0].tolist(), picks[0], picks[1],
                                                     head, picks[2], picks[3], strict=True)])
        return out

    # --- word senses ---------------------------------------------------------------------

    @torch.inference_mode()
    def sense_scores(self, text: str, start: int, end: int, lemma: str, definitions: list[str]) -> list[float]:
        """Probability of each Estonian definition for the word at ``text[start:end]``."""
        before, word, after = self.ids(text[:start])[-90:], self.ids(text[start:end]), self.ids(text[end:])[:90]
        left = [0, *before, *self.ids("«")]
        row = [*left, *word, *self.ids("»"), *after, 2, 2]
        ends = [self.ids(f"{lemma}: {d}")[:90] for d in definitions]
        scores = []
        for at in range(0, len(ends), 16):
            batch = ends[at:at + 16]
            hidden = self._run([[*row, *e, 2] for e in batch], "sense")
            u = hidden[:, len(left):len(left) + len(word)].mean(1)
            v = torch.stack([h[len(row):len(row) + len(e)].mean(0) for h, e in zip(hidden, batch, strict=True)])
            scores.append(self.sense(torch.cat([u, v, u * v, (u - v).abs()], -1)).squeeze(-1))
        return torch.cat(scores).softmax(0).tolist()

    # --- spelling ------------------------------------------------------------------------

    @torch.inference_mode()
    def misspelt(self, text: str) -> list[tuple[int, int, float]]:
        """Return (start, end, probability of being misspelt) for each token of a sentence."""
        found, groups, row, starts = list(_SPELL_TOKEN.finditer(text)), [], [0], []
        for match in found:
            pieces = self.ids(match[0])[:60] or [3]
            if len(row) + len(pieces) > 500:
                groups.append((row, starts))
                row, starts = [0], []
            starts.append(len(row))
            row = [*row, *pieces]
        if starts:
            groups.append((row, starts))
        scores = [p for row, starts in groups
                  for p in self.wrong(self._run([[*row, 2]], "spelling")[0, starts]).softmax(-1)[:, 1].tolist()]
        return [(m.start(), m.end(), p) for m, p in zip(found, scores, strict=True)]

    @torch.inference_mode()
    def rank_spellings(self, text: str, start: int, end: int, options: list[str]) -> list[float]:
        """Probability of each spelling in ``options`` at ``text[start:end]``."""
        before, after = self.ids(text[:start])[-100:], self.ids(text[end:])[:100]
        hidden = self._run([[0, *before, *self.ids(option), *after, 2] for option in options], "spelling")
        return self.fix(hidden[:, len(before) + 1]).squeeze(-1).softmax(0).tolist()
