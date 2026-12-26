"""Machine translation, run locally. Needs the ``[mt]`` or ``[neural]`` extra."""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .giella import ResourceUnavailable

_MODEL_FILES = ("config.json", "generation_config.json", "tokenizer.json", "model.safetensors")
MODELS = {"suur-vanker": "translation", "vaike-vanker": "translation-small"}
_CODES = {"et": "est_Latn", "en": "eng_Latn", "vro": "vro_Latn",
          **{lang: f"__{lang}__" for lang in
             ("seto", "mulgi", "tartu", "lutsi", "leivu", "kraasna", "old_south_estonian")}}
# The vocabulary has no curly quotation marks.
_QUOTES = str.maketrans({**dict.fromkeys("“„”«»‟", '"'), **dict.fromkeys("‘‚‛ˀʔ", "'"),
                         **dict.fromkeys("⌈⌉⌊⌋\u00ad\u200b\ufeff", "")})
_STUCK = re.compile(r"(.{1,12}?)\1{9,}")
# Some training texts are dialect transcripts, such as "tul'l'i `ruttu kodo = ja (.) lauda+päält".
_MARKS = ((re.compile(r"[`ˋ]"), ""), (re.compile(r"\s*\((?:\.|\.\.\.)\)"), ""),
          (re.compile(r"\s*=\s*"), " "), (re.compile(r"(?<=[^\W\d_])\+(?=[^\W\d_])"), ""),
          (re.compile(r"(?<=[bdfghjklmnprstvzšž])(['´’])(?=[bdfghjklmnprstvzšž]\1)", re.IGNORECASE), ""))


def _frame(piece: str) -> tuple[str, bool, bool]:
    """Give unpunctuated text a capital and a full stop, and say which were added.

    Most training pairs without them are transcripts, so the model would answer in that notation.
    Single words and very short phrases are left alone."""
    if len(piece.split()) < 3:
        return piece, False, False
    capital, stop = piece[0].islower(), piece[-1].isalnum()
    return (piece[0].upper() + piece[1:] if capital else piece) + "." * stop, capital, stop


def _unframe(text: str, capital: bool, stop: bool) -> str:
    if stop and text.endswith(".") and not text.endswith(".."):
        text = text[:-1].rstrip()
    return text[0].lower() + text[1:] if capital and text and not text[1:2].isupper() else text


def _plain(output: str, text: str) -> str:
    """Remove transcription marks from the output, except kinds that the text itself uses."""
    for mark, plain in _MARKS:
        if not mark.search(text):
            output = mark.sub(plain, output)
    return " ".join(output.split())


def _repeats(output: str, text: str) -> bool:
    """Whether the output says the same thing over and over although the text does not."""
    def most(value: str) -> int:
        words = value.split()
        return max(Counter(tuple(words[i:i + 6]) for i in range(len(words) - 5)).values(), default=0)
    return most(output) > max(3, most(text) + 1) or bool(_STUCK.search(output) and not _STUCK.search(text))


def _pack(text: str, limit: int, count: Callable[[str], int]) -> list[str]:
    """Join whole sentences while they fit in ``limit`` tokens. A longer sentence is cut between words."""
    from .text import sent_tokenize
    pieces: list[str] = []
    for sentence in sent_tokenize(text):
        parts = [sentence]
        while count(parts[-1]) > limit:
            words = parts[-1].split()
            if len(words) == 1:  # one endless word
                half = len(words[0]) // 2
                parts[-1:] = [words[0][:half], words[0][half:]]
                if count(parts[-2]) > limit:
                    raise ValueError("The text has a word that is too long to translate.")
                continue
            low, high = 1, len(words)
            while high - low > 1:
                middle = (low + high) // 2
                low, high = (middle, high) if count(" ".join(words[:middle])) <= limit else (low, middle)
            parts[-1:] = [" ".join(words[:low]), " ".join(words[low:])]
        for part in parts:
            if pieces and count(f"{pieces[-1]} {part}") <= limit:
                pieces[-1] += f" {part}"
            else:
                pieces.append(part)
    return pieces


class Translator:
    """Translate Võro, Seto and Mulgi to and from Estonian and English, or into each other.

    Also knows ``tartu``, ``lutsi``, ``leivu``, ``kraasna`` and ``old_south_estonian``, less well.
    ``model_dir`` is a folder holding Suur Vanker (1.3B) or Väike Vanker (418M); :meth:`from_hub`
    downloads them. Long texts are translated
    in pieces of whole sentences, at most ``max_tokens`` word pieces each.
    """

    def __init__(self, model_dir: str | Path, *, device: str = "cpu", max_tokens: int = 256, batch_size: int = 8):
        if not 16 <= max_tokens <= 512:
            raise ValueError("max_tokens must be from 16 to 512.")
        self.model_dir = Path(model_dir).expanduser()
        self.device, self.max_tokens, self.batch_size = device, max_tokens, batch_size
        self._net: Any = None

    @classmethod
    def from_hub(cls, model: str = "suur-vanker", *, token: str | None = None, repo_id: str | None = None,
                 device: str = "cpu", max_tokens: int = 256, batch_size: int = 8) -> Translator:
        """Load ``suur-vanker`` (2.8 GB) or the smaller, faster ``vaike-vanker`` (1 GB). Noncommercial use only."""
        from .hub import resolve_resource
        if model not in MODELS:
            raise ValueError(f"Unknown model {model!r}. Use one of {', '.join(MODELS)}.")
        for name in _MODEL_FILES:
            path = resolve_resource(MODELS[model], filename=name, token=token, repo_id=repo_id, auto_download=True)
        return cls(path.parent, device=device, max_tokens=max_tokens, batch_size=batch_size)

    def _load(self):
        if self._net is None:
            if not (self.model_dir / "model.safetensors").is_file():
                raise ResourceUnavailable(f"No translation model in {self.model_dir}. Use Translator.from_hub().")
            try:
                import torch
                from tokenizers import Tokenizer
                from transformers import M2M100ForConditionalGeneration
            except ImportError as exc:
                raise ResourceUnavailable("Install south-estonian-nltk[mt] to translate.") from exc
            tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
            tokenizer.no_padding()
            tokenizer.no_truncation()
            model = M2M100ForConditionalGeneration.from_pretrained(
                str(self.model_dir), local_files_only=True,
                dtype=torch.float32 if self.device == "cpu" else torch.float16).to(self.device).eval()
            # Suur Vanker calls Võro vro_Latn, Väike Vanker __vro__.
            langs = {lang: next(i for i in map(tokenizer.token_to_id, (code, f"__{lang}__")) if i is not None)
                     for lang, code in _CODES.items()}
            self._net = torch, tokenizer, model, langs
        return self._net

    def _ids(self, text: str) -> list[int]:
        return self._load()[1].encode(text, add_special_tokens=False).ids

    def _generate(self, pieces: list[str], source: str, target: str) -> list[tuple[str, bool]]:
        """The translation of each piece, and whether it went wrong."""
        torch, tokenizer, model, langs = self._load()
        end, pad, special = 2, 1, {0, 1, 2, *langs.values()}
        ids = [self._ids(piece) for piece in pieces]
        found: list[tuple[str, bool]] = [("", True)] * len(pieces)
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))  # similar lengths together
        for at in range(0, len(order), self.batch_size):
            batch = order[at:at + self.batch_size]
            width = len(ids[batch[0]]) + 2
            x = torch.tensor([[langs[source], *ids[i], end] + [pad] * (width - len(ids[i]) - 2) for i in batch],
                             device=self.device)
            with torch.inference_mode():
                rows = model.generate(input_ids=x, attention_mask=x.ne(pad).long(), num_beams=1, do_sample=False,
                                      forced_bos_token_id=langs[target], max_new_tokens=width * 3 // 2 + 40).tolist()
            for i, row in zip(batch, rows):
                text = tokenizer.decode([t for t in row if t not in special], skip_special_tokens=False)
                text = text.replace(" \u0301", "´")  # the tokenizer splits ´ into these two
                text = " ".join(text.replace("<unk>", " ").split())
                found[i] = text, not text or end not in row[2:] or _repeats(text, pieces[i])
        return found

    def _translate(self, pieces: list[str], source: str, target: str, depth: int = 0) -> list[str]:
        from .text import sent_tokenize
        out = []
        for piece, (text, bad) in zip(pieces, self._generate(pieces, source, target)):
            # A piece that got stuck is translated again in two halves.
            sentences = sent_tokenize(piece) if bad and depth < 4 else []
            if len(sentences) > 1:
                half = len(sentences) // 2
                text = " ".join(self._translate([" ".join(sentences[:half]), " ".join(sentences[half:])],
                                                source, target, depth + 1))
            out.append(text)
        return out

    def translate(self, text: str, source: str = "vro", target: str = "et") -> str:
        """Return the translation of ``text``. Line breaks are kept."""
        for lang in (source, target):
            if lang not in _CODES:
                raise ValueError(f"Unknown language {lang!r}. Use one of {', '.join(_CODES)}.")
        if source == target:
            raise ValueError("source and target are the same language.")
        text = re.sub(r"\[(?:---|\.\.\.)\]", " ", text).translate(_QUOTES)
        lines = [" ".join(line.split()) for line in text.splitlines()]
        packed = [_pack(line, self.max_tokens, lambda s: len(self._ids(s))) if line else [] for line in lines]
        pieces = [piece for line in packed for piece in line]
        if target in ("et", "en"):
            done = iter(self._translate(pieces, source, target))
        else:
            frames = [_frame(piece) for piece in pieces]
            found = self._translate([piece for piece, _, _ in frames], source, target)
            done = iter([_plain(_unframe(out, capital, stop), piece)
                         for out, (_, capital, stop), piece in zip(found, frames, pieces)])
        return "\n".join(" ".join(next(done) for _ in line) for line in packed).strip("\n")

REPO = "tartuNLP/m2m100_418M_smugri"  # MIT licensed
REVISION = "2d844b861f6f87161b4e4d1fbb0dde3ad1064142"
_FILES = ("config.json", "sentencepiece.bpe.model", "special_tokens_map.json",
          "tokenizer_config.json", "vocab.json", "pytorch_model.bin")
PIVOTS = ("et", "en", "fi", "ru", "hu", "lv", "no")


class SmugriTranslator:
    """Translate Võro to and from et, en, fi, ru, hu, lv and no, and Seto into those.

    ``model_dir`` is a folder holding the model; :meth:`from_hub` downloads it.
    """

    def __init__(self, model_dir: str | Path, *, device: str = "cpu"):
        self.model_dir = Path(model_dir).expanduser()
        self.device = device
        self._loaded = None

    @classmethod
    def from_hub(cls, *, device: str = "cpu") -> SmugriTranslator:
        """Download the model (about 2 GB, once) and use it."""
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ResourceUnavailable("Install south-estonian-nltk[mt] to download the model.") from exc
        return cls(snapshot_download(REPO, revision=REVISION, allow_patterns=list(_FILES)), device=device)

    def _load(self):
        if self._loaded:
            return self._loaded
        if not (self.model_dir / "config.json").is_file():
            raise ResourceUnavailable(f"No translation model in {self.model_dir}. Use SmugriTranslator.from_hub().")
        try:
            import torch
            from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
        except ImportError as exc:
            raise ResourceUnavailable("Install south-estonian-nltk[mt] to translate.") from exc
        tokenizer = M2M100Tokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        # The model was trained with four added languages after M2M100's eight reserved ids,
        # but newer Transformers versions number them right after the built-in ones.
        base = len(tokenizer.encoder) + 100 + tokenizer.num_madeup_words
        for offset, lang in enumerate(("liv", "sma", "sme", "vro")):
            token, token_id = f"__{lang}__", base + offset
            tokenizer.lang_code_to_token[lang] = token
            tokenizer.lang_code_to_id[lang] = token_id
            tokenizer.lang_token_to_id[token] = token_id
            tokenizer.id_to_lang_token[token_id] = token
        model = M2M100ForConditionalGeneration.from_pretrained(
            str(self.model_dir), local_files_only=True,
            dtype=torch.float32 if self.device == "cpu" else torch.float16,
        ).to(self.device).eval()
        self._loaded = torch, tokenizer, model
        return self._loaded

    def _generate(self, text: str, source: str, target: str) -> str:
        torch, tokenizer, model = self._load()
        tokenizer.src_lang = source
        encoded = tokenizer(text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = model.generate(**encoded, forced_bos_token_id=tokenizer.get_lang_id(target), num_beams=5,
                                 do_sample=False, forced_eos_token_id=None,
                                 max_new_tokens=max(256, encoded["input_ids"].shape[1] * 2 + 64))
        # A translation that ran out of room is redone in two halves.
        if tokenizer.eos_token_id not in out[0].tolist()[1:]:
            cut = text.rfind(" ", 0, len(text) // 2 + 1)
            if cut < 1:
                raise RuntimeError("Translation did not finish.")
            return " ".join(self._generate(part, source, target) for part in (text[:cut], text[cut + 1:]))
        return tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()

    def translate(self, text: str, source: str = "vro", target: str = "et") -> str:
        """Return the translation of ``text``."""
        allowed = (source in ("vro", "seto") and target in PIVOTS) or (source in PIVOTS and target == "vro")
        if not allowed:
            raise ValueError(f"Cannot translate {source} -> {target}. Use vro <-> {', '.join(PIVOTS)}, "
                             f"or seto -> {', '.join(PIVOTS)}.")
        text = text.strip()
        if not text:
            return ""
        # The model has no Seto of its own, so Seto is read as Võro.
        source = "vro" if source == "seto" else source
        # Long texts go through in pieces of a few sentences each.
        from .text import sent_tokenize
        pieces = [""]
        for sentence in sent_tokenize(text):
            if pieces[-1] and len(pieces[-1]) + len(sentence) > 400:
                pieces.append("")
            pieces[-1] = f"{pieces[-1]} {sentence}".strip()
        return " ".join(self._generate(piece, source, target) for piece in pieces)
