"""Machine translation with TartuNLP's SMUGRI model, run locally. Needs the ``[mt]`` extra."""
from __future__ import annotations

from pathlib import Path

from .giella import ResourceUnavailable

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
