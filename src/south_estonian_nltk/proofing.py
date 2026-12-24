from __future__ import annotations

import os
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ._hfst import ZhfstSpeller
from .giella import ResourceUnavailable
from .text import variety

SPELLER_LANGS = ("vro", "seto", "mulgi")
SPELLER_FILES = {
    "vro": ("vro.zhfst", "vro-desktop.zhfst"),
    "seto": ("seto.zhfst", "qaa.zhfst", "qaa-desktop.zhfst"),
    "mulgi": ("mulgi.zhfst", "qaa.zhfst", "qaa-desktop.zhfst"),
}


@dataclass(frozen=True, slots=True)
class SpellResult:
    word: str
    correct: bool
    suggestions: tuple[str, ...] = ()


class Speller:
    """Spelling checker for Võro, Seto and Mulgi, using GiellaLT's ``.zhfst`` spellers."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        self._spellers: dict[str, ZhfstSpeller] = {}

    @classmethod
    def from_env(cls, **kwargs) -> Speller:
        root = os.environ.get("SE_GIELLA_ROOT")
        if not root:
            raise ResourceUnavailable(
                "Set SE_GIELLA_ROOT to a local GiellaLT artifacts directory, or pass a path to Speller(root)."
            )
        return cls(root, **kwargs)

    @classmethod
    def from_hub(cls, *, token: str | None = None, repo_id: str | None = None, **kwargs) -> Speller:
        from .hub import resolve_resource
        root = resolve_resource("giella", token=token, repo_id=repo_id, auto_download=True)
        return cls(root, **kwargs)

    def _archive(self, lang: str) -> Path | None:
        if lang not in SPELLER_LANGS:
            return None
        for filename in SPELLER_FILES[lang]:
            for candidate in (
                self.root / f"lang-{lang}/tools/spellcheckers/{filename}",
                self.root / "spellcheckers" / lang / filename,
                self.root / "giella" / lang / filename,
                self.root / lang / filename,
            ):
                if candidate.is_file():
                    return candidate
        return None

    def langs(self) -> tuple[str, ...]:
        return tuple(lang for lang in SPELLER_LANGS if self._archive(lang) is not None)

    def check_many(self, words: Iterable[str], lang: str = "vro", *,
                   max_suggestions: int = 5) -> dict[str, SpellResult]:
        """Check words and suggest corrections for the wrong ones, best first."""
        lang = variety(lang)
        if lang not in self._spellers:
            archive = self._archive(lang)
            if archive is None:
                raise ResourceUnavailable(f"No GiellaLT speller for {lang} in {self.root}. Use Speller.from_hub().")
            self._spellers[lang] = ZhfstSpeller(archive)
        speller = self._spellers[lang]
        results = {}
        for word in dict.fromkeys(words):
            clean = unicodedata.normalize("NFC", word.strip())
            correct = not clean or speller.is_correct(clean)
            wanted = 0 if correct else max_suggestions
            found = speller.suggest(clean, wanted) if wanted > 0 else ()
            results[word] = SpellResult(word, correct, tuple(text for text, _ in found))
        return results

    def check(self, word: str, lang: str = "vro", *, max_suggestions: int = 5) -> SpellResult:
        return self.check_many([word], lang, max_suggestions=max_suggestions)[word]

    def is_correct(self, word: str, lang: str = "vro") -> bool:
        return self.check(word, lang, max_suggestions=0).correct

    def suggest(self, word: str, lang: str = "vro", *, max_suggestions: int = 5) -> tuple[str, ...]:
        return self.check(word, lang, max_suggestions=max_suggestions).suggestions
