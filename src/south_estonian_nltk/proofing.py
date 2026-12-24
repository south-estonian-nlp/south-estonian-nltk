from __future__ import annotations

import os
import re
import shutil
import subprocess
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .giella import ResourceUnavailable
from .text import variety

SPELLER_LANGS = ("vro", "seto", "mulgi")
SPELLER_FILES = {
    "vro": ("vro.zhfst", "vro-desktop.zhfst"),
    "seto": ("seto.zhfst", "qaa.zhfst", "qaa-desktop.zhfst"),
    "mulgi": ("mulgi.zhfst", "qaa.zhfst", "qaa-desktop.zhfst"),
}
_IN_LEXICON = re.compile(r'^"(.+)" is in the lexicon')
_NOT_IN_LEXICON = re.compile(r'^"(.+)" is NOT in the lexicon')
_CORRECTIONS = re.compile(r'^Corrections for "(.+)":')


@dataclass(frozen=True, slots=True)
class SpellResult:
    word: str
    correct: bool
    suggestions: tuple[str, ...] = ()


class Speller:
    """Local HFST speller wrapper (`hfst-ospell`) for Võro, Seto, and Mulgi `.zhfst` archives."""

    def __init__(self, root: str | Path, *, binary: str | Path | None = None, timeout: float = 30):
        self.root = Path(root).expanduser()
        self.binary = str(
            binary
            or os.environ.get("SE_PROOF_OSPELL")
            or shutil.which("hfst-ospell")
            or self.root / ".tools/apertium/bin/hfst-ospell"
        )
        self.timeout = timeout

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
        if not shutil.which(self.binary):
            return ()
        return tuple(lang for lang in SPELLER_LANGS if self._archive(lang) is not None)

    def check_many(self, words: Iterable[str], lang: str = "vro", *,
                   max_suggestions: int = 5) -> dict[str, SpellResult]:
        lang = variety(lang)
        archive = self._archive(lang)
        if archive is None or not shutil.which(self.binary):
            raise ResourceUnavailable(
                f"Spellchecking is unavailable for {lang}. Configure hfst-ospell and the {lang} .zhfst archive."
            )
        original = list(dict.fromkeys(words))
        cleaned = {w: unicodedata.normalize("NFC", w.strip()) for w in original}
        if any(re.search(r"[\t\r\n\x00]", w) for w in original):
            raise ValueError("Each spellcheck query must fit on a single line.")
        queries = [v for v in dict.fromkeys(cleaned.values()) if v]
        if not queries:
            return {w: SpellResult(w, True, ()) for w in original}

        try:
            proc = subprocess.run(
                [self.binary, "-S", "-n", str(max_suggestions), str(archive)],
                input="\n".join(queries) + "\n",
                text=True,
                encoding="utf-8",
                capture_output=True,
                check=True,
                timeout=self.timeout,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ResourceUnavailable(f"hfst-ospell failed for {lang}.") from exc

        parsed: dict[str, tuple[bool, list[str]]] = {}
        current_for_suggestions: str | None = None
        for line in proc.stdout.splitlines():
            m_ok = _IN_LEXICON.match(line)
            if m_ok:
                parsed[m_ok.group(1)] = (True, [])
                current_for_suggestions = None
                continue
            m_bad = _NOT_IN_LEXICON.match(line)
            if m_bad:
                parsed[m_bad.group(1)] = (False, [])
                current_for_suggestions = None
                continue
            m_corr = _CORRECTIONS.match(line)
            if m_corr:
                current_for_suggestions = m_corr.group(1)
                parsed.setdefault(current_for_suggestions, (False, []))
                continue
            if current_for_suggestions is not None and line.strip():
                parts = re.split(r"\s+", line.strip())
                if parts:
                    parsed[current_for_suggestions][1].append(parts[0])

        results: dict[str, SpellResult] = {}
        for orig, norm in cleaned.items():
            if not norm:
                results[orig] = SpellResult(orig, True, ())
            elif norm in parsed:
                ok, suggs = parsed[norm]
                results[orig] = SpellResult(orig, ok, tuple(suggs[:max_suggestions]))
            else:
                results[orig] = SpellResult(orig, False, ())
        return results

    def check(self, word: str, lang: str = "vro", *, max_suggestions: int = 5) -> SpellResult:
        return self.check_many([word], lang, max_suggestions=max_suggestions)[word]

    def is_correct(self, word: str, lang: str = "vro") -> bool:
        return self.check(word, lang, max_suggestions=1).correct

    def suggest(self, word: str, lang: str = "vro", *, max_suggestions: int = 5) -> tuple[str, ...]:
        return self.check(word, lang, max_suggestions=max_suggestions).suggestions
