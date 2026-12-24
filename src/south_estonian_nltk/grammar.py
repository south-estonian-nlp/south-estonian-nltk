"""Grammar checking for Võro, Seto and Mulgi.

Runs the native GiellaLT Divvun grammar checkers (``vro.zcheck``, ``seto.zcheck``,
``mulgi.zcheck`` — 27 rules for Võro and Seto, 26 for Mulgi) when ``divvun-checker``
is installed (Linux package ``divvun-gramcheck``). Without ``divvun-checker``, falls
back to a single FST-based copula agreement rule ("to be" after "I" and "you").
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass

from .giella import Giella, ResourceUnavailable, _default_giella
from .text import Span, variety

GRAMMAR_LANGS = ("vro", "seto", "mulgi")
# The first two words of a sentence.
_OPENING_PAIR = re.compile(r"(?:\A|(?<=[.!?])\s+)\s*([^\s.,!?;:]+)[ \t]+([^\s.,!?;:]+)")
_COPULA = {
    "vro": ("olõma", {"Sg1": "olõ", "Sg2": "olõt"}),
    "seto": ("olõma", {"Sg1": "olõ", "Sg2": "olõt"}),
    "mulgi": ("olema", {"Sg1": "ole", "Sg2": "olet"}),
}
# Words that can only be pronouns here. Mulgi "sa" and "sia" can also be nouns.
_PRONOUNS = {
    "vro": {"ma": "Sg1", "maq": "Sg1", "mina": "Sg1", "sa": "Sg2", "saq": "Sg2", "sina": "Sg2"},
    "seto": {"ma": "Sg1", "mina": "Sg1", "sa": "Sg2", "sina": "Sg2"},
    "mulgi": {"ma": "Sg1", "mia": "Sg1", "mina": "Sg1", "sina": "Sg2"},
}
_WRONG_PERSONS = {"Sg1": {"Sg2", "Sg3", "Pl3"}, "Sg2": {"Sg3", "Pl3"}}
_SPELLING_TAGS = re.compile(r"\+(?:Err|Use)/[^+]+")


@dataclass(frozen=True, slots=True)
class GrammarFinding:
    text: str
    span: Span
    code: str
    suggestions: tuple[str, ...] = ()
    message: str = ""


def _copula_findings(text: str, lang: str, giella: Giella) -> list[GrammarFinding]:
    pairs = [m for m in _OPENING_PAIR.finditer(text)
             if unicodedata.normalize("NFC", m[1].lower()) in _PRONOUNS[lang]]
    if not pairs:
        return []
    analyses = giella.analyze_many([m[2].lower() for m in pairs], lang)
    lemma, forms = _COPULA[lang]
    prefix = f"{lemma}+V+Act+Ind+Prs+"
    found = []
    for match in pairs:
        person = _PRONOUNS[lang][unicodedata.normalize("NFC", match[1].lower())]
        readings = {_SPELLING_TAGS.sub("", "+".join((a.lemma, *a.tags))) for a in analyses[match[2].lower()]}
        # Report only when every reading of the verb is a wrong person of "to be".
        if not readings or not all(
            r.startswith(prefix) and r.removeprefix(prefix) in _WRONG_PERSONS[person] for r in readings
        ):
            continue
        fix = forms[person]
        fix = fix.upper() if match[2].isupper() else fix.title() if match[2].istitle() else fix
        found.append(GrammarFinding(match[2], Span(*match.span(2)), "copula-agreement", (fix,)))
    return found


def _divvun_findings(text: str, output: str) -> list[GrammarFinding]:
    """Read ``divvun-checker`` output. It counts UTF-16 units from the start of each line."""
    found, cursor = [], 0
    for line in output.splitlines():
        try:
            data = json.loads(line)
            sentence = data["text"].rstrip("\n")
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            continue
        start = text.find(sentence, cursor)
        if start < 0:
            continue
        cursor = start + len(sentence)
        units = sentence.encode("utf-16-le")
        for error in data.get("errs", []):
            if not isinstance(error, list) or len(error) < 6:
                continue
            word, begin, end, code, message, suggestions = error[:6]
            begin, end = (start + len(units[: 2 * n].decode("utf-16-le", "ignore")) for n in (begin, end))
            msg = message if isinstance(message, str) and message != code else ""
            found.append(GrammarFinding(word, Span(begin, end), code, tuple(suggestions[:5]), msg))
    return found


def _divvun(text: str, lang: str, giella: Giella, *, include_spelling: bool = False) -> list[GrammarFinding] | None:
    bin_fn = getattr(giella, "_bin_path", None)
    binary = os.environ.get("SE_DIVVUN_CHECKER") or (
        bin_fn("divvun-checker") if callable(bin_fn) else shutil.which("divvun-checker")
    )
    zcheck_fn = getattr(giella, "_zcheck_file", None)
    if callable(zcheck_fn):
        model = zcheck_fn(lang)
    else:
        local_name = "vro.zcheck" if lang == "vro" else "qaa.zcheck"
        model = next(
            (p for p in (
                giella.root / "giella" / lang / f"{lang}.zcheck",
                giella.root / lang / f"{lang}.zcheck",
                giella.root / "voikko" / "4" / f"{lang}.zcheck",
                giella.root / f"lang-{lang}" / "tools" / "grammarcheckers" / local_name,
            ) if p.is_file()),
            None,
        )
    if not binary or model is None:
        return None
    variant = f"{lang}gram" if include_spelling else f"{lang}gram-nospell"
    try:
        done = subprocess.run(
            [binary, "-a", str(model), "-n", variant],
            input=text + "\n",
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ResourceUnavailable(f"divvun-checker failed for {lang}.") from exc
    return _divvun_findings(text, done.stdout)


def check_grammar(
    text: str,
    lang: str = "vro",
    *,
    giella: Giella | None = None,
    include_spelling: bool = False,
) -> tuple[GrammarFinding, ...]:
    """Return grammar findings in text order.

    Uses the native GiellaLT Divvun ``.zcheck`` archive for ``vro``, ``seto`` and
    ``mulgi`` when ``divvun-checker`` is installed (grammar-only by default; pass
    ``include_spelling=True`` to include speller alerts). Falls back to the FST
    copula-agreement check when ``divvun-checker`` or the ``.zcheck`` file is absent.
    """
    lang = variety(lang)
    if lang not in GRAMMAR_LANGS:
        raise ValueError(f"Grammar checking covers {', '.join(GRAMMAR_LANGS)}, not {lang!r}.")
    giella = giella or _default_giella()
    native = _divvun(text, lang, giella, include_spelling=include_spelling)
    found = native if native is not None else _copula_findings(text, lang, giella)
    return tuple(sorted(found, key=lambda f: (f.span.start, f.span.end)))
