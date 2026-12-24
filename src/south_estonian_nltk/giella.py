from __future__ import annotations

import os
import re
import shutil
import subprocess
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .text import variety

MODEL_NAMES = {
    "analyze": "analyser-gt-norm.hfstol", "analyze_descriptive": "analyser-gt-desc.hfstol",
    "generate": "generator-gt-norm.hfstol", "hyphenate": "hyphenator-gt-desc.hfstol",
}
CG3_FILES = {
    "tokeniser": "tools/tokenisers/tokeniser-disamb-gt-desc.pmhfst",
    "disamb": "src/cg3/disambiguator.cg3",
    "functions": "src/cg3/functions.cg3",
    "dependency": "src/cg3/dependency.cg3",
}
MODEL_LANGS = ("vro", "seto", "mulgi", "tartu")

_CG3_READING_RE = re.compile(r'^\s+"([^"]+)"\s*(.*)$')
_CG3_WEIGHT_RE = re.compile(r"<W:[^>]+>")
_CG3_DEP_RE = re.compile(r"#(\d+)->(\d+)")
_CG3_FUNC_RE = re.compile(r"@[A-Za-z0-9_<>:-]+")


class ResourceUnavailable(RuntimeError):
    """A requested optional runtime, model, or feature is unavailable."""


@dataclass(frozen=True, slots=True)
class Analysis:
    lemma: str
    tags: tuple[str, ...]
    weight: float | None = None

    @property
    def pos(self) -> str | None:
        return self.tags[0] if self.tags else None

    @property
    def compound_parts(self) -> tuple[str, ...]:
        """Extract compound component lemmas if GiellaLT marked compound boundaries (`#`)."""
        raw = "+".join((self.lemma, *self.tags)) if self.tags else self.lemma
        if "#" not in raw:
            return (self.lemma,) if self.lemma else ()
        parts: list[str] = []
        for segment in raw.split("#"):
            head = segment.split("+")[0].strip()
            if head:
                parts.append(head)
        return tuple(parts) if parts else ((self.lemma,) if self.lemma else ())


@dataclass(frozen=True, slots=True)
class CG3Reading:
    lemma: str
    tags: tuple[str, ...]
    func: str | None = None
    dep_id: int | None = None
    dep_head: int | None = None

    @property
    def pos(self) -> str | None:
        return self.tags[0] if self.tags else None

    @property
    def compound_parts(self) -> tuple[str, ...]:
        if "#" not in self.lemma:
            return (self.lemma,) if self.lemma else ()
        return tuple(p for p in self.lemma.split("#") if p)


@dataclass(frozen=True, slots=True)
class CG3Token:
    form: str
    readings: tuple[CG3Reading, ...] = ()
    space_after: bool = True

    @property
    def lemma(self) -> str:
        return self.readings[0].lemma if self.readings else self.form

    @property
    def pos(self) -> str | None:
        return self.readings[0].pos if self.readings else None


def _respell(word: str, hyphenated: str) -> str:
    """Keep the letters of the word: a lexicon may answer with another apostrophe or case."""
    letters = unicodedata.normalize("NFC", word.strip())
    if len(letters) != sum(ch not in "-#" for ch in hyphenated):
        return hyphenated
    source = iter(letters)
    return "".join(ch if ch in "-#" else next(source) for ch in hyphenated)


def _default_giella() -> Giella:
    """Models from SE_GIELLA_ROOT, else from an earlier download. Never downloads by itself."""
    if os.environ.get("SE_GIELLA_ROOT"):
        return Giella.from_env()
    from .hub import resolve_resource
    try:
        return Giella(resolve_resource("giella"))
    except ResourceUnavailable as exc:
        raise ResourceUnavailable(
            "This needs the GiellaLT models. Set SE_GIELLA_ROOT, "
            "or run south_estonian_nltk.download('giella')."
        ) from exc


def syllabify(word: str, lang: str = "vro", *, giella: Giella | None = None) -> list[str]:
    """Split a word into syllables with the GiellaLT hyphenator."""
    code = variety(lang)
    return list((giella or _default_giella()).syllabify(word, code))


def hyphenate(word: str, lang: str = "vro", *, giella: Giella | None = None) -> str:
    """Return the syllables of a word joined by hyphens, using the GiellaLT hyphenator."""
    return "-".join(syllabify(word, lang, giella=giella))


class Giella:
    """Batch wrapper for local GiellaLT optimized finite-state transducers."""

    def __init__(self, root: str | Path, *, binary: str | Path | None = None, timeout: float = 30):
        self.root = Path(root).expanduser()
        self.binary = str(binary or os.environ.get("SE_HFST_LOOKUP") or shutil.which("hfst-optimized-lookup")
                          or self.root / ".tools/apertium/bin/hfst-optimized-lookup")
        self.timeout = timeout

    @classmethod
    def from_env(cls, **kwargs) -> Giella:
        root = os.environ.get("SE_GIELLA_ROOT")
        if not root:
            raise ResourceUnavailable(
                "Set SE_GIELLA_ROOT to a local GiellaLT artifacts directory, or pass a path to Giella(root)."
            )
        return cls(root, **kwargs)

    @classmethod
    def from_hub(cls, *, token: str | None = None, repo_id: str | None = None, **kwargs) -> Giella:
        from .hub import resolve_resource
        root = resolve_resource("giella", token=token, repo_id=repo_id, auto_download=True)
        return cls(root, **kwargs)

    def _model(self, tool: str, lang: str) -> Path | None:
        if lang not in MODEL_LANGS:
            return None
        filename = MODEL_NAMES[tool]
        subdir = "tools/hyphenators" if tool == "hyphenate" else "src/fst"
        candidates = (self.root / f"lang-{lang}" / subdir / filename,
                      self.root / "giella" / lang / filename, self.root / lang / filename)
        return next((p for p in candidates if p.is_file()), None)

    def _cg3_file(self, key: str, lang: str) -> Path | None:
        if lang not in MODEL_LANGS:
            return None
        rel = CG3_FILES[key]
        candidates = (
            self.root / f"lang-{lang}" / rel,
            self.root / "giella" / lang / Path(rel).name,
            self.root / lang / Path(rel).name,
        )
        return next((p for p in candidates if p.is_file()), None)

    def _zcheck_file(self, lang: str) -> Path | None:
        if lang not in ("vro", "seto", "mulgi"):
            return None
        local_name = "vro.zcheck" if lang == "vro" else "qaa.zcheck"
        candidates = (
            self.root / "giella" / lang / f"{lang}.zcheck",
            self.root / lang / f"{lang}.zcheck",
            self.root / "voikko" / "4" / f"{lang}.zcheck",
            self.root / f"lang-{lang}" / "tools" / "grammarcheckers" / local_name,
        )
        return next((p for p in candidates if p.is_file()), None)

    def _bin_path(self, name: str) -> str | None:
        env_key = f"SE_{name.upper().replace('-', '_')}"
        candidates = (
            os.environ.get(env_key),
            shutil.which(name),
            str(self.root / ".tools/apertium/bin" / name),
            str(Path(self.binary).parent / name) if self.binary else None,
        )
        for cand in candidates:
            if cand and Path(cand).is_file():
                return cand
            if cand and shutil.which(cand):
                return cand
        return None

    def capabilities(self, lang: str) -> tuple[str, ...]:
        lang = variety(lang)
        caps: list[str] = []
        if shutil.which(self.binary) or Path(self.binary).is_file():
            caps.extend(tool for tool in MODEL_NAMES if self._model(tool, lang))
        if (
            self._bin_path("hfst-tokenise")
            and self._bin_path("vislcg3")
            and self._cg3_file("tokeniser", lang)
            and self._cg3_file("disamb", lang)
        ):
            caps.append("cg3")
        if self._bin_path("divvun-checker") and self._zcheck_file(lang):
            caps.append("grammar")
        return tuple(caps)

    def _lookup(self, values: Iterable[str], lang: str, tool: str) -> dict[str, tuple[tuple[str, float | None], ...]]:
        lang = variety(lang)
        model = self._model(tool, lang)
        if model is None or not shutil.which(self.binary):
            raise ResourceUnavailable(f"{tool} is unavailable for {lang}. Configure the HFST binary and GiellaLT model.")
        original = list(dict.fromkeys(values))
        cleaned = {value: unicodedata.normalize("NFC", value.strip()) for value in original}
        if any(re.search(r"[\t\r\n\x00]", value) for value in original):
            raise ValueError("Each HFST query must fit on a single line.")
        buckets: dict[str, dict[str, float | None]] = {value: {} for value in cleaned.values() if value}
        if not buckets:
            return {value: () for value in original}
        try:
            result = subprocess.run([self.binary, "-q", str(model)], input="\n".join(buckets) + "\n",
                                    text=True, encoding="utf-8", capture_output=True,
                                    check=True, timeout=self.timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ResourceUnavailable(f"HFST {tool} failed for {lang}.") from exc
        for line in result.stdout.splitlines():
            parts = line.split("\t")
            if (len(parts) < 2 or parts[0] not in buckets or not parts[1]
                    or parts[1].endswith("+?") or (len(parts) > 2 and parts[2].strip() == "+?")):
                continue
            try:
                weight = float(parts[2]) if len(parts) > 2 else None
            except ValueError:
                weight = None
            if weight is not None and not float("-inf") < weight < float("inf"):
                continue
            targets = buckets[parts[0]]
            old = targets.get(parts[1])
            if parts[1] not in targets or (weight is not None and (old is None or weight < old)):
                targets[parts[1]] = weight
        return {value: tuple(sorted(buckets.get(key, {}).items(), key=lambda result: result[1] or 0))
                for value, key in cleaned.items()}

    def analyze(self, word: str, lang: str = "vro", *, descriptive: bool = False) -> tuple[Analysis, ...]:
        return self.analyze_many([word], lang, descriptive=descriptive)[word]

    def analyze_many(self, words: Iterable[str], lang: str = "vro", *,
                     descriptive: bool = False) -> dict[str, tuple[Analysis, ...]]:
        values = self._lookup(words, lang, "analyze_descriptive" if descriptive else "analyze")
        result = {}
        for word, readings in values.items():
            analyses = []
            for value, weight in readings:
                lemma, *tags = value.split("+")
                analyses.append(Analysis(lemma, tuple(tags), weight))
            result[word] = tuple(analyses)
        return result

    def lemmatize_many(self, words: Iterable[str], lang: str = "vro", *,
                       pos: str | None = None, descriptive: bool = False) -> dict[str, str]:
        """Return the highest-ranked lemma for each word (falling back to the surface form if OOV)."""
        analyses = self.analyze_many(words, lang, descriptive=descriptive)
        pos_upper = pos.strip().upper() if pos else None
        lemmas: dict[str, str] = {}
        for word, readings in analyses.items():
            if pos_upper is not None:
                filtered = [a for a in readings if a.pos and a.pos.upper() == pos_upper]
                chosen = filtered[0].lemma if filtered else (readings[0].lemma if readings else word)
            else:
                chosen = readings[0].lemma if readings else word
            lemmas[word] = chosen
        return lemmas

    def lemmatize(self, word: str, lang: str = "vro", *,
                  pos: str | None = None, descriptive: bool = False) -> str:
        return self.lemmatize_many([word], lang, pos=pos, descriptive=descriptive)[word]

    def generate_many(self, analyses: Iterable[str], lang: str = "vro") -> dict[str, tuple[str, ...]]:
        return {key: tuple(form for form, _ in values)
                for key, values in self._lookup(analyses, lang, "generate").items()}

    def generate(self, lemma: str, tags: str | Iterable[str], lang: str = "vro") -> tuple[str, ...]:
        suffix = tags.lstrip("+") if isinstance(tags, str) else "+".join(tags)
        if not lemma.strip() or not suffix:
            raise ValueError("Provide a lemma and its GiellaLT tags.")
        full = lemma.strip() + "+" + suffix
        return self.generate_many([full], lang)[full]

    def hyphenate(self, word: str, lang: str = "vro") -> tuple[str, ...]:
        """Ranked spellings. Hyphens mark syllable breaks and # marks compound boundaries.

        Varieties without their own hyphenator use the Võro one. Its syllable rules are
        shared by all varieties, only the list of known compounds is Võro.
        """
        return self.hyphenate_many([word], lang)[word]

    def hyphenate_many(self, words: Iterable[str], lang: str = "vro") -> dict[str, tuple[str, ...]]:
        """Hyphenate many words in one HFST call."""
        words = list(words)
        lang = variety(lang)
        source = lang if self._model("hyphenate", lang) else "vro"
        found = self._lookup(words, source, "hyphenate")
        # A word in another script has no analysis, so keep it whole.
        return {w: tuple(dict.fromkeys(_respell(w, form) for form, _ in found[w]))
                or ((w.strip(),) if w.strip() else ()) for w in words}

    def syllabify(self, word: str, lang: str = "vro") -> tuple[str, ...]:
        return self.syllabify_many([word], lang)[word]

    def syllabify_many(self, words: Iterable[str], lang: str = "vro") -> dict[str, tuple[str, ...]]:
        """Split many words into syllables in one HFST call."""
        words = list(words)
        parts = {w: [p for p in w.split("-") if p.strip()] for w in words}
        best = self.hyphenate_many({p for ps in parts.values() for p in ps}, lang)
        return {w: tuple(syl for p in ps for syl in re.split("[-#]", best[p][0]) if syl) for w, ps in parts.items()}

    def disambiguate_sentences(
        self,
        sentences: Iterable[str],
        lang: str = "vro",
        *,
        syntax: bool = True,
    ) -> list[tuple[CG3Token, ...]]:
        """Run GiellaLT `hfst-tokenise` + `vislcg3` (disamb + optional functions/dependency) for vro/seto/mulgi."""
        lang = variety(lang)
        sents = [unicodedata.normalize("NFC", s.strip()) for s in sentences]
        if not sents:
            return []
        tok_bin = self._bin_path("hfst-tokenise")
        cg3_bin = self._bin_path("vislcg3")
        tokeniser = self._cg3_file("tokeniser", lang)
        disamb = self._cg3_file("disamb", lang)
        if not (tok_bin and cg3_bin and tokeniser and disamb):
            raise ResourceUnavailable(
                f"CG3 disambiguation is unavailable for {lang}. Configure hfst-tokenise, vislcg3, and GiellaLT CG3 files."
            )

        stages: list[list[str]] = [
            [tok_bin, "-g", str(tokeniser)],
            [cg3_bin, "-g", str(disamb)],
        ]
        if syntax:
            funcs = self._cg3_file("functions", lang)
            dep = self._cg3_file("dependency", lang)
            if funcs is not None:
                stages.append([cg3_bin, "-g", str(funcs)])
            if dep is not None:
                stages.append([cg3_bin, "-g", str(dep)])

        sentinel = "§§SESDKSENTBREAK§§"
        payload = f"\n{sentinel}\n".join(sents) + "\n"
        env = os.environ.copy()
        bin_dir = str(Path(tok_bin).parent)
        env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"

        procs: list[subprocess.Popen[str]] = []
        try:
            for idx, cmd in enumerate(stages):
                stdin = subprocess.PIPE if idx == 0 else procs[-1].stdout
                proc = subprocess.Popen(
                    cmd,
                    stdin=stdin,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    env=env,
                )
                procs.append(proc)
            assert procs[0].stdin is not None
            procs[0].stdin.write(payload)
            procs[0].stdin.close()
            for proc in procs[:-1]:
                if proc.stdout is not None:
                    proc.stdout.close()
            out, err = procs[-1].communicate(timeout=self.timeout)
            for proc in procs[:-1]:
                proc.wait(timeout=self.timeout)
                if proc.stderr is not None:
                    proc.stderr.close()
            if procs[-1].returncode != 0:
                raise ResourceUnavailable(f"CG3 pipeline failed for {lang}: {err.strip()}")
        except (OSError, subprocess.SubprocessError) as exc:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
            raise ResourceUnavailable(f"CG3 pipeline failed for {lang}.") from exc

        tokens = _parse_cg3_stream(out)
        grouped: list[list[CG3Token]] = [[]]
        for tok in tokens:
            if tok.form == sentinel:
                grouped.append([])
            else:
                grouped[-1].append(tok)
        while len(grouped) < len(sents):
            grouped.append([])
        return [tuple(g) for g in grouped[: len(sents)]]

    def disambiguate(self, sentence: str, lang: str = "vro", *, syntax: bool = True) -> tuple[CG3Token, ...]:
        """Disambiguate a single sentence with GiellaLT CG3."""
        res = self.disambiguate_sentences([sentence], lang, syntax=syntax)
        return res[0] if res else ()


def _parse_cg3_stream(cg3_output: str) -> list[CG3Token]:
    """Parse CG3 stream from hfst-tokenise + vislcg3 into CG3Token objects."""
    tokens: list[CG3Token] = []
    cur_form: str | None = None
    cur_readings: list[CG3Reading] = []
    cur_space = False

    def _flush() -> None:
        nonlocal cur_form, cur_readings, cur_space
        if cur_form is not None:
            tokens.append(CG3Token(form=cur_form, readings=tuple(cur_readings), space_after=cur_space))
            cur_form = None
            cur_readings = []
            cur_space = False

    for raw_line in cg3_output.splitlines():
        if raw_line.startswith('"<') and raw_line.endswith('>"'):
            _flush()
            cur_form = raw_line[2:-2]
        elif raw_line.startswith(":"):
            if cur_form is not None and any(ch.isspace() for ch in raw_line[1:]):
                cur_space = True
        elif cur_form is not None and raw_line.startswith("\t"):
            m = _CG3_READING_RE.match(raw_line)
            if not m:
                continue
            lemma = m.group(1)
            rest = _CG3_WEIGHT_RE.sub("", m.group(2))
            dep_m = _CG3_DEP_RE.search(rest)
            dep_id = int(dep_m.group(1)) if dep_m else None
            dep_head = int(dep_m.group(2)) if dep_m else None
            # Guard against CG3 self-loop dependencies observed in Seto/Mulgi grammars
            if dep_id is not None and dep_head == dep_id:
                dep_head = None
            rest = _CG3_DEP_RE.sub("", rest)
            funcs = _CG3_FUNC_RE.findall(rest)
            func = funcs[0] if funcs else None
            rest = _CG3_FUNC_RE.sub("", rest)
            tags = tuple(t for t in rest.split() if t and t != "?" and not t.startswith("Use/") and not t.startswith("Sem/"))
            if tags:
                cur_readings.append(CG3Reading(lemma=lemma, tags=tags, func=func, dep_id=dep_id, dep_head=dep_head))
    _flush()
    return tokens
