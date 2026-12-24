from __future__ import annotations

import functools
import unicodedata
from collections.abc import Iterable

from ..text import variety

# Curated closed-class function words (conjunctions, pronouns, adpositions,
# copula/auxiliaries, negation, discourse particles, determiners/adverbs)
# grounded in Estonian/South Estonian grammar and corpus frequency lists.

_SHARED_CORE: tuple[str, ...] = (
    "a", "aga", "ei", "es", "et", "ja", "jo", "joba", "ka", "kah", "kui", "ku",
    "kõik", "ma", "mi", "midä", "midägi", "mis", "miä", "na", "ni", "nii",
    "no", "olõ", "om", "omma", "sa", "saa", "sai", "sääl", "siin", "sis",
    "sõs", "ta", "tä", "timä", "tuu", "tuud", "uma", "vai", "viil", "är",
)

STOPWORDS: dict[str, tuple[str, ...]] = {
    "vro": tuple(sorted({
        *_SHARED_CORE,
        "aigo", "aigu", "all", "alla", "alt", "egä", "eiq", "esi", "esiq",
        "ette", "iist", "iks", "inämb", "innemb", "kõgõ", "kõrraga", "kaq",
        "kel", "kelle", "kes", "kiä", "kink", "kohe", "kokko", "kon", "kost",
        "küll", "läbi", "man", "mano", "mant", "meil", "meile", "midä", "minno",
        "minul", "mu", "mul", "mullõ", "nigu", "nimä", "noq", "nuu", "nuuq",
        "nüüd", "ol'l", "oll'", "oll", "olï", "olli", "olliq", "olõ-i", "olõ-iq",
        "olõ-s", "olõma", "olõt", "olõva", "olõvat", "ommaq", "pääle", "pääl",
        "päält", "perrä", "peräst", "piä", "piät", "saa-i", "saava", "selle",
        "seo", "seod", "siääl", "sinnä", "sisse", "su", "sul", "sullõ", "täl",
        "tälle", "tedä", "teid", "teil", "teile", "ti", "tiä", "toda", "tull'",
        "tulõ", "tulõva", "tõnõ", "tõõnõ", "umbõs", "vällä", "väega", "või",
        "võiva", "ärq", "õnnõ", "üle", "üles", "ümbre", "üteh", "üten", "üts",
    })),
    "seto": tuple(sorted({
        *_SHARED_CORE,
        "all", "alla", "alt", "ar'", "ar’", "egä", "esi", "esi'", "ette", "iist",
        "ka'", "ka’", "kel", "kelle", "kes", "kiä", "koh", "kohe", "kokko",
        "kost", "kõgõ", "küll", "läbi", "man", "mano", "mant", "meil", "meile",
        "minno", "mu", "mul", "mullõ", "nigu", "nimä", "nimä'", "no", "nuu",
        "nuu'", "nüüd", "ol'l'", "oll", "oll'", "oll´", "olli", "olli'", "olli’",
        "olõ-i", "olõ-i'", "olõ-s", "olõma", "olõt", "omma'", "omma’", "pääle",
        "pääl", "päält", "perrä", "peräst", "piä", "sa'", "saava'", "selle",
        "seo", "sinnä", "siss", "sisse", "su", "sul", "täl", "tälle", "tedä",
        "teil", "ti", "toda", "tulõ", "tõnõ", "vällä", "väega", "või", "är'",
        "är’", "õks", "õnnõ", "õt", "üle", "üles", "ümbre", "üteh", "üts",
    })),
    "mulgi": tuple(sorted({
        *_SHARED_CORE,
        "all", "alla", "alt", "egä", "esi", "ette", "iki", "ikkagi", "juba",
        "kel", "kelle", "kes", "kik", "kokku", "kus", "küll", "läbi", "man",
        "manu", "mant", "mede", "meil", "meile", "mes", "mia", "mina", "minu",
        "miu", "mu", "mul", "mulle", "na", "nad", "nagu", "neid", "neil", "nõnda",
        "nüid", "nüüd", "ole", "oled", "oleme", "olen", "oleve", "oli", "olli",
        "ollive", "ollu", "oma", "omad", "pääle", "pääl", "päält", "peris",
        "perrä", "peräst", "piä", "saap", "saave", "sedä", "see", "selle", "sii",
        "sinnä", "siss", "sisse", "sõss", "su", "sul", "sulle", "tal", "talle",
        "tedä", "teie", "teil", "temä", "tulli", "tule", "tõine", "vällä", "või",
        "võive", "ärä", "üle", "üles", "ümbre", "üits",
    })),
    "tartu": tuple(sorted({
        *_SHARED_CORE,
        "all", "alla", "alt", "ee", "ega", "egä", "eij", "esi", "ess", "ette",
        "iks", "jaa", "jahh", "jälle", "kahh", "kel", "kes", "kiä", "kõgõ",
        "küll", "läbi", "man", "manu", "mia", "mina", "mm", "mu", "mul", "mull",
        "nigu", "nohh", "nuu", "nüid", "nüüd", "ol'l", "ol'li", "ole", "oli",
        "olli", "ollu", "omm", "pääle", "pääl", "päält", "perrä", "selle", "siin",
        "sinnä", "sinna", "siss", "sisse", "ss", "su", "sul", "syss", "täl",
        "tedä", "temä", "toda", "tu", "vällä", "või", "ärä", "õ", "õõ", "üle",
        "üts",
    })),
    "old_south_estonian": tuple(sorted({
        "a", "aga", "all", "alla", "ei", "enge", "ent", "erra", "es", "et", "eth",
        "ette", "ja", "jo", "ka", "kahn", "ke", "kelle", "kes", "koik", "ku",
        "kui", "kõik", "ma", "man", "mannu", "meije", "mes", "minna", "minno",
        "mis", "mitte", "mu", "mul", "neide", "neihde", "nemmad", "nemmat", "ni",
        "nii", "ninck", "nink", "no", "olla", "olle", "olli", "ollima", "om",
        "omma", "ommad", "peab", "pähle", "pääle", "pääl", "sa", "saa", "sahb",
        "sai", "se", "sedda", "seh", "selle", "sest", "sihs", "siin", "sinna",
        "sis", "sisse", "sissen", "su", "sul", "sääl", "ta", "tedda", "teije",
        "tema", "temma", "temmä", "tuu", "tälle", "uma", "vai", "viil", "wasto",
        "är", "ärra", "üle", "ülles", "ütte", "ütz",
    })),
    "lutsi": tuple(sorted({
        *_SHARED_CORE,
        "as", "egä", "esi", "ette", "iks", "joq", "kel", "kes", "kiä", "kon",
        "küll", "maha", "man", "manu", "mu", "mul", "mulle", "nī", "oļļ", "olli",
        "olliq", "olõ-i", "pääle", "pääl", "saa", "see", "sīn", "su", "sul",
        "tū", "täl", "tälle", "um", "ummaq", "vīl", "vällä", "ärq", "üle", "üts",
    })),
    "leivu": tuple(sorted({
        *_SHARED_CORE,
        "be̮t", "be̮t̀", "ende", "ka", "ku", "kui", "łas", "łas̀", "ma", "mis",
        "nu", "om", "sa", "t’ⁱèma", "tû̬", "tuu", "un", "un̄", "zes", "ze̮s̄",
        "ärq", "üts", "ütš",
    })),
    "kraasna": tuple(sorted({
        *_SHARED_CORE,
        "e͔i", "i", "mī", "minkka", "mu", "muɫ", "ni", "ńi", "noide", "nu",
        "oĺ", "oɫe͔", "om", "pääle", "ṕǟlè", "ṕǟlè", "sā", "täl̆lè", "timä",
        "tū", "um", "uoĺ", "ärˀ",
    })),
}


def _norm(token: str) -> str:
    return unicodedata.normalize("NFC", token).strip().casefold()


@functools.lru_cache(maxsize=16)
def _cached_word_set(lang_code: str) -> frozenset[str]:
    return frozenset(_norm(w) for w in STOPWORDS[lang_code])


class StopwordsReader:
    """NLTK-style reader for South Estonian stopword lists across all 8 varieties."""

    def langs(self) -> tuple[str, ...]:
        return tuple(sorted(STOPWORDS))

    def words(self, lang: str = "vro") -> list[str]:
        """Return the sorted list of stopwords for `lang`."""
        return list(STOPWORDS[variety(lang)])

    def word_set(self, lang: str = "vro") -> frozenset[str]:
        """Return a cached frozenset of normalized stopwords for fast membership tests."""
        return _cached_word_set(variety(lang))

    def is_stopword(self, word: str, lang: str = "vro") -> bool:
        return _norm(word) in self.word_set(lang)

    def remove(self, tokens: Iterable[str], lang: str = "vro") -> list[str]:
        """Filter stopwords out of an iterable of surface token strings."""
        blocked = self.word_set(lang)
        return [tok for tok in tokens if _norm(tok) not in blocked]


stopwords = StopwordsReader()
