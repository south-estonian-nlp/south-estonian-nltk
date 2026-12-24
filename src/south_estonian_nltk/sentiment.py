"""South Estonian sentiment and emotion lexicon with VADER-style rule-based scoring.

Zero external dependencies. Includes:
- Curated South Estonian sentiment & Plutchik-8 emotion lexicon across Võro (`vro`),
  Seto (`seto`), Mulgi (`mulgi`), and shared South Estonian forms.
- Automatic lexicon projection from ILI-keyed resources (`SentimentLexicon.from_wordnet`)
  and Estonian sentiment/emotion lexicons (`SentimentLexicon.from_estonian_lexicon`).
- VADER-style `SentimentAnalyzer` handling South Estonian pre-verbal negation (`ei`,
  `es`, `mitte`, ...), post-verbal clitic negation (`olõ-i`, `olõ-iq`, `olõ-s`,
  `saa-i`, `miildü-i`, ...), intensifiers (`väega`, `peris`, `hirmus`, ...),
  downtoners (`veidüq`, `natukõnõ`, `vähä`, ...), ALL-CAPS, and exclamation emphasis.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .text import span_tokenize, variety

EMOTIONS: tuple[str, ...] = (
    "joy",
    "trust",
    "fear",
    "surprise",
    "sadness",
    "disgust",
    "anger",
    "anticipation",
)
_EMOTION_SET: frozenset[str] = frozenset(EMOTIONS)

_GLOTTAL_CHARS = "'’ʼ´"
_TRAILING_GLOTTAL_RE = re.compile(r"['’ʼ´]+$")

# Pre-verbal negation words (normalized without trailing glottal markers)
_PRE_NEGATIONS: frozenset[str] = frozenset({
    "ei", "eiq", "es", "mitte", "ilma", "kunagi",
    "älä", "ärä", "äräq", "ärgu", "õi", "õiq",
    "pole", "polõ", "põle", "põlõ",
})

# Fused / non-hyphenated post-verbal negative auxiliaries
_FUSED_NEGATIONS: frozenset[str] = frozenset({
    "olõi", "olõiq", "olõs", "olei", "oles",
    "saai", "saaiq", "saas", "tiiäi", "tiiäiq",
    "tahai", "tahas", "pole", "polõ", "põle", "põlõ",
})

# Hyphenated post-verbal clitic negation: olõ-i, olõ-iq, olõ-i’, olõ-s, saa-i, tiiä-i, miildü-i
_CLITIC_NEG_RE = re.compile(
    r"^([^\W\d_]+)-(?:õi|õs|iq?|i['’ʼ´]|s)$",
    re.UNICODE | re.IGNORECASE,
)

# Intensifiers (boost magnitude)
_INTENSIFIERS: dict[str, float] = {
    "väega": 1.35,
    "vägä": 1.35,
    "väga": 1.35,
    "peris": 1.30,
    "päris": 1.30,
    "hirmus": 1.35,
    "irmus": 1.35,
    "hirmsahe": 1.35,
    "hirmsalt": 1.35,
    "kõgõ": 1.35,
    "kõige": 1.35,
    "üllä": 1.30,
    "kimmähe": 1.30,
    "kimmält": 1.30,
    "tõtõstõ": 1.30,
    "tõesti": 1.30,
    "tõestõ": 1.30,
    "üpris": 1.25,
    "tohutu": 1.40,
    "täütsa": 1.30,
    "täitsa": 1.30,
    "puhta": 1.25,
    "kõvva": 1.25,
    "kõvasti": 1.25,
    "üliväega": 1.45,
}

# Dual-use words that act as intensifiers before another sentiment word,
# but carry their own sentiment polarity when standalone.
_DUAL_INTENSIFIERS: frozenset[str] = frozenset({"hirmus", "irmus"})

# Downtoners (dampen magnitude)
_DOWNTONERS: dict[str, float] = {
    "veidüq": 0.65,
    "veidü": 0.65,
    "veidükese": 0.65,
    "veidükesõ": 0.65,
    "natukõnõ": 0.65,
    "natukõsõ": 0.65,
    "natuke": 0.65,
    "natukene": 0.65,
    "vähä": 0.65,
    "vähe": 0.65,
    "vähämb": 0.70,
    "umbõs": 0.75,
    "umbes": 0.75,
    "tsipakõnõ": 0.65,
    "tsipa": 0.65,
    "raasikõnõ": 0.65,
    "pisut": 0.65,
    "peaaigu": 0.75,
    "peaaegu": 0.75,
    "kuidagi": 0.75,
    "kuigivõrd": 0.75,
}

# Clause-breaking punctuation and contrastive conjunctions
_CLAUSE_BREAK_PUNCT: frozenset[str] = frozenset({",", ".", ";", "!", "?", ":", "—", "–"})
_CONTRASTIVE_CONJ: frozenset[str] = frozenset({"aga", "a", "ent", "kuid", "kuigi", "siiski"})

# Common South Estonian inflectional suffixes (ordered longest-first for stem stripping)
_INFLECTION_SUFFIXES: tuple[str, ...] = (
    "likult", "liku", "likkõ", "likke", "lik",
    "mõlda", "malda", "mata", "mätä",
    "stõ", "ste", "sõlt", "selt", "sõst", "sest",
    "alt", "elt", "õlt", "ilt", "ult", "ült",
    "ast", "est", "õst", "ist", "ust", "üst",
    "nuq", "nüq", "vaq", "väq", "gaq", "ldõ", "lde",
    "lt", "st", "ga", "ka", "he", "hõ", "lõ", "le",
    "da", "dä", "ta", "tä", "na", "nä", "nu", "nü",
    "va", "vä", "ma", "mä", "mi", "ti", "si", "se", "sõ",
    "sa", "sä", "at", "ät", "et", "it", "ut", "üt", "õt",
    "ad", "äd", "ed", "id", "ud", "üd", "õd",
    "aq", "äq", "eq", "iq", "uq", "üq", "õq",
    "q", "d", "t", "s", "n", "h", "l", "b", "a", "ä", "e", "i", "o", "u", "õ", "ü",
)

# Common South Estonian consonant/stem alternations (inflected stem -> lemma)
_STEM_ALTERNATIONS: dict[str, str] = {
    "kurv": "kurb",
    "kurva": "kurb",
    "arms": "armas",
    "armsa": "armas",
    "targa": "tark",
    "targ": "tark",
    "nõrga": "nõrk",
    "nõrg": "nõrk",
    "sõbra": "sõbõr",
    "sõbr": "sõbõr",
    "kalli": "kallis",
    "looda": "luutma",
    "luuda": "luutma",
    "luut": "luutma",
    "pelgä": "pelgämä",
    "pelga": "pelgama",
    "vihas": "viha",
    "vihasõ": "vihanõ",
    "vihase": "vihane",
    "illos": "illos",
    "illosa": "illos",
    "ilusa": "ilus",
    "kurvas": "kurvastama",
    "rõõmus": "rõõmus",
    "rõõmsa": "rõõmsa",
    "halva": "halv",
    "halvu": "halv",
    "tülli": "tüli",
    "hääd": "hää",
    "ääd": "ää",
    "hüväd": "hüvä",
    "hüäd": "hüä",
    "miildü": "miildümä",
    "meeldi": "meeldima",
}

# High-frequency neutral homonyms / inflected forms that must never be indexed
# into the sentiment form table (either globally or for a specific variety).
_NEUTRAL_HOMONYMS_SHARED: frozenset[str] = frozenset({
    # "kool" (school) vs "koolma" (to die)
    "kool", "kooli", "koolin", "koolih", "koolis", "koolist", "koolil",
    "koolilõ", "koolile", "kooliga", "kooliq", "koolid", "koolidõ", "koolide",
    "koolõ", "koolõn", "koolõh", "koolõst", "koolõl",
    # "tüütämä" (to work) vs "tüütä" (annoying/tiresome)
    "tüütämä", "tüütäma", "tüütäs", "tüütänü", "tüütänüq", "tüütäjä",
    "tüütäjät", "tüütäjäq", "tüütäminõ", "tüütämine", "tüütäda", "tüütäq",
    # "riide" (cloth) and "riidi" (Friday) vs "riid" (quarrel/dispute)
    "riide", "riided", "riideid", "riidest", "riidega", "riideq", "riidõ",
    "riidõst", "riidõga", "riidid", "riidi", "riidil", "riidin",
    # "hellü" / "helü" (voice/sound) vs "hell" (tender/gentle)
    "hellü", "helü", "helüq", "helün", "helüh", "helüst",
    # "õnnõ" (only/just) vs "õnn" (luck/happiness)
    "õnnõ", "onne",
    # "jälki" (again) vs "jälk" (disgusting)
    "jälki", "jälkiq", "jälkin", "jälkist",
})

# Variety-specific neutral homonyms (e.g. "jälle" = "again" in Mulgi/Seto/Estonian,
# whereas in Võro "jälle" means "disgusting").
_NEUTRAL_HOMONYMS_BY_LANG: dict[str, frozenset[str]] = {
    "mulgi": frozenset({"jälle"}),
    "seto": frozenset({"jälle"}),
    "tartu": frozenset({"jälle"}),
}

# Verb lemmas whose bare -ma/-mä stem collides with a neutral homonym
# (only explicit irregular/unambiguous verb forms are generated for these).
_AMBIGUOUS_VERB_LEMMAS: frozenset[str] = frozenset({"koolma"})

_FRONT_VOWELS: frozenset[str] = frozenset("äöüei")
_BACK_VOWELS: frozenset[str] = frozenset("aouõ")

# Hand-curated MIT consonant-gradation and irregular paradigm forms for
# curated South Estonian sentiment lemmas (exact inflected forms, zero FST dependency).
_IRREGULAR_PARADIGMS: dict[str, tuple[str, ...]] = {
    "hää": ("hääd", "hääs", "hääle", "hääll", "hääl", "hääst", "hääga", "hääq", "häie", "häid", "häist", "häile", "häämb", "häämba"),
    "hüvä": ("hüväd", "hüväs", "hüväle", "hüväst", "hüväga", "hüväq", "hüvvä", "hüvi", "hüvile", "hüvist"),
    "hüä": ("hüäd", "hüäs", "hüäle", "hüäl", "hüäst", "hüäga", "hüäq", "hüie"),
    "ää": ("ääd", "ääs", "ääle", "ääl", "ääst", "ääga", "ääq"),
    "hea": ("head", "heas", "heale", "heal", "heast", "heaga", "häid", "heade"),
    "illos": ("ilosa", "ilosat", "ilosas", "ilosast", "ilosalt", "ilosahe", "ilosaq", "ilosamb", "ilosamba", "ilosambat", "ilosaid"),
    "ilus": ("ilusa", "ilusat", "ilusas", "ilusast", "ilusalt", "ilusad", "ilusam", "ilusamb", "ilusamba", "ilusamat"),
    "armas": ("armsa", "armsat", "armsas", "armsast", "armsalt", "armsahe", "armsaq", "armsad", "armsamb", "armsamba"),
    "kallis": ("kalli", "kallist", "kallid", "kalliq", "kallile", "kallil", "kallimb", "kallimba"),
    "puhas": ("puhta", "puhtat", "puhtas", "puhtast", "puhtalt", "puhtaq", "puhtad", "puhtamb"),
    "kimmäs": ("kimmä", "kimmät", "kimmäs", "kimmäst", "kimmähe", "kimmält", "kimmäq", "kimmämb"),
    "kindel": ("kindla", "kindlat", "kindlas", "kindlast", "kindlalt", "kindlad", "kindlam"),
    "tark": ("targa", "targo", "tarku", "targas", "targast", "targalt", "targaq", "targad", "targõmb", "targemb"),
    "nõrk": ("nõrga", "nõrku", "nõrgas", "nõrgast", "nõrgalt", "nõrgaq", "nõrgad", "nõrgõmb", "nõrgemb"),
    "lämmi": ("lämmä", "lämmät", "lämmäs", "lämmäst", "lämmält", "lämmäq", "lämmämb"),
    "soe": ("sooja", "soojat", "soojas", "soojast", "soojalt", "soojad", "soojem"),
    "rõõm": ("rõõmu", "rõõmuga", "rõõmust", "rõõmun", "rõõmuh", "rõõmus", "rõõmul"),
    "rõõmus": ("rõõmsa", "rõõmsat", "rõõmsas", "rõõmsast", "rõõmsalt", "rõõmsaq", "rõõmsad", "rõõmsamb"),
    "rõõmsa": ("rõõmsat", "rõõmsas", "rõõmsast", "rõõmsalt", "rõõmsahe", "rõõmsaq", "rõõmsad", "rõõmsamb"),
    "sõbõr": ("sõbra", "sõpru", "sõbraga", "sõbrast", "sõbral", "sõbralõ", "sõbraq", "sõbrad"),
    "sõber": ("sõbra", "sõpru", "sõbraga", "sõbrast", "sõbral", "sõbrale", "sõbrad"),
    "tugõv": ("tugõva", "tugõvat", "tugõvas", "tugõvast", "tugõvalt", "tugõvaq", "tugõvamb", "tugõvamba", "tukõv"),
    "tugev": ("tugeva", "tugevat", "tugevas", "tugevast", "tugevalt", "tugevad", "tugevam", "tugevamb"),
    "parõmb": ("parõmba", "parõmbat", "parõmbas", "parõmbast", "parõmbaq", "parõmbal", "parõmbid"),
    "parem": ("parema", "paremat", "paremas", "paremast", "paremad", "paremb", "paremba"),
    "laul": ("laulu", "laulõ", "lauluga", "laulust", "laulun", "lauluh", "laulul", "laulõga", "laulda", "laulva", "laulami", "laulimi", "laulnu", "laulnuq"),
    "laulma": ("laul", "laulda", "laulva", "laulvaq", "laulami", "laulimi", "laulnu", "laulnuq", "laulsõ", "lauldi", "laulminõ"),
    "pidu": ("pido", "pito", "pidol", "pidon", "pidoh", "pidoga", "pidust", "pidul", "peo", "peol", "peost"),
    "võit": ("võidu", "võidõ", "võiduga", "võidust", "võidun", "võiduh", "võitnu", "võitsõ"),
    "võitma": ("võit", "võita", "võitsõ", "võitva", "võitnu", "võitnuq", "võidõt", "võidab"),
    "halv": ("halva", "halvu", "halvas", "halvast", "halvalt", "halvahe", "halvaq", "halvad", "halvõmb", "halvemb"),
    "alv": ("alva", "alvu", "alvas", "alvast", "alvalt", "alvad", "alvemb"),
    "halb": ("halva", "halbu", "halvas", "halvast", "halvalt", "halvad", "halvem"),
    "kurb": ("kurva", "kurvas", "kurvast", "kurvalt", "kurvahe", "kurvaq", "kurvad", "kurvamb", "kurvem"),
    "hädä": ("hädät", "hädän", "hädäh", "hädäst", "hädäga", "hädäle", "häti", "hätiga", "hätist"),
    "häda": ("hädat", "hädas", "hädast", "hädaga", "hädale", "hädad", "hädasid"),
    "sõda": ("sõa", "sõtta", "sõan", "sõah", "sõast", "sõaga", "sõal", "sõja", "sõjas", "sõjast", "sõjaga"),
    "surm": ("surma", "surman", "surmah", "surmas", "surmast", "surmani", "surmaga", "surmal"),
    "viga": ("via", "vigu", "vian", "viah", "viast", "vea", "vead", "veast", "vigane"),
    "oht": ("oho", "ohtu", "ohun", "ohuh", "ohus", "ohust", "ohuga"),
    "riid": ("riidu", "riio", "riion", "riioh", "riiuga", "riiust", "riidlemä"),
    "hell": ("hellä", "hellät", "hellält", "helläst", "hellähe", "helläq", "hella", "hellalt"),
    "tüli": ("tülü", "tülli", "tülün", "tülüh", "tülüst", "tülüga", "tülis", "tülist"),
    "murõq": ("murõ", "murõt", "murõn", "murõh", "murõst", "murõga", "murõl", "murrit"),
    "murõh": ("murõ", "murõt", "murõn", "murõh", "murõst", "murõga", "murõl", "murrit"),
    "tõtõ": ("tõõ", "tõtt", "tõõst", "tõtõstõ", "tõõga", "tõõn"),
    "õigõ": ("õigõt", "õigõs", "õigõst", "õigõhe", "õigõq", "õigõmb", "õigõmba", "õigõmbat"),
    "õige": ("õiget", "õiges", "õigest", "õigelt", "õiged", "õigem", "õigemb"),
    "pelgämä": ("pelgä", "pelgäs", "pelgävä", "pelgänü", "pelgänüq", "pelädä", "peläta", "peläs", "pelänü", "pelänüq"),
    "pelgama": ("pelga", "pelgas", "pelgab", "pelgava", "pelganu", "peljata", "pelada"),
    "kartma": ("karda", "kardab", "kardsõ", "kart", "karta", "kartva", "kartnu", "kartnuq", "kardet"),
    "naardma": ("naard", "naarda", "naardva", "naardnu", "naar", "naara", "naarva", "naariva", "naarnu", "naarnuq", "naarsõ"),
    "naerma": ("naer", "naera", "naerab", "naerda", "naerva", "naernud", "naeris"),
    "kitmä": ("kit", "kitt", "kitt'", "kitä", "kitäs", "kitvä", "kitnü", "kitnüq", "kitet", "kiteti", "kitsõ"),
    "kiitma": ("kiit", "kiidä", "kiida", "kiidab", "kiita", "kiitva", "kiitnud", "kiitis", "kiidet"),
    "hoitma": ("hoit", "hoita", "hoitva", "hoitvaq", "hoitnu", "hoitnuq", "hoitsõ", "hoid", "hoida", "hoidab", "hoidnu", "hoitu", "hoitminõ"),
    "kaitsma": ("kaits", "kaitsõ", "kaitsva", "kaitsnu", "kaitsnuq", "kaitsta", "kaitseb", "kaitsminõ"),
    "luutma": ("luut", "luuta", "luutva", "luutnu", "luutnuq", "luuda", "luudas", "luutsõ"),
    "lootma": ("loot", "loota", "lootva", "lootnud", "looda", "loodab", "lootis"),
    "uskma": ("usk", "usku", "uskva", "usknu", "usknuq", "usu", "usub", "usus", "usut"),
    "tandsma": ("tands", "tandsi", "tandsiq", "tandsõ", "tandsva", "tandsnu", "tandsnuq", "tandsminõ"),
    "ikma": ("ik", "ikk", "ikõ", "ikva", "iknu", "iknuq", "iksõ", "ikminõ"),
    "nutma": ("nut", "nuta", "nutab", "nutta", "nutva", "nutnud", "nuttis"),
    "koolma": ("koolnu", "koolnuq", "kooldi", "koolõs", "koolõva", "koolminõ"),
    "surema": ("sure", "sureb", "suri", "surnud", "surnu", "surra", "sureva"),
    "miildümä": ("miildü", "miildüs", "miildüvä", "miildünü", "miildünüq", "miildüdä"),
    "meeldima": ("meeldi", "meeldib", "meeldis", "meeldiva", "meeldinud", "meeldida"),
    "avitama": ("avita", "avitas", "avitava", "avitanu", "avitanuq", "avitada", "avitõt"),
    "aitama": ("aita", "aitab", "aitas", "aitava", "aitanud", "aidata"),
    "laitma": ("lait", "laita", "laitva", "laitnu", "laida", "laidab", "laitsõ"),
    "petmä": ("pet", "pett", "petä", "petäs", "petvä", "petnü", "petnüq", "petet", "pettä"),
    "vihkama": ("vihka", "vihkas", "vihkab", "vihkava", "vihkanu", "vihkanud", "vihata"),
    "armastama": ("armasta", "armastas", "armastab", "armastava", "armastanu", "armastanud", "armastada"),
    "rõõmustama": ("rõõmusta", "rõõmustas", "rõõmustab", "rõõmustava", "rõõmustanu", "rõõmustanud"),
    "kurvastama": ("kurvasta", "kurvastas", "kurvastab", "kurvastava", "kurvastanu", "kurvastanud"),
    "kaotama": ("kaota", "kaotas", "kaotab", "kaotava", "kaotanu", "kaotanud", "kaotada"),
    "kiusama": ("kiusa", "kiusas", "kiusab", "kiusava", "kiusanu", "kiusanud", "kiusata"),
    "sõimama": ("sõima", "sõimas", "sõimab", "sõimava", "sõimanu", "sõimanud", "sõimata"),
    "hiitümä": ("hiitü", "hiitüs", "hiitünü", "hiitünüq", "hiitüvä"),
    "ehmatama": ("ehmata", "ehmatas", "ehmatab", "ehmatanu", "ehmatanud"),
}


def _is_front_harmony(word: str) -> bool:
    for ch in reversed(word):
        if ch in _BACK_VOWELS:
            return False
        if ch in _FRONT_VOWELS:
            return True
    return False


def _generate_paradigm_forms(lemma: str) -> set[str]:
    """Generate MIT-licensed regular + irregular South Estonian inflected forms for a lemma."""
    orth = _strip_glottal(lemma)
    if not orth:
        return set()

    forms: set[str] = {orth}
    front = _is_front_harmony(orth)

    # 1. Hand-curated consonant-gradation / irregular forms
    if orth in _IRREGULAR_PARADIGMS:
        forms.update(_IRREGULAR_PARADIGMS[orth])

    # 2. Regular verb paradigm (-ma / -mä)
    if orth.endswith(("ma", "mä")) and len(orth) >= 5:
        if orth in _AMBIGUOUS_VERB_LEMMAS:
            return forms
        stem = orth[:-2]
        if len(stem) >= 3:
            forms.add(stem)
            if front:
                suffixes = ("s", "b", "vä", "väq", "nü", "nüq", "dä", "tä", "t", "dü", "tü", "mine", "minõ", "mise", "misõ", "mi", "ti", "si")
            else:
                suffixes = ("s", "b", "va", "vaq", "nu", "nuq", "da", "ta", "t", "du", "tu", "minõ", "mine", "misõ", "mise", "mi", "ti", "si")
            for suf in suffixes:
                forms.add(stem + suf)
        return forms

    # 3. Regular nominal / adjectival declension
    if len(orth) < 3:
        return forms

    if orth.endswith(("nõ", "ne")) and len(orth) >= 4:
        base = orth[:-2]
        v = "e" if orth.endswith("ne") else "õ"
        for suf in (f"s{v}", f"s{v}t", f"s{v}s", f"s{v}n", f"s{v}h", f"s{v}st", f"s{v}lt", f"s{v}ga", f"s{v}q", f"s{v}d", "st", "stõ", "ste"):
            forms.add(base + suf)
    elif orth.endswith(("us", "üs")) and len(orth) >= 4:
        v = "ü" if orth.endswith("üs") else "õ"
        for suf in ("t", "e", v, f"{v}n", f"{v}h", f"{v}st", f"{v}ga", f"{v}l", "en", "es", "est", "ega", "el", "i"):
            forms.add(orth + suf)
    elif orth.endswith("lik") and len(orth) >= 5:
        for suf in ("u", "ut", "us", "ust", "ult", "ul", "uga", "uq", "ud", "kõ", "ke"):
            forms.add(orth + suf)
    elif orth.endswith("v") and len(orth) >= 4:
        a = "ä" if front else "a"
        for suf in (a, f"{a}t", f"{a}s", f"{a}st", f"{a}lt", f"{a}q", f"{a}d", f"{a}mb", f"{a}mba", f"{a}he"):
            forms.add(orth + suf)

    # General regular case, comparative, and adverbial endings
    if front:
        gen_sufs = ("t", "d", "s", "n", "h", "l", "lt", "st", "ga", "le", "he", "q", "mb", "mbä", "ste")
    else:
        gen_sufs = ("t", "d", "s", "n", "h", "l", "lt", "st", "ga", "lõ", "hõ", "he", "q", "mb", "mba", "stõ")

    # Avoid appending bare single-letter vowel/consonant endings to short 3-letter words
    if len(orth) >= 4:
        for suf in gen_sufs:
            forms.add(orth + suf)
    else:
        for suf in ("t", "d", "st", "lt", "ga", "lõ", "le"):
            forms.add(orth + suf)

    return forms


_NEGATION_SCALAR = -0.74
_ALLCAPS_BOOST = 1.25
_EXCL_BONUS = 0.292
_VADER_ALPHA = 15.0
_POLARITY_SCALE = 4.0


def _norm_token(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip().casefold()


def _norm_orth(text: str) -> str:
    s = _norm_token(text).replace("y", "õ")
    s = _TRAILING_GLOTTAL_RE.sub("", s)
    return s


def _strip_glottal(text: str) -> str:
    s = _norm_orth(text)
    if len(s) >= 3 and s.endswith("q"):
        s = s[:-1]
    return s


def _parse_score_spec(
    spec: float | tuple[float, Sequence[str]],
) -> tuple[float, tuple[str, ...]]:
    if isinstance(spec, (int, float)):
        pol = float(spec)
        emos: tuple[str, ...] = ()
    else:
        pol = float(spec[0])
        raw_emos = spec[1] if len(spec) > 1 else ()
        emos = tuple(
            e.strip().casefold()
            for e in raw_emos
            if isinstance(e, str) and e.strip().casefold() in _EMOTION_SET
        )
    pol = max(-1.0, min(1.0, pol))
    return pol, emos


def _validate_lang(lang: str) -> str:
    if lang.strip().casefold() == "shared":
        return "shared"
    return variety(lang)


@dataclass(frozen=True, slots=True)
class SentimentEntry:
    lemma: str
    polarity: float
    emotions: tuple[str, ...] = ()
    lang: str = "shared"

    def __post_init__(self) -> None:
        if not -1.0 <= self.polarity <= 1.0:
            raise ValueError(f"polarity must be in [-1.0, 1.0], got {self.polarity!r}")
        for emo in self.emotions:
            if emo not in _EMOTION_SET:
                raise ValueError(f"Unknown emotion {emo!r}. Choose from {', '.join(EMOTIONS)}.")


@dataclass(frozen=True, slots=True)
class SentimentMatch:
    token: str
    lemma: str
    polarity: float
    adjusted_polarity: float
    emotions: tuple[str, ...]
    negated: bool = False
    intensity: float = 1.0


@dataclass(frozen=True, slots=True)
class SentimentScore:
    compound: float
    positive: float
    negative: float
    neutral: float
    label: str
    emotions: dict[str, float]
    matches: tuple[SentimentMatch, ...]
    word_count: int = 0
    net_valence_per_100w: float = 0.0
    pos_valence_per_100w: float = 0.0
    neg_valence_per_100w: float = 0.0
    mean_match_polarity: float = 0.0


# Curated South Estonian sentiment & emotion lexicon:
# (lemma, polarity, emotions, lang)
_CURATED_LEXICON: tuple[tuple[str, float, tuple[str, ...], str], ...] = (
    # --- Core positive / evaluative ---
    ("hää", 0.80, ("joy", "trust"), "shared"),
    ("hüvä", 0.80, ("joy", "trust"), "vro"),
    ("hüä", 0.80, ("joy", "trust"), "seto"),
    ("ää", 0.80, ("joy", "trust"), "mulgi"),
    ("hea", 0.75, ("joy", "trust"), "shared"),
    ("illos", 0.75, ("joy",), "vro"),
    ("ilus", 0.75, ("joy",), "mulgi"),
    ("kinä", 0.70, ("joy",), "vro"),
    ("kenä", 0.70, ("joy",), "vro"),
    ("kena", 0.70, ("joy",), "mulgi"),
    ("uhkõ", 0.65, ("joy", "trust"), "vro"),
    ("uhke", 0.65, ("joy", "trust"), "mulgi"),
    ("armas", 0.80, ("joy", "trust"), "shared"),
    ("armsa", 0.80, ("joy", "trust"), "vro"),
    ("kallis", 0.75, ("joy", "trust"), "shared"),
    ("kulla", 0.70, ("joy", "trust"), "vro"),
    ("kullakõnõ", 0.75, ("joy", "trust"), "vro"),
    ("kuku", 0.65, ("joy",), "vro"),
    ("imeline", 0.90, ("joy", "surprise"), "shared"),
    ("suurõperäline", 0.90, ("joy", "surprise"), "vro"),
    ("suurepärane", 0.90, ("joy", "surprise"), "mulgi"),
    ("vägev", 0.75, ("joy", "trust"), "shared"),
    ("tubli", 0.75, ("trust", "joy"), "shared"),
    ("väärt", 0.65, ("trust",), "shared"),
    ("parõmb", 0.65, ("joy",), "vro"),
    ("parem", 0.65, ("joy",), "mulgi"),
    ("kõgõparõmb", 0.90, ("joy", "trust"), "vro"),
    ("puhas", 0.55, ("trust",), "shared"),
    ("selge", 0.45, ("trust",), "shared"),
    ("kimmäs", 0.60, ("trust",), "vro"),
    ("kindel", 0.60, ("trust",), "mulgi"),
    ("terveq", 0.60, ("joy", "trust"), "vro"),
    ("terveh", 0.60, ("joy", "trust"), "seto"),
    ("terve", 0.60, ("joy", "trust"), "mulgi"),
    ("tugev", 0.55, ("trust",), "shared"),
    ("tugõv", 0.55, ("trust",), "vro"),
    ("julgõ", 0.65, ("trust", "anticipation"), "vro"),
    ("julge", 0.65, ("trust", "anticipation"), "mulgi"),
    ("tark", 0.65, ("trust",), "shared"),
    ("märksä", 0.60, ("trust",), "vro"),
    ("virk", 0.60, ("trust",), "shared"),
    ("hoolas", 0.60, ("trust",), "shared"),
    ("mõnus", 0.70, ("joy",), "shared"),
    ("mõnusa", 0.70, ("joy",), "vro"),
    ("maitsõv", 0.65, ("joy",), "vro"),
    ("magus", 0.55, ("joy",), "shared"),
    ("makõ", 0.55, ("joy",), "vro"),
    ("lämmi", 0.55, ("joy", "trust"), "vro"),
    ("soe", 0.50, ("joy", "trust"), "mulgi"),
    ("valgus", 0.55, ("joy", "anticipation"), "shared"),
    # --- Joy / happiness / celebration ---
    ("rõõm", 0.85, ("joy",), "shared"),
    ("rõõmsa", 0.85, ("joy",), "vro"),
    ("rõõmus", 0.85, ("joy",), "mulgi"),
    ("rõõmustama", 0.85, ("joy",), "shared"),
    ("ilo", 0.80, ("joy",), "vro"),
    ("ilolinõ", 0.80, ("joy",), "vro"),
    ("iloline", 0.80, ("joy",), "seto"),
    ("lust", 0.75, ("joy",), "shared"),
    ("lustilinõ", 0.75, ("joy",), "vro"),
    ("õnn", 0.85, ("joy", "anticipation"), "shared"),
    ("õnnõlik", 0.85, ("joy",), "vro"),
    ("õnnõlinõ", 0.85, ("joy",), "vro"),
    ("õnnelik", 0.85, ("joy",), "mulgi"),
    ("naardma", 0.70, ("joy",), "vro"),
    ("naerma", 0.70, ("joy",), "mulgi"),
    ("naarulinõ", 0.70, ("joy",), "vro"),
    ("pidu", 0.65, ("joy", "anticipation"), "shared"),
    ("laul", 0.50, ("joy",), "shared"),
    ("laulma", 0.55, ("joy",), "shared"),
    ("tandsma", 0.60, ("joy",), "vro"),
    ("võit", 0.80, ("joy", "anticipation"), "shared"),
    ("võitma", 0.75, ("joy",), "shared"),
    ("edu", 0.75, ("joy", "anticipation"), "shared"),
    ("edukas", 0.75, ("joy", "trust"), "shared"),
    ("huvitav", 0.65, ("anticipation", "joy"), "shared"),
    ("põnõv", 0.70, ("anticipation", "surprise"), "vro"),
    ("põnev", 0.70, ("anticipation", "surprise"), "mulgi"),
    ("miildümä", 0.75, ("joy", "trust"), "vro"),
    ("meeldima", 0.75, ("joy", "trust"), "mulgi"),
    # --- Love / trust / kindness / peace / gratitude ---
    ("armastus", 0.90, ("joy", "trust"), "shared"),
    ("armastama", 0.90, ("joy", "trust"), "shared"),
    ("armama", 0.85, ("joy", "trust"), "seto"),
    ("hoitma", 0.65, ("trust",), "vro"),
    ("hell", 0.70, ("joy", "trust"), "shared"),
    ("õrn", 0.65, ("joy", "trust"), "shared"),
    ("lahkõ", 0.75, ("trust", "joy"), "vro"),
    ("lahke", 0.75, ("trust", "joy"), "mulgi"),
    ("lahma", 0.70, ("trust", "joy"), "mulgi"),
    ("armulinõ", 0.70, ("trust", "joy"), "vro"),
    ("helde", 0.75, ("trust", "joy"), "shared"),
    ("sõbõr", 0.75, ("trust", "joy"), "vro"),
    ("sõber", 0.75, ("trust", "joy"), "mulgi"),
    ("sõbralik", 0.80, ("trust", "joy"), "shared"),
    ("truuk", 0.75, ("trust", "joy"), "seto"),
    ("truu", 0.75, ("trust",), "shared"),
    ("aus", 0.75, ("trust",), "shared"),
    ("ausa", 0.75, ("trust",), "vro"),
    ("tseesna", 0.70, ("trust",), "seto"),
    ("õigõ", 0.55, ("trust",), "vro"),
    ("õige", 0.55, ("trust",), "mulgi"),
    ("tõtõ", 0.55, ("trust",), "vro"),
    ("tõtõlinõ", 0.65, ("trust",), "vro"),
    ("usaldus", 0.80, ("trust",), "shared"),
    ("usaldama", 0.80, ("trust",), "shared"),
    ("uskma", 0.60, ("trust",), "shared"),
    ("rahu", 0.70, ("trust", "joy"), "shared"),
    ("rahulik", 0.70, ("trust",), "shared"),
    ("teno", 0.75, ("trust", "joy"), "vro"),
    ("tenolik", 0.75, ("trust", "joy"), "vro"),
    ("tehnüs", 0.75, ("trust", "joy"), "vro"),
    ("tänu", 0.75, ("trust", "joy"), "mulgi"),
    ("tänulik", 0.75, ("trust", "joy"), "mulgi"),
    ("kitmä", 0.70, ("trust", "joy"), "vro"),
    ("kiitma", 0.70, ("trust", "joy"), "mulgi"),
    ("avitama", 0.70, ("trust",), "vro"),
    ("aitama", 0.70, ("trust",), "mulgi"),
    ("abi", 0.60, ("trust",), "shared"),
    ("kaitsma", 0.60, ("trust",), "shared"),
    # --- Anticipation / hope / surprise ---
    ("luutus", 0.70, ("anticipation", "trust"), "vro"),
    ("luutma", 0.65, ("anticipation", "trust"), "vro"),
    ("lootus", 0.70, ("anticipation", "trust"), "mulgi"),
    ("lootma", 0.65, ("anticipation", "trust"), "mulgi"),
    ("uutmine", 0.45, ("anticipation",), "vro"),
    ("ootus", 0.45, ("anticipation",), "mulgi"),
    ("imehüs", 0.60, ("surprise",), "vro"),
    ("imehtüs", 0.60, ("surprise",), "vro"),
    ("imehtämä", 0.55, ("surprise",), "vro"),
    ("üllätüs", 0.60, ("surprise", "joy"), "vro"),
    ("üllatus", 0.60, ("surprise", "joy"), "mulgi"),
    ("üllätämä", 0.55, ("surprise",), "vro"),
    ("üllatama", 0.55, ("surprise",), "mulgi"),
    # --- Core negative / evaluative ---
    ("halv", -0.80, ("disgust", "sadness"), "shared"),
    ("alv", -0.80, ("disgust", "sadness"), "mulgi"),
    ("halb", -0.80, ("disgust", "sadness"), "mulgi"),
    ("paha", -0.75, ("disgust", "sadness"), "shared"),
    ("kehv", -0.65, ("sadness",), "shared"),
    ("kehvä", -0.65, ("sadness",), "vro"),
    ("vilets", -0.75, ("sadness", "disgust"), "shared"),
    ("sant", -0.70, ("sadness", "disgust"), "shared"),
    ("hõel", -0.85, ("anger", "disgust"), "vro"),
    ("õel", -0.85, ("anger", "disgust"), "mulgi"),
    ("nõrk", -0.55, ("sadness",), "shared"),
    ("laisk", -0.55, ("disgust",), "shared"),
    ("kitsi", -0.55, ("disgust",), "shared"),
    ("igäv", -0.55, ("sadness",), "vro"),
    ("igav", -0.55, ("sadness",), "mulgi"),
    ("tüütä", -0.60, ("anger", "disgust"), "vro"),
    ("väsünüq", -0.55, ("sadness",), "vro"),
    ("väsünü", -0.55, ("sadness",), "vro"),
    ("väsinu", -0.55, ("sadness",), "mulgi"),
    ("väsinud", -0.55, ("sadness",), "mulgi"),
    ("rumal", -0.65, ("disgust",), "shared"),
    ("loll", -0.70, ("disgust", "anger"), "shared"),
    ("ull", -0.65, ("disgust",), "shared"),
    ("noll", -0.65, ("disgust",), "mulgi"),
    ("holdo", -0.60, ("disgust",), "seto"),
    ("võlss", -0.75, ("disgust", "anger"), "vro"),
    ("valelik", -0.75, ("disgust", "anger"), "shared"),
    ("pettüs", -0.80, ("anger", "sadness", "disgust"), "vro"),
    ("pettus", -0.80, ("anger", "sadness", "disgust"), "mulgi"),
    ("petmä", -0.75, ("anger", "disgust"), "vro"),
    ("kaotus", -0.75, ("sadness",), "shared"),
    ("kaotama", -0.70, ("sadness",), "shared"),
    ("viga", -0.60, ("sadness",), "shared"),
    ("eksitüs", -0.55, ("sadness",), "vro"),
    ("eksitus", -0.55, ("sadness",), "mulgi"),
    ("katki", -0.55, ("sadness",), "shared"),
    ("pümme", -0.45, ("fear", "sadness"), "vro"),
    ("raskõ", -0.55, ("sadness",), "vro"),
    ("raske", -0.55, ("sadness",), "mulgi"),
    # --- Sadness / grief / pain / illness / worry ---
    ("kurb", -0.80, ("sadness",), "shared"),
    ("kurvaline", -0.80, ("sadness",), "seto"),
    ("kurvastama", -0.80, ("sadness",), "shared"),
    ("kurbus", -0.80, ("sadness",), "shared"),
    ("hallõ", -0.75, ("sadness",), "vro"),
    ("ikma", -0.75, ("sadness",), "vro"),
    ("ikunõ", -0.70, ("sadness",), "vro"),
    ("nutma", -0.75, ("sadness",), "mulgi"),
    ("ervama", -0.75, ("sadness",), "seto"),
    ("lein", -0.85, ("sadness",), "shared"),
    ("leinänõ", -0.80, ("sadness",), "vro"),
    ("õnnõdu", -0.85, ("sadness",), "vro"),
    ("õnnõldu", -0.85, ("sadness",), "seto"),
    ("õnnetu", -0.85, ("sadness",), "mulgi"),
    ("õnnõtus", -0.85, ("sadness", "fear"), "vro"),
    ("õnnetus", -0.85, ("sadness", "fear"), "mulgi"),
    ("murõq", -0.70, ("sadness", "fear"), "vro"),
    ("murõh", -0.70, ("sadness", "fear"), "seto"),
    ("mure", -0.70, ("sadness", "fear"), "mulgi"),
    ("murõlik", -0.70, ("sadness", "fear"), "vro"),
    ("murelik", -0.70, ("sadness", "fear"), "mulgi"),
    ("valu", -0.80, ("sadness", "fear"), "shared"),
    ("halu", -0.80, ("sadness", "fear"), "seto"),
    ("valus", -0.75, ("sadness",), "shared"),
    ("haluss", -0.75, ("sadness",), "seto"),
    ("haigõ", -0.70, ("sadness", "fear"), "vro"),
    ("aige", -0.70, ("sadness", "fear"), "mulgi"),
    ("haige", -0.70, ("sadness", "fear"), "mulgi"),
    ("haigus", -0.75, ("sadness", "fear"), "shared"),
    ("aigus", -0.75, ("sadness", "fear"), "mulgi"),
    ("tõbinõ", -0.70, ("sadness",), "vro"),
    ("vaev", -0.70, ("sadness",), "shared"),
    ("vaiv", -0.70, ("sadness",), "vro"),
    ("vaivanõ", -0.70, ("sadness",), "vro"),
    ("hädä", -0.75, ("sadness", "fear"), "vro"),
    ("äda", -0.75, ("sadness", "fear"), "mulgi"),
    ("häda", -0.75, ("sadness", "fear"), "mulgi"),
    ("kah'o", -0.65, ("sadness",), "vro"),
    ("kahjo", -0.65, ("sadness",), "vro"),
    ("kahju", -0.65, ("sadness",), "mulgi"),
    ("kahetsus", -0.65, ("sadness",), "shared"),
    ("kahetsema", -0.65, ("sadness",), "shared"),
    ("häbü", -0.70, ("sadness", "disgust"), "vro"),
    ("häpe", -0.70, ("sadness", "disgust"), "vro"),
    ("äbi", -0.70, ("sadness", "disgust"), "mulgi"),
    ("häbi", -0.70, ("sadness", "disgust"), "mulgi"),
    ("surm", -0.90, ("sadness", "fear"), "shared"),
    ("koolma", -0.85, ("sadness", "fear"), "vro"),
    ("surema", -0.85, ("sadness", "fear"), "mulgi"),
    # --- Anger / hostility / conflict ---
    ("viha", -0.85, ("anger",), "shared"),
    ("vihanõ", -0.85, ("anger",), "vro"),
    ("vihane", -0.85, ("anger",), "mulgi"),
    ("vihahus", -0.85, ("anger",), "vro"),
    ("vihkama", -0.90, ("anger", "disgust"), "shared"),
    ("vihalanõ", -0.85, ("anger",), "vro"),
    ("kuri", -0.80, ("anger", "fear"), "shared"),
    ("arsk", -0.80, ("anger",), "mulgi"),
    ("tikõ", -0.80, ("anger",), "vro"),
    ("tige", -0.80, ("anger",), "mulgi"),
    ("pahanuq", -0.70, ("anger",), "vro"),
    ("pahane", -0.70, ("anger",), "mulgi"),
    ("vainlanõ", -0.80, ("anger", "fear"), "vro"),
    ("vaenlane", -0.80, ("anger", "fear"), "mulgi"),
    ("vaenulik", -0.80, ("anger", "fear"), "shared"),
    ("kius", -0.70, ("anger",), "shared"),
    ("kiusama", -0.75, ("anger",), "shared"),
    ("tüli", -0.75, ("anger",), "shared"),
    ("riid", -0.75, ("anger",), "shared"),
    ("sõda", -0.90, ("anger", "fear", "sadness"), "shared"),
    ("karm", -0.60, ("anger", "fear"), "shared"),
    ("julm", -0.85, ("anger", "fear", "disgust"), "shared"),
    ("laitma", -0.65, ("anger", "disgust"), "shared"),
    ("sõimama", -0.80, ("anger",), "shared"),
    # --- Fear / shock / dread ---
    ("hirm", -0.80, ("fear",), "shared"),
    ("irm", -0.80, ("fear",), "mulgi"),
    ("hirmus", -0.80, ("fear", "disgust"), "shared"),
    ("irmus", -0.80, ("fear", "disgust"), "mulgi"),
    ("hirmsa", -0.80, ("fear", "disgust"), "vro"),
    ("pelg", -0.75, ("fear",), "vro"),
    ("pelgüs", -0.75, ("fear",), "vro"),
    ("pelgämä", -0.75, ("fear",), "vro"),
    ("pelgama", -0.75, ("fear",), "mulgi"),
    ("kartma", -0.75, ("fear",), "mulgi"),
    ("kartus", -0.75, ("fear",), "shared"),
    ("arg", -0.55, ("fear",), "shared"),
    ("hiitümä", -0.65, ("fear", "surprise"), "vro"),
    ("hiitümine", -0.65, ("fear", "surprise"), "vro"),
    ("ehmatama", -0.60, ("fear", "surprise"), "mulgi"),
    ("õudnõ", -0.85, ("fear", "disgust"), "vro"),
    ("õudne", -0.85, ("fear", "disgust"), "mulgi"),
    ("jubõ", -0.85, ("fear", "disgust"), "vro"),
    ("jube", -0.85, ("fear", "disgust"), "mulgi"),
    ("oht", -0.75, ("fear",), "shared"),
    ("ohtlik", -0.75, ("fear",), "shared"),
    # --- Disgust / ugliness ---
    ("vastik", -0.85, ("disgust",), "shared"),
    ("vastikine", -0.85, ("disgust",), "mulgi"),
    ("vastamiilt", -0.75, ("disgust",), "vro"),
    ("jälle", -0.85, ("disgust",), "vro"),
    ("jäledü", -0.85, ("disgust",), "vro"),
    ("jälk", -0.85, ("disgust",), "mulgi"),
    ("kole", -0.75, ("disgust", "fear"), "shared"),
    ("kolõ", -0.75, ("disgust", "fear"), "vro"),
    ("armõdu", -0.80, ("disgust", "fear"), "vro"),
    ("räpäts", -0.75, ("disgust",), "vro"),
    ("räpane", -0.75, ("disgust",), "mulgi"),
    ("mõro", -0.60, ("disgust", "sadness"), "vro"),
    ("mõru", -0.60, ("disgust", "sadness"), "mulgi"),
    ("hais", -0.65, ("disgust",), "shared"),
    ("haisama", -0.65, ("disgust",), "shared"),
    ("mädä", -0.75, ("disgust",), "vro"),
    ("mäda", -0.75, ("disgust",), "mulgi"),
    ("ropp", -0.75, ("disgust",), "shared"),
)


class SentimentLexicon:
    """South Estonian sentiment & emotion lexicon with MIT paradigm-expanded exact lookup."""

    def __init__(self, entries: Iterable[SentimentEntry] = (), *, default_lang: str = "vro") -> None:
        self.default_lang = _validate_lang(default_lang)
        # (lang, norm_key) -> SentimentEntry
        self._exact: dict[tuple[str, str], SentimentEntry] = {}
        # (lang, orth_key) -> SentimentEntry
        self._orth: dict[tuple[str, str], SentimentEntry] = {}
        # (lang, inflected_form) -> SentimentEntry (pre-expanded MIT paradigm table)
        self._forms: dict[tuple[str, str], SentimentEntry] = {}
        # All known languages in this lexicon
        self._langs: set[str] = set()
        self.extend(entries)

    def add(self, entry: SentimentEntry) -> None:
        lang = _validate_lang(entry.lang)
        if lang != entry.lang:
            entry = SentimentEntry(entry.lemma, entry.polarity, entry.emotions, lang)
        self._langs.add(lang)
        exact_key = _norm_token(entry.lemma)
        orth_key = _strip_glottal(entry.lemma)
        self._exact[(lang, exact_key)] = entry
        self._orth[(lang, orth_key)] = entry
        for form in _generate_paradigm_forms(entry.lemma):
            if form in _NEUTRAL_HOMONYMS_SHARED:
                continue
            self._forms.setdefault((lang, form), entry)

    def extend(self, entries: Iterable[SentimentEntry]) -> None:
        for entry in entries:
            self.add(entry)

    def __len__(self) -> int:
        return len(self._exact)

    def __contains__(self, token_or_lemma: str) -> bool:
        return self.lookup(token_or_lemma, lang=self.default_lang) is not None

    def entries(self, lang: str | None = None) -> tuple[SentimentEntry, ...]:
        if lang is None:
            return tuple(self._exact.values())
        code = _validate_lang(lang)
        return tuple(e for (l, _), e in self._exact.items() if l == code)

    def _lang_order(self, lang: str) -> list[str]:
        code = _validate_lang(lang)
        order = [code]
        if "shared" not in order:
            order.append("shared")
        for other in sorted(self._langs):
            if other not in order:
                order.append(other)
        return order

    def _lookup_key(self, index: dict[tuple[str, str], SentimentEntry], key: str, order: Sequence[str]) -> SentimentEntry | None:
        for l in order:
            hit = index.get((l, key))
            if hit is not None:
                return hit
        return None

    def lookup(
        self,
        token_or_lemma: str,
        lang: str | None = None,
        *,
        allow_stemming: bool = True,
    ) -> SentimentEntry | None:
        """Look up a surface token or lemma using exact, orthographic, and paradigm-table matching."""
        if not token_or_lemma or not token_or_lemma.strip():
            return None
        lang_code = _validate_lang(lang or self.default_lang)
        order = self._lang_order(lang_code)
        exact = _norm_token(token_or_lemma)
        orth = _strip_glottal(token_or_lemma)

        # Reject known high-frequency neutral homonyms
        if exact in _NEUTRAL_HOMONYMS_SHARED or orth in _NEUTRAL_HOMONYMS_SHARED:
            return None
        lang_exclusions = _NEUTRAL_HOMONYMS_BY_LANG.get(lang_code)
        if lang_exclusions and (exact in lang_exclusions or orth in lang_exclusions):
            return None

        # 1. Exact lemma match
        hit = self._lookup_key(self._exact, exact, order)
        if hit is not None:
            return hit

        # 2. Normalized orthography (glottal stops, y -> õ)
        if orth:
            hit = self._lookup_key(self._orth, orth, order)
            if hit is not None:
                return hit

            # 3. Pre-expanded MIT paradigm table (O(1) exact inflected form lookup; no runtime suffix stripping)
            if allow_stemming:
                hit = self._lookup_key(self._forms, orth, order)
                if hit is not None:
                    return hit

        return None

    @classmethod
    def default(cls, lang: str = "vro") -> SentimentLexicon:
        """Load the built-in curated South Estonian sentiment & emotion lexicon."""
        code = _validate_lang(lang)
        return cls(
            (
                SentimentEntry(lemma=lemma, polarity=pol, emotions=emos, lang=entry_lang)
                for lemma, pol, emos, entry_lang in _CURATED_LEXICON
            ),
            default_lang=code,
        )

    @classmethod
    def from_wordnet(
        cls,
        wordnet_reader,
        ili_scores: Mapping[str, float | tuple[float, Sequence[str]]],
        *,
        lang: str | None = None,
    ) -> SentimentLexicon:
        """Project ILI-keyed sentiment/emotion scores (e.g. SentiWordNet / NRC) onto LE-WordNet synsets."""
        target_lang = variety(lang) if lang is not None else None
        # (synset_lang, lemma) -> [polarities, set_of_emotions]
        buckets: dict[tuple[str, str], tuple[list[float], set[str]]] = {}

        for ili, spec in ili_scores.items():
            pol, emos = _parse_score_spec(spec)
            for synset in wordnet_reader.by_ili(ili, lang=target_lang):
                for lemma_name in synset.lemma_names():
                    key = (synset.lang, lemma_name)
                    if key not in buckets:
                        buckets[key] = ([], set())
                    buckets[key][0].append(pol)
                    buckets[key][1].update(emos)

        entries = [
            SentimentEntry(
                lemma=lemma_name,
                polarity=round(sum(pols) / len(pols), 4),
                emotions=tuple(e for e in EMOTIONS if e in emo_set),
                lang=syn_lang,
            )
            for (syn_lang, lemma_name), (pols, emo_set) in buckets.items()
        ]
        return cls(entries, default_lang=target_lang or "vro")

    @classmethod
    def from_estonian_lexicon(
        cls,
        et_scores: Mapping[str, float | tuple[float, Sequence[str]]],
        *,
        dictionary,
        lang: str = "vro",
    ) -> SentimentLexicon:
        """Project Estonian sentiment/emotion scores onto South Estonian via a DictionaryReader."""
        lang_code = variety(lang)
        buckets: dict[str, tuple[list[float], set[str]]] = {}

        for et_lemma, spec in et_scores.items():
            et_key = _norm_token(et_lemma)
            if not et_key:
                continue
            pol, emos = _parse_score_spec(spec)
            candidates: set[str] = set()

            for cog in dictionary.cognates(et_lemma, lang=lang_code):
                hw = cog.headword.strip()
                if hw:
                    candidates.add(hw)
            for entry in dictionary.search_definitions(et_lemma, lang=lang_code, target_lang="et", limit=25):
                # Require exact gloss match inside semicolon/comma-separated Estonian definitions
                for defn in entry.definitions:
                    if defn.target_lang != "et":
                        continue
                    glosses = [g.strip().casefold() for g in re.split(r"[;,]", defn.text)]
                    if et_key in glosses:
                        hw = entry.headword.strip()
                        if hw:
                            candidates.add(hw)
                        break

            for cand in candidates:
                if cand not in buckets:
                    buckets[cand] = ([], set())
                buckets[cand][0].append(pol)
                buckets[cand][1].update(emos)

        entries = [
            SentimentEntry(
                lemma=se_lemma,
                polarity=round(sum(pols) / len(pols), 4),
                emotions=tuple(e for e in EMOTIONS if e in emo_set),
                lang=lang_code,
            )
            for se_lemma, (pols, emo_set) in buckets.items()
        ]
        return cls(entries, default_lang=lang_code)


def _is_negation_token(raw_token: str) -> tuple[bool, str | None]:
    """Return `(is_negation, clitic_base_stem)` for a South Estonian word token."""
    orth = _norm_orth(raw_token)
    if orth in _PRE_NEGATIONS or orth in _FUSED_NEGATIONS:
        return True, None
    m = _CLITIC_NEG_RE.match(_norm_token(raw_token))
    if m:
        return True, m.group(1)
    return False, None


class SentimentAnalyzer:
    """VADER-style rule-based sentiment & emotion analyzer for South Estonian."""

    def __init__(
        self,
        lexicon: SentimentLexicon | None = None,
        lang: str = "vro",
        giella=None,
        lemma_cache: Mapping[str, str] | None = None,
    ) -> None:
        self.lang = variety(lang)
        self.lexicon = lexicon if lexicon is not None else SentimentLexicon.default(self.lang)
        self.giella = giella
        self._lemma_cache: dict[tuple[str, str], str] = {}
        if lemma_cache:
            for form, lemma in lemma_cache.items():
                key = _norm_token(form)
                if key and lemma:
                    self._lemma_cache[(self.lang, key)] = lemma

    def _lemmatize_tokens(self, words: Sequence[str], lang_code: str) -> dict[str, str]:
        if not words:
            return {}
        if self.giella is None and not self._lemma_cache:
            return {}

        result: dict[str, str] = {}
        missing: list[str] = []
        seen_missing: set[str] = set()

        for w in words:
            norm = _norm_token(w)
            cached = self._lemma_cache.get((lang_code, norm))
            if cached is not None:
                if cached:
                    result[w] = cached
            elif self.giella is not None and norm not in seen_missing:
                seen_missing.add(norm)
                missing.append(w)

        if missing and self.giella is not None:
            try:
                fetched = self.giella.lemmatize_many(missing, lang_code)
            except Exception:  # noqa: BLE001 - lemmas are optional
                fetched = {}
            for w in missing:
                norm = _norm_token(w)
                lem = fetched.get(w, "")
                self._lemma_cache[(lang_code, norm)] = lem
            for w in words:
                if w not in result:
                    lem = self._lemma_cache.get((lang_code, _norm_token(w)), "")
                    if lem:
                        result[w] = lem
        return result

    def _lookup_entry(self, token_text: str, lemma_map: Mapping[str, str], lang_code: str) -> SentimentEntry | None:
        lem = lemma_map.get(token_text)
        if lem:
            # Trust morphological lemmatizer output without heuristic suffix stripping
            hit = self.lexicon.lookup(lem, lang=lang_code, allow_stemming=False)
            if hit is not None:
                return hit
            # If the lemmatizer already gave a known neutral lemma (e.g. "kool" for "koolin"),
            # do not let heuristic suffix stripping mis-map the surface form.
            if lem != token_text:
                return None
        return self.lexicon.lookup(token_text, lang=lang_code)

    def analyze(self, text: str, lang: str | None = None) -> SentimentScore:
        """Analyze sentiment and emotions of South Estonian `text`."""
        lang_code = variety(lang) if lang is not None else self.lang
        tokens = span_tokenize(text, include_punctuation=True)
        word_tokens = [t for t in tokens if t.kind == "word"]
        if not word_tokens:
            return SentimentScore(
                compound=0.0,
                positive=0.0,
                negative=0.0,
                neutral=1.0,
                label="neutral",
                emotions={},
                matches=(),
            )

        lemma_map = self._lemmatize_tokens([t.text for t in word_tokens], lang_code)

        # Determine ALL-CAPS differential (true if some, not all, multi-char words are ALL CAPS)
        alpha_words = [t.text for t in word_tokens if len(t.text) >= 2 and any(c.isalpha() for c in t.text)]
        caps_count = sum(1 for w in alpha_words if w.isupper())
        is_allcap_diff = 0 < caps_count < len(alpha_words)

        # Pre-pass: identify per-token roles (clause breaks, negation, boosters, sentiment entries)
        n = len(tokens)
        neg_flags: list[tuple[bool, str | None]] = [
            _is_negation_token(t.text) if t.kind == "word" else (False, None)
            for t in tokens
        ]
        raw_entries: list[SentimentEntry | None] = [None] * n
        for i, tok in enumerate(tokens):
            if tok.kind != "word":
                continue
            is_neg, clitic_base = neg_flags[i]
            if clitic_base is not None:
                # Check if the verb carrying clitic negation is itself sentiment-bearing (e.g. miildü-i)
                raw_entries[i] = self._lookup_entry(clitic_base, lemma_map, lang_code)
            elif not is_neg:
                raw_entries[i] = self._lookup_entry(tok.text, lemma_map, lang_code)

        # Resolve dual-use intensifiers (e.g. "hirmus hää" -> intensifier, not negative sentiment)
        skip_as_booster: set[int] = set()
        for i, tok in enumerate(tokens):
            if tok.kind != "word":
                continue
            orth = _norm_orth(tok.text)
            if orth in _DUAL_INTENSIFIERS:
                # Look ahead up to 2 word tokens within the same clause
                words_seen = 0
                for j in range(i + 1, n):
                    if tokens[j].text in _CLAUSE_BREAK_PUNCT:
                        break
                    if tokens[j].kind == "word":
                        words_seen += 1
                        if raw_entries[j] is not None:
                            skip_as_booster.add(i)
                            break
                        if words_seen >= 2:
                            break

        matches: list[SentimentMatch] = []
        pos_sum = 0.0
        neg_sum = 0.0
        neu_count = 0.0
        valence_sum = 0.0
        emotion_raw: dict[str, float] = defaultdict(float)

        for i, tok in enumerate(tokens):
            if tok.kind != "word":
                continue
            entry = raw_entries[i]
            if entry is None or i in skip_as_booster:
                neu_count += 1.0
                continue

            is_neg_self, clitic_base = neg_flags[i]
            negated = is_neg_self and clitic_base is not None

            # Check preceding window (up to 3 words in same clause) for negation & boosters
            intensity = 1.0
            words_back = 0
            for j in range(i - 1, -1, -1):
                prev = tokens[j]
                if prev.text in _CLAUSE_BREAK_PUNCT:
                    break
                if prev.kind != "word":
                    continue
                prev_orth = _norm_orth(prev.text)
                if prev_orth in _CONTRASTIVE_CONJ:
                    break
                words_back += 1
                if words_back > 3:
                    break

                prev_is_neg, _ = neg_flags[j]
                if prev_is_neg and raw_entries[j] is None:
                    negated = True

                if words_back <= 2:
                    if prev_orth in _INTENSIFIERS:
                        factor = _INTENSIFIERS[prev_orth]
                        if words_back == 2:
                            factor = 1.0 + (factor - 1.0) * 0.6
                        intensity *= factor
                    elif prev_orth in _DOWNTONERS:
                        factor = _DOWNTONERS[prev_orth]
                        if words_back == 2:
                            factor = 1.0 - (1.0 - factor) * 0.6
                        intensity *= factor

            # Also check 1 word ahead for post-verbal clitic negation on copula (e.g. "Hää olõ-i")
            if not negated:
                for j in range(i + 1, n):
                    nxt = tokens[j]
                    if nxt.text in _CLAUSE_BREAK_PUNCT:
                        break
                    if nxt.kind == "word":
                        nxt_is_neg, nxt_base = neg_flags[j]
                        if (nxt_is_neg and (nxt_base is not None or _norm_orth(nxt.text) in _FUSED_NEGATIONS)) and raw_entries[j] is None:
                            negated = True
                        break

            # ALL-CAPS emphasis
            if is_allcap_diff and len(tok.text) >= 2 and tok.text.isupper():
                intensity *= _ALLCAPS_BOOST

            adjusted = entry.polarity * intensity
            if negated:
                adjusted *= _NEGATION_SCALAR

            matches.append(
                SentimentMatch(
                    token=tok.text,
                    lemma=entry.lemma,
                    polarity=entry.polarity,
                    adjusted_polarity=round(adjusted, 4),
                    emotions=entry.emotions,
                    negated=negated,
                    intensity=round(intensity, 4),
                )
            )

            scaled = adjusted * _POLARITY_SCALE
            valence_sum += scaled
            if scaled > 0:
                pos_sum += scaled + 1.0
            elif scaled < 0:
                neg_sum += abs(scaled) + 1.0
            else:
                neu_count += 1.0

            if not negated:
                weight = abs(adjusted)
                for emo in entry.emotions:
                    emotion_raw[emo] += weight

        # Exclamation mark emphasis (capped at 4, VADER convention)
        excl_count = min(text.count("!"), 4)
        excl_amp = excl_count * _EXCL_BONUS
        if valence_sum > 0:
            valence_sum += excl_amp
            pos_sum += excl_amp
        elif valence_sum < 0:
            valence_sum -= excl_amp
            neg_sum += excl_amp

        compound = valence_sum / math.sqrt(valence_sum * valence_sum + _VADER_ALPHA)
        compound = max(-1.0, min(1.0, round(compound, 4)))

        total = pos_sum + neg_sum + neu_count
        if total > 0:
            positive = round(pos_sum / total, 4)
            negative = round(neg_sum / total, 4)
            neutral = round(neu_count / total, 4)
        else:
            positive, negative, neutral = 0.0, 0.0, 1.0

        if compound >= 0.05:
            label = "positive"
        elif compound <= -0.05:
            label = "negative"
        else:
            label = "neutral"

        emo_total = sum(emotion_raw.values())
        emotions = (
            {emo: round(val / emo_total, 4) for emo, val in sorted(emotion_raw.items(), key=lambda kv: -kv[1])}
            if emo_total > 0
            else {}
        )

        n_words = len(word_tokens)
        pos_val_raw = sum(m.adjusted_polarity for m in matches if m.adjusted_polarity > 0)
        neg_val_raw = sum(abs(m.adjusted_polarity) for m in matches if m.adjusted_polarity < 0)
        net_val_raw = pos_val_raw - neg_val_raw
        scale_100 = 100.0 / n_words if n_words > 0 else 0.0
        net_valence_per_100w = round(net_val_raw * scale_100, 4)
        pos_valence_per_100w = round(pos_val_raw * scale_100, 4)
        neg_valence_per_100w = round(neg_val_raw * scale_100, 4)
        mean_match_polarity = round(net_val_raw / len(matches), 4) if matches else 0.0

        return SentimentScore(
            compound=compound,
            positive=positive,
            negative=negative,
            neutral=neutral,
            label=label,
            emotions=emotions,
            matches=tuple(matches),
            word_count=n_words,
            net_valence_per_100w=net_valence_per_100w,
            pos_valence_per_100w=pos_valence_per_100w,
            neg_valence_per_100w=neg_valence_per_100w,
            mean_match_polarity=mean_match_polarity,
        )

    def __call__(self, text: str, lang: str | None = None) -> SentimentScore:
        return self.analyze(text, lang)

    def analyze_many(self, texts: Iterable[str], lang: str | None = None) -> list[SentimentScore]:
        text_list = list(texts)
        lang_code = variety(lang) if lang is not None else self.lang
        if self.giella is not None and text_list:
            # Batch-lemmatize all unique uncached word types once across the whole corpus
            unique_words: list[str] = []
            seen: set[str] = set()
            for t in text_list:
                for tok in span_tokenize(t, include_punctuation=False):
                    if tok.kind == "word":
                        norm = _norm_token(tok.text)
                        if (lang_code, norm) not in self._lemma_cache and norm not in seen:
                            seen.add(norm)
                            unique_words.append(tok.text)
            if unique_words:
                self._lemmatize_tokens(unique_words, lang_code)
        return [self.analyze(t, lang=lang_code) for t in text_list]


def analyze_sentiment(
    text: str,
    lang: str = "vro",
    *,
    lexicon: SentimentLexicon | None = None,
    giella=None,
) -> SentimentScore:
    """Convenience function to score sentiment and emotions of a South Estonian text."""
    return SentimentAnalyzer(lexicon=lexicon, lang=lang, giella=giella).analyze(text)
