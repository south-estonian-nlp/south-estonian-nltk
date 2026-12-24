"""Rule-based extractors for dates, times, numbers, and addresses in Võro, Seto, and Mulgi."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from .pipeline import Entity
from .text import Span, span_tokenize, variety

# Month stems -> month number (1..12) across Võro, Seto, Mulgi, and standard Estonian forms
MONTH_STEMS: dict[str, int] = {
    # Folk / traditional South Estonian month names
    "vahtsõaastakuu": 1, "uueaastakuu": 1, "näärikuu": 1, "südäkuu": 1,
    "radokuu": 2, "küündlekuu": 2, "küünläkuu": 2, "vastlakuu": 2,
    "urbõkuu": 3, "märds": 3, "märdsikuu": 3, "märtsikuu": 3, "urbekuu": 3, "paastukuu": 3,
    "mahlakuu": 4, "jürikuu": 4,
    "lehekuu": 5, "mai": 5, "maikuu": 5,
    "piimäkuu": 6, "jaanikuu": 6,
    "hainakuu": 7, "heinakuu": 7,
    "põimukuu": 8, "lõikuskuu": 8,
    "sügüskuu": 9, "sügisekuu": 9, "mihklikuu": 9,
    "rehekuu": 10, "viinakuu": 10,
    "märtekuu": 11, "mardikuu": 11, "kooljakuu": 11, "hingekuu": 11,
    "joulukuu": 12, "jõulukuu": 12, "talvistõkuu": 12, "talvistekuu": 12,
    # International / standard stems (with South Estonian case endings allowed)
    "jaanuar": 1, "veebruar": 2, "vabruar": 2, "märts": 3, "aprill": 4, "april": 4,
    "juuni": 6, "juuli": 7, "august": 8, "september": 9, "septembri": 9,
    "oktoober": 10, "oktoobri": 10, "november": 11, "novembri": 11,
    "detsember": 12, "detsembri": 12,
}

WEEKDAY_STEMS: dict[str, str] = {
    "iispäiv": "MON", "iispäävä": "MON", "esmaspäiv": "MON", "esmaspäävä": "MON", "esmaspäev": "MON",
    "tõõsõpäiv": "TUE", "tõõsõpäävä": "TUE", "tõisipäiv": "TUE", "teisipäiv": "TUE", "teisipäev": "TUE",
    "kolmapäiv": "WED", "kolmapäävä": "WED", "kolmapäev": "WED",
    "neläpäiv": "THU", "neläpäävä": "THU", "neljäpäiv": "THU", "neljapäev": "THU",
    "riidi": "FRI", "riide": "FRI", "reede": "FRI", "reedi": "FRI",
    "puulpäiv": "SAT", "puulpäävä": "SAT", "laupäiv": "SAT", "laupäävä": "SAT", "laupäev": "SAT",
    "pühäpäiv": "SUN", "pühäpäävä": "SUN", "pühapäev": "SUN",
}

# Relative date words -> day offset from reference_date (None means non-day offset like "now"/"last year")
RELATIVE_DATES: dict[str, int | str] = {
    "tämbä": 0, "täämbä": 0, "tänävä": 0, "täämbäne": 0, "täna": 0,
    "eelä": -1, "eeläq": -1, "eelä’": -1, "eelä'": -1, "eile": -1, "eila": -1,
    "tunaeelä": -2, "tunneelä": -2, "üleeile": -2,
    "hummõn": 1, "hummõni": 1, "hummen": 1, "homme": 1, "hummõq": 1,
    "tunahummõn": 2, "ülehomme": 2,
    "parhilla": "PRESENT_REF", "parhillaq": "PRESENT_REF", "parhilla’": "PRESENT_REF",
    "parhillaki": "PRESENT_REF", "praegu": "PRESENT_REF", "prõlla": "PRESENT_REF",
    "mullu": "PREV_YEAR", "tävvu": "CURR_YEAR", "tänavu": "CURR_YEAR",
}

ROMAN_MONTHS: dict[str, int] = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6,
    "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12,
}

# Case endings common across Võro, Seto, and Mulgi
_CASE_ENDINGS = r"(?:il|ilõ|ile|in|ih|is|ist|ini|iniq|ini’|ini'|l|lõ|le|lt|n|h|s|st|ni|niq|ni’|ni'|ga|gaq|ga’|ga'|a|u|i|e|õ|t|d)?"

_MONTH_ALT = "|".join(sorted(MONTH_STEMS, key=len, reverse=True))
_WEEKDAY_ALT = "|".join(sorted(WEEKDAY_STEMS, key=len, reverse=True))
_REL_ALT = "|".join(sorted((re.escape(k) for k in RELATIVE_DATES), key=len, reverse=True))

_ISO_DATE_RE = re.compile(r"\b(?P<y>(?:19|20)\d{2})-(?P<m>0[1-9]|1[0-2])-(?P<d>0[1-9]|[12]\d|3[01])\b")
_DMY_DATE_RE = re.compile(r"\b(?P<d>0?[1-9]|[12]\d|3[01])\.(?P<m>0?[1-9]|1[0-2])\.(?P<y>(?:19|20)\d{2}|\d{2})\b")
_ROMAN_DATE_RE = re.compile(
    r"\b(?P<d>0?[1-9]|[12]\d|3[01])\.\s*(?P<rm>XII|XI|X|IX|VIII|VII|VI|IV|V|III|II|I)\s+(?P<y>(?:19|20)\d{2})\b"
)
_TEXT_DATE_RE = re.compile(
    rf"\b(?:(?P<d>0?[1-9]|[12]\d|3[01])\.?\s+)?(?P<month>{_MONTH_ALT}){_CASE_ENDINGS}(?:\s+(?P<y>(?:19|20)\d{{2}})(?:\.?\s*(?:a\.|aastagal|aastal|aasta|aastak))?)?\b",
    re.IGNORECASE | re.UNICODE,
)
_YEAR_WORD_RE = re.compile(
    r"\b(?P<y>(?:1[5-9]|20)\d{2})\.?\s*(?:a\.|aastagal|aastagalõ|aastal|aastast|aastani|aasta|aastak)\b",
    re.IGNORECASE | re.UNICODE,
)
_TIME_RE = re.compile(
    r"\b(?:(?:kell|kellä|kella|kl\.?)\s+(?P<h1>[01]?\d|2[0-3])(?:[:.](?P<m1>[0-5]\d))?|(?P<h2>[01]?\d|2[0-3]):(?P<m2>[0-5]\d))\b",
    re.IGNORECASE | re.UNICODE,
)
_WEEKDAY_RE = re.compile(rf"\b(?P<wd>{_WEEKDAY_ALT}){_CASE_ENDINGS}\b", re.IGNORECASE | re.UNICODE)
_REL_DATE_RE = re.compile(rf"(?<!\w)(?P<rel>{_REL_ALT})(?!\w)", re.IGNORECASE | re.UNICODE)

# Numbers & quantities
_UNIT = (
    r"(?:[%€$]|(?:EUR|EEK|km|m|cm|mm|kg|g|t|l|ml|ha|kilo|grammi|liitrit|miitrit|meetrit|kilomiitrit|kilomeetrit"
    r"|protsenti|senti|aastat|aastakka|krooni|eurot|tundi|tunni|minutit|päävä|päiva|päeva)\b)"
)
_QUANTITY_RE = re.compile(
    # Thousands may be grouped with spaces: "1 000 eurot".
    r"(?<![\w.,])(?P<num>(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?)\s*"
    rf"(?P<unit>{_UNIT})",
    re.IGNORECASE | re.UNICODE,
)
_ORDINAL_RE = re.compile(r"\b(?P<num>\d+)\.(?=\s+[^\W\d_])", re.UNICODE)

NUMBER_WORDS: dict[str, int] = {
    "null": 0,
    "üts": 1, "üits": 1, "üks": 1,
    "kats": 2, "kaits": 2, "kaks": 2,
    "kolm": 3, "neli": 4, "nelli": 4,
    "viis": 5, "kuus": 6,
    "säidse": 7, "säitse": 7, "seitse": 7,
    "katõsa": 8, "kahessa": 8, "kaheksa": 8,
    "ütesä": 9, "ühessa": 9, "üheksa": 9,
    "kümme": 10, "sada": 100, "tuhat": 1000,
}
# "katskümmend" (20), "katstõist" (12) and "katssada" (200) are written as one word.
_DIGIT_WORDS = {word: value for word, value in NUMBER_WORDS.items() if 1 <= value <= 9}
for _word, _value in _DIGIT_WORDS.items():
    NUMBER_WORDS[f"{_word}kümmend"] = 10 * _value
    NUMBER_WORDS[f"{_word}sada"] = 100 * _value
    for _teen in ("tõist", "tõistkümmend", "teist", "teistkümmend"):
        NUMBER_WORDS[_word + _teen] = 10 + _value
_NUM_WORD_ALT = "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))
_NUM_WORD_RE = re.compile(rf"\b(?:{_NUM_WORD_ALT})\b", re.IGNORECASE | re.UNICODE)

# Addresses & South Estonian place-name gazetteer (Võro, Seto, Mulgi)
STREET_SUFFIXES = r"(?:tn\.?|tänäv|tänav|tänävä|mnt\.?|maantee|maantii|tee|tii|pst\.?|puiestee|puiestii|väljak|plats|põik|allee|t\.)"
ADMIN_SUFFIXES = r"(?:külä|küla|küläh|külän|külas|vald|valla|vallah|vallan|vallas|liin|linn|liinah|liinan|linnas|maakund|maakond|alõvik|alevik|alõv|alev|talo|talu|nulk|nulga)"

SOUTH_ESTONIAN_PLACES: dict[str, str] = {
    # Võromaa
    "võro": "vro", "võru": "vro", "võromaa": "vro", "vana-võromaa": "vro",
    "põlva": "vro", "räpinä": "vro", "räpina": "vro", "antsla": "vro",
    "rõugõ": "vro", "rõuge": "vro", "vastseliina": "vro", "vahtsõliina": "vro",
    "kanepi": "vro", "urvastõ": "vro", "urvaste": "vro", "karula": "vro",
    "hargla": "vro", "haani": "vro", "haanja": "vro", "miss'o": "vro", "misso": "vro",
    "lasva": "vro", "sõmmõrpalo": "vro", "sõmerpalu": "vro", "orava": "vro",
    "veriora": "vro", "mooste": "vro", "ahja": "vro", "valgjärve": "vro",
    # Setomaa
    "setomaa": "seto", "setumaa": "seto", "värska": "seto", "obinitsa": "seto",
    "meremäe": "seto", "saatse": "seto", "saatsõ": "seto", "petseri": "seto",
    "mikitämäe": "seto", "mikitamäe": "seto", "luhamaa": "seto", "koidula": "seto",
    "beresje": "seto", "lüübnitsa": "seto", "treski": "seto", "vinski": "seto",
    "irboska": "seto", "izborsk": "seto",
    # Mulgimaa
    "mulgimaa": "mulgi", "viljandi": "mulgi", "karksi": "mulgi", "karksi-nuia": "mulgi",
    "abja": "mulgi", "abja-paluoja": "mulgi", "halliste": "mulgi", "tarvastu": "mulgi",
    "mustla": "mulgi", "helme": "mulgi", "tõrva": "mulgi", "paistu": "mulgi",
    "mõisaküla": "mulgi", "mõisakülä": "mulgi", "suislepa": "mulgi", "riidaja": "mulgi",
    "polli": "mulgi", "lilli": "mulgi", "kärstna": "mulgi", "tuhalaane": "mulgi",
    # Major Estonian reference cities
    "tarto": "all", "tartu": "all", "talliin": "all", "tallinn": "all", "valga": "all", "pärnu": "all",
}

_STREET_RE = re.compile(
    rf"\b(?P<street>[A-ZÕÄÖÜ][^\W\d_]+(?:[\s-][A-ZÕÄÖÜ]?[^\W\d_]+){{0,2}})\s+(?P<stype>{STREET_SUFFIXES})\s+(?P<house>\d+[a-zA-Z]?(?:[-/]\d+[a-zA-Z]?)?)\b",
    re.UNICODE,
)
_POSTAL_CITY_RE = re.compile(
    r"\b(?P<postal>[1-9]\d{4})\s+(?P<city>[A-ZÕÄÖÜ][^\W\d_-]+(?:-[A-ZÕÄÖÜ][^\W\d_-]+)?)\b",
    re.UNICODE,
)
_ADMIN_UNIT_RE = re.compile(
    rf"\b(?P<name>[A-ZÕÄÖÜ][^\W\d_-]+(?:-[A-ZÕÄÖÜ][^\W\d_-]+)?)\s+(?P<unit>{ADMIN_SUFFIXES})\b",
    re.UNICODE,
)
# "Riia 23" with no street word: only between punctuation, so running text is not caught.
_BARE_ADDRESS_RE = re.compile(
    r"(?:^|(?<=, )|(?<=: )|(?<=\n))(?P<street>[A-ZÕÄÖÜ][a-zõäöüšž]+(?:[ -][A-ZÕÄÖÜ][a-zõäöüšž]+)?) "
    r"(?P<house>\d{1,3}[a-z]?(?:-\d{1,3})?)(?=\s*(?:[,;]|\.(?!\d)|$))",
    re.UNICODE,
)

# The same in running text, when "man"/"manu" (at) follows: "elä Riia 23 man".
_ADDRESS_AT_RE = re.compile(
    r"\b(?P<street>[A-ZÕÄÖÜ][a-zõäöüšž]+) (?P<house>\d{1,3}[a-z]?(?:-\d{1,3})?)(?= (?:man|mant|manu)\b)",
    re.UNICODE,
)

_PHONE_RE = re.compile(
    r"(?<![\w+])(?<!\d[.,])(?:(?:\+|00)\d{1,3}(?:[ \-]?\(?\d\)?){6,12}"   # international
    r"|[3-8]\d{2,3}[ \-]\d{3,4}"                        # 5123 4567, 783 1234
    r"|5\d[ \-]\d{3}[ \-]\d{3}"                         # 53 123 456
    r"|5\d(?:[ \-]\d\d){3}"                             # 53 12 34 56
    # A mobile number in one piece, unless it is an amount.
    rf"|(?:5\d{{6,7}}|8[1-4]\d{{6}})(?![.,]\d|\s*{_UNIT})"
    r"|(?:(?<=tel )|(?<=tel\. )|(?<=tel: )|(?<=telefon )|(?<=telefon: )|(?<=mobiil )|(?<=mobiil: ))\d{7,8})(?!\w)",
    re.IGNORECASE,
)
# An Estonian IBAN has a fixed form; others are told from ordinary text by their checksum.
_IBAN_RE = re.compile(r"(?<!\w)(?:EE\d\d(?: ?\d{4}){4}(?!\w)|[A-Z]{2}\d\d(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?!\w))")
# Estonian personal identification code: century/sex, birth date, serial number.
_ID_CODE_RE = re.compile(r"(?<!\d)[1-8]\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{4}(?!\d)")

_PLACE_ALT = "|".join(sorted((re.escape(p) for p in SOUTH_ESTONIAN_PLACES), key=len, reverse=True))
_KNOWN_PLACE_RE = re.compile(
    rf"\b(?P<place>{_PLACE_ALT}){_CASE_ENDINGS}\b",
    re.IGNORECASE | re.UNICODE,
)


@dataclass(frozen=True, slots=True)
class TemporalExpression:
    span: Span
    text: str
    kind: str  # DATE | TIME | WEEKDAY | RELATIVE_DATE
    normalized: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class NumericExpression:
    span: Span
    text: str
    kind: str  # QUANTITY | ORDINAL | NUMBER_WORD
    value: float | int
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class AddressExpression:
    span: Span
    text: str
    kind: str  # STREET_ADDRESS | POSTAL_ADDRESS | ADMIN_UNIT | PLACE
    components: dict[str, str] = field(default_factory=dict)


def _dedup_spans(items: list[Any]) -> list[Any]:
    """Keep longest non-overlapping spans sorted by start offset."""
    ordered = sorted(items, key=lambda x: (x.span.start, -(x.span.end - x.span.start)))
    kept: list[Any] = []
    last_end = -1
    for item in ordered:
        if item.span.start >= last_end:
            kept.append(item)
            last_end = item.span.end
    return kept


def extract_dates_and_times(
    text: str,
    lang: str = "vro",
    *,
    reference_date: date | None = None,
) -> list[TemporalExpression]:
    """Extract dates, times, weekdays, and relative temporal expressions for Võro/Seto/Mulgi."""
    variety(lang)
    found: list[TemporalExpression] = []

    for m in _ISO_DATE_RE.finditer(text):
        y, mo, d = int(m.group("y")), int(m.group("m")), int(m.group("d"))
        found.append(TemporalExpression(Span(m.start(), m.end()), m.group(), "DATE", f"{y:04d}-{mo:02d}-{d:02d}"))

    for m in _DMY_DATE_RE.finditer(text):
        d, mo, y_raw = int(m.group("d")), int(m.group("m")), m.group("y")
        y = int(y_raw) if len(y_raw) == 4 else (2000 + int(y_raw) if int(y_raw) < 50 else 1900 + int(y_raw))
        found.append(TemporalExpression(Span(m.start(), m.end()), m.group(), "DATE", f"{y:04d}-{mo:02d}-{d:02d}"))

    for m in _ROMAN_DATE_RE.finditer(text):
        d, mo, y = int(m.group("d")), ROMAN_MONTHS[m.group("rm")], int(m.group("y"))
        found.append(TemporalExpression(Span(m.start(), m.end()), m.group(), "DATE", f"{y:04d}-{mo:02d}-{d:02d}"))

    for m in _TEXT_DATE_RE.finditer(text):
        month_stem = m.group("month").casefold()
        mo = MONTH_STEMS.get(month_stem)
        if mo is None:
            continue
        d_str = m.group("d")
        y_str = m.group("y")
        if y_str and d_str:
            norm = f"{int(y_str):04d}-{mo:02d}-{int(d_str):02d}"
        elif y_str:
            norm = f"{int(y_str):04d}-{mo:02d}"
        elif d_str:
            norm = f"XXXX-{mo:02d}-{int(d_str):02d}"
        else:
            norm = f"XXXX-{mo:02d}"
        found.append(TemporalExpression(Span(m.start(), m.end()), m.group(), "DATE", norm, {"month": mo}))

    for m in _YEAR_WORD_RE.finditer(text):
        y = int(m.group("y"))
        found.append(TemporalExpression(Span(m.start(), m.end()), m.group(), "DATE", f"{y:04d}"))

    for m in _TIME_RE.finditer(text):
        h = int(m.group("h1") or m.group("h2"))
        mi = int(m.group("m1") or m.group("m2") or 0)
        found.append(TemporalExpression(Span(m.start(), m.end()), m.group(), "TIME", f"{h:02d}:{mi:02d}"))

    for m in _WEEKDAY_RE.finditer(text):
        wd = WEEKDAY_STEMS.get(m.group("wd").casefold())
        found.append(TemporalExpression(Span(m.start(), m.end()), m.group(), "WEEKDAY", wd))

    for m in _REL_DATE_RE.finditer(text):
        key = m.group("rel").casefold()
        offset = RELATIVE_DATES.get(key)
        norm: str | None = None
        if isinstance(offset, int) and reference_date is not None:
            norm = (reference_date + timedelta(days=offset)).isoformat()
        elif isinstance(offset, str):
            if offset == "PREV_YEAR" and reference_date is not None:
                norm = f"{reference_date.year - 1:04d}"
            elif offset == "CURR_YEAR" and reference_date is not None:
                norm = f"{reference_date.year:04d}"
            else:
                norm = offset
        found.append(
            TemporalExpression(Span(m.start(), m.end()), m.group(), "RELATIVE_DATE", norm, {"offset": offset})
        )

    return _dedup_spans(found)


def _iban_spans(text: str) -> list[Span]:
    spans = []
    for m in _IBAN_RE.finditer(text):
        # A word or number after the IBAN can look like one more group, so try shorter ends too.
        ends = [m.end(), *(i for i in range(m.end() - 1, m.start() + 14, -1) if text[i] == " ")]
        for end in ends:
            code = text[m.start():end].replace(" ", "")
            if (code[:2] == "EE" and len(code) == 20 and code[2:].isdigit()) or (
                len(code) >= 15 and int("".join(str(int(c, 36)) for c in code[4:] + code[:4])) % 97 == 1
            ):
                spans.append(Span(m.start(), end))
                break
    return spans


def extract_contacts(text: str) -> list[Entity]:
    """Find e-mail addresses, phone numbers, bank accounts (IBAN) and Estonian personal identification codes."""
    found = [Entity("EMAIL", t.span, t.text) for t in span_tokenize(text) if t.kind == "email"]
    found += [Entity("IBAN", s, s.extract(text)) for s in _iban_spans(text)]
    for label, pattern in (("ID_CODE", _ID_CODE_RE), ("PHONE", _PHONE_RE)):
        found += [Entity(label, Span(*m.span()), m.group()) for m in pattern.finditer(text)]
    return _dedup_spans(found)


def _number_words(text: str) -> list[NumericExpression]:
    """Read number words, joining the ones that make up one number ("katskümmend viis")."""
    found: list[NumericExpression] = []
    # `whole` is the finished thousands, `part` what follows them, `last` the previous word's value.
    start = end = whole = part = last = 0

    def close() -> None:
        if end:
            found.append(NumericExpression(Span(start, end), text[start:end], "NUMBER_WORD", whole + part))

    for m in _NUM_WORD_RE.finditer(text):
        value = NUMBER_WORDS[m.group().casefold()]
        joined = bool(end) and text[end:m.start()].isspace()
        if joined and value == 1000 and not whole and 0 < part < 1000:
            whole, part = part * 1000, 0
        elif joined and value == 100 and 1 < last < 10 and part == last:
            part = last * 100
        elif joined and value and (
            (last >= 100 and last % 100 == 0 and value < last)
            or (20 <= last < 100 and last % 10 == 0 and value < 10)
        ):
            part += value
        else:
            close()
            start, whole, part = m.start(), 1000 if value == 1000 else 0, 0 if value == 1000 else value
        last, end = value, m.end()
    close()
    return found


def extract_numbers(text: str, lang: str = "vro") -> list[NumericExpression]:
    """Read the values of amounts ("25 eurot"), ordinals ("3. kooli") and number words ("kats").

    Digits that belong to a phone number, ID code, e-mail, URL or date are skipped.
    """
    variety(lang)
    found: list[NumericExpression] = []

    for m in _QUANTITY_RE.finditer(text):
        raw = re.sub(r"\s", "", m.group("num")).replace(",", ".")
        val: float | int = float(raw) if "." in raw else int(raw)
        found.append(NumericExpression(Span(m.start(), m.end()), m.group(), "QUANTITY", val, m.group("unit")))

    for m in _ORDINAL_RE.finditer(text):
        # A capital after the full stop starts a new sentence.
        if text[m.end():].lstrip()[:1].islower():
            found.append(NumericExpression(Span(m.start(), m.end()), m.group(), "ORDINAL", int(m.group("num"))))

    found += _number_words(text)

    taken = [e.span for e in extract_contacts(text)]
    taken += [t.span for t in span_tokenize(text) if t.kind == "url"]
    taken += [d.span for d in extract_dates_and_times(text, lang)]
    return _dedup_spans([n for n in found
                         if not any(n.span.start < s.end and s.start < n.span.end for s in taken)])


def extract_addresses(text: str, lang: str = "vro", *, include_places: bool = False) -> list[AddressExpression]:
    """Extract street and postal addresses.

    With ``include_places=True`` also return parishes, villages and known town names.
    """
    variety(lang)
    found: list[AddressExpression] = []

    for m in _STREET_RE.finditer(text):
        found.append(
            AddressExpression(
                Span(m.start(), m.end()),
                m.group(),
                "STREET_ADDRESS",
                {"street": m.group("street"), "street_type": m.group("stype"), "house": m.group("house")},
            )
        )

    for m in (*_BARE_ADDRESS_RE.finditer(text), *_ADDRESS_AT_RE.finditer(text)):
        word = m.group("street").casefold()
        if word.startswith((*MONTH_STEMS, *WEEKDAY_STEMS)):
            continue
        found.append(AddressExpression(Span(m.start(), m.end()), m.group(), "STREET_ADDRESS",
                                       {"street": m.group("street"), "house": m.group("house")}))

    for m in _POSTAL_CITY_RE.finditer(text):
        found.append(
            AddressExpression(
                Span(m.start(), m.end()),
                m.group(),
                "POSTAL_ADDRESS",
                {"postal_code": m.group("postal"), "city": m.group("city")},
            )
        )

    for m in _ADMIN_UNIT_RE.finditer(text) if include_places else ():
        found.append(
            AddressExpression(
                Span(m.start(), m.end()),
                m.group(),
                "ADMIN_UNIT",
                {"name": m.group("name"), "unit": m.group("unit")},
            )
        )

    if include_places:
        for m in _KNOWN_PLACE_RE.finditer(text):
            # Require uppercase initial for gazetteer matches to avoid common-word false positives
            if not m.group()[0].isupper():
                continue
            place_key = m.group("place").casefold()
            found.append(
                AddressExpression(
                    Span(m.start(), m.end()),
                    m.group(),
                    "PLACE",
                    {"place": place_key, "region": SOUTH_ESTONIAN_PLACES.get(place_key, "all")},
                )
            )

    return _dedup_spans(found)


def extract_rule_entities(
    text: str,
    lang: str = "vro",
    *,
    reference_date: date | None = None,
    include_places: bool = True,
) -> list[Entity]:
    """Return all rule-extracted temporal and address/place entities as SDK `Entity` objects."""
    entities: list[Entity] = []
    for item in extract_dates_and_times(text, lang, reference_date=reference_date):
        entities.append(Entity(label=item.kind, span=item.span, text=item.text))
    for item in extract_addresses(text, lang, include_places=include_places):
        label = "LOC" if item.kind in {"PLACE", "ADMIN_UNIT"} else "ADDRESS"
        entities.append(Entity(label=label, span=item.span, text=item.text))
    return _dedup_spans(entities)
