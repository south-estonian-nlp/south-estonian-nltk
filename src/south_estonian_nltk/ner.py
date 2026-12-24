"""Zero-dependency South Estonian gazetteer and rule-based NER matcher.

Supports Võro, Seto, Mulgi, and Tartu (including inflected South Estonian case forms)
using only the Python 3.11+ standard library, and integrates directly with `Pipeline`
as an `Annotation` backend.
"""
from __future__ import annotations

import gzip
import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .extractors import MONTH_STEMS, RELATIVE_DATES, WEEKDAY_STEMS
from .pipeline import Annotation, Entity
from .text import Span, Token, span_tokenize, variety


@dataclass(frozen=True, slots=True)
class GazetteerEntry:
    """A curated or user-supplied named-entity entry."""

    canonical: str
    label: str
    aliases: tuple[str, ...] = ()
    lang: str = "shared"
    category: str = ""

    def forms(self) -> tuple[str, ...]:
        return (self.canonical, *self.aliases)


# Curated South Estonian named-entity gazetteer (LOC, ORG, PER)
DEFAULT_GAZETTEER: tuple[GazetteerEntry, ...] = (
    # --- LOC: Historical South Estonian parishes (kihelkonnad) & centers ---
    GazetteerEntry("Võro", "LOC", ("Võru", "Vyro"), "vro", "parish"),
    GazetteerEntry("Rõugõ", "LOC", ("Rõuge", "Rõugo"), "vro", "parish"),
    GazetteerEntry("Vahtsõliina", "LOC", ("Vastseliina",), "vro", "parish"),
    GazetteerEntry("Põlva", "LOC", (), "vro", "parish"),
    GazetteerEntry("Räpinä", "LOC", ("Räpina",), "vro", "parish"),
    GazetteerEntry("Kanepi", "LOC", (), "vro", "parish"),
    GazetteerEntry("Urvastõ", "LOC", ("Urvaste",), "vro", "parish"),
    GazetteerEntry("Karula", "LOC", (), "vro", "parish"),
    GazetteerEntry("Harglõ", "LOC", ("Hargla",), "vro", "parish"),
    GazetteerEntry("Sangastõ", "LOC", ("Sangaste",), "tartu", "parish"),
    GazetteerEntry("Otepää", "LOC", ("Otepä",), "tartu", "parish"),
    GazetteerEntry("Kambja", "LOC", (), "tartu", "parish"),
    GazetteerEntry("Võnnu", "LOC", (), "tartu", "parish"),
    GazetteerEntry("Nõo", "LOC", (), "tartu", "parish"),
    GazetteerEntry("Rannu", "LOC", (), "tartu", "parish"),
    GazetteerEntry("Puhja", "LOC", (), "tartu", "parish"),
    GazetteerEntry("Rõngu", "LOC", (), "tartu", "parish"),
    GazetteerEntry("Tarvastu", "LOC", (), "mulgi", "parish"),
    GazetteerEntry("Paistu", "LOC", (), "mulgi", "parish"),
    GazetteerEntry("Helme", "LOC", (), "mulgi", "parish"),
    GazetteerEntry("Halliste", "LOC", ("Hallistõ",), "mulgi", "parish"),
    GazetteerEntry("Karksi", "LOC", (), "mulgi", "parish"),
    GazetteerEntry("Äksi", "LOC", (), "tartu", "parish"),
    GazetteerEntry("Maarja-Magdaleena", "LOC", (), "tartu", "parish"),
    GazetteerEntry("Kodavere", "LOC", ("Kodaverre",), "tartu", "parish"),
    GazetteerEntry("Torma", "LOC", (), "tartu", "parish"),
    # --- LOC: Setomaa, Võromaa, Mulgimaa, Tartomaa towns & villages ---
    GazetteerEntry("Tarto", "LOC", ("Tartu",), "tartu", "city"),
    GazetteerEntry("Petseri", "LOC", ("Petser", "Pechory"), "seto", "town"),
    GazetteerEntry("Verska", "LOC", ("Värska",), "seto", "town"),
    GazetteerEntry("Obinitsa", "LOC", (), "seto", "village"),
    GazetteerEntry("Meremäe", "LOC", ("Meremägi",), "seto", "village"),
    GazetteerEntry("Mikitamäe", "LOC", ("Mikitämäe",), "seto", "village"),
    GazetteerEntry("Luhamaa", "LOC", (), "seto", "village"),
    GazetteerEntry("Saatse", "LOC", ("Saatsõ", "Satserinna"), "seto", "village"),
    GazetteerEntry("Koidula", "LOC", (), "seto", "village"),
    GazetteerEntry("Beresje", "LOC", (), "seto", "village"),
    GazetteerEntry("Lüübnitsa", "LOC", (), "seto", "village"),
    GazetteerEntry("Treski", "LOC", (), "seto", "village"),
    GazetteerEntry("Irboska", "LOC", ("Izborsk",), "seto", "town"),
    GazetteerEntry("Antsla", "LOC", (), "vro", "town"),
    GazetteerEntry("Valga", "LOC", ("Valk",), "shared", "town"),
    GazetteerEntry("Tõrva", "LOC", (), "mulgi", "town"),
    GazetteerEntry("Abja-Paluoja", "LOC", ("Abja",), "mulgi", "town"),
    GazetteerEntry("Karksi-Nuia", "LOC", (), "mulgi", "town"),
    GazetteerEntry("Viljandi", "LOC", ("Villändi",), "mulgi", "city"),
    GazetteerEntry("Mustla", "LOC", (), "mulgi", "town"),
    GazetteerEntry("Mõisakülä", "LOC", ("Mõisaküla",), "mulgi", "town"),
    GazetteerEntry("Suislepa", "LOC", (), "mulgi", "village"),
    GazetteerEntry("Riidaja", "LOC", (), "mulgi", "village"),
    GazetteerEntry("Polli", "LOC", (), "mulgi", "village"),
    GazetteerEntry("Kärstna", "LOC", (), "mulgi", "village"),
    GazetteerEntry("Tuhalaane", "LOC", (), "mulgi", "village"),
    GazetteerEntry("Elvä", "LOC", ("Elva",), "tartu", "town"),
    GazetteerEntry("Kõllõstõ", "LOC", ("Kõlleste",), "vro", "village"),
    GazetteerEntry("Mooste", "LOC", ("Moostõ",), "vro", "village"),
    GazetteerEntry("Ahja", "LOC", (), "vro", "village"),
    GazetteerEntry("Orava", "LOC", (), "vro", "village"),
    GazetteerEntry("Misso", "LOC", ("Miss'o", "Miss’o"), "vro", "village"),
    GazetteerEntry("Haani", "LOC", ("Haanja",), "vro", "village"),
    GazetteerEntry("Mõnistõ", "LOC", ("Mõniste",), "vro", "village"),
    GazetteerEntry("Varstu", "LOC", (), "vro", "village"),
    GazetteerEntry("Sõmmõrpalo", "LOC", ("Sõmerpalu",), "vro", "village"),
    GazetteerEntry("Lasva", "LOC", (), "vro", "village"),
    GazetteerEntry("Veriora", "LOC", (), "vro", "village"),
    GazetteerEntry("Mehikoorma", "LOC", (), "vro", "village"),
    GazetteerEntry("Leevi", "LOC", (), "vro", "village"),
    GazetteerEntry("Kääpä", "LOC", ("Kääpa",), "vro", "village"),
    GazetteerEntry("Parksepä", "LOC", ("Parksepa",), "vro", "village"),
    GazetteerEntry("Väimelä", "LOC", ("Väimela",), "vro", "village"),
    GazetteerEntry("Navi", "LOC", (), "vro", "village"),
    GazetteerEntry("Päril", "LOC", ("Pärili",), "vro", "village"),
    GazetteerEntry("Valgjärve", "LOC", ("Valgjärv",), "vro", "village"),
    GazetteerEntry("Ruusa", "LOC", (), "vro", "village"),
    GazetteerEntry("Võõpso", "LOC", ("Võõpsu",), "vro", "village"),
    GazetteerEntry("Talliin", "LOC", ("Tallinn", "Talliina"), "shared", "city"),
    GazetteerEntry("Pärno", "LOC", ("Pärnu",), "shared", "city"),
    GazetteerEntry("Narva", "LOC", (), "shared", "city"),
    GazetteerEntry("Pihkva", "LOC", ("Pskov",), "shared", "city"),
    GazetteerEntry("Riia", "LOC", ("Riga",), "shared", "city"),
    GazetteerEntry("Moskva", "LOC", ("Moscow",), "shared", "city"),
    GazetteerEntry("Peterburk", "LOC", ("Peterburi", "Saint Petersburg", "St. Petersburg"), "shared", "city"),
    # --- LOC: Regions & countries ---
    GazetteerEntry("Võromaa", "LOC", ("Võrumaa",), "vro", "region"),
    GazetteerEntry("Vana-Võromaa", "LOC", ("Vana-Võrumaa",), "vro", "region"),
    GazetteerEntry("Setomaa", "LOC", ("Setumaa",), "seto", "region"),
    GazetteerEntry("Mulgimaa", "LOC", (), "mulgi", "region"),
    GazetteerEntry("Tartomaa", "LOC", ("Tartumaa",), "tartu", "region"),
    GazetteerEntry("Lõuna-Eesti", "LOC", ("Lõunõ-Eesti",), "shared", "region"),
    GazetteerEntry("Põhja-Eesti", "LOC", ("Põh'a-Eesti",), "shared", "region"),
    GazetteerEntry("Eesti", "LOC", ("Eestimaa",), "shared", "country"),
    GazetteerEntry("Läti", "LOC", ("Lätimaa",), "shared", "country"),
    GazetteerEntry("Vinnemaa", "LOC", ("Venemaa", "Vinne"), "shared", "country"),
    GazetteerEntry("Soomõ", "LOC", ("Soome", "Soomõmaa"), "shared", "country"),
    GazetteerEntry("Rootsi", "LOC", ("Roodsi", "Rootsimaa"), "shared", "country"),
    GazetteerEntry("S’aksamaa", "LOC", ("S'aksamaa", "Saksamaa"), "shared", "country"),
    GazetteerEntry("Liivimaa", "LOC", (), "shared", "region"),
    GazetteerEntry("Ingerimaa", "LOC", (), "shared", "region"),
    GazetteerEntry("Liivi", "LOC", (), "shared", "region"),
    GazetteerEntry("Lutsi", "LOC", ("Lutsimaa",), "lutsi", "region"),
    GazetteerEntry("Leivu", "LOC", ("Leivumaa",), "leivu", "region"),
    GazetteerEntry("Kraasna", "LOC", (), "kraasna", "region"),
    GazetteerEntry("Õuruupa", "LOC", ("Euroopa",), "shared", "region"),
    GazetteerEntry("Põlvamaa", "LOC", (), "vro", "region"),
    GazetteerEntry("Valgamaa", "LOC", (), "shared", "region"),
    GazetteerEntry("Viljandimaa", "LOC", (), "mulgi", "region"),
    GazetteerEntry("Petserimaa", "LOC", (), "seto", "region"),
    GazetteerEntry("Saarõmaa", "LOC", ("Saaremaa",), "shared", "region"),
    GazetteerEntry("Hiiomaa", "LOC", ("Hiiumaa",), "shared", "region"),
    # --- LOC: Physical geography (rivers, lakes, hills, nature) ---
    GazetteerEntry("Suur Munamägi", "LOC", ("Suurõ Munamägi", "Suure Munamägi"), "vro", "hill"),
    GazetteerEntry("Munamägi", "LOC", (), "vro", "hill"),
    GazetteerEntry("Võhandu", "LOC", ("Võhandu jõgi",), "vro", "river"),
    GazetteerEntry("Emäjõgi", "LOC", ("Emajõgi", "Imäjõgi"), "tartu", "river"),
    GazetteerEntry("Peipsi", "LOC", ("Peipsi järv",), "shared", "lake"),
    GazetteerEntry("Pihkva järv", "LOC", (), "seto", "lake"),
    GazetteerEntry("Lämmijärv", "LOC", (), "shared", "lake"),
    GazetteerEntry("Tamula", "LOC", ("Tamula järv",), "vro", "lake"),
    GazetteerEntry("Vagula", "LOC", ("Vagula järv",), "vro", "lake"),
    GazetteerEntry("Piusa", "LOC", ("Piusa jõgi",), "seto", "river"),
    GazetteerEntry("Mustjõgi", "LOC", (), "vro", "river"),
    GazetteerEntry("Koiva", "LOC", ("Koiva jõgi", "Gauja"), "shared", "river"),
    GazetteerEntry("Ahja jõgi", "LOC", (), "vro", "river"),
    GazetteerEntry("Õhne", "LOC", ("Õhne jõgi",), "mulgi", "river"),
    GazetteerEntry("Halliste jõgi", "LOC", (), "mulgi", "river"),
    GazetteerEntry("Võrtsjärv", "LOC", (), "shared", "lake"),
    GazetteerEntry("Pühäjärv", "LOC", ("Pühajärv",), "tartu", "lake"),
    GazetteerEntry("Karula rahvuspark", "LOC", (), "vro", "nature"),
    GazetteerEntry("Taivaskoda", "LOC", ("Taevaskoda",), "vro", "nature"),
    GazetteerEntry("Haani korgustik", "LOC", ("Haanja kõrgustik",), "vro", "nature"),
    GazetteerEntry("Otepää kõrgustik", "LOC", (), "tartu", "nature"),
    GazetteerEntry("Paganamaa", "LOC", (), "vro", "nature"),
    GazetteerEntry("Meenikunno", "LOC", ("Meenikunno suu", "Meenikunno raba"), "vro", "nature"),
    GazetteerEntry("Hinni kanjon", "LOC", (), "vro", "nature"),
    GazetteerEntry("Piusa koopaq", "LOC", ("Piusa koopad",), "seto", "nature"),
    # --- ORG: South Estonian institutions, municipalities & media ---
    GazetteerEntry("Võro Instituut", "ORG", ("Võru Instituut",), "vro", "institution"),
    GazetteerEntry("Võro Selts", "ORG", ("Võro Selts VKKF",), "vro", "institution"),
    GazetteerEntry("Seto Instituut", "ORG", (), "seto", "institution"),
    GazetteerEntry("Seto Kongress", "ORG", (), "seto", "institution"),
    GazetteerEntry("Seto Kuningriik", "ORG", (), "seto", "institution"),
    GazetteerEntry("Setomaa Liit", "ORG", (), "seto", "institution"),
    GazetteerEntry("Mulgi Kultuuri Instituut", "ORG", (), "mulgi", "institution"),
    GazetteerEntry("Mulgimaa Arenduskoda", "ORG", (), "mulgi", "institution"),
    GazetteerEntry("Tarto Ülikool", "ORG", ("Tarto Ülikuul", "Tartu Ülikool"), "tartu", "institution"),
    GazetteerEntry("Uma Leht", "ORG", (), "vro", "media"),
    GazetteerEntry("Setomaa aoleht", "ORG", ("Ajaleht Setomaa",), "seto", "media"),
    GazetteerEntry("Eesti Keele Instituut", "ORG", (), "shared", "institution"),
    GazetteerEntry("Eesti Kirändüsmuusõum", "ORG", ("Eesti Kirjandusmuuseum",), "shared", "institution"),
    GazetteerEntry("Eesti Rahva Muuseum", "ORG", ("Eesti Rahva Muusõum",), "shared", "institution"),
    GazetteerEntry("Võro Liinavalitsus", "ORG", ("Võru Linnavalitsus",), "vro", "municipality"),
    GazetteerEntry("Setomaa Vald", "ORG", (), "seto", "municipality"),
    GazetteerEntry("Rõugõ Vald", "ORG", ("Rõuge Vald",), "vro", "municipality"),
    GazetteerEntry("Põlva Vald", "ORG", (), "vro", "municipality"),
    GazetteerEntry("Räpinä Vald", "ORG", ("Räpina Vald",), "vro", "municipality"),
    GazetteerEntry("Antsla Vald", "ORG", (), "vro", "municipality"),
    GazetteerEntry("Võro Vald", "ORG", ("Võru Vald",), "vro", "municipality"),
    GazetteerEntry("Mulgi Vald", "ORG", (), "mulgi", "municipality"),
    GazetteerEntry("Tõrva Vald", "ORG", (), "mulgi", "municipality"),
    GazetteerEntry("Viljandi Vald", "ORG", (), "mulgi", "municipality"),
    GazetteerEntry("Võromaa Arenduskeskus", "ORG", (), "vro", "institution"),
    GazetteerEntry("Uma Pido", "ORG", (), "vro", "institution"),
    GazetteerEntry("Võro Kannel", "ORG", ("Kultuurimaja Kannel",), "vro", "institution"),
    GazetteerEntry("Seto Talomuusõum", "ORG", ("Seto Talumuuseum",), "seto", "institution"),
    GazetteerEntry("Mõnistõ Talorahvamuusõum", "ORG", ("Mõniste Talurahvamuuseum",), "vro", "institution"),
    GazetteerEntry("Karilatsi Vabaõhumuusõum", "ORG", ("Karilatsi Vabaõhumuuseum",), "vro", "institution"),
    # --- PER: Notable South Estonian cultural & literary figures ---
    GazetteerEntry("Friedrich Reinhold Kreutzwald", "PER", ("Kreutzwald",), "vro", "person"),
    GazetteerEntry("Jaan Lattik", "PER", (), "vro", "person"),
    GazetteerEntry("Hendrik Adamson", "PER", (), "mulgi", "person"),
    GazetteerEntry("Kauksi Ülle", "PER", (), "vro", "person"),
    GazetteerEntry("Jan Rahman", "PER", (), "vro", "person"),
    GazetteerEntry("Contra", "PER", ("Margus Konnula",), "vro", "person"),
    GazetteerEntry("Raimond Kolk", "PER", (), "vro", "person"),
    GazetteerEntry("Bernard Kangro", "PER", (), "vro", "person"),
    GazetteerEntry("Artur Adson", "PER", (), "vro", "person"),
    GazetteerEntry("Jakob Hurt", "PER", (), "vro", "person"),
    GazetteerEntry("Anne Vabarna", "PER", (), "seto", "person"),
    GazetteerEntry("Hilana Taarka", "PER", (), "seto", "person"),
    GazetteerEntry("Paulopriit Voolaine", "PER", (), "seto", "person"),
    GazetteerEntry("Oskar Loorits", "PER", (), "shared", "person"),
    GazetteerEntry("Juhan Jaik", "PER", (), "vro", "person"),
    GazetteerEntry("Olavi Ruitlane", "PER", (), "vro", "person"),
    GazetteerEntry("Aapo Ilves", "PER", (), "vro", "person"),
    GazetteerEntry("Nikolai Baturin", "PER", (), "mulgi", "person"),
    GazetteerEntry("August Kitzberg", "PER", (), "mulgi", "person"),
)

# Characters stripped during stem normalization (glottal/palatalization markers)
_GLOTTAL_STRIP = str.maketrans("", "", "'’‘ʼ´")

# South Estonian case suffixes ordered longest-first for inflectional stem matching
_CASE_SUFFIXES: tuple[str, ...] = (
    "ldaq", "lda",
    "llõ", "lle",
    "sse",
    "gaq", "ga",
    "niq", "ni",
    "st", "lt", "lõ", "le", "he", "hn", "ta", "tä", "na", "nä", "ks",
    "h", "n", "l", "s", "t", "d",
)

# Common oblique stem alternations for South Estonian nominal heads
_OBLIQUE_HEAD_VARIANTS: dict[str, tuple[str, ...]] = {
    "instituut": ("instituudi", "instituuti"),
    "ülikool": ("ülikooli",),
    "ülikuul": ("ülikooli", "ülikuuli"),
    "kool": ("kooli",),
    "kuul": ("kooli", "kuuli"),
    "kuningriik": ("kuningriigi", "kuningriiki"),
    "vald": ("valla", "valda"),
    "selts": ("seltsi",),
    "ühing": ("ühingu", "ühingü"),
    "kongress": ("kongressi",),
    "muusõum": ("muusõumi",),
    "muuseum": ("muuseumi",),
    "liinavalitsus": ("liinavalitsusõ", "liinavalitsuse"),
    "linnavalitsus": ("linnavalitsuse",),
    "keskus": ("keskusõ", "keskuse"),
    "sihtasutus": ("sihtasutusõ", "sihtasutuse"),
    "kogokund": ("kogokunna",),
    "kogukond": ("kogukonna",),
    "teater": ("teatri",),
    "leht": ("lehe",),
    "aoleht": ("aolehe",),
    "ajaleht": ("ajalehe",),
    "pido": ("peo",),
    "liit": ("liidu",),
    "koda": ("koja",),
    "järv": ("järve",),
    "jõgi": ("jõõ", "jõe"),
    "mägi": ("mäe",),
    "rahvuspark": ("rahvuspargi",),
    "kõrgustik": ("kõrgustigu", "kõrgustiku"),
    "korgustik": ("korgustigu", "korgustiku"),
    "taivaskoda": ("taivaskoja",),
    "taevaskoda": ("taevaskoja",),
    "munamägi": ("munamäe",),
    "emäjõgi": ("emäjõõ", "emäjõe"),
    "emajõgi": ("emajõe",),
    "imäjõgi": ("imäjõõ",),
    "mustjõgi": ("mustjõõ", "mustjõe"),
    "võrtsjärv": ("võrtsjärve",),
    "lämmijärv": ("lämmijärve",),
    "pühäjärv": ("pühäjärve",),
    "pühajärv": ("pühajärve",),
    "talliin": ("talliina",),
    "tallinn": ("tallinna",),
    "suur": ("suurõ", "suure"),
    "koopaq": ("koopidõ", "koopide", "koobastõ"),
    "koopad": ("koobaste",),
    "kannel": ("kandlõ", "kandle"),
}

# Rule triggers: LOC geographic compound suffixes
_LOC_SUFFIXES: tuple[str, ...] = (
    "kõrgustik", "korgustik", "rahvuspark",
    "mõisa", "mõis",
    "külä", "küla",
    "mägi", "mäe",
    "järv", "järve",
    "jõgi", "jõõ", "jõe",
    "saarõ", "saare", "saar",
    "lahõ", "lahe", "laht",
    "maa",
    "org", "oro", "oru",
    "suu", "soo",
)

# Multi-word LOC head words (e.g. "Obinitsa külä", "Vagula järveh")
_LOC_HEAD_WORDS: frozenset[str] = frozenset({
    "külä", "küla", "järv", "järve", "jõgi", "jõõ", "jõe",
    "mägi", "mäe", "mõisa", "mõis", "rahvuspark", "rahvuspargi",
    "kõrgustik", "korgustik", "suu", "soo", "raba", "saar", "saarõ", "saare",
})

_LOC_RULE_STOPWORDS: frozenset[str] = frozenset({
    "kodomaa", "kodumaa", "isamaa", "esämaa", "maailm", "maailma",
    "põllumaa", "põllumaad", "karjamaa", "heinamaa", "hainamaa", "metsamaa", "mõtsamaa",
    "vaesõmaa", "tüümaa", "sünnümaa", "sünnimaa", "välismaa", "välämaa",
    "käesuu", "kõrvasuu",
})

# Rule triggers: ORG head words (normalized stems + oblique forms)
_ORG_HEAD_WORDS: frozenset[str] = frozenset({
    "instituut", "instituudi", "instituuti",
    "selts", "seltsi",
    "ühing", "ühingu", "ühingü",
    "kool", "kuul", "kooli", "kuuli",
    "ülikool", "ülikuul", "ülikooli", "ülikuuli",
    "muusõum", "muusõumi", "muuseum", "muuseumi",
    "vald", "valla", "valda",
    "liinavalitsus", "liinavalitsusõ", "liinavalitsuse",
    "linnavalitsus", "linnavalitsuse",
    "kogokund", "kogokunna", "kogukond", "kogukonna",
    "kongress", "kongressi",
    "kuningriik", "kuningriigi", "kuningriiki",
    "teatri", "teater",
    "aoleht", "aolehe", "ajaleht", "ajalehe",
    "rahvamaja", "kultuurimaja",
    "keskus", "keskusõ", "keskuse",
    "kogo", "kogu",
    "sihtasutus", "sihtasutusõ", "sihtasutuse",
    "arenduskoda", "arenduskoja", "arenduskeskus", "arenduskeskusõ",
    "mtü", "oü", "as",
})

_ORG_PREFIX_MARKERS: frozenset[str] = frozenset({"mtü", "oü", "as", "sa"})

# Rule triggers: PER titles / roles (normalized)
_PER_TITLE_TRIGGERS: frozenset[str] = frozenset({
    "hr", "pr", "dr", "prof",
    "sootska", "ülembsootska",
    "kuningas", "kuninga",
    "oppaja", "opõtaja", "õpetaja",
    "kiränik", "kiränigu", "kirjanik", "kirjaniku",
    "laulik", "lauligu", "lauliku",
    "esimiis", "esimehe", "esimees",
    "vanõmb", "vanõmba", "vanem", "vanema",
    "preestri", "preester",
    "vallavanõmb", "vallavanõmba", "vallavanem",
    "liinapää", "linnapea",
})

# Stopwords that must not initiate or appear inside generic PER / ORG rule spans
_COMMON_STOPWORDS: frozenset[str] = frozenset({
    # Pronouns & demonstratives
    "ma", "sa", "tä", "ta", "mi", "ti", "nä", "na", "mullõ", "sullõ", "tälle",
    "minä", "sinä", "timä", "meie", "teie", "nemä", "nääq", "see", "seo", "tuu", "too",
    "neo", "nuu", "nuuq", "kiä", "kes", "miä", "mis", "määne", "milline", "kõik", "kõgõ",
    "egä", "iga", "mõni", "mitu", "uma", "oma", "tõõnõ", "tõine", "teine", "esi", "ise",
    # Conjunctions, adverbs, particles, prepositions
    "ja", "ning", "vai", "või", "aga", "agaq", "ent", "kuid", "ku", "kui", "et", "sis", "sõs", "siis",
    "ka", "kah", "kaq", "jo", "juba", "viil", "veel", "nüüd", "parhilla", "parhillaq", "praegu",
    "väega", "väga", "pall'o", "pallo", "palju", "veidü", "vähe", "hästi", "hää", "hea",
    "sääl", "seal", "siin", "siih", "koh", "kus", "kohe", "kuhu", "kust", "kõrraga",
    "är", "ärq", "ära", "üle", "alla", "ette", "taadõ", "taha", "mano", "man", "mann", "juures",
    "pääle", "pääl", "peal", "peale", "seen", "seeh", "sees", "siseh", "kõrval", "lähkül",
    "inneskidse", "innemb", "enne", "pärast", "peräst", "kooni", "kuni", "vastu", "vasta",
    "ilma", "kuiq", "nigu", "nagu", "küll", "küllä", "vast", "vaid", "mitte", "ei", "olõ-i",
    # Common verbs (sentence starters)
    "om", "on", "oll", "olli", "oli", "olõ", "ole", "olõs", "oleks", "saa", "sai", "saava",
    "tulõ", "tuli", "tull", "läts", "lää", "käve", "käü", "tegi", "tege", "ütel", "ütle",
    "kõnõl", "elä", "eläs", "elas", "näkk", "näge", "pidi", "pidä", "piät", "võtt", "võt",
    "and", "andsõ", "jää", "jäi", "nakas", "hakkas", "loet", "loeti", "kuts", "kutsuti",
    # Numbers & quantifiers
    "üts", "üits", "üks", "kats", "kaits", "kaks", "kolm", "neli", "nelli", "viis", "kuus",
    "säidse", "säitse", "seitse", "katõsa", "kaheksa", "ütesä", "üheksa", "kümme", "sada", "tuhat",
    "edimäne", "esimene", "kolmas",
    # Common nouns that often start sentences
    "aastak", "aasta", "päiv", "päev", "üü", "öö", "hummok", "hommik", "õdak", "õhtu",
    "inemiisi", "inemine", "inimene", "rahvas", "kiil", "keel", "miis", "mees", "naanõ", "naine",
    "lats", "laps", "imä", "ema", "esä", "isa", "vana", "vahtsõnõ", "uus", "suur", "väikene",
    "kodo", "kodu", "maja", "talo", "talu", "liin", "linn", "külä", "küla", "mõts", "mets",
    "tüü", "töö", "aig", "aeg", "kotus", "koht", "sõna", "raamat", "laul", "pido", "pidu",
    "kontor", "kool", "kuul", "vald", "riik",
}) | frozenset(MONTH_STEMS) | frozenset(WEEKDAY_STEMS) | frozenset(
    k.translate(_GLOTTAL_STRIP) for k in RELATIVE_DATES
)

_CAPITALIZED_WORD_RE = re.compile(r"^[A-ZÕÄÖÜŠŽ][^\W\d_]*$", re.UNICODE)


def _normalize_token(word: str) -> str:
    """Normalize a single word token to NFC, lowercase, stripped glottals, `y -> õ`."""
    norm = unicodedata.normalize("NFC", word).casefold()
    norm = norm.translate(_GLOTTAL_STRIP)
    return norm.replace("y", "õ")


def _candidate_stems(word: str) -> tuple[str, ...]:
    """Return normalized form plus case-stripped candidate stems (longest/exact first)."""
    norm = _normalize_token(word)
    stems: list[str] = [norm]
    for suffix in _CASE_SUFFIXES:
        if norm.endswith(suffix) and len(norm) - len(suffix) >= 3:
            stem = norm[: -len(suffix)]
            if stem not in stems:
                stems.append(stem)
    return tuple(stems)


def _expand_entry_variants(words: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Expand normalized token tuple with oblique head variants for South Estonian inflection."""
    variants: list[tuple[str, ...]] = [words]
    if not words:
        return variants
    last = words[-1]
    if last in _OBLIQUE_HEAD_VARIANTS:
        for alt in _OBLIQUE_HEAD_VARIANTS[last]:
            variants.append((*words[:-1], alt))
    if len(words) >= 2 and words[0] in _OBLIQUE_HEAD_VARIANTS:
        for alt0 in _OBLIQUE_HEAD_VARIANTS[words[0]]:
            variants.append((alt0, *words[1:]))
            if last in _OBLIQUE_HEAD_VARIANTS:
                for alt_last in _OBLIQUE_HEAD_VARIANTS[last]:
                    variants.append((alt0, *words[1:-1], alt_last))
    return variants


def _horizontal_gap(text: str, left: Token, right: Token) -> bool:
    """Return True if two adjacent tokens are separated only by horizontal whitespace."""
    gap = text[left.end : right.start]
    return bool(gap) and all(ch in " \t" for ch in gap)


def _is_capitalized_name_token(token: Token) -> bool:
    """Return True if token is a capitalized word suitable for a proper name (not an all-caps acronym)."""
    if token.kind != "word" or not token.text:
        return False
    first = token.text[0]
    if not first.isupper():
        return False
    # Exclude all-caps acronyms of length >= 2 (e.g. MTÜ, OÜ, EUR)
    letters = [ch for ch in token.text if ch.isalpha()]
    return not (len(letters) >= 2 and all(ch.isupper() for ch in letters))


_DATA_DIR = Path(__file__).resolve().parent / "data"
_BUNDLED_GAZETTEER_PATH = _DATA_DIR / "gazetteer.jsonl.gz"
_BUNDLED_NAMES_PATH = _DATA_DIR / "names.json.gz"

# Fallback minimal name sets used only if names.json.gz is not present on disk
_FALLBACK_GIVEN_NAMES: frozenset[str] = frozenset({
    "kaisa", "ülle", "triin", "kadri", "maarja", "anne", "marju", "mari", "mai",
    "jaan", "jüri", "peeter", "piitre", "indrek", "rein", "jakob", "artur", "jan",
})
_FALLBACK_SURNAMES: frozenset[str] = frozenset({
    "kuslapuu", "kauksi", "hargla", "vabarna", "kõivupuu", "tamm", "saar",
    "sepp", "mägi", "kask", "karu", "kivi", "lohe", "hurt", "hurda", "järvelill",
})
_FALLBACK_COMMON_WORD_NAMES: frozenset[str] = frozenset({
    "mai", "lohe", "karu", "kivi", "tamm", "kask", "lill", "mets", "mõts",
    "puu", "kuslapuu", "mägi", "org", "saar", "järv", "jõgi", "mari",
})

# Pure function stopwords that cannot follow a person title (unlike month/noun names like Mai, Karu, Lohe)
_TITLE_STOPWORDS: frozenset[str] = frozenset({
    "ma", "sa", "tä", "ta", "mi", "ti", "nä", "na", "see", "seo", "tuu", "too",
    "kiä", "kes", "miä", "mis", "ja", "ning", "vai", "või", "aga", "et", "ku",
    "kui", "om", "on", "oll", "olli", "oli", "ei", "ka", "kah", "kaq", "sis",
    "siis", "sääl", "seal", "siin", "siih", "koh", "kus", "är", "ärq", "ära",
})

_BUNDLED_GAZETTEER_CACHE: tuple[GazetteerEntry, ...] | None = None
_DEFAULT_INDEX_CACHE: tuple[tuple[GazetteerEntry, ...], dict[tuple[str, ...], GazetteerEntry], int] | None = None
_NAME_DB_CACHE: tuple[frozenset[str], frozenset[str], frozenset[str]] | None = None


def _load_bundled_gazetteer() -> tuple[GazetteerEntry, ...]:
    """Lazily load bundled `data/gazetteer.jsonl.gz` if present."""
    global _BUNDLED_GAZETTEER_CACHE
    if _BUNDLED_GAZETTEER_CACHE is not None:
        return _BUNDLED_GAZETTEER_CACHE
    if not _BUNDLED_GAZETTEER_PATH.exists():
        _BUNDLED_GAZETTEER_CACHE = ()
        return _BUNDLED_GAZETTEER_CACHE
    loaded: list[GazetteerEntry] = []
    with gzip.open(_BUNDLED_GAZETTEER_PATH, "rt", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            canonical = obj.get("canonical") or obj.get("name")
            label = obj.get("label")
            if not canonical or not label:
                continue
            aliases_raw = obj.get("aliases", ())
            aliases = tuple(str(a) for a in aliases_raw) if aliases_raw else ()
            loaded.append(
                GazetteerEntry(
                    canonical=str(canonical),
                    label=str(label),
                    aliases=aliases,
                    lang=str(obj.get("lang", "shared")),
                    category=str(obj.get("category", "")),
                )
            )
    _BUNDLED_GAZETTEER_CACHE = tuple(loaded)
    return _BUNDLED_GAZETTEER_CACHE


def _load_name_db() -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Lazily load bundled `data/names.json.gz` (given_names, surnames, common_word_names)."""
    global _NAME_DB_CACHE
    if _NAME_DB_CACHE is not None:
        return _NAME_DB_CACHE
    if not _BUNDLED_NAMES_PATH.exists():
        _NAME_DB_CACHE = (_FALLBACK_GIVEN_NAMES, _FALLBACK_SURNAMES, _FALLBACK_COMMON_WORD_NAMES)
        return _NAME_DB_CACHE
    with gzip.open(_BUNDLED_NAMES_PATH, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    given = frozenset(payload.get("given_names", ()))
    surnames = frozenset(payload.get("surnames", ()))
    common = frozenset(payload.get("common_word_names", ()))
    _NAME_DB_CACHE = (given, surnames, common)
    return _NAME_DB_CACHE


def _index_entries_into(
    entries: Iterable[GazetteerEntry],
    target_entries: list[GazetteerEntry],
    target_index: dict[tuple[str, ...], GazetteerEntry],
    max_ngram: int,
) -> int:
    for entry in entries:
        target_entries.append(entry)
        for form in entry.forms():
            parts = tuple(_normalize_token(t.text) for t in span_tokenize(form) if t.kind == "word")
            if not parts:
                continue
            max_ngram = max(max_ngram, len(parts))
            for variant in _expand_entry_variants(parts):
                target_index[variant] = entry
    return max_ngram


def _get_default_index() -> tuple[tuple[GazetteerEntry, ...], dict[tuple[str, ...], GazetteerEntry], int]:
    """Build and cache the default gazetteer index (bundled gzip + curated DEFAULT_GAZETTEER)."""
    global _DEFAULT_INDEX_CACHE
    if _DEFAULT_INDEX_CACHE is not None:
        return _DEFAULT_INDEX_CACHE
    entries_list: list[GazetteerEntry] = []
    index: dict[tuple[str, ...], GazetteerEntry] = {}
    max_ngram = 1
    # Load bundled gazetteer first so curated DEFAULT_GAZETTEER entries take precedence on collisions
    max_ngram = _index_entries_into(_load_bundled_gazetteer(), entries_list, index, max_ngram)
    max_ngram = _index_entries_into(DEFAULT_GAZETTEER, entries_list, index, max_ngram)
    _DEFAULT_INDEX_CACHE = (tuple(entries_list), index, max_ngram)
    return _DEFAULT_INDEX_CACHE


@dataclass(frozen=True, slots=True)
class _Candidate:
    label: str
    start: int
    end: int
    text: str
    priority: int  # 3 = gazetteer / name-db pair, 2 = explicit rule, 1 = generic 2-word PER
    metadata: tuple[tuple[str, Any], ...] = ()


class GazetteerNER:
    """Lightweight South Estonian Gazetteer + Rule-based NER matcher.

    Implements `Backend` (`__call__(text, lang) -> Annotation`) so it plugs directly into
    `Pipeline("vro", annotation=GazetteerNER())`, and exposes `extract(text, lang) -> list[Entity]`
    for direct entity extraction.
    """

    def __init__(
        self,
        entries: Iterable[GazetteerEntry] | None = None,
        *,
        include_defaults: bool = True,
        enable_rules: bool = True,
    ) -> None:
        self.enable_rules = enable_rules
        self._given_names, self._surnames, self._common_word_names = _load_name_db()
        if include_defaults:
            default_entries, default_index, default_max = _get_default_index()
            self._entries: list[GazetteerEntry] = list(default_entries)
            self._index: dict[tuple[str, ...], GazetteerEntry] = dict(default_index)
            self._max_ngram: int = default_max
        else:
            self._entries = []
            self._index = {}
            self._max_ngram = 1
        if entries is not None:
            self.add_entries(entries)

    @property
    def entries(self) -> tuple[GazetteerEntry, ...]:
        return tuple(self._entries)

    def add_entry(self, entry: GazetteerEntry) -> None:
        """Add a single `GazetteerEntry` and index its canonical form, aliases, and oblique stems."""
        self._entries.append(entry)
        for form in entry.forms():
            parts = tuple(_normalize_token(t.text) for t in span_tokenize(form) if t.kind == "word")
            if not parts:
                continue
            self._max_ngram = max(self._max_ngram, len(parts))
            for variant in _expand_entry_variants(parts):
                # Keep earlier/more-specific entries if exact same key exists, unless overridden by custom add
                self._index[variant] = entry

    def add_entries(self, entries: Iterable[GazetteerEntry]) -> None:
        """Add multiple `GazetteerEntry` items to the gazetteer."""
        for entry in entries:
            self.add_entry(entry)

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        *,
        include_defaults: bool = True,
        enable_rules: bool = True,
    ) -> GazetteerNER:
        """Load custom gazetteer entries from a UTF-8 JSONL or `.jsonl.gz` file."""
        file_path = Path(path).expanduser()
        loaded: list[GazetteerEntry] = []
        opener = gzip.open if file_path.suffix == ".gz" else open
        with opener(file_path, "rt", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, 1):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                canonical = obj.get("canonical") or obj.get("name")
                label = obj.get("label")
                if not canonical or not label:
                    raise ValueError(f"Line {line_no} in {file_path} requires 'canonical' (or 'name') and 'label'.")
                aliases_raw = obj.get("aliases", ())
                aliases = tuple(str(a) for a in aliases_raw) if aliases_raw else ()
                loaded.append(
                    GazetteerEntry(
                        canonical=str(canonical),
                        label=str(label),
                        aliases=aliases,
                        lang=str(obj.get("lang", "shared")),
                        category=str(obj.get("category", "")),
                    )
                )
        return cls(loaded, include_defaults=include_defaults, enable_rules=enable_rules)

    def _is_surname_first_tokens(
        self,
        s1_stems: tuple[str, ...],
        s2_stems: tuple[str, ...],
    ) -> bool:
        """Return True if a 2-word token pair is in South Estonian `Surname GivenName` order."""
        if not s1_stems or not s2_stems:
            return False
        s1_norm = s1_stems[0]
        is_sf = s1_norm in self._surnames and any(s in self._given_names for s in s2_stems)
        is_gf = s1_norm in self._given_names and any(s in self._surnames for s in s2_stems)
        if is_sf and not is_gf:
            return True
        # Disambiguate when both directions are technically possible
        return bool(is_sf and s1_norm in self._common_word_names and s2_stems[0] not in self._common_word_names)

    def _match_gazetteer(
        self,
        text: str,
        tokens: tuple[Token, ...],
        stem_cache: list[tuple[str, ...]],
    ) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        n = len(tokens)

        for i in range(n):
            tok = tokens[i]
            if tok.kind != "word" or not tok.text[0].isupper():
                continue
            max_len = min(self._max_ngram, n - i)
            # Check n-grams starting at i (only contiguous horizontal-whitespace word spans)
            for length in range(1, max_len + 1):
                end_idx = i + length - 1
                if tokens[end_idx].kind != "word":
                    break
                if length > 1 and not _horizontal_gap(text, tokens[end_idx - 1], tokens[end_idx]):
                    break

                entry = self._lookup_span(stem_cache, i, length)
                if entry is not None:
                    # Common-word ambiguity guard: never emit single-word PER for a common-word name
                    if length == 1 and entry.label == "PER" and stem_cache[i][0] in self._common_word_names:
                        continue
                    start_char = tokens[i].start
                    end_char = tokens[end_idx].end
                    meta_items: list[tuple[str, Any]] = [
                        ("canonical", entry.canonical),
                        ("lang", entry.lang),
                        ("category", entry.category),
                    ]
                    if (
                        length == 2
                        and entry.label == "PER"
                        and self._is_surname_first_tokens(stem_cache[i], stem_cache[i + 1])
                    ):
                        meta_items.append(("order", "surname_first"))
                    candidates.append(
                        _Candidate(
                            label=entry.label,
                            start=start_char,
                            end=end_char,
                            text=text[start_char:end_char],
                            priority=3,
                            metadata=tuple(meta_items),
                        )
                    )
        return candidates

    def _lookup_span(
        self,
        stem_cache: list[tuple[str, ...]],
        start: int,
        length: int,
    ) -> GazetteerEntry | None:
        if length == 1:
            for stem in stem_cache[start]:
                entry = self._index.get((stem,))
                if entry is not None:
                    return entry
            return None

        # Multi-word match: allow inflectional stem stripping on the last word (and first word if 2-word)
        middle = tuple(stem_cache[k][0] for k in range(start + 1, start + length - 1))
        first_stems = stem_cache[start]
        last_stems = stem_cache[start + length - 1]
        for s_first in first_stems:
            for s_last in last_stems:
                key = (s_first, *middle, s_last)
                entry = self._index.get(key)
                if entry is not None:
                    return entry
        return None

    def _match_loc_rules(self, text: str, tokens: tuple[Token, ...]) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        n = len(tokens)
        for i, tok in enumerate(tokens):
            if tok.kind != "word" or not _is_capitalized_name_token(tok):
                continue
            stems = _candidate_stems(tok.text)
            norm = stems[0]
            if norm in _COMMON_STOPWORDS or norm in _LOC_RULE_STOPWORDS:
                continue

            # Single-word compound geographic suffix (require prefix len >= 2 before head)
            matched_suffix = False
            for stem in stems:
                if stem in _LOC_RULE_STOPWORDS:
                    break
                for suf in _LOC_SUFFIXES:
                    if stem.endswith(suf) and len(stem) - len(suf) >= 2:
                        candidates.append(_Candidate("LOC", tok.start, tok.end, tok.text, priority=2))
                        matched_suffix = True
                        break
                if matched_suffix:
                    break

            # Two-word geographic phrase: <Capitalized> <geo_head> (e.g. "Obinitsa külä", "Vagula järveh")
            if i + 1 < n and tokens[i + 1].kind == "word" and _horizontal_gap(text, tok, tokens[i + 1]):
                next_stems = _candidate_stems(tokens[i + 1].text)
                if any(s in _LOC_HEAD_WORDS for s in next_stems):
                    end_char = tokens[i + 1].end
                    candidates.append(_Candidate("LOC", tok.start, end_char, text[tok.start:end_char], priority=2))
        return candidates

    def _match_org_rules(self, text: str, tokens: tuple[Token, ...]) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        n = len(tokens)

        # Prefix form: MTÜ / OÜ / AS / SA + 1..4 capitalized words
        for i, tok in enumerate(tokens):
            if tok.kind != "word":
                continue
            norm = _normalize_token(tok.text)
            if norm in _ORG_PREFIX_MARKERS and tok.text.isupper():
                j = i + 1
                while (
                    j < n
                    and j - i <= 4
                    and tokens[j].kind == "word"
                    and _horizontal_gap(text, tokens[j - 1], tokens[j])
                    and tokens[j].text[0].isupper()
                ):
                    j += 1
                if j > i + 1:
                    end_char = tokens[j - 1].end
                    candidates.append(_Candidate("ORG", tok.start, end_char, text[tok.start:end_char], priority=2))

        # Suffix form: 1..4 preceding capitalized words + ORG trigger word
        for i, tok in enumerate(tokens):
            if tok.kind != "word":
                continue
            stems = _candidate_stems(tok.text)
            if not any(s in _ORG_HEAD_WORDS for s in stems):
                continue
            # If the trigger is an acronym like MTÜ/OÜ/AS, require uppercase
            if stems[0] in _ORG_PREFIX_MARKERS and not tok.text.isupper():
                continue

            # Walk left up to 4 capitalized name tokens
            left = i
            while (
                left > 0
                and i - left < 4
                and tokens[left - 1].kind == "word"
                and _horizontal_gap(text, tokens[left - 1], tokens[left])
                and _is_capitalized_name_token(tokens[left - 1])
                and _normalize_token(tokens[left - 1].text) not in _COMMON_STOPWORDS
                and _normalize_token(tokens[left - 1].text) not in _PER_TITLE_TRIGGERS
            ):
                left -= 1

            if left < i:
                start_char = tokens[left].start
                end_char = tok.end
                candidates.append(_Candidate("ORG", start_char, end_char, text[start_char:end_char], priority=2))

        return candidates

    def _match_per_title_rules(
        self,
        text: str,
        tokens: tuple[Token, ...],
        stem_cache: list[tuple[str, ...]],
    ) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        n = len(tokens)
        for i, tok in enumerate(tokens):
            if tok.kind != "word":
                continue
            stems = stem_cache[i]
            if not any(s in _PER_TITLE_TRIGGERS for s in stems):
                continue

            # Skip optional trailing period after abbreviated titles (hr., pr., dr., prof.)
            j = i + 1
            if j < n and tokens[j].text == "." and tokens[j].start == tok.end:
                j += 1
            if j >= n or tokens[j].kind != "word":
                continue
            prev_for_gap = tokens[j - 1]
            if not _horizontal_gap(text, prev_for_gap, tokens[j]):
                continue
            if not _is_capitalized_name_token(tokens[j]):
                continue
            first_norm = stem_cache[j][0]
            # Explicit person titles unlock common-word names (e.g. "pr Mai", "kiränik Lohe", "oppaja Karu")
            if first_norm in _TITLE_STOPWORDS:
                continue
            if (
                first_norm in _COMMON_STOPWORDS
                and first_norm not in self._common_word_names
                and first_norm not in self._given_names
                and first_norm not in self._surnames
            ):
                continue

            # Capture 1 or 2 capitalized name tokens
            end_idx = j
            if (
                j + 1 < n
                and tokens[j + 1].kind == "word"
                and _horizontal_gap(text, tokens[j], tokens[j + 1])
                and _is_capitalized_name_token(tokens[j + 1])
                and stem_cache[j + 1][0] not in _TITLE_STOPWORDS
                and (
                    stem_cache[j + 1][0] not in _COMMON_STOPWORDS
                    or stem_cache[j + 1][0] in self._common_word_names
                    or stem_cache[j + 1][0] in self._given_names
                    or stem_cache[j + 1][0] in self._surnames
                )
                and not any(s in _ORG_HEAD_WORDS for s in stem_cache[j + 1])
            ):
                end_idx = j + 1

            start_char = tokens[j].start
            end_char = tokens[end_idx].end
            meta: tuple[tuple[str, Any], ...] = ()
            if end_idx == j + 1 and self._is_surname_first_tokens(stem_cache[j], stem_cache[j + 1]):
                meta = (("order", "surname_first"),)
            candidates.append(
                _Candidate("PER", start_char, end_char, text[start_char:end_char], priority=2, metadata=meta)
            )
        return candidates

    def _match_name_db_per(
        self,
        text: str,
        tokens: tuple[Token, ...],
        stem_cache: list[tuple[str, ...]],
    ) -> list[_Candidate]:
        """Match 2-word person names using the name database in both South Estonian
        (`Surname GivenName`, e.g. `Kuslapuu Kaisa`, `Kuslapuu Kaisaga`) and standard
        (`GivenName Surname`, e.g. `Kaisa Kuslapuu`, `Kaisa Kuslapuulõ`) orders.
        """
        candidates: list[_Candidate] = []
        n = len(tokens)
        for i in range(n - 1):
            t1, t2 = tokens[i], tokens[i + 1]
            if len(t1.text) < 2 or len(t2.text) < 2:
                continue
            if not (_is_capitalized_name_token(t1) and _is_capitalized_name_token(t2)):
                continue
            if not _horizontal_gap(text, t1, t2):
                continue

            s1 = stem_cache[i]
            s2 = stem_cache[i + 1]
            s1_norm, s2_norm = s1[0], s2[0]
            if (
                s1_norm in _TITLE_STOPWORDS
                or s2_norm in _TITLE_STOPWORDS
                or any(s in _PER_TITLE_TRIGGERS for s in s1)
                or any(s in _ORG_HEAD_WORDS for s in s1)
                or any(s in _ORG_HEAD_WORDS for s in s2)
                or any(s in _LOC_HEAD_WORDS for s in s2)
            ):
                continue

            # South Estonian Surname + GivenName (e.g. "Kuslapuu Kaisa", "Kuslapuu Kaisaga", "Hargla Indrek")
            is_surname_first = s1_norm in self._surnames and any(s in self._given_names for s in s2)
            # Standard GivenName + Surname (e.g. "Kaisa Kuslapuu", "Kaisa Kuslapuulõ", "Mai Tamm")
            is_given_first = s1_norm in self._given_names and any(s in self._surnames for s in s2)

            if not (is_surname_first or is_given_first):
                continue

            meta: tuple[tuple[str, Any], ...] = ()
            # When both orders are possible, a common-word first part suggests a surname.
            likely_surname = s1_norm in self._common_word_names and s2_norm not in self._common_word_names
            if is_surname_first and (not is_given_first or likely_surname):
                meta = (("order", "surname_first"),)

            candidates.append(
                _Candidate("PER", t1.start, t2.end, text[t1.start:t2.end], priority=3, metadata=meta)
            )
        return candidates

    def _match_generic_per_rules(
        self,
        text: str,
        tokens: tuple[Token, ...],
        stem_cache: list[tuple[str, ...]],
        blocked_ranges: list[tuple[int, int]],
    ) -> list[_Candidate]:
        """Match generic 2-word `FirstName LastName` sequences not overlapping LOC/ORG,
        stopwords, or unverified common-word names.
        """
        candidates: list[_Candidate] = []
        n = len(tokens)

        def is_blocked(start: int, end: int) -> bool:
            return any(not (end <= b_start or start >= b_end) for b_start, b_end in blocked_ranges)

        for i in range(n - 1):
            t1, t2 = tokens[i], tokens[i + 1]
            if len(t1.text) < 2 or len(t2.text) < 2:
                continue
            if not (_is_capitalized_name_token(t1) and _is_capitalized_name_token(t2)):
                continue
            if not _horizontal_gap(text, t1, t2):
                continue
            if is_blocked(t1.start, t1.end) or is_blocked(t2.start, t2.end):
                continue

            s1 = stem_cache[i]
            s2 = stem_cache[i + 1]
            if (
                s1[0] in _COMMON_STOPWORDS
                or s2[0] in _COMMON_STOPWORDS
                or s1[0] in self._common_word_names
                or s2[0] in self._common_word_names
                or any(s in _PER_TITLE_TRIGGERS for s in s1)
                or any(s in _ORG_HEAD_WORDS for s in s1)
                or any(s in _ORG_HEAD_WORDS for s in s2)
                or any(s in _LOC_HEAD_WORDS for s in s2)
            ):
                continue

            candidates.append(_Candidate("PER", t1.start, t2.end, text[t1.start:t2.end], priority=1))
        return candidates

    @staticmethod
    def _resolve_overlaps(candidates: list[_Candidate]) -> list[Entity]:
        """Resolve overlapping spans: prefer longer span, then higher priority (gazetteer > rule)."""
        ordered = sorted(
            candidates,
            key=lambda c: (-(c.end - c.start), -c.priority, c.start),
        )
        kept: list[_Candidate] = []
        for cand in ordered:
            if any(not (cand.end <= k.start or cand.start >= k.end) for k in kept):
                continue
            kept.append(cand)
        kept.sort(key=lambda c: c.start)
        return [
            Entity(label=c.label, span=Span(c.start, c.end), text=c.text, metadata=dict(c.metadata))
            for c in kept
        ]

    def extract(self, text: str, lang: str = "vro") -> list[Entity]:
        """Extract non-overlapping named entities (`LOC`, `ORG`, `PER`) from South Estonian text."""
        variety(lang)
        if not text or not text.strip():
            return []

        tokens = tuple(span_tokenize(text))
        stem_cache: list[tuple[str, ...]] = [
            _candidate_stems(t.text) if t.kind == "word" else () for t in tokens
        ]
        candidates = self._match_gazetteer(text, tokens, stem_cache)

        if self.enable_rules:
            loc_rules = self._match_loc_rules(text, tokens)
            org_rules = self._match_org_rules(text, tokens)
            per_title_rules = self._match_per_title_rules(text, tokens, stem_cache)
            per_name_db = self._match_name_db_per(text, tokens, stem_cache)

            # Block generic 2-word PER from touching any LOC/ORG gazetteer or rule span
            blocked = [
                (c.start, c.end)
                for c in (*candidates, *loc_rules, *org_rules)
                if c.label in {"LOC", "ORG"}
            ]
            per_generic_rules = self._match_generic_per_rules(text, tokens, stem_cache, blocked)
            candidates.extend(loc_rules)
            candidates.extend(org_rules)
            candidates.extend(per_title_rules)
            candidates.extend(per_name_db)
            candidates.extend(per_generic_rules)

        return self._resolve_overlaps(candidates)

    def __call__(self, text: str, lang: str = "vro") -> Annotation:
        """Pipeline `Backend` hook returning an `Annotation` with extracted entities."""
        return Annotation(entities=tuple(self.extract(text, lang)))


_DEFAULT_NER: GazetteerNER | None = None


def extract_named_entities(
    text: str,
    lang: str = "vro",
    *,
    gazetteer: GazetteerNER | None = None,
) -> list[Entity]:
    """Convenience function to extract named entities using the default or a custom `GazetteerNER`."""
    global _DEFAULT_NER
    if gazetteer is None:
        if _DEFAULT_NER is None:
            _DEFAULT_NER = GazetteerNER()
        gazetteer = _DEFAULT_NER
    return gazetteer.extract(text, lang)
