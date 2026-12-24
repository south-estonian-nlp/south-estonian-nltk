#!/usr/bin/env python3
"""Reproducible builder for South Estonian NER gazetteer and name database.

Generates:
  - src/south_estonian_nltk/data/gazetteer.jsonl.gz  (LOC, ORG, PER entries)
  - src/south_estonian_nltk/data/names.json.gz       (given_names, surnames, common_word_names)

Sources:
  1. Wikidata items that have a Võro Wikipedia article: their types and article titles
  2. Wikidata SPARQL (South Estonian counties: Võru, Põlva, Valga, Viljandi, Tartu —
     villages, towns, parishes, water bodies, hills, municipalities, schools, museums,
     organizations, companies).
  3. Curated Estonian & South Estonian (Võro/Seto/Mulgi/Tartu) given names, surnames,
     and common-word ambiguity guard list.

All Wikidata content used here is CC0.

Usage:
  # Fetch from Wikidata, save the answers and build:
  python3 scripts/build_gazetteer.py --fetch --wikidata-cache wikidata.json

  # Build again from the saved answers (offline):
  python3 scripts/build_gazetteer.py --wikidata-cache wikidata.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "src" / "south_estonian_nltk" / "data"
GAZETTEER_OUT = DATA_DIR / "gazetteer.jsonl.gz"
NAMES_OUT = DATA_DIR / "names.json.gz"

_GLOTTAL_STRIP = str.maketrans("", "", "'’‘ʼ´")
_PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")
_VALID_NAME_RE = re.compile(r"^[A-ZÕÄÖÜŠŽ][^\d_]*$", re.UNICODE)

# Wikidata P31 -> (NER label, category)
P31_LOC_MAP: dict[str, str] = {
    # Settlements & administrative units
    "Q51049922": "village",      # village in Estonia
    "Q21507948": "village",      # former village in Estonia
    "Q532": "village",           # village
    "Q22674925": "village",      # former village
    "Q3257686": "village",       # locality
    "Q3744870": "town",          # small borough in Estonia (alevik)
    "Q15648836": "town",         # borough in Estonia (alev)
    "Q3957": "town",             # town
    "Q486972": "settlement",     # human settlement
    "Q515": "city",              # city
    "Q11881845": "city",         # city in Estonia (linn)
    "Q50809253": "town",         # town in Estonia (vallasisene linn)
    "Q1549591": "city",          # big city
    "Q51929311": "city",         # largest city
    "Q5119": "city",             # capital city
    "Q7930989": "city",          # city/town
    "Q109329953": "city",        # state city of Latvia
    # Historical parishes, nulks, counties, regions, countries
    "Q13358519": "parish",       # parish of Estonia (kihelkond)
    "Q12371197": "region",       # Setomaa nulk
    "Q189672": "county",         # county of Estonia (maakond)
    "Q1620908": "region",        # historical region
    "Q3502482": "region",        # cultural region
    "Q82794": "region",          # geographic region
    "Q5107": "region",           # continent
    "Q6256": "country",          # country
    "Q3624078": "country",       # sovereign state
    "Q23442": "island",          # island
    # Physical geography & landmarks
    "Q23397": "lake",            # lake
    "Q131681": "lake",           # reservoir
    "Q3215290": "lake",          # pond / artificial lake
    "Q4022": "river",            # river
    "Q47521": "stream",          # stream / oja
    "Q54050": "hill",            # hill
    "Q8502": "mountain",         # mountain
    "Q2066754": "manor",         # manor (mõis)
    "Q46169": "nature",          # national park
    "Q165": "sea",               # sea
    "Q34763": "peninsula",       # peninsula
    "Q23413": "castle",          # castle
    "Q16970": "church",          # church
}

P31_ORG_MAP: dict[str, str] = {
    "Q28122896": "municipality",   # former rural municipality of Estonia
    "Q26742250": "municipality",   # rural municipality of Estonia
    "Q612229": "municipality",     # municipality of Estonia
    "Q43229": "organization",      # organization
    "Q163740": "organization",     # nonprofit organization
    "Q2648750": "school",          # school in Estonia
    "Q3914": "school",             # school
    "Q3918": "university",         # university
    "Q33506": "museum",            # museum
    "Q11032": "media",             # newspaper
    "Q41298": "media",             # magazine
    "Q14350": "media",             # radio station
    "Q7278": "political_party",    # political party
    "Q4830453": "company",         # business
    "Q783794": "company",          # company
    "Q891723": "company",          # public company
    "Q7075": "library",            # library
    "Q24354": "theater",           # theater
    "Q245065": "organization",     # intergovernmental organization
    "Q484652": "organization",     # international organization
    "Q215380": "band",             # musical group
}

# Common-word names: words that are BOTH valid given/surnames AND ordinary words.
# Must NEVER be tagged as single-word PER (or noisy single-word LOC) on their own.
COMMON_WORD_NAMES: frozenset[str] = frozenset({
    "mai", "lohe", "karu", "kivi", "tamm", "kask", "lill", "mets", "mõts", "puu",
    "ilves", "rebane", "hunt", "põder", "kukk", "kana", "kala", "suvi", "talv",
    "sügis", "kevad", "kallas", "mägi", "org", "saar", "järv", "jõgi", "küla",
    "külä", "liiv", "rand", "väli", "põld", "kuusk", "mänd", "lepp", "toom",
    "õun", "mari", "leht", "oks", "juur", "koor", "roos", "tulp", "nelk", "sirel",
    "kull", "kotkas", "luik", "kass", "koer", "susi", "kõiv", "pedajas", "lõhmus",
    "hain", "vesi", "tuli", "tuul", "pilv", "täht", "kuu", "päiv", "kuld", "hõbe",
    "raud", "vask", "sild", "oja", "soo", "allik", "sepp", "kütt", "rüütel",
    "kroon", "ploom", "kirs", "teder", "vähi", "sikk", "palo", "sõmer", "kuslapuu",
    "õis", "pärn", "vaher", "laas", "nurk", "nurm", "niit", "salu", "känd", "känn",
    "sammal", "kõrs", "terä", "tera", "lumi", "jää", "udu", "vihm", "päike",
    "kõu", "pikne",
    # Additional ambiguous nouns / verbs / months / adjectives
    "juuli", "august", "mart", "märt", "kadri", "toomas",  # wait: keep given names distinct?
    "põhja", "lõuna", "ida", "lääne", "suur", "väike", "vana", "uus", "must",
    "valge", "punane", "roheline", "sinine", "kollane", "hall", "pruun",
    "mõisa", "mõis", "talu", "talo", "kodu", "kodo", "linn", "liin", "riik",
    "vald", "maakond", "kihelkond", "kihlkund", "aasta", "aastak", "päev",
    "öö", "üü", "hommik", "hummok", "õhtu", "õdak", "ilm", "maa", "taevas",
    "taivas", "meri", "laht", "neem", "mäe", "oru", "oro", "järve", "jõe",
    "jõõ", "saare", "saarõ", "metsa", "mõtsa", "põllu", "põllo", "liiva", "ranna", "kase", "tamme", "lepa", "pärna", "kuuse", "männi",
    "kõivu", "kõivo", "allika", "alliku", "sepa", "kuke", "hundi",
    "rebase", "ilvese", "põdra", "luige", "kulli", "kotka", "kassi", "koera",
    "lille", "roosi", "õuna", "marja", "lehe", "oksa",
    "juure", "koore", "kulla", "hõbeda", "raua", "silla", "vahi", "paju",
    "haav", "haava", "pihl", "pihla", "pihlakas", "kadakas", "toomingas",
    "sarapuu", "jalakas", "kõrv", "silm", "käsi", "jalg", "pea", "pää", "süda", "süä", "luu",
    "veri", "nahk", "karv", "sulg", "tiib", "saba", "sarv", "hammas",
    "leib", "piim", "või", "mesi", "sool", "suhkur", "jahu", "vili", "rukis",
    "oder", "kaer", "nisu", "hernes", "uba", "kapsas", "naeris", "kartul",
    "rist", "kirik", "kerik", "kool", "kuul", "veski", "kõrts", "pood", "turg",
    "tee", "tii", "rada", "tänav", "plats", "park", "aed", "aid", "õu",
    "laul", "pill", "kannel", "trumm", "kell", "raamat", "kiri", "sõna",
    "lugu", "jutt", "mäng", "tants", "tands", "pidu", "pido",
    "mees", "miis", "naine", "naanõ", "laps", "lats", "poiss", "tüdruk",
    "isa", "esä", "ema", "imä", "vend", "veli", "õde", "sõsar",
    "kuningas", "vürst", "krahv", "parun", "keiser", "tsaar",
    "noor", "tark", "kaval", "julge", "tugev", "kõva", "pehme", "külm", "soe",
    "kuum", "kuiv", "märg", "pime", "selge", "puhas", "ilus", "illos",
    "kallis", "armas", "hea", "hää", "halb", "kuri", "paha",
    "jänes", "orav", "siil", "hiir", "rott", "mutt",
    "hirv", "kits", "lammas", "siga", "tsiga", "lehm", "härg", "hobune", "hopõn",
    "lind", "tsirk", "vares", "harakas", "ronk", "kuldnokk", "pääsuke", "kägu",
    "öökull", "kurg", "hani", "part", "kajakas", "varblane", "tihane", "leevike",
    "mesilane", "sipelgas", "liblikas", "ämblik", "kärbes", "sääsk", "kirp",
    "konn", "uss", "madu", "sisalik", "kilpkonn", "haug", "ahven", "särg", "latikas", "lõhe",
}) - {"mart", "märt", "kadri", "toomas", "august"}  # Keep unambiguous given names out of common-word blocklist

# Curated Estonian & South Estonian (Võro, Seto, Mulgi, Tartu) given names
CURATED_GIVEN_NAMES: tuple[str, ...] = (
    # Female names (traditional South Estonian, Võro, Seto & Estonian)
    "kaisa", "ülle", "triin", "kadri", "maarja", "anne", "leelo", "aino",
    "helju", "silvi", "eha", "maret", "mare", "tiina", "piret", "õie", "virve",
    "marju", "mari", "maie", "mai", "malle", "mall", "liis", "liisa", "liisi",
    "liina", "leena", "lena", "leida", "laine", "linda", "lilli", "lilly",
    "katrin", "kati", "kätlin", "kädi", "kersti", "kerli", "kristi", "krista",
    "kristiina", "kristina", "kristel", "kertu", "kärt", "kaie", "kai", "kaja",
    "karin", "karmen", "katri", "katriin", "keiu", "külli", "külliki", "küllike",
    "anu", "anni", "annika", "anna", "anita", "anett", "anette", "anneli",
    "anneliis", "annely", "asta", "astrid", "ave", "aive", "airi", "aivi",
    "aili", "aile", "aime", "aimi", "aita", "alide", "alma", "amanda",
    "eeva", "eva", "eve", "evelin", "evelyn", "evi", "ellen", "elle", "elli",
    "elvi", "elviira", "elts", "ema", "ene", "eneli", "epu", "epp", "erika",
    "ester", "ethel", "grete", "greete", "hanna", "hannele", "heidi", "heili",
    "helen", "helena", "helene", "helga", "helgi", "heli", "helina", "helje",
    "heljo", "helle", "helli", "helmi", "helve", "helvi", "hendrika", "herta",
    "hilja", "hille", "ilme", "ilona", "ilse", "ilvi", "inga", "inge", "ingrid",
    "irene", "irina", "irja", "irma", "ivika", "jaana", "jaanika", "janika",
    "jelena", "johanna", "julia", "juuli", "kaarin", "kadriin", "kairit",
    "kairi", "kaisu", "karoliina", "kelli", "kelly", "laura", "laure", "lea",
    "leili", "lembi", "lilian", "loore", "luule", "ly", "maaja", "maaria",
    "maarit", "madli", "maia", "maidu", "maigi", "maila", "maili", "mailis",
    "mairi", "mairit", "marge", "margit", "margo", "maria", "marianne",
    "marika", "mariliis", "maris", "marit", "marje", "marleen", "marta",
    "marve", "meeli", "meelike", "merike", "merili", "merilin", "merit",
    "merle", "miia", "miina", "milvi", "mirjam", "monika", "moonika",
    "nele", "niina", "nora", "olga", "oona", "paula", "pia", "piia", "pilvi",
    "pireti", "rail", "raili", "raissa", "reeda", "reet", "regina", "reili",
    "riina", "riin", "rita", "roosi", "ruth", "rutt", "saale", "salme",
    "sandra", "sara", "seidi", "selma", "signe", "sigrid", "siiri", "silja",
    "silva", "silvia", "sirje", "sirli", "sofia", "solveig", "susanna",
    "svea", "taimi", "taisi", "tamara", "tatjana", "tea", "teele", "terje",
    "tiia", "tiiu", "triinu", "tuuli", "tuulikki", "ulvi", "urve", "vaike",
    "valve", "veera", "veronika", "viia", "viire", "viive", "viivi", "vilja",
    "vilma", "vilve", "valli", "õnne", "õnnela", "ülari", "üllar",
    # Seto / Võro traditional female forms
    "taarka", "maali", "liiso", "kati", "ann", "anno", "kadro", "maro",
    "leenu", "tiio", "juula", "marta", "olga", "paraskeva", "darja", "akulina",
    "marfa", "veera", "naadi", "natalja", "pelageja", "tatjana", "jevgenia",
    "ekaterina", "elena", "liide", "minna", "roosa", "sofi", "teela", "viio",
    # Male names (traditional South Estonian, Võro, Seto & Estonian)
    "jaan", "jüri", "peeter", "piitre", "mihkel", "mikk", "toomas", "tõnu",
    "kaido", "aivar", "urmas", "indrek", "rein", "mati", "mart", "andres",
    "ants", "heino", "kalju", "kalev", "vello", "tarmo", "margus", "meelis",
    "taavi", "siim", "lauri", "kaur", "oskar", "karl", "kaarli", "hendrik",
    "paul", "jakob", "artur", "bernard", "raimond", "jan", "priit", "sulev",
    "olev", "lembit", "aapo", "olavi", "nikolai", "august", "juhan", "friedrich",
    "reinhold", "paulopriit", "aadu", "aare", "aaro", "aavo", "ado", "ago",
    "agu", "ahti", "ahto", "ain", "aino", "alar", "alari", "albert", "aleksander",
    "aleksandr", "aleksei", "allan", "allar", "alo", "alvar", "alvin", "andrei",
    "andro", "andrus", "anti", "anton", "ardo", "argo", "ari", "armin", "arne",
    "arno", "arnold", "arti", "arto", "arved", "arvi", "arvo", "asko", "ats",
    "aveli", "bruno", "daniel", "deniss", "dmitri", "edgar", "eduard", "edvin",
    "eero", "egert", "egon", "einar", "eino", "elmar", "elmo", "endel", "enn",
    "enno", "erik", "erki", "erkki", "erm", "ermo", "ernst", "erwin", "evald",
    "evar", "feliks", "ferdinand", "filipp", "georg", "gerd", "gerhard",
    "guido", "gunnar", "gustav", "hannes", "hanno", "hans", "harald", "hardi",
    "hardo", "harri", "harry", "heiki", "heikki", "heigo", "heinar", "heiti",
    "heldur", "helmut", "henn", "henno", "henri", "henrik", "herbert", "herman",
    "hermann", "hillar", "hindrek", "hugo", "igor", "ilmar", "ilja", "imre",
    "ingmar", "ivar", "ivari", "ivo", "jaak", "jaakob", "jaanek", "jaanus",
    "janek", "janis", "janno", "jarko", "jevgeni", "joel", "johannes", "jonas",
    "joonas", "joosep", "juhani", "juhannes", "julius", "juri", "jürgen",
    "jürgo", "kaarel", "kaimo", "kajar", "kaljo", "kalmer", "kalvi", "kardo",
    "karli", "kaspar", "kaupo", "keio", "ken", "kenneth", "kermo", "kert",
    "kevin", "kristo", "kristjan", "kristofer", "kuldar", "kullo", "kunnar",
    "kuuno", "küllo", "laur", "leho", "lembitu", "lennart", "leo", "leonhard",
    "leopold", "madis", "maido", "mait", "maksim", "marek", "margo", "mario",
    "mark", "markko", "marko", "markus", "marten", "martin", "märt", "märtin",
    "matias", "mattias", "mauno", "mauri", "meinhard", "merlis", "mihhail",
    "mikko", "mirko", "neeme", "olav", "oliver", "olivier", "olli", "omar",
    "ott", "otto", "paap", "paavo", "pavel", "peep", "peet", "peetro", "pärt",
    "pärtel", "ragnar", "raigo", "raiko", "raimund", "rain", "rainer", "rainis",
    "raivo", "ralf", "rando", "ranel", "rasmus", "raul", "rauno", "reigo",
    "reimo", "reino", "remo", "rene", "rené", "richard", "riho", "riivo",
    "risto", "robert", "robin", "roland", "roman", "romek", "rudolf", "ruuben",
    "sander", "sass", "sebastian", "sergei", "silver", "simo", "siimon",
    "sten", "sven", "taago", "taavet", "taivo", "tanel", "tarvi", "tarvo",
    "tauno", "teet", "teodor", "tiit", "timmo", "timo", "timofei", "toivo",
    "tom", "tomas", "tomi", "tommy", "toni", "tonis", "tõnis", "tõnn", "tõnno",
    "tristan", "tuudor", "uudo", "uno", "uuno", "urmo", "urvo", "vahur",
    "vaido", "vaino", "valdek", "valdeko", "valdemar", "valdis", "valdo",
    "valdur", "valentin", "valeri", "valjo", "valmar", "valter", "vambola",
    "vassili", "veiko", "veikko", "veljo", "velvo", "viktor", "viljar",
    "viljo", "ville", "villem", "villu", "villy", "virgo", "vitali", "vladimir",
    "voldemar", "volli", "väino", "ülari", "ülo",
    # Seto / Võro traditional male forms
    "jaakop", "juha", "juhkam", "kusta", "kustas", "kustav", "mihkli", "mikl",
    "ohto", "paali", "pablo", "peetro", "piiter", "pärtli", "siim", "toom",
    "tõnno", "vaska", "ivan", "stepan", "fjodor", "grigori", "semjon", "matvei",
    "timofei", "jakov", "osip", "petr", "pavel", "ilja", "jegor", "andrei",
)

# Curated Estonian & South Estonian surnames
CURATED_SURNAMES: tuple[str, ...] = (
    # South Estonian / Võro / Seto / Mulgi literary, cultural & regional surnames
    "kuslapuu", "kauksi", "hargla", "vabarna", "kolk", "kangro", "adson",
    "hurt", "hurda", "lattik", "adamson", "rahman", "järvelill", "kõivupuu",
    "konnula", "voolaine", "loorits", "jaik", "ruitlane", "baturin", "kitzberg",
    "kreutzwald", "taarka", "kalkun", "jüriöö", "pajusalu", "saar", "saarõ",
    "kõiv", "kõivo", "pedajas", "lõhmus", "mõttus", "palo", "palgi", "sõmer",
    "vähi", "sikk", "ploom", "kirs", "õun", "kroon", "kõrv", "teder", "kull",
    "võsu", "raudsepp", "raud", "sild", "põld", "rüütel", "soo", "org", "rand",
    "liiv", "kallas", "kalda", "luik", "laur", "allik", "vaher", "hunt",
    "põder", "lill", "mets", "mõts", "kivi", "karu", "kuusk", "oja", "lepp",
    "kütt", "kaasik", "koppel", "pärn", "ilves", "rebane", "kukk", "kask",
    "mägi", "sepp", "tamm", "tammik", "tamme", "tammemägi", "tammesalu",
    "sarv", "sarvõ", "rägo", "lepa", "lepä", "kõvask", "sõrmus", "ehin",
    "kaplinski", "tuglas", "under", "visnapuu", "alver", "rummo", "runnel",
    "kross", "tammsaare", "luts", "vilde", "liiv", "haava", "koidula",
    "faehlmann", "mäll", "mänd", "mändmets", "männiste", "männik",
    # Very common Estonian & South Estonian surnames
    "aaloe", "aarma", "aas", "aasa", "aasma", "aasmaa", "aav", "aavik",
    "abel", "adams", "ader", "ahven", "ainola", "alajaan", "alas", "alder",
    "aleksandrov", "all", "allas", "allikas", "allikmaa", "alliksoo", "allikvee",
    "alt", "altosaar", "alver", "anderson", "andreson", "andresson", "annus",
    "antson", "arbeiter", "arro", "aru", "aruja", "arula", "arumäe", "aruoja",
    "arusaar", "asmer", "aus", "avik", "bauman", "berg", "bergmann", "birk",
    "blom", "blum", "braun", "eelmäe", "eenpalu", "eensalu", "eensoo",
    "eichhorn", "ein", "einasto", "einberg", "einmann", "eintalu", "ekbaum",
    "eljas", "eller", "ellermann", "elm", "elmet", "enno", "erilane", "erm",
    "erma", "ermann", "eskel", "esna", "fischer", "freiberg", "fuchs",
    "grigorjev", "gross", "grünberg", "grünthal", "haab", "haak", "haamer",
    "haan", "haas", "haav", "haavik", "haaviste", "hainsalu", "haljas",
    "haljaste", "hallik", "hallimäe", "halliste", "hallmägi", "hanson",
    "harak", "harju", "haus", "hein", "heina", "heinla", "heinloo", "heinmaa",
    "heinmets", "heinoja", "heinsalu", "heinsaar", "heintalu", "helk", "helm",
    "helme", "hermann", "hiie", "hiiemäe", "hiiesalu", "hiis", "hint",
    "hirv", "holm", "holts", "hoop", "hõrak", "härm", "härma", "härms",
    "ibis", "igav", "iher", "ilisson", "ilja", "illak", "ilmjärv", "ilm",
    "ilp", "ilves", "ind", "ingver", "ints", "irv", "isak", "ivanov",
    "jaakson", "jaama", "jaani", "jaanimägi", "jaaniste", "jaanson", "jaaska",
    "jakobi", "jakobson", "jalak", "jalakas", "jalas", "jallai", "janson",
    "jents", "jentson", "joa", "joala", "johanson", "johansson", "joosep",
    "joost", "juhanson", "juhkam", "juhkason", "juur", "juurik", "juurikas",
    "jõearu", "jõe", "jõela", "jõemaa", "jõemets", "jõemägi", "jõeorg",
    "jõesaar", "jõesalu", "jõesoo", "jõeveer", "jõgeva", "jõgi", "jõgiste",
    "jõks", "jõudu", "järv", "järve", "järvekülg", "järvemets", "järvemägi",
    "järveoja", "järvesalu", "järvis", "järviste", "jüriado", "jürgens",
    "jürgenson", "jüris", "jürisoo", "jürisson", "jürna", "kaal", "kaalep",
    "kaare", "kaarelson", "kaarma", "kaarna", "kaas", "kaasik", "kaasiku",
    "kabin", "kadak", "kadakas", "kadar", "kadarik", "kaha", "kahu", "kaik",
    "kaine", "kaju", "kala", "kalamees", "kalda", "kaldma", "kaldmaa",
    "kaldmäe", "kaldoja", "kaldre", "kaldvee", "kalev", "kaljula", "kaljulaid",
    "kaljumäe", "kaljurand", "kaljuste", "kaljuvee", "kalk", "kallas",
    "kallaste", "kalle", "kallis", "kalm", "kalmet", "kalmus", "kamm",
    "kampa", "kana", "kanep", "kangur", "kann", "kannike", "kapp", "karafin",
    "karing", "karis", "karja", "kark", "karma", "karm", "karo", "karp",
    "karro", "karsna", "kartau", "karu", "karula", "kasak", "kase", "kasela",
    "kasemaa", "kasemets", "kasemägi", "kaseorg", "kasesalu", "kask", "kass",
    "kattai", "kaur", "kauts", "keedus", "keel", "keerd", "keerdo", "kelder",
    "keller", "kell", "kelp", "kenk", "kerge", "kerik", "kerm", "kerna",
    "kersna", "kesa", "kesk", "keskküla", "keskpaik", "kesküla", "kibal",
    "kibus", "kiho", "kiik", "kiil", "kiin", "kiir", "kiis", "kiisa",
    "kiisel", "kiisk", "kiisler", "kiiver", "kikas", "kikkas", "kilgas",
    "kilk", "kilo", "kimmel", "kindel", "king", "kingisepp", "kingo",
    "kink", "kinks", "kippel", "kirik", "kirikal", "kirikmäe", "kirjanen",
    "kirn", "kirp", "kirsipuu", "kirss", "kirt", "kisper", "kits", "kitsing",
    "kiveste", "kivi", "kivik", "kivikas", "kivimäe", "kivimägi", "kivioja",
    "kivirand", "kivirähk", "kivisalu", "kivisild", "kivistik", "klaas",
    "klaassen", "klaos", "klaus", "klein", "klement", "klementi", "klõšeiko",
    "kobe", "kobin", "kodu", "kodres", "koemets", "koer", "koger", "kogermann",
    "koha", "kohl", "koik", "koit", "koitla", "koitmets", "kokk", "kokla",
    "kola", "kold", "kolga", "kolk", "koll", "kollist", "kollo", "kompus",
    "kongas", "kongo", "konks", "konno", "konsa", "konsap", "kont", "konts",
    "koobas", "kook", "kool", "koolmeister", "koonik", "koop", "koor",
    "koorits", "koort", "koost", "koovit", "koplus", "koppel", "kopp",
    "korb", "korjus", "kork", "korm", "kornel", "korp", "korrol", "korts",
    "kose", "kosk", "koskel", "koskor", "kost", "kotkas", "kotsar", "kott",
    "koval", "kovalev", "kovaljov", "kozlov", "kraav", "krae", "kramer",
    "kranich", "krasna", "kraus", "kreek", "kreem", "kreis", "kress",
    "kriis", "kriisa", "kriisk", "kriiva", "krikk", "krillo", "kristal",
    "kristjan", "kroon", "kross", "kruuda", "kruup", "kruus", "kruusa",
    "kruusamäe", "kruusamägi", "kruuse", "kruusement", "kruusimäe", "kruusimägi",
    "kruusmaa", "kruusmägi", "kruustük", "krüger", "kubo", "kudrjavtsev",
    "kudu", "kuhlbars", "kuik", "kuiva", "kuiv", "kukk", "kuku", "kuklane",
    "kulbin", "kuld", "kuldma", "kuldmaa", "kuldsepp", "kull", "kulla",
    "kullamaa", "kullamäe", "kullamägi", "kullerkupp", "kulm", "kulpa",
    "kulp", "kulu", "kumari", "kumm", "kundla", "kuningas", "kunnus",
    "kupp", "kura", "kurg", "kurgpõld", "kuri", "kurik", "kuris", "kurist",
    "kurm", "kurrik", "kurvits", "kusk", "kusma", "kusmin", "kusta",
    "kustavus", "kutsar", "kutt", "kuuba", "kuub", "kuul", "kuulmata",
    "kuura", "kuur", "kuurberg", "kuurme", "kuus", "kuuse", "kuusemets",
    "kuusemäe", "kuusik", "kuusiku", "kuusk", "kuuskmann", "kuuskmaa",
    "kuusksalu", "kuusmaa", "kõiv", "kõivik", "kõiviste", "kõivumägi",
    "kõivusaar", "kõivutalu", "kõll", "kõllamets", "kõlu", "kõnn",
    "kõo", "kõpp", "kõrbe", "kõrge", "kõrgemäe", "kõrgemägi", "kõrgesaar",
    "kõrve", "kõrver", "kõrts", "kõva", "kõvask", "kõverjalg", "käbi",
    "kägo", "kägu", "käis", "känd", "kängsep", "kängsepp", "käo", "käpa",
    "käpp", "kärber", "kärner", "kärp", "kärsin", "kärsna", "kärt", "käsk",
    "käst", "kääp", "kääpa", "käär", "käära", "kääramees", "käärd", "käärik",
    "käärmann", "käärmaa", "käärt", "köster", "kübar", "kübarsepp", "küla",
    "külaots", "külv", "künnap", "künnapas", "künnapuu", "küppar", "kütimets",
    "kütt", "küttim", "küttis", "laager", "laan", "laane", "laanemaa",
    "laanemets", "laanemäe", "laanemägi", "laaneoja", "laaneorg", "laaneots",
    "laanep", "laanes", "laanesaar", "laanesalu", "laaneste", "laanisto",
    "laanpere", "laansalu", "laansoo", "laar", "laas", "laasik", "laasma",
    "laasmaa", "laasner", "laast", "labi", "lagle", "lahe", "laht", "laid",
    "laidla", "laidna", "laidoner", "laidre", "laidvee", "laigna", "laik",
    "laikmaa", "laikre", "laine", "laineste", "laja", "laks", "lall",
    "lambing", "lamm", "lammas", "lamp", "land", "lang", "lange", "lank",
    "lanno", "lapp", "larens", "lasn", "lass", "latik", "latt", "laube",
    "laud", "lauk", "laul", "laur", "lauri", "laurik", "laurimaa", "laurimäe",
    "lauring", "lauringson", "lauris", "laurits", "laurson", "laus", "laut",
    "lauter", "lebedev", "leek", "leemet", "leen", "lees", "leesik", "leesment",
    "lehtmets", "leht", "lehtla", "lehtmaa", "lehtmäe", "lehto", "lehtoja",
    "lehtpuu", "lehtsaar", "lehtsalu", "leib", "leiger", "leiman", "leimann",
    "lein", "leinaru", "leinus", "leis", "leius", "leivategija", "lell",
    "lelle", "lellep", "lember", "lembinen", "lembit", "lembke", "lemmik",
    "lemming", "lender", "lenk", "lennuk", "leosk", "lepa", "lepajõe",
    "lepamets", "lepasaar", "lepasalu", "lepik", "lepikson", "lepikult",
    "lepiste", "lepistu", "lepmets", "lepnurm", "lepp", "leppik", "leppiman",
    "leppmaa", "leppmäe", "lepvalts", "lesk", "lessing", "lest", "lesta",
    "lett", "levald", "libe", "liblik", "liblikas", "liibak", "liibert",
    "liigand", "liik", "liim", "liimand", "liimets", "liin", "liina",
    "liinar", "liiv", "liiva", "liivak", "liivamägi", "liivandi", "liivapuu",
    "liiver", "liivik", "liivlaid", "liivrand", "likk", "lill", "lille",
    "lilleberg", "lilleleht", "lillemaa", "lillemets", "lillemäe", "lillemägi",
    "lilleorg", "lillepea", "lillepuu", "lillepõld", "lilles", "lilleste",
    "lillimägi", "lillipuu", "lind", "linda", "lindal", "linde", "lindemann",
    "linden", "lindma", "lindmaa", "lindmets", "lindmäe", "lindpere", "lindsaar",
    "lindsalu", "lindström", "lindvere", "lindvest", "ling", "link", "linna",
    "linnamäe", "linnamägi", "linnas", "linno", "linnuste", "lint", "lints",
    "lipp", "lipping", "lippmaa", "lippur", "lipstok", "litvinov", "lohe",
    "lohk", "loide", "loigom", "loigu", "loik", "loit", "lokk", "lokko",
    "lomp", "lond", "loo", "loog", "looga", "look", "loom", "looman",
    "loomet", "loone", "loop", "loopere", "loor", "loorand", "loorberg",
    "loorents", "looring", "loorits", "loos", "loosaar", "loot", "loots",
    "lootsmann", "lootus", "loov", "loss", "lossmann", "lotman", "luba",
    "luberg", "lubi", "luga", "luhakooder", "luhamaa", "luhamets", "luhamäe",
    "luhaoja", "luhasalu", "luhasoo", "luhaste", "luht", "luiga", "luige",
    "luik", "luisk", "lukas", "lukin", "lukk", "lukka", "lukkats", "lukke",
    "lukksep", "lukksepp", "luks", "lumi", "lumiste", "lump", "lund",
    "lung", "lupp", "lusik", "lust", "lusti", "luts", "lutsar", "lutt",
    "luud", "luuk", "luukas", "luup", "luur", "luure", "lõbu", "lõhmus",
    "lõhmuspuu", "lõo", "lõoke", "lõokene", "lõpp", "lõugas", "lõuk",
    "lõuna", "läte", "läti", "lätt", "lätte", "lättemäe", "lääne", "läänemets",
    "läänemäe", "läänesaar", "lääniste", "lääts", "lööper", "lüdimois",
    "lükk", "lüüs", "maak", "maal", "maala", "maamägi", "maanurm", "maar",
    "maarend", "maaring", "maarma", "maas", "maasik", "maasikas", "maasing",
    "maask", "maastik", "maaten", "madal", "madar", "madis", "madisoo",
    "madisson", "mae", "magi", "magus", "mahla", "maide", "maidla", "maidre",
    "maim", "maimik", "maiste", "major", "makarov", "makk", "maksimov",
    "maldar", "malk", "mall", "malleus", "malm", "malmberg", "malmsten",
    "malts", "malva", "mander", "mandel", "mang", "mann", "manni", "manninen",
    "maran", "marandi", "maranik", "mardim", "mardisalu", "mardiste", "mardna",
    "mardo", "marend", "margna", "mari", "maripuu", "mark", "markna",
    "markov", "marks", "markson", "markus", "marnot", "maro", "marp",
    "marran", "marrandi", "mart", "marten", "martens", "martinson", "marts",
    "martson", "maruste", "marvet", "masik", "masing", "mask", "masso",
    "mast", "matiesen", "matikainen", "matis", "matkur", "mats", "matsalu",
    "matsi", "matsin", "matsina", "matson", "matt", "matten", "mattisen",
    "matto", "matvei", "mauring", "meel", "meelak", "meeliste", "meema",
    "meensalu", "meer", "meerents", "meerits", "meesak", "meiel", "meier",
    "meiesaar", "meigas", "meigo", "meik", "meikar", "meil", "meimre",
    "mein", "meinberg", "meindok", "meiner", "meinhard", "meius", "meiusi",
    "melder", "melk", "mellik", "melts", "meltsas", "meltsov", "mengel",
    "mens", "meos", "mere", "meremaa", "meremaa", "meremäe", "meresaar",
    "meresmaa", "meressaar", "mereste", "meri", "merila", "merilaid", "merilai",
    "merilaine", "merilo", "meriloo", "merimaa", "merimets", "merimäe",
    "merioja", "merirand", "merisaar", "merisalu", "merismaa", "meriste",
    "merits", "merivee", "merk", "merle", "mertens", "mesila", "mesipuu",
    "mess", "mets", "metsa", "metsaalt", "metsala", "metsallik", "metsamaa",
    "metsamart", "metsamägi", "metsanurk", "metsaoja", "metsaorg", "metsaots",
    "metsapool", "metsar", "metsaru", "metsavaht", "metsaveer", "metsik",
    "metsis", "metsla", "metslang", "metsma", "metsmaa", "metsmägi", "metsoja",
    "metssalu", "metstak", "metste", "mettis", "metus", "metusala", "meyer",
    "mihhailov", "mihkel", "mihkels", "mihkelson", "mihkelsoo", "mihkla",
    "miil", "miilberg", "miilen", "miilits", "miilman", "miilpalu", "miilvee",
    "miina", "miitra", "mik", "mikalai", "mikel", "mikiver", "mikk",
    "mikkel", "mikkelsaar", "mikker", "mikko", "mikkor", "mikkov", "mikli",
    "mikson", "miku", "miljan", "milk", "miller", "miltop", "mink", "mirka",
    "mirma", "mironov", "mitt", "modis", "moisar", "moisto", "mokrik",
    "moks", "molder", "moldre", "moller", "moll", "mool", "moon", "moor",
    "moora", "moorats", "moorits", "moorlat", "mooses", "mootse", "morozov",
    "mosin", "moss", "muhel", "muhlberg", "muhuste", "muinasmaa", "muinaste",
    "mukk", "muld", "mullas", "muller", "mumm", "mund", "mura", "murd",
    "murdla", "murdmets", "murdmaa", "murdvee", "murel", "muri", "murik",
    "murk", "mürk", "muro", "murre", "murro", "murruste", "murs", "muru",
    "murula", "murulaid", "murumaa", "murumets", "murumäe", "murumägi",
    "muruste", "murutalu", "muska", "muss", "must", "musta", "mustallik",
    "mustasaar", "musting", "mustjõgi", "mustkivi", "mustonen", "mutli",
    "muts", "mutso", "mutt", "muttik", "muuga", "muuk", "muuli", "muur",
    "muusikus", "mõik", "mõis", "mõisa", "mõisavald", "mõisnik", "mõistlik",
    "mõistus", "mõlder", "mõrd", "mõru", "mõts", "mõtsar", "mõtsmees",
    "mõtt", "mõttus", "mõtus", "mäe", "mäealu", "mäekask", "mäekivi",
    "mäeküla", "mäelo", "mäeloog", "mäemees", "mäemets", "mäeorg", "mäeots",
    "mäepalu", "mäepealt", "mäerand", "mäesalu", "mäesepp", "mäeste",
    "mäetamm", "mäetaga", "mäeumbaed", "mäeväli", "mägar", "mägedi", "mäger",
    "mägi", "mägiste", "mähhar", "mähl", "mähar", "mälberg", "mälder",
    "mälk", "mälksoo", "mäll", "mällo", "mälton", "mänd", "mändla",
    "mändmaa", "mändmets", "mändoja", "mändre", "mändsalu", "mändveer",
    "mängel", "mängli", "männa", "männamaa", "männapsoo", "männi", "männik",
    "männiksaar", "männikus", "männikust", "männimets", "männimägi", "männisalu",
    "männiste", "männistu", "määr", "määrmann", "määrits", "märtin", "märtson",
    "mätas", "mätlik", "mäts", "mölder", "möller", "möls", "mõlder",
    "münter", "mürk", "mürkhain", "müür", "müürisepp", "müürsepp",
    "naaber", "naan", "naaris", "nael", "naelapea", "naggel", "nagel",
    "nahk", "nahkur", "napp", "naris", "narusk", "narusberg", "naruskberg",
    "narva", "nassar", "neeme", "neemela", "neemelo", "neemre", "neerot",
    "neerut", "neidre", "neigaus", "neiman", "neissaar", "neito", "neivelt",
    "nelis", "nelk", "nelke", "nemvalts", "neps", "nero", "nesterov",
    "nestor", "nett", "neudorf", "neuman", "neumann", "niggol", "niglas",
    "nigol", "nigul", "nigulas", "niibo", "niidu", "niidumaa", "niidumäe",
    "niil", "niilisk", "niilo", "niilus", "niimann", "niin", "niine",
    "niinelaid", "niinemaa", "niinemets", "niinemäe", "niinemägi", "niineorg",
    "niinepuu", "niineste", "niinsoo", "niit", "niitla", "niitmets", "niitoja",
    "niitsoo", "niitvägi", "nikitin", "nikkel", "nikolajev", "nikopensius",
    "niks", "nirk", "nisu", "nisumaa", "nittim", "noobel", "noodapera",
    "noodla", "nool", "noormaa", "noormets", "noormägi", "noor", "noorhani",
    "noorkõiv", "noorlind", "noorman", "noormäe", "noortoots", "noot",
    "nopp", "norden", "nork", "normak", "norman", "normann", "normet",
    "norralt", "norrman", "nossov", "notton", "novikov", "nugis", "nuiamäe",
    "nukk", "nukka", "nukke", "nulk", "nurm", "nurme", "nurmela", "nurmelaid",
    "nurmemaa", "nurmemets", "nurmemägi", "nurmeots", "nurmesalu", "nurmik",
    "nurmiste", "nurms", "nurmsalu", "nurmsoo", "nurk", "nutt", "nuudi",
    "nuuma", "nuut", "nõgene", "nõges", "nõgu", "nõlv", "nõlvak", "nõmm",
    "nõmme", "nõmmela", "nõmmeots", "nõmmik", "nõmmiksoo", "nõmmiste",
    "nõmmsalu", "nõmtak", "nõo", "nõu", "nõukas", "nõulik", "nõupuu",
    "näkk", "näks", "näpp", "närska", "nääb", "näär", "nääs", "nüganen",
    "nüüd", "oberg", "obram", "oder", "odras", "ohtra", "oidram", "oinas",
    "ois", "oit", "oja", "ojala", "ojalaid", "ojalo", "ojamaa", "ojamets",
    "ojamäe", "ojamägi", "ojandu", "ojand", "ojanurm", "ojap", "ojapuu",
    "ojapõld", "ojar", "ojarand", "ojari", "ojasaar", "ojasalu", "ojasild",
    "ojasoo", "ojaste", "ojavee", "ojaveer", "ojaveski", "ok", "okas",
    "okk", "oksa", "oks", "olberg", "olbrei", "older", "oldermann", "ole",
    "olek", "olem", "olesk", "olev", "olju", "olk", "oll", "olle", "ollesk",
    "ollim", "ollino", "olman", "olonen", "olup", "olvet", "olvi", "ombler",
    "omer", "onno", "ont", "onufrijenko", "oopkaup", "oor", "opman",
    "opmann", "opp", "oraste", "oras", "orav", "oravas", "org", "orgla",
    "orgmaa", "orgmets", "orgmäe", "orgsaar", "orgusaar", "orgussaar",
    "orlov", "orm", "ormisson", "oro", "oroman", "orru", "ort", "oru",
    "orula", "orulaid", "orumaa", "orumets", "orumägi", "orusaar", "orusalu",
    "oruste", "orvet", "osila", "osipov", "osjamets", "osk", "oskar",
    "osmin", "oss", "ossip", "ossipov", "ost", "osterman", "ostrov",
    "otepää", "ots", "otsa", "otsalt", "otsasoo", "otsing", "otsla",
    "otsma", "otsmaa", "otsman", "otsmann", "otsnik", "otsus", "ott",
    "ottas", "ottender", "ottenson", "otter", "ottis", "otto", "ottoman",
    "otts", "ovtsinnikov", "paabo", "paabu", "paal", "paala", "paalberg",
    "paaliste", "paalman", "paalmann", "paap", "paas", "paasik", "paasma",
    "paat", "paavel", "paaver", "paavo", "paberit", "pabo", "padar",
    "padjus", "padrik", "padu", "padur", "pae", "pael", "paemurd", "paeoja",
    "paes", "paesalu", "paesüld", "paet", "pagel", "pahn", "pahk", "pahkla",
    "pahla", "pahv", "pai", "paide", "paik", "paikre", "pail", "paim",
    "paimla", "paimre", "pain", "pais", "paisu", "pait", "pajandu", "pajar",
    "pajo", "paju", "pajula", "pajulaid", "pajumaa", "pajumets", "pajumäe",
    "pajumägi", "pajunurm", "pajuoja", "pajupuu", "pajur", "pajuri",
    "pajus", "pajusaar", "pajusalu", "pajusoo", "pajuste", "pajuväli",
    "pakk", "pakkanen", "pakker", "pakosta", "paks", "paldre", "palgi",
    "palginõmm", "palk", "pall", "palla", "pallas", "palling", "pallo",
    "pallon", "pallop", "pallum", "palm", "palmar", "palmaru", "palmberg",
    "palme", "palmi", "palmik", "palmiste", "palmist", "palmsaar", "palo",
    "palomets", "paloots", "paloson", "pals", "palt", "palts", "paltser",
    "palu", "paluoja", "palumaa", "palumets", "palumäe", "palumägi", "paluorg",
    "palusalu", "palusoo", "paluste", "paluteder", "paluveer", "pank",
    "panksepp", "pann", "panov", "pant", "pantalon", "pants", "papp",
    "pappel", "parbo", "pardo", "parek", "parg", "pari", "parijõgi",
    "parik", "parikas", "parind", "park", "parkja", "parko", "parksepp",
    "parktal", "parm", "parmakson", "parman", "parmas", "parming", "parmson",
    "parn", "parna", "parno", "parre", "parri", "parro", "pars", "part",
    "parts", "parv", "parve", "parvei", "parvelt", "parviste", "pask",
    "pass", "past", "pastak", "pastarus", "pasternak", "pastik", "pastor",
    "pats", "patt", "pau", "pauk", "paukku", "pauklin", "paukson", "paul",
    "paula", "paulberg", "pauli", "pauling", "paulmann", "paulus", "paumets",
    "paur", "paus", "pauskar", "pavel", "pavelson", "paves", "pavlov",
    "pedajas", "pedak", "pedaja", "pedanik", "pedari", "pedassaar", "pedaste",
    "pedmanson", "pedo", "pedoksaar", "pedoson", "pedra", "pedro", "peeba",
    "peedi", "peedo", "peedok", "peedosk", "peedu", "peedumäe", "peegel",
    "peek", "peel", "peen", "peenema", "peenemaa", "peenoja", "peensalu",
    "peep", "peerna", "peet", "peeter", "peeterman", "peetermann", "peeters",
    "peeterson", "peetmaa", "peetrimägi", "peetris", "peets", "peetsalu",
    "peetso", "peetson", "pehk", "pehka", "pehme", "peik", "peil", "peipman",
    "peips", "peitre", "pek", "pekk", "pekkarinen", "pekker", "pekri",
    "pelisaar", "peljo", "pelju", "pell", "pelmas", "pelska", "pelt",
    "peltonen", "pender", "peng", "penjam", "penn", "pennar", "penner",
    "peno", "pent", "penter", "pentjärv", "pents", "pentsa", "pentus",
    "penu", "pera", "peramets", "pere", "peremees", "perens", "peri",
    "perillus", "perk", "perkmann", "perl", "perli", "permann", "pern",
    "perna", "perno", "pers", "persidski", "pert", "pertel", "pertels",
    "pertelson", "pertmann", "peru", "perv", "perve", "pesor", "pessa",
    "pessel", "pest", "pesti", "pesur", "petai", "peter", "peterkop",
    "petermann", "peters", "petersell", "petersen", "peterson", "petersoo",
    "petersons", "petlem", "petmanson", "petolai", "petr", "petra", "petri",
    "petrov", "petrova", "petruhhin", "pets", "pett", "pettai", "petti",
    "pettis", "pevkur", "pfaff", "pihkva", "pihl", "pihla", "pihlak",
    "pihlakas", "pihlamäe", "pihlamägi", "pihlap", "pihlapuu", "pihlas",
    "pihlasalu", "pihlaste", "pihlau", "pihlik", "pihlo", "pihu", "piibeleht",
    "piiber", "piibur", "piigert", "piik", "piil", "piilberg", "piilman",
    "piilmann", "piilo", "piilpärk", "piim", "piip", "piir", "piira",
    "piirak", "piirand", "piirberg", "piiri", "piirilaid", "piirimaa",
    "piirimets", "piirimäe", "piirimägi", "piirioja", "piirisaar", "piirisalu",
    "piirisild", "piiriste", "piirlaid", "piirma", "piirmaa", "piirmets",
    "piirmäe", "piiroja", "piirsalu", "piisang", "piisk", "piiskop", "piispea",
    "pikk", "pikkand", "pikkaro", "pikkas", "pikkat", "pikker", "pikkof",
    "pikkpõld", "pikksaar", "pikkur", "pikma", "pikner", "pikpoom", "pikpõld",
    "pikver", "pilbas", "pilk", "pill", "pille", "piller", "pilli", "pillikse",
    "pilling", "pilliroog", "pillman", "pillmann", "pillo", "pilm", "pilman",
    "pilt", "pilv", "pilve", "pilvet", "pilvik", "pilving", "pilvist",
    "pilviste", "pind", "pindis", "pindma", "pindmaa", "pindus", "pinge",
    "pink", "pinka", "pinn", "pinna", "pinnar", "pinnonen", "pino", "pint",
    "pinte", "pinter", "pintman", "pintmann", "pints", "pintsel", "pintson",
    "pintsuk", "pirk", "pirn", "pirnipuu", "pirnpuu", "pirrus", "pirs",
    "pirsk", "pirso", "pisang", "pisk", "pissarev", "pist", "pisuke",
    "pitk", "pitka", "pitkanen", "pitkart", "pitkäärt", "pits", "pitsal",
    "pitsi", "pitsner", "pitt", "pitter", "põder", "põdra", "põderson",
    "põhjala", "põhjakas", "põhja", "põld", "põlda", "põldaas", "põldaru",
    "põldemaa", "põlder", "põldma", "põldmaa", "põldme", "põldmets",
    "põldmäe", "põldmägi", "põldoja", "põldorg", "põldpüü", "põldre",
    "põldroos", "põldsaar", "põldsalu", "põldsam", "põldsepp", "põldsoo",
    "põldur", "põldvee", "põldveer", "põldvere", "põlenik", "põlist",
    "põllendik", "põllu", "põlluaas", "põllula", "põllumaa", "põllumets",
    "põllumäe", "põllumägi", "põlluorg", "põlluots", "põllupüü", "põllusaar",
    "põlluste", "põlluveer", "põlme", "põlva", "põrk", "põvvat", "päev",
    "päeva", "päevak", "päevaleht", "päid", "päike", "päikene", "päit",
    "päits", "päll", "pällin", "pälling", "pällo", "pärg", "pärgma",
    "pärgmäe", "päri", "pärismaa", "pärisma", "pärismägi", "pärisoo",
    "pärjand", "pärk", "pärkma", "pärkna", "pärkson", "pärl", "pärli",
    "pärlin", "pärlist", "pärloja", "pärm", "pärmann", "pärn", "pärna",
    "pärnala", "pärnalu", "pärnamaa", "pärnamets", "pärnamäe", "pärnamägi",
    "pärnamäe", "pärnapuu", "pärnasalu", "pärnaste", "pärnat", "pärnik",
    "pärnits", "pärnmaa", "pärnmäe", "pärnoja", "pärnpuu", "pärnsalu",
    "pärnsoo", "pärnuste", "pärs", "pärsim", "pärsimägi", "pärson", "pärt",
    "pärtel", "pärtelpoeg", "pärtels", "pärtelson", "pärtin", "pärtma",
    "pärtmaa", "pärtna", "pärts", "pärtsel", "pärv", "päsoke", "päss",
    "pässa", "pät", "päts", "pätt", "pääbo", "pääbus", "pääro", "pääru",
    "pääs", "pääske", "pääsuke", "pääsukene", "pöögelmann", "pöör", "pööra",
    "pügi", "pühak", "püha", "pühajärv", "pühvel", "püi", "püss", "püssa",
    "pütt", "püttsep", "püttsepp", "püü", "püüa", "püüding", "püümann",
    "püüsalu", "püvi", "raad", "raadik", "raado", "raag", "raagmets",
    "raagmaa", "raamat", "raam", "raap", "raasik", "raasuke", "raba",
    "rabakukk", "radik", "raeküla", "raend", "ragel", "rago", "rahk",
    "rahkema", "rahnel", "rahu", "rahula", "rahumaa", "rahumets", "rahumäe",
    "rahumägi", "rahuorg", "rahusaar", "rahusalu", "rahusoo", "rahuvee",
    "raid", "raidal", "raidla", "raidma", "raidmaa", "raidmets", "raidmäe",
    "raidna", "raidoja", "raidpere", "raidsalu", "raidvee", "raie", "raig",
    "raigla", "raik", "raikna", "raim", "raimla", "raimo", "rain", "rais",
    "raisk", "raisma", "raismaa", "raiste", "rait", "raitar", "raitma",
    "raja", "rajala", "rajaleid", "rajalo", "rajamaa", "rajamets", "rajamäe",
    "rajamägi", "rajandi", "rajando", "rajangu", "rajaoja", "rajar", "rajasaar",
    "rajasaare", "rajasalu", "rajasoo", "rajaste", "rajavee", "rajaveer",
    "rajur", "rakk", "rakko", "raku", "ralja", "rall", "rallmann", "ramjalg",
    "ramm", "rammel", "rammo", "rammu", "rammus", "rampe", "ramst", "ramul",
    "rand", "randa", "randal", "randalu", "randaru", "randel", "rander",
    "randes", "randi", "randjärv", "randla", "randlaid", "randlo", "randmaa",
    "randma", "randmer", "randmere", "randmets", "randmäe", "randmägi",
    "randoja", "randorg", "randpere", "randpõld", "randsalu", "randsberg",
    "randsoo", "randva", "randvee", "randveer", "randver", "randvere",
    "randväli", "rang", "rangi", "rank", "ranna", "rannak", "rannala",
    "rannam", "rannamaa", "rannamets", "rannamäe", "rannamägi", "rannaoja",
    "rannap", "rannapi", "rannar", "rannasaar", "rannaste", "rannastu",
    "rannaväli", "ranne", "ranni", "rannik", "ranniku", "rannis", "rannit",
    "ranno", "rannu", "rannula", "rannus", "rant", "rants", "rantsus",
    "rapo", "rapp", "rasin", "rask", "raski", "rasmussen", "rass", "rassa",
    "rassel", "rassi", "rast", "rasva", "ratas", "ratasep", "ratasepp",
    "ratassepp", "ratnik", "ratsep", "ratt", "ratta", "rattas", "rattasep",
    "rattasepp", "rattik", "rattur", "rattus", "rau", "raua", "rauam",
    "raud", "rauda", "raudam", "raudas", "raudava", "raudberg", "raudik",
    "raudjalg", "raudjärv", "raudkats", "raudkepp", "raudkivi", "raudla",
    "raudleht", "raudlo", "raudma", "raudmaa", "raudmets", "raudmäe",
    "raudmägi", "raudna", "raudnagel", "raudoja", "raudpuu", "raudre",
    "raudsaar", "raudsalu", "raudsep", "raudsepp", "raudsoo", "raudva",
    "raudvee", "raudvere", "rauk", "raukas", "raun", "rauna", "raunam",
    "rauniste", "raup", "raus", "rausberg", "rausk", "raut", "rautas",
    "rautio", "rauts", "ravas", "rave", "reban", "rebane", "rebas", "rebase",
    "rebassoo", "reben", "rebo", "rebonen", "reede", "reedi", "reedik",
    "reek", "reel", "reem", "reeman", "reemann", "reemet", "reemets",
    "reen", "reep", "rees", "reesalu", "reesel", "reesna", "reet", "rehe",
    "rehema", "rehemaa", "rehemets", "rehemäe", "rehemägi", "rehepapp",
    "rehesaar", "rehesalu", "rehi", "reial", "reibas", "reichmann", "reid",
    "reidak", "reidma", "reidla", "reidolf", "reier", "reigo", "reik",
    "reikop", "reil", "reila", "reile", "reili", "reiljan", "reilson",
    "reim", "reima", "reimaa", "reiman", "reimand", "reimann", "reimer",
    "reimets", "reimo", "rein", "reina", "reinap", "reinart", "reinaste",
    "reinberg", "reindorf", "reineberg", "reinek", "reiner", "reinert",
    "reinfeld", "reinfeldt", "reingold", "reinhard", "reinhardt", "reinhold",
    "reinik", "reinike", "reinis", "reinkort", "reinla", "reinlo", "reinma",
    "reinmaa", "reinman", "reinmann", "reinmets", "reinmäe", "reino",
    "reinoja", "reinok", "reinola", "reinold", "reinomägi", "reinop",
    "reinos", "reinot", "reinpal", "reinpalu", "reinpõld", "reins", "reinsalu",
    "reinson", "reinsoo", "reintal", "reintalu", "reintam", "reintamm",
    "reinthal", "reintop", "reinumäe", "reinumägi", "reinup", "reinut",
    "reinvald", "reinvee", "reinvelt", "reis", "reisberg", "reise", "reisenbuk",
    "reiska", "reisman", "reismann", "reispuk", "reiss", "reissar", "reit",
    "reitalu", "reitav", "reiter", "reitkam", "reitman", "reits", "reitsak",
    "reitsnik", "reiv", "reivart", "reivik", "reivo", "rekand", "rekkaro",
    "rekker", "rekor", "relve", "remm", "remma", "remmak", "remmel",
    "remmelg", "remmelgas", "remmelkoor", "remmert", "remmet", "remmik",
    "remmik", "rend", "render", "rengo", "renk", "renne", "rennel", "renner",
    "rennik", "renning", "rennit", "renno", "renn", "reno", "rent", "rentel",
    "rentik", "rents", "rentsel", "reose", "repass", "repp", "reppo",
    "repson", "repta", "resik", "reskov", "resnis", "rest", "resta", "resto",
    "ret", "rett", "reumann", "reuter", "reval", "revald", "revent",
    "reznik", "ribe", "ribul", "richter", "rida", "ridala", "ridalaan",
    "ridamäe", "ridbeck", "riedel", "rigol", "rihkrand", "rihm", "rihma",
    "rihvk", "riib", "riibak", "riibe", "riiberg", "riidak", "riid",
    "riidamets", "riide", "riider", "riido", "riiel", "riiga", "riig",
    "riigov", "riik", "riikjärv", "riikoja", "riikmann", "riil", "riim",
    "riima", "riimaa", "riimand", "riimann", "riimets", "riin", "riiner",
    "riip", "riipulk", "riis", "riisa", "riisalo", "riisberg", "riisenberg",
    "riisik", "riisikamp", "riising", "riisk", "riiska", "riisma", "riismaa",
    "riisman", "riismandel", "riismann", "riisner", "riispapp", "riispere",
    "riist", "riistop", "riit", "riits", "riitsaar", "riitsaare", "riives",
    "riivik", "riivits", "rikk", "rikka", "rikkand", "rikkas", "rikken",
    "rikker", "rikkonen", "riko", "rimm", "rimmel", "rind", "rinde",
    "rindemaa", "rinder", "rindesalu", "rindla", "ring", "ringas", "ringberg",
    "ringi", "ringmaa", "ringmets", "ringo", "ringvee", "rink", "rinn",
    "rinne", "rints", "ripp", "ripper", "risk", "riska", "riske", "riso",
    "rist", "rista", "ristal", "riste", "rister", "risti", "ristik",
    "ristikivi", "ristimets", "ristimäe", "ristimägi", "ristisaar", "ristjõe",
    "ristkok", "ristla", "ristlaan", "ristma", "ristmaa", "ristmets",
    "ristmäe", "ristmägi", "ristna", "risto", "ristoja", "risto", "ristolainen",
    "ristov", "rits", "ritsberg", "ritso", "ritson", "ritsing", "ritslaid",
    "ritson", "ritt", "ritter", "rivis", "roba", "robam", "robas", "robert",
    "roberts", "robertson", "robin", "robinson", "roht", "rohta", "rohtla",
    "rohtlaan", "rohtmaa", "rohtmets", "rohtsalu", "rohtung", "rohtvee",
    "roid", "roide", "roigas", "roio", "roja", "rokk", "rokka", "rokkas",
    "roks", "roland", "rolf", "roll", "rom", "roma", "roman", "romanenkov",
    "romann", "romanov", "romantšuk", "romm", "rommot", "romulus", "ron",
    "rondo", "rong", "ronga", "ronimois", "ronk", "roo", "rooba", "rooberg",
    "roode", "rooden", "rooder", "roodes", "roodi", "roodla", "roods",
    "roodvee", "roog", "roogna", "roogsoo", "rooja", "rook", "rooka",
    "rookmann", "rooks", "rool", "roolaid", "rooland", "rooleht", "rooli",
    "roolind", "room", "rooma", "roomann", "roome", "roomeldi", "roomere",
    "roomets", "roomus", "roon", "roona", "roone", "roonemaa", "roonemäe",
    "rooni", "roonurm", "roop", "roopalu", "roopere", "roopõld", "roos",
    "roosa", "roosaar", "roosaare", "roosalu", "roosbaum", "roose", "roosen",
    "roosenberg", "rooseniit", "roosens", "roosenson", "roosi", "roosik",
    "roosila", "roosilaid", "roosild", "roosileht", "roosimaa", "roosimets",
    "roosimäe", "roosimägi", "roosimölder", "roosioja", "roosiorg",
    "roosipuu", "roosipõld", "roosisalu", "roosiste", "roosiväli", "roosk",
    "roosma", "roosmaa", "roosman", "roosmann", "roosme", "roosmets",
    "roosmäe", "roosmägi", "roosna", "roosnurm", "roosoks", "roosson",
    "roost", "roosta", "roostalu", "roostik", "roostna", "roosvald",
    "roosve", "roosvee", "root", "rootalu", "rootamm", "rootare", "roote",
    "rooteman", "rootlane", "roots", "rootsi", "rootsik", "rootslane",
    "rootsma", "rootsmaa", "rootsman", "rootsmann", "rootsmäe", "rootsi",
    "roov", "roova", "roovik", "rooväli", "ropp", "rosen", "rosenberg",
    "rosenblatt", "rosendorf", "rosenfeld", "rosenfeldt", "rosenstrauch",
    "rosenthal", "rosenvald", "rosin", "rosina", "roska", "rosman", "rosmann",
    "ross", "rossar", "rossi", "rossman", "rossmann", "rossner", "rost",
    "rostok", "rot", "rotberg", "roth", "rotka", "rotmeister", "rott",
    "rottenberg", "rouba", "rous", "routs", "roza", "rozen", "rozenberg",
    "rozental", "ruben", "rubin", "rubis", "rubtsov", "rudakov", "ruddi",
    "rudissaar", "rudo", "rudolf", "rudsit", "rugam", "ruhi", "ruhno",
    "rui", "ruil", "ruis", "ruiso", "ruitlane", "rukk", "rukki", "rukkis",
    "rull", "rulli", "rullik", "rulling", "rumberg", "rumm", "rummel",
    "rummi", "rummo", "rump", "rumvolt", "rundu", "rung", "rungi", "runk",
    "runnel", "runno", "runstük", "rup", "rupp", "rus", "rusak", "rusakov",
    "rusi", "rusk", "ruske", "russ", "russak", "russki", "russo", "russow",
    "rust", "rutenberg", "rutiku", "rutnik", "rutt", "ruttar", "rutto",
    "ruttus", "ruubas", "ruubel", "ruuben", "ruuber", "ruuda", "ruudi",
    "ruudu", "ruuge", "ruuk", "ruukel", "ruul", "ruum", "ruumel", "ruumet",
    "ruus", "ruusa", "ruusaauk", "ruusalu", "ruusamäe", "ruusauk", "ruuse",
    "ruusla", "ruusma", "ruusmaa", "ruusman", "ruusmann", "ruusme", "ruusmäe",
    "ruusna", "ruussaar", "ruut", "ruutel", "ruutli", "ruutma", "ruutmaa",
    "ruutmann", "ruutna", "ruutsoo", "ruutu", "rõbakov", "rõigas", "rõivas",
    "rõkk", "rõk", "rõm", "rõmmel", "rõngas", "rõngu", "rõõm", "rõõmberg",
    "rõõmussaar", "rõõmus", "rõõmusoks", "rõõmussaare", "rõõs", "rõtov",
    "rõuk", "rõuge", "rõõm", "räbbin", "räbovõitra", "rägo", "rähn",
    "rähni", "räim", "räis", "räisa", "räk", "räkk", "rämman", "rämmann",
    "rämmel", "rämmeld", "rände", "rändla", "rändur", "rängel", "ränk",
    "ränkel", "ränn", "ränne", "rännel", "rännik", "rätsep", "rätsepp",
    "rätsepso", "rätsepsoo", "rätt", "rättel", "rästa", "rästas", "rästik",
    "rääbis", "räägel", "rääk", "rääsk", "rääst", "räästas", "rääts",
    "römer", "rööp", "rööpmann", "rööv", "rüga", "rühka", "rühm", "rünk",
    "rünka", "rünne", "rünt", "rüpp", "rüüt", "rüütel", "rüütelmaa",
    "rüütelmann", "rüütli", "rüütmaa", "rüütmann", "saabas", "saad",
    "saade", "saadik", "saadlo", "saadoja", "saadre", "saadri", "saadu",
    "saag", "saaga", "saage", "saagim", "saagpakk", "saal", "saalep",
    "saaliste", "saam", "saame", "saamel", "saan", "saar", "saara", "saarde",
    "saare", "saarejõe", "saareke", "saarekivi", "saareküla", "saarela",
    "saarelaid", "saareleht", "saareli", "saarelinn", "saareluht", "saaremaa",
    "saaremets", "saaremäe", "saaremägi", "saareoja", "saareorg", "saareots",
    "saarep", "saarepera", "saarepere", "saarepuu", "saarepõld", "saares",
    "saaresalu", "saaresepp", "saareste", "saaret", "saaretalu", "saaretok",
    "saarev", "saareväli", "saarik", "saaring", "saarist", "saariste",
    "saaristo", "saaristu", "saarkoppel", "saarla", "saarlaid", "saarlo",
    "saarloo", "saarma", "saarmaa", "saarman", "saarmann", "saarme",
    "saarmets", "saarmäe", "saarna", "saarniit", "saaroja", "saarpuu",
    "saarsalu", "saarse", "saarsen", "saarson", "saarsoo", "saart", "saarte",
    "saartok", "saarts", "saarva", "saarvee", "saat", "saava", "saavan",
    "saavel", "saaver", "saba", "saber", "sabre", "sada", "sadam", "sadov",
    "sadul", "sadulsepp", "saega", "saff", "sagar", "sagen", "sagi", "sago",
    "sagor", "saha", "sahk", "sahka", "sahkar", "sahkna", "sahku", "sahva",
    "sai", "saia", "saidla", "saik", "sail", "saimre", "sain", "sainas",
    "sair", "sak", "saka", "sakas", "sakeus", "sakjas", "sakk", "sakka",
    "sakkeus", "sakki", "sakkov", "sakla", "sakna", "saks", "saksa",
    "saksakulm", "saksberg", "saksen", "saksi", "saksing", "saksman",
    "saksmann", "saksniit", "sakson", "sala", "salak", "salam", "salamets",
    "salamäe", "salandu", "salas", "salasoo", "saldre", "saldu", "sale",
    "salev", "salg", "sali", "salin", "salis", "salk", "sall", "salla",
    "sallamäe", "salle", "saller", "sallo", "sallok", "sallu", "sallum",
    "salm", "salme", "salmi", "salmik", "salmin", "salminen", "salmistu",
    "salmu", "salo", "salok", "salom", "salomaa", "saloman", "salomets",
    "salomon", "salonen", "salong", "salu", "salula", "salulaid", "saluleht",
    "salum", "salumaa", "salumees", "salumets", "salumäe", "salumägi",
    "salundi", "salunurm", "saluoja", "saluorg", "saluots", "salupere",
    "salupuu", "salupõld", "salur", "salura", "saluraid", "salurand",
    "saluri", "salusaar", "salusalu", "salusoo", "saluste", "saluveer",
    "saluvere", "salv", "salve", "salvet", "samel", "sami", "samler",
    "samm", "sammal", "sammalmaa", "sammalpärg", "sammalsaar", "sammalselg",
    "sammalsoo", "sammel", "sammelselg", "sammul", "samoilov", "samolberg",
    "samon", "samorokov", "samoson", "samp", "sams", "samson", "samsonov",
    "samuilov", "sander", "sandla", "sandre", "sandt", "sang", "sangla",
    "sanglepp", "sank", "sankmann", "sankovski", "sann", "sanna", "sanne",
    "sannik", "sannikov", "sannu", "sant", "sapas", "saping", "sapiro",
    "sapožnin", "sapp", "sappa", "sapping", "saprõkin", "sar", "sara",
    "sarap", "sarapik", "sarapson", "sarapuu", "saras", "sarap", "sarg",
    "sargma", "sari", "sarik", "sarin", "saring", "sark", "sarka", "sarm",
    "sarma", "sarmet", "sarna", "sarnik", "sarnit", "saro", "sarri",
    "sartakov", "sarv", "sarve", "sarvik", "sarvin", "sarviste", "sass",
    "sassi", "sassian", "sassor", "sats", "satsi", "sattik", "sau", "saua",
    "saue", "saueauk", "sauela", "sauemägi", "sauga", "saulep", "saulepp",
    "saulik", "saul", "saulin", "saulus", "saum", "saumann", "saumets",
    "saun", "sauna", "saunamees", "saur", "saus", "sauter", "sava",
    "saveljev", "savenkov", "savi", "saviauk", "savik", "savila", "savimaa",
    "savimägi", "savin", "savina", "savioja", "savipõld", "savisaar",
    "savisild", "saviste", "savit", "savitski", "savolainen", "savtšenko",
    "schmidt", "schneider", "schultz", "schulz", "schumann", "schwartz",
    "seeba", "seeder", "seegel", "seek", "seel", "seeman", "seemann",
    "seeme", "seemen", "seen", "seenemaa", "seene", "seep", "seepa",
    "seepter", "seer", "seera", "seerman", "seermann", "seero", "seersant",
    "seestrand", "seger", "segers", "seidelberg", "seidla", "seil",
    "seilenthal", "seiler", "seim", "seiman", "seimann", "sein", "seina",
    "seinberg", "seire", "seitam", "seitse", "sekk", "sekka", "seks",
    "selberg", "selge", "selgis", "selg", "selgmäe", "selgsaar", "selik",
    "selirand", "seliste", "seljamaa", "seljamäe", "seljand", "seljankin",
    "selke", "sell", "sella", "selle", "selleke", "seller", "selli",
    "sellin", "selling", "selliov", "sellis", "selm", "selma", "selman",
    "selmet", "selter", "selve", "selvet", "semjonov", "semm", "semmel",
    "semper", "sempelson", "send", "seng", "senk", "senka", "senkel",
    "senno", "sent", "sentka", "sepa", "sepamäe", "sepamägi", "sepandi",
    "sepanen", "seping", "sepik", "sepman", "sepmann", "sepp", "seppa",
    "seppik", "sepping", "sepper", "seppälä", "sergejev", "sergo", "serk",
    "serka", "sermat", "serna", "serov", "serv", "serva", "server", "sesmin",
    "sest", "sester", "set", "sett", "setälä", "sevel", "sever", "sevtsov",
    "sibul", "sider", "sidor", "sidorenko", "sidorov", "siegel", "sigar",
    "siger", "sigur", "sigus", "sihik", "siht", "sihv", "sihver", "sihvre",
    "siibak", "siiber", "siibert", "siid", "siida", "siider", "siidra",
    "siig", "siigur", "siil", "siilak", "siilats", "siilbaum", "siilbek",
    "siilberg", "siilivask", "siilman", "siilmann", "siim", "siima",
    "siiman", "siimann", "siimar", "siimaste", "siimer", "siimets", "siimisker",
    "siimo", "siimon", "siimpoeg", "siimsalu", "siimsen", "siimson",
    "siimuste", "siin", "siiner", "siinmaa", "siinor", "siion", "siir",
    "siira", "siirak", "siiras", "siird", "siirde", "siire", "siiri",
    "siirm", "siirma", "siirmaa", "siirman", "siirmann", "siirmets",
    "siirmäe", "siirup", "siis", "siispool", "siitam", "siitan", "siitas",
    "siitka", "siitman", "siits", "siiv", "siivas", "siiver", "siivert",
    "siivik", "sika", "sikemäe", "sikkal", "sikkar", "sikk", "sikka",
    "sikkel", "sikker", "sikkut", "sikora", "siks", "sila", "silas",
    "silberg", "silberman", "sild", "silda", "sildam", "sildaru", "silde",
    "silder", "sildever", "sildma", "sildmaa", "sildmets", "sildmäe",
    "sildna", "sildnik", "sildoja", "sildos", "sildre", "sildva", "sildvee",
    "sildver", "sildvere", "silivask", "silk", "silka", "sill", "silla",
    "sillak", "sillakivi", "sillam", "sillamaa", "sillamets", "sillamäe",
    "sillamägi", "sillandi", "silland", "sillaots", "sillap", "sillapere",
    "sillapuu", "sillar", "sillari", "sillart", "sillasoo", "sillaste",
    "sillastu", "sillat", "sillavere", "silliksaar", "silling", "sillo",
    "silm", "silma", "silmberg", "silmer", "silmet", "silp", "silt",
    "silts", "silv", "silva", "silver", "silvere", "silves", "silvester",
    "silvet", "simm", "simma", "simmer", "simmo", "simmul", "simo", "simon",
    "simonen", "simonlatser", "simonov", "simovart", "simpson", "sims",
    "simsalu", "simsel", "simson", "sina", "sinberg", "sind", "sinder",
    "sindonen", "sinervo", "sing", "singi", "singler", "siniallik",
    "sinijärv", "sinikas", "sinik", "sinila", "sinilaid", "sinilill",
    "sinimaa", "sinimets", "sinimäe", "sinimägi", "sinioja", "siniorg",
    "sinipalu", "sinirand", "sinisaar", "sinisalu", "sinisoo", "siniste",
    "sinivee", "siniveer", "siniväli", "sink", "sinka", "sinkel", "sinn",
    "sinna", "sinne", "sino", "sints", "sintsov", "sipelgas", "sipp",
    "sippol", "sipria", "sips", "sipsaka", "sira", "sirak", "sirel",
    "sirelpuu", "sirg", "sirge", "sirgi", "sirgo", "sirgu", "sirk",
    "sirkas", "sirkel", "sirks", "sirma", "sirmann", "siro", "sirotkin",
    "sirp", "siruli", "sirv", "sirvi", "sirvis", "sisask", "siska",
    "sissas", "sitik", "sitnik", "sits", "sitska", "sitt", "sivadi",
    "sivakov", "siven", "sivers", "skirta", "skobelev", "skol", "skorobogatov",
    "skott", "skribanowitz", "skulski", "skvortsov", "slavin", "slobodjan",
    "smidt", "smirnov", "smirnova", "smit", "smith", "smitt", "smoljakov",
    "smolkin", "smolnikov", "snežkov", "snitko", "soba", "sobak", "sobin",
    "sobolev", "sobonen", "socker", "soder", "sodor", "soe", "soekõrv",
    "soemets", "soenurm", "soeoja", "soepõld", "soer", "soerd", "soesoo",
    "soeson", "soever", "sofre", "sohka", "sohl", "soieva", "soin",
    "soini", "soininen", "soinla", "sois", "soit", "sok", "soka", "sokk",
    "sokka", "sokko", "sokman", "sokmann", "sokol", "sokolov", "sokolova",
    "sola", "solba", "soldan", "soldatov", "sole", "solin", "solk",
    "soll", "solla", "solli", "sollman", "solm", "solman", "solmann",
    "solnask", "solo", "solom", "soloman", "solomon", "solomõkov", "solovjov",
    "solvak", "somelar", "somer", "somerik", "somm", "sommer", "somp",
    "son", "sonberg", "sond", "sondberg", "sondla", "sone", "song", "songi",
    "songisepp", "soni", "sonin", "sonk", "sonn", "sonna", "sonne",
    "sonntak", "sono", "sont", "sontag", "sontak", "sonts", "soo", "sooaru",
    "sooba", "sooberg", "soobik", "soodla", "soodna", "soodoma", "soodre",
    "soohein", "soojärv", "sook", "sooka", "sookael", "sookand", "sookask",
    "sookruus", "sookõrv", "sooküla", "sool", "soola", "soolaid", "soolep",
    "soolepp", "soolind", "soolo", "soom", "sooma", "soomaa", "sooman",
    "soomann", "soome", "soomelt", "soomer", "soomere", "soomeri", "soomet",
    "soomets", "soomla", "soomlais", "soomre", "soomuste", "soomäe",
    "soomägi", "soon", "soona", "soonberg", "soond", "soondra", "soone",
    "soonega", "soonets", "sooni", "soonik", "sooniste", "soonlepp",
    "soonpää", "soons", "soontak", "soontalu", "soonurm", "soonvald",
    "soop", "soopa", "soopalu", "soopere", "soopõld", "soor", "soora",
    "soorand", "soorm", "sooro", "sooru", "soos", "soosaar", "soosalu",
    "sooserv", "soosild", "soosoo", "soost", "sooster", "soot", "sootak",
    "sootla", "sootna", "soots", "soova", "soovik", "sooväli", "sopa",
    "sopov", "sopp", "soppe", "sora", "sorg", "sorga", "sorgsepp", "sorgus",
    "sork", "sorkin", "sorm", "sormul", "sormunen", "soro", "sorok",
    "sorokin", "sorokina", "sorra", "sorro", "sorts", "sos", "sosaar",
    "sosi", "sosna", "sosnin", "soss", "sossi", "sot", "sotnik", "sotnikov",
    "sots", "sott", "sova", "sovet", "sovin", "spuhl", "staak", "staal",
    "stamm", "stanislavski", "stark", "starkopf", "starostin", "starr",
    "steffens", "stein", "steinberg", "steinmann", "stelmach", "sten",
    "steng", "stepanov", "stepanova", "stern", "sternfeld", "stint",
    "stok", "stokk", "stolts", "stoom", "storm", "stout", "strand",
    "strandberg", "strang", "strass", "strauss", "streimann", "strelkov",
    "streng", "strenze", "strick", "strohm", "strom", "ström", "strömberg",
    "stroo", "stroom", "struss", "stubbe", "stude", "sturm", "suarez",
    "suban", "subbi", "subbotin", "subi", "subka", "subo", "suda", "sudak",
    "sudakov", "suden", "suga", "sugasep", "sugasepp", "sugar", "sugas",
    "sugg", "sugis", "sugul", "suh", "suharov", "suhharev", "suhhov",
    "suhkur", "suhnov", "suia", "suig", "suigusaar", "suigussaar", "suik",
    "suis", "suisalu", "suislep", "suislepp", "suiste", "suit", "suits",
    "suitso", "suitsu", "suka", "sukamägi", "sukk", "sukka", "sukko",
    "sukles", "sukmit", "sula", "sulaoja", "sulavee", "sulbi", "sulg",
    "suli", "sulin", "sulk", "sull", "sulla", "sullakatko", "sulli",
    "sulling", "sullin", "sullo", "sulu", "sumberg", "sumer", "sumera",
    "sumil", "sumla", "summ", "summel", "summer", "sump", "sumre", "sun",
    "sund", "sundja", "sundla", "sunduk", "sung", "suni", "sunne", "sunt",
    "sunts", "sup", "supi", "supp", "suppi", "supponen", "sura", "surakov",
    "suri", "surin", "surje", "surk", "surkov", "surma", "suro", "surov",
    "surri", "surs", "surva", "susi", "susik", "susimaa", "suslov", "suss",
    "sussi", "susta", "sut", "suter", "sutermäe", "sutin", "sutk", "sutri",
    "sutt", "sutta", "sutter", "sutti", "suttis", "suu", "suuban", "suuberg",
    "suuder", "suuk", "suumann", "suun", "suuna", "suur", "suura", "suurallik",
    "suurhans", "suurjärv", "suurkask", "suurkivi", "suurkuusk", "suurkütt",
    "suurküla", "suurlaht", "suurlaid", "suurma", "suurmaa", "suurman",
    "suurmann", "suurmets", "suurmäe", "suurmägi", "suurniit", "suuroja",
    "suurorg", "suurpere", "suurpõld", "suurrand", "suursaar", "suursalu",
    "suursepp", "suursild", "suursoo", "suursööt", "suurtamm", "suurtee",
    "suurthal", "suurväli", "suurvärav", "suus", "suuster", "suut",
    "suutari", "suutre", "suva", "suvalov", "suve", "suvi", "suvik",
    "suvila", "suvinõmm", "suvirand", "suvisild", "suvist", "suviste",
    "suvorov", "sõber", "sõbra", "sõel", "sõer", "sõerd", "sõgel", "sõlg",
    "sõmer", "sõmera", "sõmerik", "sõmermaa", "sõna", "sõnajalg", "sõnn",
    "sõõrd", "sõõro", "sõõru", "sõõrumaa", "sõra", "sõrg", "sõrk",
    "sõrm", "sõrmus", "sõro", "sõrra", "sõsar", "sõstar", "sõstra",
    "sõtšov", "sõukand", "sõõr", "säde", "sädem", "säga", "sägi", "säilik",
    "säinas", "säkk", "säks", "sälg", "sälik", "säll", "sälli", "sällik",
    "sälts", "sämm", "sämmel", "sänd", "säng", "särav", "särg", "särgava",
    "särglep", "särglepp", "särk", "särki", "särkinen", "särn", "särt",
    "särv", "säsi", "säsk", "säälik", "säär", "säärekõnno", "säärits",
    "sääsk", "sääst", "sööt", "söödi", "söödik", "söörd", "sööt", "süda",
    "südame", "sügis", "süld", "süll", "sülla", "sülluste", "sünd",
    "sündema", "sünk", "sürg", "sürgavere", "sürje", "süsi", "süst",
    "süster", "süt", "sütiste", "sütt", "süva", "süvalo", "süvaorg",
    "süvari", "süve",
    # Extra high-frequency Estonian surnames starting with T-Z
    "taal", "taaler", "taalman", "taalmann", "taaramäe", "tabur", "tael",
    "taevere", "taga", "tagamets", "tagapere", "tagel", "tahk", "tahl",
    "taht", "tahvonen", "taid", "taidla", "taidre", "taim", "taimla",
    "taimre", "taimsaar", "taimsalu", "tain", "takk", "takkis", "taks",
    "talas", "talbak", "talbonen", "tali", "taliga", "talimaa", "talimets",
    "talimäe", "talioja", "talisaar", "talisoo", "taliste", "talivee",
    "talk", "talkis", "talkop", "tall", "talla", "tallermo", "talli",
    "tallika", "tallikas", "talling", "tallinn", "tallmeister", "tallo",
    "talm", "talmar", "talmeister", "talmet", "talp", "talpak", "talpas",
    "talpsepp", "talsi", "talt", "talts", "talu", "talumaa", "talumets",
    "talumäe", "taluoja", "talupoeg", "talur", "talusaar", "taluste",
    "talv", "talva", "talve", "talver", "talvet", "talvi", "talvik",
    "talving", "talvis", "talvist", "talviste", "talvistu", "tamberg",
    "tamm", "tammai", "tammann", "tammela", "tammemaa", "tammemets",
    "tammemäe", "tammemägi", "tammeoja", "tammeorg", "tammeots", "tammer",
    "tammera", "tammeraid", "tammerand", "tammeri", "tammerik", "tammerk",
    "tammert", "tammes", "tammesaar", "tammesalu", "tammesoo", "tammeste",
    "tammet", "tammetalu", "tammeveski", "tammeväli", "tammik", "tammiksalu",
    "tammiku", "tammis", "tammisoo", "tammist", "tammiste", "tammisto",
    "tammistu", "tammpere", "tammjärv", "tammkõrv", "tammla", "tammlaan",
    "tammleht", "tammo", "tammo", "tammoja", "tammsaar", "tammsaare",
    "tammsalu", "tammur", "tamp", "tamper", "tampere", "tampu", "tampuu",
    "tams", "tamsalu", "tamsar", "tamsen", "tamson", "tamverk", "tanel",
    "tang", "tani", "tanil", "tanila", "tanilas", "taniloo", "tanilsoo",
    "taning", "tank", "tankler", "tann", "tanna", "tannberg", "tanne",
    "tanner", "tanni", "tanning", "tanno", "tants", "tanvald", "tanvel",
    "tapp", "tappa", "tapper", "tappo", "taps", "tapupere", "tapver",
    "tarakanov", "tarand", "taras", "tarask", "tarasov", "tarassov", "tare",
    "taremaa", "tarend", "tareste", "targ", "targa", "targama", "targamaa",
    "targem", "targo", "tari", "tarik", "tarikas", "tarimäe", "taring",
    "tarja", "tark", "tarkin", "tarkmeel", "tarkmees", "tarkpea", "tarkus",
    "tarm", "tarma", "tarmak", "tarmas", "tarmet", "tarmisto", "tarmo",
    "tarmu", "tarmula", "tarn", "taro", "tarre", "tarro", "tars", "tart",
    "tarto", "tartu", "taru", "tarum", "tarvas", "tarve", "tarvis", "tarvo",
    "tas", "tasa", "tasak", "tasane", "task", "taska", "taskinen", "tass",
    "tassa", "tasso", "tatar", "tater", "tatrik", "tats", "tatsi", "tattar",
    "tatter", "tauts", "tava", "tavel", "taves", "tavi", "tavits", "teder",
    "tedre", "tedrekull", "tedrema", "tedremaa", "tedremäe", "tedremägi",
    "tedresaar", "tee", "teearu", "teed", "teede", "teedla", "teedumäe",
    "teek", "teekel", "teel", "teelahk", "teem", "teema", "teemaa",
    "teemant", "teemets", "teemusk", "teemäe", "teemägi", "teen", "teene",
    "teenurm", "teeoja", "teeorg", "teepere", "teer", "teesaar", "teesalu",
    "teet", "teetamm", "teetlok", "teetlaus", "teets", "teetsov", "teevee",
    "teeveer", "teevere", "teeäär", "tegelmann", "teger", "tegin", "tegul",
    "tehase", "tehas", "teho", "teigar", "teig", "teik", "teil", "teimann",
    "tein", "teinbas", "teinberg", "teinfeldt", "teino", "teiter", "teiva",
    "teivas", "teive", "tekk", "tekkel", "tekko", "telg", "telga", "telgmaa",
    "telgmäe", "telk", "tell", "tella", "telle", "teller", "telli", "tellik",
    "telling", "tellis", "telliskivi", "tellissaar", "telp", "telpt", "telv",
    "telve", "telvik", "temm", "temmo", "temp", "tempel", "templer", "ten",
    "tend", "tender", "teng", "tenk", "tenn", "tenne", "tenner", "tenni",
    "tennison", "tenno", "tennokese", "tennosaar", "tennov", "tensing",
    "tens", "tenson", "tent", "tenter", "tents", "teo", "teor", "teos",
    "tepa", "tepan", "tepand", "tepandi", "tepanen", "tepas", "teper",
    "teperik", "teplov", "tepo", "tepor", "tepp", "teppa", "teppan",
    "teppe", "tepper", "teppich", "teppo", "tepponainen", "teppor", "teps",
    "tera", "teras", "terasmaa", "terasmäe", "terasmägi", "terav", "terava",
    "teravä", "tere", "terehov", "terentjev", "terep", "terepin", "tereping",
    "teres", "teresk", "terest", "terik", "terk", "terkmann", "term",
    "terman", "termann", "tern", "tero", "terras", "terri", "terro", "ters",
    "tert", "terv", "tervo", "tervonen", "tes", "teska", "teslon", "tess",
    "test", "tet", "tetlov", "tets", "tetsmann", "tett", "teugjas", "teär",
    "thalfeldt", "thalheim", "thamm", "themas", "thiel", "thomas", "thomson",
    "tiara", "tibar", "tibbing", "tiber", "tibo", "tido", "tidu", "tieman",
    "tiemann", "tigane", "tiganik", "tigas", "tigasson", "tihamäe", "tihane",
    "tihhonov", "tihk", "tihomirov", "tiid", "tiide", "tiideberg", "tiidelepp",
    "tiidemaa", "tiidemann", "tiider", "tiidermann", "tiidik", "tiido",
    "tiidor", "tiidrus", "tiidu", "tiidumann", "tiidus", "tiig", "tiigar",
    "tiiger", "tiigi", "tiigimäe", "tiigiste", "tiigivee", "tiik", "tiikmaa",
    "tiilen", "tiim", "tiiman", "tiimann", "tiimus", "tiin", "tiina",
    "tiinas", "tiir", "tiirak", "tiirats", "tiirik", "tiirmaa", "tiirmann",
    "tiis", "tiisel", "tiisk", "tiisler", "tiismaa", "tiismus", "tiit",
    "tiita", "tiitinen", "tiitma", "tiitmaa", "tiits", "tiitsa", "tiitsaar",
    "tiitsman", "tiitsmann", "tiitso", "tiitson", "tiitus", "tiivas",
    "tiivel", "tikk", "tikka", "tikkas", "tikker", "tikkerbär", "tikkerpuu",
    "tikko", "tiks", "tila", "tilga", "tilgar", "tilgre", "tilk", "tilkson",
    "till", "tilla", "tille", "tillemann", "tiller", "tilli", "tilling",
    "tillis", "tillison", "tillmann", "tillo", "tillu", "tilm", "tilo",
    "tilp", "tils", "tilt", "tim", "timak", "timberg", "timm", "timma",
    "timmer", "timmerman", "timmermann", "timmi", "timmo", "timmusk", "timo",
    "timofejev", "timofejeva", "timonen", "timp", "timpka", "timpmann",
    "tims", "timusk", "tina", "tind", "ting", "tingas", "tink", "tinn",
    "tinni", "tinno", "tinnuri", "tino", "tint", "tints", "tintso", "tipp",
    "tippi", "tippo", "tiri", "tirk", "tirm", "tiro", "tirp", "tiru",
    "tirul", "tis", "tischler", "tisler", "tiss", "tister", "tit", "titma",
    "titov", "titova", "tits", "titt", "titter", "tiu", "tivas", "tjango",
    "tobias", "tobin", "tobre", "tobreluts", "tochter", "tode", "toder",
    "todurov", "toh", "tohk", "toht", "tohter", "tohu", "tohv", "tohver",
    "tohvri", "toid", "toik", "toikka", "toim", "toimla", "toit", "toivo",
    "toivonen", "tok", "toka", "tokar", "tokarev", "tokk", "tokko", "tokman",
    "toks", "tolba", "told", "tolder", "tolk", "toll", "tolli", "tolm",
    "tolmats", "tolmoff", "tolmov", "tolmusk", "tolp", "tolpa", "tolpats",
    "tolstov", "tolt", "tom", "toma", "tomak", "toman", "tomas", "tomasberg",
    "tomasov", "tomassov", "tomasson", "tomback", "tombak", "tomberg",
    "tombo", "tome", "tomer", "tomes", "tomi", "tomik", "toming", "tomingas",
    "tomk", "tomm", "tomma", "tommer", "tommik", "tomming", "tommingas",
    "tommula", "tomp", "tomps", "toms", "tomsen", "tomson", "tona", "tond",
    "tonder", "tondi", "tondu", "tone", "tong", "toni", "tonis", "tonismäe",
    "tonisson", "tonk", "tonka", "tonkson", "tonn", "tonna", "tonne",
    "tonni", "tonno", "tonnov", "tono", "tons", "tont", "tonts", "too",
    "toobal", "tood", "toode", "toodre", "toodu", "toom", "tooma", "toomak",
    "tooman", "toomann", "toomas", "toomast", "toombe", "toomberg", "toome",
    "toomela", "toomemaa", "toomemets", "toomemäe", "toomemägi", "toomeoja",
    "toomeorg", "toomepuu", "toomepõld", "toomer", "toomere", "toomes",
    "toomesaar", "toomesalu", "toomesoo", "toomeste", "toomet", "toomi",
    "toomik", "tooming", "toomingas", "toomis", "toomiste", "toomjõe",
    "toomla", "toomlaid", "toompuu", "toompere", "toompoeg", "tooms",
    "toomsalu", "toomsar", "toomsen", "toomson", "toomsoo", "toomvap",
    "toomväli", "toon", "toona", "toone", "toonela", "toonekurg", "tooni",
    "toonik", "toonoja", "toop", "toor", "toora", "tooren", "toorik",
    "toork", "toorman", "toormann", "tooro", "toos", "toost", "toot",
    "toota", "toote", "toots", "tootsen", "tootsi", "tootsman", "tootson",
    "top", "topa", "topasia", "topi", "topkin", "toplaan", "topman",
    "topmann", "topp", "topper", "toppi", "tops", "tora", "torg", "torga",
    "torger", "tori", "torila", "torim", "toring", "tork", "torma", "torm",
    "tormet", "tormi", "tormis", "torn", "toro", "torok", "torokoff",
    "torop", "toropov", "torp", "torpan", "torr", "torro", "tors", "tort",
    "toru", "tos", "tosa", "tosi", "toss", "tosso", "tost", "tot", "toth",
    "tots", "tott", "traks", "trall", "tralla", "tramm", "trankmann",
    "trans", "trass", "traat", "traub", "traum", "traumann", "traus",
    "traut", "trautmann", "trave", "travin", "treff", "treffner", "trei",
    "treial", "treialt", "treiberg", "treier", "treil", "treimann", "treiman",
    "treimets", "treimäe", "trein", "treinberg", "treis", "trell", "trepp",
    "trest", "trestip", "treu", "treuberg", "treufeld", "treufeldt",
    "treuman", "treumann", "treumuth", "treve", "trev", "triib", "triik",
    "triipan", "triipus", "triis", "triisa", "trik", "trikk", "trill",
    "trilljärv", "trillo", "trim", "trink", "trip", "tripp", "trist",
    "trofimov", "troitski", "trojan", "troll", "trolla", "trom", "tromm",
    "tromp", "tron", "troon", "troop", "troost", "trop", "tropp", "tros",
    "tross", "trossmann", "trost", "trot", "trots", "trotski", "trubetski",
    "trubetsky", "trubok", "trubov", "trug", "trui", "truk", "truks",
    "trull", "trum", "trumm", "trummal", "trummar", "trummel", "trummi",
    "trump", "trup", "trupp", "truss", "trust", "truu", "truuba", "truuberg",
    "truud", "truuleht", "truumaa", "truuman", "truumann", "truumets",
    "truumure", "truup", "truupere", "truupõld", "truur", "truus", "truusa",
    "truusalu", "truusööt", "truut", "truuts", "truuverk", "truuvert",
    "truuveski", "truuväli", "truuväärt", "tsaar", "tsahkna", "tsap",
    "tsarenko", "tsarjov", "tsarov", "tsehh", "tsehhov", "tsek", "tseljabov",
    "tsem", "tsep", "tser", "tsern", "tsernov", "tset", "tsib", "tsibul",
    "tsik", "tsim", "tsimbal", "tsimp", "tsing", "tsink", "tsipp", "tsirg",
    "tsirk", "tsirna", "tsirp", "tsirul", "tsit", "tsitron", "tsits",
    "tso", "tsoba", "tsok", "tsopp", "tsor", "tsub", "tsug", "tsuk",
    "tsup", "tsur", "tsvetkov", "tšaikovski", "tšaplin", "tšebotar",
    "tšehhov", "tšek", "tšern", "tšernjak", "tšernov", "tšernõšov",
    "tšesnokov", "tšibisov", "tšikin", "tšistjakov", "tšizov", "tšubarov",
    "tšudakov", "tšugunov", "tšuikin", "tšumakov", "tšupin", "tšurkin",
    "tšutšelov", "tõeväli", "tõhk", "tõigast", "tõkke", "tõld", "tõldsepp",
    "tõlg", "tõlk", "tõll", "tõllassepp", "tõlva", "tõn", "tõnis",
    "tõnismäe", "tõnismägi", "tõnisoja", "tõnison", "tõnissaar", "tõnissalu",
    "tõnisson", "tõnissoo", "tõniste", "tõnjanov", "tõnn", "tõnne",
    "tõnning", "tõnno", "tõnnov", "tõns", "tõnsing", "tõnso", "tõnson",
    "tõnsu", "tõnt", "tõnts", "tõnu", "tõnuri", "tõnurist", "tõnuvere",
    "tõõts", "tõr", "tõra", "tõrk", "tõrm", "tõrma", "tõrva", "tõrv",
    "tõrvand", "tõrvas", "tõrve", "tõs", "tõsine", "tõst", "tõug",
    "tõugas", "tõugu", "tõuk", "tõus", "tõuste", "tõut", "tõuts", "tähe",
    "tähemaa", "tähemäe", "tähepõld", "tähesalu", "täheste", "täheväli",
    "tähis", "tähiste", "tähnas", "täht", "tähtla", "tähtsalu", "tähtvere",
    "täk", "täkk", "täks", "täll", "tälli", "tän", "täna", "tänak",
    "tänava", "tänav", "tänavots", "tänavsuu", "täng", "tänna", "täpp",
    "täps", "täpsi", "tärk", "tärm", "tärn", "tärno", "tärt", "tät",
    "tätt", "tätte", "tättar", "täär", "töid", "tölp", "tölpt", "tölpus",
    "töm", "tömp", "tön", "tönis", "tönn", "töns", "tööt", "tükk",
    "tüks", "tüll", "tülli", "tülp", "tüm", "tümp", "tüng", "tünn",
    "tüp", "tür", "türg", "türk", "türkson", "türm", "türn", "türna",
    "türnpu", "türnpuu", "türp", "türs", "tüss", "tütt", "tüür", "tüüri",
    "tüürimees", "tüüts", "tüvi", "uba", "ubaleht", "uban", "ubar", "ubi",
    "ubin", "udam", "udas", "ude", "udeküll", "udel", "uder", "udras",
    "udre", "udrik", "udso", "udu", "udumäe", "udusaar", "uduste", "uga",
    "ugam", "ugandi", "ugur", "uhk", "uhke", "uht", "uhu", "uib", "uibo",
    "uibokand", "uiboleht", "uibomäe", "uibomägi", "uibopuu", "uibosaar",
    "uibotalu", "uibu", "uid", "uiga", "uik", "uisk", "uit", "uits",
    "uk", "uka", "ukareda", "ukk", "ukki", "ukkon", "ukkonen", "ukra",
    "ukrainski", "uks", "uksti", "uku", "ul", "ula", "ulam", "ulan",
    "ulanov", "ulas", "ulase", "ulb", "ulberg", "uld", "ulen", "ulev",
    "ulf", "ulfsak", "ulg", "uli", "ulj", "uljanov", "uljas", "ulk",
    "ull", "ulla", "ullam", "ulle", "uller", "ulli", "ullmann", "ullo",
    "ulm", "ulma", "ulman", "ulmann", "ulmas", "ulmer", "uln", "ulo",
    "ulp", "ulper", "ulpus", "ulrich", "ulrik", "uls", "ulst", "ult",
    "ulv", "ulvi", "ulvik", "uma", "umalas", "umbe", "umber", "umberg",
    "umbleja", "umjärv", "umm", "ummel", "ummelas", "ummi", "ummik",
    "ummus", "ump", "un", "una", "und", "under", "undi", "undla", "undr",
    "undre", "undrits", "undusk", "une", "ung", "ungar", "unger", "ungern",
    "ungerson", "ungru", "ungur", "uni", "unik", "univer", "unk", "unn",
    "unna", "unne", "unni", "unno", "uno", "unt", "unta", "unter", "untera",
    "unts", "unuk", "unukainen", "up", "upa", "upin", "upit", "upits",
    "upman", "upp", "uppin", "uppus", "ups", "ur", "ura", "ural", "uran",
    "uras", "urba", "urban", "urbanik", "urbanovitš", "urbel", "urberg",
    "urbla", "urbo", "urboja", "urbonas", "urb", "urd", "ure", "urg",
    "urga", "urgard", "urgas", "urge", "urgo", "uri", "urik", "urin",
    "uris", "urk", "urke", "urla", "urle", "urm", "urma", "urman", "urmas",
    "urmet", "urmi", "urmo", "urn", "uro", "urp", "urpa", "urpanen",
    "urr", "urs", "urt", "uru", "urva", "urvak", "urvas", "urve", "urvet",
    "urvik", "urviste", "us", "usa", "usai", "usak", "usakov", "usan",
    "usar", "usatšov", "use", "usen", "usin", "usk", "uska", "uskov",
    "usl", "usler", "usm", "usmanov", "usov", "uspenski", "uss", "ussa",
    "ussakov", "ussanov", "ussar", "ussatšov", "ussi", "ussik", "usso",
    "ussov", "ust", "ustal", "ustallo", "ustav", "ustimenko", "ustinov",
    "ustralov", "ustrikov", "ustrugov", "usu", "usv", "ut", "uta", "utek",
    "uter", "utin", "utkin", "uto", "utr", "uts", "utsar", "utso", "utt",
    "utter", "utti", "utto", "uud", "uuda", "uudam", "uude", "uudeküll",
    "uudelt", "uudemaa", "uudemäe", "uudla", "uudmäe", "uudo", "uudre",
    "uudu", "uue", "uuehendrik", "uueküla", "uuemaa", "uuemets", "uuemäe",
    "uuemägi", "uuemõis", "uuemõisa", "uueni", "uueno", "uuenurm", "uueoja",
    "uuepõld", "uuesaar", "uuesalu", "uuesoo", "uuesti", "uuet", "uuetalu",
    "uuetare", "uuetoa", "uuetõkke", "uueväli", "uuk", "uukareda", "uukivi",
    "uukkivi", "uul", "uula", "uulberg", "uuli", "uulimaa", "uulits",
    "uulma", "uulmaa", "uulman", "uulmann", "uulo", "uum", "uuman", "uumann",
    "uuna", "uund", "uun", "uup", "uur", "uura", "uurberg", "uuring",
    "uurits", "uurman", "uurmann", "uus", "uusa", "uusaed", "uusalu",
    "uusberg", "uusen", "uusi", "uusik", "uusimaa", "uusitalo", "uusk",
    "uuskam", "uusküla", "uusla", "uuslaid", "uusleer", "uusma", "uusmaa",
    "uusman", "uusmann", "uusmees", "uusmets", "uusmäe", "uusmägi", "uusna",
    "uusnurm", "uusoja", "uusorg", "uuspalu", "uuspere", "uuspõld", "uusrand",
    "uussaar", "uussalu", "uussar", "uustal", "uustalo", "uustalu", "uustamm",
    "uustare", "uustulnd", "uusva", "uusvee", "uusväli", "uut", "uutma",
    "uutmaa", "uutmann", "uuts", "uvarov", "vaab", "vaabel", "vaader",
    "vaaderpass", "vaag", "vaagen", "vaak", "vaakmann", "vaaks", "vaal",
    "vaalma", "vaalu", "vaan", "vaap", "vaar", "vaara", "vaarandi",
    "vaarask", "vaarik", "vaarikas", "vaarikmäe", "vaarm", "vaarma",
    "vaarmaa", "vaarman", "vaarmann", "vaarmets", "vaarmäe", "vaarna",
    "vaarpuu", "vaas", "vaasa", "vaasma", "vaasmaa", "vaasna", "vaat",
    "vaatmann", "vaba", "vabamets", "vabamäe", "vabamägi", "vabaorg",
    "vabarna", "vabasalu", "vabrit", "vader", "vadi", "vaga", "vaganov",
    "vagar", "vage", "vagel", "vagen", "vager", "vagi", "vagiström",
    "vago", "vagu", "vagul", "vagula", "vagur", "vaha", "vahar", "vahe",
    "vahejõe", "vahekõnn", "vahela", "vahelaid", "vahem", "vahemaa",
    "vahemets", "vahemäe", "vahenurm", "vaheoja", "vaher", "vahera",
    "vahermets", "vahermägi", "vaherpuu", "vahersalu", "vaherurm", "vahesaar",
    "vahesalu", "vahesild", "vahesoo", "vahest", "vahet", "vahetee",
    "vahevälja", "vahi", "vahik", "vahimets", "vahing", "vahisalu", "vahk",
    "vahkal", "vahkna", "vahl", "vahlberg", "vahman", "vahn", "vaho",
    "vahr", "vahra", "vahramäe", "vaht", "vahta", "vahtel", "vahter",
    "vahtla", "vahtmeister", "vahtmäe", "vahtra", "vahtramaa", "vahtramets",
    "vahtramäe", "vahtramägi", "vahtras", "vahtre", "vahtrik", "vahtsalu",
    "vahtsepp", "vahu", "vahur", "vai", "vaib", "vaid", "vaida", "vaide",
    "vaidel", "vaidema", "vaidemaa", "vaider", "vaidik", "vaidla", "vaidre",
    "vaig", "vaiga", "vaigla", "vaigma", "vaigu", "vaik", "vaika", "vaikla",
    "vaikmaa", "vaikma", "vaikmets", "vaikmäe", "vaikna", "vaiknemets",
    "vaikre", "vaiksaar", "vaiksalu", "vaiksoo", "vaikvee", "vail", "vaim",
    "vaima", "vaimel", "vaimets", "vaimla", "vaimo", "vain", "vaina",
    "vainberg", "vaine", "vainer", "vaing", "vaini", "vainik", "vainio",
    "vaink", "vainküla", "vainlo", "vainloo", "vainma", "vainmaa", "vainmets",
    "vaino", "vainoja", "vainokivi", "vainola", "vainomaa", "vainomets",
    "vainomäe", "vainomägi", "vainonen", "vainosaar", "vainosalu", "vainpere",
    "vainsalu", "vainson", "vainu", "vainula", "vainult", "vainumäe",
    "vainumägi", "vainura", "vait", "vaitmaa", "vaits", "vaiv", "vaja",
    "vajak", "vajakas", "vajar", "vaju", "vaka", "vakar", "vake", "vakermann",
    "vaker", "vakk", "vakka", "vakker", "vakkum", "vakmann", "vaks", "vaksa",
    "vaksman", "vaksmann", "vala", "valba", "valbe", "valberg", "vald",
    "valda", "valdas", "valde", "valdek", "valdemar", "valden", "valder",
    "valdes", "valdi", "valdik", "valdin", "valdma", "valdmaa", "valdman",
    "valdmann", "valdmees", "valdmets", "valdmäe", "valdna", "valdo",
    "valdoja", "valdre", "valdsalu", "valdsen", "valdson", "valdsoo",
    "valdur", "valdus", "vale", "valem", "valen", "valentin", "valer",
    "valeri", "valev", "valg", "valga", "valge", "valgepea", "valgerist",
    "valgesoo", "valgi", "valgis", "valgma", "valgmaa", "valgmäe", "valgo",
    "valgoja", "valgre", "valgu", "valgur", "vali", "valik", "valimaa",
    "valin", "valing", "valis", "valiste", "valj", "valjak", "valjas",
    "valk", "valka", "valkna", "valkman", "valkmann", "valko", "valks",
    "vall", "valla", "vallak", "vallandi", "vallap", "vallas", "vallaste",
    "valle", "valler", "valli", "vallik", "vallikivi", "vallimäe", "vallimägi",
    "vallin", "valling", "vallis", "vallisoo", "valliste", "valliveere",
    "vallman", "vallmann", "vallner", "vallo", "vallsalu", "valm", "valma",
    "valme", "valmer", "valmet", "valmis", "valms", "valner", "valo",
    "valok", "valonen", "valp", "valper", "vals", "valsa", "valsberg",
    "valsi", "valsk", "valsman", "valsmann", "valson", "valss", "valt",
    "valta", "valtenberg", "valter", "valti", "valtin", "valting", "valtman",
    "valtmann", "valtna", "valton", "valtonen", "valts", "valtson", "valtu",
    "valu", "valus", "valv", "valve", "valver", "valvet", "valvik", "vambola",
    "vamm", "vammus", "vana", "vanaaseme", "vanak", "vanakamar", "vanaküla",
    "vanam", "vanamaa", "vanamets", "vanamäe", "vanamölder", "vanamõis",
    "vanamõisa", "vananurm", "vanaoja", "vanari", "vanasaar", "vanasalu",
    "vanaselja", "vanatalu", "vanatoa", "vanaveski", "vand", "vander",
    "vanderer", "vandler", "vandmann", "vane", "vanem", "vanema", "vanemäe",
    "vang", "vangonen", "vani", "vanik", "vaniko", "vanin", "vank", "vanker",
    "vankov", "vann", "vanna", "vannas", "vanne", "vanni", "vannik",
    "vannus", "vano", "vans", "vant", "vants", "vantsi", "vantsu", "vanu",
    "vap", "vapa", "vaper", "vapp", "vapper", "vaps", "vara", "varak",
    "varand", "varandi", "varang", "varas", "varb", "varba", "varblane",
    "varbola", "varbu", "vard", "varda", "varde", "vardi", "vardja",
    "vardo", "vardoja", "vare", "varek", "varem", "varend", "varendi",
    "varep", "vares", "varg", "varga", "vari", "varik", "varikmaa",
    "variksoo", "variku", "varila", "varim", "varimets", "varimäe", "varin",
    "varing", "varipuu", "varis", "varisoo", "variste", "varj", "varjak",
    "varjend", "varju", "varjula", "varjun", "vark", "varka", "varkel",
    "varkki", "varl", "varlamov", "varm", "varma", "varman", "varmann",
    "varn", "varna", "varnik", "varo", "varol", "varp", "varra", "varrak",
    "varres", "varrik", "vars", "varsa", "varsamaa", "varst", "vart",
    "varta", "vartan", "varte", "vartiainen", "vartla", "varts", "vartsen",
    "varu", "varul", "varus", "varusk", "varv", "varva", "varvas", "varvik",
    "vas", "vasa", "vasak", "vasar", "vasara", "vasarik", "vasemägi",
    "vasil", "vasiljev", "vasiljeva", "vasjukov", "vask", "vaska", "vaske",
    "vasko", "vasli", "vasmann", "vass", "vassa", "vassar", "vasser",
    "vasserman", "vassi", "vassil", "vassiljev", "vassiljeva", "vasso",
    "vast", "vasta", "vaste", "vaster", "vastik", "vastopä", "vastr",
    "vastrik", "vasu", "vat", "vata", "vater", "vatk", "vatku", "vatman",
    "vatmann", "vats", "vatsa", "vatsar", "vatsel", "vatsk", "vatt",
    "vatter", "vau", "vaud", "vaul", "vaur", "vaus", "vav", "vavilov",
    "veb", "veber", "veberman", "vebermann", "veberson", "vec", "ved",
    "veda", "vedam", "vede", "vedel", "veden", "veder", "vederka", "vedernikov",
    "vedi", "vedin", "vedler", "vedo", "vedr", "vedro", "vedru", "vee",
    "veeber", "veeborn", "veed", "veede", "veedla", "veedler", "veedra",
    "veegan", "veegen", "veek", "veel", "veelaid", "veelak", "veele",
    "veelma", "veelmaa", "veelo", "veem", "veemaa", "veeman", "veemann",
    "veemees", "veen", "veenberg", "veene", "veenpere", "veenre", "veensalu",
    "veep", "veepalu", "veepere", "veer", "veera", "veerand", "veeranna",
    "veerba", "veerberk", "veere", "veeremaa", "veeremets", "veeremäe",
    "veeren", "veerents", "veeres", "veeret", "veerg", "veeri", "veerik",
    "veering", "veeris", "veerits", "veerla", "veerma", "veermaa", "veerman",
    "veermann", "veermets", "veermäe", "veermägi", "veeroja", "veerpalu",
    "veers", "veersalu", "veersoo", "veert", "veeru", "veerus", "veervald",
    "vees", "veesaar", "veesalu", "veesoo", "veet", "veetamm", "veetla",
    "veetmann", "veetousme", "veetõusme", "veev", "veeva", "veevo", "veeäär",
    "veg", "vega", "veger", "vegi", "veh", "veher", "vehi", "vehik",
    "vehk", "vehl", "vehm", "vehman", "vehmann", "vehn", "veho", "vehr",
    "vei", "veib", "veiber", "veid", "veide", "veidebaum", "veidemaa",
    "veideman", "veidemann", "veiden", "veidenbaum", "veidenberg", "veider",
    "veiderma", "veidermann", "veidi", "veidik", "veidner", "veidrik",
    "veig", "veigel", "veiger", "veik", "veika", "veike", "veiken",
    "veikman", "veiko", "veil", "veilberg", "veiler", "veim", "veiman",
    "veimann", "veimer", "vein", "veinberg", "veinberk", "veiner", "veinla",
    "veinman", "veinmann", "veinpalu", "veint", "veir", "veiram", "veis",
    "veisberg", "veiser", "veiserik", "veismann", "veiss", "veisson",
    "veit", "veitman", "veitmann", "veits", "veitsman", "veiv", "vek",
    "vekk", "vekman", "veks", "veksler", "vel", "vela", "velb", "velba",
    "velberg", "velbri", "veld", "velde", "veldemaa", "veldeman", "veldemann",
    "velden", "velder", "veldermann", "veldi", "veldman", "veldmann",
    "veldre", "vele", "velem", "velema", "velen", "veler", "velg", "velga",
    "velgre", "veli", "velik", "velin", "veling", "veliste", "velitško",
    "velj", "velja", "veljo", "velk", "velka", "velker", "vell", "vella",
    "vellak", "vellam", "vellama", "vellamaa", "vellamäe", "vellap", "velle",
    "vellema", "vellemaa", "vellemäe", "vellen", "vellend", "vellenurm",
    "veller", "vellerind", "velles", "vellesalu", "velleste", "vellet",
    "velli", "vellik", "vellin", "velling", "vellis", "velliste", "vellman",
    "vellmann", "vellner", "vello", "vellomäe", "vellonen", "velm", "velman",
    "velmann", "velme", "velmer", "velmet", "velmre", "veln", "velner",
    "velo", "velp", "velper", "vels", "velsk", "velsker", "velskre",
    "velson", "velt", "velta", "veltba", "veltbach", "velten", "velter",
    "velti", "veltman", "veltmann", "veltmäe", "veltri", "velts", "veltson",
    "velv", "velve", "velver", "velvet", "vem", "vemma", "vemmel", "ven",
    "vena", "vend", "venda", "vende", "vendel", "vendelin", "vender",
    "venderström", "vendi", "vendik", "vendla", "vendt", "vene", "venediktov",
    "venelaine", "venelainen", "venemaa", "vener", "venes", "venesaar",
    "veng", "venger", "veni", "venig", "venik", "venk", "venkov", "venn",
    "venna", "venne", "vennik", "venno", "vens", "vensel", "vensk", "venska",
    "venski", "vent", "venta", "venter", "venti", "ventman", "ventmann",
    "vents", "ventsel", "ventsi", "ventsl", "ventsov", "venu", "venz",
    "vep", "veper", "vepper", "ver", "vera", "verb", "verba", "verbit",
    "verbitski", "verd", "verde", "verdi", "verdon", "vere", "verem",
    "veremejev", "veren", "veres", "veressov", "veret", "verev", "vereva",
    "verevkin", "verevs", "verg", "verga", "vergi", "verh", "verhov",
    "veri", "verik", "veril", "verin", "veris", "verit", "verk", "verka",
    "verke", "verkman", "verl", "verlin", "verm", "verman", "vermann",
    "verme", "vermer", "vermet", "vern", "verna", "verner", "vernik",
    "vernin", "verno", "vero", "veromann", "verp", "verr", "verrev",
    "verro", "vers", "versh", "versinin", "verso", "verst", "vert", "verta",
    "verter", "vertman", "vertmann", "verts", "veru", "verv", "ves", "vesa",
    "vese", "vesel", "veselov", "vesi", "vesiaid", "vesik", "vesil",
    "vesila", "vesilaid", "vesilind", "vesilo", "vesiloik", "vesiloo",
    "vesimaa", "vesimets", "vesimäe", "vesin", "vesing", "vesioja",
    "vesirand", "vesis", "vesisalu", "vesiste", "vesk", "veska", "veske",
    "vesker", "veski", "veskia", "veskila", "veskilt", "veskimaa",
    "veskimets", "veskimäe", "veskimägi", "veskioja", "veskiorg", "veskisaar",
    "veskisalu", "veskiste", "veskiväli", "vesko", "veskoja", "veskus",
    "vesm", "vesman", "vesmann", "vesmes", "vesn", "vesp", "vesper", "vess",
    "vessa", "vessar", "vessart", "vesse", "vessel", "vesser", "vessi",
    "vessik", "vessin", "vessman", "vessmann", "vest", "vesta", "vestel",
    "vester", "vesterinen", "vesti", "vestik", "vestla", "vestli", "vestman",
    "vestmann", "vestrik", "vestung", "vesu", "vet", "veta", "vetemaa",
    "vetemäe", "veter", "vetik", "vetka", "vetl", "vetman", "veto", "vetr",
    "vetrov", "vets", "vetsa", "vetser", "vetsi", "vett", "vetter", "vetti",
    "vettik", "vetu", "vev", "via", "vib", "vibo", "vibu", "vibur", "vic",
    "vid", "vida", "vide", "vider", "videvik", "vidi", "vidik", "vidil",
    "vidin", "vidjakin", "vido", "vidr", "vidrik", "vie", "vieg", "viel",
    "vien", "vieno", "vier", "viera", "vieri", "vierik", "vierk", "vierman",
    "viero", "vies", "viet", "vig", "viga", "vigel", "viger", "vigi",
    "vigla", "vigma", "vigo", "vigolainen", "vigur", "vih", "viha",
    "vihalem", "vihalemm", "viham", "vihand", "vihandi", "vihane", "vihar",
    "vihas", "vihasoo", "vihast", "vihaste", "vihe", "vihel", "viher",
    "viherpuu", "vihi", "vihik", "vihil", "vihk", "vihm", "vihma", "vihman",
    "vihmann", "vihmar", "vihmaru", "vihmoja", "vihmre", "viho", "vihr",
    "viht", "vihta", "vihtel", "vihter", "vihterpal", "vihtla", "vihtma",
    "vihto", "vihtol", "vihtor", "vihtra", "vihtre", "vihu", "vihul",
    "vihula", "vihur", "vihuri", "vihvelin", "vii", "viia", "viiand",
    "viiar", "viiard", "viiart", "viias", "viiask", "viib", "viiberg",
    "viibik", "viibus", "viid", "viida", "viidak", "viidakas", "viidalepp",
    "viidas", "viide", "viidebaum", "viidemaa", "viidemann", "viider",
    "viidik", "viidikas", "viiding", "viido", "viidul", "viig", "viiga",
    "viigand", "viigant", "viige", "viigel", "viigi", "viigimäe", "viigipuu",
    "viigisalu", "viigisoo", "viik", "viika", "viikberg", "viikholm",
    "viikla", "viiklepp", "viikma", "viikmaa", "viikman", "viikmann",
    "viikmäe", "viikna", "viiko", "viikoja", "viikol", "viiksalu", "viil",
    "viila", "viilap", "viilas", "viilberg", "viile", "viileberg", "viilep",
    "viiles", "viili", "viilik", "viiling", "viilip", "viilipus", "viilma",
    "viilmaa", "viilman", "viilmann", "viilme", "viilmets", "viilmäe",
    "viilo", "viilol", "viilop", "viilp", "viilukas", "viilup", "viilus",
    "viim", "viima", "viimne", "viimsalu", "viimsi", "viin", "viina",
    "viinak", "viinamäe", "viinamägi", "viinapuu", "viinik", "viio", "viip",
    "viips", "viir", "viira", "viirak", "viiral", "viiralt", "viirand",
    "viiras", "viird", "viire", "viirelaid", "viirend", "viirep", "viires",
    "viiret", "viirg", "viiri", "viirik", "viiring", "viirlaid", "viirma",
    "viirmaa", "viirman", "viirmann", "viirmets", "viirmäe", "viirna",
    "viiro", "viiroja", "viirok", "viirpalu", "viirsalu", "viirsoo", "viirt",
    "viiru", "viis", "viisa", "viisak", "viisalu", "viise", "viisel",
    "viisimaa", "viising", "viisitamm", "viisk", "viiska", "viisma",
    "viismaa", "viisman", "viismann", "viisnap", "viisnapuu", "viispert",
    "viissalu", "viist", "viiste", "viisu", "viisut", "viit", "viita",
    "viitak", "viital", "viitamäe", "viitanen", "viitar", "viitas", "viite",
    "viitel", "viiter", "viiti", "viitik", "viitin", "viiting", "viitkar",
    "viitkin", "viitla", "viitma", "viitmaa", "viitman", "viitmann",
    "viitmäe", "viito", "viitol", "viitong", "viitpoom", "viitra", "viitre",
    "viits", "viitsa", "viitso", "viitson", "viitsur", "viitu", "viitus",
    "viiv", "viiva", "viive", "viiver", "viivi", "viivik", "vik", "vika",
    "vikat", "viki", "vikin", "viking", "vikk", "vikker", "vikki", "vikko",
    "vikman", "vikmann", "viko", "viks", "viksi", "viksni", "vikson",
    "vikt", "viktor", "viktorov", "viktorova", "vil", "vila", "vilak",
    "vilan", "vilas", "vilb", "vilba", "vilbas", "vilbaste", "vilberg",
    "vilbiks", "vilbo", "vilbre", "vild", "vilda", "vilde", "vilden",
    "vilder", "vildi", "vildin", "vildmaus", "vildo", "vildt", "vile",
    "vilep", "vilepill", "viles", "vilet", "vilg", "vilga", "vilgas",
    "vilgats", "vilge", "vilgo", "vilgu", "vili", "vilik", "vilimaa",
    "vilimets", "vilimäe", "vilin", "vilip", "vilippus", "vilipuu", "vilipõld",
    "vilis", "vilisoo", "viliste", "vilisto", "vilit", "vilj", "vilja",
    "viljak", "viljakainen", "viljam", "viljamaa", "viljamets", "viljamäe",
    "viljan", "viljandi", "viljanen", "viljar", "viljasaar", "viljasoo",
    "viljaste", "viljat", "viljo", "vilju", "viljus", "vilk", "vilka",
    "vilkas", "vilke", "vilken", "vilkman", "vilkmann", "vilko", "vilks",
    "vill", "villa", "villak", "villako", "villam", "villand", "villandi",
    "villane", "villap", "villas", "ville", "villem", "villemi", "villems",
    "villemson", "villen", "viller", "villers", "villert", "villi", "villig",
    "villik", "villin", "villing", "villis", "villiste", "villman",
    "villmann", "villo", "villomann", "villonen", "villota", "villu",
    "villum", "villup", "vilm", "vilma", "vilman", "vilmann", "vilms",
    "viln", "vilner", "vilo", "vilok", "vilosius", "vilp", "vilpa",
    "vilpart", "vilper", "vilpo", "vilppu", "vilpus", "vils", "vilsar",
    "vilsen", "vilson", "vilt", "vilta", "vilter", "viltmann", "vilto",
    "vilts", "viltšinski", "vilu", "vilumaa", "vilumets", "vilumäe",
    "vilumägi", "viluoja", "vilur", "vilus", "viluste", "vilut", "vilv",
    "vilve", "vilver", "vim", "vima", "vimberg", "vimm", "vimma", "vimmel",
    "vimmsaare", "vin", "vina", "vinberg", "vind", "vinde", "vinder",
    "vindi", "vindla", "vindo", "vine", "viner", "ving", "vinga", "vinger",
    "vingi", "vingisaar", "vingissaar", "vingo", "vingre", "vini", "vinik",
    "vinin", "vink", "vinka", "vinkel", "vinker", "vinkman", "vinkmann",
    "vinko", "vinn", "vinna", "vinnal", "vinne", "vinni", "vinnik", "vinnikov",
    "vinno", "vino", "vinogradov", "vinogradova", "vinokurov", "vins",
    "vinsel", "vinski", "vinson", "vint", "vinta", "vinter", "vinti",
    "vintman", "vints", "vintse", "vintser", "vintson", "vintsuk", "vio",
    "vip", "viper", "vipp", "vipper", "vipre", "vips", "vir", "vira",
    "virak", "viras", "vird", "vire", "virek", "viren", "vires", "virg",
    "virga", "virge", "virgi", "virgo", "virgu", "viri", "virik", "virin",
    "virk", "virka", "virkebau", "virkel", "virki", "virkki", "virkman",
    "virkmann", "virko", "virks", "virku", "virkus", "virl", "virla",
    "virm", "virma", "virman", "virmann", "virme", "virn", "virna", "virnas",
    "viro", "virolainen", "virola", "virolain", "viromaa", "viron", "viroon",
    "viros", "virp", "virr", "virro", "virru", "virs", "virsa", "virsi",
    "virsk", "virsu", "virt", "virta", "virtanen", "virte", "virtman",
    "virtmann", "virto", "virts", "viru", "virula", "virulane", "virumaa",
    "virumäe", "virunurm", "viruorg", "virupalu", "virus", "virve", "virves",
    "virveste", "vis", "visa", "visak", "visas", "vise", "visel", "viser",
    "vish", "visi", "visik", "visil", "visk", "viska", "viskar", "viske",
    "viski", "viskman", "viskmann", "visko", "viskov", "viskus", "visl",
    "visla", "vislap", "vislapuu", "vism", "visman", "vismann", "visn",
    "visnap", "visnapuu", "visnev", "visnevski", "viso", "visp", "vispel",
    "visper", "viss", "vissa", "vissak", "vissar", "visse", "vissel",
    "visser", "vissi", "vissik", "visso", "vist", "vista", "vister", "visti",
    "vistrik", "visu", "vit", "vita", "vital", "vitali", "vitanen", "vitar",
    "vitas", "vite", "vitel", "viter", "viti", "vitik", "vitin", "vitismann",
    "vitja", "vitk", "vitka", "vitkin", "vitkovski", "vitm", "vitman",
    "vitmann", "vitmer", "vito", "vitok", "vitol", "vitols", "vitos",
    "vitr", "vitrik", "vits", "vitsa", "vitsak", "vitsas", "vitse", "vitsik",
    "vitsman", "vitso", "vitsur", "vitsut", "vitt", "vitta", "vitte",
    "vitter", "vitti", "vittik", "vitto", "vitu", "vitur", "viv", "viva",
    "vivi", "vjaz", "vjazmin", "vlad", "vladimir", "vladimirov", "vladimirova",
    "vlas", "vlasenko", "vlask", "vlasov", "vlasova", "vlassov", "vlassova",
    "vod", "voda", "vodja", "vodolaz", "vogel", "voh", "voha", "vohl",
    "vohla", "vohm", "vohma", "vohu", "voi", "void", "voida", "voide",
    "voido", "voig", "voika", "voik", "voikman", "voim", "voiman", "voimla",
    "voin", "voina", "voinov", "voir", "vois", "voisa", "voisk", "voit",
    "voita", "voite", "voitel", "voiter", "voiti", "voitik", "voitk",
    "voitka", "voitkovski", "voito", "voits", "voiv", "voival", "voj",
    "vok", "voka", "vokk", "vokka", "vokke", "vokko", "vokman", "voks",
    "voksepp", "vol", "vola", "volb", "volberg", "vold", "volde", "voldemar",
    "voldi", "voldin", "voldman", "voldre", "vole", "volek", "volev",
    "volf", "volfe", "volfer", "volfson", "volg", "volga", "volger", "volgin",
    "voli", "volik", "volin", "volis", "volk", "volka", "volke", "volker",
    "volkmann", "volko", "volkonski", "volkov", "volkova", "voll", "volla",
    "volle", "voller", "volli", "vollin", "volling", "vollman", "vollmann",
    "vollmer", "vollo", "vollrat", "volm", "volma", "volman", "volmann",
    "volmar", "volmer", "volmerson", "volmre", "voln", "volnov", "volo",
    "volodin", "volok", "volos", "volost", "volosov", "volot", "volov",
    "volp", "volper", "vols", "volsk", "volski", "volt", "volta", "volten",
    "volter", "volti", "voltin", "voltman", "voltmann", "voltri", "volts",
    "volv", "von", "vond", "vonder", "vong", "vonk", "vonka", "vonno",
    "voo", "vood", "voode", "vooder", "voodla", "voog", "vooga", "voogand",
    "vooge", "voogel", "voogla", "vooglaid", "voogma", "voogre", "voogu",
    "vook", "vool", "voola", "voolaid", "voolaine", "voolam", "voolar",
    "voolas", "voole", "voolen", "voolens", "vooler", "vooli", "voolik",
    "voolma", "voolmaa", "voolman", "voolmann", "voolmer", "voolo", "voolpriit",
    "voolu", "voom", "vooman", "voomets", "voon", "voona", "voop", "voor",
    "voora", "voorand", "voore", "vooremaa", "vooremets", "vooremäe",
    "vooremägi", "voorend", "vooreoja", "voorer", "voores", "vooreste",
    "voori", "voorik", "voorimees", "vooris", "voork", "voorma", "voormaa",
    "voorman", "voormann", "voormansik", "voormets", "voormäe", "vooro",
    "voors", "voort", "voortmann", "vooru", "voos", "voosa", "voosalu",
    "voosel", "voot", "voote", "vootel", "voots", "vop", "vor", "vora",
    "vorb", "vorberg", "vorbuse", "vord", "vore", "vorg", "vori", "vork",
    "vorka", "vorm", "vorma", "vorms", "vormsi", "vorn", "vorna", "vornik",
    "voro", "vorobjov", "vorobjova", "vorok", "voron", "voronenko", "voronin",
    "voronina", "voronkov", "voronov", "voronova", "vorontsov", "vorontsova",
    "voropajev", "voros", "vorot", "vorp", "vorr", "vorro", "vors", "vorst",
    "vort", "vorts", "voru", "vos", "vosa", "vosk", "voskresenski", "vosm",
    "vosman", "vosmann", "vosmi", "voss", "vossa", "vossar", "vosse",
    "vossi", "vosso", "vost", "vostokov", "vostr", "vostrikov", "vot",
    "vota", "voti", "votin", "votk", "vots", "vott", "vov", "vova", "vovk",
    "vrab", "vrager", "vram", "vran", "vras", "vrat", "vred", "vrem",
    "vren", "vres", "vrid", "vries", "vrik", "vrim", "vrin", "vris",
    "vrit", "vrob", "vrobel", "vrubel", "vse", "vseviov", "vsevolodov",
    "vtorov", "vug", "vuh", "vui", "vuk", "vul", "vulf", "vulfson", "vulk",
    "vull", "vulla", "vulp", "vuls", "vult", "vund", "vunder", "vunderlich",
    "vung", "vunk", "vunn", "vunt", "vunts", "vur", "vura", "vurg", "vuri",
    "vurk", "vurm", "vurma", "vurn", "vuro", "vurr", "vurs", "vurt", "vurv",
    "vus", "vuss", "vust", "vut", "vutt", "vutta", "vutti", "vutto", "võb",
    "võd", "võg", "võh", "võha", "võhma", "võhmar", "võhmu", "võhu",
    "või", "võid", "võida", "võide", "võidi", "võido", "võidu", "võidula",
    "võig", "võigas", "võige", "võik", "võika", "võikla", "võiko", "võim",
    "võima", "võime", "võimla", "võimre", "võin", "võip", "võir", "võis",
    "võisa", "võisik", "võisiku", "võit", "võita", "võite", "võiti",
    "võitka", "võitla", "võitlus", "võitma", "võito", "võits", "võitu",
    "võiv", "võl", "võla", "võle", "võlg", "võll", "võlla", "võlli",
    "võllo", "võlu", "võlumägi", "võlur", "võm", "võmm", "võn", "võnd",
    "võng", "võnk", "võnn", "võnnu", "võno", "võnt", "võõ", "võõb",
    "võõba", "võõbu", "võõbus", "võõg", "võõl", "võõm", "võõp", "võõr",
    "võõra", "võõras", "võõrk", "võõrm", "võõro", "võõrs", "võõru",
    "võõs", "võp", "võr", "võra", "võrd", "võrg", "võrgu", "võri",
    "võrk", "võrka", "võrkla", "võrklaev", "võrko", "võrm", "võrn", "võrno",
    "võro", "võrr", "võrre", "võrs", "võrt", "võrts", "võru", "võruk",
    "võrumaa", "võs", "võsa", "võsak", "võsal", "võsam", "võsamaa",
    "võsamets", "võsamäe", "võsan", "võsar", "võsas", "võsaste", "võse",
    "võsi", "võsk", "võsm", "võso", "võsokov", "võss", "võssotski", "võst",
    "võsu", "võsuke", "võsula", "võsumaa", "võsumets", "võsumäe", "võsur",
    "võt", "võta", "võti", "võtk", "võtm", "võtme", "võts", "võtt",
    "võtti", "võtu", "väb", "väd", "väe", "väel", "väem", "väen", "väer",
    "väes", "väet", "väg", "väga", "väge", "vägev", "vägi", "vägiste",
    "väh", "väha", "vähe", "vähem", "vähi", "vähik", "vähk", "vähkja",
    "vähkl", "vähkmann", "vähl", "väho", "vähv", "väi", "väid", "väide",
    "väik", "väike", "väikekene", "väikemaa", "väikemees", "väikemets",
    "väikemäe", "väikene", "väikesaar", "väiksalu", "väil", "väim",
    "väimela", "väin", "väina", "väinaste", "väino", "väinoja", "väinola",
    "väinsalu", "väis", "väisa", "väisanen", "väisk", "väist", "väit",
    "väits", "väk", "väl", "väla", "välb", "välba", "välbe", "väld",
    "välde", "väli", "välik", "välimaa", "välimets", "välimäe", "välimägi",
    "välin", "väling", "välinurm", "välis", "välisaar", "välisalu", "välisoo",
    "väliste", "välja", "väljaots", "väljaotsa", "väljar", "väljas",
    "väljataga", "väljaääre", "välk", "välke", "välkmann", "väll", "välla",
    "välli", "vällik", "välling", "vällo", "välm", "välma", "välman",
    "välmann", "välme", "väln", "välo", "välp", "väls", "vält", "välta",
    "välts", "välu", "väm", "vämm", "vän", "vänd", "vändra", "väng",
    "vänge", "vängel", "vängo", "vänk", "vänn", "vänna", "vänni", "vänno",
    "väns", "vänt", "vänta", "vänter", "vänts", "väp", "vär", "vära",
    "värat", "värav", "värava", "värb", "värbu", "värd", "värdi", "väre",
    "värel", "vären", "värg", "värgu", "väri", "värik", "värin", "väris",
    "värk", "värka", "värke", "värkman", "värl", "värm", "värma", "värman",
    "värmann", "värme", "värn", "värna", "värnik", "värno", "väro", "värp",
    "värr", "värs", "värsi", "värsk", "värska", "värss", "värt", "värta",
    "värte", "värten", "värti", "värtina", "värtman", "värtmann", "värtn",
    "värtna", "värto", "värts", "väru", "värv", "värva", "värve", "värvi",
    "värvik", "värvil", "värvin", "värvo", "väs", "väsa", "väsi", "väsik",
    "väsim", "väsk", "väsm", "väso", "väss", "väst", "väster", "västrik",
    "vät", "väte", "väti", "vätk", "väts", "vätt", "vätta", "vätti", "vää",
    "vääg", "vääk", "vääl", "vääm", "vään", "vääna", "väänik", "vääno",
    "väär", "väära", "väärd", "vääre", "vääri", "väärik", "vääring",
    "vääris", "väärk", "väärm", "väärma", "väärmaa", "väärman", "väärmann",
    "väärn", "vääro", "väärs", "väärsi", "väärsoo", "väärt", "väärtmaa",
    "väärtman", "väärtmann", "väärtna", "väärtus", "vääs", "vääsk", "vääst",
    "väät", "vääti", "vääts", "väätsa", "vöö", "vööd", "vööde", "vööl",
    "vööm", "vööman", "vöömann", "vöör", "vööra", "vöörm", "vöörman",
    "vöörmann", "vöörs", "vöös", "vööt", "vü", "vürst", "wagner", "wahl",
    "walter", "weber", "weiss", "werner", "wester", "westerberg", "wiedemann",
    "wilde", "wilhelm", "williams", "wilson", "winter", "wolf", "wolff",
    "wright", "wõrk", "õepa", "õig", "õige", "õigeus", "õiglane", "õiglas",
    "õigla", "õiglik", "õigus", "õim", "õima", "õimla", "õis", "õisa",
    "õispuu", "õism", "õismaa", "õismets", "õismäe", "õismägi", "õisnurm",
    "õisoja", "õisorg", "õisp", "õispuu", "õiss", "õissaar", "õissalu",
    "õissar", "õist", "õiste", "õit", "õits", "õitspuu", "õkva", "õl",
    "õla", "õle", "õlg", "õli", "õlik", "õll", "õlle", "õllek", "õllo",
    "õlm", "õlu", "õm", "õmblus", "õn", "õng", "õnge", "õngit", "õnn",
    "õnna", "õnne", "õnnela", "õnnemaa", "õnnemäe", "õnnepalu", "õnnes",
    "õnnesaar", "õnnesalu", "õnnest", "õnni", "õnnik", "õnnis", "õnniste",
    "õnno", "õp", "õpa", "õpe", "õpetaja", "õpi", "õpik", "õpil", "õpp",
    "õr", "õra", "õrg", "õrk", "õrn", "õrna", "õrne", "õrnik", "õro",
    "õrs", "õrt", "õru", "õs", "õss", "õt", "õu", "õue", "õuemaa", "õuemets",
    "õuemäe", "õuenurm", "õueoja", "õues", "õuesaar", "õuesalu", "õun",
    "õuna", "õunaaed", "õunak", "õunamäe", "õunamägi", "õunap", "õunapuu",
    "õunas", "õunaste", "õunla", "õunloo", "õunmaa", "õunman", "õunmann",
    "õunmets", "õunmäe", "õunpuu", "õunsaar", "õunsalu", "õunsoo", "õunt",
    "õus", "õust", "äb", "äg", "äh", "äi", "äia", "äik", "äike", "äikene",
    "äil", "äim", "äin", "äis", "äk", "äke", "äkk", "äkke", "äkki", "äks",
    "äksi", "äl", "äla", "äll", "älli", "ällo", "älm", "älv", "äm", "ämb",
    "ämblik", "ämm", "ämma", "ämme", "ämmi", "ämmo", "ämp", "än", "äng",
    "änga", "änge", "ängi", "ängl", "ängo", "änk", "änn", "änna", "änni",
    "änno", "äns", "änt", "äp", "äpp", "är", "ära", "ärb", "ärd", "äre",
    "ärg", "ärge", "äri", "ärik", "ärk", "ärl", "ärm", "ärma", "ärman",
    "ärmann", "ärme", "ärmi", "ärmo", "ärmp", "ärms", "ärmu", "ärn", "ärna",
    "ärni", "ärnik", "ärnits", "ärno", "äro", "ärp", "ärr", "ärra", "ärs",
    "ärt", "ärtis", "ärtu", "äru", "ärv", "äs", "äsa", "äse", "äsi", "äsk",
    "äss", "ässa", "ässe", "ässi", "ässo", "äst", "ät", "äta", "äte", "äti",
    "ätk", "äts", "ätt", "ätta", "ätti", "ätto", "ää", "ääd", "äädik", "ääk",
    "ääl", "ääm", "ään", "äär", "äära", "ääre", "ääremaa", "ääremets",
    "ääremäe", "ääri", "äärik", "ääris", "äärma", "äärmaa", "äärman",
    "äärmann", "äärme", "äärmets", "äärmäe", "ääro", "äärs", "äärt", "ääs",
    "ääsk", "ääsm", "ääsma", "ääsmaa", "ääso", "ääst", "äät", "öb", "öd",
    "ög", "öh", "öi", "ök", "öl", "öla", "öld", "öle", "ölg", "öli", "öll",
    "ölla", "ölle", "ölli", "öllo", "ölm", "ölv", "öm", "ömb", "ömm", "ön",
    "öng", "önn", "öp", "öpik", "ör", "öra", "örd", "öre", "örg", "öri",
    "örk", "örm", "örn", "öro", "örr", "örs", "ört", "öru", "ös", "öss",
    "öst", "öster", "österberg", "öström", "öt", "ött", "öö", "ööb", "ööbik",
    "ööd", "öög", "öök", "öökull", "ööl", "ööm", "öön", "ööp", "öör", "öös",
    "ööt", "üb", "üd", "üdi", "üg", "üh", "ühe", "ühend", "ühi", "ühik",
    "ühin", "ühis", "üht", "ühte", "ühtegi", "üi", "ük", "üks", "üksik",
    "üksine", "üksinurm", "üksip", "üksk", "üksküla", "üksm", "üksvärav",
    "ül", "üla", "ülak", "ülal", "ülam", "ülamets", "ülamäe", "ülan", "ülar",
    "ülas", "ülase", "ülb", "üld", "üle", "üleaed", "ülejõe", "ülek",
    "ülem", "ülema", "ülemaa", "ülemets", "ülemäe", "ülemiste", "ülen",
    "ülenurm", "ülenurme", "üleoja", "üleorg", "ülep", "üler", "üles",
    "ülesoo", "ület", "ülev", "ülevain", "üleva", "üli", "ülik", "ülis",
    "ülk", "üll", "ülla", "üllar", "ülle", "üller", "ülli", "üllo", "ülm",
    "ülp", "üls", "ült", "ülü", "üm", "üma", "ümar", "ümara", "ümarik",
    "ümb", "ümber", "ümberg", "ümm", "ümmer", "ün", "üng", "ünk", "ünn",
    "üno", "üp", "üpp", "üpr", "üprus", "ür", "üra", "ürd", "üre", "ürg",
    "ürga", "ürge", "ürgo", "üri", "ürk", "ürm", "ürn", "üro", "ürr", "ürs",
    "ürt", "üru", "üs", "üsa", "üse", "üsi", "üsk", "üss", "üst", "üt",
    "üta", "üte", "üti", "ütk", "üts", "ütsi", "ütsik", "ütsm", "ütt",
    "ütti", "ütto", "üü", "üüd", "üüg", "üük", "üül", "üüm", "üün", "üüp",
    "üür", "üüra", "üüri", "üürike", "üürikene", "üüris", "üürm", "üüs",
    "üüst", "üüt", "zabel", "zaharov", "zahharov", "zaitsev", "zaitseva",
    "zak", "zakharov", "zaleski", "zalman", "zam", "zdanovitš", "zeiger",
    "zeisig", "zelinski", "zemskov", "zentsik", "zepp", "zerk", "zerno",
    "zibor", "ziegler", "ziemann", "zih", "ziil", "zilk", "zill", "zimm",
    "zimmer", "zimmerman", "zimmermann", "zina", "zink", "zinn", "zintšenko",
    "zipp", "zirk", "zirkel", "zisko", "zjablov", "zlobin", "zlotnik",
    "znamenski", "zobel", "zobin", "zolin", "zolkin", "zolo", "zolotarev",
    "zolotov", "zon", "zopp", "zorin", "zorko", "zorro", "zub", "zubarev",
    "zubkov", "zubov", "zubtsov", "zuev", "zujev", "zuk", "zukov", "zul",
    "zum", "zun", "zup", "zupping", "zur", "zurav", "zuravljov", "zuss",
    "zut", "zverev", "zvjagin", "zõbin", "zõkov", "ždanov", "žigulin",
    "žil", "žilin", "žilinski", "žilkin", "žirnov", "žukov", "žukova",
    "žukovski", "žuravljov", "žuravljova", "žurba", "žutškov",
)

USER_AGENT = "south-estonian-nltk-gazetteer/1.0 (https://github.com/south-estonian-nlp/south-estonian-nltk)"

# Every item with a Võro Wikipedia article: its titles and its types. One query for all of it times out.
# "p:P31/ps:P31" also returns types that Wikidata does not rank first, such as "country" for England.
_HAS_VRO_ARTICLE = "?a schema:isPartOf <https://fiu-vro.wikipedia.org/> ; schema:about ?item"
VROWIKI_QUERIES: dict[str, str] = {
    "vro": f"SELECT ?item ?value WHERE {{ {_HAS_VRO_ARTICLE} ; schema:name ?value . }}",
    "et": f"SELECT ?item ?value WHERE {{ {_HAS_VRO_ARTICLE} . "
          "?b schema:about ?item ; schema:isPartOf <https://et.wikipedia.org/> ; schema:name ?value . }",
    "en": f"SELECT ?item ?value WHERE {{ {_HAS_VRO_ARTICLE} . "
          "?b schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?value . }",
    "types": f"SELECT ?item ?value WHERE {{ {_HAS_VRO_ARTICLE} . ?item p:P31/ps:P31 ?value . }}",
}

# South Estonian Wikidata SPARQL queries (5 counties: Võru, Põlva, Valga, Viljandi, Tartu)
# Uses bounded 1-or-2-hop P131 joins instead of unbounded P131+ so queries complete in ~2-5s.
WIKIDATA_QUERIES: dict[str, tuple[str, str, str]] = {
    "se_villages": (
        "LOC",
        "village",
        """
SELECT DISTINCT ?item ?vroLabel ?etLabel ?enLabel WHERE {
  VALUES ?county { wd:Q188076 wd:Q191813 wd:Q192362 wd:Q192061 wd:Q192370 }
  ?muni wdt:P131 ?county .
  ?item wdt:P131 ?muni .
  VALUES ?type { wd:Q51049922 wd:Q3744870 wd:Q15648836 wd:Q50809253 wd:Q11881845 }
  ?item wdt:P31 ?type .
  OPTIONAL { ?item rdfs:label ?vroLabel . FILTER(LANG(?vroLabel) = "vro") }
  OPTIONAL { ?item rdfs:label ?etLabel . FILTER(LANG(?etLabel) = "et") }
  OPTIONAL { ?item rdfs:label ?enLabel . FILTER(LANG(?enLabel) = "en") }
  FILTER(BOUND(?vroLabel) || BOUND(?etLabel))
}
LIMIT 5000
""",
    ),
    "se_nature": (
        "LOC",
        "nature",
        """
SELECT DISTINCT ?item ?vroLabel ?etLabel ?enLabel WHERE {
  VALUES ?county { wd:Q188076 wd:Q191813 wd:Q192362 wd:Q192061 wd:Q192370 }
  { ?item wdt:P131 ?county . } UNION { ?muni wdt:P131 ?county . ?item wdt:P131 ?muni . }
  VALUES ?type { wd:Q23397 wd:Q131681 wd:Q4022 wd:Q47521 wd:Q54050 wd:Q2066754 wd:Q13358519 }
  ?item wdt:P31 ?type .
  OPTIONAL { ?item rdfs:label ?vroLabel . FILTER(LANG(?vroLabel) = "vro") }
  OPTIONAL { ?item rdfs:label ?etLabel . FILTER(LANG(?etLabel) = "et") }
  OPTIONAL { ?item rdfs:label ?enLabel . FILTER(LANG(?enLabel) = "en") }
  FILTER(BOUND(?vroLabel) || BOUND(?etLabel))
}
LIMIT 2500
""",
    ),
    "se_orgs": (
        "ORG",
        "organization",
        """
SELECT DISTINCT ?item ?vroLabel ?etLabel ?enLabel WHERE {
  VALUES ?county { wd:Q188076 wd:Q191813 wd:Q192362 wd:Q192061 wd:Q192370 }
  { ?item wdt:P131 ?county . } UNION { ?muni wdt:P131 ?county . ?item wdt:P131 ?muni . }
  VALUES ?type {
    wd:Q3914 wd:Q2648750 wd:Q3918 wd:Q33506 wd:Q24354 wd:Q7075
    wd:Q43229 wd:Q163740 wd:Q4830453 wd:Q783794 wd:Q11032 wd:Q41298
  }
  ?item wdt:P31 ?type .
  OPTIONAL { ?item rdfs:label ?vroLabel . FILTER(LANG(?vroLabel) = "vro") }
  OPTIONAL { ?item rdfs:label ?etLabel . FILTER(LANG(?etLabel) = "et") }
  OPTIONAL { ?item rdfs:label ?enLabel . FILTER(LANG(?enLabel) = "en") }
  FILTER(BOUND(?vroLabel) || BOUND(?etLabel))
}
LIMIT 1500
""",
    ),
    "ee_municipalities": (
        "ORG",
        "municipality",
        """
SELECT DISTINCT ?item ?vroLabel ?etLabel ?enLabel WHERE {
  VALUES ?type { wd:Q612229 wd:Q26742250 }
  ?item wdt:P31 ?type .
  OPTIONAL { ?item rdfs:label ?vroLabel . FILTER(LANG(?vroLabel) = "vro") }
  OPTIONAL { ?item rdfs:label ?etLabel . FILTER(LANG(?etLabel) = "et") }
  OPTIONAL { ?item rdfs:label ?enLabel . FILTER(LANG(?enLabel) = "en") }
  FILTER(BOUND(?vroLabel) || BOUND(?etLabel))
}
LIMIT 300
""",
    ),
}


def _normalize(word: str) -> str:
    norm = unicodedata.normalize("NFC", word).casefold()
    norm = norm.translate(_GLOTTAL_STRIP)
    return norm.replace("y", "õ")


def _clean_title(title: str | None) -> str:
    if not title:
        return ""
    s = unicodedata.normalize("NFC", title).strip()
    if not s or ":" in s:
        return ""
    s = _PAREN_RE.sub("", s).strip()
    if len(s) < 2:
        return ""
    if any(ch.isdigit() for ch in s):
        return ""
    if not s[0].isupper():
        return ""
    return s


_COMMON_ENGLISH_WORDS: frozenset[str] = frozenset({
    "may", "march", "april", "june", "july", "august", "spring", "summer", "winter",
    "autumn", "fall", "north", "south", "east", "west", "lake", "river", "hill",
    "island", "forest", "wood", "woods", "stone", "rock", "bear", "wolf", "fox",
    "cat", "dog", "fish", "bird", "star", "moon", "sun", "fire", "water", "wind",
    "rain", "snow", "ice", "gold", "silver", "iron", "king", "queen", "prince",
    "rose", "lily", "oak", "birch", "pine", "apple", "berry", "leaf", "root",
    "bridge", "field", "valley", "sea", "bay", "church", "school", "house", "town",
    "city", "village", "land", "country", "state", "union", "bank", "park", "garden",
    "street", "road", "time", "year", "day", "night", "world", "life", "love",
    "peace", "war", "art", "music", "book", "song", "man", "woman", "child",
    "new", "old", "big", "small", "great", "little", "white", "black", "red",
    "green", "blue", "yellow", "brown", "gray", "grey", "long", "short", "high",
    "low", "good", "bad", "free", "open", "true", "real", "best", "first", "last",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "air", "arm", "ash", "bar", "bat", "bee", "bell", "box", "boy", "bus", "cap",
    "car", "cow", "cup", "ear", "egg", "end", "eye", "fan", "far", "fat", "fly",
    "fun", "gas", "hat", "hen", "hot", "hut", "jar", "jaw", "jet", "job", "joy",
    "key", "kid", "lab", "lap", "law", "leg", "lid", "lip", "log", "lot", "map",
    "mat", "mix", "mob", "mud", "mug", "net", "nut", "oil", "owl", "pad", "pan",
    "paw", "pea", "pen", "pet", "pie", "pig", "pin", "pit", "pod", "pot", "pub",
    "rag", "ram", "rat", "raw", "ray", "rib", "rim", "rod", "row", "rug", "run",
    "rye", "saw", "set", "sin", "sir", "sit", "ski", "sky", "son", "sow",
    "spy", "sum", "tag", "tan", "tap", "tar", "tax", "tea", "tie", "tin", "tip",
    "toe", "ton", "top", "toy", "try", "tub", "van", "vat", "vet", "vow", "wax",
    "way", "web", "wig", "win", "wit", "yak", "yam", "yes", "yet", "zip", "zoo",
})


def _is_noisy_single_word(text: str, label: str) -> bool:
    """Reject single-word entries that are common words or too short."""
    words = text.split()
    if len(words) != 1:
        return False
    norm = _normalize(words[0])
    if len(norm) < 3:
        return True
    if norm in COMMON_WORD_NAMES or norm in _COMMON_ENGLISH_WORDS:
        return True
    # Single-word PER entries from Wikipedia are often ambiguous unless curated
    # (e.g., first-name-only monarchs or nicknames); keep only multi-word PER
    return label == "PER"


def _sparql(query: str, name: str) -> list[dict[str, str]]:
    """Run one query and return its rows; the item comes back as a bare Q-number."""
    request = urllib.request.Request(
        "https://query.wikidata.org/sparql",
        data=urllib.parse.urlencode({"query": query, "format": "json"}).encode("utf-8"),
        headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=90) as resp:
                bindings = json.loads(resp.read().decode("utf-8"))["results"]["bindings"]
            rows = [{key: cell["value"] for key, cell in row.items()} for row in bindings]
            for row in rows:
                row["item"] = row["item"].rsplit("/", 1)[-1]
            print(f"  -> {len(rows)} rows for '{name}'", file=sys.stderr)
            return rows
        except Exception as exc:  # noqa: BLE001 - retry any fetch failure
            print(f"  Attempt {attempt + 1} failed for {name}: {exc}", file=sys.stderr)
            time.sleep(2 * (attempt + 1))
    raise SystemExit(f"Could not fetch '{name}' from Wikidata.")


def fetch_wikidata(cache_path: Path) -> None:
    """Fetch every source from Wikidata and save the answers."""
    found: dict[str, dict[str, list[str]]] = {}
    for key, query in VROWIKI_QUERIES.items():
        for row in _sparql(query, f"vrowiki {key}"):
            found.setdefault(row["item"], {}).setdefault(key, []).append(row["value"].rsplit("/entity/", 1)[-1])
        time.sleep(1.0)
    results: dict[str, list[dict[str, Any]]] = {
        "vrowiki": [
            {
                "qid": qid,
                "vro_title": values["vro"][0],
                "et_title": values.get("et", [""])[0],
                "en_title": values.get("en", [""])[0],
                "p31_ids": sorted(values.get("types", []), key=lambda q: int(q[1:])),
            }
            for qid, values in found.items()
        ]
    }
    for key, (label, category, query) in WIKIDATA_QUERIES.items():
        time.sleep(1.0)
        results[key] = [
            {
                "qid": row["item"],
                "vro": row.get("vroLabel", ""),
                "et": row.get("etLabel", ""),
                "en": row.get("enLabel", ""),
                "label": label,
                "category": category,
            }
            for row in _sparql(query, key)
        ]
    for rows in results.values():
        rows.sort(key=lambda row: (int(row["qid"][1:]), json.dumps(row, ensure_ascii=False)))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Wikidata cache to {cache_path}", file=sys.stderr)


def extract_vrowiki(raw: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], set[str], set[str]]:
    """Extract LOC/ORG/PER entries and given names and surnames of people (Q5)."""
    entries: list[dict[str, Any]] = []
    q5_given: set[str] = set()
    q5_surnames: set[str] = set()

    for item in raw:
        p31_ids = item.get("p31_ids") or []
        if not p31_ids:
            continue

        label: str | None = None
        category: str = ""

        if "Q5" in p31_ids:
            label = "PER"
            category = "person"
        else:
            # Check ORG before LOC for municipalities (vald) & schools/museums
            for pid in p31_ids:
                if pid in P31_ORG_MAP:
                    label = "ORG"
                    category = P31_ORG_MAP[pid]
                    break
            if label is None:
                for pid in p31_ids:
                    if pid in P31_LOC_MAP:
                        label = "LOC"
                        category = P31_LOC_MAP[pid]
                        break

        if label is None:
            continue

        vro = _clean_title(item.get("vro_title"))
        et = _clean_title(item.get("et_title"))
        en = _clean_title(item.get("en_title"))
        if not vro and not et and not en:
            continue

        canonical = vro or et or en
        aliases: list[str] = []
        seen_norms = {_normalize(canonical)}
        for cand in (et, en):
            if cand and _normalize(cand) not in seen_norms:
                aliases.append(cand)
                seen_norms.add(_normalize(cand))

        # For Q5 humans, extract given names and surnames from et_title (Given Surname)
        # and vro_title (often Surname Given in Võro Wikipedia!)
        if label == "PER":
            if et:
                et_parts = [p for p in et.split() if len(p) >= 2 and p[0].isupper() and p.replace("-", "").isalpha()]
                if len(et_parts) == 2:
                    g, s = _normalize(et_parts[0]), _normalize(et_parts[1])
                    if len(g) >= 3 and g not in COMMON_WORD_NAMES:
                        q5_given.add(g)
                    if len(s) >= 3:
                        q5_surnames.add(s)
            if vro:
                vro_parts = [p for p in vro.split() if len(p) >= 2 and p[0].isupper() and p.replace("-", "").isalpha()]
                if len(vro_parts) == 2 and et:
                    # If vro_title is reversed relative to et_title, record Võro surname/given form
                    et_parts = et.split()
                    # Check if vro_parts[1] matches et_parts[0] (surname_first order)
                    if len(et_parts) == 2 and _normalize(vro_parts[1])[:3] == _normalize(et_parts[0])[:3]:
                        q5_surnames.add(_normalize(vro_parts[0]))
                        g_vro = _normalize(vro_parts[1])
                        if len(g_vro) >= 3 and g_vro not in COMMON_WORD_NAMES:
                            q5_given.add(g_vro)

        if _is_noisy_single_word(canonical, label):
            # If canonical is noisy single-word, check if alias is multi-word
            valid_aliases = [a for a in aliases if not _is_noisy_single_word(a, label)]
            if not valid_aliases:
                continue
            canonical = valid_aliases[0]
            aliases = valid_aliases[1:]
        else:
            aliases = [a for a in aliases if not _is_noisy_single_word(a, label)]

        entries.append({
            "canonical": canonical,
            "label": label,
            "aliases": aliases,
            "lang": "vro" if vro else "shared",
            "category": category,
            "source": "wikidata:vrowiki",
            "qid": item.get("qid", ""),
        })

    return entries, q5_given, q5_surnames


def extract_wikidata(raw: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Convert the answers to ``WIKIDATA_QUERIES`` into gazetteer records."""
    entries: list[dict[str, Any]] = []
    for key, rows in raw.items():
        for row in rows:
            label = row["label"]
            category = row["category"]
            vro = _clean_title(row.get("vro"))
            et = _clean_title(row.get("et"))
            en = _clean_title(row.get("en"))
            if not vro and not et:
                continue
            canonical = vro or et
            aliases: list[str] = []
            seen_norms = {_normalize(canonical)}
            for cand in (et, en):
                if cand and _normalize(cand) not in seen_norms:
                    aliases.append(cand)
                    seen_norms.add(_normalize(cand))

            if _is_noisy_single_word(canonical, label):
                valid_aliases = [a for a in aliases if not _is_noisy_single_word(a, label)]
                if not valid_aliases:
                    continue
                canonical = valid_aliases[0]
                aliases = valid_aliases[1:]
            else:
                aliases = [a for a in aliases if not _is_noisy_single_word(a, label)]

            entries.append({
                "canonical": canonical,
                "label": label,
                "aliases": aliases,
                "lang": "vro" if vro else "shared",
                "category": category,
                "source": f"wikidata:{key}",
                "qid": row.get("qid", ""),
            })
    return entries


def deduplicate_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate by QID and normalized (canonical, label), merging aliases cleanly."""
    by_qid: dict[tuple[str, str], dict[str, Any]] = {}
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []

    for entry in entries:
        label = entry["label"]
        qid = entry.get("qid", "")
        norm_can = _normalize(entry["canonical"])

        existing = None
        if qid and (qid, label) in by_qid:
            existing = by_qid[(qid, label)]
        elif (norm_can, label) in by_key:
            existing = by_key[(norm_can, label)]

        if existing is not None:
            known = {_normalize(existing["canonical"]), *(_normalize(a) for a in existing["aliases"])}
            for cand in (entry["canonical"], *entry["aliases"]):
                nc = _normalize(cand)
                if nc not in known and not _is_noisy_single_word(cand, label):
                    existing["aliases"].append(cand)
                    known.add(nc)
            # Prefer Võro canonical if existing is not Võro and new one is
            if existing["lang"] != "vro" and entry["lang"] == "vro":
                old_can = existing["canonical"]
                existing["canonical"] = entry["canonical"]
                existing["lang"] = "vro"
                if _normalize(old_can) != _normalize(entry["canonical"]) and old_can not in existing["aliases"]:
                    existing["aliases"].append(old_can)
                existing["aliases"] = [a for a in existing["aliases"] if _normalize(a) != _normalize(existing["canonical"])]
            continue

        rec = {
            "canonical": entry["canonical"],
            "label": label,
            "aliases": list(dict.fromkeys(entry["aliases"])),
            "lang": entry["lang"],
            "category": entry["category"],
            "source": entry["source"],
        }
        ordered.append(rec)
        if qid:
            by_qid[(qid, label)] = rec
        by_key[(norm_can, label)] = rec

    # Sort deterministically by label, canonical
    ordered.sort(key=lambda r: (r["label"], r["canonical"].casefold()))
    return ordered


def build_all(cache_path: Path) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    all_entries, q5_given, q5_surnames = extract_vrowiki(raw.pop("vrowiki"))
    print(f"Võro Wikipedia items: {len(all_entries)} entries, {len(q5_given)} given names, {len(q5_surnames)} surnames")
    all_entries += extract_wikidata(raw)

    deduped = deduplicate_entries(all_entries)

    # Write gazetteer.jsonl.gz (compact JSONL, omit empty aliases/category)
    with gzip.open(GAZETTEER_OUT, "wt", encoding="utf-8", compresslevel=9) as gz:
        for rec in deduped:
            out: dict[str, Any] = {
                "canonical": rec["canonical"],
                "label": rec["label"],
            }
            if rec["aliases"]:
                out["aliases"] = rec["aliases"]
            if rec["lang"] != "shared":
                out["lang"] = rec["lang"]
            if rec["category"]:
                out["category"] = rec["category"]
            if rec["source"]:
                out["source"] = rec["source"]
            gz.write(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")

    # Build names.json.gz
    # Exclude major city/county/country names from surnames to avoid LOC/PER collisions
    major_places = {
        "võro", "võru", "tarto", "tartu", "põlva", "valga", "viljandi", "tallinn",
        "talliin", "pärnu", "pärno", "narva", "otepää", "elva", "rõuge", "rõngu",
        "räpina", "kanepi", "antsla", "tõrva", "setomaa", "võromaa", "võrumaa",
        "mulgimaa", "tartomaa", "tartumaa", "eesti", "läti", "soome", "venemaa",
        "petseri", "pihkva", "riia", "moskva", "värska", "verska",
    }
    curated_given_norm = {_normalize(n) for n in CURATED_GIVEN_NAMES}
    curated_surnames_norm = {_normalize(n) for n in CURATED_SURNAMES}
    # Prevent surname-first Estonian titles (e.g. "Kauksi Ülle", "Hilana Taarka") from
    # polluting q5_given with curated surnames or q5_surnames with curated given names.
    clean_q5_given = q5_given - (curated_surnames_norm - curated_given_norm)
    clean_q5_surnames = q5_surnames - (curated_given_norm - curated_surnames_norm)

    given_names = sorted(curated_given_norm | clean_q5_given)
    surnames = sorted((curated_surnames_norm | clean_q5_surnames) - major_places)
    common_word_names = sorted({_normalize(n) for n in COMMON_WORD_NAMES})

    names_payload = {
        "given_names": given_names,
        "surnames": surnames,
        "common_word_names": common_word_names,
    }
    with gzip.open(NAMES_OUT, "wt", encoding="utf-8", compresslevel=9) as gz:
        gz.write(json.dumps(names_payload, ensure_ascii=False, separators=(",", ":")))

    # Print summary statistics
    by_label = Counter(r["label"] for r in deduped)
    by_source = Counter(r["source"] for r in deduped)
    print(f"\nWrote {GAZETTEER_OUT} ({GAZETTEER_OUT.stat().st_size:,} bytes): {len(deduped)} entries")
    print(f"  By label:  {dict(by_label)}")
    print(f"  By source: {dict(by_source)}")
    print(f"Wrote {NAMES_OUT} ({NAMES_OUT.stat().st_size:,} bytes):")
    print(f"  given_names={len(given_names)}, surnames={len(surnames)}, common_word_names={len(common_word_names)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build South Estonian NER gazetteer and name database.")
    parser.add_argument("--wikidata-cache", type=Path, required=True, help="JSON file with the saved Wikidata answers")
    parser.add_argument("--fetch", action="store_true", help="fetch from Wikidata into --wikidata-cache first")
    args = parser.parse_args()
    if args.fetch:
        fetch_wikidata(args.wikidata_cache)
    build_all(args.wikidata_cache)


if __name__ == "__main__":
    main()
