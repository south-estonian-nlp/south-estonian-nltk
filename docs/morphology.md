# Morphology and spelling

Analysis, generation, hyphenation and spellchecking use GiellaLT finite-state models for `vro`, `seto` and `mulgi`. The models are experimental: some common forms are missing.

## Setup

```sh
pip install "south-estonian-nltk[hub]"
```

`Giella.from_hub()` and `Speller.from_hub()` download the models, or point `SE_GIELLA_ROOT` at a local folder. The searches run in C where a wheel has them (Linux, macOS and Windows) and in Python elsewhere, with the same answers. Nothing else needs to be installed, except for `disambiguate` (`hfst-tokenise` and `vislcg3`) and the full grammar checker (`divvun-checker`).

## Analysis and generation

```python
from south_estonian_nltk import Giella

giella = Giella.from_env()          # or Giella.from_hub(), or Giella("/path/to/models")
for reading in giella.analyze("kiilu", "vro"):
    print(reading.lemma, reading.pos, reading.tags)

giella.analyze_many(["kiilu", "kala"], "vro")   # many words at once
giella.lemmatize("kiilu", "vro", pos="N")
giella.generate("kiil", "N+Sg+Gen", "vro")
giella.syllabify("mõistma", "vro")
```

An unknown word gives `()` from `analyze`, and `lemmatize` returns it unchanged. Lemmas can carry dictionary marks such as `ĺ`.

## Spelling

```python
from south_estonian_nltk import Speller

speller = Speller.from_hub()
speller.is_correct("kiil", "vro")
speller.check("majah", "vro").suggestions
```

## Grammar check

```python
from south_estonian_nltk import Giella, check_grammar

giella = Giella.from_hub()
for finding in check_grammar("Sa om kodon.", "vro", giella=giella):
    print(finding.text, finding.suggestions)  # om ('olõt',)
```

When `divvun-checker` is installed (Linux package `divvun-gramcheck`), Võro, Seto and Mulgi run the native GiellaLT `.zcheck` grammar checkers (27 rules for Võro and Seto, 26 for Mulgi; pass `include_spelling=True` to include spelling alerts). Without `divvun-checker`, it falls back to a single FST copula-agreement rule ("to be" after "I" and "you").

## Estonian words

```python
from south_estonian_nltk import find_estonian_words

for word in find_estonian_words("Ta on tulnud.", "vro"):
    print(word.text, word.evidence)  # tulnud ('ending',)
```

On its own it checks Estonian-looking endings. Pass `giella=` or `wordbag=` to drop words the variety does have, and `classifier=LanguageClassifier.from_hub()` to add the language model as evidence. It misses words that look the same in both languages, and can flag recent loans.
