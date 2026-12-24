# Adapters and command line

## Language identification

```sh
pip install "south-estonian-nltk[lid]"
```

```python
from south_estonian_nltk import LanguageClassifier

classifier = LanguageClassifier.from_hub()
classifier.classify("Võro kiil om väega illos.", top_k=3)
for part in classifier.spans("Mina kõnõlõ võro kiilt. I do not know."):
    print(part.lang, part.span)
```

Short Võro and Seto sentences are hard to tell apart; look at the confidence.

## EstNLTK

```sh
pip install "south-estonian-nltk[estnltk]"
```

```python
from estnltk import Text
from south_estonian_nltk.estnltk import tag_estnltk_text

text = Text("Võro Instituut om Võro liinah.")
tag_estnltk_text(text, lang="vro")
print(text["se_pos"])     # attributes: upostag, confidence
print(text["se_ner"])
```

It adds the layers `south_estonian` (tokens and morphology), `se_pos`, `se_ner`, `se_clauses`, `se_verb_chains`, `se_phrases`, `se_dates` and `se_addresses`. Single taggers such as `SouthEstonianPOSTagger` are in the same module.

## Stanza and other parsers

```sh
pip install "south-estonian-nltk[ud]"
```

Stanza models are Estonian ones unless you train your own, so expect errors on South Estonian.

```python
from south_estonian_nltk import Pipeline
from south_estonian_nltk.adapters import ConlluCommand, StanzaBackend

stanza = StanzaBackend.from_directory("/path/to/stanza_resources", model_lang="et")
Pipeline("vro", annotation=stanza)("Mi kõnõlõ kiilt.")

udpipe = ConlluCommand(["udpipe", "--tokenize", "--tag", "--parse", "model.udpipe"])
```

## Translation

```sh
pip install "south-estonian-nltk[mt]"
```

`[neural]` includes this too. Translation runs [TartuNLP's SMUGRI model](https://huggingface.co/tartuNLP/m2m100_418M_smugri) (MIT) on your own machine. It translates Võro to and from et, en, fi, ru, hu, lv and no, and Seto into those.

```python
from south_estonian_nltk import SmugriTranslator

translator = SmugriTranslator.from_hub()   # about 2 GB the first time
translator.translate("Ma lää täämbä kuuli.", source="vro", target="et")
```

## Command line

```sh
se-nlp tokenize "Mi kõnõlõ kiilt."
se-nlp sents "Mi kõnõlõ kiilt. Tä om siin!"
se-nlp pos "Mi kõnõlõ kiilt."
se-nlp ner "Võro Instituut om Võro liinah."
se-nlp redact "Kirota jaan@example.ee"
se-nlp sentiment "Võro kiil om väega hää!"
se-nlp keywords "Võro kiil ja Võromaa kultuur."
se-nlp metrics "Mi kõnõlõ võro kiilt."
se-nlp pipeline --all --format conllu "Mi kõnõlõ kiilt."
```

These need models or downloads:

```sh
se-nlp lemmatize --lang vro kiilu
se-nlp analyze --lang seto kala
se-nlp generate --lang mulgi kala N+Sg+Nom
se-nlp syllabify --lang vro mõistma
se-nlp classify "Võro kiil om illos."
se-nlp wordnet --lang vro kala
se-nlp lookup --lang vro kiil
se-nlp download core
```
