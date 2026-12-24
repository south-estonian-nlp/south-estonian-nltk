<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/south-estonian-nlp/south-estonian-nltk/main/assets/banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/south-estonian-nlp/south-estonian-nltk/main/assets/banner-light.svg" />
  <img src="https://raw.githubusercontent.com/south-estonian-nlp/south-estonian-nltk/main/assets/banner-dark.svg" alt="South Estonian NLTK — title above a woven South Estonian kirivöö belt" width="100%" />
</picture>

A Python NLP toolkit for Võro, Seto, Mulgi, Tartu, Leivu, Lutsi, Kraasna<br />and Old South Estonian. Works offline, with no dependencies.

<p>
  <a href="https://github.com/south-estonian-nlp/south-estonian-nltk/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/south-estonian-nlp/south-estonian-nltk/ci.yml?branch=main&style=flat-square&label=CI&labelColor=18181B" alt="CI" /></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-FAF8F4?style=flat-square&labelColor=18181B" alt="Python 3.11+" /></a>
  <a href="https://github.com/south-estonian-nlp/south-estonian-nltk/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-D91C2B?style=flat-square&labelColor=18181B" alt="MIT License" /></a>
  <a href="https://github.com/south-estonian-nlp/south-estonian-nltk/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/version-0.1.0-FAF8F4?style=flat-square&labelColor=18181B" alt="Version 0.1.0" /></a>
  <a href="https://github.com/south-estonian-nlp/south-estonian-nltk/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/dependencies-none-24345F?style=flat-square&labelColor=18181B" alt="No dependencies" /></a>
</p>

</div>

Tokenising, tagging, named entities, extraction, sentiment and corpus readers for South Estonian, used like NLTK and EstNLTK. The base install needs only Python.

This is an independent project, not affiliated with NLTK or EstNLTK.

## Install

Requires Python 3.11+.

```sh
pip install "south-estonian-nltk[hub]"
```

`[hub]` adds Hugging Face downloads. Leave it out if you only need the text tools.

## Example

```python
import south_estonian_nltk as se

se.word_tokenize("Mi kõnõlõ kiilt.")
# ['Mi', 'kõnõlõ', 'kiilt', '.']

se.pos_tag("Mari ja Jüri lätsiq Tarto.")
# [('Mari', 'PROPN'), ('ja', 'CCONJ'), ('Jüri', 'PROPN'), ('lätsiq', 'VERB'), ('Tarto', 'PROPN'), ('.', 'PUNCT')]

doc = se.Document.from_text("Võro Instituut om Võro liinah.")
doc.tag_layer("ner", "pos")
doc["ner"].text
# ['Võro Instituut', 'Võro']

se.redact("Jaan Kask, Riia 23, +372 5123 4567, jaan@example.ee")
# '[PER], [ADDRESS], [PHONE], [EMAIL]'
```

## What's included

| Area | Functions |
| :--- | :--- |
| Text | `word_tokenize`, `sent_tokenize`, `span_tokenize`, `paragraphs`, `normalize_orthography`, `normalize_dialect_transcription` |
| Counting | `FreqDist`, `ngrams`, `bigrams`, `concordance`, `extract_collocations`, `extract_keywords` |
| Tagging | `pos_tag`, `extract_named_entities`, `segment_clauses`, `extract_phrases`, `extract_verb_chains` |
| Extraction | `extract_dates_and_times`, `extract_numbers`, `extract_addresses`, `extract_contacts`, `redact` |
| Analysis | `analyze_sentiment`, `readability`, `lexical_diversity`, `split_compound`, `dialect_similarity`, `fuzzy_match` |
| Documents | `Document`, `Pipeline`, `read_conllu`, `format_conllu` |
| Models | `Giella`, `Speller`, `check_grammar`, `find_estonian_words`, `syllabify`, `hyphenate`, `LanguageClassifier`, `SmugriTranslator` |
| Data | `south_estonian_nltk.corpus`: corpora, word lists, dictionary, parallel texts, WordNet, treebanks |

The tagger, entity, clause and sentiment tools are small rule-based or statistical tools. Check their output before you rely on it. Addresses without a street word, such as `Riia 23`, are found only when punctuation or `man` marks where they end. The part-of-speech tagger agrees with the machine-made silver treebanks on about 92% of Võro, 90% of Seto and 86–90% of Mulgi tokens.

## What each variety has

| Code | GiellaLT models | Text corpora | Word list | Parallel to Estonian | Dictionary | WordNet |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `vro` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `seto` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `mulgi` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `tartu` | | | ✓ | | ✓ | ✓ |
| `leivu` | | | | | ✓ | ✓ |
| `lutsi` | | | | | ✓ | ✓ |
| `kraasna` | | | | | | ✓ |
| `old_south_estonian` | | | | | | |

The text tools accept all eight codes and the common aliases (`võro`, `setu`, `mulk`).

## Coming from NLTK or EstNLTK

| You know | Here |
| :--- | :--- |
| `nltk.word_tokenize`, `sent_tokenize`, `pos_tag`, `FreqDist` | the same names; tags are Universal Dependencies UPOS |
| `nltk.corpus.stopwords.words(...)`, `wordnet.synsets(...)` | `south_estonian_nltk.corpus`, with a variety code; WordNet definitions are methods: `synset.definition("en")` |
| `Text(s).tag_layer(...)`, `text["words"].text` | `Document.from_text(s).tag_layer(...)`, `doc["words"].text` |
| lemmas and morphology | `Giella`, or `tag_layer("morph_analysis")`, with GiellaLT models |

To add South Estonian layers to real EstNLTK `Text` objects, see [adapters](https://github.com/south-estonian-nlp/south-estonian-nltk/blob/main/docs/adapters-and-cli.md#estnltk).

## Command line

```sh
se-nlp pos "Mari ja Jüri lätsiq Tarto."
se-nlp redact "Kirota jaan@example.ee"
se-nlp pipeline --ner --pos --format conllu "Mi kõnõlõ kiilt."
```

`se-nlp --help` lists all commands.

## Documentation

- [Text and pipeline](https://github.com/south-estonian-nlp/south-estonian-nltk/blob/main/docs/text-and-pipeline.md)
- [Morphology and spelling](https://github.com/south-estonian-nlp/south-estonian-nltk/blob/main/docs/morphology.md)
- [Corpora, dictionary and WordNet](https://github.com/south-estonian-nlp/south-estonian-nltk/blob/main/docs/corpora-and-wordnet.md)
- [Downloads](https://github.com/south-estonian-nlp/south-estonian-nltk/blob/main/docs/huggingface-hub.md)
- [Adapters and CLI](https://github.com/south-estonian-nlp/south-estonian-nltk/blob/main/docs/adapters-and-cli.md)
- [Tutorials](https://github.com/south-estonian-nlp/south-estonian-nltk/blob/main/tutorials/README.md)

## Licence

The code is MIT ([LICENSE](https://github.com/south-estonian-nlp/south-estonian-nltk/blob/main/LICENSE)). The bundled tagger model and name lists are CC BY-SA 4.0; their sources are in [NOTICE](https://github.com/south-estonian-nlp/south-estonian-nltk/blob/main/src/south_estonian_nltk/data/NOTICE). **The downloaded corpora and annotations are for noncommercial use**, because they include CC BY-NC-SA 4.0 material. Each download includes a `NOTICE` with credits and licences.

## Citation

Pala, L.-M. (2026). *[South Estonian NLTK](https://github.com/south-estonian-nlp/south-estonian-nltk)* (Version 0.1.0) [Computer software]. GitHub.

```bibtex
@software{pala2026southestonian_nltk,
  author  = {Pala, Leo-Martin},
  title   = {South Estonian NLTK},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/south-estonian-nlp/south-estonian-nltk}
}
```

Please also cite the corpora, dictionaries and models you use through it. Each one keeps its own licence and credit.
