# Corpora, dictionary and WordNet

```sh
pip install "south-estonian-nltk[hub]"
```

```python
from south_estonian_nltk.corpus import corpora, dictionary, parallel, stopwords, words, wordnet as wn
```

Each reader downloads what it needs on first use and keeps it in the cache. Which variety has what is listed in the [README](../README.md#what-each-variety-has).

## Text corpora

```python
for sent in corpora.sents("vro", limit=3):
    print(sent)

corpora.source_counts("vro")
corpora.sents("vro", source="fiu_vrowiki", limit=3)
corpora.sents("vro", genre="fiction", limit=3)

doc = next(corpora.documents("seto", year=(2020, 2025)))
corpora.doc_meta(doc.doc_id, "seto").year
corpora.source_info(doc.source_slug)     # licence and link
```

`documents` yields objects with `.text`; `sents` and `paragraphs` yield strings. Year is known for part of the documents. The published packs have no locality data for documents.

## Word lists and stopwords

```python
words.freq("kiil", "vro")
words.top("seto", 10)
stopwords.words("vro")
```

## Dictionary

```python
dictionary.lookup("kiil", lang="vro")
dictionary.exists("kiil", lang="vro")
dictionary.search_definitions("keel", lang="vro", limit=5)
```

## Parallel texts

```python
for pair in parallel.sents("vro", target_lang="et", origin="human", limit=3):
    print(pair.source_text, "->", pair.target_text)

parallel.engines()                 # who made each translation
parallel.concordance("kiilt", lang="vro", target_lang="et", limit=3)
```

Filter translations with `origin`, `engine`, `prefer` or `min_quality`. Machine translations are in the `parallel-mt` download and quality scores in `parallel-quality`.

## WordNet

```python
synset = wn.synsets("kala", lang="vro")[0]
synset.lemma_names()
synset.definition("en")
synset.hypernyms()
synset.translations("seto")
```

## Treebanks and annotations

Both are machine made and in a gated dataset: accept its terms on Hugging Face, then run `hf auth login`.

```python
from south_estonian_nltk.corpus import annotations, ud

ud.splits("vro")                                  # ('dev', 'test', 'train')
next(iter(ud.tagged_sents("vro", split="dev")))

annotations.tasks()
for record in annotations.iter("ner", "vro", limit=3):
    print(record.text, record.output)
```

## Your own database

Readers also accept a path, for example `TextCorpusReader("/path/to/south_estonian_public.db")`.
