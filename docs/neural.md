# Neural tools

```sh
pip install "south-estonian-nltk[neural]"
```

One extra covers all the neural tools, translation included. Models are downloaded the first time you use them. Tagging, word senses and spelling use [South Estonian EstRoBERTa](https://huggingface.co/south-estonian-nlp/south-estonian-estroberta) (Apache-2.0, about 260 MB), trained for Võro, Seto and Mulgi. The model page lists its accuracy.

## Tags, lemmas, names and syntax

```python
from south_estonian_nltk import Document, NeuralTagger, pos_tag

tagger = NeuralTagger.from_hub()                 # device="cuda" or "mps" for a GPU

pos_tag("Mari läts Tarto.", tagger=tagger)       # as in NLTK
tagger.lemmatize("Ma lää mõtsa.", lang="seto")   # [('Ma', 'mina'), ('lää', 'minemä'), ...]

doc = Document.from_text("Mari läts Tarto.", lang="vro")
tagger.tag(doc)                                  # as in EstNLTK: adds pos, ner and syntax
doc["ner"].text
for word in doc["syntax"]:
    print(word.text, word.lemma, word.upostag, word.feats, word.head, word.deprel, word.parent_span)
print(doc.to_conllu())
```

Give the right `lang`: lemmas depend on it. To choose layers use `doc.tag_layer("pos", "syntax", tagger=tagger)`. For many texts use `Pipeline("seto", pos=tagger, ner=tagger, annotation=tagger)`.

Without `tagger=`, `pos_tag` and the `pos` and `ner` layers keep using the small built-in tools.

## Word senses

`word_sense` works like `nltk.wsd.lesk`: it takes a sentence and a word, and returns a WordNet synset.

```python
from south_estonian_nltk import word_sense

synset = word_sense("Mi lätsi mõtsa siini kor'ama.", "mõtsa", "vro")
synset.definition("et")
```

It picked the right sense for about 77% of words in running text and 31% of rarer senses in dictionary examples. Giving `lemma=` raises that to about 78% and 41%.

## Spelling in context

```python
from south_estonian_nltk import correct_spelling

for fix in correct_spelling("Ma olli eelä liinah ja osti leibbä.", "vro"):
    print(fix.text, fix.span, fix.suggestions, fix.confidence)
```

Suggestions come from the [GiellaLT speller](morphology.md), downloaded the first time. About one flagged word in five is not a mistake, so let a person decide. `min_confidence=0.9` flags fewer words.

## Search by meaning

`Embedder` finds texts with a similar meaning, also across languages. It uses [South Estonian embeddings](https://huggingface.co/south-estonian-nlp/south-estonian-embeddings) (Apache-2.0, about 700 MB), made for Võro, Seto, Mulgi, Estonian and English.

```python
from south_estonian_nltk import Embedder

embedder = Embedder.from_hub()                   # device="cuda" or "mps" for a GPU
texts = ["Kuul om Võrol.", "Kass magas."]

embedder.search("Kus on kool?", texts)           # [(index, score), ...], best first
embedder.similarity("Ma lää mõtsa.", "Ma lähen metsa.")

vectors = embedder.encode(texts)                 # NumPy array, one row per text
embedder.search("Kus on kool?", vectors)         # quicker when you search the same texts again
```

Use `encode(..., query=True)` for questions. `Embedder.from_hub(size=512)` gives shorter vectors that are nearly as good. Texts are cut after 512 word pieces, so split long ones into paragraphs. Single words work much worse than sentences.
