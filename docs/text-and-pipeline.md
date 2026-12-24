# Text and pipeline

```sh
pip install south-estonian-nltk
```

## Tokenising

```python
from south_estonian_nltk import paragraphs, sent_tokenize, span_tokenize, word_tokenize

text = "Olõ-i, Claude’ile! Täʼ kõnõlõ kiilt.\n\nKala ujoss."
word_tokenize(text)
sent_tokenize(text)
for tok in span_tokenize(text):
    print(tok.text, tok.kind, tok.start, tok.end)
for span in paragraphs(text):
    print(span.extract(text))
```

Offsets are character positions in the original string. Final `q`, apostrophes, combining marks and forms such as `olõ-i` stay inside their token.

## Tagging and entities

```python
from south_estonian_nltk import extract_named_entities, pos_tag

pos_tag("Mari käve Võroh.")          # [(word, upos), ...]
pos_tag(["Mari", "käve", "Võroh"])   # one tokenised sentence
extract_named_entities("Võro Instituut om Võro liinah.")
```

For character offsets and confidence use `POSTagger.default().tag_spans(text)`.

## Documents

```python
from south_estonian_nltk import Document, Pipeline

doc = Document.from_text("Ma ei taha minna Võrolõ.")
doc.tag_layer("pos", "ner", "verb_chains")   # changes doc and returns it
doc["words"].text
doc["verb_chains"][0].lemmas                 # ('ei', 'taha', 'minna')
print(doc.to_conllu())

pipe = Pipeline("vro", pos=True, ner=True, sentiment=True)
pipe("Ilm om väega illos!").sentiment.label
```

Layers: `words`, `tokens`, `sentences`, `paragraphs`, `pos`, `ner`, `rule_entities`, `clauses`, `verb_chains`, `phrases`, `sentiment` (as `doc.sentiment`) and `morph_analysis` (needs [GiellaLT](morphology.md)).

## Extraction and redaction

```python
from south_estonian_nltk import (
    extract_addresses, extract_contacts, extract_dates_and_times, extract_numbers, redact,
)

text = "Jaan Kask ost' 3. märdsil Riia 23 man 2 kilo leibä 5 eurot. Telefon +372 5123 4567."
extract_numbers(text)            # amounts, ordinals and number words, with their values
extract_dates_and_times(text)
extract_addresses(text)          # include_places=True adds towns, villages and parishes
extract_contacts(text)           # e-mails, phone numbers, IBANs, Estonian ID codes
redact(text)                     # names, places, addresses and contacts
redact(text, labels=["PHONE"])
```

`extract_numbers` is for reading values out of text. It skips digits that belong to phone numbers, ID codes or dates. Redaction is rule based and can miss things. An address without a street word, such as `Riia 23`, is found only before punctuation or before the word `man` or `manu` ("at").

## Verb chains

`extract_verb_chains` looks inside each clause for a negation word or auxiliary (`ei`, `es`, `om`, `saa`, `pia`, `naka`…) and joins it with the verb forms that follow, skipping adverbs in between. It works from word lists and endings, or from GiellaLT readings when you give them, and does not parse the sentence. Without GiellaLT it can take a noun such as `vihma` for a verb.

## Sentiment, keywords and measures

```python
from south_estonian_nltk import analyze_sentiment, extract_keywords, lexical_diversity, readability

text = "Võro kiil om väega illos. Mi kõnõlõmi taad egä päiv."
analyze_sentiment(text).compound
extract_keywords(text, method="rake", top_n=3)
readability(text)
lexical_diversity(text)
```

Sentiment counts words from a small word list. The score grows with the length of the text, so compare only texts of similar length.

`readability` gives the LIX score: average sentence length plus the percentage of words longer than six letters. LIX was made for Swedish, so use it to compare South Estonian texts with each other and not as an absolute level.

## Counting

```python
from south_estonian_nltk import FreqDist, bigrams, concordance, ngrams, word_tokenize

words = word_tokenize("Kala ujoss. Kala om hää.", include_punctuation=False)
fd = FreqDist(w.casefold() for w in words)
fd.most_common(3)
fd.max()
fd.tabulate(3)      # fd.plot() needs matplotlib
list(bigrams(words))
list(ngrams(words, 3))
list(bigrams(words, pad_left=True, left_pad_symbol="<s>"))   # padding as in NLTK
for hit in concordance(["Võro kiil om illos."], "kiil"):
    print(hit.left, hit.match, hit.right)
```

## Spelling variants and CoNLL-U

```python
from south_estonian_nltk import format_conllu, normalize_orthography, parse_conllu

normalize_orthography("Täʼ om siin'!", glottal="q")   # 'Täq om siinq!'
rows = parse_conllu("1\tkala\tkala\tNOUN\t_\t_\t0\troot\t_\t_\n\n")
print(format_conllu(rows))
```
