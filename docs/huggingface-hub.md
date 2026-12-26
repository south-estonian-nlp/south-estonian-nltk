# Downloads

```sh
pip install "south-estonian-nltk[hub]"
```

```python
import south_estonian_nltk as se

se.list_resources()
se.download("core")      # corpora, word lists, dictionary, WordNet, parallel texts
se.download("lid")       # language identification model
```

`se-nlp download list` does the same from the command line.

| Resource | Holds | Repository under `south-estonian-nlp/` |
| :--- | :--- | :--- |
| `meta`, `corpora`, `words`, `dictionary`, `parallel` | core data | `south-estonian-corpora` |
| `parallel-mt`, `parallel-quality` | machine translations and scores | `south-estonian-corpora` |
| `wordnet` | LE-WordNet | `south-estonian-wordnet` |
| `ud`, `ud-silver`, `annotations` | silver annotations (gated) | `south-estonian-annotations-silver` |
| `giella` | morphology and spelling models | `south-estonian-giellalt` |
| `lid` | language identification | `south-estonian-langid` |
| `neural` | [neural tagger](neural.md) | `south-estonian-estroberta` |
| `embeddings` | [sentence embeddings](neural.md#search-by-meaning) | `south-estonian-embeddings` |
| `translation` | [Suur Vanker](adapters-and-cli.md#translation), translation model, noncommercial | `suur-vanker` |
| `translation-small` | [Väike Vanker](adapters-and-cli.md#translation), smaller translation model, noncommercial | `vaike-vanker` |

## Gated data

Accept the terms on the dataset page, then run `hf auth login`, set `HF_TOKEN`, or pass `token=`. The token is sent only when the server asks for it, and only to the host it was meant for.

## Where files go and how to override

Files are cached in `~/.cache/south_estonian` (change with `SE_DATA_DIR`), or in the Hugging Face cache when `[hub]` is installed. `SE_OFFLINE=1` stops all downloads. Other repositories: `SE_HF_DATA_REPO`, `SE_HF_ANNOTATIONS_REPO`, `SE_HF_GIELLA_REPO`, `SE_HF_LID_REPO`, `SE_HF_NEURAL_REPO`, `SE_HF_EMBEDDINGS_REPO`.
