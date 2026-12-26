#!/usr/bin/env python3
"""Train the bundled POS tagger and score it on the silver dev and test splits.

Training data: the CC BY-SA (3.0 and 4.0) sentences of the silver treebanks in the
``south-estonian-annotations-silver`` dataset. Noncommercial rows are skipped.
The bundled model also used ``--extra``: further CoNLL-U sentences, one
``<variety>.conllu`` file each.

The treebanks tag particles as adverbs, so the words in ``PARTICLES`` are
relabelled ``PART`` before training and scoring.
"""
from __future__ import annotations

import argparse
import random
import unicodedata
from collections import Counter
from pathlib import Path

from south_estonian_nltk.conllu import read_conllu
from south_estonian_nltk.corpus.ud import ud_silver
from south_estonian_nltk.pos_tagger import POSTagger

ROOT = Path(__file__).resolve().parents[1]
VARIETIES = ("vro", "seto", "mulgi", "tartu", "leivu", "lutsi", "kraasna")
LICENSES = {"CC-BY-SA-3.0", "CC-BY-SA-4.0"}
OUTPUT = ROOT / "training" / "pos_tagger.json.gz"  # readable, with feature names
PACKED = ROOT / "src" / "south_estonian_nltk" / "data" / "pos_tagger.bin"  # the same model, bundled
PARTICLES = frozenset({"ka", "kah", "kas", "õnnõ", "õnnõs", "ju", "vast", "esiki", "küll", "kül"})


def pairs(sentence) -> list[tuple[str, str]]:
    return [
        (r.form, "PART" if r.upos == "ADV" and r.form.casefold() in PARTICLES else r.upos)
        for r in sentence.rows
        if r.id.isdigit() and r.upos != "_"
    ]


def text_key(sentence: list[tuple[str, str]]) -> str:
    text = "".join(word for word, _ in sentence)
    return "".join(c for c in unicodedata.normalize("NFC", text).casefold() if c.isalnum())


def held_out() -> set[str]:
    """Every dev and test sentence, so none of them is trained on."""
    return {
        text_key(pairs(s))
        for lang in VARIETIES
        for split in ("dev", "test")
        if split in ud_silver.splits(lang)
        for s in ud_silver.parsed_sents(lang, split=split)
    }


def training_sentences(lang: str, extra: Path | None, skip: set[str]) -> list[list[tuple[str, str]]]:
    sentences = []
    if "train" in ud_silver.splits(lang):
        sentences += [pairs(s) for s in ud_silver.parsed_sents(lang, split="train")
                      if s.comment("license") in LICENSES]
    if extra and (extra / f"{lang}.conllu").is_file():
        sentences += [pairs(s) for s in read_conllu(extra / f"{lang}.conllu")]
    # The same sentence can be in both.
    return list({text_key(p): p for p in sentences if p and text_key(p) not in skip}.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extra", type=Path, help="folder with more <variety>.conllu files")
    parser.add_argument("--sentences", type=int, default=30000, help="at most this many per variety")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--min-weight", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    data = []
    skip = held_out()
    for lang in VARIETIES:
        rows = training_sentences(lang, args.extra, skip)
        rng.shuffle(rows)
        chosen = [(lang, p) for p in rows[: args.sentences]]
        print(f"{lang}: {len(chosen)} training sentences")
        data += chosen
    print(Counter(tag for _, p in data for _, tag in p).most_common())

    tagger = POSTagger.train(data, epochs=args.epochs, seed=args.seed, min_weight=args.min_weight)
    for lang in VARIETIES:
        for split in ("dev", "test"):
            if split in ud_silver.splits(lang):
                gold = [(lang, pairs(s)) for s in ud_silver.parsed_sents(lang, split=split)]
                print(f"{lang} {split}: {tagger.evaluate(gold)['token_accuracy']:.1%}")
    print(f"saved {tagger.save(args.output)} ({args.output.stat().st_size / 1e6:.1f} MB)")
    if args.output == OUTPUT:
        print(f"saved {tagger.save(PACKED)} ({PACKED.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
