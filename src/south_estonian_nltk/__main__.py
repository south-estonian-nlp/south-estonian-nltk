from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from . import (
    VARIETIES,
    Giella,
    LanguageClassifier,
    Pipeline,
    ResourceUnavailable,
    __version__,
    analyze_sentiment,
    download,
    extract_keywords,
    extract_named_entities,
    hyphenate,
    lexical_diversity,
    list_resources,
    normalize_dialect_transcription,
    normalize_orthography,
    pos_tag,
    readability,
    redact,
    segment_clauses,
    sent_tokenize,
    span_tokenize,
    syllabify,
    word_tokenize,
)
from .compounds import split_compound_text
from .corpus import DictionaryReader, WordNetReader, stopwords
from .extractors import extract_rule_entities
from .giella import _default_giella


def _read_text(arg: str | None) -> str:
    return arg if arg is not None else sys.stdin.read()


def _resolve_giella(giella_root: Path | None, *, required: bool = False) -> Giella | None:
    if giella_root is not None:
        return Giella(giella_root)
    if required:
        return _default_giella()
    return Giella.from_env() if os.environ.get("SE_GIELLA_ROOT") else None


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(prog="se-nlp", description="South Estonian NLP CLI")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--giella-root",
        type=Path,
        help="Path to local GiellaLT artifacts directory (or set SE_GIELLA_ROOT)",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    # --- Pipeline ---
    pipe_cmd = commands.add_parser("pipeline", help="Run the composable NLP pipeline as JSON, CoNLL-U, or HTML")
    pipe_cmd.add_argument("text", nargs="?", help="Read standard input if omitted")
    pipe_cmd.add_argument("--format", choices=("json", "conllu", "html"), default="json")
    pipe_cmd.add_argument("--pos", action="store_true", help="Enable zero-dep POS tagging")
    pipe_cmd.add_argument("--ner", action="store_true", help="Enable zero-dep Gazetteer + rule NER")
    pipe_cmd.add_argument("--clauses", action="store_true", help="Enable clause segmentation")
    pipe_cmd.add_argument("--verb-chains", action="store_true", help="Enable verb chain extraction")
    pipe_cmd.add_argument("--phrases", action="store_true", help="Enable phrase chunking (NP/AP/PP)")
    pipe_cmd.add_argument("--sentiment", action="store_true", help="Enable sentiment & emotion scoring")
    pipe_cmd.add_argument("--all", action="store_true", help="Enable all zero-dep layers (pos, ner, clauses, verb-chains, phrases, sentiment)")
    pipe_cmd.add_argument("--morphology", action="store_true", help="Enable optional GiellaLT morphology")

    # --- Zero-dep text & tokenization ---
    tok_cmd = commands.add_parser("tokenize", help="Tokenize text into words (or token spans with --spans)")
    tok_cmd.add_argument("text", nargs="?", help="Read standard input if omitted")
    tok_cmd.add_argument("--no-punct", action="store_true", help="Exclude punctuation and symbols")
    tok_cmd.add_argument("--spans", action="store_true", help="Output Token objects with character offsets and kinds")

    sents_cmd = commands.add_parser("sents", help="Split text into sentences")
    sents_cmd.add_argument("text", nargs="?", help="Read standard input if omitted")

    norm_cmd = commands.add_parser("normalize", help="Normalize South Estonian orthography or dialect transcriptions")
    norm_cmd.add_argument("text", nargs="?", help="Read standard input if omitted")
    norm_cmd.add_argument("--glottal", choices=("q", "ʼ", "strip"), default=None)
    norm_cmd.add_argument("--y-to-otilde", action="store_true")
    norm_cmd.add_argument("--dialect", action="store_true", help="Normalize phonetic dialect transcription")
    norm_cmd.add_argument("--collapse-geminates", action="store_true")
    norm_cmd.add_argument("--lang", choices=tuple(VARIETIES), default=None)

    # --- Zero-dep linguistic tools ---
    pos_cmd = commands.add_parser("pos", help="POS-tag text with the bundled zero-dep Averaged Perceptron tagger")
    pos_cmd.add_argument("text", nargs="?", help="Read standard input if omitted")

    ner_cmd = commands.add_parser("ner", help="Extract named entities (LOC, ORG, PER) with the bundled NER")
    ner_cmd.add_argument("text", nargs="?", help="Read standard input if omitted")
    ner_cmd.add_argument("--include-rules", action="store_true", help="Also include temporal/address rule entities")

    comp_cmd = commands.add_parser("compounds", help="Split compound words in text")
    comp_cmd.add_argument("text", nargs="?", help="Read standard input if omitted")
    comp_cmd.add_argument("--only-compounds", action="store_true")

    clause_cmd = commands.add_parser("clauses", help="Segment text into main, subordinate, and coordinate clauses")
    clause_cmd.add_argument("text", nargs="?", help="Read standard input if omitted")

    sent_cmd = commands.add_parser("sentiment", help="Analyze sentiment and Plutchik-8 emotions")
    sent_cmd.add_argument("text", nargs="?", help="Read standard input if omitted")

    kw_cmd = commands.add_parser("keywords", help="Extract keywords using RAKE, TextRank, or TF-IDF")
    kw_cmd.add_argument("text", nargs="?", help="Read standard input if omitted")
    kw_cmd.add_argument("--method", choices=("rake", "textrank", "tfidf"), default="rake")
    kw_cmd.add_argument("--top-n", type=int, default=10)

    metrics_cmd = commands.add_parser("metrics", help="Compute LIX readability and lexical diversity metrics")
    metrics_cmd.add_argument("text", nargs="?", help="Read standard input if omitted")

    stop_cmd = commands.add_parser("stopwords", help="List built-in stopwords for a South Estonian variety")

    # --- Morphology & syllabification (auto-fallback or GiellaLT) ---
    analyze_cmd = commands.add_parser("analyze", help="Analyze a surface form using GiellaLT")
    analyze_cmd.add_argument("word")

    lemma_cmd = commands.add_parser("lemmatize", help="Lemmatize a surface form using GiellaLT")
    lemma_cmd.add_argument("word")
    lemma_cmd.add_argument("--pos")

    gen_cmd = commands.add_parser("generate", help="Generate a form from a lemma and GiellaLT tags")
    gen_cmd.add_argument("lemma")
    gen_cmd.add_argument("tags")

    syl_cmd = commands.add_parser("syllabify", help="Syllabify a word (needs GiellaLT)")
    syl_cmd.add_argument("word")

    hyph_cmd = commands.add_parser("hyphenate", help="Hyphenate a word (needs GiellaLT)")
    hyph_cmd.add_argument("word")

    for cmd in (
        pipe_cmd, pos_cmd, ner_cmd, comp_cmd, clause_cmd, sent_cmd,
        kw_cmd, metrics_cmd, stop_cmd, analyze_cmd, lemma_cmd, gen_cmd, syl_cmd, hyph_cmd,
    ):
        cmd.add_argument("--lang", choices=tuple(VARIETIES), default="vro")

    # --- Optional external adapters & Hub ---
    classify_cmd = commands.add_parser("classify", help="Identify the language of a text")
    classify_cmd.add_argument("text", nargs="?")
    classify_cmd.add_argument("--model", type=Path, help="Model folder; the published model is used by default")
    classify_cmd.add_argument("--spans", action="store_true", help="Show which part is in which language")
    classify_cmd.add_argument("--top-k", type=int, default=4)

    lookup_cmd = commands.add_parser("lookup", help="Look a word up in the dictionary")
    lookup_cmd.add_argument("word")
    lookup_cmd.add_argument("--lang", choices=tuple(VARIETIES))
    lookup_cmd.add_argument("--path", type=Path, help="Dictionary database; the published one is used by default")

    redact_cmd = commands.add_parser("redact", help="Replace names, places and contact details")
    redact_cmd.add_argument("text", nargs="?", help="Read standard input if omitted")
    redact_cmd.add_argument("--lang", choices=tuple(VARIETIES), default="vro")

    wn_cmd = commands.add_parser("wordnet", help="Look up synsets in South Estonian WordNet (LE-WordNet)")
    wn_cmd.add_argument("lemma")
    wn_cmd.add_argument("--lang", choices=tuple(VARIETIES))
    wn_cmd.add_argument("--pos", choices=("n", "v", "a", "b", "r"))
    wn_cmd.add_argument("--path", type=Path)

    dl_cmd = commands.add_parser("download", help="Download a corpus or model resource from Hugging Face Hub")
    dl_cmd.add_argument("resource", choices=tuple(sorted(list_resources())) + ("core", "list"))
    dl_cmd.add_argument("--scope", choices=("public",))
    dl_cmd.add_argument("--repo-id")
    dl_cmd.add_argument("--token")
    dl_cmd.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "pipeline":
            giella = _resolve_giella(args.giella_root, required=True) if args.morphology else None
            use_all = args.all
            doc = Pipeline(
                args.lang,
                pos=use_all or args.pos,
                ner=use_all or args.ner,
                clauses=use_all or args.clauses,
                verb_chains=use_all or args.verb_chains,
                phrases=use_all or args.phrases,
                sentiment=use_all or args.sentiment,
                morphology=giella,
            )(_read_text(args.text))
            if args.format == "conllu":
                print(doc.to_conllu(), end="")
            elif args.format == "html":
                print(doc.to_html())
            else:
                print(doc.to_json(indent=2))
            return

        if args.command == "tokenize":
            text = _read_text(args.text)
            if args.spans:
                result = [asdict(t) for t in span_tokenize(text, include_punctuation=not args.no_punct)]
            else:
                result = word_tokenize(text, include_punctuation=not args.no_punct)
        elif args.command == "sents":
            result = sent_tokenize(_read_text(args.text))
        elif args.command == "normalize":
            text = _read_text(args.text)
            if args.dialect:
                result = normalize_dialect_transcription(
                    text, lang=args.lang, collapse_geminates=args.collapse_geminates
                )
            else:
                glottal = "" if args.glottal == "strip" else args.glottal
                result = normalize_orthography(text, glottal=glottal, y_to_otilde=args.y_to_otilde)
        elif args.command == "pos":
            result = pos_tag(_read_text(args.text), args.lang)
        elif args.command == "ner":
            text = _read_text(args.text)
            ents = list(extract_named_entities(text, args.lang))
            if args.include_rules:
                ents.extend(extract_rule_entities(text, args.lang))
            result = [asdict(e) for e in ents]
        elif args.command == "compounds":
            result = [
                asdict(c)
                for c in split_compound_text(_read_text(args.text), args.lang, only_compounds=args.only_compounds)
            ]
        elif args.command == "clauses":
            result = [asdict(c) for c in segment_clauses(_read_text(args.text), args.lang)]
        elif args.command == "sentiment":
            result = asdict(analyze_sentiment(_read_text(args.text), args.lang))
        elif args.command == "keywords":
            result = [
                asdict(kw)
                for kw in extract_keywords(_read_text(args.text), args.lang, method=args.method, top_n=args.top_n)
            ]
        elif args.command == "metrics":
            text = _read_text(args.text)
            result = {
                "readability": asdict(readability(text, args.lang)),
                "lexical_diversity": asdict(lexical_diversity(text, args.lang)),
            }
        elif args.command == "stopwords":
            result = list(stopwords.words(args.lang))
        elif args.command == "download":
            if args.resource == "list":
                result = {name: asdict(spec) for name, spec in list_resources().items()}
            else:
                downloaded = download(
                    args.resource,
                    token=args.token,
                    repo_id=args.repo_id,
                    scope=args.scope,
                    force=args.force,
                )
                if isinstance(downloaded, dict):
                    result = {"resource": args.resource, "paths": {k: str(v) for k, v in downloaded.items()}}
                else:
                    result = {"resource": args.resource, "path": str(downloaded)}
        elif args.command == "wordnet":
            reader = WordNetReader(args.path)
            synsets = reader.synsets(args.lemma, args.lang, pos=args.pos)
            result = [
                {
                    "id": s.id,
                    "lang": s.lang,
                    "pos": s.pos,
                    "ili": s.ili,
                    "lemmas": list(s.lemma_names()),
                    "definitions": s.definitions,
                    "hypernyms": [h.id for h in s.hypernyms()],
                }
                for s in synsets
            ]
        elif args.command == "lookup":
            result = [asdict(e) for e in DictionaryReader(args.path).lookup(args.word, lang=args.lang)]
        elif args.command == "redact":
            result = redact(_read_text(args.text), lang=args.lang)
        elif args.command == "classify":
            if args.model:
                model = LanguageClassifier(args.model)
            else:
                model = LanguageClassifier.from_env() if os.environ.get("SE_LID_MODEL") else LanguageClassifier.from_hub()
            text = _read_text(args.text)
            if args.spans:
                result = [{"lang": s.lang, "start": s.span.start, "end": s.span.end, "text": s.span.extract(text)}
                          for s in model.spans(text)]
            else:
                result = [asdict(score) for score in model.classify(text, top_k=args.top_k)]
        elif args.command == "analyze":
            giella = _resolve_giella(args.giella_root, required=True)
            assert giella is not None
            result = [asdict(a) for a in giella.analyze(args.word, args.lang)]
        elif args.command == "generate":
            giella = _resolve_giella(args.giella_root, required=True)
            assert giella is not None
            result = list(giella.generate(args.lemma, args.tags, args.lang))
        elif args.command == "lemmatize":
            giella = _resolve_giella(args.giella_root, required=True)
            result = {"word": args.word, "lang": args.lang,
                      "lemma": giella.lemmatize(args.word, args.lang, pos=args.pos)}
        elif args.command == "syllabify":
            result = syllabify(args.word, args.lang, giella=_resolve_giella(args.giella_root))
        elif args.command == "hyphenate":
            result = hyphenate(args.word, args.lang, giella=_resolve_giella(args.giella_root))
        else:
            parser.error(f"Unknown command: {args.command}")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ResourceUnavailable, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
