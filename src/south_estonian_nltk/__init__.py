"""South Estonian NLP: tokenization, tagging, entities, sentiment, morphology, corpora."""
from . import corpus
from .clauses import extract_phrases, extract_verb_chains, segment_clauses
from .collocations import extract_collocations
from .compounds import split_compound
from .conllu import format_conllu, parse_conllu, read_conllu
from .embeddings import Embedder
from .estonian_words import find_estonian_words
from .extractors import (
    extract_addresses,
    extract_contacts,
    extract_dates_and_times,
    extract_numbers,
)
from .giella import Giella, ResourceUnavailable, hyphenate, syllabify
from .grammar import check_grammar
from .hub import download, list_resources
from .keywords import extract_keywords
from .langid import LanguageClassifier
from .metrics import lexical_diversity, readability
from .ner import GazetteerNER, extract_named_entities
from .neural import NeuralTagger, SpellingFix, correct_spelling, word_sense
from .nlp import (
    FreqDist,
    bigrams,
    concordance,
    ngrams,
    normalize_dialect_transcription,
    normalize_orthography,
    trigrams,
)
from .pipeline import Document, Entity, Pipeline, redact
from .pos_tagger import POSTagger, pos_tag
from .proofing import Speller
from .sentiment import SentimentAnalyzer, analyze_sentiment
from .similarity import edit_distance, fuzzy_match
from .text import (
    VARIETIES,
    Span,
    Token,
    paragraphs,
    sent_tokenize,
    span_tokenize,
    variety,
    word_tokenize,
)
from .translation import SmugriTranslator, Translator

__version__ = "0.2.0"
__all__ = [
    "VARIETIES",
    "Document",
    "Embedder",
    "Entity",
    "FreqDist",
    "GazetteerNER",
    "Giella",
    "LanguageClassifier",
    "NeuralTagger",
    "POSTagger",
    "Pipeline",
    "ResourceUnavailable",
    "SentimentAnalyzer",
    "SmugriTranslator",
    "Span",
    "Speller",
    "SpellingFix",
    "Token",
    "Translator",
    "analyze_sentiment",
    "bigrams",
    "check_grammar",
    "concordance",
    "corpus",
    "correct_spelling",
    "download",
    "edit_distance",
    "extract_addresses",
    "extract_collocations",
    "extract_contacts",
    "extract_dates_and_times",
    "extract_keywords",
    "extract_named_entities",
    "extract_numbers",
    "extract_phrases",
    "extract_verb_chains",
    "find_estonian_words",
    "format_conllu",
    "fuzzy_match",
    "hyphenate",
    "lexical_diversity",
    "list_resources",
    "ngrams",
    "normalize_dialect_transcription",
    "normalize_orthography",
    "paragraphs",
    "parse_conllu",
    "pos_tag",
    "read_conllu",
    "readability",
    "redact",
    "segment_clauses",
    "sent_tokenize",
    "span_tokenize",
    "split_compound",
    "syllabify",
    "trigrams",
    "variety",
    "word_sense",
    "word_tokenize",
]
