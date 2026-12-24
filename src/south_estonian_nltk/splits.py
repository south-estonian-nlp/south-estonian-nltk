"""Canonical deterministic document-level train/dev/test splitting for South Estonian corpora.

All paragraphs, sentences, and utterances inherit the split of their parent ``doc_id`` so
documents never leak across splits or across downstream tasks (MT, UD, NER, proofing).

Default split ratios are **80% train / 10% dev / 10% test**:
- ``[0.00, 0.10)`` -> ``"test"`` (placed first so ``test`` remains frozen even if ``dev`` changes)
- ``[0.10, 0.20)`` -> ``"dev"``
- ``[0.20, 1.00)`` -> ``"train"``
"""

from __future__ import annotations

import hashlib

SPLIT_SALT = "se-split-v1:"
DEFAULT_TEST_RATIO = 0.10
DEFAULT_DEV_RATIO = 0.10

# Benchmark-only sources pinned to a fixed split globally across all downstream projects
SOURCE_SPLIT_OVERRIDES: dict[str, str] = {
    "mulk_muigas": "test",
}


def split_bucket(doc_id: str, *, salt: str = SPLIT_SALT) -> float:
    """Return a deterministic uniform float in ``[0.0, 1.0)`` for ``doc_id``."""
    canonical = (doc_id or "").strip()
    digest = hashlib.sha256(f"{salt}{canonical}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def assign_doc_split(
    doc_id: str,
    *,
    source_slug: str | None = None,
    test_ratio: float = DEFAULT_TEST_RATIO,
    dev_ratio: float = DEFAULT_DEV_RATIO,
    salt: str = SPLIT_SALT,
) -> str:
    """Deterministically assign ``doc_id`` to ``"train"``, ``"dev"``, or ``"test"``.

    If ``source_slug`` (or the ``doc_id`` prefix before ``:``) is listed in
    :data:`SOURCE_SPLIT_OVERRIDES`, that pinned split takes precedence over hashing.
    """
    if not (0.0 <= test_ratio <= 1.0 and 0.0 <= dev_ratio <= 1.0 and test_ratio + dev_ratio <= 1.0):
        raise ValueError(f"Invalid split ratios: test={test_ratio}, dev={dev_ratio}")
    slug = (source_slug or "").strip() or (doc_id or "").strip().split(":", 1)[0]
    if slug in SOURCE_SPLIT_OVERRIDES:
        return SOURCE_SPLIT_OVERRIDES[slug]
    bucket = split_bucket(doc_id, salt=salt)
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + dev_ratio:
        return "dev"
    return "train"
