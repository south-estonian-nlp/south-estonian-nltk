"""The compact file of the bundled part-of-speech tagger.

Reading 779,000 features from JSON took over a second and a gigabyte of memory. The packed file
holds the same weights in sorted tables, so nothing has to be built before the first word.
Features are stored as 64-bit hashes: a packed model can tag, but not be trained further.

Layout, little-endian: ``magic``, the header's length (uint32), a JSON header, then four tables:
feature hashes (uint64, sorted), weights x 10,000 (int32), where each feature's weights start
(uint32, one more than there are features), and the class number of each weight (uint8).
"""
from __future__ import annotations

import json
import struct
import sys
from array import array
from bisect import bisect_left
from collections.abc import Mapping
from hashlib import blake2b
from pathlib import Path
from typing import Any

MAGIC = b"SEPOS\0\0\1"
_SCALE = 10_000  # trained weights are rounded to four decimals


def _hash(feature: str) -> int:
    return int.from_bytes(blake2b(feature.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "little")


def _little(table: array) -> array:
    if sys.byteorder == "big":
        table.byteswap()
    return table


class PackedWeights:
    """Look up the weights of a feature, as ``AveragedPerceptron.weights`` does."""

    def __init__(self, classes: list[str], hashes, weights, starts, labels):
        self._classes, self._hashes, self._weights = classes, hashes, weights
        self._starts, self._labels = starts, labels
        self._seen: dict[str, dict[str, float]] = {}

    def __len__(self) -> int:
        return len(self._hashes)

    def get(self, feature: str) -> dict[str, float]:
        found = self._seen.get(feature)
        if found is None:
            key = _hash(feature)
            at = bisect_left(self._hashes, key)
            found = {}
            if at < len(self._hashes) and self._hashes[at] == key:
                found = {self._classes[self._labels[i]]: self._weights[i] / _SCALE
                         for i in range(self._starts[at], self._starts[at + 1])}
            if len(self._seen) >= 100_000:  # keep long runs from filling memory
                self._seen.clear()
            self._seen[feature] = found
        return found

    def items(self):
        raise TypeError("The bundled tagger is packed: it has no feature names, so it cannot be "
                        "trained further or saved as JSON.")

    __iter__ = setdefault = items


def write(path: Path, classes: list[str], weights: Mapping[str, Mapping[str, float]], header: dict[str, Any]) -> None:
    """Write a model. Its weights must have at most four decimals."""
    number = {label: i for i, label in enumerate(classes)}
    rows = sorted((_hash(feature), row) for feature, row in weights.items())
    if len({key for key, _ in rows}) != len(rows):
        raise ValueError("Two features have the same hash.")
    values, starts, labels = array("i"), array("I", [0]), array("B")
    for _, row in rows:
        for label, weight in row.items():
            value = round(weight * _SCALE)
            if value / _SCALE != weight:
                raise ValueError(f"The weight {weight!r} has more than four decimals.")
            values.append(value)
            labels.append(number[label])
        starts.append(len(values))
    head = json.dumps({**header, "classes": classes, "features": len(rows), "weights": len(values)},
                      ensure_ascii=False).encode("utf-8")
    tables = (array("Q", [key for key, _ in rows]), values, starts, labels)
    path.write_bytes(b"".join((MAGIC, struct.pack("<I", len(head)), head,
                               *(_little(table).tobytes() for table in tables))))


def read(data: bytes) -> tuple[dict[str, Any], PackedWeights]:
    """Return the header and the weights of a packed model."""
    if data[:8] != MAGIC:
        raise ValueError("Not a packed tagger model.")
    size = struct.unpack_from("<I", data, 8)[0]
    head = json.loads(data[12:12 + size])
    features, count, at = head["features"], head["weights"], 12 + size
    tables = []
    for kind, length in (("Q", features), ("i", count), ("I", features + 1), ("B", count)):
        table = array(kind)
        end = at + length * table.itemsize
        if end > len(data):
            raise ValueError("The packed tagger model is cut short.")
        table.frombytes(memoryview(data)[at:end])
        tables.append(_little(table))
        at = end
    return head, PackedWeights(head["classes"], *tables)
