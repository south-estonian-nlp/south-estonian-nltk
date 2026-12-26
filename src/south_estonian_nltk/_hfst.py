"""Read GiellaLT's HFST models without the HFST programs.

Analysers, generators and hyphenators (``.hfstol``) are weighted transducers in HFST's
optimized-lookup format. A speller (``.zhfst``) holds two of them: a lexicon that accepts
correct words, and an error model that rewrites a word into similar ones.

``_fst.c`` holds the searches in C. The Python versions here run when it is not built, and
both must give the same answers in the same order.
"""
from __future__ import annotations

import heapq
import struct
import zipfile
from collections.abc import Iterator
from itertools import count
from pathlib import Path

try:
    from . import _fst
except ImportError:  # not built for this platform
    _fst = None

_TARGETS = 1 << 31  # states from here on point into the transition table
_NONE = 0xFFFF
_INDEX, _TRANSITION = struct.Struct("<HI"), struct.Struct("<HHIf")
_IDENTITY, _UNKNOWN = "@_IDENTITY_SYMBOL_@", "@_UNKNOWN_SYMBOL_@"


class Transducer:
    """A weighted transducer in optimized-lookup format."""

    def __init__(self, data: bytes):
        if data[:5] != b"HFST\0":
            raise ValueError("Not an HFST file.")
        at = 8 + struct.unpack_from("<H", data, 5)[0]
        inputs, symbols, indexes, _, _, _, weighted = struct.unpack_from("<HHIIIII", data, at)
        if not weighted:
            raise ValueError("Only weighted HFST transducers can be read.")
        at += 56
        self.symbols: list[str] = []
        for _ in range(symbols):
            end = data.index(b"\0", at)
            self.symbols.append(data[at:end].decode("utf-8"))
            at = end + 1
        self.symbols[0] = ""
        self.number = {symbol: i for i, symbol in enumerate(self.symbols)}
        self._longest: dict[str, list[str]] = {}  # input symbols by first letter, longest first
        for symbol in sorted(self.symbols[1:inputs], key=len, reverse=True):
            self._longest.setdefault(symbol[0], []).append(symbol)
        self.flags = {i: tuple(symbol[1:-1].split(".")) for i, symbol in enumerate(self.symbols)
                      if len(symbol) > 4 and symbol[0] == symbol[-1] == "@" and symbol[2] == "."}
        self.wildcards = {self.number[s] for s in (_IDENTITY, _UNKNOWN) if s in self.number}
        self._data, self._index, self._table = data, at, at + indexes * 6
        self._arcs: dict[tuple[int, int], list[tuple[int, int, int, float]]] = {}
        self.native = _fst and self._native()

    def _native(self) -> _fst.Fst:
        """Return the same transducer for the C searches."""
        features: dict[str, int] = {}
        values: dict[str, int] = {}
        flags = [(0, 0, 0)] * len(self.symbols)
        for i, (kind, feature, *value) in self.flags.items():
            number = values.setdefault(value[0], len(values) + 2) if value and value[0] else 0
            flags[i] = ord(kind) if len(kind) == 1 else -1, features.setdefault(feature, len(features)), number
        return _fst.Fst(self._data, self._index, self._table, [s.encode() for s in self.symbols], flags)

    def __getstate__(self) -> dict:
        return {**self.__dict__, "native": None, "_arcs": {}}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.native = _fst and self._native()

    def final(self, state: int) -> float | None:
        """Return the weight of ending in a state, or None if a word cannot end there."""
        if state >= _TARGETS:
            into, out, target, weight = _TRANSITION.unpack_from(self._data, self._table + (state - _TARGETS) * 12)
            return weight if into == out == _NONE and target == 1 else None
        into, target = _INDEX.unpack_from(self._data, self._index + state * 6)
        if into != _NONE or target == 0xFFFFFFFF:
            return None
        return struct.unpack("<f", struct.pack("<I", target))[0]

    def arcs(self, state: int, symbol: int) -> list[tuple[int, int, int, float]]:
        """Return (input, output, target, weight) for a symbol. Symbol 0 includes flags."""
        key = state, symbol
        found = self._arcs.get(key)
        if found is None:
            if len(self._arcs) > 300_000:  # keep long runs from filling memory
                self._arcs.clear()
            found = self._arcs[key] = list(self._read(state, symbol))
        return found

    def _read(self, state: int, symbol: int) -> Iterator[tuple[int, int, int, float]]:
        if state >= _TARGETS:
            row = state - _TARGETS + 1
        else:
            into, target = _INDEX.unpack_from(self._data, self._index + (state + 1 + symbol) * 6)
            if into != symbol:
                return
            row = target - _TARGETS
        at = self._table + row * 12
        while at + 12 <= len(self._data):
            arc = _TRANSITION.unpack_from(self._data, at)
            into = arc[0]
            if into == symbol or not symbol and into in self.flags:
                yield arc
            elif into == _NONE or into > symbol and (symbol or into not in self.flags):
                return
            at += 12


    def _split(self, text: str) -> list[int] | None:
        """Return the symbol numbers of a text, or None if it has an unknown letter."""
        numbers, at = [], 0
        while at < len(text):
            symbol = next((s for s in self._longest.get(text[at], ()) if text.startswith(s, at)), None)
            if symbol is None:
                return None
            numbers.append(self.number[symbol])
            at += len(symbol)
        return numbers

    def lookup(self, text: str) -> dict[str, float]:
        """Return every output for a text with its lowest weight, in the order HFST finds them."""
        letters = self._split(text)
        found: dict[str, float] = {}
        if letters is None:
            return found
        if self.native:
            return dict(self.native.lookup(letters))
        stack, seen = [(0, 0, (), "", 0.0, 0)], {}
        while stack:
            at, state, flags, output, weight, free = stack.pop()
            if free < 0:  # the end of the text, reached after everything that reads nothing
                found[output] = min(weight, found.get(output, weight))
                continue
            node = at, state, flags, output
            if node in seen and seen[node] <= weight:
                continue
            seen[node] = weight
            # The last one added is read first.
            if at == len(letters):
                end = self.final(state)
                if end is not None and weight + end < float("inf"):
                    stack.append((at, state, flags, output, weight + end, -1))
            else:
                for _, out, target, cost in reversed(self.arcs(state, letters[at])):
                    stack.append((at + 1, target, flags, output + self.symbols[out], weight + cost, 0))
            if free < 500:  # a loop that reads nothing would never end
                for into, out, target, cost in reversed(self.arcs(state, 0)):
                    new = _step_flag(self.flags[into], flags) if into else flags
                    if new is not None:
                        letter = "" if out in self.flags else self.symbols[out]
                        stack.append((at, target, new, output + letter, weight + cost, free + 1))
        return found


def _step_flag(flag: tuple[str, ...], state: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...] | None:
    """Apply a flag diacritic and return the new feature values, or None if it blocks."""
    values = dict(state)
    kind, feature, value = flag[0], flag[1], flag[2] if len(flag) > 2 else None
    now = values.get(feature)
    if kind == "P":
        values[feature] = value or ""
    elif kind == "N":
        values[feature] = f"~{value}"
    elif kind == "C":
        values.pop(feature, None)
    elif kind == "R":
        return state if (now == value if value else now is not None) else None
    elif kind == "D":
        return None if (now == value if value else now is not None) else state
    elif kind == "U":
        if now is not None and now != value and (not now.startswith("~") or now == f"~{value}"):
            return None
        values[feature] = value or ""
    return tuple(sorted(values.items()))


class ZhfstSpeller:
    """Check words and suggest corrections with a ``.zhfst`` speller."""

    def __init__(self, path: str | Path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            parts = [next(name for name in names if name.startswith(kind)) for kind in ("acceptor", "errmodel")]
            self.lexicon, self.errors = (Transducer(archive.read(name)) for name in parts)
        # The same letter has a different number in each transducer.
        self._to_lexicon = [self.lexicon.number.get(symbol, -1) for symbol in self.errors.symbols]

    def _lexicon_arcs(self, state: int, symbol: int):
        arcs = self.lexicon.arcs(state, symbol) if symbol >= 0 else ()
        if symbol >= 0:
            return arcs
        return [arc for wild in self.lexicon.wildcards for arc in self.lexicon.arcs(state, wild)]

    def is_correct(self, word: str) -> bool:
        lexicon = self.lexicon
        letters = [lexicon.number.get(char, -1) for char in word]
        if lexicon.native:
            return lexicon.native.is_correct(letters, list(lexicon.wildcards))
        stack, seen = [(0, 0, ())], set()
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            at, state, flags = node
            if at == len(letters):
                if lexicon.final(state) is not None:
                    return True
            else:
                stack += [(at + 1, arc[2], flags) for arc in self._lexicon_arcs(state, letters[at])]
            for into, _, target, _ in lexicon.arcs(state, 0):
                new = _step_flag(lexicon.flags[into], flags) if into else flags
                if new is not None:
                    stack.append((at, target, new))
        return False

    def suggest(self, word: str, limit: int = 5, *, max_steps: int = 2_000_000) -> list[tuple[str, float]]:
        """Return the closest correct words with their weights, best first."""
        errors, lexicon, order = self.errors, self.lexicon, count()
        letters = [errors.number.get(char, -1) for char in word]
        if errors.native and lexicon.native:
            found = dict(errors.native.suggest(
                lexicon.native, [char.encode("utf-8", "surrogatepass") for char in word], letters,
                [lexicon.number.get(char, -1) for char in word], self._to_lexicon,
                list(errors.wildcards), list(lexicon.wildcards), limit, max_steps))
            return self._ranked(word, found, limit)
        queue = [(0.0, next(order), 0, 0, 0, (), "", False)]
        seen, found, worst = set(), {}, 0.0
        for _ in range(max_steps):
            if not queue:
                break
            weight, _, at, error, state, flags, text, done = heapq.heappop(queue)
            if len(found) >= limit and weight > worst + 1e-4:
                break
            if done:
                found.setdefault(text, weight)
                worst = weight
                continue
            node = at, error, state, flags, text
            if node in seen:
                continue
            seen.add(node)
            if at == len(letters):
                ends = errors.final(error), lexicon.final(state)
                if None not in ends:
                    heapq.heappush(queue, (weight + sum(ends), next(order), at, error, state, flags, text, True))
            for into, _, target, cost in lexicon.arcs(state, 0):
                new = _step_flag(lexicon.flags[into], flags) if into else flags
                if new is not None:
                    heapq.heappush(queue, (weight + cost, next(order), at, error, target, new, text, False))
            moves = [(at, arc) for arc in errors.arcs(error, 0)]
            if at < len(letters):
                symbols = [letters[at]] if letters[at] >= 0 else errors.wildcards
                moves += [(at + 1, arc) for symbol in symbols for arc in errors.arcs(error, symbol)]
            for after, (_, out, target, cost) in moves:
                if not out:
                    heapq.heappush(queue, (weight + cost, next(order), after, target, state, flags, text, False))
                    continue
                kept = out in errors.wildcards
                if kept and after == at:
                    continue
                letter = word[at] if kept else errors.symbols[out]
                symbol = lexicon.number.get(letter, -1) if kept else self._to_lexicon[out]
                for *_, step, price in self._lexicon_arcs(state, symbol):
                    heapq.heappush(queue, (weight + cost + price, next(order), after, target, step, flags,
                                           text + letter, False))
        return self._ranked(word, found, limit)

    @staticmethod
    def _ranked(word: str, found: dict[str, float], limit: int) -> list[tuple[str, float]]:
        return sorted(found.items(), key=lambda item: (round(item[1], 3), *_unlike(word, item[0])))[:limit]


def _unlike(word: str, other: str) -> tuple[int, str]:
    """Order equally good corrections: those that share the longest beginning and ending come first."""
    def shared(a: str, b: str) -> int:
        return next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))
    return -shared(word, other) - shared(word[::-1], other[::-1]), other
