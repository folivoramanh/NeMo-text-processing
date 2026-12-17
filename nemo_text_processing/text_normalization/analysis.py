# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reusable tagged analyses and grammar-verified source alignment.

Alignment restricts the ORIGINAL tagger relation to the chosen tags and actual
source prefixes. It does not infer source offsets from output arc timing:
OpenFst output pushing can move those labels across consumed characters.
"""

import math
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType

import pynini

from nemo_text_processing.text_normalization.optimal_path import AmbiguousRewrite, _tagger_output_equivalence
from nemo_text_processing.text_normalization.token_parser import EOS, TokenParser


class SourceAlignmentError(RuntimeError):
    """The selected tags cannot be partitioned into verified source spans."""


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    return value


def thaw(value):
    if isinstance(value, MappingProxyType):
        return OrderedDict((key, thaw(item)) for key, item in value.items())
    return value


def _signature(normalizer):
    return tuple(
        getattr(normalizer, name, None)
        for name in (
            "tagger",
            "verbalizer",
            "cardinal_renderer",
            "post_processor",
        )
    )


@dataclass(frozen=True)
class TaggedAnalysis:
    """Immutable tagged IR, reusable only with the normalizer that created it."""

    source: str
    tagged: str
    fields: tuple
    token_strings: tuple
    _engine: object = field(repr=False, compare=False)
    _owner: object = field(repr=False, compare=False)
    _signature: tuple = field(repr=False, compare=False)

    def validate(self, normalizer):
        current = (_signature(normalizer), _signature(self._engine))
        matches = all(
            all(left is right for left, right in zip(old, new)) for old, new in zip(self._signature, current)
        )
        if self._owner is not normalizer or not matches:
            raise ValueError("Tagged analysis belongs to another or changed normalizer")


@dataclass(frozen=True)
class AlignedSpan:
    """Original Python-character offsets with one or more selected top-level tags."""

    raw: str
    start: int
    end: int
    fields: tuple


def analyze(normalizer, text, *, engine=None):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("analyze() requires nonempty decoded text")
    if pynini.accep("\u00e9").num_states() != 3:
        raise ValueError("Source-aligned analysis requires the byte grammar ABI")
    owner = normalizer
    engine = engine or owner
    baseline = getattr(engine, "_baseline_normalizer", None)
    limit = getattr(engine, "_max_numeric_digits", None)
    outside = (
        baseline is not None
        and limit is not None
        and any(sum(char.isdigit() for char in span) > limit for span in re.findall(r"[0-9][0-9,.]*", text))
    )
    if outside:
        owner.last_fallback_reason = "numeric_scope"
        engine = baseline
    if engine is not owner:
        engine.post_processor = owner.post_processor
    try:
        lattice = engine.find_tags(pynini.escape(text.strip()))
        tagged = engine.select_tag(lattice)
        parser = TokenParser()
        parser(tagged)
        tokens, token_strings = [], []
        while parser.parse_ws():
            start = parser.index
            token = parser.parse_token()
            if token is None or set(token) != {"tokens"}:
                raise SourceAlignmentError("Expected complete top-level tokens")
            end = len(tagged) if parser.char == EOS else parser.index
            tokens.append(token)
            token_strings.append(tagged[start:end])
        if parser.char != EOS or not tokens:
            raise SourceAlignmentError("Incomplete selected tag structure")
        if getattr(engine, "cardinal_renderer", None) is not None:
            scale = 0.0
            for state in lattice.states():
                weight = float(lattice.final(state))
                if math.isfinite(weight):
                    scale += abs(weight)
                scale += sum(abs(float(arc.weight)) for arc in lattice.arcs(state))
            engine._replay_cardinals(tokens, precision_delta=max(1e-6, 8 * 2**-23 * max(1.0, scale)))
        return TaggedAnalysis(
            text,
            tagged,
            tuple(_freeze(token) for token in tokens),
            tuple(token_strings),
            engine,
            owner,
            (_signature(owner), _signature(engine)),
        )
    except AmbiguousRewrite:
        if baseline is None:
            raise
        owner.last_fallback_reason = "ambiguous_rewrite"
        return analyze(owner, text, engine=baseline)


def verbalize(normalizer, analysis, *, punct_post_process=True):
    analysis.validate(normalizer)
    engine = analysis._engine
    try:
        output = engine._verbalize_tokens([thaw(token) for token in analysis.fields], analysis.source)
        if output is None:
            raise SourceAlignmentError("Selected tagged analysis cannot be verbalized")
        return engine._finish_normalization(output, analysis.source, punct_post_process)
    except AmbiguousRewrite:
        baseline = getattr(engine, "_baseline_normalizer", None)
        if baseline is None:
            raise
        normalizer.last_fallback_reason = "ambiguous_rewrite"
        return verbalize(
            normalizer, analyze(normalizer, analysis.source, engine=baseline), punct_post_process=punct_post_process
        )


def _prefix_lengths(engine, source, token_strings):
    prefix = pynini.accep(pynini.escape(source))
    for state in prefix.states():
        prefix.set_final(state)
    tags = " ".join(token_strings)
    literal = pynini.accep(pynini.escape(tags))
    equivalent = _tagger_output_equivalence(literal, literal)
    lattice = pynini.compose(engine._compose_graph(engine.tagger, prefix), equivalent)
    if lattice.start() == -1:
        return set()
    language = pynini.determinize(pynini.arcmap(lattice.project("input"), map_type="rmweight").rmepsilon())
    state, accepted = language.start(), set()
    boundaries, offset = {}, 0
    for index, char in enumerate(source):
        offset += len(char.encode())
        boundaries[offset] = index + 1
    for count, label in enumerate(source.encode(), start=1):
        state = next((arc.nextstate for arc in language.arcs(state) if arc.ilabel == label), -1)
        if state == -1:
            break
        if count in boundaries and math.isfinite(float(language.final(state))):
            end = boundaries[count]
            while end and source[end - 1].isspace():
                end -= 1
            if end:
                accepted.add(end)
    return accepted


def align(normalizer, analysis):
    """Maximally split a selected analysis using verified grammar/source matches.

    Some stock entities (money ranges) emit several top-level tokens. Keeping
    those tokens grouped is necessary: independent token alignment cannot assign
    the source dash to the selected ``name: "to"`` output.
    """
    analysis.validate(normalizer)
    source, tokens = analysis.source, analysis.fields
    engine = analysis._engine
    if len(tokens) == 1:
        # The chosen sentence relation already verifies this complete match.
        # There is no internal boundary to solve or reason to compose again.
        start, end = len(source) - len(source.lstrip()), len(source.rstrip())
        return (AlignedSpan(source[start:end], start, end, tokens),)

    @lru_cache(maxsize=None)
    def candidates(index, end, start):
        lengths = _prefix_lengths(engine, source[start:], analysis.token_strings[index:end])
        if end == index + 1:
            outer = tokens[index]["tokens"]
            name = outer.get("name")
            # Punctuation is legal between stock tokens but not necessarily a
            # standalone input to the sentence classifier.
            if isinstance(name, str) and name and source.startswith(name, start):
                lengths.add(len(name))
        return sorted(lengths)

    @lru_cache(maxsize=None)
    def solve(index, start):
        while start < len(source) and source[start].isspace():
            start += 1
        if index == len(tokens):
            return ((), False) if not source[start:].strip() else None
        if start == len(source):
            return None
        best, ambiguous = None, False
        for end in range(index + 1, len(tokens) + 1):
            for length in candidates(index, end, start):
                tail_result = solve(end, start + length)
                if tail_result is not None:
                    tail, tail_ambiguous = tail_result
                    span = AlignedSpan(source[start : start + length], start, start + length, tokens[index:end])
                    result = (span, *tail)
                    if best is None or len(result) > len(best):
                        best = result
                        ambiguous = tail_ambiguous
                    elif len(result) == len(best):
                        ambiguous |= tail_ambiguous or (
                            tuple((s.start, s.end, len(s.fields)) for s in result)
                            != tuple((s.start, s.end, len(s.fields)) for s in best)
                        )
            if best is not None and len(best) == len(tokens) - index:
                break
        return None if best is None else (best, ambiguous)

    result = solve(0, 0)
    if result is None:
        raise SourceAlignmentError("No complete source partition matches the selected tags")
    spans, ambiguous = result
    if ambiguous:
        raise SourceAlignmentError("Ambiguous source boundaries for the selected tags")
    return spans


def normalize_aligned(normalizer, source, profile, frontend, *, punct_post_process=True):
    """Apply top-level policy inside a mixed token without reclassifying its pieces."""
    analysis = normalizer.analyze(source)
    while True:
        engine = analysis._engine
        try:
            pieces, cursor = [], 0
            for span in align(normalizer, analysis):
                pieces.append(source[cursor : span.start])
                outer = span.fields[0]["tokens"] if len(span.fields) == 1 else {}
                structured = [name for name, value in outer.items() if isinstance(value, MappingProxyType)]
                if structured:
                    semiotic_class = structured[0]
                elif len(span.fields) == 1 and outer.get("name") == span.raw:
                    semiotic_class = None
                else:
                    semiotic_class = frontend.classify(span.raw)
                action = (
                    profile.classes.get(semiotic_class, profile.default_action)
                    if semiotic_class is not None
                    else "preserve"
                )
                if action == "preserve":
                    pieces.append(span.raw)
                else:
                    output = engine._verbalize_tokens([thaw(token) for token in span.fields], span.raw)
                    if output is None:
                        raise SourceAlignmentError("Aligned source fields cannot be verbalized")
                    pieces.append(engine._finish_normalization(output, span.raw, punct_post_process))
                cursor = span.end
            pieces.append(source[cursor:])
            return "".join(pieces)
        except AmbiguousRewrite:
            baseline = getattr(engine, "_baseline_normalizer", None)
            if baseline is None:
                raise
            normalizer.last_fallback_reason = "ambiguous_rewrite"
            analysis = analyze(normalizer, source, engine=baseline)
