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

"""Experimental English grammar-derived streaming.

    frontend = StreamingFrontend.from_normalizer(source_normalizer)
    frontend.export("frontend-directory")  # frontend.fst, classes.far, manifest.json
    stream = normalizer.stream(frontend=frontend, profile={"classes": {"ordinal": "preserve"}})
    emits = stream.push_text("May 21")
    emits += stream.push_text("st 2024. ")
    emits += stream.finish()

This frontend recognizes maximal class spans, then reuses the paired ordinary
Normalizer on committed source. It is not an incremental weighted best-path
decoder and does not promise full-sentence parity for arbitrary grammars.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.analysis import normalize_aligned
from nemo_text_processing.text_normalization.prefix import PackedPrefixMatcher, SharedPrefixCache
from nemo_text_processing.text_normalization.runtime_cache import ByteLRU

CLASSES = frozenset(
    {
        "whitelist",
        "time",
        "date",
        "decimal",
        "measure",
        "cardinal",
        "ordinal",
        "money",
        "telephone",
        "electronic",
        "fraction",
        "range",
        "serial",
        "money_range",
    }
)
_WORD = re.compile(r"(\s*)(\S+)(?=\s)")
_LAST_WORD = re.compile(r"(\s*)(\S+)$")
_DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def _canonical(text):
    return " ".join(text.split())


@dataclass(frozen=True)
class LiteralRule:
    """Terminal phrase replacement or protection with canonicalized whitespace."""

    input: str
    output: str | None = None
    action: str = "replace"
    priority: int = 0

    def __post_init__(self):
        if not _canonical(self.input) or self.action not in ("replace", "preserve"):
            raise ValueError("Literal rules need nonempty input and replace/preserve action")
        if self.action == "replace" and (not isinstance(self.output, str) or not self.output.strip()):
            raise ValueError("A replacement needs nonempty output")
        if not isinstance(self.priority, int):
            raise ValueError("Rule priority must be an integer")
        object.__setattr__(self, "input", _canonical(self.input))

    def acceptor(self):
        return pynini.accep(pynini.escape(self.input))

    def render(self, raw):
        if self.action == "preserve":
            return raw
        value = _canonical(raw)
        start = value.index(self.input)
        return value[:start] + self.output + value[start + len(self.input) :]


@dataclass(frozen=True)
class DigitRule:
    """Terminal digit spelling between explicit, fixed prefix/suffix strings."""

    prefix: str
    output_prefix: str
    suffix: str = ""
    output_suffix: str = ""
    min_digits: int = 1
    max_digits: int = 12
    priority: int = 0

    def __post_init__(self):
        if not self.prefix or not self.prefix.strip():
            raise ValueError("A digit rule needs an explicit prefix")
        if not 1 <= self.min_digits <= self.max_digits <= 64:
            raise ValueError("Digit rules support 1..64 digits")
        if not isinstance(self.priority, int):
            raise ValueError("Rule priority must be an integer")

    def acceptor(self):
        digits = pynini.union(*"0123456789")
        return (
            pynini.accep(pynini.escape(self.prefix))
            + pynini.closure(digits, self.min_digits, self.max_digits)
            + pynini.accep(pynini.escape(self.suffix))
        )

    def render(self, raw):
        value = _canonical(raw)
        match = re.search(
            re.escape(self.prefix)
            + r"([0-9]{"
            + str(self.min_digits)
            + ","
            + str(self.max_digits)
            + r"})"
            + re.escape(self.suffix),
            value,
        )
        if match is None:
            raise RuntimeError("Digit-rule recognition/rendering disagree")
        spoken = " ".join(_DIGITS[int(c)] for c in match.group(1))
        return value[: match.start()] + self.output_prefix + spoken + self.output_suffix + value[match.end() :]


@dataclass(frozen=True)
class NormalizationProfile:
    """Immutable actions for top-level grammar spans and additive customer rules."""

    default_action: str = "normalize"
    classes: dict = field(default_factory=dict)
    rules: tuple = ()
    _identity: str = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.default_action not in ("normalize", "preserve"):
            raise ValueError("default_action must be normalize or preserve")
        actions = dict(self.classes)
        if set(actions) - CLASSES:
            raise ValueError(f"Unknown classes: {sorted(set(actions) - CLASSES)}")
        if any(v not in ("normalize", "preserve") for v in actions.values()):
            raise ValueError("Class actions must be normalize or preserve")
        rules = tuple(self.rules)
        if any(not isinstance(r, (LiteralRule, DigitRule)) for r in rules):
            raise TypeError("Rules must be LiteralRule or DigitRule")
        identities = [json.dumps({"type": type(r).__name__, **asdict(r)}, sort_keys=True) for r in rules]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate customer rules")
        object.__setattr__(self, "classes", MappingProxyType(actions))
        object.__setattr__(self, "rules", rules)
        value = {
            "default_action": self.default_action,
            "classes": actions,
            "rules": [{"type": type(r).__name__, **asdict(r)} for r in rules],
        }
        object.__setattr__(self, "_identity", hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest())

    @classmethod
    def parse(cls, value):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        value = dict(value)
        unknown = set(value) - {"default_action", "classes", "rules"}
        if unknown:
            raise ValueError(f"Unknown profile fields: {sorted(unknown)}")
        rules = []
        for config in value.pop("rules", []):
            config = dict(config)
            kind = config.pop("type", "literal")
            if kind not in ("literal", "digits"):
                raise ValueError(f"Unsupported rule type: {kind}")
            rules.append((LiteralRule if kind == "literal" else DigitRule)(**config))
        return cls(**value, rules=tuple(rules))

    @property
    def all_normalize(self):
        return self.default_action == "normalize" and all(v == "normalize" for v in self.classes.values())

    @property
    def identity(self):
        return self._identity


@dataclass(frozen=True)
class CompiledProfile:
    """Reusable profile handle; belongs to one frontend worker and pins its matcher."""

    profile: NormalizationProfile
    identity: str
    matcher: object = field(repr=False, compare=False)
    _owner: object = field(repr=False, compare=False)


class _RuleMatcher:
    """Share punctuation and literal prefixes, retaining rule IDs as outputs."""

    def __init__(self, punctuation, rules, make_dfa):
        literals = [
            (pynini.escape(rule.input), str(index))
            for index, rule in enumerate(rules)
            if isinstance(rule, LiteralRule)
        ]
        choices = [pynini.string_map(literals).optimize()] if literals else []
        choices.extend(
            pynini.cross(rule.acceptor(), str(index))
            for index, rule in enumerate(rules)
            if not isinstance(rule, LiteralRule)
        )
        # cross/delete expands stock punctuation into millions of arcs; keep its sparse NFA.
        pad = pynini.arcmap(pynini.closure(punctuation), map_type="output_epsilon")
        self.tagger = (pad + pynini.union(*choices) + pad).arcsort("ilabel")
        self.dfa = make_dfa(_dfa(self.tagger))
        self.estimated_bytes = (
            len(self.tagger.write_to_string())
            + 2 * len(self.dfa.graph.write_to_string())
            + getattr(self.dfa, "storage_bytes", 0)
            + 4096
        )

    def matching_ids(self, text):
        lattice = pynini.compose(pynini.accep(pynini.escape(text)), self.tagger)
        if lattice.start() == -1:
            raise RuntimeError("Rule recognition and ID decoding disagree")
        outputs = lattice.project("output").rmepsilon().optimize()
        return sorted({int(value) for value in outputs.paths().ostrings()})


class _DFA:
    """Lazy subset construction: visit only prefixes observed by this service."""

    def __init__(self, graph):
        self.graph = graph
        self._direct = {}
        initial = self._closure({graph.start()}) if graph.start() != -1 else frozenset()
        self.start = initial if initial else -1
        self._step = lru_cache(maxsize=8192)(self._next)
        self._final = lru_cache(maxsize=8192)(self._accepts)

    def _edges(self, state):
        if state not in self._direct:
            edges = {}
            for arc in self.graph.arcs(state):
                edges.setdefault(arc.ilabel, set()).add(arc.nextstate)
            self._direct[state] = edges
        return self._direct[state]

    def _closure(self, states):
        visited = set(states)
        pending = list(states)
        while pending:
            for target in self._edges(pending.pop()).get(0, ()):
                if target not in visited:
                    visited.add(target)
                    pending.append(target)
        return frozenset(visited)

    def advance(self, state, text):
        for label in text.encode("utf-8"):
            if state == -1 or label == 0:
                return -1
            state = self._step(state, label)
        return state

    def _next(self, state, label):
        targets = set()
        for source in state:
            targets.update(self._edges(source).get(label, ()))
        return self._closure(targets) or -1

    def _accepts(self, state):
        return any(math.isfinite(float(self.graph.final(s))) for s in state)

    def final(self, state):
        return state != -1 and self._final(state)


def _dfa(graph):
    graph = pynini.arcmap(graph.copy().project("input"), map_type="rmweight")
    return graph.connect().arcsort("ilabel")


class _LazyComponents(Mapping):
    """Default normalize-all streams do not need any per-class weighted graphs."""

    def __init__(self, path, names):
        self.path, self.names = path, tuple(names)
        self._far = None
        self._loaded = {}

    def __len__(self):
        return len(self.names)

    def __iter__(self):
        return iter(self.names)

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(name)
        if name not in self._loaded:
            if self._far is None:
                self._far = pynini.Far(str(self.path))
            self._loaded[name] = self._far[name]
        return self._loaded[name]


def _file_digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


class StreamingFrontend:
    """Compiled recognizers with mutable, worker-owned lazy transition caches."""

    def __init__(
        self,
        graph,
        components,
        punctuation,
        metadata,
        *,
        profile_cache_bytes=128 * 1024 * 1024,
        prefix_cache_bytes=64 * 1024 * 1024,
        prefix_backend="packed",
        identity=None,
        _packed_path=None,
        _graph_path=None,
    ):
        if prefix_backend not in ("packed", "legacy"):
            raise ValueError("prefix_backend must be packed or legacy")
        self.prefix_backend = prefix_backend
        self._transitions = SharedPrefixCache(prefix_cache_bytes)
        if _packed_path is not None and prefix_backend == "packed":
            self.dfa = PackedPrefixMatcher.load(_packed_path, graph_path=_graph_path, cache=self._transitions)
        else:
            graph = graph if graph is not None else pynini.Fst.read(str(_graph_path))
            self.dfa = self._make_dfa(graph)
        self.components = components
        self.punctuation = punctuation
        self.metadata = metadata
        self._owner = object()
        self._profiles = ByteLRU(profile_cache_bytes, max_entries=128)
        self._parsed_profiles = ByteLRU(min(profile_cache_bytes, 4 * 1024 * 1024), max_entries=128)
        if identity is None:
            digest = hashlib.sha256(graph.write_to_string())
            for name in sorted(components):
                digest.update(name.encode())
                digest.update(components[name].write_to_string())
            identity = digest.hexdigest()
        self.identity = identity

    def _make_dfa(self, graph):
        return PackedPrefixMatcher(graph, cache=self._transitions) if self.prefix_backend == "packed" else _DFA(graph)

    def compile_profile(self, profile=None):
        """Compile/prewarm once, then pass the returned handle to successive streams.

        Handles survive eviction. JSON/dict callers share a bounded parsed cache,
        but hot paths should retain a handle rather than rehash a large ruleset.
        """
        if isinstance(profile, CompiledProfile):
            if profile._owner is not self._owner:
                raise ValueError("Compiled profile belongs to another frontend worker")
            return profile
        if profile is not None and not isinstance(profile, NormalizationProfile):
            encoded = json.dumps(profile, sort_keys=True)
            parsed = self._parsed_profiles.get(encoded)
            if parsed is None:
                parsed = NormalizationProfile.parse(profile)
                self._parsed_profiles.put(encoded, parsed, 512 + 6 * len(encoded.encode()))
            profile = parsed
        else:
            profile = NormalizationProfile.parse(profile)
        cached = self._profiles.get(profile.identity)
        if cached is not None:
            return cached
        matcher = _RuleMatcher(self.punctuation, profile.rules, self._make_dfa) if profile.rules else None
        identity = hashlib.sha256((self.identity + profile.identity).encode()).hexdigest()
        compiled = CompiledProfile(profile, identity, matcher, self._owner)
        size = 512 + len(profile.rules) * 256 + (matcher.estimated_bytes if matcher else 0)
        return self._profiles.put(profile.identity, compiled, size)

    def profile_cache_info(self):
        return {
            "compiled": self._profiles.info(),
            "parsed": self._parsed_profiles.info(),
            "transitions": self._transitions.info(),
        }

    def clear_profile_cache(self):
        """Release cache ownership without mutating active stream/profile handles."""
        self._profiles.clear()
        self._parsed_profiles.clear()

    @classmethod
    def from_normalizer(cls, normalizer, *, on_progress=None, **options):
        if normalizer.lang != "en" or not normalizer.deterministic:
            raise ValueError("Experimental streaming currently supports deterministic English only")
        ordinary = getattr(normalizer, "_baseline_normalizer", None) or normalizer
        tagger = ordinary.tagger
        if not hasattr(tagger, "streaming_components"):
            raise ValueError("Export a frontend from an uncached ordinary source Normalizer, then load it")
        punctuation = _dfa(tagger.streaming_punctuation)
        pad = pynini.closure(pynutil.add_weight(punctuation, 2.1))
        components = {}
        for name, (graph, weight) in tagger.streaming_components.items():
            accepted = graph.copy().project("input")
            # Do not determinize weighted projections: distinct output readings
            # become expensive weighted input alternatives. Prefix recognition
            # below intentionally removes their weights before determinization.
            components[name] = (pad + pynutil.add_weight(accepted, weight) + pad).arcsort("ilabel")
            if on_progress is not None:
                on_progress(name, components[name].num_states())
        combined = pynini.union(*(graph for graph in components.values()))
        if on_progress is not None:
            on_progress("combined-lazy-frontier", combined.num_states())
        return cls(
            _dfa(combined),
            components,
            punctuation,
            {
                "schema": 1,
                "language": normalizer.lang,
                "input_case": normalizer.input_case,
                "classes": list(components),
            },
            **options,
        )

    def export(self, directory):
        directory = Path(directory)
        if directory.exists():
            raise FileExistsError(directory)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".streaming-", dir=directory.parent) as temp:
            temp = Path(temp)
            self.dfa.graph.write(str(temp / "frontend.fst"))
            packed = self.dfa if isinstance(self.dfa, PackedPrefixMatcher) else PackedPrefixMatcher(self.dfa.graph)
            packed.export(temp / "prefix.csr")
            self.punctuation.write(str(temp / "punctuation.fst"))
            with pynini.Far(str(temp / "classes.far"), mode="w") as far:
                for name in sorted(self.components):
                    far[name] = self.components[name]
            files = ("frontend.fst", "punctuation.fst", "classes.far", "prefix.csr")
            metadata = {
                **self.metadata,
                "schema": 2,
                "identity": self.identity,
                "sha256": {name: _file_digest(temp / name) for name in files},
            }
            (temp / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
            temp.rename(directory)
        return directory

    @classmethod
    def load(cls, directory, **options):
        directory = Path(directory)
        metadata = json.loads((directory / "manifest.json").read_text())
        if metadata.get("schema") not in (1, 2) or metadata.get("language") != "en":
            raise ValueError("Unsupported streaming frontend")
        if set(metadata.get("classes", [])) != CLASSES:
            raise ValueError("Incomplete streaming class registry")
        files = {"frontend.fst", "punctuation.fst", "classes.far"}
        if metadata["schema"] == 2:
            files.add("prefix.csr")
        if set(metadata.get("sha256", {})) != files:
            raise ValueError("Incomplete streaming checksums")
        for name, digest in metadata["sha256"].items():
            if _file_digest(directory / name) != digest:
                raise ValueError(f"Streaming checksum mismatch: {name}")
        return cls(
            None,
            _LazyComponents(directory / "classes.far", metadata["classes"]),
            pynini.Fst.read(str(directory / "punctuation.fst")),
            metadata,
            identity=metadata.get("identity")
            or hashlib.sha256(json.dumps(metadata["sha256"], sort_keys=True).encode()).hexdigest(),
            _packed_path=directory / "prefix.csr" if metadata["schema"] == 2 else None,
            _graph_path=directory / "frontend.fst",
            **options,
        )

    def classify(self, text):
        text = pynini.accep(pynini.escape(text))
        candidates = []
        for name, graph in self.components.items():
            lattice = pynini.compose(text, graph)
            if lattice.start() != -1:
                cost = float(pynini.shortestdistance(lattice, reverse=True)[lattice.start()])
                candidates.append((cost, name))
        if not candidates:
            raise RuntimeError("Frontend accepted a span that no component accepts")
        return min(candidates)[1]


@dataclass(frozen=True)
class StreamEmit:
    """Committed text delta and its original Python-character source offsets."""

    text: str
    raw: str
    start: int
    end: int
    kind: str
    semiotic_class: str | None
    reason: str
    profile_id: str


@dataclass(frozen=True)
class _Word:
    leading: str
    text: str
    start: int
    end: int


class PendingTextOverflow(BufferError):
    """Terminal resource error; partial_emits contains only fully committed spans."""

    def __init__(self, emits):
        super().__init__("Uncommitted text exceeds max_pending_chars; no partial entity was emitted")
        self.partial_emits = tuple(emits)


class NormalizationStream:
    """Incremental lexical carry and maximal grammar-span commitment; session-local."""

    def __init__(
        self, normalizer, frontend, profile=None, *, punct_post_process=True, max_pending_chars=16384, on_emit=None
    ):
        self.normalizer = normalizer
        self.frontend = frontend
        self._compiled_profile = frontend.compile_profile(profile)
        self.profile = self._compiled_profile.profile
        if (
            normalizer.lang != frontend.metadata["language"]
            or normalizer.input_case != frontend.metadata["input_case"]
        ):
            raise ValueError("Normalizer and streaming frontend language/case differ")
        if not isinstance(max_pending_chars, int) or max_pending_chars < 1:
            raise ValueError("max_pending_chars must be positive")
        self.punct_post_process = punct_post_process
        self.max_pending_chars = max_pending_chars
        self.on_emit = on_emit
        self._profile_id = self._compiled_profile.identity
        matcher = self._compiled_profile.matcher
        self._recognizers = (frontend.dfa, matcher.dfa) if matcher is not None else (frontend.dfa,)
        self._carry = ""
        self._offset = 0
        self._pending = []
        self._pending_chars = 0
        self._emitted = False
        self._finished = False
        self._failed = False
        self._reset_match()

    def _reset_match(self):
        self._states = [r.start for r in self._recognizers]
        self._best_grammar_count = 0
        self._best_rule_count = 0
        self._best_rules = []

    def push_text(self, delta):
        if self._finished or self._failed:
            raise RuntimeError("Cannot push after finish() or a terminal overflow")
        if not isinstance(delta, str):
            raise TypeError("push_text expects decoded text, not bytes or tokens")
        self._carry += delta
        emits = []
        try:
            while match := _WORD.match(self._carry):
                self._word(match, emits)
            if len(self._carry) + self._pending_chars > self.max_pending_chars:
                raise PendingTextOverflow(emits)
        except PendingTextOverflow:
            self._failed = True
            raise
        return emits

    def _word(self, match, emits):
        end = match.end()
        word = _Word(match[1], match[2], self._offset + len(match[1]), self._offset + end)
        self._carry = self._carry[end:]
        self._offset += end
        self._append(word, emits)

    def _append(self, word, emits):
        self._pending.append(word)
        self._pending_chars += len(word.leading) + len(word.text)
        if self._pending_chars > self.max_pending_chars:
            raise PendingTextOverflow(emits)
        states = [r.advance(state, word.text) for r, state in zip(self._recognizers, self._states)]
        accepted = [r.final(state) for r, state in zip(self._recognizers, states)]
        if accepted[0]:
            self._best_grammar_count = len(self._pending)
        if len(accepted) > 1 and accepted[1]:
            self._best_rule_count = len(self._pending)
            raw = " ".join(item.text for item in self._pending)
            self._best_rules = self._compiled_profile.matcher.matching_ids(raw)
        self._states = [r.advance(state, " ") for r, state in zip(self._recognizers, states)]
        # A completed customer rule overrides stock analysis, but waits for a
        # possible longer CUSTOMER rule. A longer stock entity cannot erase it.
        customer_closed = self._best_rule_count and all(state == -1 for state in self._states[1:])
        if customer_closed or all(state == -1 for state in self._states):
            self._release(emits, reason="closed")

    def _release(self, emits, *, reason):
        count = self._best_rule_count or self._best_grammar_count or 1
        selected, remaining = self._pending[:count], self._pending[count:]
        rule = None
        if self._best_rule_count:
            index = max(self._best_rules, key=lambda i: (self.profile.rules[i].priority, -i))
            rule = self.profile.rules[index]
        grammar = bool(self._best_grammar_count)
        raw = selected[0].text + "".join(w.leading + w.text for w in selected[1:])
        semiotic_class = None
        if rule is not None:
            output = rule.render(raw)
            kind = "customer-preserve" if isinstance(rule, LiteralRule) and rule.action == "preserve" else "customer"
        elif grammar:
            if self.profile.all_normalize:
                action = "normalize"
            else:
                semiotic_class = self.frontend.classify(_canonical(raw))
                action = self.profile.classes.get(semiotic_class, self.profile.default_action)
            if action == "preserve":
                output, kind = raw, "preserve"
            else:
                output = self.normalizer.normalize(raw, punct_post_process=self.punct_post_process)
                kind = "normalized"
        elif self.profile.all_normalize:
            # Stock tokenization can find entities INSIDE an unmatched word
            # (for example 20-30 or 1!hello). No class-span match is not proof
            # that the committed source is safe to pass through unchanged.
            output = self.normalizer.normalize(raw, punct_post_process=self.punct_post_process)
            kind = "normalized-fallback"
        else:
            output = normalize_aligned(
                self.normalizer, raw, self.profile, self.frontend, punct_post_process=self.punct_post_process
            )
            kind = "aligned-fallback"
        separator = " " if self._emitted and selected[0].leading else ""
        emit = StreamEmit(
            separator + output,
            raw,
            selected[0].start,
            selected[-1].end,
            kind,
            semiotic_class,
            reason,
            self._profile_id,
        )
        emits.append(emit)
        if self.on_emit is not None:
            self.on_emit(emit)
        self._emitted = True
        self._pending = []
        self._pending_chars = 0
        self._reset_match()
        for word in remaining:
            self._append(word, emits)

    def finish(self):
        if self._failed:
            raise RuntimeError("Stream failed with a terminal overflow")
        if self._finished:
            return []
        emits = []
        while match := _WORD.match(self._carry):
            self._word(match, emits)
        if match := _LAST_WORD.match(self._carry):
            self._word(match, emits)
        while self._pending:
            self._release(emits, reason="eos")
        self._carry = ""
        self._finished = True
        return emits
