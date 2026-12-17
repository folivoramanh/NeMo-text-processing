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

"""Compact prefix NFA with mmap-shareable graph storage and byte-bounded caches."""

import math
import mmap
import struct
import sys
from array import array
from bisect import bisect_left

import pynini

from nemo_text_processing.text_normalization.runtime_cache import ByteLRU

_HEADER = struct.Struct("<8sQQq")
_MAGIC = b"TNCSR001"


class SharedPrefixCache(ByteLRU):
    """Charge shared immutable frontier payloads once, rather than per edge."""

    def __init__(self, max_bytes, max_entries=32768):
        super().__init__(max_bytes, max_entries)
        self._payloads = {}
        self._payload_bytes = 0

    def _retain(self, value):
        if not isinstance(value, bytes):
            return value
        item = self._payloads.get(value)
        if item is None:
            item = [value, 0]
            self._payloads[value] = item
            self.bytes += len(value) + 256
            self._payload_bytes += len(value)
        item[1] += 1
        return item[0]

    def _release(self, value):
        if isinstance(value, bytes):
            item = self._payloads[value]
            item[1] -= 1
            if not item[1]:
                del self._payloads[value]
                self.bytes -= len(value) + 256
                self._payload_bytes -= len(value)

    def _remove(self, key, item):
        value, size = item
        self.bytes -= size
        self._release(key[1])
        self._release(value)

    def put(self, key, value, size):
        if not isinstance(size, int) or size < 0:
            raise ValueError("Entry size must be a nonnegative integer")
        previous = self._items.pop(key, None)
        if previous is not None:
            self._remove(key, previous)
        if not self.max_entries or not self.max_bytes:
            return value
        payloads = {item for item in (key[1], value) if isinstance(item, bytes)}
        base_size = size - len(key[1]) - (len(value) if isinstance(value, bytes) else 0)
        if base_size < 0:
            raise ValueError("Prefix entry estimate does not include its payloads")
        if base_size + sum(len(item) + 256 for item in payloads) > self.max_bytes:
            return value

        def needed():
            return base_size + sum(len(item) + 256 for item in payloads if item not in self._payloads)

        while self._items and (self.bytes + needed() > self.max_bytes or len(self._items) >= self.max_entries):
            old_key, old_item = self._items.popitem(last=False)
            self._remove(old_key, old_item)
            self.evictions += 1
        if self.bytes + needed() <= self.max_bytes:
            source, value = self._retain(key[1]), self._retain(value)
            self._items[(key[0], source, key[2])] = (value, base_size)
            self.bytes += base_size
        return value

    def clear(self):
        super().clear()
        self._payloads.clear()
        self._payload_bytes = 0

    def info(self):
        return {
            **super().info(),
            "shared_payloads": len(self._payloads),
            "payload_bytes": self._payload_bytes,
        }


class PackedPrefixMatcher:
    """Lazy subsets as packed uint32 vectors, not Python sets retained per edge.

    CSR graph arrays can be shared read-only by OS mmap. Active stream subsets
    remain self-contained bytes, so cache eviction cannot invalidate a stream.
    Several recognizers may share one worker-owned transition budget.
    """

    def __init__(self, graph, *, cache=None):
        self._graph = graph
        self._graph_path = None
        self._mapped = None
        offsets, labels, targets = array("I", [0]), array("I"), array("I")
        finals = bytearray(graph.num_states())
        for state in graph.states():
            finals[state] = math.isfinite(float(graph.final(state)))
            for label, target in sorted((arc.ilabel, arc.nextstate) for arc in graph.arcs(state)):
                labels.append(label)
                targets.append(target)
            offsets.append(len(labels))
        self._offsets, self._labels, self._targets, self._finals = offsets, labels, targets, finals
        self._initialize(graph.start(), cache)

    def _initialize(self, start, cache):
        self._cache = cache if cache is not None else SharedPrefixCache(64 * 1024 * 1024)
        self._identity = object()
        self.start = self._closure({start}) if start != -1 else -1

    @property
    def graph(self):
        if self._graph is None:
            self._graph = pynini.Fst.read(str(self._graph_path))
        return self._graph

    @property
    def storage_bytes(self):
        return 4 * (len(self._offsets) + len(self._labels) + len(self._targets)) + len(self._finals)

    def _closure(self, states):
        visited, pending = set(states), list(states)
        while pending:
            source = pending.pop()
            for index in range(self._offsets[source], self._offsets[source + 1]):
                if self._labels[index] != 0:
                    break
                target = self._targets[index]
                if target not in visited:
                    visited.add(target)
                    pending.append(target)
        return array("I", sorted(visited)).tobytes() if visited else -1

    def _next(self, state, label):
        targets = set()
        for source in memoryview(state).cast("I"):
            end = self._offsets[source + 1]
            index = bisect_left(self._labels, label, self._offsets[source], end)
            while index < end and self._labels[index] == label:
                targets.add(self._targets[index])
                index += 1
        return self._closure(targets)

    def advance(self, state, text):
        for label in text.encode("utf-8"):
            if state == -1 or label == 0:
                return -1
            key = (self._identity, state, label)
            result = self._cache.get(key)
            if result is None:
                result = self._next(state, label)
                size = 256 + len(state) + (len(result) if result != -1 else 0)
                result = self._cache.put(key, result, size)
            state = result
        return state

    def final(self, state):
        if state == -1:
            return False
        key = (self._identity, state, "final")
        result = self._cache.get(key)
        if result is None:
            result = any(self._finals[source] for source in memoryview(state).cast("I"))
            self._cache.put(key, result, 256 + len(state))
        return result

    def export(self, path):
        if sys.byteorder != "little" or array("I").itemsize != 4:
            raise ValueError("Packed prefix export requires little-endian uint32")
        with open(path, "wb") as stream:
            start = self.graph.start()
            stream.write(_HEADER.pack(_MAGIC, len(self._finals), len(self._labels), start))
            for values in (self._offsets, self._labels, self._targets, self._finals):
                stream.write(bytes(values) if isinstance(values, bytearray) else memoryview(values).cast("B"))

    @classmethod
    def load(cls, path, *, graph_path, cache=None):
        if sys.byteorder != "little" or array("I").itemsize != 4:
            raise ValueError("Packed prefix loading requires little-endian uint32")
        with open(path, "rb") as stream:
            mapped = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        if len(mapped) < _HEADER.size:
            mapped.close()
            raise ValueError("Truncated prefix header")
        magic, states, arcs, start = _HEADER.unpack_from(mapped)
        expected = _HEADER.size + (states + 1 + 2 * arcs) * 4 + states
        if magic != _MAGIC or len(mapped) != expected or not (-1 <= start < states):
            mapped.close()
            raise ValueError("Invalid packed prefix graph")
        value = cls.__new__(cls)
        value._graph, value._graph_path, value._mapped = None, graph_path, mapped
        view, offset = memoryview(mapped), _HEADER.size
        value._offsets = view[offset : offset + (states + 1) * 4].cast("I")
        offset += (states + 1) * 4
        value._labels = view[offset : offset + arcs * 4].cast("I")
        offset += arcs * 4
        value._targets = view[offset : offset + arcs * 4].cast("I")
        offset += arcs * 4
        value._finals = view[offset:]
        if (
            value._offsets[0] != 0
            or value._offsets[-1] != arcs
            or any(left > right for left, right in zip(value._offsets, value._offsets[1:]))
            or any(target >= states for target in value._targets)
            or any(final > 1 for final in value._finals)
        ):
            raise ValueError("Invalid packed prefix offsets or targets")
        for state in range(states):
            begin, end = value._offsets[state : state + 2]
            if any(value._labels[i] > value._labels[i + 1] for i in range(begin, end - 1)):
                raise ValueError("Packed prefix labels must be sorted")
        value._initialize(start, cache)
        return value
