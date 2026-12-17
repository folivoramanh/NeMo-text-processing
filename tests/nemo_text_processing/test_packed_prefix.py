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

"""Packed NFA contracts: pytest --cpu PATH --junitxml=tests.xml; no full grammar."""

import itertools
import json
import struct

import pynini
import pytest

from nemo_text_processing.text_normalization.prefix import PackedPrefixMatcher, SharedPrefixCache
from nemo_text_processing.text_normalization.runtime_cache import ByteLRU
from nemo_text_processing.text_normalization.streaming import StreamingFrontend
from tests.nemo_text_processing.test_streaming import source, streamed

pytestmark = [pytest.mark.unit, pytest.mark.run_only_on("CPU")]

WORDS = ["a", "ab", "a b", "bca", "caf\u00e9 bleu", "21st", "red fox", "xy", "xyxy"]


def graph():
    return pynini.union(*(pynini.accep(pynini.escape(word)) for word in WORDS))


@pytest.mark.parametrize("mapped", [False, True])
def test_packed_and_mapped_match_the_independent_finite_language(mapped, tmp_path):
    matcher = PackedPrefixMatcher(graph())
    if mapped:
        matcher.export(tmp_path / "prefix.csr")
        graph().write(str(tmp_path / "frontend.fst"))
        matcher = PackedPrefixMatcher.load(
            tmp_path / "prefix.csr",
            graph_path=tmp_path / "frontend.fst",
        )
        assert matcher._graph is None
        assert matcher._labels.readonly
    samples = {*WORDS, "", "red fo", "caf\u00e9", "a ", "\x00", "red foxx", "xyxyxy"}
    samples.update("".join(chars) for n in range(4) for chars in itertools.product("abc ", repeat=n))
    for text in samples:
        state = matcher.advance(matcher.start, text)
        assert matcher.final(state) == (text in WORDS), repr(text)
        assert (state != -1) == any(word.startswith(text) for word in WORDS), repr(text)


@pytest.mark.parametrize("cache_type", [ByteLRU, SharedPrefixCache])
def test_shared_cache_eviction_cannot_invalidate_live_subsets(cache_type):
    cache = cache_type(1024, max_entries=3)
    first = PackedPrefixMatcher(graph(), cache=cache)
    second = PackedPrefixMatcher(pynini.accep("another"), cache=cache)
    pending = first.advance(first.start, "red ")
    for word in WORDS * 3:
        first.advance(first.start, word)
        second.advance(second.start, word)
    assert first.final(first.advance(pending, "fox"))
    assert cache.info()["evictions"] > 0
    assert cache.info()["estimated_bytes"] <= 1024
    left = PackedPrefixMatcher(pynini.accep("a"), cache=cache)
    right = PackedPrefixMatcher(pynini.accep("ab"), cache=cache)
    assert left.final(left.advance(left.start, "a"))
    assert not right.final(right.advance(right.start, "a"))


def test_frontier_payloads_are_retained_and_charged_once_across_edges():
    cache = SharedPrefixCache(6000)
    owner, source = object(), b"x" * 4096
    first, second = b"abcd", bytes(bytearray(b"abcd"))
    left, right = (owner, source, 1), (owner, source, 2)
    for key, value in ((left, first), (right, second)):
        cache.put(key, value, 256 + len(source) + len(value))
    assert cache.get(left) is cache.get(right)
    assert cache.info()["entries"] == 2
    assert cache.info()["payload_bytes"] == 4100
    assert cache.info()["estimated_bytes"] <= 6000


def test_eviction_releases_payload_ownership_and_oversize_does_not_flush_hot_entries():
    cache = SharedPrefixCache(8000, max_entries=1)
    owner, first, second = object(), b"x" * 4096, b"y" * 4096
    cache.put((owner, first, 1), b"abcd", 256 + len(first) + 4)
    cache.put((owner, second, 1), -1, 256 + len(second))
    assert cache.info()["shared_payloads"] == 1
    assert cache.info()["payload_bytes"] == 4096
    assert cache.info()["evictions"] == 1
    cache.put((owner, b"z" * 9000, 1), False, 256 + 9000)
    assert cache.get((owner, second, 1)) == -1
    cache.clear()
    assert cache.info()["estimated_bytes"] == cache.info()["payload_bytes"] == 0


def test_epsilon_cycle_empty_acceptance_and_empty_language():
    cycle = pynini.Fst()
    begin, end = cycle.add_state(), cycle.add_state()
    cycle.set_start(begin)
    cycle.set_final(end)
    cycle.add_arc(begin, pynini.Arc(0, 0, pynini.Weight.one("tropical"), begin))
    cycle.add_arc(begin, pynini.Arc(ord("a"), ord("a"), pynini.Weight.one("tropical"), end))
    matcher = PackedPrefixMatcher(cycle)
    assert matcher.final(matcher.advance(matcher.start, "a"))
    assert not matcher.final(matcher.start)
    accepts_empty = PackedPrefixMatcher(pynini.accep(""))
    assert accepts_empty.final(accepts_empty.start)
    empty = PackedPrefixMatcher(pynini.Fst())
    assert empty.start == -1
    assert not empty.final(empty.advance(empty.start, "a"))


@pytest.mark.parametrize("payload", [b"", b"bad", struct.pack("<8sQQq", b"TNCSR001", 2**40, 1, 0)])
def test_invalid_mapped_headers_are_rejected(payload, tmp_path):
    path = tmp_path / "bad.csr"
    path.write_bytes(payload)
    with pytest.raises(ValueError):
        PackedPrefixMatcher.load(path, graph_path=tmp_path / "unused.fst")


def test_frontend_roundtrip_is_lazy_and_reads_legacy_without_unchecked_csr(source, tmp_path):
    normalizer, front, _ = source
    path = front.export(tmp_path / "frontend")
    loaded = StreamingFrontend.load(path)
    assert loaded.dfa._graph is None
    assert loaded.components._loaded == {}
    assert streamed((normalizer, loaded), "May 5.") == "may fifth."
    assert loaded.components._loaded == {}
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["schema"] = 1
    manifest.pop("identity")
    manifest["sha256"].pop("prefix.csr")
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "prefix.csr").write_bytes(b"must not be read without a manifest checksum")
    legacy = StreamingFrontend.load(path)
    assert streamed((normalizer, legacy), "May 5.") == "may fifth."
