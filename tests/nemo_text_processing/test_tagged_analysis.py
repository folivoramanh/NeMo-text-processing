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

"""Tagged IR and mixed-token policy: pytest --cpu PATH --junitxml=tests.xml.

Reuses the self-contained English fixtures, not private benchmark artifacts.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pynini
import pytest

from nemo_text_processing.text_normalization.analysis import SourceAlignmentError, align
from nemo_text_processing.text_normalization.normalize import Normalizer
from tests.nemo_text_processing.test_streaming import resources, source, streamed

pytestmark = [pytest.mark.unit, pytest.mark.run_only_on("CPU")]

TEXTS = [
    "Hello there.",
    "12 kg per hour.",
    "We met on May 21st 2024 at 12:30.",
    "I paid $5 million today.",
    "St. Louis",
    "1!hello",
    "20-30 minutes",
    "$150-$200",
    "111st",
    "caf\u00e9 42",
    "1234567890123",
    "[21st]",
]


@pytest.mark.parametrize("text", TEXTS)
def test_direct_tags_and_reusable_analysis_match_compatible_pipeline(resources, text):
    normalizer, _ = resources
    normalizer.fast_path = False
    expected = normalizer.normalize(text, punct_post_process=True)
    normalizer.fast_path = True
    assert normalizer.normalize(text, punct_post_process=True) == expected
    analysis = normalizer.analyze(text)
    assert normalizer.verbalize_analysis(analysis) == expected
    with pytest.raises(TypeError):
        analysis.fields[0]["tokens"]["changed"] = True


def test_direct_tags_skip_the_instance_parser(resources, monkeypatch):
    normalizer, _ = resources
    normalizer.fast_path = True
    monkeypatch.setattr(normalizer.parser, "parse", Mock(side_effect=AssertionError("reparsed selected tags")))
    assert normalizer.normalize("Hello there.", punct_post_process=True) == "Hello there."


def test_bundle_and_lookahead_composition_accept_fsts_without_mutating_them(resources):
    normalizer, _ = resources
    text = pynini.accep("42")
    original = text.write_to_string()
    lattice = normalizer._compose_graph(normalizer.tagger, text)
    assert normalizer.select_tag(lattice) == normalizer.select_tag(normalizer._compose_graph(normalizer.tagger, "42"))
    assert text.write_to_string() == original


@pytest.mark.parametrize("text", ["1!hello", "20-30", "  caf\u00e9 42!  ", "$150-$200", "  caf\u00e9  "])
def test_alignment_preserves_source_and_complete_tag_groups(resources, text):
    normalizer, _ = resources
    analysis = normalizer.analyze(text)
    spans = align(normalizer, analysis)
    cursor, parts = 0, []
    for span in spans:
        assert cursor <= span.start < span.end <= len(text)
        assert text[span.start : span.end] == span.raw
        parts.extend([text[cursor : span.start], span.raw])
        cursor = span.end
    parts.append(text[cursor:])
    assert "".join(parts) == text
    assert sum(len(span.fields) for span in spans) == len(analysis.fields)


@pytest.mark.parametrize(
    "text,profile,expected",
    [
        ("1!hello", {"classes": {"ordinal": "preserve"}}, "one!hello"),
        ("20-30 minutes", {"classes": {"ordinal": "preserve"}}, "twenty-thirty minutes"),
        ("1!hello", {"default_action": "preserve", "classes": {"time": "normalize"}}, "1!hello"),
        (
            "20-30 minutes at 12:30.",
            {"default_action": "preserve", "classes": {"time": "normalize"}},
            "20-30 minutes at twelve thirty.",
        ),
    ],
)
def test_mixed_tokens_follow_the_selected_class_policy(resources, text, profile, expected):
    assert streamed(resources, text, profile, cuts=range(1, len(text))) == expected


def test_analysis_rejects_another_or_changed_normalizer(resources):
    normalizer, _ = resources
    analysis = normalizer.analyze("42")
    with pytest.raises(ValueError, match="another or changed"):
        analysis.validate(object())
    previous = normalizer.post_processor
    try:
        normalizer.post_processor = object()
        with pytest.raises(ValueError, match="another or changed"):
            normalizer.verbalize_analysis(analysis)
    finally:
        normalizer.post_processor = previous


def test_source_alignment_rejects_two_equal_granularity_partitions():
    first, second = 'tokens { cardinal { integer: "one" } }', 'tokens { name: "a" }'
    mappings = [("x", first), ("xy", first), ("yz", second), ("z", second), ("xyz", f"{first} {second}")]
    normalizer = Normalizer.__new__(Normalizer)
    normalizer.tagger = SimpleNamespace(fst=pynini.string_map(mappings))
    normalizer.cardinal_renderer = None
    analysis = normalizer.analyze("xyz")
    with pytest.raises(SourceAlignmentError, match="Ambiguous source boundaries"):
        align(normalizer, analysis)
