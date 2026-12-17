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

"""Self-contained streaming contracts and independently specified profile outputs.

    pytest --cpu tests/nemo_text_processing/test_streaming.py --junitxml=tests.xml

Builds isolated English grammars once under pytest's temporary directory. It
does not require a developer's cache, benchmark corpus, TTS service or GPU.
"""
from __future__ import annotations

import json

import pytest

from nemo_text_processing.text_normalization.lookahead import LookaheadTagger, export_lookahead_tagger
from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.streaming import (
    DigitRule,
    LiteralRule,
    NormalizationProfile,
    PendingTextOverflow,
    StreamingFrontend,
)

from tests.nemo_text_processing.streaming_cases import CASES, PROFILES

pytestmark = [pytest.mark.unit, pytest.mark.run_only_on("CPU")]


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    directory = tmp_path_factory.mktemp("streaming-source")
    normalizer = Normalizer(input_case="cased", lang="en", cache_dir=str(directory))
    return normalizer, StreamingFrontend.from_normalizer(normalizer), directory


@pytest.fixture(scope="module", params=["ordinary", "lookahead", "raw"])
def resources(request, source, tmp_path_factory):
    normalizer, frontend, directory = source
    if request.param == "ordinary":
        return normalizer, frontend
    if request.param == "raw":
        return Normalizer(input_case="cased", lang="en", cache_dir=str(directory), defer_cardinal=True), frontend
    lookahead = tmp_path_factory.mktemp("streaming-lookahead") / "tagger"
    try:
        export_lookahead_tagger(normalizer.tagger.fst, lookahead, language="en", input_case="cased", mode="tn")
    except RuntimeError as error:
        if "fstconvert is required" in str(error) or "Unknown FST type ilabel_lookahead" in str(error):
            pytest.skip("OpenFst lookahead plugin is not installed")
        raise
    optimized = Normalizer(input_case="cased", lang="en", cache_dir=str(directory))
    optimized.tagger = LookaheadTagger(lookahead, language="en", input_case="cased", mode="tn")
    return optimized, frontend


def streamed(resources, text, profile=None, cuts=None):
    normalizer, frontend = resources
    stream = normalizer.stream(profile, frontend=frontend)
    boundaries = [0, *(cuts or []), len(text)]
    emits = []
    for begin, end in zip(boundaries, boundaries[1:]):
        emits.extend(stream.push_text(text[begin:end]))
    emits.extend(stream.finish())
    assert all(text[e.start : e.end] == e.raw for e in emits)
    return "".join(e.text for e in emits)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("We met on May 5 2024.", "We met on may fifth twenty twenty four."),
        ("St. Louis is our destination.", "Saint Louis is our destination."),
        ("I paid $5 million today.", "I paid five million dollars today."),
        ("The weight is 12 kg per hour.", "The weight is twelve kilograms per hour."),
    ],
)
def test_context_and_every_split(resources, text, expected):
    assert streamed(resources, text) == expected
    assert streamed(resources, text, cuts=range(1, len(text))) == expected
    for split in range(1, len(text)):
        assert streamed(resources, text, cuts=[split]) == expected


def test_plain_text_releases_before_eos(resources):
    normalizer, frontend = resources
    stream = normalizer.stream(frontend=frontend)
    # An unpunctuated word can start NeMo's spaced "word / word" electronic
    # grammar. A closed exclamation cannot extend through the word boundary.
    assert "".join(e.text for e in stream.push_text("Hello! ")) == "Hello!"
    assert stream.finish() == []


@pytest.mark.parametrize(
    "text,expected",
    [
        ("20-30 minutes", "twenty-thirty minutes"),
        ("1!hello", "one!hello"),
    ],
)
def test_unmatched_word_is_not_assumed_plain(resources, text, expected):
    normalizer, _ = resources
    assert normalizer.normalize(text, punct_post_process=True) == expected
    assert streamed(resources, text, cuts=range(1, len(text))) == expected


@pytest.mark.parametrize(
    "profile",
    [
        {"classes": {"ordinal": "preserve"}},
        {"default_action": "preserve", "classes": {"date": "normalize", "time": "normalize"}},
    ],
)
def test_ordinal_policy_keeps_date_helper(resources, profile):
    text = "The 21st meeting is on May 21st 2024 at 12:30."
    expected = "The 21st meeting is on may twenty first twenty twenty four at twelve thirty."
    assert streamed(resources, text, profile) == expected
    assert streamed(resources, text, profile, cuts=range(1, len(text))) == expected


def test_selected_classes_preserve_numbers(resources):
    profile = {"default_action": "preserve", "classes": {"time": "normalize"}}
    assert streamed(resources, "We have 42 at 12:30.", profile) == "We have 42 at twelve thirty."


def test_class_policy_follows_grammar_not_a_suffix_heuristic(resources):
    normalizer, _ = resources
    assert "ordinal {" not in normalizer.select_tag(normalizer.find_tags("111st"))
    profile = {"classes": {"ordinal": "preserve"}}
    assert streamed(resources, "111th", profile) == "111th"
    assert streamed(resources, "111st", profile) == "one one one st"
    protect = NormalizationProfile(rules=(LiteralRule("111st", action="preserve"),))
    assert streamed(resources, "111st", protect) == "111st"


def test_additive_literals_and_longest_match(resources):
    profile = NormalizationProfile(
        rules=(
            LiteralRule("red fox", "product alpha"),
            LiteralRule("red fox pro", "product beta"),
        )
    )
    text = "red fox pro and red fox with Dr. Smith."
    expected = "product beta and product alpha with doctor Smith."
    for split in range(len(text) + 1):
        assert streamed(resources, text, profile, cuts=[split]) == expected


def test_protected_span_is_not_renormalized(resources):
    profile = NormalizationProfile(rules=(LiteralRule("Model 21st", action="preserve"),))
    assert streamed(resources, "Use Model 21st on May 5.", profile) == "Use Model 21st on may fifth."
    assert streamed(resources, "Use Model  21st on May 5.", profile) == "Use Model  21st on may fifth."


def test_customer_override_is_not_erased_by_a_longer_stock_entity(resources):
    profile = NormalizationProfile(rules=(LiteralRule("St.", "Street"),))
    text = "St. Louis is ready."
    for split in range(len(text) + 1):
        assert streamed(resources, text, profile, cuts=[split]) == "Street Louis is ready."


def test_customer_digit_renderer(resources):
    profile = NormalizationProfile(rules=(DigitRule("Case #", "case number "),))
    text = "Case #007 is on May 5."
    expected = "case number zero zero seven is on may fifth."
    assert streamed(resources, text, profile, cuts=range(1, len(text))) == expected


def test_profile_is_frozen_and_streams_are_isolated(resources):
    normalizer, frontend = resources
    actions = {"ordinal": "preserve"}
    profile = NormalizationProfile(classes=actions)
    first = normalizer.stream(profile, frontend=frontend)
    second = normalizer.stream(frontend=frontend)
    actions["ordinal"] = "normalize"
    a = first.push_text("21st ")
    b = second.push_text("21st ")
    a += first.finish()
    b += second.finish()
    assert "".join(e.text for e in a) == "21st"
    assert "".join(e.text for e in b) == "twenty first"
    assert a[0].profile_id != b[0].profile_id


def test_unicode_offsets_and_chunk_boundaries(resources):
    text = "Meet caf\u00e9 on May 5."
    assert streamed(resources, text, cuts=range(1, len(text))) == "Meet caf\u00e9 on may fifth."


def test_eos_and_overflow_are_explicit(resources):
    normalizer, frontend = resources
    stream = normalizer.stream(frontend=frontend)
    stream.push_text("May ")
    assert "".join(e.text for e in stream.finish()) == "May"
    assert stream.finish() == []
    with pytest.raises(RuntimeError):
        stream.push_text("5")
    stream = normalizer.stream(frontend=frontend, max_pending_chars=8)
    with pytest.raises(BufferError):
        stream.push_text("May 1234567")
    with pytest.raises(RuntimeError):
        stream.finish()


def test_packet_size_is_not_pending_limit_and_overflow_retains_commits(resources):
    normalizer, frontend = resources
    stream = normalizer.stream(frontend=frontend, max_pending_chars=16)
    emits = stream.push_text("Hello! " * 100) + stream.finish()
    assert "".join(e.text for e in emits) == " ".join(["Hello!"] * 100)
    stream = normalizer.stream(frontend=frontend, max_pending_chars=16)
    with pytest.raises(BufferError) as caught:
        stream.push_text("Hello! May " + "9" * 20)
    assert "".join(e.text for e in caught.value.partial_emits) == "Hello!"


def test_dense_units_do_not_have_a_120_character_cut(resources):
    normalizer, _ = resources
    text = ("12 kg, " * 32).rstrip(", ") + "."
    assert len(text) > 120
    assert streamed(resources, text) == normalizer.normalize(text, punct_post_process=True)


@pytest.mark.parametrize(
    "value",
    [
        {"classes": {"ordinals": "preserve"}},
        {"classes": {"ordinal": "drop"}},
        {"unknown": True},
        {"rules": [{"type": "python", "code": "pass"}]},
    ],
)
def test_invalid_profiles_are_rejected(value):
    with pytest.raises((ValueError, TypeError)):
        NormalizationProfile.parse(value)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_profile_goldens_across_engines(resources, case):
    profile = PROFILES[case["profile"]]
    assert streamed(resources, case["text"], profile) == case["expected"]
    assert streamed(resources, case["text"], profile, cuts=range(1, len(case["text"]))) == case["expected"]


def test_customer_priority_then_declaration_order(resources):
    profile = NormalizationProfile(
        rules=(
            LiteralRule("red fox", "first", priority=1),
            LiteralRule("red fox", "second", priority=2),
            LiteralRule("red fox", "third", priority=2),
            LiteralRule("red fox pro", "longest", priority=-1),
        )
    )
    assert streamed(resources, "red fox", profile) == "second"
    assert streamed(resources, "red fox pro", profile) == "longest"


def test_callback_and_overflow_report_the_same_committed_objects(resources):
    normalizer, frontend = resources
    received = []
    stream = normalizer.stream(frontend=frontend, on_emit=received.append, max_pending_chars=16)
    with pytest.raises(PendingTextOverflow) as caught:
        stream.push_text("Hello! May " + "9" * 20)
    assert list(caught.value.partial_emits) == received
    assert "".join(emit.text for emit in received) == "Hello!"


def test_frontend_roundtrip_and_integrity(source, tmp_path):
    normalizer, frontend, _ = source
    directory = frontend.export(tmp_path / "frontend")
    loaded = StreamingFrontend.load(directory)
    assert streamed((normalizer, loaded), "We met on May 5.") == "We met on may fifth."
    stream = normalizer.stream(frontend=directory)
    assert "".join(emit.text for emit in stream.push_text("May 5.") + stream.finish()) == "may fifth."
    with pytest.raises(FileExistsError):
        frontend.export(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert set(manifest["sha256"]) == {"frontend.fst", "classes.far", "punctuation.fst", "prefix.csr"}
    assert manifest["schema"] == 2
    (directory / "frontend.fst").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        StreamingFrontend.load(directory)


def test_cached_normalizer_requires_a_prepared_frontend(source):
    _, frontend, directory = source
    normalizer = Normalizer(input_case="cased", lang="en", cache_dir=str(directory))
    with pytest.raises(ValueError, match="uncached ordinary"):
        normalizer.stream()
    assert streamed((normalizer, frontend), "At 12:30.") == "At twelve thirty."


def test_profile_reference_is_explicitly_a_policy_reference(source):
    normalizer, frontend, _ = source
    text = "The 21st meeting is on May 21st 2024."
    assert normalizer.normalize_profile(text) == normalizer.normalize(text, punct_post_process=True)
    profile = {"classes": {"ordinal": "preserve"}}
    assert normalizer.normalize_profile(text, profile, frontend=frontend) == (
        "The 21st meeting is on may twenty first twenty twenty four."
    )


@pytest.mark.parametrize("resources", ["raw"], indirect=True)
def test_exported_runtime_uses_the_same_profile_policy(source, resources, tmp_path):
    normalizer, _ = resources
    _, frontend, _ = source
    directory = normalizer.export_runtime(tmp_path / "runtime", lookahead=False)
    loaded = Normalizer(input_case="cased", lang="en", runtime_dir=directory)
    profile = {"default_action": "preserve", "classes": {"time": "normalize"}}
    assert streamed((loaded, frontend), "We have 42 at 12:30.", profile) == "We have 42 at twelve thirty."
