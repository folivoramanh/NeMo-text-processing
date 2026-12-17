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

"""Runtime lifecycle contracts: pytest --cpu PATH --junitxml=tests.xml.

Uses small independent grammars; the existing streaming suite covers real NeMo.
"""

from types import SimpleNamespace

import pynini
import pytest

from nemo_text_processing.text_normalization.en.taggers.punctuation import PunctuationFst
from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.runtime_cache import ByteLRU
from nemo_text_processing.text_normalization.streaming import (
    DigitRule,
    LiteralRule,
    NormalizationProfile,
    NormalizationStream,
    StreamingFrontend,
)

pytestmark = [pytest.mark.unit, pytest.mark.run_only_on("CPU")]


def frontend(cache_bytes=128 * 1024 * 1024):
    components = {"ordinal": pynini.accep("21st"), "date": pynini.accep("May 5")}
    return StreamingFrontend(
        pynini.union(*components.values()),
        components,
        pynini.union(*(pynini.accep(pynini.escape(c)) for c in "!?.(),[]")),
        {"language": "en", "input_case": "cased"},
        profile_cache_bytes=cache_bytes,
    )


def render(front, text, profile=None):
    normalizer = SimpleNamespace(lang="en", input_case="cased", normalize=lambda text, **flags: text)
    stream = NormalizationStream(normalizer, front, profile)
    emits = []
    for char in text:
        emits.extend(stream.push_text(char))
    return "".join(emit.text for emit in [*emits, *stream.finish()])


def test_byte_lru_accounts_replacement_oversize_disable_and_recency():
    cache = ByteLRU(10, max_entries=2)
    cache.put("a", "alpha", 4)
    cache.put("b", False, 4)
    assert cache.get("a") == "alpha"
    cache.put("c", "gamma", 4)
    assert cache.get("b") is None
    assert cache.get("a") == "alpha"
    cache.put("a", "large", 20)
    assert cache.get("a") is None
    assert cache.info()["estimated_bytes"] == 4
    assert cache.info()["evictions"] == 1
    cache.clear()
    assert cache.info()["estimated_bytes"] == 0
    disabled = ByteLRU(0)
    assert disabled.put("a", "value", 1) == "value"
    assert disabled.info()["entries"] == 0


@pytest.mark.parametrize("size,entries", [(-1, 1), (1, -1), (1.5, 2)])
def test_invalid_cache_limits(size, entries):
    with pytest.raises(ValueError):
        ByteLRU(size, entries)


def test_profile_identity_is_precomputed_and_independent_of_input_mutation():
    classes = {"ordinal": "preserve"}
    profile = NormalizationProfile(classes=classes)
    identity = profile.identity
    classes["ordinal"] = "normalize"
    assert profile.classes["ordinal"] == "preserve"
    assert profile.identity is identity
    assert NormalizationProfile(classes={"ordinal": "preserve"}).identity == identity


def test_profile_cache_is_byte_bounded_and_handles_survive_eviction():
    front = frontend(cache_bytes=1024)
    handle = front.compile_profile({"default_action": "preserve"})
    for name in ["ordinal", "date", "time", "money"]:
        front.compile_profile({"classes": {name: "preserve"}})
    assert front.profile_cache_info()["compiled"]["evictions"] >= 1
    assert front.profile_cache_info()["compiled"]["estimated_bytes"] <= 1024
    assert front.compile_profile(handle) is handle
    assert render(front, "21st", handle) == "21st"
    front.clear_profile_cache()
    assert render(front, "21st", handle) == "21st"
    assert front.profile_cache_info()["compiled"]["entries"] == 0


def test_json_cache_does_not_alias_mutable_customer_input():
    front = frontend()
    config = {"rules": [{"input": "red fox", "output": "alpha"}]}
    alpha = front.compile_profile(config)
    assert front.compile_profile(config) is alpha
    config["rules"][0]["output"] = "beta"
    beta = front.compile_profile(config)
    assert alpha.identity != beta.identity
    assert render(front, "red fox", alpha) == "alpha"
    assert render(front, "red fox", beta) == "beta"


def test_compiled_handle_is_worker_owned():
    front = frontend()
    with pytest.raises(ValueError, match="another frontend"):
        frontend().compile_profile(front.compile_profile())


@pytest.mark.parametrize("literal", ["red fox", "[Model]", r"C:\Model", "caf\u00e9 bleu", "(red fox)"])
def test_shared_rule_matcher_preserves_literal_semantics(literal):
    front = frontend()
    handle = front.compile_profile({"rules": [{"input": literal, "output": "brand"}]})
    assert render(front, literal, handle) == "brand"
    assert render(front, f"({literal})", handle) == "(brand)"


def test_stock_punctuation_profile_is_cacheable_and_keeps_unicode_and_markup():
    small = frontend()
    front = StreamingFrontend(
        small.dfa.graph,
        small.components,
        PunctuationFst().graph,
        small.metadata,
    )
    config = {"rules": [{"input": "red fox", "output": "brand"}]}
    handle = front.compile_profile(config)
    assert front.compile_profile(config) is handle
    assert front.profile_cache_info()["compiled"]["entries"] == 1
    for left, right in [("", ""), ("!!!", "?!"), ("<b>", "</b>"), ("\u00ab", "\u00bb")]:
        assert render(front, left + "red fox" + right, handle) == left + "brand" + right


def test_shared_rules_keep_longest_priority_and_declaration_order():
    front = frontend()
    profile = NormalizationProfile(
        rules=(
            LiteralRule("red fox", "first", priority=1),
            LiteralRule("red fox", "second", priority=2),
            LiteralRule("red fox", "third", priority=2),
            LiteralRule("red fox pro", "longest", priority=-1),
            DigitRule("Case #", "case number "),
        )
    )
    handle = front.compile_profile(profile)
    assert render(front, "red fox red fox pro Case #007", handle) == ("second longest case number zero zero seven")
    assert handle.matcher.matching_ids("red fox") == [0, 1, 2]


def test_inference_cache_is_opt_in_flag_aware_and_retains_fallback_metadata():
    normalizer = Normalizer.__new__(Normalizer)
    normalizer._inference_cache = ByteLRU(4096)
    normalizer.fast_path = True
    normalizer.tagger = normalizer.verbalizer = object()
    normalizer.post_processor = normalizer.cardinal_renderer = None
    normalizer._baseline_normalizer = None
    calls = []

    def normalize(text, verbose, pre, post):
        calls.append((text, pre, post))
        normalizer.last_fallback_reason = "ambiguous_rewrite"
        return f"spoken {len(calls)}"

    normalizer._normalize_guarded = normalize
    assert normalizer.normalize("42") == "spoken 1"
    normalizer.last_fallback_reason = None
    assert normalizer.normalize("42") == "spoken 1"
    assert normalizer.last_fallback_reason == "ambiguous_rewrite"
    assert normalizer.normalize("42", punct_post_process=True) == "spoken 2"
    normalizer.post_processor = object()
    assert normalizer.normalize("42") == "spoken 3"
    normalizer.clear_inference_cache()
    assert normalizer.normalize("42") == "spoken 4"
    normalizer._inference_cache.max_bytes = 0
    assert normalizer.normalize("42") == "spoken 5"
