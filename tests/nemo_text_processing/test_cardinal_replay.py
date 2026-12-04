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

"""Cardinal replay must retain the precision and structure of staged tagging."""

from collections import OrderedDict
from types import SimpleNamespace

import pynini
import pytest
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.deferred_cardinal import defer_cardinal_graph
from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.optimal_path import AmbiguousRewrite
from nemo_text_processing.text_normalization.token_parser import TokenParser

pytestmark = pytest.mark.unit

PREFERRED = 'cardinal { integer: "preferred" }'
ALTERNATE = 'cardinal { integer: "alternate" }'
CONTEXT = 'tokens { name: "context" } '


def _parse(tagged):
    parser = TokenParser()
    parser(tagged)
    return parser.parse()


def _serialize(tagged):
    normalizer = Normalizer.__new__(Normalizer)
    return next(normalizer.generate_permutations(_parse(tagged)))


def _normalizer(tagger, verbalizer, renderer=None, baseline=None, cacheable=False):
    normalizer = Normalizer.__new__(Normalizer)
    normalizer.lang = 'en'
    normalizer.input_case = 'cased'
    normalizer.max_number_of_permutations_per_split = 729
    normalizer.post_processor = None
    normalizer.parser = TokenParser()
    normalizer.tagger = SimpleNamespace(fst=tagger)
    normalizer.verbalizer = SimpleNamespace(fst=verbalizer)
    normalizer.cardinal_renderer = SimpleNamespace(fst=renderer) if renderer is not None else None
    normalizer._baseline_normalizer = baseline
    normalizer._max_numeric_digits = None
    normalizer.last_fallback_reason = None
    normalizer._runtime_bundle = object() if cacheable else None
    normalizer._cardinal_tag_cache = OrderedDict()
    normalizer._cardinal_cache_identity = None
    return normalizer


def _pipelines(context_cost=1000.0, cancel_cost=False):
    cardinal = pynini.cross('1', PREFERRED)
    cardinal |= pynutil.add_weight(pynini.cross('1', ALTERNATE), 0.00001)
    raw, renderer = defer_cardinal_graph(cardinal)

    def wrap(graph):
        return pynutil.insert('tokens { ') + graph + pynutil.insert(' }')

    prefix = pynutil.add_weight(pynini.cross('context ', CONTEXT), context_cost)
    suffix = pynutil.add_weight(pynini.accep(''), -context_cost if cancel_cost else 0.0)
    ordinary_tagger = wrap(cardinal) | (prefix + wrap(cardinal) + suffix)
    raw_tagger = wrap(raw) | (prefix + wrap(raw) + suffix)
    mappings = []
    for context, spoken_prefix in [('', ''), (CONTEXT, 'context ')]:
        for tagged, spoken in [(PREFERRED, 'preferred'), (ALTERNATE, 'alternate')]:
            serialized = _serialize(context + 'tokens { ' + tagged + ' }')
            mappings.append((pynini.escape(serialized), spoken_prefix + spoken))
    verbalizer = pynini.string_map(mappings)
    baseline = _normalizer(ordinary_tagger, verbalizer)
    deferred = _normalizer(raw_tagger, verbalizer, renderer=renderer, baseline=baseline, cacheable=True)
    return baseline, deferred


def test_low_cost_unique_cardinal_uses_deferred_reading():
    baseline, deferred = _pipelines()
    assert baseline.normalize('1') == deferred.normalize('1') == 'preferred'
    assert deferred.last_fallback_reason is None
    assert deferred._cardinal_tag_cache


@pytest.mark.parametrize('context_cost', [1000.0, 50000.0])
@pytest.mark.parametrize('cancel_cost', [False, True], ids=['large-total', 'cancelled-total'])
def test_full_tagging_precision_guards_the_local_cardinal_replay(context_cost, cancel_cost):
    baseline, deferred = _pipelines(context_cost, cancel_cost)
    # The classifier's 1e-5 preference is distinguishable in isolation, but
    # float32 can collapse it after a large prefix cost. Cancelling that cost
    # later does not restore the lost precision. Native tie order is allowed
    # to vary across OpenFst builds, so require the original pipeline's result.
    expected = baseline.normalize('context 1')
    assert deferred.normalize('context 1') == expected
    assert deferred.last_fallback_reason == 'ambiguous_rewrite'


@pytest.mark.parametrize('cancel_cost', [False, True])
def test_cached_low_cost_reading_cannot_bypass_a_higher_precision_guard(cancel_cost):
    baseline, deferred = _pipelines(cancel_cost=cancel_cost)
    assert deferred.normalize('1') == 'preferred'
    assert deferred.last_fallback_reason is None
    assert deferred._cardinal_tag_cache
    assert deferred.normalize('context 1') == baseline.normalize('context 1')
    assert deferred.last_fallback_reason == 'ambiguous_rewrite'
    assert deferred.normalize('1') == 'preferred'
    assert deferred.last_fallback_reason is None


def test_explicit_replay_precision_applies_after_a_cached_reading():
    _, deferred = _pipelines()
    tagged = 'tokens { cardinal { raw_value: "1" } }'
    low_cost = deferred._replay_cardinals(_parse(tagged), precision_delta=1e-6)
    assert low_cost[0]['tokens']['cardinal']['integer'] == 'preferred'
    with pytest.raises(AmbiguousRewrite):
        deferred._replay_cardinals(_parse(tagged), precision_delta=0.001)


def test_replay_preserves_original_field_order_sign_counter_and_cached_metadata():
    spelling = '-3개'
    original_tag = 'cardinal { negative: "true" integer: "세" counter: "개" preserve_order: true }'
    renderer = pynini.cross(pynini.escape(spelling), original_tag)
    deferred = _normalizer(pynini.Fst(), pynini.Fst(), renderer=renderer, cacheable=True)
    raw_tag = 'tokens { name: "kept" } tokens { cardinal { raw_value: "-3개" } }'
    expected = OrderedDict([('negative', 'true'), ('integer', '세'), ('counter', '개'), ('preserve_order', True)])
    replayed = deferred._replay_cardinals(_parse(raw_tag))
    fields = replayed[1]['tokens']['cardinal']
    assert isinstance(fields, OrderedDict)
    assert list(fields.items()) == list(expected.items())
    assert replayed[0]['tokens']['name'] == 'kept'
    fields['counter'] = 'changed by caller'
    cached = deferred._replay_cardinals(_parse(raw_tag))
    assert list(cached[1]['tokens']['cardinal'].items()) == list(expected.items())
