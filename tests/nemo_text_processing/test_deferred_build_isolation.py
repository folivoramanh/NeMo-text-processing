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

"""Repeated raw/native builds must preserve shared resources and native pairs."""

import hashlib
import importlib
from pathlib import Path
from types import SimpleNamespace

import pynini
import pytest

pytestmark = pytest.mark.unit


def test_french_date_builders_preserve_the_shared_numeric_month_relation():
    from nemo_text_processing.text_normalization.fr.taggers.date import DateFst, month_numbers

    cardinal = SimpleNamespace(
        all_nums_no_tokens=pynini.string_map([('1', 'un'), ('2', 'deux'), ('2025', 'deux mille vingt cinq')])
    )
    original_months = month_numbers.write_to_string()
    month_reading = pynini.shortestpath('2' @ month_numbers).string()
    readings = []
    for _ in range(2):
        dates = DateFst(cardinal=cardinal).fst
        current = {}
        for text in ('1.2', '1.2.2025'):
            lattice = pynini.accep(text) @ dates
            assert lattice.start() != pynini.NO_STATE_ID, text
            current[text] = pynini.shortestpath(lattice).string()
        readings.append(current)
        assert month_numbers.write_to_string() == original_months
        assert pynini.shortestpath('2' @ month_numbers).string() == month_reading
    assert readings[0] == readings[1]


def test_kinyarwanda_cardinal_builders_preserve_the_shared_utf8_character_graph():
    from pynini.lib import utf8

    from nemo_text_processing.text_normalization.rw.graph_utils import NEMO_CHAR
    from nemo_text_processing.text_normalization.rw.taggers.cardinal import CardinalFst

    assert NEMO_CHAR is not utf8.VALID_UTF8_CHAR
    shared_hash = hashlib.sha256(utf8.VALID_UTF8_CHAR.write_to_string()).digest()
    examples = (
        ('0', 'zeru', 0.0),
        ('1', 'rimwe', 0.0),
        ('002', 'zeru zeru kabiri', 0.0001),
        ('2,3,4,5', 'kabiri gatatu kane gatanu', 0.0001),
        ('123', 'ijana na makumyabiri na gatatu', 0.0),
        ('10000', 'ibihumbi icumi', -0.1),
    )
    for _ in range(2):
        cardinal = CardinalFst().fst
        assert hashlib.sha256(utf8.VALID_UTF8_CHAR.write_to_string()).digest() == shared_hash
        for text, spoken, cost in examples:
            lattice = pynini.accep(text) @ cardinal
            assert lattice.start() != pynini.NO_STATE_ID
            assert pynini.shortestpath(lattice).string() == f'cardinal {{ integer: "{spoken}" }}'
            assert float(pynini.shortestdistance(lattice, reverse=True)[lattice.start()]) == pytest.approx(cost)
        for text in ('-12', '+12', '१२३', 'abc'):
            assert (pynini.accep(text) @ cardinal).start() == pynini.NO_STATE_ID


@pytest.mark.parametrize('overwrite_cache', [False, True])
@pytest.mark.parametrize('post_process', [False, True])
@pytest.mark.parametrize('custom_whitelist', [False, True])
def test_source_deferred_reuses_one_exact_native_verbalizer_and_postprocessor(
    monkeypatch, tmp_path, overwrite_cache, post_process, custom_whitelist
):
    from nemo_text_processing.text_normalization import deferred_runtime
    from nemo_text_processing.text_normalization.normalize import Normalizer

    events = []
    classifiers = []
    verbalizers = []
    postprocessors = []
    namespace_requests = []

    class Classifier:
        def __init__(self, **settings):
            self.settings = settings
            self.fst = object()
            if settings.get('defer_cardinal'):
                self.cardinal_renderer = object()
            events.append('raw_tagger' if settings.get('defer_cardinal') else 'native_tagger')
            classifiers.append(self)

    class Verbalizer:
        def __init__(self, **settings):
            self.settings = settings
            self.fst = object()
            events.append('native_verbalizer')
            verbalizers.append(self)

    class Postprocessor:
        def __init__(self, **settings):
            self.settings = settings
            self.fst = object()
            events.append('native_postprocessor')
            postprocessors.append(self)

    classifier_module = importlib.import_module(
        'nemo_text_processing.text_normalization.en.taggers.tokenize_and_classify'
    )
    verbalizer_module = importlib.import_module(
        'nemo_text_processing.text_normalization.en.verbalizers.verbalize_final'
    )
    postprocessor_module = importlib.import_module(
        'nemo_text_processing.text_normalization.en.verbalizers.post_processing'
    )
    monkeypatch.setattr(classifier_module, 'ClassifyFst', Classifier)
    monkeypatch.setattr(verbalizer_module, 'VerbalizeFinalFst', Verbalizer)
    monkeypatch.setattr(postprocessor_module, 'PostProcessingFst', Postprocessor)
    caller_cache = tmp_path / 'caller-cache'
    raw_cache = tmp_path / 'raw-source-namespace'

    def namespace(cache_dir, language):
        namespace_requests.append((cache_dir, language))
        return str(raw_cache)

    monkeypatch.setattr(deferred_runtime, 'deferred_cache_directory', namespace)
    whitelist = None
    if custom_whitelist:
        whitelist = tmp_path / 'custom.tsv'
        whitelist.write_text('NVToken\tcaptured replacement\n', encoding='utf-8')
    normalizer = Normalizer(
        input_case='lower_cased',
        lang='en',
        cache_dir=caller_cache,
        whitelist=whitelist,
        overwrite_cache=overwrite_cache,
        post_process=post_process,
        max_number_of_permutations_per_split=37,
        defer_cardinal=True,
    )
    expected_order = ['native_tagger', 'native_verbalizer', 'raw_tagger']
    if post_process:
        expected_order.insert(0, 'native_postprocessor')
    assert events == expected_order
    native_tagger, raw_tagger = classifiers
    assert normalizer.tagger is raw_tagger
    assert normalizer._baseline_normalizer.tagger is native_tagger
    assert normalizer.cardinal_renderer is raw_tagger.cardinal_renderer
    assert normalizer._baseline_normalizer.cardinal_renderer is None
    assert normalizer.verbalizer is normalizer._baseline_normalizer.verbalizer is verbalizers[0]
    assert len(verbalizers) == 1
    assert namespace_requests == [(caller_cache, 'en')]
    assert verbalizers[0].settings['cache_dir'] is caller_cache
    assert raw_tagger.settings['cache_dir'] == str(raw_cache)
    native_cache = Path(native_tagger.settings['cache_dir'])
    if custom_whitelist:
        assert native_cache.parent == caller_cache
        assert native_cache.name.endswith(hashlib.sha256(whitelist.read_bytes()).hexdigest())
    else:
        assert native_cache == caller_cache
    for classifier in classifiers:
        assert classifier.settings['input_case'] == 'lower_cased'
        assert classifier.settings['deterministic'] is True
        assert classifier.settings['whitelist'] is whitelist
        assert classifier.settings['overwrite_cache'] is overwrite_cache
    assert verbalizers[0].settings['overwrite_cache'] is overwrite_cache
    assert normalizer.max_number_of_permutations_per_split == 37
    assert normalizer._baseline_normalizer.max_number_of_permutations_per_split == 37
    assert normalizer.parser is not normalizer._baseline_normalizer.parser
    if post_process:
        assert len(postprocessors) == 1
        assert normalizer.post_processor is normalizer._baseline_normalizer.post_processor is postprocessors[0]
        assert postprocessors[0].settings['cache_dir'] is caller_cache
        assert postprocessors[0].settings['overwrite_cache'] is overwrite_cache
    else:
        assert not postprocessors
        assert normalizer.post_processor is normalizer._baseline_normalizer.post_processor is None
