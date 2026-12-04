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

"""Language-wide relation checks and public paired-runtime integration tests."""

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pynini
import pytest

from nemo_text_processing.text_normalization.normalize import Normalizer

pytestmark = [pytest.mark.unit, pytest.mark.run_only_on('CPU')]

LANGUAGES = ('ar', 'de', 'en', 'es', 'fr', 'hi', 'hu', 'hy', 'it', 'ja', 'ko', 'pt', 'rw', 'sv', 'vi', 'zh')
ALL_LANGUAGES = (*LANGUAGES, 'ru')
PROBES = ('0', '1', '12', '42', '123', '-12', '+12', '00', '1,234', '1.234', '१२३', '١٢٣', '负100')
CONTEXTS = {
    'ar': '42 كتاب',
    'de': '21 kg',
    'en': '31/31/100',
    'es': '21 libros',
    'fr': '21 euros',
    'hi': '६ खिलाड़ी आउट',
    'hu': '21 kg',
    'hy': '42',
    'it': '21 euro',
    'ja': '3人',
    'ko': '3명',
    'pt': '21 livros',
    'rw': '42',
    'ru': '2300',
    'sv': '21 kg',
    'vi': '21 kg',
    'zh': '3个人',
}


def _compose(graph, text):
    return pynini.escape(text) @ graph


def _cost(lattice):
    return float(pynini.shortestdistance(lattice, reverse=True)[lattice.start()])


def _outcome(normalizer, text, **options):
    try:
        return ('output', normalizer.normalize(text, **options))
    except Exception as error:
        return ('error', type(error).__module__, type(error).__name__, str(error))


@pytest.fixture(scope='module', params=LANGUAGES)
def cardinal_relation(request):
    from nemo_text_processing.text_normalization.deferred_cardinal import defer_cardinal_graph

    module = importlib.import_module(f'nemo_text_processing.text_normalization.{request.param}.taggers.cardinal')
    ordinary = module.CardinalFst().fst
    raw, renderer = defer_cardinal_graph(ordinary)
    return request.param, ordinary, raw, renderer


def test_every_deterministic_language_preserves_cardinal_domain_and_minimum_weight(cardinal_relation):
    language, ordinary, raw, renderer = cardinal_relation
    accepted = 0
    for text in (*PROBES, '', 'hello', '1.2.3', '"'):
        before, after = _compose(ordinary, text), _compose(raw, text)
        assert (before.start() == pynini.NO_STATE_ID) == (after.start() == pynini.NO_STATE_ID), (language, text)
        if before.start() == pynini.NO_STATE_ID:
            continue
        accepted += 1
        assert _cost(after) == pytest.approx(_cost(before), abs=1e-5), (language, text)
        raw_tag = pynini.shortestpath(after).string()
        assert f'raw_value: "{text}"' in raw_tag, (language, text, raw_tag)
        replayed = _compose(renderer, text)
        assert _cost(replayed) == pytest.approx(_cost(before), abs=1e-5)
        assert pynini.shortestpath(replayed).string() == pynini.shortestpath(before).string()
    assert accepted, f'No cardinal probe accepted in {language}'


@pytest.fixture(scope='module')
def cache_root(tmp_path_factory):
    return Path(os.environ.get('NEMO_MULTILINGUAL_CACHE') or tmp_path_factory.mktemp('multilingual-grammars'))


@pytest.fixture(scope='module', params=ALL_LANGUAGES)
def language_family(request, cache_root, tmp_path_factory):
    language = request.param
    input_case = 'lower_cased' if language in ('hy', 'ko') else 'cased'
    # RW's unchanged legacy FAR writer and reader use different archive keys.
    cache = None if language == 'rw' else str(cache_root / language)
    settings = dict(lang=language, input_case=input_case, cache_dir=cache, deterministic=language != 'ru')
    baseline = Normalizer(**settings)
    raw = Normalizer(**settings, defer_cardinal=True)
    return {
        'language': language,
        'input_case': input_case,
        'settings': settings,
        'baseline': baseline,
        'raw': raw,
        'models': {'raw': raw},
        'artifacts': tmp_path_factory.mktemp('multilingual-' + language),
    }


def _candidate(family, backend):
    if backend not in family['models']:
        directory = family['artifacts'] / backend
        try:
            family['raw'].export_runtime(directory, lookahead=backend == 'lookahead')
        except RuntimeError as error:
            if backend == 'lookahead' and (
                'fstconvert is required' in str(error) or 'Unknown FST type ilabel_lookahead' in str(error)
            ):
                pytest.skip('OpenFst lookahead plugin is not installed')
            raise
        family['models'][backend] = Normalizer(
            lang=family['language'],
            input_case=family['input_case'],
            deterministic=family['language'] != 'ru',
            runtime_dir=str(directory),
        )
    return family['models'][backend]


@pytest.mark.parametrize('backend', ['raw', 'native', 'lookahead'])
def test_complete_runtime_preserves_language_context_and_literal_unicode(language_family, backend):
    family = language_family
    candidate = _candidate(family, backend)
    assert candidate.defer_cardinal
    assert candidate.cardinal_renderer is not None
    if backend == 'lookahead':
        assert candidate.tagger.fst.fst_type() == 'ilabel_lookahead'
    texts = ['42', '0', '-12', '1,234', '1.234', '१२३', '[12] e\u0301 🧑🏽\u200d💻', CONTEXTS[family['language']]]
    for text in texts:
        assert _outcome(candidate, text) == _outcome(family['baseline'], text), (family['language'], backend, text)


@pytest.mark.parametrize('backend', ['raw', 'native', 'lookahead'])
def test_complete_runtime_retains_postprocessing_options(language_family, backend):
    candidate = _candidate(language_family, backend)
    for before, after in [(False, False), (True, False), (False, True), (True, True)]:
        options = dict(punct_pre_process=before, punct_post_process=after)
        assert candidate.normalize('[42], 12!', **options) == language_family['baseline'].normalize(
            '[42], 12!', **options
        )


def test_source_constructor_reuse_retains_the_paired_renderer(language_family):
    restored = Normalizer(**language_family['settings'], defer_cardinal=True)
    assert restored.cardinal_renderer is not None
    assert restored.normalize('42') == language_family['baseline'].normalize('42')


@pytest.mark.parametrize('backend', ['raw', 'native', 'lookahead'])
def test_cold_chinese_pair_matches_a_restored_reference_after_rwandan_construction(tmp_path, backend):
    # The native classifier is deliberately created before RW is imported in a
    # different process. The second process must build a genuinely new raw
    # classifier, rather than accidentally reusing a graph from a clean import
    # order. RW previously mutated pynini.lib.utf8's shared character graph.
    common = """
import json
import sys
from pathlib import Path
from nemo_text_processing.text_normalization.normalize import Normalizer
root = Path(sys.argv[1])
settings = dict(lang='zh', input_case='cased', cache_dir=str(root / 'grammars'))
"""
    reference = subprocess.run(
        [sys.executable, '-c', common + '\nNormalizer(**settings)\n', str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert reference.returncode == 0, reference.stdout + reference.stderr
    program = """
from nemo_text_processing.text_normalization.rw.taggers.cardinal import CardinalFst
CardinalFst()
baseline = Normalizer(**settings)
candidate = Normalizer(**settings, defer_cardinal=True)
backend = sys.argv[2]
if backend != 'raw':
    directory = root / 'runtime'
    candidate.export_runtime(directory, lookahead=backend == 'lookahead')
    candidate = Normalizer(lang='zh', input_case='cased', runtime_dir=str(directory))
for text in ('१२३', '[42], 12!'):
    before = baseline.normalize(text)
    after = candidate.normalize(text)
    assert after == before, json.dumps(dict(backend=backend, text=text, baseline=before, candidate=after), ensure_ascii=False)
"""
    compared = subprocess.run(
        [sys.executable, '-c', common + program, str(tmp_path), backend],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if (
        backend == 'lookahead'
        and compared.returncode
        and ('fstconvert is required' in compared.stderr or 'Unknown FST type ilabel_lookahead' in compared.stderr)
    ):
        pytest.skip('OpenFst lookahead plugin is not installed')
    assert compared.returncode == 0, compared.stdout + compared.stderr


def test_russian_remains_an_explicit_nondeterministic_capability():
    from nemo_text_processing.text_normalization.deferred_cardinal import defer_cardinal_graph
    from nemo_text_processing.text_normalization.ru.taggers.cardinal import CardinalFst
    from nemo_text_processing.text_normalization.ru.taggers.number_names import (
        get_alternative_formats,
        get_number_names,
    )

    original = CardinalFst(
        number_names=get_number_names(), alternative_formats=get_alternative_formats(), deterministic=False
    ).fst
    raw, renderer = defer_cardinal_graph(original)
    for text in ('0', '2', '42', '2300'):
        ordinary = _compose(original, text)
        deferred = _compose(raw, text)
        assert ordinary.start() != pynini.NO_STATE_ID
        assert _cost(deferred) == pytest.approx(_cost(ordinary), abs=1e-5)
        # Check the full weighted relation rather than an arbitrarily capped
        # candidate list: Russian retains morphological alternatives.
        restored = _compose(renderer, text)
        before = {(output, round(float(weight), 5)) for _, output, weight in ordinary.paths().items()}
        after = {(output, round(float(weight), 5)) for _, output, weight in restored.paths().items()}
        assert after == before
    with pytest.raises(ValueError, match='deterministic=False'):
        Normalizer(input_case='cased', lang='ru', deterministic=True, defer_cardinal=True)


@pytest.mark.parametrize('language,input_case', [('fr', 'cased'), ('hy', 'lower_cased'), ('ko', 'lower_cased')])
def test_stock_adapter_retains_processing_settings_and_an_independent_exact_baseline(
    monkeypatch, language, input_case
):
    from tools.text_processing_deployment import deferred_cardinal_pytest as adapter

    class FakeNormalizer:
        def __init__(
            self,
            input_case,
            lang='en',
            deterministic=True,
            cache_dir=None,
            overwrite_cache=False,
            whitelist=None,
            lm=False,
            post_process=True,
            max_number_of_permutations_per_split=729,
            lookahead_dir=None,
            defer_cardinal=False,
            runtime_dir=None,
            runtime_variant='optimized',
        ):
            self.lang, self.input_case = lang, input_case
            self.max_number_of_permutations_per_split = max_number_of_permutations_per_split
            self.post_processor = object() if post_process else None
            self.tagger, self.verbalizer = object(), object()
            self.cardinal_renderer = object() if defer_cardinal else None
            self.defer_cardinal = defer_cardinal
            self._runtime_bundle = None
            self._baseline_normalizer = None
            self._max_numeric_digits = None

    config = SimpleNamespace(getoption=lambda name: 'raw' if name == '--deferred-runtime' else None)
    monkeypatch.setattr(adapter, 'Normalizer', FakeNormalizer)
    monkeypatch.setattr(adapter, '_stock_test_context', lambda: True)
    _, initialize = adapter._runtime_constructor(config)
    monkeypatch.setattr(FakeNormalizer, '__init__', initialize)
    first = FakeNormalizer(input_case=input_case, lang=language, max_number_of_permutations_per_split=37)
    second = FakeNormalizer(input_case=input_case, lang=language, max_number_of_permutations_per_split=37)
    without_postprocessing = FakeNormalizer(input_case=input_case, lang=language, post_process=False)
    assert first.tagger is second.tagger
    assert first._baseline_normalizer.tagger is not second._baseline_normalizer.tagger
    assert first._baseline_normalizer.tagger is not first.tagger
    assert first._baseline_normalizer.max_number_of_permutations_per_split == 37
    assert first.post_processor is second.post_processor
    assert first._baseline_normalizer.post_processor is not first.post_processor
    assert first._baseline_normalizer.post_processor is not second._baseline_normalizer.post_processor
    assert first._baseline_normalizer.parser is not second._baseline_normalizer.parser
    assert without_postprocessing.post_processor is None
    assert without_postprocessing._baseline_normalizer.post_processor is None
    assert without_postprocessing.tagger is not first.tagger
    assert config._deferred_mode_census[(language, 'raw')] == 3
