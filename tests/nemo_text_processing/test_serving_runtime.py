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

"""Serving cache and persistent-worker behavior, without rebuilding grammars."""

import time
import uuid
from collections import Counter, defaultdict
from types import SimpleNamespace

import pynini
import pytest

from nemo_text_processing.text_normalization.deferred_runtime import export_deferred_runtime
from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.token_parser import TokenParser

pytestmark = [pytest.mark.unit, pytest.mark.run_only_on('CPU')]


class RecordingNormalizer:
    calls = Counter()

    def __init__(self, **kwargs):
        self.identity = uuid.uuid4().hex
        self.variant = kwargs.get('runtime_variant')
        self.last_fallback_reason = None

    def normalize(self, text, verbose=False, punct_pre_process=False, punct_post_process=False):
        type(self).calls[text] += 1
        self.last_fallback_reason = 'toy_fallback' if text.startswith('fallback:') else None
        if text == 'slow':
            time.sleep(0.03)
        if text == 'identity':
            return self.identity
        if text == 'variant':
            return self.variant
        return f'{text.upper()}|{int(punct_pre_process)}|{int(punct_post_process)}'


@pytest.fixture
def serving_bundle(tmp_path):
    ordinary_tag = 'tokens { cardinal { integer: "forty two" } }'
    raw_tag = 'tokens { cardinal { raw_value: "42" } }'
    helper = Normalizer.__new__(Normalizer)
    parser = TokenParser()
    parser(ordinary_tag)
    serialized = next(helper.generate_permutations(parser.parse()))
    verbalizer = SimpleNamespace(fst=pynini.cross(pynini.escape(serialized), 'forty two'))
    baseline = SimpleNamespace(tagger=SimpleNamespace(fst=pynini.cross('42', ordinary_tag)), verbalizer=verbalizer)
    source = SimpleNamespace(
        defer_cardinal=True,
        lang='en',
        input_case='cased',
        deterministic=True,
        whitelist=None,
        post_processor=None,
        _max_numeric_digits=12,
        _baseline_normalizer=baseline,
        tagger=SimpleNamespace(fst=pynini.cross('42', raw_tag)),
        verbalizer=verbalizer,
        cardinal_renderer=pynini.cross('42', 'cardinal { integer: "forty two" }'),
    )
    directory = tmp_path / 'serving-bundle'
    export_deferred_runtime(source, directory, lookahead=False)
    return directory


@pytest.fixture(autouse=True)
def clear_recorded_calls():
    RecordingNormalizer.calls.clear()


def test_serving_loads_a_real_pair_and_caches_the_normalized_result(serving_bundle):
    from nemo_text_processing.text_normalization.serving import ServingNormalizer

    with ServingNormalizer(serving_bundle) as serving:
        first = serving.normalize_with_info('42')
        second = serving.normalize_with_info('42')
        assert first.text == second.text == 'forty two'
        assert not first.cache_hit and second.cache_hit
        assert first.fallback_reason == second.fallback_reason
        assert serving.cache_info()['hits'] == 1


def test_result_cache_keys_include_processing_flags_and_verbose_bypasses_it(serving_bundle):
    from nemo_text_processing.text_normalization.serving import ServingNormalizer

    with ServingNormalizer(serving_bundle, normalizer_factory=RecordingNormalizer) as serving:
        assert serving.normalize('hello') == 'HELLO|0|0'
        assert serving.normalize('hello') == 'HELLO|0|0'
        assert serving.normalize('hello', punct_pre_process=True) == 'HELLO|1|0'
        assert serving.normalize('hello', punct_post_process=True) == 'HELLO|0|1'
        assert RecordingNormalizer.calls['hello'] == 3
        serving.normalize('hello', verbose=True)
        serving.normalize('hello', verbose=True)
        assert RecordingNormalizer.calls['hello'] == 5


def test_cache_retains_fallback_metadata_and_lru_bounds(serving_bundle):
    from nemo_text_processing.text_normalization.serving import ServingNormalizer

    with ServingNormalizer(serving_bundle, cache_size=2, normalizer_factory=RecordingNormalizer) as serving:
        first = serving.normalize_with_info('fallback:a')
        second = serving.normalize_with_info('fallback:a')
        assert first.fallback_reason == second.fallback_reason == 'toy_fallback'
        assert second.cache_hit
        serving.normalize('b')
        serving.normalize('fallback:a')
        serving.normalize('c')
        serving.normalize('b')
        assert RecordingNormalizer.calls['fallback:a'] == 1
        assert RecordingNormalizer.calls['b'] == 2
        assert serving.cache_info()['entries'] <= 2


def test_cache_enforces_utf8_byte_budget(serving_bundle):
    from nemo_text_processing.text_normalization.serving import ServingNormalizer

    text = 'é' * 100
    with ServingNormalizer(serving_bundle, cache_bytes=64, normalizer_factory=RecordingNormalizer) as serving:
        serving.normalize(text)
        serving.normalize(text)
        assert RecordingNormalizer.calls[text] == 2
        assert serving.cache_info()['bytes'] <= 64


def test_cached_profiles_do_not_cross_baseline_and_optimized_modes(serving_bundle):
    from nemo_text_processing.text_normalization.serving import ServingNormalizer

    for variant in ('baseline', 'optimized'):
        with ServingNormalizer(
            serving_bundle, runtime_variant=variant, normalizer_factory=RecordingNormalizer
        ) as serving:
            first = serving.normalize_with_info('variant')
            second = serving.normalize_with_info('variant')
            assert first.text == second.text == variant
            assert not first.cache_hit and second.cache_hit


def test_changed_bundle_is_rejected_before_a_cached_result_is_returned(serving_bundle):
    from nemo_text_processing.text_normalization.serving import ServingNormalizer

    with ServingNormalizer(serving_bundle, normalizer_factory=RecordingNormalizer) as serving:
        serving.normalize('hello')
        with (serving_bundle / 'raw/verbalizer.fst').open('ab') as target:
            target.write(b'changed')
        with pytest.raises(ValueError, match='changed|checksum'):
            serving.normalize('hello')
        assert serving.cache_info()['hits'] == 0


def test_persistent_workers_preserve_request_order_and_initialize_once(serving_bundle):
    from nemo_text_processing.text_normalization.serving import ServingNormalizer

    with ServingNormalizer(serving_bundle, workers=2, cache_size=0, normalizer_factory=RecordingNormalizer) as serving:
        serving.start()
        texts = ['slow', 'hello', 'world', 'slow', 'done']
        assert serving.normalize_list(texts) == [f'{text.upper()}|0|0' for text in texts]
        results = list(serving.iter_results(['identity'] * 12, ordered=False))
        identities = defaultdict(set)
        for result in results:
            identities[result.worker_pid].add(result.text)
            assert result.elapsed_ms >= 0 and result.service_ms >= 0 and result.queue_ms >= 0
        assert 1 <= len(identities) <= 2
        assert all(len(values) == 1 for values in identities.values())
        assert sorted(result.index for result in results) == list(range(12))


def test_ordered_results_keep_duplicate_input_positions(serving_bundle):
    from nemo_text_processing.text_normalization.serving import ServingNormalizer

    with ServingNormalizer(serving_bundle, normalizer_factory=RecordingNormalizer) as serving:
        results = list(serving.iter_results(['slow', 'fast', 'slow'], ordered=True))
        assert [result.index for result in results] == [0, 1, 2]
        assert [result.text for result in results] == ['SLOW|0|0', 'FAST|0|0', 'SLOW|0|0']


@pytest.mark.parametrize('workers', [0, 1])
@pytest.mark.parametrize('token_context', ['utf8', 'symbols'])
def test_serving_rejects_nonbyte_context_before_cache_hit_or_worker_start(serving_bundle, workers, token_context):
    from nemo_text_processing.text_normalization.serving import ServingNormalizer

    serving = ServingNormalizer(serving_bundle, workers=workers, normalizer_factory=RecordingNormalizer)
    try:
        if workers == 0:
            serving.normalize('hello')
            assert serving.cache_info()['entries'] == 1
        if token_context == 'symbols':
            token_context = pynini.SymbolTable()
            token_context.add_symbol('<eps>', 0)
            token_context.add_symbol('é')
        with pynini.default_token_type(token_context):
            with pytest.raises(ValueError, match='byte'):
                serving.normalize('hello')
        assert serving.cache_info()['hits'] == 0
        if workers:
            assert serving.timings['pool_start_ms'] == 0
            assert serving.timings['worker_load_ms'] == {}
    finally:
        serving.close()


@pytest.mark.parametrize('ordered', [False, True])
def test_parallel_scheduler_bounds_generator_consumption_before_first_result(serving_bundle, ordered):
    from nemo_text_processing.text_normalization.serving import ServingNormalizer

    consumed = []
    first_yielded = [False]

    def texts():
        for index, text in enumerate(['slow', 'fast', 'three', 'four', 'five']):
            if index >= 2 and not first_yielded[0]:
                pytest.fail('Input generator was consumed beyond max_pending before the first result')
            consumed.append(index)
            yield text

    with ServingNormalizer(
        serving_bundle, workers=2, max_pending=2, cache_size=0, normalizer_factory=RecordingNormalizer
    ) as serving:
        results = serving.iter_results(texts(), ordered=ordered)
        first = next(results)
        # A preempted parent may observe the first completion before filling
        # its window. The contract is a bound, not mandatory prefetching.
        assert 1 <= len(consumed) <= 2
        assert consumed == list(range(len(consumed)))
        first_yielded[0] = True
        remaining = list(results)
        assert sorted(result.index for result in [first, *remaining]) == [0, 1, 2, 3, 4]


def test_parallel_cache_hit_is_yielded_before_consuming_the_next_input(serving_bundle):
    from nemo_text_processing.text_normalization.serving import ServingNormalizer

    first_yielded = [False]
    consumed = []

    def texts():
        consumed.append('cached')
        yield 'cached'
        if not first_yielded[0]:
            pytest.fail('Parallel cache hit should be yielded before reading another input')
        consumed.append('slow')
        yield 'slow'

    with ServingNormalizer(
        serving_bundle, workers=1, max_pending=2, normalizer_factory=RecordingNormalizer
    ) as serving:
        serving.normalize('cached')
        results = serving.iter_results(texts(), ordered=False)
        first = next(results)
        assert first.cache_hit and first.index == 0
        assert consumed == ['cached']
        first_yielded[0] = True
        assert [result.index for result in results] == [1]


def test_eager_start_initializes_every_worker_even_when_the_first_ping_finishes_early(serving_bundle, monkeypatch):
    from nemo_text_processing.text_normalization import serving as serving_module

    original_executor = serving_module.ProcessPoolExecutor

    class DelayedFirstSubmission(original_executor):
        def __init__(self, *args, **kwargs):
            self.ready = kwargs['initargs'][2]
            self.delayed = False
            super().__init__(*args, **kwargs)

        def submit(self, function, *args, **kwargs):
            future = super().submit(function, *args, **kwargs)
            if function is serving_module._worker_ready and not self.delayed:
                self.delayed = True
                # Expose the idle-reuse race deliberately: one initializer is
                # ready before the parent submits its second readiness ping.
                message = self.ready.get(timeout=10)
                self.ready.put(message)
                deadline = time.monotonic() + 0.1
                while not future.done() and time.monotonic() < deadline:
                    time.sleep(0.005)
                time.sleep(0.02)
            return future

    monkeypatch.setattr(serving_module, 'ProcessPoolExecutor', DelayedFirstSubmission)
    serving = serving_module.ServingNormalizer(serving_bundle, workers=2, normalizer_factory=RecordingNormalizer)
    try:
        serving.start(timeout=15)
        assert len(serving.timings['worker_load_ms']) == 2
        assert serving.normalize('ready') == 'READY|0|0'
    finally:
        serving.close()
