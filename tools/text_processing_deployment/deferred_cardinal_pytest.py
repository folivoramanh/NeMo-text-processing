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

"""Multilingual stock regression modes and full-suite cache isolation.

``--deferred-isolate-caches`` also works without ``--deferred-runtime`` for a
baseline run. Only Normalizer/InverseNormalizer constructors explicitly passed
the common ``--tn_cache_dir`` are redirected to ``<cache>/isolated/<language>``.
RW uses its supported uncached path (``cache_dir=None``) because its cache
writer/reader disagree about archive keys. Other constructor arguments and
component tests' independent cache paths are preserved; no tests are filtered.
"""

import copy
import functools
import hashlib
import inspect
import json
import tempfile
import weakref
from collections import Counter
from pathlib import Path

import pytest

from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.token_parser import TokenParser

TN_LANGUAGES = frozenset(
    ('ar', 'de', 'en', 'es', 'fr', 'hi', 'hu', 'hy', 'it', 'ja', 'ko', 'pt', 'ru', 'rw', 'sv', 'vi', 'zh')
)


def pytest_addoption(parser):
    parser.addoption('--deferred-runtime', choices=['raw', 'raw-lookahead'])
    parser.addoption('--deferred-work-dir', type=Path)
    parser.addoption(
        '--deferred-census-report', type=Path, help='Write the observed per-language mode coverage as JSON'
    )
    parser.addoption(
        '--deferred-isolate-caches',
        action='store_true',
        help='Isolate the explicit --tn_cache_dir by language; use uncached RW. Also supports baseline runs.',
    )


def _isolated_constructor(cls, cache_root):
    original = cls.__init__
    signature = inspect.signature(original)

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        supplied_cache = bound.arguments.get('cache_dir')
        if supplied_cache is not None and str(supplied_cache) != 'None':
            if Path(supplied_cache).resolve() == cache_root:
                language = bound.arguments.get('lang', signature.parameters['lang'].default)
                bound.arguments['cache_dir'] = None if language == 'rw' else str(cache_root / 'isolated' / language)
        return original(*bound.args, **bound.kwargs)

    initialize.__signature__ = signature
    return original, initialize


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    isolate = config.getoption('--deferred-isolate-caches')
    variant = config.getoption('--deferred-runtime')
    if not isolate and variant is None:
        return
    cache_dir = config.getoption('tn_cache_dir', default=None)
    if isolate and (cache_dir is None or str(cache_dir) == 'None'):
        raise pytest.UsageError('--deferred-isolate-caches requires an explicit --tn_cache_dir')
    if getattr(config, '_deferred_cache_wrappers', None):
        return
    from nemo_text_processing.inverse_text_normalization.inverse_normalize import InverseNormalizer

    config._deferred_cache_wrappers = []
    if isolate:
        cache_root = Path(cache_dir).resolve()
        config._deferred_cache_root = cache_root
        for cls in (Normalizer, InverseNormalizer):
            original, wrapped = _isolated_constructor(cls, cache_root)
            cls.__init__ = wrapped
            config._deferred_cache_wrappers.append((cls, original, wrapped))
    if variant and config.getoption('--deferred-work-dir') is None:
        raise pytest.UsageError('--deferred-work-dir is required with --deferred-runtime')
    original, wrapped = _runtime_constructor(config)
    Normalizer.__init__ = wrapped
    config._deferred_cache_wrappers.append((Normalizer, original, wrapped))


def pytest_unconfigure(config):
    wrappers = getattr(config, '_deferred_cache_wrappers', [])
    while wrappers:
        cls, original, wrapped = wrappers.pop()
        if cls.__init__ is wrapped:
            cls.__init__ = original


def _stock_test_context():
    frame = inspect.currentframe()
    try:
        while frame is not None:
            parts = frame.f_globals.get('__name__', '').split('.')
            if len(parts) >= 4 and parts[:2] == ['tests', 'nemo_text_processing']:
                if parts[2] in TN_LANGUAGES and parts[3].startswith('test_'):
                    return True
            frame = frame.f_back
        return False
    finally:
        del frame


def _runtime_constructor(config):
    original = Normalizer.__init__
    signature = inspect.signature(original)
    variant = config.getoption('--deferred-runtime')
    pairs = {}
    seen = weakref.WeakSet()
    census = Counter()
    config._deferred_mode_census = census
    artifacts = None

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        nonlocal artifacts
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        explicit_runtime = bound.arguments.get('defer_cardinal') or bound.arguments.get('runtime_dir')
        eligible = not explicit_runtime and _stock_test_context()
        result = original(*bound.args, **bound.kwargs)
        if not eligible or self in seen:
            return result
        language = self.lang
        if language not in TN_LANGUAGES:
            return result
        # Audio normalizers retain their existing N-best ranking and caps. In
        # particular, RU's stock suite is not an optimized single-best test.
        if type(self) is not Normalizer:
            seen.add(self)
            census[(language, 'native_audio')] += 1
            return result
        seen.add(self)
        census[(language, variant or 'baseline')] += 1
        if variant is None:
            return result
        settings = {name: value for name, value in bound.arguments.items() if name != 'self'}
        settings.pop('lookahead_dir', None)
        settings.pop('runtime_dir', None)
        settings['defer_cardinal'] = True
        whitelist = settings.get('whitelist')
        identity = dict(settings)
        identity.pop('cache_dir', None)
        identity.pop('overwrite_cache', None)
        if whitelist:
            identity['whitelist'] = hashlib.sha256(Path(whitelist).read_bytes()).hexdigest()
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode('utf-8')).hexdigest()
        if key not in pairs:
            source = Normalizer(**settings)
            if variant == 'raw-lookahead':
                if artifacts is None:
                    work = config.getoption('--deferred-work-dir')
                    work.mkdir(parents=True, exist_ok=True)
                    artifacts = Path(tempfile.mkdtemp(prefix='pytest-' + variant + '-', dir=work))
                directory = artifacts / (language + '-' + key)
                source.export_runtime(directory, lookahead=True)
                source = Normalizer(
                    input_case=self.input_case,
                    lang=language,
                    deterministic=settings['deterministic'],
                    runtime_dir=str(directory),
                    post_process=settings['post_process'],
                    max_number_of_permutations_per_split=settings['max_number_of_permutations_per_split'],
                )
            pairs[key] = source
        source = pairs[key]
        # Retain the exact ordinary instance and all its call-processing
        # settings as fallback; source only supplies the transformed pair.
        baseline = copy.copy(self)
        baseline.parser = TokenParser()
        for name in (
            'tagger',
            'verbalizer',
            'post_processor',
            'cardinal_renderer',
            '_runtime_bundle',
            '_max_numeric_digits',
        ):
            setattr(self, name, getattr(source, name))
        self.defer_cardinal = True
        self._baseline_normalizer = baseline
        return result

    initialize.__signature__ = signature
    return original, initialize


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if hasattr(config, '_deferred_cache_root'):
        terminalreporter.write_line(
            f'Language cache isolation: {config._deferred_cache_root}/isolated/<language>; RW uses cache_dir=None.'
        )
    if hasattr(config, '_deferred_mode_census'):
        rows = [
            dict(language=language, mode=mode, instances=count)
            for (language, mode), count in sorted(config._deferred_mode_census.items())
        ]
        terminalreporter.write_line('Multilingual runtime census: ' + json.dumps(rows, sort_keys=True))
        report_path = config.getoption('--deferred-census-report')
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(
                    {
                        'requested_mode': config.getoption('--deferred-runtime') or 'baseline',
                        'pytest_exitstatus': int(exitstatus),
                        'languages': sorted(TN_LANGUAGES),
                        'observed_instances': rows,
                        'russian_stock_audio': 'native N-best; direct single-best Russian is covered by explicit new API tests',
                        'component_tests': 'explicit constructor modes retained; stock adapter is not applied to them',
                        'adapter_filtering': 'none',
                        'pytest_arguments': list(config.invocation_params.args),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + '\n',
                encoding='utf-8',
            )
