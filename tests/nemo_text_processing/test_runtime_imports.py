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

"""Fresh-interpreter startup checks without source grammar construction."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit
_ROOT = Path(__file__).resolve().parents[2]


def _fresh_python(source, *arguments):
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONPATH'] = str(_ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    completed = subprocess.run(
        [sys.executable, '-c', textwrap.dedent(source), *(str(arg) for arg in arguments)],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + '\n' + completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_package_exports_and_introspection_are_lazy():
    result = _fresh_python(
        '''
        import json, sys
        import nemo_text_processing.text_normalization as package
        assert set(package.__all__) == {'Normalizer', 'NormalizerWithAudio'}
        assert set(package.__all__) <= set(dir(package))
        assert getattr(package, 'unknown_export', None) is None
        assert 'nemo_text_processing.text_normalization.normalize' not in sys.modules
        assert 'nemo_text_processing.text_normalization.normalize_with_audio' not in sys.modules
        print(json.dumps({'lazy': True}))
        '''
    )
    assert result == {'lazy': True}


def test_serving_import_does_not_load_source_or_audio_normalizers():
    result = _fresh_python(
        '''
        import json, sys
        import nemo_text_processing.text_normalization.serving
        absent = ('joblib', 'numpy', 'sacremoses', 'editdistance', 'cdifflib',
                  'nemo_text_processing.text_normalization.normalize',
                  'nemo_text_processing.text_normalization.normalize_with_audio')
        assert not any(name in sys.modules for name in absent)
        print(json.dumps({'source_and_audio_unloaded': True}))
        '''
    )
    assert result == {'source_and_audio_unloaded': True}


def test_explicit_and_star_exports_keep_class_identity_and_pickle_paths():
    result = _fresh_python(
        '''
        import json, pickle, sys
        from nemo_text_processing.text_normalization import Normalizer
        from nemo_text_processing.text_normalization.normalize import Normalizer as DirectNormalizer
        assert Normalizer is DirectNormalizer
        assert 'nemo_text_processing.text_normalization.normalize_with_audio' not in sys.modules
        from nemo_text_processing.text_normalization import NormalizerWithAudio
        from nemo_text_processing.text_normalization.normalize_with_audio import NormalizerWithAudio as DirectAudio
        assert NormalizerWithAudio is DirectAudio
        for cls in (Normalizer, NormalizerWithAudio):
            assert pickle.loads(pickle.dumps(cls)) is cls
        namespace = {}
        exec('from nemo_text_processing.text_normalization import *', namespace)
        assert namespace['Normalizer'] is DirectNormalizer
        assert namespace['NormalizerWithAudio'] is DirectAudio
        print(json.dumps({'identities_and_pickle': True}))
        '''
    )
    assert result == {'identities_and_pickle': True}


@pytest.fixture
def punctuation_bundle(tmp_path):
    import pynini

    from nemo_text_processing.text_normalization.deferred_runtime import export_deferred_runtime
    from nemo_text_processing.text_normalization.normalize import Normalizer
    from nemo_text_processing.text_normalization.token_parser import TokenParser

    text = 'Hà Nội, 42!'
    before = 'tokens { name: "Hà Nội" } tokens { name: "," } '
    after = ' tokens { name: "!" }'
    native = before + 'tokens { cardinal { integer: "forty two" } }' + after
    raw = before + 'tokens { cardinal { raw_value: "42" } }' + after
    parser = TokenParser()
    parser(native)
    helper = Normalizer.__new__(Normalizer)
    serialized = next(helper.generate_permutations(parser.parse()))

    def graph(source, target):
        return SimpleNamespace(fst=pynini.cross(pynini.escape(source), pynini.escape(target)))

    verbalizer = graph(serialized, 'Hà Nội , forty two !')
    source = SimpleNamespace(
        lang='en',
        input_case='cased',
        deterministic=True,
        defer_cardinal=True,
        whitelist=None,
        post_processor=None,
        _max_numeric_digits=12,
        tagger=graph(text, raw),
        verbalizer=verbalizer,
        cardinal_renderer=graph('42', 'cardinal { integer: "forty two" }'),
        _baseline_normalizer=SimpleNamespace(tagger=graph(text, native), verbalizer=verbalizer),
    )
    return export_deferred_runtime(source, tmp_path / 'punctuation-runtime', lookahead=False)


def test_compiled_normalization_defers_moses_until_actual_punctuation_request(punctuation_bundle):
    result = _fresh_python(
        '''
        import json, sys
        from nemo_text_processing.text_normalization.normalize import Normalizer
        absent = ('joblib', 'numpy', 'sacremoses',
                  'nemo_text_processing.text_normalization.normalize_with_audio')
        assert not any(name in sys.modules for name in absent)
        options = dict(input_case='cased', lang='en', runtime_dir=sys.argv[1], post_process=False)
        optimized = Normalizer(**options)
        baseline = Normalizer(**options, runtime_variant='baseline')
        text = 'Hà Nội, 42!'
        assert optimized.normalize(text) == baseline.normalize(text) == 'Hà Nội , forty two !'
        assert not any(name in sys.modules for name in absent)
        actual = optimized.normalize(text, punct_post_process=True)
        assert 'sacremoses' in sys.modules
        assert actual == baseline.normalize(text, punct_post_process=True) == 'Hà Nội, forty two!'
        assert 'nemo_text_processing.text_normalization.normalize_with_audio' not in sys.modules
        print(json.dumps({'output': actual, 'moses_loaded_on_demand': True}, ensure_ascii=False))
        ''',
        punctuation_bundle,
    )
    assert result == {'output': 'Hà Nội, forty two!', 'moses_loaded_on_demand': True}


def test_cache_fingerprint_tracks_fst_resources_and_only_ignores_runtime_root_init(tmp_path, monkeypatch):
    import nemo_text_processing.text_normalization.deferred_runtime as runtime

    source = tmp_path / 'source'
    resource = source / 'ru/data/utils/g.fst'
    resource.parent.mkdir(parents=True)
    resource.write_bytes(b'original resource')
    (source / '__init__.py').write_text('runtime dispatch A')
    monkeypatch.setattr(runtime, '_TEXT_NORMALIZATION_DIRECTORY', source)
    original = runtime.deferred_cache_directory(tmp_path / 'cache', language='ru')
    (source / '__init__.py').write_text('runtime dispatch B')
    assert original == runtime.deferred_cache_directory(tmp_path / 'cache', language='ru')
    resource.write_bytes(b'updated resource')
    changed = runtime.deferred_cache_directory(tmp_path / 'cache', language='ru')
    assert original != changed
    (source / 'ru/__init__.py').write_text('grammar initialization')
    assert changed != runtime.deferred_cache_directory(tmp_path / 'cache', language='ru')
