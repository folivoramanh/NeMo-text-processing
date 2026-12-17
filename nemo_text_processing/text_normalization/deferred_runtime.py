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

"""Versioned, paired multilingual TN artifacts with one verification transaction.

Schema 2 retains the original full cardinal relation and ordinary sentence
verbalizer. Schema 1 English exports remain readable with their original paired
raw verbalizer; they do not replay a separate cardinal relation.
"""

import hashlib
import json
import os
import shutil
import tempfile
import threading
import weakref
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import pynini
import pywrapfst

from nemo_text_processing.text_normalization.lookahead import LookaheadTagger, export_lookahead_tagger

SCHEMA_VERSION = 2
GRAMMAR_ABI = 'multilingual_deferred_cardinal_v2'
LEGACY_GRAMMAR_ABI = 'english_deferred_cardinal_v1'
MAX_NUMERIC_DIGITS = 12  # Legacy English schema 1 only.
SUPPORTED_LANGUAGES = frozenset(
    ('en', 'ru', 'de', 'es', 'fr', 'sv', 'hu', 'zh', 'ar', 'hi', 'it', 'hy', 'rw', 'ja', 'vi', 'pt', 'ko')
)
_KIND = 'nemo_deferred_cardinal_runtime'
_TEXT_NORMALIZATION_DIRECTORY = Path(__file__).parent
_ENGLISH_GRAMMAR_DIRECTORY = _TEXT_NORMALIZATION_DIRECTORY / 'en'
_RUNTIME_ONLY_FILES = frozenset(
    (
        '__init__.py',
        'normalize.py',
        'normalize_with_audio.py',
        'deferred_runtime.py',
        'serving.py',
        'optimal_path.py',
        'analysis.py',
        'prefix.py',
        'runtime_cache.py',
        'streaming.py',
        'output.py',
    )
)
_BASE_FILES = {'raw/verbalizer.fst', 'baseline/tagger.fst', 'baseline/verbalizer.fst'}
_LOOKAHEAD_FILES = {'raw/lookahead/tagger.fst', 'raw/lookahead/relabel.pairs', 'raw/lookahead/metadata.json'}
_DESCRIPTORS = weakref.WeakValueDictionary()
_DESCRIPTOR_LOCK = threading.RLock()


def _reset_descriptor_lock():
    global _DESCRIPTOR_LOCK
    _DESCRIPTOR_LOCK = threading.RLock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_reset_descriptor_lock)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(char in '0123456789abcdef' for char in value)


def deferred_cache_suffix(whitelist=None):
    suffix = '_raw_cardinal_v2'
    if whitelist:
        suffix += '_whitelist_' + _sha256(whitelist)
    return suffix


def deferred_cache_directory(cache_dir, language='en'):
    """Namespace only opt-in caches by language and all TN source/data contents."""
    if cache_dir is None or cache_dir == 'None':
        return cache_dir
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f'Unsupported deferred runtime language: {language!r}')
    source_root = _TEXT_NORMALIZATION_DIRECTORY.resolve()
    cache_root = Path(cache_dir).resolve()
    try:
        cache_root.relative_to(source_root)
    except ValueError:
        excluded = None
    else:
        excluded = source_root / 'deferred_cardinal_v2' if cache_root == source_root else cache_root
    digest = hashlib.sha256((GRAMMAR_ABI + '\0' + pynini.__version__ + '\0').encode())
    for path in sorted(source_root.rglob('*')):
        if not path.is_file() or path.suffix not in ('.py', '.tsv', '.far', '.fst'):
            continue
        if path.parent == source_root and path.name in _RUNTIME_ONLY_FILES:
            continue
        if excluded is not None and excluded in path.parents:
            continue
        digest.update(path.relative_to(source_root).as_posix().encode())
        digest.update(b'\0')
        digest.update(_sha256(path).encode('ascii'))
        digest.update(b'\n')
    return str(Path(cache_dir) / 'deferred_cardinal_v2' / language / digest.hexdigest())


def _manifest(directory, expected_sha256=None):
    try:
        data = (Path(directory) / 'manifest.json').read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError('Deferred runtime manifest changed since the bundle was loaded')
        metadata = json.loads(data.decode('utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f'Cannot read deferred runtime bundle {directory}: {error}') from error
    if not isinstance(metadata, dict):
        raise ValueError('Deferred runtime manifest must be a JSON object')
    version = metadata.get('schema_version')
    if type(version) is not int or version not in (1, SCHEMA_VERSION):
        raise ValueError(f'Unsupported deferred runtime schema_version: {version!r}')
    abi = LEGACY_GRAMMAR_ABI if version == 1 else GRAMMAR_ABI
    for key, expected in (('kind', _KIND), ('grammar_abi', abi), ('mode', 'tn'), ('defer_cardinal', True)):
        if type(metadata.get(key)) is not type(expected) or metadata[key] != expected:
            raise ValueError(f'Unsupported deferred runtime {key}: {metadata.get(key)!r}; expected {expected!r}')
    language = metadata.get('language')
    if language not in SUPPORTED_LANGUAGES or (version == 1 and language != 'en'):
        raise ValueError(f'Unsupported deferred runtime language: {language!r}')
    deterministic = metadata.get('deterministic')
    if type(deterministic) is not bool or (not deterministic and (version == 1 or language != 'ru')):
        raise ValueError('Deferred runtime deterministic=False is supported only for Russian single-best TN')
    if language == 'ru' and deterministic:
        raise ValueError('Russian single-best TN requires deterministic=False')
    if metadata.get('input_case') not in ('cased', 'lower_cased'):
        raise ValueError('Unsupported deferred runtime input_case')
    scope = metadata.get('max_numeric_digits')
    if version == 1:
        if type(scope) is not int or scope != MAX_NUMERIC_DIGITS:
            raise ValueError('Unsupported deferred runtime max_numeric_digits')
    elif scope is not None and (type(scope) is not int or scope < 1):
        raise ValueError('Invalid deferred runtime max_numeric_digits')
    if version == SCHEMA_VERSION and metadata.get('native_fst_type') != 'const':
        raise ValueError('Schema 2 requires immutable const native FST artifacts')
    backend = metadata.get('backend')
    if backend not in ('native', 'lookahead'):
        raise ValueError(f'Unsupported deferred runtime backend: {backend!r}')
    if type(metadata.get('post_process')) is not bool:
        raise ValueError('Deferred runtime manifest must specify post_process')
    whitelist = metadata.get('whitelist')
    if not isinstance(whitelist, dict) or whitelist.get('kind') not in ('default', 'custom'):
        raise ValueError('Invalid deferred runtime whitelist metadata')
    if whitelist['kind'] == 'custom' and not _is_digest(whitelist.get('sha256')):
        raise ValueError('Invalid deferred runtime whitelist checksum')
    files = _BASE_FILES | (_LOOKAHEAD_FILES if backend == 'lookahead' else {'raw/tagger.fst'})
    if version == SCHEMA_VERSION:
        if metadata.get('cardinal_contract') != 'full_cardinal_replay_v1':
            raise ValueError('Unsupported deferred runtime cardinal_contract')
        files |= {'raw/cardinal_renderer.fst'}
    if metadata['post_process']:
        files |= {'post_processor.fst'}
    checksums = metadata.get('sha256')
    if (
        not isinstance(checksums, dict)
        or set(checksums) != files
        or any(not _is_digest(x) for x in checksums.values())
    ):
        raise ValueError('Deferred runtime artifact list does not match its configuration')
    return metadata, digest


def _stat_signature(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class BundleDescriptor:
    """Verified artifact identity and shared immutable graphs within one process.

    Explicit loads and pickle restores check the small manifest and file identity
    stamps. Changed files are hashed again; an unchanged bundle is not reread for
    every graph or every worker task. A spawned worker verifies all bytes once;
    a pre-thread fork may inherit an already verified descriptor and graphs.
    This is an integrity check, not an authenticity/signature scheme.
    """

    def __init__(self, directory, metadata, manifest_sha256):
        started = perf_counter()
        self.directory = str(Path(directory).resolve())
        self.metadata = metadata
        self.manifest_sha256 = manifest_sha256
        self._graphs = {}
        self._handles = {}
        self._stamps = {}
        self.timings = {'integrity_ms': 0.0, 'graph_load_ms': 0.0, 'graphs_loaded': 0, 'load_ms': 0.0}
        try:
            for name, expected in metadata['sha256'].items():
                path = Path(self.directory) / name
                before = _stat_signature(path)
                if _sha256(path) != expected:
                    raise ValueError(f'Deferred runtime artifact checksum mismatch: {name}')
                after = _stat_signature(path)
                if before != after:
                    raise ValueError(f'Deferred runtime artifact changed while loading: {name}')
                self._stamps[name] = after
        except OSError as error:
            raise ValueError(f'Cannot read deferred runtime bundle {self.directory}: {error}') from error
        self.timings['integrity_ms'] = (perf_counter() - started) * 1000
        self.timings['load_ms'] = self.timings['integrity_ms']

    def __reduce__(self):
        return _restore_descriptor, (self.directory, self.manifest_sha256)

    def check_identity(self):
        _manifest(self.directory, self.manifest_sha256)
        try:
            for name, expected_stamp in self._stamps.items():
                path = Path(self.directory) / name
                current = _stat_signature(path)
                if current != expected_stamp:
                    if _sha256(path) != self.metadata['sha256'][name]:
                        raise ValueError(f'Deferred runtime artifact checksum mismatch: {name}')
                    if current != _stat_signature(path):
                        raise ValueError(f'Deferred runtime artifact changed while loading: {name}')
                    self._stamps[name] = current
        except OSError as error:
            raise ValueError(f'Cannot read deferred runtime bundle {self.directory}: {error}') from error

    def graph(self, filename):
        if filename not in self.metadata['sha256'] or not filename.endswith('.fst'):
            raise ValueError(f'Graph is not part of the deferred runtime bundle: {filename}')
        path = Path(self.directory) / filename
        if _stat_signature(path) != self._stamps[filename]:
            self.check_identity()
        identity = self.metadata['sha256'][filename]
        if identity not in self._graphs:
            started = perf_counter()
            before = _stat_signature(path)
            try:
                graph = pywrapfst.Fst.read(str(path))
            except pywrapfst.FstIOError as error:
                hint = ' Install the matching OpenFst lookahead plugin.' if 'lookahead' in filename else ''
                raise ValueError(f'Cannot load deferred runtime graph {filename}.{hint}') from error
            if graph.arc_type() != 'standard' or not graph.verify():
                raise ValueError(f'Invalid deferred runtime graph: {filename}')
            if self.metadata['schema_version'] == SCHEMA_VERSION and 'lookahead/' not in filename:
                if graph.fst_type() != 'const':
                    raise ValueError(f'Schema 2 requires an immutable const graph: {filename}')
            if before != _stat_signature(path):
                raise ValueError(f'Deferred runtime artifact changed while loading: {filename}')
            self._graphs[identity] = graph
            self.timings['graphs_loaded'] += 1
            self.timings['graph_load_ms'] += (perf_counter() - started) * 1000
            self.timings['load_ms'] = self.timings['integrity_ms'] + self.timings['graph_load_ms']
        return self._graphs[identity]

    def handle(self, role):
        if role not in self._handles:
            if role == 'tagger' and self.metadata['backend'] == 'lookahead':
                handle = _BundleLookaheadTagger(self)
            else:
                filenames = {
                    'tagger': 'raw/tagger.fst',
                    'verbalizer': 'raw/verbalizer.fst',
                    'baseline_tagger': 'baseline/tagger.fst',
                    'baseline_verbalizer': 'baseline/verbalizer.fst',
                    'cardinal_renderer': 'raw/cardinal_renderer.fst',
                    'post_processor': 'post_processor.fst',
                }
                if role not in filenames:
                    raise ValueError(f'Unknown deferred runtime graph role: {role}')
                handle = _BundleGraph(self, role, filenames[role])
            self._handles[role] = handle
        return self._handles[role]


def _restore_descriptor(directory, manifest_sha256):
    return get_runtime_descriptor(directory, expected_sha256=manifest_sha256)


def get_runtime_descriptor(directory, *, language=None, input_case=None, expected_sha256=None):
    """Validate one bundle transaction, reusing unchanged process-local graphs."""
    directory = str(Path(directory).resolve())
    metadata, digest = _manifest(directory, expected_sha256)
    for key, expected in (('language', language), ('input_case', input_case)):
        if expected is not None and metadata[key] != expected:
            raise ValueError(f'Deferred runtime {key} mismatch: expected {expected!r}, found {metadata[key]!r}')
    with _DESCRIPTOR_LOCK:
        descriptor = _DESCRIPTORS.get((directory, digest))
        if descriptor is None:
            descriptor = BundleDescriptor(directory, metadata, digest)
            _DESCRIPTORS[(directory, digest)] = descriptor
        else:
            descriptor.check_identity()
    return descriptor


def _restore_handle(descriptor, role):
    return descriptor.handle(role)


class _BundleGraph:
    def __init__(self, descriptor, role, filename):
        self.descriptor = descriptor
        self.role = role
        self.filename = filename
        self.directory = descriptor.directory
        self.manifest_sha256 = descriptor.manifest_sha256
        self._fst = descriptor.graph(filename)
        self.content_sha256 = descriptor.metadata['sha256'][filename]

    @property
    def fst(self):
        return self._fst

    def compose(self, escaped_text, *, compose_filter='auto'):
        text = pynini.accep(escaped_text) if isinstance(escaped_text, str) else escaped_text
        return pynini.Fst.from_pywrapfst(pywrapfst.compose(text, self.fst, compose_filter=compose_filter))

    def __reduce__(self):
        return _restore_handle, (self.descriptor, self.role)


class _BundleLookaheadTagger(LookaheadTagger):
    def __init__(self, descriptor):
        self.descriptor = descriptor
        self.role = 'tagger'
        self.bundle_directory = descriptor.directory
        self.bundle_manifest_sha256 = descriptor.manifest_sha256
        self.directory = str(Path(descriptor.directory) / 'raw/lookahead')
        root = descriptor.metadata
        self.expected = {'language': root['language'], 'input_case': root['input_case'], 'mode': 'tn'}
        try:
            self.metadata = json.loads((Path(self.directory) / 'metadata.json').read_text(encoding='utf-8'))
            expected_abi = LEGACY_GRAMMAR_ABI if root['schema_version'] == 1 else GRAMMAR_ABI
            if not isinstance(self.metadata, dict) or self.metadata.get('version') != 1:
                raise ValueError('Unsupported deferred runtime lookahead metadata')
            if self.metadata.get('defer_cardinal') is not True or self.metadata.get('grammar_abi') != expected_abi:
                raise ValueError(
                    'Deferred runtime lookahead metadata must identify the matching deferred-cardinal ABI'
                )
            for key, value in self.expected.items():
                if self.metadata.get(key) != value:
                    raise ValueError(f'Lookahead {key} mismatch')
            nested_hashes = self.metadata.get('sha256', {})
            for name in ('tagger.fst', 'relabel.pairs'):
                if nested_hashes.get(name) != root['sha256']['raw/lookahead/' + name]:
                    raise ValueError(f'Deferred runtime nested lookahead checksum mismatch: {name}')
            self.relabel_pairs = [
                tuple(map(int, line.split()))
                for line in (Path(self.directory) / 'relabel.pairs').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f'Cannot read deferred runtime lookahead metadata: {error}') from error
        if any(len(pair) != 2 or min(pair) < 0 or (0 in pair and pair != (0, 0)) for pair in self.relabel_pairs):
            raise ValueError('Invalid lookahead relabel table')
        if len({old for old, _ in self.relabel_pairs}) != len(self.relabel_pairs):
            raise ValueError('Duplicate source labels in lookahead relabel table')
        self._fst = descriptor.graph('raw/lookahead/tagger.fst')
        if self.fst.fst_type() != 'ilabel_lookahead':
            raise ValueError('Expected an ilabel_lookahead tagger')
        self.content_sha256 = root['sha256']['raw/lookahead/tagger.fst']

    @property
    def fst(self):
        return self._fst

    def __reduce__(self):
        return _restore_handle, (self.descriptor, self.role)


class DeferredRuntime(SimpleNamespace):
    def __reduce__(self):
        return _runtime_from_descriptor, (self.descriptor,)


def _runtime_from_descriptor(descriptor):
    metadata = descriptor.metadata
    runtime = DeferredRuntime(
        tagger=descriptor.handle('tagger'),
        verbalizer=descriptor.handle('verbalizer'),
        baseline_tagger=descriptor.handle('baseline_tagger'),
        baseline_verbalizer=descriptor.handle('baseline_verbalizer'),
        cardinal_renderer=(
            descriptor.handle('cardinal_renderer') if metadata['schema_version'] == SCHEMA_VERSION else None
        ),
        post_processor=descriptor.handle('post_processor') if metadata['post_process'] else None,
        max_numeric_digits=metadata['max_numeric_digits'],
        manifest_sha256=descriptor.manifest_sha256,
        whitelist=metadata['whitelist'],
        deterministic=metadata['deterministic'],
        replay_cardinal=metadata['schema_version'] == SCHEMA_VERSION,
        descriptor=descriptor,
        timings=descriptor.timings,
    )
    descriptor.check_identity()
    return runtime


def load_deferred_runtime(directory, *, language, input_case):
    return _runtime_from_descriptor(get_runtime_descriptor(directory, language=language, input_case=input_case))


def _fst(graph):
    return graph.fst if hasattr(graph, 'fst') else graph


def _write_const(graph, path):
    """Convert representation offline, preserving states, arc order, and weights."""
    graph = _fst(graph)
    if graph.fst_type() != 'const':
        graph = pywrapfst.convert(graph, fst_type='const')
    graph.write(str(path))


def export_deferred_runtime(normalizer, output_dir, *, lookahead=True):
    """Atomically publish schema 2, including full C and original fallback graphs."""
    if not getattr(normalizer, 'defer_cardinal', False) or normalizer.lang not in SUPPORTED_LANGUAGES:
        raise ValueError('Export requires a supported deferred-cardinal TN Normalizer')
    baseline = getattr(normalizer, '_baseline_normalizer', None)
    renderer = getattr(normalizer, 'cardinal_renderer', None)
    if baseline is None or renderer is None:
        raise ValueError(
            'Schema 2 export requires the original baseline and full cardinal_renderer; rebuild legacy sources'
        )
    deterministic = getattr(normalizer, 'deterministic', True)
    if type(deterministic) is not bool or (not deterministic and normalizer.lang != 'ru'):
        raise ValueError('Only Russian supports deterministic=False single-best TN')
    if normalizer.lang == 'ru' and deterministic:
        raise ValueError('Russian single-best TN requires deterministic=False')
    if normalizer.input_case not in ('cased', 'lower_cased') or type(lookahead) is not bool:
        raise ValueError('Invalid deferred runtime input_case or lookahead setting')
    if isinstance(baseline.tagger, LookaheadTagger):
        raise ValueError('The paired baseline must use the original native tagger')
    output_dir = Path(output_dir).absolute()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f'Deferred runtime export already exists: {output_dir}')
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.deferred-runtime-', dir=output_dir.parent) as temporary:
        temporary = Path(temporary)
        (temporary / 'raw').mkdir()
        (temporary / 'baseline').mkdir()
        files = _BASE_FILES | {'raw/cardinal_renderer.fst'}
        if lookahead:
            matcher_dir = temporary / 'raw/lookahead'
            if isinstance(normalizer.tagger, LookaheadTagger):
                if isinstance(normalizer.tagger, _BundleLookaheadTagger):
                    normalizer.tagger.descriptor.check_identity()
                matcher_dir.mkdir()
                for name in ('tagger.fst', 'relabel.pairs', 'metadata.json'):
                    shutil.copyfile(Path(normalizer.tagger.directory) / name, matcher_dir / name)
            else:
                export_lookahead_tagger(
                    _fst(normalizer.tagger),
                    matcher_dir,
                    language=normalizer.lang,
                    input_case=normalizer.input_case,
                    mode='tn',
                )
            nested_path = matcher_dir / 'metadata.json'
            nested = json.loads(nested_path.read_text(encoding='utf-8'))
            nested.update(defer_cardinal=True, grammar_abi=GRAMMAR_ABI)
            nested_path.write_text(json.dumps(nested, indent=2) + '\n', encoding='utf-8')
            files |= _LOOKAHEAD_FILES
        else:
            if isinstance(normalizer.tagger, LookaheadTagger):
                raise ValueError('A loaded lookahead matcher cannot be exported as an ordinary native tagger')
            _write_const(normalizer.tagger, temporary / 'raw/tagger.fst')
            files |= {'raw/tagger.fst'}
        for filename, graph in (
            ('raw/verbalizer.fst', normalizer.verbalizer),
            ('raw/cardinal_renderer.fst', renderer),
            ('baseline/tagger.fst', baseline.tagger),
            ('baseline/verbalizer.fst', baseline.verbalizer),
        ):
            _write_const(graph, temporary / filename)
        post_processor = getattr(normalizer, 'post_processor', None)
        if post_processor is not None:
            _write_const(post_processor, temporary / 'post_processor.fst')
            files |= {'post_processor.fst'}
        previous = getattr(normalizer, '_runtime_bundle', None)
        whitelist = getattr(normalizer, 'whitelist', None)
        if previous is not None:
            whitelist_metadata = previous.whitelist
        elif whitelist:
            digest = getattr(normalizer, '_whitelist_sha256', None) or _sha256(whitelist)
            whitelist_metadata = {'kind': 'custom', 'sha256': digest}
        else:
            whitelist_metadata = {'kind': 'default'}
        metadata = {
            'kind': _KIND,
            'schema_version': SCHEMA_VERSION,
            'grammar_abi': GRAMMAR_ABI,
            'language': normalizer.lang,
            'input_case': normalizer.input_case,
            'mode': 'tn',
            'deterministic': deterministic,
            'defer_cardinal': True,
            'cardinal_contract': 'full_cardinal_replay_v1',
            'native_fst_type': 'const',
            'max_numeric_digits': getattr(normalizer, '_max_numeric_digits', None),
            'backend': 'lookahead' if lookahead else 'native',
            'post_process': post_processor is not None,
            'whitelist': whitelist_metadata,
            'pynini_version': pynini.__version__,
            'sha256': {name: _sha256(temporary / name) for name in sorted(files)},
        }
        (temporary / 'manifest.json').write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + '\n', encoding='utf-8'
        )
        load_deferred_runtime(temporary, language=normalizer.lang, input_case=normalizer.input_case)
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(f'Deferred runtime export already exists: {output_dir}')
        temporary.rename(output_dir)
    return output_dir
