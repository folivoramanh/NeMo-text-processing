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

"""Persistent, process-isolated serving of immutable paired TN bundles.

A local instance serializes calls because Normalizer's parser is mutable. A
process pool loads one normalizer per worker, submitting only texts and flags.
The parent owns a bounded exact-result LRU; its byte limit counts UTF-8 payload
bytes, while its entry limit also bounds Python bookkeeping. No global process
start method is changed. Use a main guard with spawn, and use fork only before
starting application threads on platforms where that is supported.

This serving API requires Pynini's ordinary byte token context, including for
Unicode text, and rejects other caller contexts before cache lookup/dispatch.
It never changes the caller's context. The cache stores exact complete results;
it is not a neural-model KV cache.
"""

import multiprocessing
import os
import threading
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import chain
from queue import Empty
from time import perf_counter

import pynini

from nemo_text_processing.text_normalization.deferred_runtime import get_runtime_descriptor


@dataclass(frozen=True)
class NormalizationResult:
    text: str
    index: int
    fallback_reason: object
    cache_hit: bool
    elapsed_ms: float
    service_ms: float
    queue_ms: float
    worker_pid: int
    language: str


def _require_byte_context():
    # Pynini exposes a context manager but no public current-token-type getter.
    # A non-ASCII literal has two byte labels and one UTF-8/codepoint or symbol
    # label, so this probe distinguishes contexts without overriding either.
    try:
        probe = pynini.accep('é')
        labels = tuple(arc.ilabel for state in probe.states() for arc in probe.arcs(state))
    except Exception as error:
        raise ValueError('ServingNormalizer requires the default byte Pynini token context') from error
    if labels != (195, 169):
        raise ValueError('ServingNormalizer requires the default byte Pynini token context')


def _normalizer_factory(**kwargs):
    from nemo_text_processing.text_normalization.normalize import Normalizer

    return Normalizer(**kwargs)


_WORKER_NORMALIZER = None
_WORKER_CONFIG = None


def _worker_initialize(config, factory, ready, manifest_sha256, startup_gate):
    global _WORKER_NORMALIZER, _WORKER_CONFIG
    started = perf_counter()
    try:
        descriptor = get_runtime_descriptor(config['runtime_dir'], expected_sha256=manifest_sha256)
        _WORKER_NORMALIZER = factory(**config)
        descriptor.check_identity()
        _WORKER_CONFIG = config
        ready.put({'pid': os.getpid(), 'load_ms': (perf_counter() - started) * 1000})
        # Keep every initialized worker occupied until the parent has started
        # the requested capacity. Otherwise a fast first readiness task can
        # make spawn/forkserver reuse one idle process for all startup pings.
        startup_gate.wait()
    except BaseException as error:
        ready.put({'pid': os.getpid(), 'error': repr(error)})
        raise


def _worker_ready():
    return os.getpid()


def _worker_normalize(index, text, flags, submitted):
    started = perf_counter()
    output = _WORKER_NORMALIZER.normalize(text, **flags)
    finished = perf_counter()
    return NormalizationResult(
        text=output,
        index=index,
        fallback_reason=getattr(_WORKER_NORMALIZER, 'last_fallback_reason', None),
        cache_hit=False,
        elapsed_ms=(finished - submitted) * 1000,
        service_ms=(finished - started) * 1000,
        queue_ms=max(0.0, (started - submitted) * 1000),
        worker_pid=os.getpid(),
        language=_WORKER_CONFIG['lang'],
    )


class ServingNormalizer:
    """A frozen bundle/configuration with an exact-result cache and reusable workers.

    ``workers=0`` uses one local serialized normalizer; positive values use a
    persistent process pool. ``start()`` moves worker startup before readiness;
    otherwise the first request includes it. ``normalizer_factory`` is an
    optional picklable callable accepting the same keyword configuration as
    Normalizer, useful for embedding and worker lifecycle tests.

    ``max_pending`` bounds lazy input prefetch and defaults to twice the worker
    count. Applications select one bundle per instance and can construct or
    prewarm only active languages. Timing breakdowns overlap: constructor time
    includes descriptor/normalizer loading, and a cold first query includes
    pool startup unless ``start()`` was called before it.
    """

    def __init__(
        self,
        runtime_dir,
        *,
        language=None,
        input_case=None,
        post_process=None,
        max_number_of_permutations_per_split=729,
        cache_size=1024,
        cache_bytes=16 * 1024 * 1024,
        workers=0,
        max_pending=None,
        start_method='spawn',
        normalizer_factory=None,
        runtime_variant='optimized',
        variant=None,
    ):
        started = perf_counter()
        if variant is not None:
            if runtime_variant != 'optimized' and runtime_variant != variant:
                raise ValueError('variant and runtime_variant disagree')
            runtime_variant = variant
        if runtime_variant not in ('optimized', 'baseline'):
            raise ValueError('runtime_variant must be optimized or baseline')
        for name, value in (('workers', workers), ('cache_size', cache_size), ('cache_bytes', cache_bytes)):
            if type(value) is not int or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if max_pending is not None and (type(max_pending) is not int or max_pending < 1):
            raise ValueError('max_pending must be a positive integer')
        if type(max_number_of_permutations_per_split) is not int or max_number_of_permutations_per_split < 1:
            raise ValueError('max_number_of_permutations_per_split must be positive')
        descriptor_started = perf_counter()
        self.descriptor = get_runtime_descriptor(runtime_dir, language=language, input_case=input_case)
        metadata = self.descriptor.metadata
        if post_process is None:
            post_process = metadata['post_process']
        if type(post_process) is not bool or (
            post_process and not metadata['post_process'] and metadata['language'] in {'en', 'hi', 'ja', 'vi', 'pt'}
        ):
            raise ValueError('Requested post-processing is not present in the runtime bundle')
        self._config = {
            'runtime_dir': self.descriptor.directory,
            'lang': metadata['language'],
            'input_case': metadata['input_case'],
            'post_process': post_process,
            'max_number_of_permutations_per_split': max_number_of_permutations_per_split,
            'deterministic': metadata['deterministic'],
            'runtime_variant': runtime_variant,
        }
        self._identity = (
            self.descriptor.manifest_sha256,
            runtime_variant,
            metadata['language'],
            metadata['input_case'],
            metadata['deterministic'],
            post_process,
            max_number_of_permutations_per_split,
        )
        self._factory = normalizer_factory or _normalizer_factory
        self._workers = workers
        self._max_pending = max_pending if max_pending is not None else max(1, workers * 2)
        self._start_method = start_method
        self._pool = None
        self._ready_queue = None
        self._startup_gate = None
        self._normalizer = None
        self._closed = False
        self._started = False
        self._lock = threading.RLock()
        self._local_lock = threading.Lock()
        self._cache = OrderedDict()
        self._cache_size = cache_size
        self._cache_budget = cache_bytes
        self._cache_used = 0
        self._hits = self._misses = self._bypasses = self._evictions = 0
        self.timings = {
            'constructor_ms': 0.0,
            'descriptor_ms': (perf_counter() - descriptor_started) * 1000,
            'normalizer_load_ms': 0.0,
            'pool_start_ms': 0.0,
            'worker_load_ms': {},
            'first_query_ms': None,
            'first_fallback_ms': None,
            'queries': 0,
        }
        if not workers:
            load_started = perf_counter()
            self._normalizer = self._factory(**self._config)
            self.descriptor.check_identity()
            self._frozen_local = self._local_settings()
            self.timings['normalizer_load_ms'] = (perf_counter() - load_started) * 1000
            self._started = True
        self.timings['constructor_ms'] = (perf_counter() - started) * 1000

    @property
    def settings(self):
        return dict(self._config)

    def _local_settings(self):
        normalizer = self._normalizer
        return (
            id(getattr(normalizer, 'post_processor', None)),
            id(getattr(normalizer, 'tagger', None)),
            id(getattr(normalizer, 'verbalizer', None)),
            id(getattr(normalizer, 'cardinal_renderer', None)),
            getattr(
                normalizer,
                'max_number_of_permutations_per_split',
                self._config['max_number_of_permutations_per_split'],
            ),
            getattr(normalizer, 'lang', self._config['lang']),
            getattr(normalizer, 'input_case', self._config['input_case']),
        )

    def _check_local_settings(self):
        if self._normalizer is not None and self._local_settings() != self._frozen_local:
            raise RuntimeError('Serving configuration changed; construct a new ServingNormalizer instead')

    def start(self, timeout=120.0):
        """Initialize every worker once; return self when the pool is ready."""
        with self._lock:
            if self._closed:
                raise RuntimeError('ServingNormalizer is closed')
            if self._started:
                return self
            _require_byte_context()
            started = perf_counter()
            context = multiprocessing.get_context(self._start_method)
            self._ready_queue = context.Queue()
            self._startup_gate = context.Event()
            self.timings['worker_load_ms'] = {}
            try:
                self._pool = ProcessPoolExecutor(
                    max_workers=self._workers,
                    mp_context=context,
                    initializer=_worker_initialize,
                    initargs=(
                        self._config,
                        self._factory,
                        self._ready_queue,
                        self.descriptor.manifest_sha256,
                        self._startup_gate,
                    ),
                )
                pings = [self._pool.submit(_worker_ready) for _ in range(self._workers)]
                seen = set()
                while len(seen) < self._workers:
                    remaining = timeout - (perf_counter() - started)
                    if remaining <= 0:
                        raise TimeoutError('Timed out initializing normalization workers')
                    try:
                        ready = self._ready_queue.get(timeout=min(remaining, 0.1))
                    except Empty:
                        for future in pings:
                            if future.done() and future.exception() is not None:
                                future.result()
                        continue
                    if 'error' in ready:
                        raise RuntimeError('Normalization worker initialization failed: ' + ready['error'])
                    seen.add(ready['pid'])
                    self.timings['worker_load_ms'][str(ready['pid'])] = ready['load_ms']
                self._startup_gate.set()
                for future in pings:
                    future.result(timeout=max(0.001, timeout - (perf_counter() - started)))
            except BaseException:
                # Release successful initializers before asking the executor
                # to shut down, including failures during ping submission.
                self._startup_gate.set()
                if self._pool is not None:
                    self._pool.shutdown(wait=False)
                self._pool = None
                self._ready_queue.close()
                self._ready_queue = None
                self._startup_gate = None
                raise
            self.timings['pool_start_ms'] = (perf_counter() - started) * 1000
            self._started = True
            return self

    def _key(self, text, flags):
        if not isinstance(text, str):
            raise TypeError('text must be a string')
        return self._identity, text, flags['punct_pre_process'], flags['punct_post_process']

    def _get(self, key, verbose):
        with self._lock:
            if verbose:
                self._bypasses += 1
                return None
            if key in self._cache:
                self._hits += 1
                value = self._cache.pop(key)
                self._cache[key] = value
                return value[0]
            self._misses += 1
            return None

    def _put(self, key, result, verbose):
        if verbose or not self._cache_size or not self._cache_budget:
            return
        size = len(key[1].encode('utf-8')) + len(result.text.encode('utf-8'))
        if result.fallback_reason is not None:
            size += len(str(result.fallback_reason).encode('utf-8'))
        if size > self._cache_budget:
            return
        with self._lock:
            if key in self._cache:
                self._cache_used -= self._cache.pop(key)[1]
            self._cache[key] = ((result.text, result.fallback_reason, result.worker_pid), size)
            self._cache_used += size
            while len(self._cache) > self._cache_size or self._cache_used > self._cache_budget:
                _, (_, removed_size) = self._cache.popitem(last=False)
                self._cache_used -= removed_size
                self._evictions += 1

    def _record(self, result):
        with self._lock:
            self.timings['queries'] += 1
            if self.timings['first_query_ms'] is None:
                self.timings['first_query_ms'] = result.elapsed_ms
            if result.fallback_reason is not None and self.timings['first_fallback_ms'] is None:
                self.timings['first_fallback_ms'] = result.elapsed_ms
        return result

    def _cached_result(self, entry, index, submitted):
        output, reason, pid = entry
        return NormalizationResult(
            output, index, reason, True, (perf_counter() - submitted) * 1000, 0.0, 0.0, pid, self._config['lang']
        )

    def _local_result(self, index, text, flags, submitted):
        with self._local_lock:
            self._check_local_settings()
            started = perf_counter()
            output = self._normalizer.normalize(text, **flags)
            finished = perf_counter()
            return NormalizationResult(
                output,
                index,
                getattr(self._normalizer, 'last_fallback_reason', None),
                False,
                (finished - submitted) * 1000,
                (finished - started) * 1000,
                max(0.0, (started - submitted) * 1000),
                os.getpid(),
                self._config['lang'],
            )

    def iter_results(self, texts, *, ordered=True, verbose=False, punct_pre_process=False, punct_post_process=False):
        """Yield indexed results lazily, with at most ``max_pending`` positions queued.

        Ordered iteration waits only for the first unfinished input position.
        Completion-order iteration can return later ready positions first.
        Cache hits are ready immediately and do not require filling the window.
        """
        call_started = perf_counter()
        _require_byte_context()
        texts = iter(texts)
        try:
            first = next(texts)
        except StopIteration:
            return
        if not isinstance(first, str):
            raise TypeError('text must be a string')
        texts = chain((first,), texts)
        flags = {'verbose': verbose, 'punct_pre_process': punct_pre_process, 'punct_post_process': punct_post_process}
        if any(type(value) is not bool for value in flags.values()):
            raise TypeError('Normalization processing flags must be booleans')
        # A cache hit must not hide replacement/corruption of the selected
        # bundle. Unchanged files require only manifest/stamp checks, not reads
        # of the large FST payloads; a changed stamp triggers checksum checking.
        self.descriptor.check_identity()
        first_start = not self._started
        self.start()
        self._check_local_settings()

        def prepare(index, text):
            submitted = call_started if first_start and index == 0 else perf_counter()
            key = self._key(text, flags)
            cached = self._get(key, verbose)
            if cached is not None:
                return index, key, submitted, self._cached_result(cached, index, submitted)
            if not self._workers:
                result = self._local_result(index, text, flags, submitted)
                self._put(key, result, verbose)
                return index, key, submitted, result
            future = self._pool.submit(_worker_normalize, index, text, flags, submitted)
            return index, key, submitted, future

        if not self._workers:
            for index, text in enumerate(texts):
                yield self._record(prepare(index, text)[3])
            return

        def completed(item):
            index, key, submitted, value = item
            hit = isinstance(value, NormalizationResult)
            result = value if hit else value.result()
            result = NormalizationResult(
                result.text,
                index,
                result.fallback_reason,
                hit,
                (perf_counter() - submitted) * 1000,
                result.service_ms,
                result.queue_ms,
                result.worker_pid,
                result.language,
            )
            if not hit:
                self._put(key, result, verbose)
            return self._record(result)

        pending = OrderedDict()
        inputs = enumerate(texts)
        exhausted = False
        try:
            while pending or not exhausted:
                # Drain ready results before reading more input. This is
                # essential for a cached first item and for bounded TTFA on a
                # large or lazy request iterable.
                ready = None
                for index, item in pending.items():
                    value = item[3]
                    if isinstance(value, NormalizationResult) or value.done():
                        ready = index
                        break
                    if ordered:
                        break
                if ready is not None:
                    yield completed(pending.pop(ready))
                    continue
                if not exhausted and len(pending) < self._max_pending:
                    try:
                        index, text = next(inputs)
                    except StopIteration:
                        exhausted = True
                    else:
                        pending[index] = prepare(index, text)
                    continue
                if not pending:
                    break
                if ordered:
                    index = next(iter(pending))
                else:
                    futures = {item[3]: index for index, item in pending.items()}
                    index = futures[next(as_completed(futures))]
                yield completed(pending.pop(index))
        finally:
            # A caller may close the iterator after its first response. Do not
            # leave an unbounded tail of work behind it; already running calls
            # may finish, while queued calls can be cancelled safely.
            for item in pending.values():
                if not isinstance(item[3], NormalizationResult):
                    item[3].cancel()

    def normalize_with_info(self, text, **flags):
        return next(self.iter_results([text], **flags))

    def normalize(self, text, **flags):
        return self.normalize_with_info(text, **flags).text

    def normalize_list(self, texts, **flags):
        return [result.text for result in self.iter_results(texts, ordered=True, **flags)]

    def warmup(self, texts, **flags):
        self.start()
        return list(self.iter_results(texts, **flags))

    def cache_info(self):
        with self._lock:
            return {
                'hits': self._hits,
                'misses': self._misses,
                'bypasses': self._bypasses,
                'evictions': self._evictions,
                'entries': len(self._cache),
                'bytes': self._cache_used,
                'max_entries': self._cache_size,
                'max_bytes': self._cache_budget,
            }

    def clear_cache(self):
        with self._lock:
            self._cache.clear()
            self._cache_used = 0

    def close(self, wait=True):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._startup_gate is not None:
                self._startup_gate.set()
            if self._pool is not None:
                self._pool.shutdown(wait=wait)
                self._pool = None
            if self._ready_queue is not None:
                self._ready_queue.close()
                self._ready_queue = None
            self._startup_gate = None

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
