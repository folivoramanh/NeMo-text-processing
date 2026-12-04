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

"""Measure paired multilingual serving startup, result cache, and worker latency.

All modes use ServingNormalizer at the same layer. Each cold sample starts a
fresh Python process; OS filesystem caches are not flushed. Default probes are
an explicitly small differential workload, not the full stock accuracy suite.
Supply JSONL objects with language, text, and optional expected/call_flags for a
held-out corpus. Run the complete unfiltered pytest matrix separately.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from time import get_clock_info, perf_counter

LANGUAGES = ('ar', 'de', 'en', 'es', 'fr', 'hi', 'hu', 'hy', 'it', 'ja', 'ko', 'pt', 'ru', 'rw', 'sv', 'vi', 'zh')
MODES = ('baseline', 'raw', 'raw-lookahead')
_RESULT_PREFIX = 'NEMO_BENCH_RESULT='


def distribution(values):
    values = sorted(values)
    if not values:
        return {'count': 0, 'mean_ms': None, 'p50_ms': None, 'p95_ms': None}
    return {
        'count': len(values),
        'mean_ms': statistics.mean(values),
        'p50_ms': statistics.median(values),
        'p95_ms': values[max(0, (95 * len(values) + 99) // 100 - 1)],
    }


def _peak_rss():
    unit = 1 if sys.platform == 'darwin' else 1024
    return {
        'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit,
        'largest_child_peak_rss_bytes': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * unit,
        'note': 'high-water marks; child metric is not the sum of concurrently resident workers',
    }


def _outcome(normalize, case):
    try:
        return {'output': normalize(case['text'], **case.get('call_flags', {}))}
    except Exception as error:
        return {'error': type(error).__name__, 'module': type(error).__module__, 'message': str(error)}


def _far_snapshot(directory):
    return (
        {
            str(path.relative_to(directory)): (path.stat().st_size, path.stat().st_mtime_ns)
            for path in directory.rglob('*.far')
        }
        if directory is not None and directory.exists()
        else {}
    )


def _prepare(payload):
    imported = perf_counter()
    from nemo_text_processing.text_normalization.normalize import Normalizer

    import_ms = (perf_counter() - imported) * 1000
    language = payload['language']
    directory = Path(payload['directory'])
    cache = Path(payload['cache']) / language if language != 'rw' else None
    settings = dict(
        lang=language,
        input_case=payload['input_case'],
        deterministic=language != 'ru',
        cache_dir=str(cache) if cache is not None else None,
        post_process=payload['post_process'],
    )
    before = _far_snapshot(cache)
    started = perf_counter()
    baseline = Normalizer(**settings)
    baseline_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    first_baseline_output = _outcome(baseline.normalize, payload['cases'][0])
    baseline_first_call_ms = (perf_counter() - started) * 1000
    baseline_first_response_ms = (perf_counter() - payload['parent_started_counter']) * 1000
    baseline_outputs = [first_baseline_output] + [_outcome(baseline.normalize, case) for case in payload['cases'][1:]]
    started = perf_counter()
    raw = Normalizer(**settings, defer_cardinal=True)
    raw_ms = (perf_counter() - started) * 1000
    after = _far_snapshot(cache)
    bundles = {}
    exports = {}
    for backend in ('native', 'lookahead'):
        if backend == 'lookahead' and 'raw-lookahead' not in payload['modes']:
            continue
        path = directory / backend
        started = perf_counter()
        raw.export_runtime(path, lookahead=backend == 'lookahead')
        exports[backend] = (perf_counter() - started) * 1000
        bundles[backend] = str(path)
    raw_outputs = [_outcome(raw.normalize, case) for case in payload['cases']]
    reasons = []
    for case in payload['cases']:
        _outcome(raw.normalize, case)
        reasons.append(getattr(raw, 'last_fallback_reason', None))
    return {
        'language': language,
        'input_case': payload['input_case'],
        'requested_post_process': payload['post_process'],
        'effective_post_process': raw.post_processor is not None,
        'bundles': bundles,
        'source_import_ms': import_ms,
        'ordinary_constructor_ms': baseline_ms,
        'ordinary_first_call_ms': baseline_first_call_ms,
        'ordinary_first_result': first_baseline_output,
        'ordinary_first_input': payload['cases'][0],
        'ordinary_first_response_from_process_launch_ms': baseline_first_response_ms,
        'raw_constructor_ms': raw_ms,
        'export_ms': exports,
        'cache': {
            'enabled': cache is not None,
            'status': (
                'disabled'
                if cache is None
                else (
                    'populated_or_changed'
                    if before != after
                    else 'unchanged_existing' if before else 'empty_no_artifacts'
                )
            ),
            'files_before': len(before),
            'files_after': len(after),
            'files_created': len(set(after) - set(before)),
            'files_changed': sum(before.get(k) != v for k, v in after.items()),
            'interpretation': 'existing FARs may be warm; construction is not a cold-load measurement',
        },
        'baseline_outputs': baseline_outputs,
        'source_raw_outputs': raw_outputs,
        'baseline_expected_failures': [
            {'index': index, 'input': case['text'], 'expected': case['expected'], 'actual': outcome}
            for index, (case, outcome) in enumerate(zip(payload['cases'], baseline_outputs))
            if case.get('expected') is not None
            and outcome.get('output')
            not in (case['expected'] if isinstance(case['expected'], list) else [case['expected']])
        ],
        'baseline_execution_errors': [
            dict(index=index, **outcome) for index, outcome in enumerate(baseline_outputs) if 'error' in outcome
        ],
        'fallbacks': dict(Counter(reason for reason in reasons if reason)),
        'first_fallback_case': next((case for case, reason in zip(payload['cases'], reasons) if reason), None),
        'first_ambiguous_case': next(
            (case for case, reason in zip(payload['cases'], reasons) if reason == 'ambiguous_rewrite'), None
        ),
    }


def _serve(payload):
    imported = perf_counter()
    from nemo_text_processing.text_normalization.serving import ServingNormalizer

    import_ms = (perf_counter() - imported) * 1000
    settings = dict(
        runtime_variant='baseline' if payload['mode'] == 'baseline' else 'optimized',
        workers=payload['workers'],
        cache_size=payload['cache_size'],
        max_pending=payload.get('max_pending'),
    )
    performance_cases = [payload['cases'][index] for index in payload['valid_indices']]
    if not performance_cases:
        raise ValueError('No successful native inputs are available for latency or throughput measurement')
    created = perf_counter()
    serving = ServingNormalizer(payload['bundle'], **settings)
    constructor_ms = (perf_counter() - created) * 1000
    try:
        started = perf_counter()
        serving.start()
        start_ms = (perf_counter() - started) * 1000
        first_case = performance_cases[0]
        started = perf_counter()
        first_output = _outcome(serving.normalize, first_case)
        first_call_ms = (perf_counter() - started) * 1000
        first_response_parent_ms = (perf_counter() - payload['parent_started_counter']) * 1000
        fallback_ms = None
        fallback_reason = None
        if payload.get('fallback_case'):
            fallback_case = payload['fallback_case']
            if (fallback_case['text'], fallback_case.get('call_flags', {})) == (
                first_case['text'],
                first_case.get('call_flags', {}),
            ):
                fallback_ms = first_call_ms
                fallback_reason = serving.normalize_with_info(
                    fallback_case['text'], **fallback_case.get('call_flags', {})
                ).fallback_reason
            else:
                started = perf_counter()
                fallback_info = serving.normalize_with_info(
                    fallback_case['text'], **fallback_case.get('call_flags', {})
                )
                fallback_ms = (perf_counter() - started) * 1000
                fallback_reason = fallback_info.fallback_reason
        started = perf_counter()
        hit = serving.normalize_with_info(first_case['text'], **first_case.get('call_flags', {}))
        cache_hit_ms = (perf_counter() - started) * 1000
        outputs = [_outcome(serving.normalize, case) for case in payload['cases']]
        timings = dict(serving.timings)
        bundle_timings = dict(serving.descriptor.timings)
        cache = serving.cache_info()
    finally:
        serving.close()
    # Throughput bypasses result caching and uses a fresh persistent pool.
    with ServingNormalizer(payload['bundle'], **{**settings, 'cache_size': 0}) as serving:
        serving.start()
        serving.warmup([case['text'] for case in performance_cases[: payload['warmup']]])
        # A common flag set is required so every queued task has identical
        # settings. Mixed flag corpora still receive full serial parity above.
        flag_groups = {}
        for case in performance_cases:
            key = json.dumps(case.get('call_flags', {}), sort_keys=True)
            flag_groups.setdefault(key, []).append(case['text'])
        samples = []
        load_differences = []
        expected = {
            (case['text'], json.dumps(case.get('call_flags', {}), sort_keys=True)): outcome
            for case, outcome in zip(payload['cases'], outputs)
        }
        wall_seconds = 0.0
        for flags, texts in flag_groups.items():
            texts = texts * payload['repeats']
            started = perf_counter()
            results = list(serving.iter_results(texts, ordered=False, **json.loads(flags)))
            wall_seconds += perf_counter() - started
            samples.extend(results)
            for result in results:
                before = expected[(texts[result.index], flags)]
                if before != {'output': result.text}:
                    load_differences.append(
                        {
                            'input': texts[result.index],
                            'call_flags': json.loads(flags),
                            'baseline': before,
                            'candidate': {'output': result.text},
                        }
                    )
        queue = distribution([result.queue_ms for result in samples])
        service = distribution([result.service_ms for result in samples])
        elapsed = distribution([result.elapsed_ms for result in samples])
    return {
        'mode': payload['mode'],
        'import_ms': import_ms,
        'constructor_ms': constructor_ms,
        'pool_start_ms': start_ms,
        'first_call_ms': first_call_ms,
        'first_response_from_constructor_ms': constructor_ms + start_ms + first_call_ms,
        'first_response_from_process_launch_ms': first_response_parent_ms,
        'first_ambiguous_input_ms': fallback_ms,
        'first_ambiguous_input_fallback_reason': fallback_reason,
        'first_fallback_ms': fallback_ms if fallback_reason is not None else None,
        'cache_probe_ms': cache_hit_ms,
        'cache_hit_ms': cache_hit_ms if hit.cache_hit else None,
        'cache_hit_observed': hit.cache_hit,
        'first_output': first_output,
        'outputs': outputs,
        'timings': timings,
        'parent_bundle_timings': bundle_timings,
        'cache_info': cache,
        'memory': _peak_rss(),
        'load': {
            'workers': payload['workers'],
            'max_pending': payload.get('max_pending') or max(1, payload['workers'] * 2),
            'tasks': len(samples),
            'valid_unique_cases': len(performance_cases),
            'excluded_baseline_error_cases': payload['baseline_errors'],
            'wall_seconds': wall_seconds,
            'completed_per_second': len(samples) / wall_seconds if wall_seconds else None,
            'queue': queue,
            'service': service,
            'end_to_end': elapsed,
            'differences': load_differences,
            'arrival_model': 'bounded corpus submitted to persistent worker pool; no external network',
        },
    }


def _subprocess(payload, timeout):
    # Corpora can exceed the OS command-line argument limit. The payload is
    # materialized before starting the subprocess-startup clock.
    with tempfile.TemporaryDirectory(prefix='nemo-runtime-benchmark-job-') as temporary:
        filename = Path(temporary) / 'payload.json'
        filename.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        started = perf_counter()
        environment = dict(os.environ, NEMO_BENCH_PARENT_STARTED_COUNTER=repr(started))
        process = subprocess.run(
            [
                sys.executable,
                '-m',
                'tools.text_processing_deployment.benchmark_multilingual_runtime',
                '--_worker-input',
                str(filename),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=environment,
        )
    lines = [line[len(_RESULT_PREFIX) :] for line in process.stdout.splitlines() if line.startswith(_RESULT_PREFIX)]
    if process.returncode or not lines:
        raise RuntimeError(f'Benchmark child failed ({process.returncode}):\n{process.stdout}\n{process.stderr}')
    result = json.loads(lines[-1])
    result['process_wall_ms'] = (perf_counter() - started) * 1000
    return result


def _environment():
    versions = {}
    for package in ('pynini', 'pytest', 'joblib'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
    changes = subprocess.run(['git', 'diff', '--binary'], capture_output=True)
    status = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True)
    untracked = subprocess.run(
        ['git', 'ls-files', '--others', '--exclude-standard', '-z'], capture_output=True, text=True
    )
    hashes = {
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in untracked.stdout.split('\0')
        if name and Path(name).is_file()
    }
    conda_openfst = []
    for path in (Path(sys.prefix) / 'conda-meta').glob('openfst-*.json'):
        data = json.loads(path.read_text(encoding='utf-8'))
        conda_openfst.append({key: data.get(key) for key in ('name', 'version', 'build', 'subdir')})
    return {
        'python': sys.version,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'cpu_count': os.cpu_count(),
        'versions': versions,
        'commit': revision.stdout.strip(),
        'workspace_status': status.stdout.splitlines(),
        'tracked_diff_sha256': hashlib.sha256(changes.stdout).hexdigest(),
        'untracked_file_sha256': hashes,
        'conda_openfst': conda_openfst,
        'timer': get_clock_info('perf_counter').implementation,
        'comparison_layer': 'same ServingNormalizer; baseline selects original graphs from the paired bundle',
        'baseline_load_scope': 'Serving baseline validates and loads the complete paired bundle, including raw '
        'graphs. Separate ordinary_* preparation timings measure the source Normalizer before raw construction '
        'or bundle export; its first result can be a native rejection and is recorded explicitly.',
        'cold_definition': 'fresh Python process; operating-system filesystem caches remain uncontrolled',
        'ttfa_definition': 'first complete normalized response; no audio or token streaming is measured',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--languages', nargs='+', choices=LANGUAGES, default=list(LANGUAGES))
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    parser.add_argument('--work-dir', type=Path)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--cases-jsonl', type=Path)
    parser.add_argument('--no-post-process', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--max-pending', type=int)
    parser.add_argument('--cache-size', type=int, default=1024)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--cold-repeats', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=1800)
    parser.add_argument('--_worker-payload', help=argparse.SUPPRESS)
    parser.add_argument('--_worker-input', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._worker_payload or args._worker_input:
        payload = json.loads(
            args._worker_input.read_text(encoding='utf-8') if args._worker_input else args._worker_payload
        )
        payload['parent_started_counter'] = float(
            os.environ.get('NEMO_BENCH_PARENT_STARTED_COUNTER', repr(perf_counter()))
        )
        result = _prepare(payload) if payload['action'] == 'prepare' else _serve(payload)
        print(_RESULT_PREFIX + json.dumps(result, ensure_ascii=False))
        return 0
    if args.work_dir is None or args.report is None:
        parser.error('--work-dir and --report are required')
    if (
        args.workers < 0
        or args.cache_size < 0
        or args.repeats < 1
        or args.cold_repeats < 1
        or args.warmup < 0
        or args.timeout <= 0
    ):
        parser.error('workers/cache-size/warmup must be nonnegative; repeats/cold-repeats must be positive')
    if args.max_pending is not None and args.max_pending < 1:
        parser.error('--max-pending must be positive')
    supplied = []
    if args.cases_jsonl:
        supplied = [json.loads(line) for line in args.cases_jsonl.read_text(encoding='utf-8').splitlines() if line]
        for index, case in enumerate(supplied, 1):
            if (
                not isinstance(case, dict)
                or not isinstance(case.get('text'), str)
                or case.get('language') not in LANGUAGES
            ):
                parser.error(f'JSONL row {index} requires a supported language and string text')
            if set(case) - {'language', 'text', 'expected', 'call_flags', 'source'}:
                parser.error(f'JSONL row {index} has unsupported keys; use --no-post-process for constructor settings')
            flags = case.get('call_flags', {})
            if not isinstance(flags, dict) or set(flags) - {'verbose', 'punct_pre_process', 'punct_post_process'}:
                parser.error(f'JSONL row {index} has unsupported call_flags')
            if any(type(value) is not bool for value in flags.values()):
                parser.error(f'JSONL row {index} call_flags must be boolean')
    args.work_dir.mkdir(parents=True, exist_ok=True)
    artifacts = Path(tempfile.mkdtemp(prefix='multilingual-', dir=args.work_dir)).resolve()
    report = {
        'environment': _environment(),
        'artifacts': str(artifacts),
        'languages': {},
        'differences': [],
        'errors': [],
        'baseline_execution_errors': [],
    }
    for language in args.languages:
        cases = [case for case in supplied if case['language'] == language]
        if not args.cases_jsonl:
            cases = [
                {'language': language, 'text': text}
                for text in ['0', '12', '42', '123', '-12', '1,234', '1.234', '3명', '[12] e\u0301', '31/31/100']
            ]
        if not args.cases_jsonl and language == 'en':
            cases.append(
                {
                    'language': language,
                    'text': 'On November 20, 2026, we shipped 125 packages weighing 12.5 kg each to 3 offices, '
                    'and the total cost was $2,450.75, including a 7.5% delivery charge for overnight service.',
                }
            )
        if not cases:
            report['errors'].append({'language': language, 'error': 'No supplied cases for requested language'})
            continue
        try:
            preparation = _subprocess(
                {
                    'action': 'prepare',
                    'language': language,
                    'cases': cases,
                    'input_case': 'lower_cased' if language in ('hy', 'ko') else 'cased',
                    'post_process': not args.no_post_process,
                    'directory': str(artifacts / language),
                    'cache': str((args.cache_dir or args.work_dir / 'grammars').resolve()),
                    'modes': args.modes,
                },
                args.timeout,
            )
            records = {
                'preparation': preparation,
                'modes': {},
                'corpus_sha256': hashlib.sha256(
                    json.dumps(cases, sort_keys=True, ensure_ascii=False).encode()
                ).hexdigest(),
            }
            report['languages'][language] = records
            report['baseline_execution_errors'].extend(
                dict(language=language, input=cases[error['index']], **error)
                for error in preparation['baseline_execution_errors']
            )
            for index, (before, after) in enumerate(
                zip(preparation['baseline_outputs'], preparation['source_raw_outputs'])
            ):
                if before != after:
                    report['differences'].append(
                        {
                            'language': language,
                            'mode': 'source_raw',
                            'index': index,
                            'input': cases[index],
                            'baseline': before,
                            'candidate': after,
                        }
                    )
            for mode in args.modes:
                backend = 'lookahead' if mode == 'raw-lookahead' else 'native'
                samples = [
                    _subprocess(
                        {
                            'action': 'serve',
                            'bundle': preparation['bundles'][backend],
                            'mode': mode,
                            'cases': cases,
                            'valid_indices': [
                                index
                                for index, output in enumerate(preparation['baseline_outputs'])
                                if 'output' in output
                            ],
                            'baseline_errors': preparation['baseline_execution_errors'],
                            'fallback_case': preparation['first_ambiguous_case'],
                            'workers': args.workers,
                            'max_pending': args.max_pending,
                            'cache_size': args.cache_size,
                            'repeats': args.repeats,
                            'warmup': args.warmup,
                        },
                        args.timeout,
                    )
                    for _ in range(args.cold_repeats)
                ]
                records['modes'][mode] = {
                    'samples': samples,
                    'successful_output_matches_per_run': [
                        sum(
                            'output' in before and before == after
                            for before, after in zip(preparation['baseline_outputs'], sample['outputs'])
                        )
                        for sample in samples
                    ],
                    'matching_native_rejections_per_run': [
                        sum(
                            'error' in before and before == after
                            for before, after in zip(preparation['baseline_outputs'], sample['outputs'])
                        )
                        for sample in samples
                    ],
                    'fresh_process_first_response': distribution(
                        [s['first_response_from_process_launch_ms'] for s in samples]
                    ),
                    'complete_child_run': distribution([s['process_wall_ms'] for s in samples]),
                    'first_call': distribution([s['first_call_ms'] for s in samples]),
                    'constructor': distribution([s['constructor_ms'] for s in samples]),
                    'pool_start': distribution([s['pool_start_ms'] for s in samples]),
                    'cache_hit': distribution([s['cache_hit_ms'] for s in samples if s['cache_hit_ms'] is not None]),
                    'first_ambiguous_input': distribution(
                        [s['first_ambiguous_input_ms'] for s in samples if s['first_ambiguous_input_ms'] is not None]
                    ),
                    'first_fallback': distribution(
                        [s['first_fallback_ms'] for s in samples if s['first_fallback_ms'] is not None]
                    ),
                }
                for run, sample in enumerate(samples):
                    report['differences'].extend(
                        {'language': language, 'mode': mode, 'run': run, 'stage': 'parallel', **difference}
                        for difference in sample['load']['differences']
                    )
                    for index, (before, after) in enumerate(zip(preparation['baseline_outputs'], sample['outputs'])):
                        if before != after:
                            report['differences'].append(
                                {
                                    'language': language,
                                    'mode': mode,
                                    'run': run,
                                    'index': index,
                                    'input': cases[index],
                                    'baseline': before,
                                    'candidate': after,
                                }
                            )
        except Exception as error:
            report['errors'].append({'language': language, 'error': type(error).__name__, 'message': str(error)})
        finally:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report['parity_passed'] = not report['differences'] and not report['errors']
    report['error_free'] = not report['errors'] and not report['baseline_execution_errors']
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(
        json.dumps(
            {
                'languages': list(report['languages']),
                'differences': len(report['differences']),
                'errors': len(report['errors']),
                'baseline_execution_errors': len(report['baseline_execution_errors']),
                'parity_passed': report['parity_passed'],
                'error_free': report['error_free'],
                'report': str(args.report),
            },
            indent=2,
        )
    )
    return int(bool(report['differences'] or report['errors']))


if __name__ == '__main__':
    raise SystemExit(main())
