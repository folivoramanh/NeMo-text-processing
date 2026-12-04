# Multilingual runtime measurements

December 4, 2026; macOS 26.7.1 arm64, 10 logical CPUs, Python 3.12.2,
Pynini 2.1.6.post1 / OpenFst 1.8.3. These are local normalized-text
measurements. No audio generation, network delivery, or token streaming was
measured. They do not establish end-to-end audio TTFA or a universal speedup.

## Workload and correctness

The [explicit corpus](multilingual_runtime_cases.jsonl) contains 196 small
number, native-digit, counter, punctuation, Unicode, serial, and sentence
probes across all 17 TN languages. It includes the Vietnamese cache-pair and
Chinese cold-construction regressions. It reuses regression probes and is not
a held-out production corpus. Russian uses single-best deterministic=False.

Both local and two-worker runs execute all three profiles in three fresh
subprocesses each. Every source/raw and compiled output or error matches the
native reference. All 70,200 bulk-load outputs match, and all 306 explicit
result-cache probes hit. The native RW grammar rejects `1.234` with FstOpError
in every mode; it remains in parity checks and is explicitly excluded from
successful-load throughput. Consequently both reports have parity_passed=true
and error_free=false; this is not 196 successful normalizations.

[Full local samples](multilingual_runtime_benchmark_local.json) ·
[Full two-worker samples](multilingual_runtime_benchmark_pool2.json) ·
[Full pytest gate](MULTILINGUAL_PYTEST_VALIDATION.md)

## Startup, request latency, and parallel throughput

All three profiles use ServingNormalizer at the same layer. The compiled
baseline validates and loads the complete paired bundle, including unused raw
assets; it is not a minimal baseline-only loader. The separate source control
measures ordinary Normalizer before raw construction/export. It is one sample,
may use existing FARs, and must not be described as repeated cold compilation.

Cold means a fresh Python process; OS file caches are uncontrolled. Cold first
response starts at process launch and uses the first corpus input (`0`, default
punctuation flags). Artifact construction/export are recorded separately and
excluded from serving response time. First ambiguous/fallback latency, graph
verification/decode, pool startup, cache hits, and RSS high-water marks are in
the full samples. Child RSS is the largest child high-water mark, not aggregate
concurrent worker memory.

Bulk load disables the final-output LRU and uses 20 repetitions per accepted
case after three default-flag warmup probes. Immutable cardinal-span memoization
remains active. For workers=0, max_pending=1; for workers=2, max_pending=4.
Tasks are bounded and queues are included in E2E latency. A median of per-run
p95 values is not a pooled p95. Some later options may still incur first-use
initialization; the Chinese case below makes this visible.

All milliseconds unless marked TPS. N/R/L = compiled native baseline / raw / raw-lookahead. Bulk means are medians of three per-run mean E2E latencies with output LRU disabled. Compiled cold values are three-sample p50s; source first response is one preparation control. Queue p95 is median of three per-run p95s, not pooled.

| Lang | Bulk mean N / R / L | Source cold control | Compiled cold N / R / L | Look TPS 0 / 2 | Queue p95 0 / 2 |
|---|---:|---:|---:|---:|---:|
| ar | 0.333 / 0.813 / 0.717 | 2728.8 | 131.6 / 132.4 / 141.7 | 1390 / 2489 | 0.002 / 1.190 |
| de | 20.040 / 19.188 / 3.206 | 1534.7 | 228.2 / 226.5 / 250.0 | 312 / 577 | 0.002 / 6.322 |
| en | 6.237 / 9.337 / 7.607 | 806.6 | 218.7 / 209.9 / 224.9 | 131 / 241 | 0.003 / 24.451 |
| es | 7.205 / 10.871 / 5.244 | 929.9 | 471.8 / 468.8 / 502.5 | 191 / 355 | 0.003 / 19.830 |
| fr | 0.549 / 1.637 / 1.513 | 867.3 | 127.8 / 126.5 / 130.5 | 659 / 1251 | 0.002 / 3.421 |
| hi | 3.003 / 4.052 / 1.909 | 913.2 | 637.6 / 639.6 / 685.9 | 523 / 956 | 0.002 / 4.051 |
| hu | 3.448 / 4.425 / 1.985 | 909.5 | 197.2 / 199.7 / 228.1 | 503 / 971 | 0.002 / 2.625 |
| hy | 1.413 / 1.659 / 0.697 | 974.0 | 129.8 / 130.2 / 130.1 | 1429 / 2532 | 0.002 / 1.189 |
| it | 5.742 / 8.051 / 3.595 | 1005.7 | 196.3 / 198.4 / 203.8 | 278 / 509 | 0.002 / 8.557 |
| ja | 1.109 / 2.356 / 1.996 | 1049.1 | 171.1 / 171.7 / 182.8 | 500 / 951 | 0.002 / 3.480 |
| ko | 1.035 / 1.707 / 1.437 | 1167.2 | 128.6 / 128.3 / 133.0 | 694 / 1292 | 0.002 / 2.009 |
| pt | 6.012 / 6.497 / 4.483 | 950.2 | 214.6 / 199.7 / 215.6 | 223 / 425 | 0.002 / 9.316 |
| ru | 7.743 / 11.600 / 7.309 | 1129.2 | 607.9 / 623.6 / 713.6 | 137 / 248 | 0.003 / 17.161 |
| rw | 0.550 / 0.648 / 0.645 | 2909.1 | 122.6 / 127.2 / 128.2 | 1543 / 2732 | 0.002 / 1.101 |
| sv | 3.772 / 4.461 / 1.828 | 1064.2 | 191.8 / 190.8 / 213.3 | 546 / 1025 | 0.002 / 2.582 |
| vi | 2.457 / 3.335 / 2.261 | 676.3 | 181.4 / 182.6 / 202.7 | 442 / 837 | 0.002 / 6.173 |
| zh | 0.898 / 1.873 / 1.545 | 1075.6 | 157.6 / 189.6 / 181.3 | 646 / 290 | 0.002 / 3.330 |

Fastest local profile on this corpus: lookahead in 10 languages; compiled native baseline in 7 (AR, EN, FR, JA, KO, RW, ZH). Raw was never fastest.

Same-profile two-worker lookahead throughput gains are 1.77–1.93× for 16 languages. ZH is 0.45×; its mixed punctuation flag group can pay the first lazy Moses import in each fresh worker because only three default-flag probes are warmed. Do not attribute that measurement to FST scaling or call it fully prewarmed throughput.

## Import-only startup comparison

Five fresh Python subprocesses per revision, alternating original/new order across rounds; no normalizer instances, language builders, or queries. Source hashes were unchanged before/after (recorded in [import samples](multilingual_runtime_imports.json)).

| Median | Pristine dc3b5d23 | Current multilingual runtime |
| --- | ---: | ---: |
| Import `normalize` | 563.35 ms | 39.52 ms |
| Complete subprocess wall | 650.11 ms | 103.28 ms |

Import time fell 93.0%; subprocess wall time fell 84.1%. All original samples loaded joblib, numpy, Sacremoses, editdistance, cdifflib, and NormalizerWithAudio; all new samples left them unloaded.

Import sample ranges: original 517.90–691.30 ms; new 31.07–47.55 ms. Fresh interpreters retained existing OS/installed-module bytecode caches. This measures Python import/startup overhead, not graph loading, source compilation, first normalization, or audio TTFA.

## Practical configuration

Choose the profile using the target language and workload. The measured local
winners do not make raw/lookahead the default for every language. Keep workers=0
for a local single-request path; persistent workers improve concurrent work
once started. Call start() before readiness and warm representative inputs with
the traffic's actual flags. The runtime guide describes a picklable factory
for guaranteed per-worker warmup, including lazy Moses punctuation handling.
Exact-result caching helps repeated complete inputs; it is not prefix reuse or
a neural KV cache. Compile/export from clean compatible language caches once,
then load the immutable bundles for serving.

```bash
python -m tools.text_processing_deployment.benchmark_multilingual_runtime \
  --work-dir /tmp/tn-benchmark-local --report /tmp/tn-benchmark-local.json \
  --cases-jsonl tools/text_processing_deployment/multilingual_runtime_cases.jsonl \
  --workers 0 --max-pending 1 --cold-repeats 3 --repeats 20 --warmup 3
```

Run the same corpus sequentially with --workers 2 --max-pending 4 and a separate
work/report path. An explicit compatible --cache-dir can reuse source build
artifacts; inspect each report's cache status before interpreting initialization
times. Keep test/build jobs idle during measurement. The report records corpus,
source-diff, dependency, platform, timer, and artifact metadata. Python source was
frozen throughout both benchmarks and the accepted full-suite matrix
(manifest SHA256 `99c1347d7383c4dd8abea73df1638731ea1eb2e8a522f77a490ddd292d47346a`).
