# Experimental Runtime Optimizations

These experimental extensions add English inference and streaming runtime changes to the
[streaming/profile API](experimental_streaming.md). It does not change the
maximal-span release policy into continuous weighted decoding.

## Compiled Profiles

A frontend compiles one shared rule recognizer, rather than one
punctuation-wrapped recognizer per customer rule. Class actions and rules are
immutable. Register a profile once and reuse its handle across successive
streams owned by that worker.

```python
from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.streaming import StreamingFrontend

normalizer = Normalizer(
    input_case="cased", lang="en", runtime_dir="/path/to/paired-runtime"
)
frontend = StreamingFrontend.load("/path/to/paired-frontend")
profile = frontend.compile_profile({
    "classes": {"ordinal": "preserve"},
    "rules": [{"input": "product code 7", "output": "special device"}],
})

stream = normalizer.stream(profile=profile, frontend=frontend)
emits = stream.push_text("The 21st product code 7 ships on May ")
emits += stream.push_text("21st 2024.")
emits += stream.finish()
text = "".join(emit.text for emit in emits)
```

The existing JSON-compatible dictionary interface also works. Decode a JSON
string before passing it to this API. Dictionary requests still serialize their
profile for cache lookup; a registered handle avoids that repeated work.

The frontend keeps separate estimated byte bounds for parsed dictionaries
(4 MiB), compiled profiles (128 MiB), and shared prefix transitions (64 MiB).
`frontend.profile_cache_info()` exposes their usage. Here, MiB means
1,048,576 bytes. Cache eviction does not invalidate a handle or a pending stream.
An application retaining many live handles or streams can exceed those cache
budgets; they are not process-memory limits.

## Tagged Analysis And Mixed Tokens

English normalization first tries verbalizing the selected tags directly.
If those tags require field permutation, it uses the established parser and
permutation path. Guarded raw-cardinal checks remain in force.
`Normalizer(..., fast_path=False)` disables the direct-tag attempt.
Other languages retain the established parser path.

An application that needs the same analysis more than once can retain its
immutable intermediate representation instead of tagging the text again.

```python
from nemo_text_processing.text_normalization.analysis import align

analysis = normalizer.analyze("1!hello")
spans = align(normalizer, analysis)
spoken = normalizer.verbalize_analysis(analysis, punct_post_process=True)
```

The analysis retains the original source, selected tags, and structured fields.
Reuse is checked against its owning normalizer and grammar objects. Alignment
verifies source substrings against the grammar relation; it does not infer
boundaries from output-arc positions. A single selected token already spans the
complete stripped source and needs no second composition.

Masked streaming uses this source alignment for unrecognized mixed tokens.
For example, preserving ordinals no longer prevents the cardinal inside
`1!hello` from normalizing. Ambiguous or unrepresentable source partitions raise
`SourceAlignmentError` instead of guessing offsets. A grammar-produced range
may need several tags grouped into one source span.

## Prefix Storage And Worker Ownership

Prefix traversal stores active state subsets as packed integer vectors. The
graph uses compressed sparse row arrays, a compact representation of outgoing
arcs. Prepared schema-2 frontends include checksummed `prefix.csr` arrays loaded
through read-only memory mapping; the operating system can share their file
pages across workers. Legacy schema-1 exports remain readable.

The worker-wide transition cache charges shared frontier payloads once.
Evicting a transition cannot invalidate a stream's active subset. Weighted
per-class graphs are loaded only when classification is requested.

Keep one mutable normalizer/frontend pair per worker, or serialize access to a
pair. Read-only graph sharing does not make parsers or caches thread-safe.
Frontend and runtime artifacts must still come from the same grammar build.

Exact normalization-result caching is optional through
`inference_cache_bytes`; its default is zero. It is separate from structural
prefix/profile caches and must be identified separately in performance results.

## Committed-Text Handoff

`CommittedTextWriter` optionally batches already-committed deltas. Its queue,
character threshold, and delay are bounded. It preserves the exact concatenated
text, flushes the final remainder, and propagates transport failures.

```python
from nemo_text_processing.text_normalization.output import CommittedTextWriter

writer = CommittedTextWriter(send_exact_delta, delay_ms=20, first_delay_ms=0)
for emit in emits:
    await writer.push(emit.text)
await writer.finish()
```

`send_exact_delta` must preserve whitespace instead of inserting its own
separator. The text-to-speech backend must have normalization disabled.
Batching is an opt-in transport experiment, not a default latency improvement.

## Validation And Measured Tradeoffs

The portable CPU tests cover rule precedence and punctuation, profile ownership
and cache eviction, source-aligned policies, frontend integrity and legacy
loading, tagged-analysis reuse, and asynchronous text delivery:

```bash
python -m pytest --cpu \
    tests/nemo_text_processing/test_streaming.py \
    tests/nemo_text_processing/test_runtime_optimization.py \
    tests/nemo_text_processing/test_tagged_analysis.py \
    tests/nemo_text_processing/test_packed_prefix.py \
    tests/nemo_text_processing/test_output_handoff.py
```

These suites pass 266 cases. Separately, 887 runtime/component cases and 1,615
English cases in each of ordinary and guarded raw+lookahead modes pass.
The full multilingual and Sparrowhawk export matrices have not been rerun.

An external harness compares the original streaming implementation with these
extensions on 10,677 inputs in seven configurations. All 74,739 before/after
default-profile output comparisons agree. The corpus and speech service are
not distributed with this repository; these are supporting measurements, not
benchmarks reproduced by the portable tests.

| Metric | Original streaming runtime | Optimized runtime |
| --- | ---: | ---: |
| Native lookahead CPU ms/LLM input | 6.35 | 5.07 |
| Native guarded raw+lookahead CPU ms/LLM input | 13.95 | 11.64 |
| Native guarded raw+lookahead isolated PSS MiB | 590 | 106 |
| First request with 1,000 customer rules, seconds | 12.780 | 0.874 |
| Warm dictionary profile CPU ms/request, 1,000 rules | 23.75 | 9.28 |
| Customer-profile test PSS MiB, 1,000 rules | 3,204 | 90 |
| Independent mixed-token policy fixtures accepted | 29/31 | 31/31 |

CPU rows use 1,000 large-language-model (LLM) replies, two repetitions, one
pinned AMD EPYC 9J14 core, and disabled exact-result/cardinal replay caches.
Proportional set size (PSS) apportions shared pages; it is not minimum memory.
The separate customer-profile rows use a short sentence and fresh workers,
with one cold and five warm requests. MiB means 1,048,576 bytes.

The improvements are not universal. Whole-input ordinary CPU increases 1.7%;
whole-input dense CPU increases 5.4-8.4% across the three engines.
Source-aligned policies fix the tested mixed tokens but increase mean CPU from
21.52 to 29.07 ms for ordinal preservation and 10.32 to 17.89 ms for
date/time-only normalization on 100 shared LLM inputs.

In 1,800 real first-audio trials, the core runtime changes establish no latency
gain. Guarded raw native streaming remains about 562 ms at 80 ms/input word;
the paired change is +0.015 ms, with a 95% interval of -2.16 to +2.62 ms.
Batching helps immediate-input bursts but adds about 10 ms for paced input.
Eight additional complete sessions verify exact text delivery and nonempty
audio. These checks do not establish human pronunciation quality or
whole-sentence NeMo parity.
