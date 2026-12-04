# Multilingual deferred-cardinal runtime

This opt-in TN runtime targets December 4 multilingual code based on `dc3b5d23`.
The English-only `7cb7666a` snapshot and measurements are historical and do not establish current coverage or performance.
Ordinary `Normalizer` defaults remain unchanged.

Source construction and schema 2 bundles support these 17 TN languages:
`ar`, `de`, `en`, `es`, `fr`, `hi`, `hu`, `hy`, `it`, `ja`, `ko`, `pt`, `ru`,
`rw`, `sv`, `vi`, and `zh`.
Russian uses `Normalizer(lang="ru", deterministic=False)` for a **single best**
reading. Its unsupported `deterministic=True` default is not changed.
`NormalizerWithAudio` retains native N-best behavior; deferred N-best and ITN are outside this implementation.

## Weighted stages and fallback

Let `C` be the complete original cardinal classifier and `V` the ordinary sentence
verbalizer. Tropical input projection keeps each spelling's classification cost
`min_y cost(C: x -> y)`, preserving weighted recognition instead of an unweighted
digit expression. For composition/search background, see the
[OpenFst weighted-transducer tutorial](https://www.openfst.org/twiki/pub/FST/FstSltTutorial/part2.pdf).

`cardinal { raw_value: "..." }` retains native digits, grouping, signs, quantities,
or counters in the original accepted spelling. After selecting sentence tags,
**full `C`** recovers original fields/morphology before ordinary permutations and
`V`, without a combined `C @ V` reading decision. Quoted input stays on the native
cardinal branch because quoted token values cannot safely represent it. Embedded
money, measure, decimal, date, ordinal, and other numeric subgraphs are unchanged.

```mermaid
flowchart LR
  A[Original text] --> B[Raw tagger: native or lookahead] --> C[Guard sentence tags]
  C --> D[Parse and replay full C] --> E[Original permutations and V] --> F[Original post-processing]
  C -. ambiguous .-> G[Restart original pipeline]
  D -. ambiguous .-> G
  E -. ambiguous .-> G
```

The tagger, cardinal replay, and verbalizer reject distinct best or near-best
outputs and restart the paired original pipeline. Parser-ignored structural
ASCII spaces can be equivalent; quoted values and field order remain exact.
Float32 rounding matters: cardinal replay uses a sentence-scale tolerance based
on the sum of absolute finite arc/final costs in the selected tagging path,
`max(1e-6, 8 * 2^-23 * max(1, cost_mass))`. This includes global classification
costs and cancellation, rather than judging a number only at its local scale.
Conservative fallback can remove an anticipated speedup on ambiguous inputs.

English retains its prior 12-digit runtime routing window. Longer numeric spans
use the original pair. Other languages use their native cardinal input domains
without a shared numeric-length limit. These mechanisms and finite regressions
do not establish accuracy for every possible input.

| Profile | Tagger | Rendering |
| --- | --- | --- |
| `baseline` | Original native tagger from the same bundle | Original pipeline |
| `raw` | Native raw-arm tagger | Guarded full `C`, then ordinary `V` |
| `raw-lookahead` | The same raw tagger converted to `ilabel_lookahead` | The same guarded rendering |

Lookahead changes how composition searches the grammar: reachable-label checks
can discard combinations that cannot match the input before exploring them.
It uses the same weighted relation, without a search beam. Matcher conversion
can change tied-path ordering, which is why the output guards and original
fallback remain necessary.

## Build once, then load complete pairs

Build/export each language in a fresh Python process with its own clean cache.
RW now copies `utf8.VALID_UTF8_CHAR` when defining `NEMO_CHAR`, isolating its local
closures from the shared resource while preserving RW's local grammar logic.
Fresh processes remain recommended for source provenance and reproducibility.
Compiled serving workers skip builders; the byte ABI remains unchanged.

```python
from nemo_text_processing.text_normalization.normalize import Normalizer

language = "vi"  # Use deterministic=False for Russian single-best TN.
source = Normalizer(
    input_case="cased", lang=language, deterministic=language != "ru",
    cache_dir=f"/tmp/nemo-build/{language}", overwrite_cache=True,
    defer_cardinal=True,
)
source.export_runtime("/tmp/nemo-runtime/vi/native-v2", lookahead=False)
source.export_runtime("/tmp/nemo-runtime/vi/lookahead-v2", lookahead=True)
```

Export targets must be new directories. Lookahead export and loading require a
compatible OpenFst lookahead plugin. Each atomic schema 2 bundle contains raw
tagger, full `C`, ordinary sentence `V`, original baseline pair, optional native
post-processor, complete relabel pairs, and a checksummed manifest. Native FSTs
are converted offline to immutable `const` representation without optimization,
determinization, or changed arc/state ordering. Lookahead matcher type is
retained through OpenFst loading. This is **not verified memory mapping**.

One process-local descriptor verifies artifact bytes once, shares graph handles,
and deduplicates decoding of identical graph contents. Reuse checks the pinned
manifest and file identity stamps; changed artifacts require checksum checking
and cannot hide behind a result-cache hit. Spawned workers verify their own
first load. A pre-thread fork can inherit validated state, but requires platform
and application care; the runtime never changes the global start method.

Serving loads graphs directly and does not construct language grammars. Source
construction first selects the ordinary native reference with the caller's
settings and reuses its `V`, post-processor, and fallback. Only the raw classifier
and `C` use the language/source/data/ABI/whitelist cache namespace; runtime-only
edits do not invalidate it. Export from a fresh language-specific cache with
`overwrite_cache=True`, rebuilding native and raw graphs from the same current
grammar and original whitelist; keep those inputs unchanged during construction.
The raw-cache source hash does not certify the original native cache's provenance.
A unique old cached whole-word reading (observed with `1 tỉ`) can differ from a
rebuilt raw graph without triggering ambiguity fallback. Manifest hashes seal
artifact bytes and whitelist digests record inputs; arbitrary stale-cache parity is not guaranteed.
Select and prewarm active bundles instead of loading every language everywhere.

Legacy English schema 1 keeps its paired raw verbalizer, 12-digit policy, and no
separate `C` replay. New exports require the schema 2 full renderer. Do not pair `ClassifyFst(defer_cardinal=True)`
with legacy English `VerbalizeFinalFst(defer_cardinal=True)`: those low-level
flags describe different token contracts. Use `Normalizer` and `export_runtime`.

## Serve with bounded work and exact caches

```python
from nemo_text_processing.text_normalization.serving import ServingNormalizer

def main():
    with ServingNormalizer(
        "/tmp/nemo-runtime/vi/lookahead-v2", workers=2, max_pending=4,
        cache_size=1024, cache_bytes=16 * 1024 * 1024,
    ) as service:
        service.warmup(["Xin chào", "42"])
        result = service.normalize_with_info("Tôi có 42 cuốn sách.")
        print(result.text, result.fallback_reason, result.cache_hit)
        for item in service.iter_results(["12", "34"], ordered=False):
            print(item.index, item.text)  # Completion order, original index.
        print(service.cache_info(), service.timings)

if __name__ == "__main__":  # Required for spawn-based worker startup.
    main()
```

Workers load one normalizer in their initializer; jobs carry text and call flags,
not repeatedly serialized FSTs. `max_pending` defaults to twice the worker count
and bounds lazy input consumption and queued positions **per iterator**. A server
also needs an application limit on concurrent requests/iterators. Ready cache hits can be
yielded before reading subsequent inputs. One normalizer's mutable parser is not
shared across threads. `workers=0` serializes local calls and avoids process
startup and IPC; start there for a single interactive request, then measure
whether parallel workers help the intended workload. `start()` or context entry
starts workers before traffic; `warmup()` additionally executes representative
queries. Close the service or use its context manager.

Use the same punctuation flags for warmup and traffic; the first
`punct_post_process=True` call loads Moses. To guarantee a representative query
runs in **every** worker before readiness, provide a top-level, picklable
`normalizer_factory` that creates the `Normalizer`, calls `normalize()` with
those flags, and returns it. A short shared `warmup()` list alone does not
guarantee that the scheduler sends a query to every worker.

For uncached inference measurements use `cache_size=0`. To compare the original
pipeline under the same serving layer, use the same bundle with
`runtime_variant="baseline"`; optimized profiles use `"optimized"`. Russian
determinism and language/case are inferred from bundle metadata.
Disabling the result LRU does not clear FAR/OS caches or an existing `C` span
memo. Measure fresh-process first calls separately from warmed calls.

The bounded result LRU keys exact original text, immutable bundle/profile,
language/case/determinism, post-processing, permutation limit, and punctuation
flags. It preserves fallback metadata and bypasses verbose requests. Its byte
limit counts UTF-8 payload; its entry limit bounds bookkeeping. Loaded immutable
`C` also has a bounded successful-span memo keyed by spelling and sentence-scale
precision delta, with copied fields and caller-token-context checks. Source
mutable renderers do not use that memo.

```mermaid
flowchart LR
  A[Exact text and settings] --> B[Byte context and bundle checks]
  B --> C{Exact result LRU}
  C -- hit --> F[Text and fallback metadata]
  C -- miss --> D[Bounded pending window]
  D --> E[Persistent isolated workers]
  E --> C
```

## Method decisions

| Method | Decision |
| --- | --- |
| Raw full-`C` replay and lookahead | Shipped with weighted guards and original fallback. |
| Offline `const` FSTs and lazy imports | Shipped; compiled punctuation imports Moses only when requested. |
| Persistent processes and bounded exact LRU | Shipped; prewarm active profiles and measure IPC/queue costs. |
| Neural KV cache | Not applicable to this FST pipeline. |
| Arbitrary chunk/prefix memoization | Not shipped; unsafe without retaining all future-context hypotheses. |
| Residual/full-`V` determinization | Not shipped; the RU experiment exceeded 60 seconds, unsuitable for startup. |
| NFA filtering | Dropped after a slower small reference experiment; no general performance claim. |
| Memory mapping | Not shipped; the required Python binding/read mode remains unverified. |

Future text can change number/date/URL class selection; the service does not
automatically split utterances to claim earlier audio. It requires Pynini's **byte** context
and rejects UTF-8-codepoint or SymbolTable contexts before cache lookup/dispatch,
without changing global context. Unicode scripts still travel as UTF-8 bytes.
Ordinary `Normalizer` keeps its caller-context behavior.

Triton uses a [separate Python process per model instance](https://github.com/triton-inference-server/python_backend#multiple-model-instance-support).
Budget instance and pool counts together rather than multiplying them blindly.
Extra queue delay trades latency for batching; tune it using NVIDIA's [batcher documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html).

## Measurement and validation

The [full pytest matrix](MULTILINGUAL_PYTEST_VALIDATION.md) collects 14,183
items per feature-checkout mode. Baseline, raw, and raw-plus-lookahead each have
**14,147 passed / 36 pre-existing failures**: all 626 added tests pass, with zero
new failed IDs versus the unchanged reference. Shared-resource construction
isolation removes 340 reference failures without altering stock expectations.
The repository-wide suite remains non-green; complete inventories are linked.

The [17-language benchmark](MULTILINGUAL_RUNTIME_BENCHMARK.md) and its raw JSON
record all samples, settings, queue/service time, first fallback, cache hits,
loads, and memory metadata. On 196 explicit regression/smoke inputs, every
source/raw and compiled output or error matches native; all 70,200 load outputs
and 306 cache probes verify. RW's existing rejection of `1.234` remains explicit.

| Observation | Local result |
| --- | --- |
| Import-only startup, median of five fresh processes | 563.35 → 39.52 ms; no instances or grammars loaded |
| German bulk mean, compiled baseline → raw + lookahead | 20.040 → 3.206 ms, output LRU disabled |
| Fastest local bulk profile on this corpus | Lookahead in 10 languages; compiled baseline in 7 |
| Two-worker / local throughput, same lookahead profile | 1.77–1.93× in 16 languages |
| Exact-result cache probes, all profiles | 0.149 ms median; 0.093–0.697 ms observed range |

Chinese's two-worker bulk result is 0.45×: the mixed punctuation group pays
first-use Moses initialization after default-flag-only warmup. This is not a
fully prewarmed scaling measurement; warm every worker with actual traffic
flags before interpreting steady-state latency. More workers add startup,
queue, and memory costs; they do not reduce a single cold request universally.

These finite measurements do not establish all-input equivalence or a universal
speedup. Cold response means a fresh process's first complete normalized text,
with OS file caches uncontrolled. Timing breakdowns overlap; source compilation
and export are separate from serving. End-to-end audio TTFA requires target
network/TTS/audio measurements.

Keep deployment opt-in. Validate held-out inputs and target Linux/Riva behavior
per language, select the measured profile, prewarm it before readiness, and
monitor fallback/cache/queue behavior. The paired baseline variant provides the
original pipeline under the same serving layer.
