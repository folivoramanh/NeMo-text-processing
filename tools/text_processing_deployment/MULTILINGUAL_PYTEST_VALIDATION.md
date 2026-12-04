# Multilingual runtime validation

Validation date: December 4, 2026. The unchanged source reference is
`dc3b5d23`, which includes the newer Vietnamese, Portuguese, and Korean TN
implementations. The November English-only report uses a different baseline
and does not describe this matrix.

The environment is macOS arm64, Python 3.12.2, pytest 8.4.0,
Pynini 2.1.6.post1, and OpenFst 1.8.3 with a working lookahead plugin.

## Full pytest gate

All modes run the complete explicit `tests/nemo_text_processing` directory with
`--cpu --use_local_test_data -o addopts=''`. There are no test-file exclusions
or marker filters. Expected outputs, stock assertions, N-best limits, and
optional-audio settings are unchanged. Each mode has a separate frozen source
snapshot, data extraction directory, and language-isolated grammar cache.

| Mode | Collected | Passed | Failed | Skipped / errors | New failed IDs vs reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged reference | 13,557 | 13,181 | 376 | 0 / 0 | Reference |
| Feature baseline | 14,183 | 14,147 | 36 | 0 / 0 | 0 |
| Raw cardinal | 14,183 | 14,147 | 36 | 0 / 0 | 0 |
| Raw cardinal + lookahead | 14,183 | 14,147 | 36 | 0 / 0 | 0 |

All **626 added component/API tests pass in every feature-checkout mode**.
Every stock test is present. The three feature modes have identical failed test
IDs and zero new failures versus unchanged source. Each pytest command exits
**1**, so the repository-wide suite is **not entirely green**.

The construction-isolation changes remove 340 reference failures without
changing stock assertions or linguistic rule data. Remaining failures are
Italian 4, Russian 5, Swedish 1, and Vietnamese 26; the Vietnamese failures are
ITN. Failure messages match across feature modes except representation ordering
of five Russian candidate sets. Parsing those sets confirms identical candidate
contents in all feature modes and the unchanged reference; candidate caps stay
unchanged.

The [machine-readable inventory](multilingual_runtime_pytest_results.json)
contains all 376 reference failures, every remaining failure, fixed/new/missing
IDs, initial native FAR hashes, JUnit hashes, environment, and per-language mode
censuses. Passing stock assertions sometimes allow multiple valid readings;
status equality alone does not claim byte-identical predictions on every stock
input. The explicit API/cold/benchmark probes compare exact outputs or errors.

A clean checkout of the unchanged reference executed **13,557 stock tests**:
**13,181 passed, 376 failed**, with no skips or collection errors.

| Unchanged reference language | Failures |
| --- | ---: |
| Italian | 4 |
| Russian | 5 |
| Swedish | 2 |
| Vietnamese | 219 |
| Chinese | 146 |
| Total | 376 |

These include existing TN and ITN failures; the language total alone does not
identify the affected direction. The checked-in machine-readable inventory
records individual test names, assertion messages, new failures, fixed baseline
failures, and changed messages. Existing failures are documented under the
agreed scope rather than repaired by changing linguistic expectations.

The standard profile omits `--run_audio_based`. As in the historical report,
26 stock optional-audio items therefore return without active assertions
(19 German ordinal, four English Roman, three Swedish dedicated audio).
They are not pytest skips. Dedicated English, German, Spanish, and Russian
N-best modules still execute their standard active assertions.

## Which paths are optimized

The opt-in [adapter](deferred_cardinal_pytest.py) replaces 172 ordinary stock TN
instances across all 16 deterministic TN languages, preserving each instance's
processing options and original fallback. Its census records actual instances
per language and mode. ITN and six `NormalizerWithAudio` instances retain their
native paths (AR 1, DE 1, EN 1, ES 2, RU 1).
Russian's stock TN coverage is N-best; separate new tests exercise Russian
single-best TN with `deterministic=False`. A full-suite total does not mean
that every item calls the optimized path.

The added component and API tests cover weighted cardinal domains, full
morphology/field-order replay, float32 context and cancellation, exact
post-processing, source and bundle loading, legacy English bundles, Unicode,
lookahead relabeling, artifact identity, pickle round trips, lazy imports,
bounded result caches, process readiness, and bounded lazy dispatch.

## Construction bugs caught by the cold checks

French date construction projected its module-level month table in place.
Copying that table before mutation preserves the first original date graph
and keeps later native/raw builds independent. The paired source runtime also
reuses its exact original verbalizer and post-processor rather than recompiling
unchanged copies in a separate cache.

Kinyarwanda cardinal construction applied in-place closure to a character graph
aliased to Pynini's shared UTF-8 character graph. Other language builds could
then recognize repeated strings where they expected a single character. One
local resource copy in RW's graph utilities protects the shared object while
retaining RW's existing local closure logic. The first RW cardinal FST is
byte-identical to the original; 67 stock and edge probes retain their domain,
output, and minimum weight. Repeated builds preserve the shared UTF-8 graph.
This is resource isolation, with no change to the global token-type setting.

The new cold-order regression first creates a native Chinese cache in a clean
process, then builds RW before first importing Chinese in a second process.
Raw, native-bundle, and lookahead-bundle outputs must all match that native
reference on the original punctuation and Devanagari probes. A pre-existing
clean raw cache had hidden this failure in a warm-only run; that run was not
accepted as cold validation. No probes were removed.

## Reproduction

Activate the Pynini/OpenFst environment and make its lookahead plugin available.
Use a separate checkout or snapshot and cache root for each simultaneous full
run: the repository conftest replaces `tests/.data` during configuration.

```bash
python -m pytest tests/nemo_text_processing \
  --cpu --use_local_test_data -o addopts='' -q -ra --tb=short \
  --tn_cache_dir=/tmp/tn-baseline-cache \
  -p tools.text_processing_deployment.deferred_cardinal_pytest \
  --deferred-isolate-caches \
  --deferred-census-report=/tmp/tn-baseline-census.json \
  --junitxml=/tmp/tn-baseline.xml
```

For raw mode, add `--deferred-runtime=raw` and
`--deferred-work-dir=/tmp/tn-raw-bundles`. For combined mode, use
`--deferred-runtime=raw-lookahead` and its own work directory. Keep all other
flags identical. `NEMO_MULTILINGUAL_CACHE` and `NEMO_DEFERRED_CACHE` can point
the expensive new fixtures at compatible language-scoped build caches; they do
not change the selected tests or assertions.

The cache adapter redirects only constructors explicitly given the common
`--tn_cache_dir` to `<root>/isolated/<language>`. RW uses its supported
`cache_dir=None` path because the unchanged native FAR writer/reader disagree
about archive keys. Other constructor settings and independent component caches
are retained. Compiled runtime bundles do not use these legacy source caches.

Compare failed IDs and messages with the unchanged source reference, distinguish
fixed baseline failures from new regressions, verify that every stock test is
present, and require every new component/API test to pass. Preserve nonzero
pytest exit status when existing failures remain. Finite tests and baseline
parity do not establish all-input equivalence or end-to-end audio TTFA.

## Matched cache controls and rejected runs

The final four-way matrix starts unchanged source and all three feature modes
from separate, byte-identical copies of 67 native FAR files. Initial artifact
hashes are recorded before execution. Each process owns its cache; stock
`overwrite_cache=True` settings remain active. Expensive compatible raw caches
can be reused independently of the native reference files.

An earlier full attempt incorrectly seeded its caches from the **end** of the
first unchanged run. Vietnamese money tests overwrite the shared language T/V
during collection, while earlier date and decimal instances retain their
already-loaded graphs. Those post-run files therefore did not reproduce the
first run's initial state. The attempt produced 50 apparent new Vietnamese
failures and one native/optimized difference on `1 tỉ`; it was rejected as
acceptance evidence.

Loading each exact cache pair in fresh pristine/current processes produced
identical tags, verbalization, and outputs. With matched clean caches, an
independent 925-item Vietnamese diagnostic yielded **899 passed, 26 existing
ITN failures, and zero TN failures** in both versions, with identical failed
IDs. This diagnostic establishes the cache cause; it does not replace the full
four-way pytest gate. Historical native FARs do not certify their source or
builder context; supported exports use the clean build procedure in the
[runtime proposal](MULTILINGUAL_RUNTIME.md).
