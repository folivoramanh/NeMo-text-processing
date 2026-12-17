# Experimental English Streaming and Customer Profiles

Runtime extensions include
[compiled profile reuse, source-aligned analysis and packed prefix storage](experimental_runtime_optimization.md).

This opt-in API accepts decoded text deltas inside NeMo Text Processing (NTP).
Applications do not supply a `needs_norm` callback or manually maintain
month/number triggers. Existing `Normalizer.normalize()` behavior and grammar
weights remain unchanged.

The implementation is experimental, and only deterministic, cased English has
been validated. It recognizes maximal grammar/customer spans, then normalizes
committed source spans. It is not a continuously decoding weighted best-path
finite-state transducer (FST), and it does not guarantee whole-sentence parity.
FST means a graph mapping input strings to output strings.

## Quick Start

Compile once outside request handling. An uncached normalizer retains the
component graphs needed to derive the prefix recognizers.

```python
from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.streaming import StreamingFrontend

normalizer = Normalizer(input_case="cased", lang="en", cache_dir=None)
frontend = StreamingFrontend.from_normalizer(normalizer)
profile = {
    "classes": {"ordinal": "preserve"},
    "rules": [
        {"input": "red fox", "output": "product alpha"},
        {"input": "Model 21st", "action": "preserve"},
        {"type": "digits", "prefix": "Case #", "output_prefix": "case number "},
    ],
}
stream = normalizer.stream(profile, frontend=frontend)

emits = []
for delta in ["The 21", "st meeting is on May ", "21st 2024 at 12:30."]:
    emits.extend(stream.push_text(delta))
emits.extend(stream.finish())
print("".join(emit.text for emit in emits))
```

Output:

```text
The 21st meeting is on may twenty first twenty twenty four at twelve thirty.
```

`push_text()` accepts strings, including unfinished words. `finish()` declares
end of input and is idempotent; pushing after it is an error. Concatenate emitted
text directly: each emit includes its own joining separator. Do not insert
another separator unless the downstream transport explicitly requires chunk
bodies without that leading separator.

Each `StreamEmit` contains `text`, `raw`, `start`, `end`, `kind`,
`semiotic_class`, `reason`, and `profile_id`. Offsets count Python characters,
not encoded bytes, and `source[emit.start:emit.end] == emit.raw`. The class is
populated when required by a class-policy decision; the normalize-all path does
not classify every span solely for telemetry. `on_emit=callback` optionally
delivers those same committed objects.

If sending emits to a text-to-speech (TTS) backend, disable that backend's own
normalizer to avoid applying normalization twice. Preserving written digits
controls preprocessing, not the acoustic model's interpretation of them.

## Class Policies

All classes default to `normalize`. To normalize only dates and times:

```python
profile = {
    "default_action": "preserve",
    "classes": {"date": "normalize", "time": "normalize"},
}
```

Actions apply to the selected top-level grammar span. Standalone `21st` is
preserved while `May 21st 2024` is normalized as a date; its internal ordinal
helpers remain available. Preservation returns the original source rather than
removing a grammar and allowing another rule to reinterpret that text.

Supported grammar-component names are `whitelist`, `time`, `date`, `decimal`,
`measure`, `cardinal`, `ordinal`, `money`, `telephone`, `electronic`, `fraction`,
`range`, `serial`, and `money_range`. Their meanings follow the NeMo grammar,
not spelling heuristics. For example, malformed `111st` is classified as a
serial, not an ordinal; use an explicit protection rule if it must stay unchanged.
Top-level scope is fixed, not a configurable `class_scope` field.

`NormalizationProfile` freezes a copy of its class actions and rule tuple.
Each stream keeps its own carry, pending source, offsets and profile. Creating
one profile does not mutate the normalizer or another request's profile.

## Customer Rules

Profiles accept JSON-compatible dictionaries or `NormalizationProfile` objects.
JSON means JavaScript Object Notation; no executable code is accepted by that
dictionary schema.

- Literal rules perform case-sensitive, whitespace-canonicalized phrase
  matching. Protection retains original internal spaces; replacements are
  terminal and are not passed through normalization again.
- A complete customer rule overrides stock grammar, even a potentially longer
  stock entity. A completed rule waits if a longer customer rule can still
  match. Among customer matches, longest input wins, then greatest integer
  `priority`, then earliest declaration.
- Digit rules require an explicit fixed `prefix`, support 1 through 64 ASCII
  digits using `min_digits`/`max_digits`, and accept optional fixed `suffix`,
  `output_prefix` and `output_suffix` strings. `Case #007` can become
  `case number zero zero seven`.
- Punctuation around a customer match is retained. General regular
  expressions, request-supplied Python and renderer plugins are not implemented.

Equivalent Python rule objects are `LiteralRule("red fox", "product alpha")`,
`LiteralRule("Model 21st", action="preserve")`, and
`DigitRule("Case #", "case number ")`.

## Prepared Frontends and Worker Ownership

Prepare a source normalizer with `cache_dir="en-cache", overwrite_cache=True`,
derive the frontend while those source components are available, then call:

```python
frontend.export("en-streaming")
```

Export creates a new directory containing `frontend.fst`, `punctuation.fst`,
`classes.far`, `prefix.csr` and a checksummed `manifest.json`. A finite-state archive (FAR)
stores multiple graphs. Export refuses to replace an existing directory.

A worker can restore its normalizer from the paired grammar cache or deferred
runtime bundle and load `StreamingFrontend.load("en-streaming")`, or pass that
path as `frontend=`. Cached taggers do not retain the source components needed
to build a new frontend and raise an actionable error if no frontend is supplied.
The optional `normalizer.stream()` shortcut retains a lazily constructed
frontend only when uncached source components are present.

The same frontend can drive ordinary, lookahead, or deferred-cardinal
normalization. Lookahead optimizes matching; it does not determine release
boundaries. Sparrowhawk is not part of this Python streaming path.

Both the normalizer's parser and the frontend's lazy transition/rule caches
are mutable. Serialize all their use or allocate one paired set per worker;
do not share them unsynchronized across concurrent requests. Profile
compilation and canceled calls require the same ownership discipline.

## Commitment and Resource Errors

The frontend retains unfinished words and suffixes that can still extend into
a grammar/customer match. It releases completed spans when no relevant
extension remains, or at end of input. The source recognizers use input
projections with weights removed for prefix traversal; class-policy selection
retains the weighted class components.

There is no zero-buffer or strict-latency guarantee. `$5` can still extend to
`$5 million`; dates and spaced electronic expressions can also require future
input. The default `max_pending_chars=16384` is a resource bound, not an entity
cut policy. It raises terminal `PendingTextOverflow` rather than emitting a
partial entity. Subsequent pushes/finish calls on that failed stream are errors.

`PendingTextOverflow.partial_emits` contains fully committed spans from that
call. List consumers may recover them; callback consumers must not replay them
because `on_emit` already delivered those objects.

## Accuracy and Remaining Limits

- Maximal-span commitment is not whole-sentence weighted decoding. Lexical,
  segmentation and punctuation choices can differ from offline NeMo.
- The normalize-all path sends unmatched committed tokens through ordinary
  NeMo, rather than treating an unrecognized mixed token as plain text.
- With class preservation enabled, unmatched mixed tokens use grammar-verified
  source alignment. Ambiguous or unrepresentable source partitions raise
  `SourceAlignmentError` rather than guessing how preserved text aligns.
- Frontend loading verifies schema, file integrity and language/class registry,
  and stream construction checks language/case agreement. A complete grammar
  compatibility fingerprint is not enforced: pair artifacts from the same
  source grammar, including its whitelist and configuration.
- Per-span recognition followed by retagging can increase CPU cost. Faster
  first text/audio under incremental arrival does not imply lower compute cost.
  Large rule sets, concurrent throughput, multilingual behavior and long-form
  speech quality need further validation.

The fidelity reference remains `normalizer.normalize(whole_input,
punct_post_process=True)`. `normalize_profile()` delegates to that method for
the default profile; custom profiles reuse the streaming span policy and are
not an independent correctness oracle.

## Tests

Run on a CPU without a TTS service or external benchmark data:

```bash
pytest --cpu tests/nemo_text_processing/test_streaming.py --junitxml=streaming-tests.xml
```

The suite builds isolated temporary source grammars and checks every split of
representative entities, character input, Unicode offsets, independent customer
goldens, top-level class preservation, rule precedence, protected whitespace,
terminal outputs, overflow/callback behavior, frontend export/integrity and
runtime restoration. Ordinary, lookahead and guarded raw normalization exercise
the same contracts; only the lookahead cases are skipped if its optional
OpenFst converter/plugin is unavailable.
