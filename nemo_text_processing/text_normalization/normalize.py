# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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

import copy
import hashlib
import importlib
import itertools
import json
import os
import re
import shutil
import sys
from argparse import ArgumentParser
from collections import OrderedDict
from glob import glob
from math import factorial, isfinite
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Union

import pynini
import regex
from pynini.lib.rewrite import Error as RewriteError
from pynini.lib.rewrite import lattice_to_top_string, top_rewrite

from nemo_text_processing.text_normalization.analysis import analyze as analyze_text
from nemo_text_processing.text_normalization.analysis import verbalize as verbalize_tagged
from nemo_text_processing.text_normalization.data_loader_utils import (
    load_file,
    post_process_punct,
    pre_process,
    write_file,
)
from nemo_text_processing.text_normalization.lookahead import LookaheadTagger
from nemo_text_processing.text_normalization.optimal_path import AmbiguousRewrite, guarded_best_path
from nemo_text_processing.text_normalization.preprocessing_utils import additional_split
from nemo_text_processing.text_normalization.runtime_cache import ByteLRU
from nemo_text_processing.text_normalization.token_parser import PRESERVE_ORDER_KEY, TokenParser
from nemo_text_processing.utils.logging import logger

# this is to handle long input
sys.setrecursionlimit(3000)

SPACE_DUP = re.compile(' {2,}')


def _create_moses_detokenizer(*args, **kwargs):
    """Load the optional punctuation engine only when an instance is needed."""
    from sacremoses import MosesDetokenizer as Detokenizer

    return Detokenizer(*args, **kwargs)


class _LazyMosesDetokenizer:
    """Keep compiled-bundle startup independent of batch/NLP dependencies."""

    def __init__(self, lang):
        self.lang = lang
        self._instance = None

    def detokenize(self, *args, **kwargs):
        if self._instance is None:
            self._instance = _create_moses_detokenizer(lang=self.lang)
        return self._instance.detokenize(*args, **kwargs)


"""
To normalize a single entry:
    python normalize.py --text=<INPUT_TEXT>
        
To normalize text in .json manifest:

    python normalize.py \
        --input_file=<PATH TO INPUT .JSON MANIFEST> \
        --output_file=<PATH TO OUTPUT .JSON MANIFEST> \
        --n_jobs=-1 \
        --batch_size=300 \
        --manifest_text_field="text" \
        --whitelist=<PATH TO YOUR WHITELIST>
    
    For a complete list of optional arguments, run:
    >>> python normalize.py --help


To integrate Normalizer in your script:
    >>> from nemo_text_processing.text_normalization.normalize import Normalizer
    # see the script for args details
    >>> normalizer_en = Normalizer(input_case='cased', lang='en', cache_dir=CACHE_DIR, overwrite_cache=False, post_process=True)
    >>> normalizer_en.normalize("<INPUT_TEXT>")
    # normalize list of entries
    >>> normalizer_en.normalize_list(["<INPUT_TEXT1>", "<INPUT_TEXT2>"])
    # normalize .json manifest entries
    >>> normalizer_en.normalize_manifest(manifest=<PATH TO INPUT .JSON MANIFEST>, n_jobs=-1, batch_size=300, 
                                        output_filename=<PATH TO OUTPUT .JSON MANIFEST>, text_field="text",
                                        punct_pre_process=False, punct_post_process=False)

"""


class Normalizer:
    """
    Normalizer class that converts text from written to spoken form.
    Useful for TTS preprocessing.

    Args:
        input_case: Input text capitalization, set to 'cased' if text contains capital letters.
            This flag affects normalization rules applied to the text. Note, `lower_cased` won't lower case input.
        lang: language specifying the TN rules, by default: English
        cache_dir: path to a dir with .far grammar file. Set to None to avoid using cache.
        overwrite_cache: set to True to overwrite .far files
        whitelist: path to a file with whitelist replacements
        post_process: WFST-based post processing, e.g. to remove extra spaces added during TN.
            Note: punct_post_process flag in normalize() supports all languages.
        max_number_of_permutations_per_split: a maximum number
            of permutations which can be generated from input sequence of tokens.
        lookahead_dir: optional exported lookahead tagger directory, built for this language and input case.
        defer_cardinal: defer top-level cardinal rendering using the language's original classifier.
        runtime_dir: complete paired deferred runtime exported by export_runtime().
        runtime_variant: select the optimized or baseline pair from the same compiled bundle.
    """

    def __init__(
        self,
        input_case: str,
        lang: str = 'en',
        deterministic: bool = True,
        cache_dir: str = None,
        overwrite_cache: bool = False,
        whitelist: str = None,
        lm: bool = False,
        post_process: bool = True,
        max_number_of_permutations_per_split: int = 729,
        lookahead_dir: str = None,
        defer_cardinal: bool = False,
        runtime_dir: str = None,
        runtime_variant: str = 'optimized',
        fast_path: bool = True,
        inference_cache_bytes: int = 0,
    ):
        assert input_case in ["lower_cased", "cased"]
        if runtime_variant not in ('optimized', 'baseline'):
            raise ValueError('runtime_variant must be optimized or baseline.')
        if runtime_variant != 'optimized' and not runtime_dir:
            raise ValueError('runtime_variant requires a compiled runtime_dir.')
        if defer_cardinal and runtime_variant == 'baseline':
            raise ValueError('The baseline runtime variant does not defer cardinal rendering.')
        if (defer_cardinal or runtime_dir) and (lm or (not deterministic and lang != 'ru')):
            raise ValueError('Deferred TN requires deterministic grammars, or single-best Russian without an LM.')
        if defer_cardinal and lang == 'ru' and deterministic:
            raise ValueError('Russian single-best TN requires deterministic=False.')
        if runtime_dir and (lookahead_dir or whitelist):
            raise ValueError(
                'runtime_dir contains the paired grammars; do not combine it with lookahead_dir or whitelist.'
            )
        if defer_cardinal and lookahead_dir:
            raise ValueError('Load a complete deferred bundle with runtime_dir, not a tagger-only lookahead_dir.')
        if lookahead_dir and (not deterministic or lm or whitelist):
            raise ValueError('Lookahead requires deterministic TN; bake any whitelist into the exported tagger.')

        self.defer_cardinal = bool(defer_cardinal or runtime_dir) and runtime_variant == 'optimized'
        self.deterministic = deterministic
        self.runtime_variant = runtime_variant
        self.cardinal_renderer = None
        self._cardinal_tag_cache = OrderedDict()
        self._cardinal_cache_identity = None
        self.whitelist = whitelist
        self._whitelist_sha256 = (
            hashlib.sha256(Path(whitelist).read_bytes()).hexdigest() if self.defer_cardinal and whitelist else None
        )
        self._baseline_normalizer = None
        self._runtime_bundle = None
        self._max_numeric_digits = 12 if lang == 'en' else None
        self.last_fallback_reason = None
        self.fast_path = fast_path and lang == 'en'
        self._inference_cache = ByteLRU(inference_cache_bytes)
        self._inference_graphs = None
        if runtime_dir:
            from nemo_text_processing.text_normalization.deferred_runtime import load_deferred_runtime

            self._runtime_bundle = load_deferred_runtime(runtime_dir, language=lang, input_case=input_case)
            bundle_deterministic = getattr(self._runtime_bundle, 'deterministic', True)
            if deterministic != bundle_deterministic:
                raise ValueError(
                    f'This runtime requires deterministic={bundle_deterministic}; '
                    'Russian bundles use the single-best nondeterministic grammar.'
                )
            if post_process and lang in {'en', 'hi', 'ja', 'vi', 'pt'} and self._runtime_bundle.post_processor is None:
                raise ValueError(
                    'This bundle has no post-processor; use post_process=False or export a matching bundle.'
                )
            self._max_numeric_digits = self._runtime_bundle.max_numeric_digits
        self.post_processor = None

        if not runtime_dir:
            if lang == "en":
                from nemo_text_processing.text_normalization.en.verbalizers.post_processing import PostProcessingFst
                from nemo_text_processing.text_normalization.en.verbalizers.verbalize_final import VerbalizeFinalFst

                if post_process and not runtime_dir:
                    self.post_processor = PostProcessingFst(cache_dir=cache_dir, overwrite_cache=overwrite_cache)

                if deterministic:
                    from nemo_text_processing.text_normalization.en.taggers.tokenize_and_classify import ClassifyFst
                else:
                    if lm:
                        from nemo_text_processing.text_normalization.en.taggers.tokenize_and_classify_lm import (
                            ClassifyFst,
                        )
                    else:
                        from nemo_text_processing.text_normalization.en.taggers.tokenize_and_classify_with_audio import (
                            ClassifyFst,
                        )
            elif lang == 'ru':
                # Ru TN only support non-deterministic cases and produces multiple normalization options
                # use normalize_with_audio.py
                from nemo_text_processing.text_normalization.ru.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.ru.verbalizers.verbalize_final import VerbalizeFinalFst
            elif lang == 'de':
                from nemo_text_processing.text_normalization.de.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.de.verbalizers.verbalize_final import VerbalizeFinalFst
            elif lang == 'es':
                from nemo_text_processing.text_normalization.es.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.es.verbalizers.verbalize_final import VerbalizeFinalFst
            elif lang == 'fr':
                from nemo_text_processing.text_normalization.fr.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.fr.verbalizers.verbalize_final import VerbalizeFinalFst
            elif lang == 'sv':
                from nemo_text_processing.text_normalization.sv.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.sv.verbalizers.verbalize_final import VerbalizeFinalFst
            elif lang == 'hu':
                from nemo_text_processing.text_normalization.hu.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.hu.verbalizers.verbalize_final import VerbalizeFinalFst
            elif lang == 'zh':
                from nemo_text_processing.text_normalization.zh.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.zh.verbalizers.verbalize_final import VerbalizeFinalFst
            elif lang == 'ar':
                from nemo_text_processing.text_normalization.ar.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.ar.verbalizers.verbalize_final import VerbalizeFinalFst
            elif lang == 'hi':
                from nemo_text_processing.text_normalization.hi.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.hi.verbalizers.post_processing import PostProcessingFst
                from nemo_text_processing.text_normalization.hi.verbalizers.verbalize_final import VerbalizeFinalFst

                if post_process:
                    self.post_processor = PostProcessingFst(cache_dir=cache_dir, overwrite_cache=overwrite_cache)
            elif lang == 'it':
                from nemo_text_processing.text_normalization.it.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.it.verbalizers.verbalize_final import VerbalizeFinalFst
            elif lang == 'hy':
                from nemo_text_processing.text_normalization.hy.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.hy.verbalizers.verbalize_final import VerbalizeFinalFst
            elif lang == 'rw':
                from nemo_text_processing.text_normalization.rw.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.rw.verbalizers.verbalize_final import VerbalizeFinalFst
            elif lang == 'ja':
                from nemo_text_processing.text_normalization.ja.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.ja.verbalizers.post_processing import PostProcessingFst
                from nemo_text_processing.text_normalization.ja.verbalizers.verbalize_final import VerbalizeFinalFst

                if post_process:
                    self.post_processor = PostProcessingFst(cache_dir=cache_dir, overwrite_cache=overwrite_cache)
            elif lang == 'vi':
                from nemo_text_processing.text_normalization.vi.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.vi.verbalizers.post_processing import PostProcessingFst
                from nemo_text_processing.text_normalization.vi.verbalizers.verbalize_final import VerbalizeFinalFst

                if post_process:
                    self.post_processor = PostProcessingFst(cache_dir=cache_dir, overwrite_cache=overwrite_cache)
            elif lang == 'pt':
                from nemo_text_processing.text_normalization.pt.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.pt.verbalizers.post_processing import PostProcessingFst
                from nemo_text_processing.text_normalization.pt.verbalizers.verbalize_final import VerbalizeFinalFst

                if post_process:
                    self.post_processor = PostProcessingFst(cache_dir=cache_dir, overwrite_cache=overwrite_cache)
            elif lang == 'ko':
                from nemo_text_processing.text_normalization.ko.taggers.tokenize_and_classify import ClassifyFst
                from nemo_text_processing.text_normalization.ko.verbalizers.verbalize_final import VerbalizeFinalFst
            else:
                raise NotImplementedError(f"Language {lang} has not been supported yet.")

        self.input_case = input_case
        if runtime_dir:
            self.tagger = (
                self._runtime_bundle.baseline_tagger if runtime_variant == 'baseline' else self._runtime_bundle.tagger
            )
            self.verbalizer = (
                self._runtime_bundle.baseline_verbalizer
                if runtime_variant == 'baseline'
                else self._runtime_bundle.verbalizer
            )
            if runtime_variant == 'optimized':
                self.cardinal_renderer = getattr(self._runtime_bundle, 'cardinal_renderer', None)
            self.post_processor = self._runtime_bundle.post_processor if post_process else None
            baseline_tagger = self._runtime_bundle.baseline_tagger
            baseline_verbalizer = self._runtime_bundle.baseline_verbalizer
        elif self.defer_cardinal:
            # Freeze the caller's ordinary pair first. Recompiling an unchanged
            # verbalizer in a second cache can select different equal-cost
            # paths, and rebuilding language grammars can have side effects.
            # Only the transformed classifier needs its own cache namespace.
            baseline_cache = cache_dir
            if whitelist and cache_dir is not None and cache_dir != 'None':
                baseline_cache = str(Path(cache_dir) / ('baseline_whitelist_' + self._whitelist_sha256))
            baseline_tagger = ClassifyFst(
                input_case=input_case,
                deterministic=deterministic,
                cache_dir=baseline_cache,
                overwrite_cache=overwrite_cache,
                whitelist=whitelist,
            )
            self.verbalizer = VerbalizeFinalFst(
                deterministic=deterministic,
                cache_dir=cache_dir,
                overwrite_cache=overwrite_cache,
            )
            baseline_verbalizer = self.verbalizer
            from nemo_text_processing.text_normalization.deferred_runtime import deferred_cache_directory

            raw_cache = deferred_cache_directory(cache_dir, language=lang)
            self.tagger = ClassifyFst(
                defer_cardinal=True,
                input_case=input_case,
                deterministic=deterministic,
                cache_dir=raw_cache,
                overwrite_cache=overwrite_cache,
                whitelist=whitelist,
            )
            self.cardinal_renderer = self.tagger.cardinal_renderer
        else:
            self.tagger = (
                LookaheadTagger(lookahead_dir, language=lang, input_case=input_case, mode='tn')
                if lookahead_dir
                else ClassifyFst(
                    input_case=self.input_case,
                    deterministic=deterministic,
                    cache_dir=cache_dir,
                    overwrite_cache=overwrite_cache,
                    whitelist=whitelist,
                )
            )
            if lookahead_dir and self.tagger.metadata.get('defer_cardinal'):
                raise ValueError('Load a complete deferred bundle with runtime_dir, not a tagger-only lookahead_dir.')
            self.verbalizer = VerbalizeFinalFst(
                deterministic=deterministic, cache_dir=cache_dir, overwrite_cache=overwrite_cache
            )
        self.max_number_of_permutations_per_split = max_number_of_permutations_per_split
        self.parser = TokenParser()
        self.lang = lang
        detokenizer = _LazyMosesDetokenizer if runtime_dir else _create_moses_detokenizer
        self.moses_detokenizer = detokenizer(lang=lang)
        if self.defer_cardinal:
            baseline = copy.copy(self)
            baseline.tagger, baseline.verbalizer = baseline_tagger, baseline_verbalizer
            baseline.defer_cardinal = False
            baseline.cardinal_renderer = None
            baseline._cardinal_tag_cache = OrderedDict()
            baseline._baseline_normalizer = None
            baseline._runtime_bundle = None
            baseline.parser = TokenParser()
            baseline._inference_cache = ByteLRU(0)
            baseline.moses_detokenizer = detokenizer(lang=lang)
            self._baseline_normalizer = baseline

    def export_runtime(self, output_dir, *, lookahead=True):
        """Atomically export the paired raw and fallback grammars for serving."""
        if not self.defer_cardinal:
            raise ValueError('export_runtime requires defer_cardinal=True or a loaded deferred runtime.')
        from nemo_text_processing.text_normalization.deferred_runtime import export_deferred_runtime

        return export_deferred_runtime(self, output_dir, lookahead=lookahead)

    def stream(self, profile=None, *, frontend=None, **options):
        """Create an experimental English text-delta normalization session.

        ``frontend`` can be a prepared StreamingFrontend or its exported directory.
        Without one, the first call compiles recognizers from this normalizer's
        uncached source graphs and retains them for later streams. Cached taggers
        and runtime bundles must use an explicitly prepared frontend.

        Profiles accept top-level class actions and constrained customer rules.
        Concatenate emitted text directly and call finish() at end of input.
        The normalizer and frontend have mutable caches/parser state: serialize
        access or allocate a separate pair per worker. Existing normalize()
        behavior is unaffected. See tutorials/experimental_streaming.md.
        """
        streaming = importlib.import_module("nemo_text_processing.text_normalization.streaming")
        if frontend is None:
            if not hasattr(self, "_streaming_frontend"):
                self._streaming_frontend = streaming.StreamingFrontend.from_normalizer(self)
            frontend = self._streaming_frontend
        elif isinstance(frontend, (str, Path)):
            frontend = streaming.StreamingFrontend.load(frontend)
        return streaming.NormalizationStream(self, frontend, profile, **options)

    def normalize_profile(self, text, profile=None, *, frontend=None, punct_post_process=True):
        """Apply a profile to a complete input.

        The default profile delegates to ordinary whole-input normalize().
        Nondefault profiles reuse the streaming maximal-span policy, so their
        result is a consistency reference, not an independent accuracy oracle.
        """
        streaming = importlib.import_module("nemo_text_processing.text_normalization.streaming")
        parsed = (
            profile.profile
            if isinstance(profile, streaming.CompiledProfile)
            else (streaming.NormalizationProfile.parse(profile))
        )
        if parsed.all_normalize and not parsed.rules:
            return self.normalize(text, punct_post_process=punct_post_process)
        stream = self.stream(profile, frontend=frontend, punct_post_process=punct_post_process)
        return "".join(e.text for e in stream.push_text(text) + stream.finish())

    def normalize_list(
        self,
        texts: List[str],
        verbose: bool = False,
        punct_pre_process: bool = False,
        punct_post_process: bool = False,
        batch_size: int = 1,
        n_jobs: int = 1,
        **kwargs,
    ):
        """
        NeMo text normalizer

        Args:
            texts: list of input strings
            verbose: whether to print intermediate meta information
            punct_pre_process: whether to do punctuation pre-processing
            punct_post_process: whether to do punctuation post-processing
            n_jobs: the maximum number of concurrently running jobs. If -1 all CPUs are used. If 1 is given,
                no parallel computing code is used at all, which is useful for debugging. For n_jobs below -1,
                (n_cpus + 1 + n_jobs) are used. Thus for n_jobs = -2, all CPUs but one are used.
            batch_size: Number of examples for each process

        Returns converted list input strings
        """
        from joblib import Parallel, delayed
        from tqdm import tqdm

        def _process_batch(batch, verbose, punct_pre_process, punct_post_process, **kwargs):
            """
            Normalizes batch of text sequences
            Args:
                batch: list of texts
                verbose: whether to print intermediate meta information
                punct_pre_process: whether to do punctuation pre-processing
                punct_post_process: whether to do punctuation post-processing
            """
            normalized_lines = [
                self.normalize(
                    text,
                    verbose=verbose,
                    punct_pre_process=punct_pre_process,
                    punct_post_process=punct_post_process,
                    **kwargs,
                )
                for text in tqdm(batch)
            ]
            return normalized_lines

        # to save intermediate results to a file
        batch = min(len(texts), batch_size)

        try:
            normalized_texts = Parallel(n_jobs=n_jobs)(
                delayed(_process_batch)(texts[i : i + batch], verbose, punct_pre_process, punct_post_process, **kwargs)
                for i in range(0, len(texts), batch)
            )
        except BaseException as e:
            raise e

        normalized_texts = list(itertools.chain(*normalized_texts))
        return normalized_texts

    def _estimate_number_of_permutations_in_nested_dict(
        self, token_group: Dict[str, Union[OrderedDict, str, bool]]
    ) -> int:
        num_perms = 1
        for k, inner in token_group.items():
            if isinstance(inner, dict):
                num_perms *= self._estimate_number_of_permutations_in_nested_dict(inner)
        num_perms *= factorial(len(token_group))
        return num_perms

    def _split_tokens_to_reduce_number_of_permutations(self, tokens: List[dict]) -> List[List[dict]]:
        """
        Splits a sequence of tokens in a smaller sequences of tokens in a way that maximum number of composite
        tokens permutations does not exceed ``max_number_of_permutations_per_split``.

        For example,

        .. code-block:: python

            # setup normalizer with self.max_number_of_permutations_per_split=6
             tokens = [
                {"tokens": {"date": {"year": "twenty eighteen", "month": "december", "day": "thirty one"}}},
                {"tokens": {"date": {"year": "twenty eighteen", "month": "january", "day": "eight"}}},
            ]
            split = normalizer._split_tokens_to_reduce_number_of_permutations(tokens)
            assert split == [
                [{"tokens": {"date": {"year": "twenty eighteen", "month": "december", "day": "thirty one"}}}],
                [{"tokens": {"date": {"year": "twenty eighteen", "month": "january", "day": "eight"}}}],
            ]

        Date tokens contain 3 items each which gives 6 permutations for every date. Since there are 2 dates, total
        number of permutations would be ``6 * 6 == 36``. Parameter ``self.max_number_of_permutations_per_split`` equals 6,
        so input sequence of tokens is split into 2 smaller sequences.

        Args:
            tokens: a list of dictionaries, possibly nested.

        Returns:
            a list of smaller sequences of tokens resulting from ``tokens`` split.
        """
        splits = []
        prev_end_of_split = 0
        current_number_of_permutations = 1
        for i, token_group in enumerate(tokens):
            n = self._estimate_number_of_permutations_in_nested_dict(token_group)
            if n * current_number_of_permutations > self.max_number_of_permutations_per_split:
                splits.append(tokens[prev_end_of_split:i])
                prev_end_of_split = i
                current_number_of_permutations = 1
            if n > self.max_number_of_permutations_per_split:
                raise ValueError(
                    f"Could not split token list with respect to condition that every split can generate number of "
                    f"permutations less or equal to "
                    f"`self.max_number_of_permutations_per_split={self.max_number_of_permutations_per_split}`. "
                    f"There is an unsplittable token group that generates more than "
                    f"{self.max_number_of_permutations_per_split} permutations. Try to increase "
                    f"`--max_number_of_permutations_per_split` parameter."
                )
            current_number_of_permutations *= n
        splits.append(tokens[prev_end_of_split:])
        assert sum([len(s) for s in splits]) == len(tokens)
        return splits

    def normalize(
        self, text: str, verbose: bool = False, punct_pre_process: bool = False, punct_post_process: bool = False
    ) -> str:
        """Convert written text to spoken form with the requested punctuation processing.

        Deferred mode retries the ordinary pipeline on ambiguous best readings
        and respects the numeric window recorded in its language's runtime.
        ``last_fallback_reason`` describes this call on the current instance.
        """
        cache = getattr(self, '_inference_cache', None)
        key = None
        if cache is not None and cache.max_bytes and not verbose:
            try:
                byte_abi = pynini.accep('\u00e9').num_states() == 3
            except Exception:
                byte_abi = False
            if byte_abi:
                baseline = getattr(self, '_baseline_normalizer', None)
                graphs = [self.tagger, self.verbalizer, self.post_processor, self.cardinal_renderer]
                if baseline is not None:
                    graphs.extend([baseline.tagger, baseline.verbalizer])
                previous = getattr(self, '_inference_graphs', None)
                if (
                    previous is None
                    or len(previous) != len(graphs)
                    or any(left is not right for left, right in zip(previous, graphs))
                ):
                    cache.clear()
                    self._inference_graphs = tuple(graphs)
                key = (
                    text,
                    punct_pre_process,
                    punct_post_process,
                    self.fast_path,
                    getattr(self, '_max_numeric_digits', None),
                    *(id(graph) for graph in graphs),
                )
                cached = cache.get(key)
                if cached is not None:
                    output, self.last_fallback_reason = cached
                    return output
        output = self._normalize_guarded(text, verbose, punct_pre_process, punct_post_process)
        if key is not None:
            size = 512 + 4 * (len(text.encode()) + len(output.encode()))
            cache.put(key, (output, getattr(self, 'last_fallback_reason', None)), size)
        return output

    def clear_inference_cache(self):
        """Call after in-place grammar mutation; caching is opt-in and worker-local."""
        self._inference_cache.clear()

    def inference_cache_info(self):
        return self._inference_cache.info()

    def analyze(self, text):
        """Tag once and retain immutable fields for later verbalization/alignment.

        English byte-ABI source text is retained verbatim. Analyses are owned by
        this normalizer; do not mutate its graphs while an analysis is in use.
        """
        self.last_fallback_reason = None
        return analyze_text(self, text)

    def verbalize_analysis(self, analysis, *, punct_post_process=True):
        """Render an existing tagged analysis without running the tagger again."""
        return verbalize_tagged(self, analysis, punct_post_process=punct_post_process)

    def _normalize_guarded(self, text, verbose=False, punct_pre_process=False, punct_post_process=False):
        baseline = getattr(self, '_baseline_normalizer', None)
        if baseline is None:
            return self._normalize(text, verbose, punct_pre_process, punct_post_process)
        self.last_fallback_reason = None
        limit = self._max_numeric_digits
        spans = re.findall(r'[0-9][0-9,.]*', text) if limit is not None else ()
        outside_scope = limit is not None and any(sum(char.isdigit() for char in span) > limit for span in spans)
        if not outside_scope:
            try:
                return self._normalize(text, verbose, punct_pre_process, punct_post_process)
            except AmbiguousRewrite:
                self.last_fallback_reason = 'ambiguous_rewrite'
        else:
            self.last_fallback_reason = 'numeric_scope'
        baseline.post_processor = self.post_processor
        return baseline.normalize(text, verbose, punct_pre_process, punct_post_process)

    @staticmethod
    def _compose_graph(graph, escaped_text, compose_filter=None):
        """Compose through an immutable bundle handle without copying its full graph."""
        compose = getattr(graph, 'compose', None)
        if callable(compose):
            if compose_filter is not None:
                return compose(escaped_text, compose_filter=compose_filter)
            return compose(escaped_text)
        if compose_filter is not None:
            return pynini.compose(escaped_text, getattr(graph, 'fst', graph), compose_filter=compose_filter)
        return escaped_text @ getattr(graph, 'fst', graph)

    def _replay_cardinals(self, tokens, precision_delta=1e-6):
        """Recover original cardinal tags before the ordinary verbalizer stage."""
        renderer = getattr(self, 'cardinal_renderer', None)
        if renderer is None:
            return tokens
        cacheable = getattr(self, '_runtime_bundle', None) is not None
        if cacheable:
            # A cached decoded tag must not cross a caller's string-token
            # context. Ordinary Normalizer still honors that context; only
            # the optional memoization is restricted to the byte grammar ABI.
            try:
                cacheable = pynini.accep('é').num_states() == 3
            except Exception:
                cacheable = False
        if cacheable and self._cardinal_cache_identity is not renderer:
            self._cardinal_tag_cache.clear()
            self._cardinal_cache_identity = renderer
        for token in tokens:
            outer = token.get('tokens')
            if not isinstance(outer, dict):
                continue
            cardinal = outer.get('cardinal')
            if not isinstance(cardinal, dict) or set(cardinal) != {'raw_value'}:
                continue
            spelling = cardinal['raw_value']
            if not isinstance(spelling, str):
                raise AmbiguousRewrite('Malformed deferred cardinal spelling; use the original pipeline.')
            cache_key = (spelling, precision_delta)
            if cacheable and cache_key in self._cardinal_tag_cache:
                fields = copy.deepcopy(self._cardinal_tag_cache[cache_key])
                self._cardinal_tag_cache.move_to_end(cache_key)
            else:
                lattice = self._compose_graph(renderer, pynini.escape(spelling))
                chosen = guarded_best_path(lattice, delta=precision_delta, tagger=True)
                if chosen.start() == -1:
                    raise AmbiguousRewrite('The deferred spelling has no original cardinal reading.')
                parser = TokenParser()
                try:
                    parser(chosen.string())
                    rendered = parser.parse()
                    if len(rendered) != 1 or set(rendered[0]) != {'cardinal'}:
                        raise ValueError('Expected one complete original cardinal tag')
                    fields = rendered[0]['cardinal']
                    if not isinstance(fields, dict) or not fields:
                        raise ValueError('Expected original cardinal fields')
                except Exception as error:
                    raise AmbiguousRewrite('Cannot replay the original cardinal structure safely.') from error
                if cacheable:
                    self._cardinal_tag_cache[cache_key] = copy.deepcopy(fields)
                    if len(self._cardinal_tag_cache) > 1024:
                        self._cardinal_tag_cache.popitem(last=False)
            outer['cardinal'] = fields
        return tokens

    def _normalize(
        self, text: str, verbose: bool = False, punct_pre_process: bool = False, punct_post_process: bool = False
    ) -> str:
        """
        Main function. Normalizes tokens from written to spoken form
            e.g. 12 kg -> twelve kilograms

        Args:
            text: string that may include semiotic classes
            punct_pre_process: whether to perform punctuation pre-processing, for example, [25] -> [ 25 ]
            punct_post_process: whether to normalize punctuation
            verbose: whether to print intermediate meta information

        Returns: spoken form
        """
        logger.setLevel('DEBUG' if verbose else 'INFO')
        if len(text.split()) > 500:
            logger.warning(
                "Your input is too long and could take a long time to normalize. "
                "Use split_text_into_sentences() to make the input shorter and then call normalize_list()."
            )
        original_text = text
        if punct_pre_process:
            text = pre_process(text)
        text = text.strip()
        if not text:
            logger.debug(text)
            return text
        text = pynini.escape(text)
        tagged_lattice = self.find_tags(text)
        tagged_text = Normalizer.select_tag(tagged_lattice)
        logger.debug(tagged_text)

        if getattr(self, 'fast_path', False) and (
            getattr(self, 'cardinal_renderer', None) is None or 'raw_value:' not in tagged_text
        ):
            # NeMo emits verbalizer-ready order for most inputs. If the original
            # tags are not accepted, retain parsing and permutation fallback.
            verbalizer_lattice = self.find_verbalizer(pynini.escape(tagged_text))
            if verbalizer_lattice.start() != -1:
                output = Normalizer.select_verbalizer(verbalizer_lattice)
                return self._finish_normalization(output, original_text, punct_post_process)

        self.parser(tagged_text)
        tokens = self.parser.parse()
        if getattr(self, 'cardinal_renderer', None) is not None:
            # Local number costs can differ before they round to the same
            # float32 cost in a larger sentence. Replay must use the full
            # tagging context's precision scale, including partial path costs.
            scale = 0.0
            for state in tagged_lattice.states():
                final_weight = float(tagged_lattice.final(state))
                if isfinite(final_weight):
                    scale += abs(final_weight)
                scale += sum(abs(float(arc.weight)) for arc in tagged_lattice.arcs(state))
            precision_delta = max(1e-6, 8 * 2**-23 * max(1.0, scale))
            tokens = self._replay_cardinals(tokens, precision_delta=precision_delta)
        output = self._verbalize_tokens(tokens, text)
        if output is None:
            return text
        return self._finish_normalization(output, original_text, punct_post_process)

    def _verbalize_tokens(self, tokens, text):
        split_tokens = self._split_tokens_to_reduce_number_of_permutations(tokens)
        output = ""
        for s in split_tokens:
            try:
                tags_reordered = self.generate_permutations(s)
                verbalizer_lattice = None
                for tagged_text in tags_reordered:
                    tagged_text = pynini.escape(tagged_text)

                    verbalizer_lattice = self.find_verbalizer(tagged_text)
                    if verbalizer_lattice.num_states() != 0:
                        break
                if verbalizer_lattice is None:
                    logger.warning(f"No permutations were generated from tokens {s}")
                    return None
                output += ' ' + Normalizer.select_verbalizer(verbalizer_lattice)
            except AmbiguousRewrite:
                raise
            except Exception as e:
                logger.warning("Failed text: " + text + str(e))
                return None
        return output[1:]

    def _finish_normalization(self, output, original_text, punct_post_process):
        output = SPACE_DUP.sub(' ', output)
        if (
            self.lang in ["en", "hi", "ja", "vi", "pt"]
            and hasattr(self, 'post_processor')
            and self.post_processor is not None
        ):
            output = self.post_process(output)

        if punct_post_process:
            # do post-processing based on Moses detokenizer
            output = self.moses_detokenizer.detokenize([output], unescape=False)
            output = post_process_punct(input=original_text, normalized_text=output)
        return output

    def normalize_line(
        self,
        line: str,
        verbose: bool = False,
        punct_pre_process=False,
        punct_post_process=True,
        text_field: str = "text",
        output_field: str = "normalized",
        **kwargs,
    ):
        """
        Normalizes "text_field" in line from a .json manifest

        Args:
            line: line of a .json manifest
            verbose: set to True to see intermediate output of normalization
            punct_pre_process: set to True to do punctuation pre-processing
            punct_post_process: set to True to do punctuation post-processing
            text_field: name of the field in the manifest to normalize
            output_field: name of the field in the manifest to save normalized text
        """
        line = json.loads(line)

        normalized_text = self.normalize(
            text=line[text_field],
            verbose=verbose,
            punct_pre_process=punct_pre_process,
            punct_post_process=punct_post_process,
            **kwargs,
        )
        line[output_field] = normalized_text
        return line

    def normalize_manifest(
        self,
        manifest: str,
        n_jobs: int,
        punct_pre_process: bool,
        punct_post_process: bool,
        batch_size: int,
        output_filename: Optional[str] = None,
        text_field: str = "text",
        verbose: bool = False,
        **kwargs,
    ):
        """
        Normalizes "text_field" from .json manifest.

        Args:
            manifest: path to .json manifest file
            n_jobs: the maximum number of concurrently running jobs. If -1 all CPUs are used. If 1 is given,
                no parallel computing code is used at all, which is useful for debugging. For n_jobs below -1,
                (n_cpus + 1 + n_jobs) are used. Thus for n_jobs = -2, all CPUs but one are used.
            punct_pre_process: set to True to do punctuation pre-processing
            punct_post_process: set to True to do punctuation post-processing
            batch_size: number of samples to process per iteration (int)
            output_filename: path to .json file to save normalized text
            text_field: name of the field in the manifest to normalize
            **kwargs are need for audio-based normalization that requires extra args
        """
        from joblib import Parallel, delayed
        from tqdm import tqdm

        def _process_batch(
            batch_idx: int,
            batch: List[str],
            dir_name: str,
            verbose=verbose,
            punct_pre_process=False,
            punct_post_process=True,
            text_field: str = "text",
            output_field: str = "normalized",
            **kwargs,
        ):
            """
            Normalizes batch of text sequences
            Args:
                batch: list of texts
                batch_idx: batch index
                dir_name: path to output directory to save results
            """
            normalized_lines = [
                self.normalize_line(
                    line=line,
                    verbose=verbose,
                    punct_post_process=punct_post_process,
                    punct_pre_process=punct_pre_process,
                    text_field=text_field,
                    output_field=output_field,
                    **kwargs,
                )
                for line in tqdm(batch)
            ]

            with open(f"{dir_name}/{batch_idx:06}.json", "w") as f_out:
                for line in normalized_lines:
                    if isinstance(line[output_field], set):
                        if len(line[output_field]) > 1:
                            logger.warning("Len of " + str(line[output_field]) + " > 1 ")
                        line[output_field] = line[output_field].pop()

                    f_out.write(json.dumps(line, ensure_ascii=False) + '\n')

            logger.info(f"Batch -- {batch_idx} -- is complete")

        if output_filename is None:
            output_filename = manifest.replace('.json', '_normalized.json')

        with open(manifest, 'r') as f:
            lines = f.readlines()

        logger.warning(f'Normalizing {len(lines)} line(s) of {manifest}...')

        # to save intermediate results to a file
        batch = min(len(lines), batch_size)

        tmp_dir = "/tmp/parts"
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)
        os.makedirs(tmp_dir)

        Parallel(n_jobs=n_jobs)(
            delayed(_process_batch)(
                idx,
                lines[i : i + batch],
                tmp_dir,
                text_field=text_field,
                verbose=verbose,
                punct_pre_process=punct_pre_process,
                punct_post_process=punct_post_process,
                **kwargs,
            )
            for idx, i in enumerate(range(0, len(lines), batch))
        )

        # aggregate all intermediate files
        with open(output_filename, "w") as f_out:
            for batch_f in sorted(glob(f"{tmp_dir}/*.json")):
                with open(batch_f, "r") as f_in:
                    lines = f_in.read()
                    f_out.write(lines)

        logger.warning(f'Normalized version saved at {output_filename}')

    def split_text_into_sentences(self, text: str, additional_split_symbols: str = "") -> List[str]:
        r"""
        Split text into sentences.

        Args:
            text: text
            additional_split_symbols: Symbols to split sentences if eos sentence split resulted in a long sequence.
                Use '|' as a separator between symbols, for example: ';|:'. Use '\s' to split by space.

        Returns list of sentences
        """
        lower_case_unicode = ""
        upper_case_unicode = ""

        if self.lang == "ru":
            lower_case_unicode = '\u0430-\u04ff'
            upper_case_unicode = '\u0410-\u042f'

        # end of quoted speech - to be able to split sentences by full stop
        text = re.sub(r"([\.\?\!])([\"\'])", r"\g<2>\g<1> ", text)

        # remove extra space
        text = re.sub(r" +", " ", text)

        # remove space in the middle of the lower case abbreviation to avoid splitting into separate sentences
        matches = re.findall(rf"[a-z{lower_case_unicode}]\.\s[a-z{lower_case_unicode}]\.", text)
        for match in matches:
            text = text.replace(match, match.replace(". ", "."))

        # Read and split transcript by utterance (roughly, sentences)
        split_pattern = rf"(?<!\w\.\w.)(?<![A-Z{upper_case_unicode}][a-z{lower_case_unicode}]+\.)(?<![A-Z{upper_case_unicode}]\.)(?<=\.|\?|\!|\.”|\?”\!”)\s(?![0-9]+[a-z]*\.)"
        sentences = regex.split(split_pattern, text)
        sentences = additional_split(sentences, additional_split_symbols)
        return sentences

    def _permute(self, d: OrderedDict) -> List[str]:
        """
        Creates reorderings of dictionary elements and serializes as strings

        Args:
            d: (nested) dictionary of key value pairs

        Return permutations of different string serializations of key value pairs
        """
        l = []
        if PRESERVE_ORDER_KEY in d.keys():
            d_permutations = [d.items()]
        else:
            d_permutations = itertools.permutations(d.items())
        for perm in d_permutations:
            subl = [""]
            for k, v in perm:
                if isinstance(v, str):
                    subl = ["".join(x) for x in itertools.product(subl, [f"{k}: \"{v}\" "])]
                elif isinstance(v, OrderedDict):
                    rec = self._permute(v)
                    subl = ["".join(x) for x in itertools.product(subl, [f" {k} {{ "], rec, [f" }} "])]
                elif isinstance(v, bool):
                    subl = ["".join(x) for x in itertools.product(subl, [f"{k}: true "])]
                else:
                    raise ValueError("Key: " + str(k) + " Value: " + str(v))
            l.extend(subl)
        return l

    def generate_permutations(self, tokens: List[dict]):
        """
        Generates permutations of string serializations of list of dictionaries

        Args:
            tokens: list of dictionaries

        Returns string serialization of list of dictionaries
        """

        def _helper(prefix: str, token_list: List[dict], idx: int):
            """
            Generates permutations of string serializations of given dictionary

            Args:
                token_list: list of dictionaries
                prefix: prefix string
                idx:    index of next dictionary

            Returns string serialization of dictionary
            """
            if idx == len(token_list):
                yield prefix
                return
            token_options = self._permute(token_list[idx])
            for token_option in token_options:
                yield from _helper(prefix + token_option, token_list, idx + 1)

        return _helper("", tokens, 0)

    def find_tags(self, text: str) -> 'pynini.FstLike':
        """
        Given text use tagger Fst to tag text

        Args:
            text: sentence

        Returns: tagged lattice
        """
        lattice = self._compose_graph(self.tagger, text)
        return (
            guarded_best_path(lattice, tagger=True)
            if getattr(self, '_baseline_normalizer', None) is not None
            else lattice
        )

    @staticmethod
    def select_tag(lattice: 'pynini.FstLike') -> str:
        """
        Given tagged lattice return shortest path

        Args:
            lattice: pynini.FstLike tag lattice

        Returns: shortest path
        """
        tagged_text = pynini.shortestpath(lattice, nshortest=1, unique=True).string()
        return tagged_text

    def find_verbalizer(self, tagged_text: str) -> 'pynini.FstLike':
        """
        Given tagged text creates verbalization lattice
        This is context-independent.

        Args:
            tagged_text: input text

        Returns: verbalized lattice
        """
        lattice = self._compose_graph(self.verbalizer, tagged_text)
        return guarded_best_path(lattice) if getattr(self, '_baseline_normalizer', None) is not None else lattice

    @staticmethod
    def select_verbalizer(lattice: 'pynini.FstLike') -> str:
        """
        Given verbalized lattice return shortest path

        Args:
            lattice: verbalization lattice
            text: full text line to raise in case of an exception

        Returns: shortest path
        """
        output = pynini.shortestpath(lattice, nshortest=1, unique=True).string()
        # lattice = output @ self.verbalizer.punct_graph
        # output = pynini.shortestpath(lattice, nshortest=1, unique=True).string()
        return output

    def post_process(self, normalized_text: 'pynini.FstLike') -> str:
        """
        Runs post-processing graph on normalized text

        Args:
            normalized_text: normalized text

        Returns: shortest path
        """
        normalized_text = normalized_text.strip()
        if not normalized_text:
            return normalized_text
        normalized_text = pynini.escape(normalized_text)

        if self.post_processor is not None:
            if callable(getattr(self.post_processor, 'compose', None)):
                lattice = self._compose_graph(self.post_processor, normalized_text, compose_filter='alt_sequence')
                if lattice.start() == pynini.NO_STATE_ID:
                    raise RewriteError('Composition failure')
                normalized_text = lattice_to_top_string(lattice.project('output').rmepsilon())
            else:
                normalized_text = top_rewrite(normalized_text, self.post_processor.fst)
        return normalized_text


def parse_args():
    parser = ArgumentParser()
    input = parser.add_mutually_exclusive_group()
    input.add_argument("--text", dest="input_string", help="input string", type=str)
    input.add_argument(
        "--input_file",
        dest="input_file",
        help="input file path. "
        "The input file can be either a .txt file containing one example for normalization per line or "
        "a .json manifest file. Field to normalize in .json manifest is specified with `--manifest_text_field` arg.",
        type=str,
    )
    parser.add_argument(
        '--manifest_text_field',
        help="The field in a .json manifest to normalize (applicable only when input_file is a .json manifest)",
        type=str,
        default="text",
    )
    parser.add_argument(
        "--output_field",
        help="Name of the field in a .json manifest in which to save normalized text (applicable only when input_file is a .json manifest)",
        type=str,
        default="normalized",
    )
    parser.add_argument('--output_file', dest="output_file", help="Output file path", type=str)
    parser.add_argument(
        "--language",
        help="language",
        choices=["en", "de", "es", "fr", "hu", "sv", "zh", "ar", "it", "hy", "ja", "hi", "ko", "vi", "pt", "rw", "ru"],
        default="en",
        type=str,
    )
    parser.add_argument(
        "--input_case",
        help="Input text capitalization, set to 'cased' if text contains capital letters."
        "This argument affects normalization rules applied to the text. Note, `lower_cased` won't lower case input.",
        choices=["lower_cased", "cased"],
        default="cased",
        type=str,
    )
    parser.add_argument("--verbose", help="print info for debugging", action='store_true')
    parser.add_argument(
        "--no_post_process",
        help="WFST-based post processing, e.g. to remove extra spaces added during TN, normalize punctuation marks [could differ from the input]. Only Eng is supported, not supported in Sparrowhawk",
        action="store_true",
    )
    parser.add_argument(
        "--punct_post_process",
        help="Add this flag to enable punctuation post processing to match input.",
        action="store_true",
    )
    parser.add_argument(
        "--punct_pre_process",
        help="Add this flag to add spaces around square brackets, otherwise text between square brackets won't be normalized",
        action="store_true",
    )
    parser.add_argument("--overwrite_cache", help="Add this flag to re-create .far grammar files", action="store_true")
    parser.add_argument(
        "--whitelist",
        help="Path to a file with with whitelist replacement,"
        "e.g., for English, whitelist files are stored under text_normalization/en/data/whitelist",
        default=None,
        type=str,
    )
    parser.add_argument(
        "--cache_dir",
        help="path to a dir with .far grammar file. Set to None to avoid using cache",
        default=None,
        type=str,
    )
    parser.add_argument("--n_jobs", default=-2, type=int, help="The maximum number of concurrently running jobs")
    parser.add_argument('--lookahead_dir', help='Directory containing an exported OpenFst lookahead tagger')
    parser.add_argument(
        '--defer_cardinal', action='store_true', help='Enable guarded language-specific cardinal deferral'
    )
    parser.add_argument('--runtime_dir', help='Load a complete paired deferred runtime bundle')
    parser.add_argument('--runtime_variant', choices=['optimized', 'baseline'], default='optimized')
    parser.add_argument(
        '--non_deterministic', action='store_true', help='Use the existing single-best Russian grammar'
    )
    parser.add_argument('--export_runtime', help='Export a paired deferred runtime with lookahead to a new directory')
    parser.add_argument("--batch_size", default=200, type=int, help="Number of examples for each process")
    parser.add_argument(
        "--max_number_of_permutations_per_split",
        default=729,
        type=int,
        help="a maximum number of permutations which can be generated from input sequence of tokens.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    whitelist = os.path.abspath(args.whitelist) if args.whitelist else None

    if not args.input_string and not args.input_file and not args.export_runtime:
        raise ValueError("Either `--text` or `--input_file` required")

    normalizer = Normalizer(
        input_case=args.input_case,
        post_process=not args.no_post_process,
        cache_dir=args.cache_dir,
        overwrite_cache=args.overwrite_cache,
        whitelist=whitelist,
        lang=args.language,
        deterministic=not args.non_deterministic,
        max_number_of_permutations_per_split=args.max_number_of_permutations_per_split,
        lookahead_dir=args.lookahead_dir,
        defer_cardinal=args.defer_cardinal,
        runtime_dir=args.runtime_dir,
        runtime_variant=args.runtime_variant,
    )
    if args.export_runtime:
        print(normalizer.export_runtime(args.export_runtime))
    start_time = perf_counter()
    if args.input_string:
        output = normalizer.normalize(
            args.input_string,
            verbose=args.verbose,
            punct_pre_process=args.punct_pre_process,
            punct_post_process=args.punct_post_process,
        )
        print("=" * 40)
        print(output)
        print("=" * 40)
    elif args.input_file:
        if args.input_file.endswith(".json"):
            normalizer.normalize_manifest(
                args.input_file,
                n_jobs=args.n_jobs,
                punct_pre_process=args.punct_pre_process,
                punct_post_process=args.punct_post_process,
                batch_size=args.batch_size,
                text_field=args.manifest_text_field,
                output_field=args.output_field,
                output_filename=args.output_file,
                verbose=args.verbose,
            )

        else:
            logger.info("Loading data: " + args.input_file)
            data = load_file(args.input_file)

            logger.info("- Data: " + str(len(data)) + " sentences")
            normalizer_prediction = normalizer.normalize_list(
                data,
                verbose=args.verbose,
                punct_pre_process=args.punct_pre_process,
                punct_post_process=args.punct_post_process,
            )
            if args.output_file:
                write_file(args.output_file, normalizer_prediction)
                logger.info(f"- Normalized. Writing out to {args.output_file}")
            else:
                logger.info(normalizer_prediction)

    logger.info(f"Execution time: {perf_counter() - start_time:.02f} sec")
