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

"""Language-independent deferred cardinal branches and paired grammar caches.

The renderer is the complete, original cardinal classifier, including its sign,
counter, quantity, and morphology fields. Replay it before the ordinary token
parser and verbalizer; composing it directly with a verbalizer would change the
normalizer's separate classification and verbalization decisions.
"""

import hashlib
from pathlib import Path

import pynini
from pynini.lib import pynutil, utf8

DEFERRED_CARDINAL_CACHE_SUFFIX = '_raw_cardinal_v2'
CARDINAL_RENDERER_KEY = 'cardinal_renderer'


def defer_cardinal_graph(original_fst):
    """Return a raw top-level branch and an unchanged original tag renderer.

    Tropical input projection retains the minimum classification cost for each
    original spelling. It also retains native digits, grouping, signs, counters,
    and other accepted input; it imposes no language-independent digit limit.

    Quoted input cannot be represented safely in TokenParser's quoted values.
    Keep that input on the native branch rather than escaping or rejecting it.
    The selector for this native branch is unweighted to avoid charging the
    projected classification cost a second time.
    """
    renderer = original_fst.copy()
    projected = pynini.project(renderer, 'input').optimize()
    safe_value = pynini.closure(utf8.VALID_UTF8_CHAR - '"').optimize()
    raw_input = pynini.compose(projected, safe_value)
    raw = pynutil.insert('cardinal { raw_value: "') + raw_input + pynutil.insert('" }')
    unsafe_input = pynini.difference(projected, safe_value)
    if unsafe_input.start() != -1:
        selector = pynini.arcmap(unsafe_input, map_type='rmweight')
        raw |= pynini.compose(selector, renderer)
    return raw.optimize(), renderer


def deferred_cardinal_cache_path(far_file, whitelist=None):
    """Give paired raw grammars a separate ABI and whitelist-content identity."""
    if far_file is None:
        return None
    path = Path(far_file)
    suffix = DEFERRED_CARDINAL_CACHE_SUFFIX
    if whitelist:
        suffix += '_whitelist_' + hashlib.sha256(Path(whitelist).read_bytes()).hexdigest()
    return str(path.with_name(path.stem + suffix + path.suffix))


def deferred_cardinal_cache_entries(graphs, renderer=None):
    """Store the renderer in the same archive as its matching raw classifier."""
    if renderer is None:
        return graphs
    return dict(graphs, **{CARDINAL_RENDERER_KEY: renderer})


def load_cardinal_renderer(far_file):
    """Restore the renderer from an ABI-2 paired classifier cache."""
    with pynini.Far(str(far_file), mode='r') as archive:
        return archive[CARDINAL_RENDERER_KEY]
