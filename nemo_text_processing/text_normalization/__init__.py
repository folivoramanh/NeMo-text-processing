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

"""Public normalizers, imported only when their classes are requested.

Importing a compiled serving/bundle module should not also import the source
normalizer or the optional audio-alignment stack. Class objects retain their
original modules and identities, including for existing pickle references.
"""

__all__ = ['Normalizer', 'NormalizerWithAudio']


def __getattr__(name):
    if name == 'Normalizer':
        from nemo_text_processing.text_normalization.normalize import Normalizer

        value = Normalizer
    elif name == 'NormalizerWithAudio':
        from nemo_text_processing.text_normalization.normalize_with_audio import NormalizerWithAudio

        value = NormalizerWithAudio
    else:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
