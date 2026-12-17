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

"""Worker-owned, byte-accounted LRU storage for compiled runtime artifacts."""

from collections import OrderedDict


class ByteLRU:
    """Bound retained entries by declared bytes; eviction never invalidates a handle.

    The bound covers cache-owned estimates, not live requests, Python allocator
    overhead or memory retained by the OpenFst allocator. Instances are owned by
    one normalizer/frontend worker, just like its mutable parser state.
    """

    def __init__(self, max_bytes, max_entries=1024):
        if not isinstance(max_bytes, int) or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        if not isinstance(max_entries, int) or max_entries < 0:
            raise ValueError("max_entries must be a nonnegative integer")
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._items = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = self.evictions = 0

    def get(self, key, default=None):
        item = self._items.get(key)
        if item is None:
            self.misses += 1
            return default
        self.hits += 1
        self._items.move_to_end(key)
        return item[0]

    def put(self, key, value, size):
        if not isinstance(size, int) or size < 0:
            raise ValueError("Entry size must be a nonnegative integer")
        previous = self._items.pop(key, None)
        if previous is not None:
            self.bytes -= previous[1]
        if not self.max_entries or not self.max_bytes or size > self.max_bytes:
            return value
        while self._items and (self.bytes + size > self.max_bytes or len(self._items) >= self.max_entries):
            _, (_, removed_size) = self._items.popitem(last=False)
            self.bytes -= removed_size
            self.evictions += 1
        self._items[key] = (value, size)
        self.bytes += size
        return value

    def clear(self):
        self._items.clear()
        self.bytes = 0

    def info(self):
        return {
            "entries": len(self._items),
            "estimated_bytes": self.bytes,
            "max_entries": self.max_entries,
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }
