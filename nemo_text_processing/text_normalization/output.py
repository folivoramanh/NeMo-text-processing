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

"""Optional asynchronous handoff for already committed text; never changes text."""

import asyncio
import math
import re
import time

_END = object()
_BOUNDARY = re.compile(r"[.!?;:]\s*$")
_WHITESPACE = re.compile(r"\s")


class CommittedTextWriter:
    """One writer with bounded backpressure and timer-driven chunk coalescing.

    Call from an active event loop with an async ``send(text)`` callback. Push
    exact, separator-bearing StreamEmit.text deltas; finish() drains them, while
    cancel() discards only unsent text. The first chunk is immediate by default.
    Delays bound intentional queue residence, not network/service scheduling.
    Size thresholds split at whitespace, never inside a word or an entity that
    has not been committed. A single oversized word is sent intact.
    """

    def __init__(
        self,
        send,
        *,
        delay_ms=20.0,
        first_delay_ms=0.0,
        max_chars=240,
        queue_size=128,
        trace=None,
    ):
        if any(not math.isfinite(value) or value < 0 for value in (delay_ms, first_delay_ms)):
            raise ValueError("Handoff delays must be finite and nonnegative")
        if not isinstance(max_chars, int) or max_chars < 1 or not isinstance(queue_size, int) or queue_size < 1:
            raise ValueError("Handoff size limits must be positive integers")
        self._send = send
        self._delay, self._first_delay = delay_ms / 1000, first_delay_ms / 1000
        self._max_chars, self._trace = max_chars, trace
        self._queue = asyncio.Queue(maxsize=queue_size)
        self._closed = self._cancelled = False
        self._task = asyncio.create_task(self._run(), name="committed-text-writer")

    def _record(self, kind, **values):
        if self._trace is not None:
            self._trace({"type": kind, "time": time.perf_counter(), **values})

    async def _put(self, value):
        if self._task.done():
            self._task.result()
            raise RuntimeError("Committed text writer has stopped")
        pending = asyncio.create_task(self._queue.put(value))
        try:
            await asyncio.wait([pending, self._task], return_when=asyncio.FIRST_COMPLETED)
            if self._task.done():
                self._task.result()
                if not pending.done():
                    raise RuntimeError("Committed text writer stopped before enqueue")
            await pending
        finally:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)

    async def push(self, text):
        if self._closed:
            raise RuntimeError("Cannot push after writer finish/cancel")
        if not isinstance(text, str):
            raise TypeError("Committed text must be decoded strings")
        if text:
            committed = time.perf_counter()
            self._record("tn.commit", chars=len(text))
            await self._put((text, committed))

    async def finish(self):
        if self._cancelled:
            raise RuntimeError("Committed text writer was cancelled")
        if not self._closed:
            self._closed = True
            await self._put(_END)
        await self._task

    async def cancel(self):
        self._closed = self._cancelled = True
        if not self._task.done():
            self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)
        while not self._queue.empty():
            self._queue.get_nowait()

    async def _run(self):
        pending, deadline, sent = "", None, False

        async def flush():
            nonlocal pending, deadline, sent
            while pending:
                end = len(pending)
                if end > self._max_chars:
                    boundaries = list(_WHITESPACE.finditer(pending, 0, self._max_chars + 1))
                    split = boundaries[-1].start() if boundaries else -1
                    if split <= 0:
                        boundary = _WHITESPACE.search(pending, self._max_chars)
                        split = boundary.start() if boundary is not None else -1
                    if split > 0:
                        end = split
                chunk, pending = pending[:end], pending[end:]
                if not chunk:
                    break
                self._record("handoff.send_start", chars=len(chunk))
                await self._send(chunk)
                self._record("handoff.send_done", chars=len(chunk))
                sent = True
            deadline = None

        while True:
            timeout = None if deadline is None else max(0, deadline - time.perf_counter())
            if timeout == 0:
                await flush()
                continue
            try:
                item = (
                    await asyncio.wait_for(self._queue.get(), timeout)
                    if timeout is not None
                    else (await self._queue.get())
                )
            except asyncio.TimeoutError:
                await flush()
                continue
            if item is _END:
                await flush()
                return
            text, committed = item
            if not pending:
                deadline = committed + (self._delay if sent else self._first_delay)
            pending += text
            if deadline <= time.perf_counter() or len(pending) >= self._max_chars or _BOUNDARY.search(pending):
                await flush()
