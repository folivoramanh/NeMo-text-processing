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

"""Handoff contracts: pytest --cpu PATH --junitxml=tests.xml; fake async transport."""

import asyncio

import pytest

from nemo_text_processing.text_normalization.output import CommittedTextWriter

pytestmark = [pytest.mark.unit, pytest.mark.run_only_on("CPU")]


def test_first_send_is_immediate_and_remaining_text_is_exact():
    async def run():
        chunks, traces, heard = [], [], asyncio.Event()

        async def send(text):
            chunks.append(text)
            heard.set()

        writer = CommittedTextWriter(send, delay_ms=1000, trace=traces.append)
        await writer.push("Hello")
        await asyncio.wait_for(heard.wait(), 1)
        assert chunks == ["Hello"]
        for text in ["  caf\u00e9", " on", " may fifth"]:
            await writer.push(text)
        await writer.finish()
        assert "".join(chunks) == "Hello  caf\u00e9 on may fifth"
        assert len(chunks) == 2
        assert [row["type"] for row in traces].count("tn.commit") == 4
        await writer.finish()

    asyncio.run(run())


def test_deadline_flushes_without_further_input():
    async def run():
        heard = asyncio.Event()

        async def send(text):
            assert text == "one committed phrase"
            heard.set()

        writer = CommittedTextWriter(send, first_delay_ms=10)
        await writer.push("one committed phrase")
        await asyncio.wait_for(heard.wait(), 1)
        await writer.finish()

    asyncio.run(run())


def test_size_splitting_never_inserts_whitespace_or_cuts_words():
    async def run():
        chunks = []

        async def send(text):
            chunks.append(text)

        writer = CommittedTextWriter(send, max_chars=8)
        text = "  one two three enormousword four  "
        await writer.push(text)
        await writer.finish()
        assert "".join(chunks) == text
        assert any("enormousword" in chunk for chunk in chunks)
        assert all(chunk.strip() for chunk in chunks[:-1])

    asyncio.run(run())


def test_cancel_discards_unsent_text_and_rejects_later_pushes():
    async def run():
        chunks = []

        async def send(text):
            chunks.append(text)

        writer = CommittedTextWriter(send, first_delay_ms=10000)
        await writer.push("unsent")
        await writer.cancel()
        assert chunks == []
        with pytest.raises(RuntimeError):
            await writer.push("later")

    asyncio.run(run())


def test_transport_failure_propagates_without_a_blocked_queue():
    async def run():
        async def send(text):
            raise RuntimeError("transport failed")

        writer = CommittedTextWriter(send, queue_size=1)
        try:
            await writer.push("first")
            with pytest.raises(RuntimeError, match="transport failed"):
                await asyncio.wait_for(writer.finish(), 1)
        except RuntimeError as error:
            assert str(error) == "transport failed"
        finally:
            await writer.cancel()

    asyncio.run(run())
