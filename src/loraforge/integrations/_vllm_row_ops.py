# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shenghui Li
"""Lazily imported device metadata conversion for the pinned vLLM bridge."""

import torch
import triton
import triton.language as tl


@triton.jit
def _segments(counts, starts, ids, prefix, indptr, slots, CHUNKS: tl.constexpr):
    group = tl.program_id(0)
    count = tl.load(counts + group)
    first = tl.load(starts + group)
    end = tl.load(prefix + group)
    number = tl.cdiv(count, 16)
    base = end - number
    j = tl.arange(0, CHUNKS)
    tl.store(indptr + base + j, first + j * 16, j < number)
    tl.store(slots + base + j, tl.load(ids + group), j < number)
    if number > 0:
        tl.store(indptr + end, first + count)


def segments(counts, starts, ids, tokens):
    chunks = (counts + 15) // 16
    prefix = torch.cumsum(chunks, 0, dtype=torch.int32)
    capacity = (tokens + 15) // 16 + ids.numel()
    indptr = torch.empty(capacity + 1, dtype=torch.int32, device=ids.device)
    slots = torch.empty(capacity, dtype=torch.int32, device=ids.device)
    _segments[(ids.numel(),)](
        counts,
        starts,
        ids,
        prefix,
        indptr,
        slots,
        CHUNKS=triton.next_power_of_2(max(1, (tokens + 15) // 16)),
    )
    return indptr, slots, prefix[-1:].contiguous()
