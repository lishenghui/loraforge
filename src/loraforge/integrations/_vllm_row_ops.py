# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shenghui Li
"""Lazily imported device metadata conversion for the pinned vLLM bridge."""

import torch
import triton
import triton.language as tl
from vllm.lora.ops.triton_ops.kernel_utils import do_shrink_kernel
from vllm.lora.ops.triton_ops.utils import get_lora_op_configs


@triton.jit
def _bounded_shrink(
    x,
    a,
    z,
    ranks,
    sorted_tokens,
    counts,
    starts,
    ids,
    M: tl.constexpr,
    CAP: tl.constexpr,
    WIDTH: tl.constexpr,
    A_SLOT: tl.constexpr,
    X_ROW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    ROW_DECODE: tl.constexpr,
):
    group = tl.program_id(1)
    slot = tl.load(ids + group)
    if slot < 0:
        return
    rank = tl.load(ranks + slot)
    if rank == 0 or (ROW_DECODE and rank <= 64):
        return
    # Round up using integer comparisons; native A padding is zero.
    bucket = tl.full((), 1, tl.int32)
    for power in tl.static_range(0, 8):
        bucket = tl.where(rank > (1 << power), 1 << (power + 1), bucket)
    work = tl.program_id(0)
    split = work % SK
    tile = work // SK
    n = tile % tl.cdiv(CAP, BN)
    m = tile // tl.cdiv(CAP, BN)
    count = tl.load(counts + group)
    if n * BN >= bucket or m * BM >= count:
        return
    length = tl.minimum(BM, count - m * BM)
    first = tl.load(starts + group) + m * BM
    rows = tl.load(sorted_tokens + first + tl.arange(0, BM) % length)
    # Reuse vLLM's native matmul/reduction implementation, with an effective
    # rank bound and original pool strides. No weight copies or per-rank pools.
    do_shrink_kernel(
        n,
        split,
        0,
        slot,
        x,
        a,
        z,
        bucket,
        WIDTH,
        length,
        rows,
        X_ROW,
        1,
        A_SLOT,
        WIDTH,
        1,
        M * CAP,
        CAP,
        1,
        1.0,
        BM,
        BN,
        BK,
        WIDTH % (BK * SK) == 0,
        SK,
        1,
        False,
    )


def bounded_shrink(x, a, z, meta, ranks, row_decode):
    _, sorted_tokens, counts, starts, ids, _, active = meta
    config = get_lora_op_configs(
        "shrink",
        max_loras=ids.numel(),
        batch=x.shape[0],
        hidden_size=x.shape[1],
        rank=a.shape[-2],
        num_slices=1,
    )
    bm, bn, bk, sk = (config[k] for k in ("block_m", "block_n", "block_k", "split_k"))
    z.zero_()
    _bounded_shrink[
        (
            sk * triton.cdiv(x.shape[0], bm) * triton.cdiv(a.shape[-2], bn),
            int(active.item()),
        )
    ](
        x,
        a,
        z,
        ranks,
        sorted_tokens,
        counts,
        starts,
        ids,
        x.shape[0],
        a.shape[-2],
        x.shape[1],
        a.stride(0),
        x.stride(0),
        bm,
        bn,
        bk,
        sk,
        row_decode,
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
        num_ctas=config["num_ctas"],
    )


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
