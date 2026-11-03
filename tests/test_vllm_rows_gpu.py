# SPDX-License-Identifier: Apache-2.0
"""Real native rank groups, RowExpand and graph slot updates."""

import pytest

torch = pytest.importorskip("torch")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="allocated GPU required"),
]


@pytest.mark.parametrize("row_decode,limit", [(True, 64), (False, 64), (False, 16)])
@pytest.mark.parametrize("tokens", [7, 39])
def test_mixed_rank_native_fallback_and_graph(row_decode, limit, tokens):
    pytest.importorskip("vllm")
    from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta

    from loraforge.integrations.vllm_rows import _Entry, _operator

    torch.manual_seed(716)
    ranks = [1, 7, 20, 64, 128]
    a = torch.zeros(5, 1, 128, 32, dtype=torch.bfloat16, device="cuda")
    b = torch.zeros(5, 1, 24, 128, dtype=torch.bfloat16, device="cuda")
    weights = {}
    for i, rank in enumerate(ranks):
        a[i, 0, :rank].normal_(std=0.1)
        b[i, 0, :, :rank].normal_(std=0.1)
        if rank <= 64:
            weights[str(i + 1)] = b[i, 0, :, :rank].cpu()
    entry = _Entry(weights, {i + 1: r for i, r in enumerate(ranks)}, b)
    for i in range(5):
        entry.bind(i, i + 1)
    x = torch.randn(tokens, 32, dtype=torch.bfloat16, device="cuda")
    routes = torch.arange(tokens, device="cuda", dtype=torch.int32) % 6 - 1
    meta = LoRAKernelMeta.make(5, tokens, "cuda")
    meta.prepare_tensors(routes)
    y = torch.empty(tokens, 34, dtype=torch.bfloat16, device="cuda")
    op = _operator()

    def run():
        y.fill_(0.125)
        op(
            y,
            x,
            a,
            b,
            entry.shadow,
            entry.offsets,
            entry.strides,
            entry.ranks,
            entry.scales,
            entry.slice_offsets,
            *meta.meta_args(tokens, True),
            entry.buckets,
            5,
            row_decode,
            limit,
        )

    def check():
        reference = torch.full_like(y, 0.125)
        for t, slot in enumerate(routes.tolist()):
            if slot < 0:
                continue
            rank = ranks[slot]
            z = (a[slot, 0, :rank].double() @ x[t].double()).bfloat16()
            delta = (b[slot, 0, :, :rank].double() @ z.double()).bfloat16()
            reference[t, 5:29] = delta + reference[t, 5:29]
        relative = (y.double() - reference.double()).norm() / reference.double().norm()
        assert relative.item() < 0.01
        torch.testing.assert_close(y[:, :5], reference[:, :5], rtol=0, atol=0)
        torch.testing.assert_close(y[:, 29:], reference[:, 29:], rtol=0, atol=0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # Reuse native slots with immutable fleet B at the same metadata addresses.
    a[[0, 3]] = a[[3, 0]].clone()
    b[[0, 3]] = b[[3, 0]].clone()
    ranks[0], ranks[3] = ranks[3], ranks[0]
    entry.bind(0, 4)
    entry.bind(3, 1)
    routes.copy_(routes.roll(1))
    meta.prepare_tensors(routes)
    graph.replay()
    check()
