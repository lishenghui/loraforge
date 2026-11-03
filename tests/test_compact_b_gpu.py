# SPDX-License-Identifier: Apache-2.0
"""Compact fleet storage: real row execution, graph rebinding and streams."""

import pytest

torch = pytest.importorskip("torch")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="allocated GPU required"),
]

from loraforge.ops import row_expand  # noqa: E402
from loraforge.runtime import CompactBStore  # noqa: E402


def make_store(**kwargs):
    torch.manual_seed(311)
    weights = {
        "small": torch.randn(17, 3).bfloat16(),
        "large": torch.randn(17, 17).bfloat16(),
    }
    return CompactBStore(weights, 2, device="cuda:0", **kwargs), weights


def setup():
    store, weights = make_store()
    z = torch.randn(4, 32, device="cuda:0", dtype=torch.bfloat16)
    output = torch.empty(4, 17, device="cuda:0", dtype=torch.bfloat16)

    def i(values):
        return torch.tensor(values, device="cuda:0", dtype=torch.int32)

    meta = dict(
        segment_indptr=i([0, 2, 4]),
        segment_slots=i([0, 1]),
        token_indices=i([0, 2, 1, 3]),
        slice_offsets=i([0, 17]),
        segment_count=i([2]),
    )

    def run(view):
        output.zero_()
        row_expand(z, output=output, **vars(view), **meta)

    def check(keys):
        expected = torch.zeros_like(output)
        for slot, key in enumerate(keys):
            if key is None:
                continue
            weight = weights[key].cuda()
            for token in [0, 2] if slot == 0 else [1, 3]:
                expected[token] = (
                    weight.double() @ z[token, : weight.shape[1]].double()
                ).bfloat16()
        torch.testing.assert_close(output, expected, rtol=0.015, atol=0.03125)

    return store, run, check


def test_layout_accounting_and_failures():
    store, weights = make_store()
    # 17*4 elements, aligned next offset 72, then 17*32 elements, plus metadata.
    assert store.tensor_bytes == (72 + 17 * 32) * 2 + 2 * 20
    store.bind(0, "small")
    store.bind(1, "large")
    with store.borrow() as view:
        ptrs = [t.data_ptr() for t in vars(view).values()]
        assert view.b_offsets.tolist() == [0, 72]
        assert view.b_strides.tolist() == [4, 32]
        assert view.ranks.tolist() == [3, 17]
        block = view.b[72:].view(17, 32).cpu()
        torch.testing.assert_close(block[:, :17], weights["large"], rtol=0, atol=0)
        assert not block[:, 17:].count_nonzero()
        with pytest.raises(RuntimeError, match="active readers"):
            store.bind(0, None)
    with pytest.raises(ValueError, match="unknown"):
        store.bind(0, "absent")
    with pytest.raises(ValueError, match="outside"):
        store.bind(2, "small")
    with store.borrow() as view:
        assert ptrs == [t.data_ptr() for t in vars(view).values()]
        assert view.ranks.tolist() == [3, 17]
    with pytest.raises(ValueError, match="byte limit"):
        make_store(max_tensor_bytes=store.tensor_bytes - 1)


def test_graph_rebind_without_address_changes():
    store, run, check = setup()
    store.bind(0, "small")
    store.bind(1, "large")
    stream = torch.cuda.Stream(device=0)
    stream.wait_stream(torch.cuda.current_stream(0))
    with torch.cuda.stream(stream), store.borrow() as view:
        for _ in range(3):
            run(view)
    torch.cuda.current_stream(0).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    # Capture on the same stream protected by borrow().
    with torch.cuda.stream(stream), store.borrow() as view:
        pointers = [t.data_ptr() for t in vars(view).values()]
        with torch.cuda.graph(graph, stream=stream):
            run(view)
    for keys in (("large", "small"), (None, "large"), ("small", None)):
        store.bind(0, keys[0])
        store.bind(1, keys[1])
        with store.borrow() as view:
            assert pointers == [t.data_ptr() for t in vars(view).values()]
            graph.replay()
        check(keys)


def test_cross_stream_ordering_and_exception_release():
    store, run, check = setup()
    writer, reader = torch.cuda.Stream(device=0), torch.cuda.Stream(device=0)
    reader.wait_stream(torch.cuda.current_stream(0))
    for keys in (("small", "large"), ("large", None), (None, "small")):
        with torch.cuda.stream(writer):
            store.bind(0, keys[0])
            store.bind(1, keys[1])
        with torch.cuda.stream(reader), store.borrow() as view:
            run(view)
        torch.cuda.current_stream(0).wait_stream(reader)
        check(keys)
    with pytest.raises(RuntimeError, match="user error"), store.borrow():
        raise RuntimeError("user error")
    store.bind(0, None)
