# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shenghui Li
"""Fixed-address fleet B storage and stream-ordered slot metadata."""

from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True)
class CompactBView:
    """Read-only-by-contract tensors for row_expand, valid within borrow()."""

    b: object
    b_offsets: object
    b_strides: object
    ranks: object
    scales: object


class CompactBStore:
    """Immutable BF16 fleet shadow for one projection, with rebindable GPU slots.

    ``weights`` maps nonempty string keys to CPU [output_width, rank] BF16
    matrices, already scaled if the serving loader folds alpha into B. Ranks
    must be in 1..64. Each matrix occupies an aligned, power-of-two rank bucket.
    All keys share an output width. No A or native padded pool is allocated.

    Creation and bind() are eager operations; borrow() orders reads against
    writes and protects slot updates while operations are being enqueued.
    Capture inside borrow(), and wrap EVERY graph replay in borrow() too.
    Keep the store alive for the graph lifetime. Metadata addresses never change.
    """

    def __init__(self, weights, slots, *, device, max_tensor_bytes=None):
        import torch

        if type(slots) is not int or slots < 1:
            raise ValueError("slots must be a positive integer")
        if max_tensor_bytes is not None and (
            type(max_tensor_bytes) is not int or max_tensor_bytes < 0
        ):
            raise ValueError("max_tensor_bytes must be a nonnegative integer")
        selected = torch.device(device)
        if selected.type != "cuda" or selected.index is None:
            raise ValueError("device must explicitly select a CUDA/ROCm GPU index")
        if not weights:
            raise ValueError("weights must not be empty")
        entries, cursor, width = {}, 0, None
        for key, value in weights.items():
            if not isinstance(key, str) or not key:
                raise ValueError("weight keys must be nonempty strings")
            if (
                not isinstance(value, torch.Tensor)
                or value.device.type != "cpu"
                or value.dtype != torch.bfloat16
                or value.ndim != 2
                or value.requires_grad
                or value.shape[0] < 1
                or not 1 <= value.shape[1] <= 64
                or not torch.isfinite(value).all()
            ):
                raise ValueError("expected finite inference CPU BF16 B, rank in 1..64")
            if width is not None and width != value.shape[0]:
                raise ValueError("all B matrices must share output width")
            width, rank = value.shape
            bucket = 1 << (rank - 1).bit_length()
            cursor = (cursor + 7) // 8 * 8
            entries[key] = cursor, bucket, rank
            cursor += width * bucket
        size = cursor * 2 + slots * 20
        if max_tensor_bytes is not None and size > max_tensor_bytes:
            raise ValueError("compact B tensor byte limit exceeded")
        self.device = selected
        self.output_width = width
        self.tensor_bytes = size
        self._entries, self._slots = entries, slots
        self._lock, self._readers = RLock(), 0
        self._uses = []
        with torch.cuda.device(selected):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("compact B construction requires eager execution")
            storage = torch.zeros(cursor, dtype=torch.bfloat16, device=selected)
            for key, value in weights.items():
                offset, bucket, rank = entries[key]
                storage[offset : offset + width * bucket].view(width, bucket)[
                    :, :rank
                ].copy_(value)
            self._view = CompactBView(
                storage,
                torch.zeros(slots, dtype=torch.int64, device=selected),
                torch.ones(slots, dtype=torch.int32, device=selected),
                torch.zeros(slots, dtype=torch.int32, device=selected),
                torch.ones(slots, dtype=torch.float32, device=selected),
            )
            self._ready = torch.cuda.Event()
            self._ready.record()

    def bind(self, slot, key):
        """Rebind one native slot to a fleet key, or disable it with None.

        Enqueue metadata updates after prior reads/writes, without host GPU
        synchronization. Failed argument validation preserves the old binding.
        The immutable fleet shadow remains resident after unbinding a slot.
        """
        import torch

        if type(slot) is not int or not 0 <= slot < self._slots:
            raise ValueError("slot outside compact B capacity")
        if key is not None and key not in self._entries:
            raise ValueError("unknown compact B key")
        values = (0, 1, 0) if key is None else self._entries[key]
        with self._lock, torch.cuda.device(self.device):
            if self._readers:
                raise RuntimeError("compact B has active readers")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("binding compact B requires eager execution")
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self._ready)
            for event in self._uses:
                stream.wait_event(event)
            self._uses.clear()
            for tensor, value in zip(
                (self._view.b_offsets, self._view.b_strides, self._view.ranks),
                values,
                strict=True,
            ):
                tensor[slot].fill_(value)
            self._ready.record(stream)

    @contextmanager
    def borrow(self):
        """Read on the current stream, including a graph capture or replay.

        Do not mutate returned tensors or enqueue work on a different stream
        inside this context. Nested/concurrent readers are supported; binding
        is rejected until all readers finish enqueueing their work.
        """
        import torch

        with self._lock, torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("enter borrow before starting graph capture")
            stream.wait_event(self._ready)
            self._readers += 1
        try:
            yield self._view
        finally:
            with self._lock, torch.cuda.device(self.device):
                event = torch.cuda.Event()
                event.record(stream)
                self._uses = [e for e in self._uses if not e.query()]
                self._uses.append(event)
                for tensor in vars(self._view).values():
                    tensor.record_stream(stream)
                self._readers -= 1

    def ordered_view(self):
        """Expose fixed buffers to a framework that owns all execution ordering.

        Unlike borrow(), this does not track readers. The caller must order
        every bind before reads and every read before the next bind, including
        graph replay, exactly as for its native mutable adapter pool. Keep this
        owner alive until all executions/graphs finish. Do not mix this mode
        with concurrent borrow() readers. Intended for framework integrations.
        """
        return self._view
