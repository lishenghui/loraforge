# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shenghui Li
"""Retained-rank vLLM 0.26 bridge for dense BF16 TP=1 linear layers.

Native managers own A and padded B pools and LRU ordering. Immutable compact B
and device rank/offset metadata are attached to each projection slice. All
native kernels are imported from vLLM, not copied into this package.
"""

from functools import lru_cache
from importlib.metadata import version
from threading import RLock

_lock = RLock()
_installed = None


@lru_cache(maxsize=1)
def _operator():
    import torch

    from loraforge.ops import row_expand, row_shrink

    @torch.library.custom_op("loraforge::vllm_rows", mutates_args=("y",))
    def linear(
        y: torch.Tensor,
        x: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        shadow: torch.Tensor,
        offsets: torch.Tensor,
        strides: torch.Tensor,
        ranks: torch.Tensor,
        scales: torch.Tensor,
        slice_offsets: torch.Tensor,
        routes: torch.Tensor,
        sorted_tokens: torch.Tensor,
        counts: torch.Tensor,
        starts: torch.Tensor,
        ids: torch.Tensor,
        no_lora: torch.Tensor,
        active: torch.Tensor,
        buckets: list[int],
        offset: int,
        row_decode: bool,
        expand_limit: int,
    ) -> None:
        if no_lora.item() or x.shape[0] == 0:
            return
        from vllm.lora.ops.triton_ops.lora_expand_op import _lora_expand
        from vllm.lora.ops.triton_ops.lora_shrink_op import _lora_shrink
        from vllm.lora.ops.triton_ops.utils import _get_lora_a_ptr, _get_lora_b_ptr

        from ._vllm_row_ops import segments

        # The native CPU specialization flags fix graph launch dimensions;
        # routing, ranks and offsets remain device tensors across slot reuse.
        with torch.cuda.device(x.device):
            # Initialize vLLM's pointer/stride cache from the contiguous native
            # pools. Rank-prefix views retain these exact physical strides;
            # their smaller logical N/K then bounds native kernel work without
            # copying weights or replacing the native kernels.
            _get_lora_a_ptr([a], x.device)
            _get_lora_b_ptr([b], offset, x.device)
            meta = (routes, sorted_tokens, counts, starts, ids, no_lora, active)
            indptr, segslots, nsegments = segments(counts, starts, ids, x.shape[0])
            width = b.shape[-2]
            group_ranks = ranks[ids.clamp_min(0).long()]

            def compact(z, live):
                row_expand(
                    z,
                    shadow,
                    y[:, offset : offset + width],
                    b_offsets=offsets,
                    b_strides=strides,
                    ranks=live,
                    scales=scales,
                    segment_indptr=indptr,
                    segment_slots=segslots,
                    token_indices=sorted_tokens,
                    slice_offsets=slice_offsets,
                    segment_count=nsegments,
                )

            if row_decode:
                supported = torch.where(ranks <= 64, ranks, 0)
                z = torch.empty(
                    (x.shape[0], a.shape[-2]), dtype=x.dtype, device=x.device
                )
                row_shrink(
                    x, a.squeeze(1), z, routes, supported, max_rank=min(64, a.shape[-2])
                )
                compact(z, supported)
            for bucket in buckets:
                if row_decode and bucket <= 64:
                    continue
                low = bucket // 2 if bucket > 1 else 0
                selected = (group_ranks > low) & (group_ranks <= bucket) & (ids >= 0)
                filtered = torch.where(selected, ids, -1)
                group_meta = (*meta[:4], filtered, no_lora, active)
                z = torch.empty(
                    (1, x.shape[0], bucket), dtype=torch.float32, device=x.device
                )
                _lora_shrink(x, [a[..., :bucket, :]], z, *group_meta, 1.0)
                if bucket <= expand_limit:
                    live = torch.where((ranks > low) & (ranks <= bucket), ranks, 0)
                    compact(z[0].to(x.dtype), live)
                else:
                    _lora_expand(
                        z,
                        [b[..., :bucket]],
                        y,
                        *group_meta,
                        offset_start=offset,
                        add_inputs=True,
                    )

    @linear.register_fake
    def fake(*args, **kwargs):
        return None

    return linear


class _Projection:
    def __init__(self, native, entries, threshold):
        self.native = native
        self.entries = entries
        self.threshold = threshold
        self.op = _operator()

    def add_lora_linear(
        self, y, x, a, b, scale, output_slices, *, buffer=None, **kwargs
    ):
        if (
            buffer is not None
            or scale != 1.0
            or kwargs.get("add_inputs", True) is not True
            or set(kwargs) - {"add_inputs"}
        ):
            raise ValueError(
                "retained-rank bridge requires unit-scale additive dense linear execution"
            )
        x, y = x.view(-1, x.shape[-1]), y.view(-1, y.shape[-1])
        meta = self.native.token_mapping_meta.meta_args(x.shape[0], True)
        decode = not self.native.is_prefill
        offset = 0
        for aa, bb, entry, width in zip(a, b, self.entries, output_slices, strict=True):
            self.op(
                y,
                x,
                aa,
                bb,
                entry.shadow,
                entry.offsets,
                entry.strides,
                entry.ranks,
                entry.scales,
                entry.slice_offsets,
                *meta,
                entry.buckets,
                offset,
                decode and x.shape[0] <= self.threshold,
                64 if decode else 16,
            )
            offset += width


class _Entry:
    def __init__(self, weights, rank_map, native):
        import torch

        from loraforge.runtime import CompactBStore

        self.rank_map = rank_map
        slots, width = native.shape[0], native.shape[-2]
        self.ranks = torch.zeros(slots, dtype=torch.int32, device=native.device)
        self.buckets = sorted(
            {1 << (r - 1).bit_length() for r in rank_map.values() if r}
        )
        self.store = (
            CompactBStore(weights, slots, device=str(native.device))
            if weights
            else None
        )
        if self.store is not None:
            view = self.store.ordered_view()
            self.shadow, self.offsets, self.strides, self.scales = (
                view.b,
                view.b_offsets,
                view.b_strides,
                view.scales,
            )
            self.tensor_bytes = self.store.tensor_bytes + self.ranks.numel() * 4 + 8
        else:
            self.shadow = torch.zeros(8, dtype=torch.bfloat16, device=native.device)
            self.offsets = torch.zeros(slots, dtype=torch.int64, device=native.device)
            self.strides = torch.ones(slots, dtype=torch.int32, device=native.device)
            self.scales = torch.ones(slots, dtype=torch.float32, device=native.device)
            self.tensor_bytes = 16 + slots * 20 + 8
        self.slice_offsets = torch.tensor(
            [0, width], dtype=torch.int32, device=native.device
        )

    def bind(self, slot, identity):
        rank = self.rank_map.get(identity, 0)
        if self.store is not None:
            self.store.bind(slot, str(identity) if 0 < rank <= 64 else None)
        self.ranks[slot].fill_(rank)


def install_vllm_rows(
    *,
    adapters: dict[int, str],
    decode_shrink_max_tokens: dict[str, int],
    max_adapter_bytes: int,
) -> None:
    """Install before model construction; immutable fleet identity is required.

    Framework/native pool ordering owns all compact reads, including graph
    replay. Auxiliary LoRA streams, TP/sharding and non-BF16 are rejected.
    ``max_adapter_bytes`` counts native A/B storage plus compact device tensors.
    Decode shrink policy is explicit per packed projection name, with zero
    disabling custom shrink. Prefill RowExpand is limited to rank <=16;
    decode RowExpand to <=64. Larger ranks keep native expand.
    """
    global _installed
    if version("vllm") != "0.26.0":
        raise RuntimeError("LoRAForge requires exactly vLLM 0.26.0")
    if not adapters or any(type(k) is not int or k < 1 for k in adapters):
        raise ValueError("adapters must map positive ids to immutable local paths")
    if type(max_adapter_bytes) is not int or max_adapter_bytes < 1:
        raise ValueError("max_adapter_bytes must be positive")
    if any(type(n) is not int or n < 0 for n in decode_shrink_max_tokens.values()):
        raise ValueError("decode shrink thresholds must be nonnegative integers")
    import torch
    from vllm import envs
    from vllm.lora.model_manager import LoRAModelManager

    from loraforge.ops._row_extension import extension

    from .vllm_loader import install_vllm_adapter_loader, load_vllm_adapter

    if envs.VLLM_LORA_ENABLE_DUAL_STREAM:
        raise ValueError("retained-rank bridge requires native single-stream LoRA")
    signature = (
        tuple(sorted(adapters.items())),
        tuple(sorted(decode_shrink_max_tokens.items())),
        max_adapter_bytes,
    )
    with _lock:
        if _installed is not None:
            if _installed[0] != signature or any(
                getattr(LoRAModelManager, name) is not fn
                for name, fn in _installed[1].items()
            ):
                raise RuntimeError("retained-rank registration conflict")
            return
        originals = {
            name: getattr(LoRAModelManager, name)
            for name in (
                "_create_lora_modules",
                "activate_adapter",
                "_deactivate_adapter",
            )
        }
        if any(fn.__module__ != "vllm.lora.model_manager" for fn in originals.values()):
            raise RuntimeError("refusing to replace foreign model-manager hooks")
        install_vllm_adapter_loader()

        def create(self):
            originals["_create_lora_modules"](self)
            if (
                self.lora_config.lora_dtype != torch.bfloat16
                or self.lora_config.fully_sharded_loras
                or self._is_moe
            ):
                raise ValueError("retained-rank bridge requires dense BF16 TP=1")
            extension()
            expected = {
                leaf
                for name in self.supported_lora_modules
                for leaf in self.packed_modules_mapping.get(name, (name,))
            }
            selected = {}
            storages = {}
            for name, module in self.modules.items():
                if getattr(module, "tp_size", 1) != 1:
                    raise ValueError("retained-rank bridge requires TP=1")
                for attr in ("lora_a_stacked", "lora_b_stacked"):
                    ts = getattr(module, attr, ())
                    ts = (ts,) if isinstance(ts, torch.Tensor) else ts
                    for tensor in ts:
                        storages[tensor.untyped_storage().data_ptr()] = (
                            tensor.untyped_storage().nbytes()
                        )
                bs = getattr(module, "lora_b_stacked", ())
                if isinstance(bs, tuple) and all(
                    b.ndim == 4 and b.shape[1] == 1 for b in bs
                ):
                    selected[name] = ([{} for _ in bs], [{} for _ in bs])
            self.loraforge_sources = {}
            for identity, path in adapters.items():
                adapter = load_vllm_adapter(
                    path,
                    adapter_id=identity,
                    max_rank=self.lora_config.max_lora_rank,
                    dtype=torch.bfloat16,
                    expected_modules=expected,
                )
                self.loraforge_sources[identity] = adapter.loraforge_source_sha256
                self._create_merged_loras_inplace(adapter)
                for name, (weights, ranks) in selected.items():
                    layer = self._get_lora_layer_weights(adapter, name)
                    values = layer.lora_b if layer is not None else None
                    values = (
                        values if isinstance(values, list) else [values] * len(weights)
                    )
                    for ws, rs, value in zip(weights, ranks, values, strict=True):
                        rank = 0 if value is None else value.shape[-1]
                        rs[identity] = rank
                        if 0 < rank <= 64:
                            ws[str(identity)] = value
            self.loraforge_entries = []
            for name, (weights, ranks) in selected.items():
                module = self.modules[name]
                entries = [
                    _Entry(w, r, b)
                    for w, r, b in zip(
                        weights, ranks, module.lora_b_stacked, strict=True
                    )
                ]
                self.loraforge_entries.extend(entries)
                module.punica_wrapper = _Projection(
                    module.punica_wrapper,
                    entries,
                    decode_shrink_max_tokens.get(name.rsplit(".", 1)[-1], 0),
                )
            native_bytes = sum(storages.values())
            compact_bytes = sum(e.tensor_bytes for e in self.loraforge_entries)
            if native_bytes + compact_bytes > max_adapter_bytes:
                raise ValueError(
                    f"native pool plus compact B exceeds ceiling: {native_bytes} + {compact_bytes} > {max_adapter_bytes}"
                )
            self.loraforge_storage = {
                "native_bytes": native_bytes,
                "compact_bytes": compact_bytes,
                "ceiling_bytes": max_adapter_bytes,
            }

        def activate(self, identity):
            adapter = self._registered_adapters[identity]
            source = getattr(adapter, "loraforge_source_sha256", None)
            if source is not None and source != self.loraforge_sources.get(identity):
                raise ValueError(
                    "adapter identity/content differs from frozen compact fleet"
                )
            changed = originals["activate_adapter"](self, identity)
            if changed:
                slot = self.lora_index_to_id.index(identity)
                for entry in self.loraforge_entries:
                    entry.bind(slot, identity if source is not None else None)
            return changed

        def deactivate(self, identity):
            if identity in self.lora_index_to_id:
                slot = self.lora_index_to_id.index(identity)
                for entry in self.loraforge_entries:
                    entry.bind(slot, None)
            return originals["_deactivate_adapter"](self, identity)

        hooks = {
            "_create_lora_modules": create,
            "activate_adapter": activate,
            "_deactivate_adapter": deactivate,
        }
        for name, fn in hooks.items():
            setattr(LoRAModelManager, name, fn)
        _installed = signature, hooks
