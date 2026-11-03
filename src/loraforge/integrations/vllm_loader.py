# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shenghui Li
"""Opt-in linear PEFT loader preserving per-module ranks and scaling.

Framework imports are lazy. This bridge targets vLLM 0.26.0, dense linear
adapters and TP=1. It does not install an execution backend or change eviction.
"""

from importlib.metadata import version
from threading import RLock

_lock = RLock()
_installed = None


def load_vllm_adapter(directory, *, adapter_id, max_rank, dtype, expected_modules):
    """Load owned CPU factors into a vLLM LoRAModel without losing PEFT patterns.

    ``expected_modules`` contains unpacked linear leaf names (e.g. q_proj).
    The library validates config, tensors and any export manifest before
    returning. Scaling remains explicit until vLLM's normal optimize/pack step.
    No tensor padding or GPU allocation is performed here.
    """
    if version("vllm") != "0.26.0":
        raise RuntimeError("LoRAForge requires exactly vLLM 0.26.0")
    if type(adapter_id) is not int or adapter_id < 1:
        raise ValueError("adapter_id must be a positive integer")
    if type(max_rank) is not int or max_rank < 1:
        raise ValueError("max_rank must be a positive integer")
    import torch
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.lora_weights import LoRALayerWeights
    from vllm.utils.torch_utils import PIN_MEMORY

    from loraforge.adapters import load_peft_adapter

    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("loader requires FP16, BF16 or FP32")
    adapter = load_peft_adapter(directory)
    loras = {}
    for module in adapter.modules:
        if module.name.rsplit(".", 1)[-1] not in expected_modules:
            raise ValueError(f"unexpected linear module: {module.name}")
        if module.rank > max_rank:
            raise ValueError(f"module rank exceeds max_rank: {module.name}")
        # Own the buffers: vLLM folds scaling into B in place during packing.
        a = module.a.to(dtype=dtype, copy=True).contiguous()
        b = module.b.to(dtype=dtype, copy=True).contiguous()
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError(f"nonfinite factors after dtype cast: {module.name}")
        if PIN_MEMORY and torch.cuda.is_available():
            a, b = a.pin_memory(), b.pin_memory()
        loras[module.name] = LoRALayerWeights(
            module.name, module.rank, module.alpha, a, b, scaling=module.scaling
        )
    model = LoRAModel(adapter_id, max(m.rank for m in adapter.modules), loras)
    model.loraforge_source_sha256 = adapter.source_sha256
    return model


def install_vllm_adapter_loader():
    """Install the pattern-aware loader in this worker, before model loading.

    This deliberately rejects TP, sharding, MoE, model-defined key remapping,
    module skipping and tensorizer checkpoints. Native model-manager packing,
    CPU caching, GPU slots and LRU activation/eviction are unchanged.
    """
    global _installed
    if version("vllm") != "0.26.0":
        raise RuntimeError("LoRAForge requires exactly vLLM 0.26.0")
    from vllm.lora.utils import get_adapter_absolute_path
    from vllm.lora.worker_manager import WorkerLoRAManager

    with _lock:
        current = WorkerLoRAManager._load_adapter
        if _installed is not None:
            if current is not _installed:
                raise RuntimeError("vLLM adapter loader registration conflict")
            return
        if current.__module__ != "vllm.lora.worker_manager":
            raise RuntimeError("refusing to replace a foreign vLLM adapter loader")

        def load(self, request):
            manager = self._adapter_manager
            model = manager.model
            mapper = getattr(model, "hf_to_vllm_mapper", None)
            # Qwen/Llama declare QKV and gate/up fusion mappings. Native LoRA
            # loading removes those before packing its own per-slice weights.
            # Accept that identity remainder; genuine renames stay unsupported.
            mapped = mapper is not None and any(
                vars(mapper.get_unstacked_mapper()).values()
            )
            if (
                request.tensorizer_config_dict
                or request.is_3d_lora_weight
                or self.lora_config.fully_sharded_loras
                or manager.moe_ep_load_spec is not None
                or mapped
                or getattr(model, "lora_skip_prefixes", None)
                or any(getattr(m, "tp_size", 1) != 1 for m in manager.modules.values())
                or "experts" in manager.supported_lora_modules
            ):
                raise ValueError("LoRAForge loader supports unmapped dense TP=1 only")
            expected = {
                leaf
                for name in manager.supported_lora_modules
                for leaf in manager.packed_modules_mapping.get(name, (name,))
            }
            return load_vllm_adapter(
                get_adapter_absolute_path(request.lora_path),
                adapter_id=request.lora_int_id,
                max_rank=self.lora_config.max_lora_rank,
                dtype=self.lora_config.lora_dtype,
                expected_modules=expected,
            )

        WorkerLoRAManager._load_adapter = load
        _installed = load
