# SPDX-License-Identifier: Apache-2.0
"""Pattern-aware file loading and native packed-slice execution."""

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
safetensors = pytest.importorskip("safetensors.torch")

from loraforge.integrations.vllm_loader import load_vllm_adapter  # noqa: E402


def source(tmp_path, rslora=False):
    torch.manual_seed(617)
    config = {
        "peft_type": "LORA",
        "r": 3,
        "lora_alpha": 9,
        "target_modules": ["q_proj", "k_proj", "v_proj"],
        "rank_pattern": {"k_proj": 7, "v_proj": 2},
        "alpha_pattern": {"k_proj": 11, "v_proj": 3},
        "use_rslora": rslora,
        "bias": "none",
    }
    weights = {}
    for name, rank in zip(config["target_modules"], (3, 7, 2), strict=True):
        prefix = f"base_model.model.model.layers.0.self_attn.{name}"
        weights[prefix + ".lora_A.weight"] = torch.randn(rank, 24) * 0.1
        weights[prefix + ".lora_B.weight"] = torch.randn(16, rank) * 0.1
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    safetensors.save_file(weights, tmp_path / "adapter_model.safetensors")
    return tmp_path


def load(path, **kwargs):
    return load_vllm_adapter(
        path,
        adapter_id=3,
        max_rank=kwargs.get("max_rank", 16),
        dtype=kwargs.get("dtype", torch.float32),
        expected_modules={"q_proj", "k_proj", "v_proj"},
    )


@pytest.mark.parametrize("rslora", [False, True])
def test_patterns_and_packed_scaling(tmp_path, rslora):
    from vllm.lora.lora_weights import PackedLoRALayerWeights

    path = source(tmp_path, rslora)
    original = safetensors.load_file(path / "adapter_model.safetensors")
    model = load(path)
    assert model.id == 3 and model.rank == 7
    layers = [model.loras[f"model.layers.0.self_attn.{n}_proj"] for n in "qkv"]
    assert [m.rank for m in layers] == [3, 7, 2]
    for layer, rank, alpha in zip(layers, (3, 7, 2), (9, 11, 3), strict=True):
        assert layer.scaling == pytest.approx(alpha / (rank**0.5 if rslora else rank))
        assert layer.lora_a.shape == (rank, 24)
    expected = [m.lora_b.clone() * m.scaling for m in layers]
    packed = PackedLoRALayerWeights.pack(layers)
    packed.optimize()
    for actual, reference in zip(packed.lora_b, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    # Repeated native optimization must not apply scaling again.
    packed.optimize()
    for actual, reference in zip(packed.lora_b, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for key, value in safetensors.load_file(path / "adapter_model.safetensors").items():
        torch.testing.assert_close(value, original[key], rtol=0, atol=0)


def test_actual_pattern_rank_limit(tmp_path):
    path = source(tmp_path)
    # The global config rank is 3; one module has rank 7.
    with pytest.raises(ValueError, match="module rank exceeds"):
        load(path, max_rank=4)


def test_unsupported_dtype(tmp_path):
    with pytest.raises(ValueError, match="requires FP16"):
        load(source(tmp_path), dtype=torch.int8)


def test_loader_registration_and_native_lifecycle(tmp_path, monkeypatch):
    from vllm.lora.request import LoRARequest
    from vllm.lora.worker_manager import WorkerLoRAManager
    from vllm.model_executor.models.utils import WeightsMapper

    from loraforge.integrations import vllm_loader as integration

    original = WorkerLoRAManager._load_adapter
    monkeypatch.setattr(WorkerLoRAManager, "_load_adapter", original)
    monkeypatch.setattr(integration, "_installed", None)
    activate = WorkerLoRAManager.add_adapter
    integration.install_vllm_adapter_loader()
    integration.install_vllm_adapter_loader()
    manager = SimpleNamespace(
        model=SimpleNamespace(
            hf_to_vllm_mapper=WeightsMapper(
                orig_to_new_stacked={".q_proj": (".qkv_proj", "q")}
            )
        ),
        modules={"qkv_proj": SimpleNamespace(tp_size=1)},
        supported_lora_modules={"qkv_proj"},
        packed_modules_mapping={"qkv_proj": ["q_proj", "k_proj", "v_proj"]},
        moe_ep_load_spec=None,
    )
    worker = SimpleNamespace(
        _adapter_manager=manager,
        lora_config=SimpleNamespace(
            max_lora_rank=16, lora_dtype=torch.float32, fully_sharded_loras=False
        ),
    )
    request = LoRARequest("toy", 3, str(source(tmp_path)))
    model = WorkerLoRAManager._load_adapter(worker, request)
    assert model.rank == 7 and len(model.loras) == 3
    assert WorkerLoRAManager.add_adapter is activate
    manager.modules["qkv_proj"].tp_size = 2
    with pytest.raises(ValueError, match="TP=1"):
        WorkerLoRAManager._load_adapter(worker, request)
    manager.modules["qkv_proj"].tp_size = 1
    manager.model.hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.": "other."}
    )
    with pytest.raises(ValueError, match="TP=1"):
        WorkerLoRAManager._load_adapter(worker, request)
    monkeypatch.setattr(WorkerLoRAManager, "_load_adapter", original)
    with pytest.raises(RuntimeError, match="conflict"):
        integration.install_vllm_adapter_loader()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="allocated GPU required")
@pytest.mark.parametrize("rslora", [False, True])
def test_native_mixed_rank_slices_and_slot_reuse(tmp_path, rslora):
    from vllm.config import LoRAConfig
    from vllm.lora.lora_weights import PackedLoRALayerWeights
    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU

    model = load(source(tmp_path, rslora), dtype=torch.bfloat16)
    layers = [model.loras[f"model.layers.0.self_attn.{n}_proj"] for n in "qkv"]
    packed = PackedLoRALayerWeights.pack(layers)
    a = [torch.zeros(2, 1, 16, 24, dtype=torch.bfloat16, device="cuda") for _ in layers]
    b = [torch.zeros(2, 1, 16, 16, dtype=torch.bfloat16, device="cuda") for _ in layers]
    x = torch.randn(5, 24, dtype=torch.bfloat16, device="cuda")
    routes = torch.tensor([-1, 0, 1, 0, 1], dtype=torch.int32, device="cuda")
    config = LoRAConfig(max_loras=2, max_lora_rank=16, specialize_active_lora=True)
    wrapper = PunicaWrapperGPU(32, 32, "cuda", lora_config=config)
    wrapper.is_prefill = True
    wrapper.token_mapping_meta.prepare_tensors(routes)
    for slot in (0, 1, 0):
        for i, (aa, bb) in enumerate(zip(packed.lora_a, packed.lora_b, strict=True)):
            a[i].zero_()
            b[i].zero_()
            a[i][slot, 0, : aa.shape[0]].copy_(aa)
            b[i][slot, 0, :, : bb.shape[1]].copy_(bb)
        y = torch.zeros(5, 48, dtype=torch.bfloat16, device="cuda")
        wrapper.add_lora_linear(y, x, tuple(a), tuple(b), 1.0, (16, 16, 16))
        reference = torch.zeros_like(y)
        for t in (routes == slot).nonzero().flatten().tolist():
            for i, (aa, bb) in enumerate(
                zip(packed.lora_a, packed.lora_b, strict=True)
            ):
                z = (aa.double() @ x[t].cpu().double()).bfloat16()
                delta = (bb.double() @ z.double()).bfloat16().cuda()
                reference[t, i * 16 : (i + 1) * 16] = delta
        error = (y.double() - reference.double()).norm() / reference.double().norm()
        assert error.item() < 0.01
        torch.testing.assert_close(
            y[routes != slot], reference[routes != slot], rtol=0, atol=0
        )
