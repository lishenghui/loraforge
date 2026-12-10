# vLLM linear decode integration

This experimental opt-in backend targets **vLLM 0.26.0** and its padded
`PunicaWrapperGPU` slot layout. It is independent of the SGLang integration.
Source attribution is recorded in [provenance](provenance.md#vllm-linear-decode-extraction).

## Activation and dispatch

Install into a separate vLLM environment, since vLLM pins its PyTorch and Triton
dependencies. The compression environment need not be upgraded:

```bash
python -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install -e ".[vllm,dev]"
LORAFORGE_VLLM=1 VLLM_PLUGINS=loraforge vllm serve /path/to/model \
  --enable-lora --specialize-active-lora \
  --lora-modules adapter=/path/to/adapter
```

Alternatively call `loraforge.integrations.vllm.install_vllm_backend()` in
each worker before constructing model layers. The installed general plugin
is inert without `LORAFORGE_VLLM=1`. If other general plugins are needed, list
them explicitly in `VLLM_PLUGINS`. Registration rejects other vLLM versions,
foreign replacements and changed thresholds after activation; repeating the
same registration is safe. Public imports do not load torch, Triton or vLLM.

vLLM 0.26.0 has no dedicated registration hook for this linear method. This
integration replaces only `PunicaWrapperGPU.add_lora_linear` per worker,
retaining the original method for prefill, unspecialized execution and extra
keyword contracts. Other methods, including embedding, logits and MoE, remain
native. Only ranks 1..256 use the custom path.

Inside a mutating opaque PyTorch custom op, batches of at most four tokens per
native active-LoRA specialization use GEMV; larger batches call native vLLM
shrink/expand. `install_vllm_backend(tokens_per_lora=...)` can explicitly set
that threshold before activation. Native metadata's rounded active count is
used, which may include the base-model route; it is not an exact adapter count.
This follows the reference heuristic, not a new measured optimal schedule.

## Layout, numerical and graph contracts

The kernels use padded A `[slots, rank, width]`, B `[slots, output, rank]`,
or their vLLM `[slots, 1, ..., ...]` forms. Routes are GPU int32 slot indices,
with -1 denoting no adapter. Fused slices are separate tensors. The intermediate
is FP32 `[slices, tokens, rank]`. Scaling is applied in shrink; vLLM retains its
normal loaded-weight scaling convention. Unused rank columns must be zeroed by
the native adapter manager. This migration does not provide compact serving
allocations or replace the native scheduler/loading/eviction implementation.

The source split-K shrink uses FP32 atomic additions, so summation order is not
deterministic. Expand rounds the FP32 intermediate to the B-weight dtype,
multiplies and sums in FP32, then rounds the delta to B's dtype before adding
the base output. These boundaries now match native vLLM matrix-dot. Reduction
order still differs, so bitwise agreement is not promised.
Operator tolerances cannot establish full-model token/logprob equivalence.
There is no throughput claim for this extraction.

Warmed calls support CUDA graph capture. Dispatch is fixed within each captured
active-count specialization; routes and weights are read from device buffers on
every replay. vLLM must manage graph selection, fixed addresses and lifetimes.
Changing specialization requires selecting/recapturing the correct graph.
Raw callers must validate route ranges (-1 or a valid slot), order input writes,
and keep buffers alive. Autograd is rejected. Base-route rows remain unchanged
even with `add_inputs=False`, matching the reference/native skipped-token contract.

## Validation

On an allocated GPU in the pinned vLLM environment:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_PLUGINS= \
  python -m pytest tests/test_vllm_gpu.py -v
python -m pytest tests/test_vllm_registration.py -v
```

Tests cover FP32/FP16/BF16 raw GEMV, ranks 1/7/33/128/256, fused slices, masked
tails, row strides, padded/compact source layouts, base routes and offset writes.
Real vLLM tests cover GEMV/native dispatch and graph replay with replaced slot
contents and changed routes. These tests use synthetic tensors and do not
download model weights. Full-model service acceptance, tensor parallelism,
distributed execution, native loader/eviction integration and benchmarks are
separate validation tasks.

### Recorded run — 2026-11-03

An allocated NVIDIA H100 on Pelle passed all **27 GPU cases** in 21.01 seconds.
Environment: Python 3.12.3, vLLM 0.26.0, PyTorch 2.11.0+cu130 and Triton 3.6.0.
The command above used four CPU cores, 16 GiB host memory and one GPU, with
`TORCHINDUCTOR_COMPILE_THREADS=1`. The FP32 relative-norm gate is 2e-5;
FP16/BF16 comparisons use 0.01, including comparisons against native vLLM.
Real kernel-launch observation confirms GEMV is selected for the small decode
cases and is absent from native fallback cases. CUDA graph replay and full-graph
`torch.compile` both passed. The graph tests replace slot values in place;
they do not exercise vLLM's actual adapter manager.

The existing PyTorch 2.7.1+cu126 / PEFT environment passed **86 CPU tests**,
including eight new lazy-import/registration checks. Ruff, wheel and sdist
builds passed. Fresh dependency-free wheel and wheel-from-sdist environments
each passed **31 tests**, with five dependency-requiring modules skipped.
After reinstalling the editable distribution to refresh entrypoint metadata,
a fresh interpreter confirmed native `vllm.plugins.load_general_plugins()`
discovers and activates this plugin. No model weights were downloaded or
full-model token/logprob acceptance results produced in this migration.


### Current-main integration — 2026-11-08

The installer, plugin entrypoint and raw GEMV operators now expose alpha API
metadata. Only explicit installation emits a once-per-process warning;
metadata-only numerical annotations preserve the original function identity.
The optional plugin is registered alongside SGLang, with neither framework
imported by discovery of a disabled plugin. Numerical function bodies and Triton
kernel sources match the H100-validated extraction; only alpha annotation
imports/decorators were added to the implementation modules.

A recovered L40S CUDA 13.0 receipt also contains 27 passing vLLM GPU cases
alongside 13 row tests. Its source-hash properties cover only the row files, so
it is not an independent hash-attested vLLM implementation record. See
[row-validation-l40s.json](row-validation-l40s.json) for the receipt and source
comparison details. Full-model acceptance and throughput remain unmeasured.

### Full-model rounding regression

The initial padded GEMV retained FP32 values through both intermediate and
delta addition. A three-request eager smoke on each real model (two original
adapters plus a no-adapter route) produced matching greedy tokens but selected
logprob differences up to 0.07362 for Qwen and 0.125 for Llama, exceeding the
smoke's 0.05 gate. No-adapter outputs matched exactly. These are diagnostics,
not Figure 12 measurements.

The correction rounds at the two native expansion boundaries described above.
Four exact cancellation regressions independently exercise intermediate and
delta rounding in FP16/BF16. GPU and repeated real-model validation of this
correction are recorded separately from the preceding pre-correction runs.

L40S job `7545856` tested the correction (original commit `05bfcfd`, whose kernel
and launcher sources are identical to this change apart from main's metadata-only
alpha annotations): all 31 GPU cases passed
in 14.99 seconds, including the four new rounding regressions, graph replay
and `torch.compile`. CPU tests passed 130 cases. Ruff, wheel/sdist builds and
independent wheel and rebuilt-sdist installations passed (53 tests each,
6 optional-dependency modules skipped).

The subsequent real-model diagnostic did **not** meet its 0.05 selected-logprob
gate. In the controlled serial run (`7545871`, one sequence at a time, async
scheduling and prefix caching disabled, three repetitions per backend), greedy
tokens matched throughout. Native vLLM itself varied by up to 0.07822 for Qwen
and 0.12439 for Llama across repetitions; the library varied by 0.06134 and
0.18750. Cross-backend differences were 0.06133 and 0.18745. Thus the low-level
rounding regression is fixed, but strict full-model logprob equivalence remains
unestablished. These diagnostic failures are retained; they are not reported
as successful model acceptance. The paper's serving protocol has different
gates and does not require greedy-text repeatability.

## Per-module PEFT loader

`LORAFORGE_VLLM_LOADER=1` enables a separate optional loader through the existing
general plugin. It can be used with native execution (`LORAFORGE_VLLM=0`) or
the padded decode backend. It loads local safetensors through the maintained
PEFT validator, preserving `rank_pattern`, `alpha_pattern` and ordinary/rsLoRA
scaling. vLLM's normal pack/optimize step folds scaling into B exactly once.
The native config helper otherwise discards those pattern fields. No on-disk
padding is added. vLLM still owns its padded GPU pools, CPU cache and LRU policy.

The loader rejects mapped/skipped module names, tensorizer, MoE, tensor
parallelism and fully sharded LoRA. It supports the library's linear adapter
format only. `load_vllm_adapter` can also construct a CPU LoRAModel explicitly;
it validates each actual module rank against `max_rank` instead of trusting the
global config rank. This does not install retained-rank RowExpand, alter the
scheduler or complete Figure 12 integration.

Pattern-loader validation on 2026-11-03: five CPU cases passed in the vLLM
0.26.0 environment, covering ordinary/rsLoRA patterns, actual-rank limits,
unsupported dtype, registration conflicts and native fusion-only mappings.
Pelle L40S job `7545911` passed 10 combined owner/loader tests, including two
native heterogeneous-rank GPU slice/slot cases (PyTorch 2.11.0+cu130, CUDA
13.0.2). The main CPU suite passed 130 tests; the vLLM-dependent module was
skipped in that environment. Ruff checks and wheel/sdist builds passed; fresh
wheel and sdist installations each passed 53 dependency-free cases with eight
optional-dependency modules skipped. Import guards cover both integration modules.

After accepting vLLM's Qwen/Llama fusion-only mappings, job `7545921` tested
snapshot `f52472a` with the two actual base models, separately on one L40S.
All 85 freshly compressed adapters completed one eight-token request each,
plus a reload of the first adapter in each family: 87 requests total. Each
engine had one CPU/GPU LoRA slot, forcing real cache eviction/reload, and
16,384 KV tokens. Named worker RPCs checked all native active-slot A/B buffers
exactly against the correctly scaled packed weights, including zero padding
and inactive embedding/logit buffers: 25,908 Qwen and 16,272 Llama comparisons.
Observed retained ranks were 1..64 and 1..20 respectively. Slurm elapsed time
was 1:36. These were eager native-kernel runs with the new loader; they establish
loading/slot integrity, not compact execution, throughput, simultaneous memory
fit, full-model logprob parity or Figure 12 completion. The earlier strict
logprob diagnostic remains failed and is not superseded by these checks.

## Retained-rank bridge

Set `LORAFORGE_VLLM_ROWS` to a JSON config path containing `adapters` (integer
IDs encoded as JSON keys mapped to immutable local paths),
`decode_shrink_max_tokens` (explicit packed-projection thresholds), and
`max_adapter_bytes` (native A/B plus compact device storage ceiling). Enable the
existing plugin and leave the padded backend disabled. Installation enables the
pattern-aware loader, freezes fleet content hashes, creates per-slice compact B,
and connects native activation/deactivation to fixed-address rank/offset tables.
Native dummy profiling adapters use disabled compact metadata. Different adapter
content under a frozen identity is rejected. TP/sharding, non-BF16 and auxiliary
LoRA streams are unsupported. Native rank capacity above 256 is rejected.

Framework execution uses `CompactBStore.ordered_view()`: native pool ordering
also orders compact bindings, device metadata and graph replay. The model manager
keeps owners alive. Standalone callers should normally use read leases instead.
The custom op keeps route/rank decisions on the GPU; native CPU specialization
flags only set launch dimensions. A single bounded launch per projection calls
the native shrink implementation with device rank buckets; custom
shrink follows the explicit decode policy. RowExpand handles decode ranks <=64
and prefill ranks <=16. Remaining expansions use native kernels.

`loraforge.integrations.vllm_cadence.FourDecodeScheduler` is an async scheduler
class supplied through vLLM's `scheduler_cls`. It holds admissions and partial
prefills for four nonempty decode steps after prefill, while runnable decode
work exists. Release steps use native mixed batching. Optional
`LORAFORGE_CADENCE_AUDIT` writes counters to a caller-selected file. The original
frozen scheduler source was unavailable; this is a protocol reconstruction.
L40S job `7546161` passed all six mixed-rank bridge tests on revision `da6b674`,
including ranks 1/7/20/64/128, native fallbacks and graph replay after rebinding.
Job `7546155` passed four separate real-model runs on `8557560`: Qwen and Llama,
each with original and freshly compressed adapters. Each run checked native and
compact buffers, graph execution, slot reload and zero cadence violations.
These checks do not override the earlier strict logprob diagnostic failure or
establish complete serving numerical parity. The two-engine HTTP smoke and
140-point sweep are separate acceptance gates; throughput results are pending.

Revision `222424a` keeps the bounded shrink token count dynamic, avoiding a new
Triton compilation for every prefill length. All six L40S bridge tests passed
again in job `7546233`. A colocated HTTP trial completed the requests for three
arms but failed its post-measurement GPU factor-check allocation. The external
probe now compares factors on CPU, and four-arm HTTP acceptance is being rerun;
that failed attempt is not accepted benchmark data.

### L40S Figure 12 serving reproduction — 2026-11-05

The rerun HTTP acceptance passed: job `7546235` at `222424a` (seed 101,
16 req/s) completed all 85 requests in each of the warmup, conditioning and
measurement phases for all four arms, with zero request failures. The first formal sweep (array `7546236`) then passed only 70 of
140 points: the original-adapter optimized arm ran out of GPU memory during the
conditioning phase at every point, so it produced no complete comparison and
is not reported. The second sweep switched every arm to shared active-LoRA-count
graph cases and PyTorch expandable allocator segments, leaving decode graphs,
native slot counts, KV, the 4096-token prefill limit and requests unchanged.
It passed a full-load capacity preflight (`7553685`) and a pilot (`7554539`);
formal array `7554540` then passed all 140 points and job `7554541` plotted them.

Scope and settings:

- Library snapshot `222424a`; later commits on this branch change documentation
  only. One NVIDIA L40S with both engines co-resident, 8/8 GiB Qwen/Llama adapter
  ceilings covering the native pool plus fleet-wide compact B. Python 3.12.3,
  PyTorch 2.11.0+cu130, Triton 3.6.0, vLLM 0.26.0, Transformers 5.22.1,
  CUDA 13.0.2, driver 615.71.09 (with a job-local NVML library override for that
  exact kernel version).
- Four arms (original native, original optimized, compressed fleet optimized,
  LoRA-disabled base with matched output lengths), seeds 101-105, offered loads
  4/8/16/32/48/64/128 req/s, 1700 requests per point. BF16, TP 1, 16,384 context
  and KV tokens, `max_num_seqs=64`, Triton attention, async scheduler,
  `FULL_DECODE_ONLY` graphs, no prefix caching, four-decode-step cadence.
- Gates: all requests complete, prompt-token and arrival hashes match,
  exact-length base outputs, zero cadence violations. There is no greedy-text or
  logprob gate; the earlier strict logprob diagnostic failure still stands.

Selected means over five seeds (request throughput in req/s; P99 TPOT in ms):

| Arm | 4 req/s | 32 req/s | 128 req/s | P99 TPOT at 128 |
| --- | --- | --- | --- | --- |
| Original, native vLLM | 3.77 | 8.54 | 8.98 | 318 ± 38 |
| Original, optimized | 3.51 | 7.38 | 8.45 | 205 ± 37 |
| Compressed fleet, optimized | 3.77 | 8.23 | 8.81 | 383 ± 23 |
| Base only | 3.89 | 13.31 | 14.59 | 162 ± 16 |

On this hardware the compressed retained-rank fleet stays within about 6% of
native request throughput at every offered load but does not exceed it, and its
P99 TPOT is higher than native from 16 req/s upward (383 versus 318 ms at
128 req/s). The optimized original-adapter arm has the lowest
adapter P99 TPOT but the highest median TTFT at low and mid load (10.9 s at
4 req/s and 52.7 s at 32 req/s, versus 0.7 s and 15.9 s for native). These
results do not reproduce a serving speedup and are not comparable to the
paper's MI250X GCD, 14/10 GiB ceilings, ROCm stack and frozen vLLM driver;
the scheduler and dispatch thresholds are reconstructions. Per-point metrics,
the plotted figure, protocol record and logs are kept with the run outside this
repository. Their SHA256 values are
`2e38abbcec47ce8264ea545aea69eb76d66e7f27a97be2fecad561f6c0349fca` for
`summary.json` and
`6d5b7a98412c7ddffcf02150924738ca809a7e9c0ae9eb01150f6539559d8563` for
`per-point-metrics.csv`.
