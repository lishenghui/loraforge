# Migration from probe

Move capabilities in small, reviewable PRs from a pinned source revision. Keep
research runs and paper reproduction in probe. Once a module is maintained here,
future fixes originate here and probe consumes a pinned LoRAForge revision.
Avoid maintaining two independently edited copies.

| Step | Deliverable | Acceptance |
| --- | --- | --- |
| 1 | Package foundation, contribution guide, provenance, CPU CI | Wheel and source archive install; import works without GPU dependencies |
| 2 | FlashTSQR and tensor compression API | Independent handles; reconstruction/truncation correctness; interleaved calls, device and stream checks on target GPUs |
| 3 | PEFT I/O, compact export, manifest | Save/reload preserves scaling and results; actual stored sizes are recorded |
| 4 | Budget allocation | Separate spectral and quality objectives; deterministic plans stay within budget |
| 5 | Serving operators, runtime, SGLang integration | Route changes, slot reuse, graph replay, and end-to-end numerical validation |
| 6 | vLLM integration and broader hardware support | Independently tested framework/hardware combinations |

Step 3's linear LoRA/rsLoRA file workflow is described in [peft.md](peft.md).
It exports positive ranks, preserves per-module scaling, and records a versioned
manifest; broader PEFT variants remain outside the initial supported surface.

## First code extraction

Start with `FlashTSQR/flashtsqr.py` and the kernels it actually invokes, rather
than copying the FlashTSQR experiment tree. Replace the global factorization
state with owned handles, preserve input-device semantics, and return execution
metadata with results. Keep the mathematical method and performance changes
separately reviewable. The initial extraction provides owned handles,
current-stream execution, tensor refactoring and compact truncation; see
[the API contracts](flashtsqr.md) and [the import ledger](provenance.md).

## Import procedure

For every extraction:

1. Pin the source repository, commit, paths, authorship and applicable licenses.
2. Record the target paths and intentional behavior changes in `provenance.md`.
3. Include the original-to-new comparison or reference in the PR; preserve
   attribution in source files and add required notices.
4. Validate the capability in isolation before attaching a framework or CLI.
5. Document the supported environment and update probe to consume the library
   only after the migrated implementation is verified.

Date-named experiment directories, private datasets, model weights, absolute
cluster paths, job launchers, paper submodules, and generated result trees stay
in their research repositories. Benchmarks use portable inputs and publish
hardware, versions, warmup, timing scope, tolerances, and limitations.

## Local audit and progress — 2026-11-03

Stages 1–3 have implementations and recorded validation. Stage 4 now includes
`loraforge.compression.allocation.allocate_spectral_budget(spectra, budget)`:
a CPU-only, deterministic equal-cost direction planner maximizing retained
spectral energy. For example, `{"a": [6, 2], "b": [5, 1]}` with budget 2 yields
`{"a": 1, "b": 1}`. The planner supports a minimum rank constraint. The PEFT workflow now accepts
`budget=` and reserves one direction per module, measures spectra through
FlashTSQR, and records the chosen ranks in the export manifest.

Stage 4 also provides `allocate_quality_budget` with explicit candidate ranks,
integer costs and calibration losses. It minimizes additive loss using exact
sparse multiple-choice knapsack, with deterministic ties and infeasible-budget
checks. See [allocation contracts](allocation.md). Automatic calibration,
minimax objectives and large-frontier approximations remain outside this API.
Stages 5–6 remain pending:
serving kernels, compact runtime/loading and slot lifecycle, SGLang, vLLM,
graph replay and framework/hardware validation. Experimental cuSOLVER batched
EVD is also intentionally absent. Research results, launchers and paper assets
are excluded from migration rather than counted as missing library features.

Validation after file-workflow integration: 49 CPU tests passed in the existing
PEFT environment, including real PEFT reload regressions and infeasible-budget
rejection. Ruff lint/format checks passed. Wheel and sdist built, and the wheel
was installed in a separate environment with a successful public planner check.
LUMI GPU job `23423930` completed successfully: all 6 tests passed, including
ordinary-LoRA/rsLoRA budget roundtrips and four existing file-compression
regressions. Hardware: one MI250X GCD (`gfx90a`), Python 3.12.11,
PyTorch 2.7.1+rocm6.2.4. Command: `python -m pytest
tests/test_peft_adapters.py -m gpu -v`. Slurm elapsed time was 2:01; pytest
time was 67.54 seconds. NVIDIA CUDA validation remains pending.

The local probe revision is `b217b17fac6cd6105cd3f04865962fb51d8a8ba3`;
LUMI reports `419256022d76c68d482b14323b350678feee0969`. These are distinct
snapshots and no remote code was imported. GitHub SSH authentication failed, but HTTPS read access succeeded:
LoRAForge HEAD matches the local baseline
`5fa6242dd40116b7218bda130eb2f2150ea42a12`; probe GitHub HEAD remains the original
migration baseline `5fd6ae060d106066b306959f9a34b726a281ef4c`.
The planner's later local source revision is recorded explicitly in provenance.

Quality-planner validation: 59 CPU tests passed after this extension, including
exhaustive enumeration of feasible choices, nonmonotonic losses, zero costs,
infeasible budgets, deterministic ordering and existing adapter regressions.
Wheel/sdist builds and an isolated installed-wheel example passed. No GPU
computation or numerical backend changed in this extension.

## Runtime ownership extraction — 2026-11-03

Stage 5 now has a working synchronous CPU component: `runtime.AdapterSlots`
loads validated PEFT factors into compact owned storage, enforces an optional
resident tensor-byte limit, and uses pool/generation handles to reject stale
references after slot reuse. Failed loads preserve the old occupant. Resolve
returns independent copies and eviction releases residency. See [runtime](runtime.md).
GPU layouts/transfers, async lifetime, serving operators, SGLang/vLLM integration
and graph replay remain pending; this component makes no GPU execution claim.

Validation: 75 CPU tests passed, including 16 slot tests covering compact PEFT
export loading, LoRA/rsLoRA scaling, stale/foreign handles, reload integrity
failures, byte-limit failures, detached ownership, invalid indices and concurrent
independent slots. Ruff checks, wheel/sdist builds, and a separate installed-wheel
runtime import without PyTorch passed. This step uses no GPU allocation.

## Compact GPU residency and leases — 2026-11-03

`runtime.GPUAdapterSlots` adds pinned staging, nonblocking compact H2D loading,
ready-event waits across streams and read leases that block active-slot reuse.
Consumer stream recording protects queued operations after eviction. Replacement
publishes new allocations and generations rather than overwriting old buffers.
See [runtime contracts](runtime.md) for residency accounting and caller duties.

Local validation: 78 CPU tests passed; lint/format checks, wheel and source
archive builds, wheel-from-source rebuild and an isolated installed-wheel import
without PyTorch passed. LUMI single-GCD job `23424086` completed successfully:
7 GPU cases passed across FP32/FP16/BF16 and LoRA/rsLoRA on MI250X (`gfx90a`),
Python 3.12.11, PyTorch 2.7.1+rocm6.2.4. Pytest took 16.35 seconds; Slurm
elapsed time was 57 seconds. Command: `python -m pytest tests/test_runtime_gpu.py
-m gpu -v`. Checks cover cross-stream values, lease protection, slot replacement,
eviction/lifetime, byte-limit rejection and exception release.
Fixed-address pools, graph replay, serving kernels, SGLang/vLLM and NVIDIA CUDA
validation remain pending.

## NVIDIA CUDA validation — 2026-11-03

Fixed the wide FlashTSQR kernels to check the actual per-block device shared
memory limit and explicitly opt in to larger CUDA dynamic scratch. Full-path
opt-in errors are now checked as well. The new regression reproduced an H100
invalid-argument launch before the fix and passes afterward; excessive scratch
is rejected without invalidating the factorization handle.

Pelle Slurm job `7542015` on one H100 NVL completed with 123 passed, 1 skipped
(two visible GPUs required), followed by the tensor compression example.
This validates the rank-160 full/WY path, compact tensor/file compression and
GPU residency on this NVIDIA environment. See [the NVIDIA guide](nvidia.md)
for versions, commands, precision settings and remaining validation limits.
Lint/format, CPU tests and isolated wheel/source-archive checks passed.
Serving integration, graph replay and other hardware combinations remain pending.

Pelle job `7542157` subsequently validated two L40S GPUs: 126 tests passed and
one rank-160 full/WY case skipped because L40S shared memory does not fit its
policy. Full/wide two-device QR guards, second-GPU LoRA reconstruction and
per-device GPU residency tests all executed and passed; the compression example
also succeeded. See [the NVIDIA guide](nvidia.md) for commands and scope.
Dual-H100 and distributed execution remain unverified.

## vLLM linear decode migration — 2026-11-03

The independent `migrate/vllm-decode` branch adds an opt-in vLLM 0.26.0 backend
from the pinned probe GEMV reference. Padded-slot shrink/expand kernels and a
mutating opaque custom op implement the small-decode path; native prefill and
unspecialized execution are retained. Version/conflict checks and a lazy general
plugin entrypoint replace import-time patching. SGLang work is not included.

Validation: 27 GPU tests passed on an allocated H100 with PyTorch 2.11.0+cu130
and Triton 3.6.0, including actual vLLM dispatch, slot/route updates during graph
replay and full-graph torch.compile. CPU suites passed 86 tests. Native plugin
discovery, lint/format, builds and isolated wheel/source-archive checks passed.
See [the vLLM contract](vllm.md) for numeric tolerances and provenance. Full-model
serving acceptance, native loader eviction, other GPUs and throughput remain
separate validation tasks; no performance or token/logprob parity claim is made.

## Figure 12 retained-rank operator extraction — 2026-11-03

Branch `migrate/row-expand`, based on the vLLM decode extraction, adds standalone
BF16 `row_shrink` and `row_expand` tensor operators from probe's CUDA/HIP
`fast_decode.cu`. Source identity and intentional wrapper/launch changes are
recorded in provenance. The library contains no copied experiment tree.

CPU and packaging checks pass. Following the user's switch to L40S, job
`7545737` passed all 13 row tests in each of the CUDA 12.6 and CUDA 13.0
environments, plus 27 existing padded-vLLM tests in the latter. H100 job
`7545414` was canceled while pending. See [row operators](row-operators.md) for
contracts, commands, references and hardware validation scope. Compact B
ownership, vLLM rank-aware loading/eviction, framework custom-op registration,
four-decode-step scheduling and the full Figure 12 benchmark remain pending.
The existing padded vLLM integration is unchanged.

Figure 12 asset preparation also exposed a planning gap: equal-cost direction
budgets do not implement the paper's heterogeneous A+B parameter budget.
`allocate_parameter_budget` now provides the cost-aware prefix heuristic with
per-module minimum ranks. It runs entirely on CPU; see [allocation](allocation.md)
and the source ledger. This does not by itself provide a fleet export command
or complete the serving integration. Original full-rank factors are required
to regenerate the paper's rank-floored exports.

Validation for this CPU planner: 108 tests passed; 89 GPU cases skipped on the
login node. Ruff and wheel/sdist builds passed. Independent wheel and rebuilt
sdist installations each passed 53 dependency-free tests (6 optional-dependency
modules skipped). Applying the planner to all 7,840 archived Llama35 module
spectra with the historical rank-one floor reproduced every archived rank and
the exact 398,457,856-parameter cost. Applying the paper's half-uniform floor to
those same spectra selected 398,454,784 parameters within the 398,458,880 budget.
These are CPU allocation checks using historical spectra, not new compression
or serving results. No PR has been created for this reproduction work.

The 85 frozen original adapters were subsequently downloaded into a separate
run directory and checked against their config/weight hashes. Real file loading
found five Qwen configurations with inactive newer PEFT fields or null
`fan_in_fan_out`. The validator now accepts only these inactive encodings;
active variants and true transposed layouts remain rejected. All 85 originals
then passed CPU loading. The complete suite passed 130 tests, with 89 GPU skips;
the two real-PEFT compatibility roundtrips emitted expected older-PEFT warnings
about ignored inactive newer fields. GPU numerical behavior was not changed.

## Compact B ownership and per-module vLLM loading — 2026-11-03

`runtime.CompactBStore` now provides immutable fleet B buckets, fixed-address
slot metadata, explicit byte accounting and stream-ordered read leases. Its
standalone graph/stream tests passed on L40S. The separate opt-in vLLM loader
preserves per-module rank/alpha patterns while leaving native packing and LRU
management in place. All 85 newly compressed Figure 12 adapters passed actual
native-slot loading/eviction/reload checks with the Qwen/Llama base models on
L40S, separately. See the runtime and vLLM guides for exact validation scope.

The reproduction target is now one L40S and 8/8 GiB adapter ceilings, explicitly
accepted by the user. A two-engine eager capacity probe with fixed KV and
reserved compact-shadow bytes passed. Full retained-rank vLLM dispatch, binding
the new owner to native activation and graph replay, the cadence scheduler and
140-point HTTP measurements remain pending. No figure or PR has been produced.

## Retained-rank serving bridge — 2026-11-03

Native activation now binds immutable compact B and rank metadata through the
optional `vllm_rows` bridge. Native bounded shrink, explicit custom decode
dispatch, RowExpand/native expand fallback and the four-decode-step scheduler
are implemented. The frozen paper driver remains unavailable; the scheduler
and external HTTP runner reconstruct the published protocol, with this
limitation recorded in provenance.

L40S job `7546161` passed six mixed-rank numerical/graph tests at `da6b674`.
Job `7546155` passed four separate Qwen/Llama original/compressed model checks
at `8557560`. CPU checks passed 130 tests; wheel and rebuilt source-archive
installations each passed 53 dependency-free tests. See the vLLM guide for
validation scope. These results do not yet constitute the Figure 12 sweep.
