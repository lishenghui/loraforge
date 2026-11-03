# Source provenance

## Foundation

Created on 2026-10-31 as new packaging, documentation, and CPU checks under
Apache-2.0. This commit imports no numerical kernels, research results,
third-party framework code, or paper content.

The migration reference is
[`lishenghui/probe` at `5fd6ae060d106066b306959f9a34b726a281ef4c`](https://github.com/lishenghui/probe/tree/5fd6ae060d106066b306959f9a34b726a281ef4c).
This is a baseline for inspection, not an assertion that its entire tree is
licensed for redistribution or has been migrated. Local uncommitted probe work
is outside this baseline and must be recorded explicitly if later selected.

## Code import ledger

### Inactive PEFT fields found during Figure 12 asset loading

New validation code in `adapters/_config.py` accepts only inactive values of
specific fields found in the hash-matched Qwen50 originals. No upstream
implementation or checkpoint is copied into the library. The evidence is the
original `adapter_config.json` from these public, immutable revisions:

| Repository | Revision | Config SHA256 |
| --- | --- | --- |
| `illate/qwen3-4b-banking77-lora` | `89419dc0aeb0fdc59cb79d6cca47143caa182a32` | `3443c8f427c372bd798f408428969ad494af634a119a5f38613b956145b05ba8` |
| `sriram1983007/SRA-RiskGate-4B-LoRA` | `9a42997f528bcab1b6adf17a84314b29790283d5` | `3c926f52a7d21e350cfad81e3209f24dac54a749e8ac995155e48f3ed27fc6f9` |
| `fnl-es/qwen3-4b-muc4-lora-r16` | `2d3ac04008a333d6d3c1db0ce17990efb00d558e` | `8560abadeddca26d380c1d6fcb5766949b23d7130aec6955b24b9e87d60cf83e` |
| `skundu42/qwen3-4b-bitext-support-intent-lora` | `183365c450e8f831b31570d3fe27f41dd7be648f` | `f2323b1db2cad994f9f54c7a0e27df3bfac3297cf7e88dd1d7b191ffe900bb1e` |
| `Laplaces-Red-Devils/vihallu-qwen3-4b-lora` | `7542ca3f3ab10799c27d12d298976eb8c615c1df` | `ef6f2d89811dd24e2ce8d47e33786ab60d3a851112d43c8334438de159db3d29` |

The fourth config has `fan_in_fan_out: null`, not a true transposed layout.
Synthetic real-PEFT roundtrips independently check unchanged model outputs and
source/config preservation. Active or malformed values remain rejected. This
is CPU file compatibility, not GPU or model-serving validation.

### Cost-aware spectral allocation for Figure 12

The selection loop in `compression/parameter_allocation.py` adapts Shenghui Li's
`tools/llm_fleet/experiments/qwen50_serving_20261026/allocate.py` from probe commit
`5fd6ae060d106066b306959f9a34b726a281ef4c` under Apache-2.0. Source SHA256:
`420a8a8e811ab1ba184e8d54b16ee0b7789c49bd30b9aa9b6d4e46c5714b8682`.
Only the parameter-cost selection algorithm is extracted. No experiment tree,
model factors, results, I/O paths or PyTorch dependency is copied.

The source initializes every rank to one; the library accepts explicit
per-module floors to implement the paper's `max(1, ceil(uniform_rank / 2))`
configuration. Validation rejects malformed costs, spectra, floors and
infeasible budgets. Names give deterministic ties. The original single sorted
scan, prefix requirement, positive-energy selection and budget inequality are
preserved. Unlike the equal-cost planner, this is a greedy heuristic and may
leave budget unused. The public API, validation and tests are new code.

The floor policy is specified in Section 3's allocation description in
`lishenghui/probe_paper` commit `c07bfa13858b411480743557567cd4da790c2347`,
`main.tex` (the `sec:allocation` section). The public Llama35 archive at revision
`d3088475550732ff2b89f04fb331ef0bb78661d6` contains older compressed factors
below this floor and is not established as Figure 12's compressed asset set.

### FlashTSQR tensor extraction

Source: `lishenghui/probe` commit
`5fd6ae060d106066b306959f9a34b726a281ef4c`, authored by Shenghui Li
(including the `lishenghui` Git identity), as recorded in source history.
The project-owned implementation is migrated under this repository's Apache-2.0
license, with author and source notices in the adapted files. No external
framework implementation or vendor source is copied.

| Source path under probe | Destination |
| --- | --- |
| `FlashTSQR/flashtsqr.py` | `src/loraforge/ops/flashtsqr.py`, `ops/_extension.py`, `compression/spectral.py` |
| `FlashTSQR/kernels/tsqr_full.cu` | `src/loraforge/ops/csrc/tsqr_full.cu` |
| `FlashTSQR/kernels/tsqr_wide.cu` | `src/loraforge/ops/csrc/tsqr_wide.cu` |
| `FlashTSQR/kernels/jacobi_eigh.cu` | `src/loraforge/ops/csrc/jacobi_eigh.cu` |

Original file hashes are in [flashtsqr-source-hashes.json](flashtsqr-source-hashes.json).
New bindings, result types, tests, and example code were written for this extraction.
Intentional changes:

- Replace static `g_h` with per-call reflector tensors owned by a Python handle.
  Build WY factors eagerly to avoid mutable state during concurrent application.
- Guard the input GPU and launch on its current PyTorch stream; record completion
  and consumer-stream lifetimes. Preserve input-device semantics.
- Return execution metadata instead of global `last_path` / `last_eigh` values.
- Disable ambient autocast, validate shapes/dtypes, and document inference-only
  behavior. Explicitly reject graph capture.
- Return physically compact cloned factors by default; legacy padding is opt-in.
  Support 2D and batched 3D factors through one interface.
- Zero numerical null eigenvalues at a documented FP64 relative threshold and
  check Jacobi eigen-residuals instead of silently accepting nonconvergence.
- Package one copy of native sources for lazy compilation; remove cluster-specific
  compiler mutations. Keep the existing Householder method and backend selection.

The opt-in experimental cuSOLVER batched EVD wrapper is not migrated. CUDA uses
the original default `torch.linalg.eigh` core. No production generic QR path or
unreported fallback is introduced. Source repositories and paper content are unchanged.
Validation scope and commands are in [flashtsqr.md](flashtsqr.md).

### PEFT file workflow

The PEFT file layer (`src/loraforge/adapters/`), its example and reload tests
were written for this repository on 2026-11-01. They implement the documented
PEFT 0.18.0 file/scaling contract without copying PEFT implementation code or
importing experiment scripts. References and the supported surface are recorded
in [peft.md](peft.md). Actual compression reuses the maintained FlashTSQR tensor
API at baseline `15734fdd7e983b2e2a97bda1861115fb600f9423`; no native kernels
or numerical algorithms change in this file-workflow step.

The rsLoRA extension at baseline `3082b452dd59d9749ac659ee4b76dcd8b6c47b42`
adds PEFT's `alpha/sqrt(r)` convention to the file layer, preserves the flag on
export, and records the scaling type in each manifest module. It is new project
code based on the same referenced PEFT contract; no kernels or upstream source
files are copied or changed.

### Future entries

Each import must add:

- Source repository URL, immutable commit, and source paths.
- Destination paths and retained authorship/copyright notices.
- Applicable license and any required third-party notices.
- Intentional API, algorithm, layout, and numerical changes.
- Verification commands, hardware/software environment, and results.

A new package license does not replace the terms of imported source files.

### Spectral budget planner (2026-11-03)

New dependency-free implementation in `compression/allocation.py`, following
Shenghui Li's global singular-value ordering in probe commit
`b217b17fac6cd6105cd3f04865962fb51d8a8ba3`,
`vla_fleet/compress_oft_gpu.py` lines 50–59. No source code is copied.
The source file was inspected locally; its uncommitted experiments are not imported.
The API accepts an integer direction budget and sorted spectra, validates inputs,
and resolves ties by module name and index. It does not perform compression.
CPU tests exhaustively compare all budgets in a small instance with every feasible
prefix-rank allocation. No GPU algorithm or hardware support changes.

The budget-to-PEFT extension adds a minimum retained rank (default zero in the
standalone planner, one in the file workflow), an explicit `budget` keyword,
and a two-pass FlashTSQR spectrum/compression workflow. This is new library
orchestration; no additional source files or numerical kernels are imported.
The objective deliberately uses unscaled spectra as in the recorded research
source. The export manifest records this convention and the selected ranks.

### Quality-curve budget planning (2026-11-03)

New implementation: `compression/quality.py`, with CPU exhaustive-search tests.
Conceptual reference: Shenghui Li's `tools/llm_fleet/allocate_qwen_tasks.py`,
function `dp`, at local probe commit
`b217b17fac6cd6105cd3f04865962fb51d8a8ba3`. No source code is copied.
The library uses exact integer costs and sparse dominated-state pruning rather
than the experiment's rounded-up cost grid. Calibration, isotonic fitting,
minimax objectives, experiment results and framework dependencies are not
imported. Losses and costs are explicit caller data; tie-breaking is documented.

### Compact CPU slot ownership (2026-11-03)

`runtime/slots.py` and its tests are new project code. No research loader or
framework implementation is copied. Design inspection included local probe
`tools/llm_fleet/sglang_plugin/probe_sglang_gemv/fast.py` and the untracked
`tools/llm_fleet/test_paging_loader.py`; these remain research evidence, not
imported source. The inspected checkout HEAD is
`b217b17fac6cd6105cd3f04865962fb51d8a8ba3`, but `fast.py` has local edits and the
test file is untracked, so that commit does not identify their working content.

The new component deliberately implements synchronous CPU snapshots and explicit
pool/generation ownership. It reuses LoRAForge's maintained PEFT validator and
preserves scaling. It does not claim equivalence to the research GPU loader,
persistent shadows, fused projections or graph replay. No numerical kernel changes.

### GPU residency and scoped leases (2026-11-03)

`runtime/gpu.py` and `tests/test_runtime_gpu.py` are new library code, building
on the CPU slot contract from commit `4f15389`. No research or third-party code
is copied and no numerical kernel changes. The implementation uses pinned host
staging, per-load completion events, explicit read leases and PyTorch stream
recording. Reload publishes freshly allocated compact factors rather than
mutating old addresses. GPU graph replay and SGLang/vLLM registration remain
outside the supported scope. Validation results are recorded in runtime docs.

### vLLM linear decode extraction

Source: Shenghui Li's `lishenghui/probe` commit
`5fd6ae060d106066b306959f9a34b726a281ef4c`, files
`tools/llm_fleet/gemv_lora.py` and `tools/llm_fleet/vllm_gemv_patch.py`.
Original content hashes are recorded in [vllm-source-hashes.json](vllm-source-hashes.json).
The project-owned implementation is migrated under Apache-2.0 with source and
authorship notices. No upstream vLLM code, experiment artifacts or launchers
are copied. The inspected vLLM tag is 0.26.0, upstream commit
`568afb3a13806beb53bb2e6bd518269357b237c0`.

Destinations: `ops/_vllm_gemv_kernels.py` retains the shrink/expand mathematical
kernels; `ops/vllm_gemv.py` provides lazy validated launchers; `integrations/vllm.py`
adapts the reference linear-method replacement. Native slot layouts, FP32
intermediates, split-K atomic accumulation and the tokens/active-count heuristic
were retained in the initial extraction. Wrappers add device guarding, input validation and lazy imports.
Registration is explicit, version-gated, repeatable and conflict-aware. An
opaque `torch.library.custom_op` declares the output mutation and fake behavior.
Prefill and unspecialized execution retain the original framework method.

This code intentionally lives separately from SGLang's packed-slice operators;
the two layouts and intermediate rounding contracts differ. No code on the
concurrently developed SGLang branch is modified. See [vllm.md](vllm.md) for
activation, validation scope and numerical limitations.

The subsequent full-model rounding fix deliberately changes the source GEMV's
precision behavior. Inspection of vLLM 0.26.0's
`vllm/lora/ops/triton_ops/kernel_utils.py` (`mm_k`, `do_expand_kernel`) establishes
two native rounding points: cast the shrink input to B's dtype, then cast the
accumulated delta to B's dtype before base addition. The maintained GEMV now
uses those same boundaries; no vLLM kernel implementation was copied. Four new
exact cancellation tests cover both boundaries in FP16 and BF16. This addresses
the rounding mismatch exposed by the smoke documented in [vllm.md](vllm.md),
while retaining FP32 accumulation and the original split-K reduction policy.
It does not establish full-model logprob repeatability or bitwise equivalence.

### Retained-rank row operators

Source: Shenghui Li's `lishenghui/probe` commit
`5fd6ae060d106066b306959f9a34b726a281ef4c`,
`tools/llm_fleet/sglang_plugin/probe_sglang_gemv/fast_decode.cu`.
The original SHA256 is in [row-source-hashes.json](row-source-hashes.json).
The project-owned kernels are extracted under Apache-2.0 with source/authorship
notices into `ops/csrc/lora_rows.cu`; `ops/lora_rows.py` and
`ops/_row_extension.py` are new framework-independent validation/build wrappers.
No SGLang/vLLM implementation, tuning table or experiment tree is imported.

The selected source already includes the CUDA/HIP warp-width split, current-stream
launches, base-route guards and launch error checks. It differs from the frozen
2026-10-28 MI250X experiment snapshot; it is not represented as byte-identical
Figure 12 code. The extraction preserves the packed effective-rank layout,
vector B loads, shared Z staging, BF16 rounding and segmented persistent work
schedule. Kernels are formatted/renamed; host wrappers add same-device checks.
The Python interface additionally checks structures, alignment, inference-only
use and output aliasing. Device metadata values remain a documented caller
contract, without per-call host synchronization. The launch default uses twice
the detected SM/CU count rather than the source's AMD-specific 880-block default.
No environment-variable compiler mutations, global workspaces, pointer registries
or framework hooks are retained. Hardware validation and limits are documented in
[row-operators.md](row-operators.md).

### Compact B ownership and vLLM pattern-aware loading

`runtime/compact_b.py` is a new implementation of immutable fleet-wide B
storage, power-of-two rank buckets and fixed-address slot indirection. The
design was informed by `tools/llm_fleet/sglang_plugin/probe_sglang_gemv/
compact_store.py` at probe commit `5fd6ae060d106066b306959f9a34b726a281ef4c`.
No source from that file is copied. Unlike its per-native-slot, max-rank-sized
shadow and global pointer dictionaries, the maintained owner stores each fleet
entry once, uses buckets starting at rank one, accounts for alignment and
metadata, and exposes explicit stream-ordered read leases. It does not install
SGLang hooks or select a serving dispatch policy.

`integrations/vllm_loader.py` is a new optional bridge to vLLM 0.26.0's
`LoRAModel` and `LoRALayerWeights` interfaces. Inspection of its `PEFTHelper`,
worker/model managers and packed linear layers established that the native
config helper discards rank/alpha patterns while the linear buffers can copy
different per-slice tensor ranks. No vLLM loader or kernel implementation is
copied. The bridge uses the maintained PEFT validator and preserves per-module
rank and scaling before native packing; native caching and LRU stay in place.
The supported surface is intentionally dense linear, unmapped TP=1 adapters.

### Retained-rank vLLM bridge and cadence scheduler

`integrations/vllm_rows.py`, `_vllm_row_ops.py` and `vllm_cadence.py` are new
integration code. They call the maintained RowExpand/shrink and the installed
vLLM 0.26.0 native kernels; no vLLM implementation is copied. The compact
fleet/slot layout follows the previously recorded probe `fast.py` design,
using separate vLLM projection slices. Native shrink is rank-bucket bounded;
large-rank expansion remains native. The scheduler uses vLLM's native prefill
throttle and preserves its queues while holding new admissions.

The public probe dispatch table at
`tools/llm_fleet/experiments/mixed85_colocated_20261028/mixed85-lowrates-20261028-v1/dispatch-table.json`
is source evidence for externally supplied decode shrink thresholds. Experiment
files are not imported into the library. The paper's frozen vLLM runner/client/
scheduler files are not present in that repository's public main branch. This
bridge reconstructs their documented contracts; source-byte identity and the
frozen vLLM-specific policy cannot be established from available evidence.

The bridge's bounded shrink launch now delegates directly to vLLM 0.26.0's
`do_shrink_kernel`, using original native strides and a device rank-bucket bound.
The new launch grid is authored here; the native matmul, rounding and split-K
reduction remain imported from vLLM. This avoids launching one separate native
shrink for every possible rank bucket and reduces CUDA graph node memory.
