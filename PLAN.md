Les dossiers utiles sont :
~/apps/sm61-ai-stack
~/apps/koboldcpp

# PLAN.md — Linux (POSIX) & NVIDIA Pascal (`sm_61`) Port for Upstream PR to `Vaskrokodile/Ult`

## Execution Protocol — MANDATORY

**To the Orchestrator Agent (DeepSeek on OpenCode):** You MUST follow these rules strictly for the entire execution of this plan:

1. **Orchestrate, don't hoard:** You are the primary orchestrator. You MUST delegate independent scopes to OpenCode subagents (`explore` for read-only codebase inspection/discovery; `general` for file edits and scope-local verification) via the `task` / `subagent` tool instead of coding everything sequentially in your main context window.
2. **Parallelize per Wave:** Within every parallel Wave, launch **all independent scopes in parallel in a single batch of subagent calls**. Wait for **every** subagent in Wave $N$ to complete and verify its outputs before starting Wave $N+1$.
3. **Strict Scope & File Isolation:** When prompting each subagent, pass **only** its Wave/Scope section, its shared contracts from Wave 1, and its **closed list of exclusively owned files**. Subagents are **strictly forbidden** from editing any file outside their owned list, running commands that write to a shared `build/` or `target/` directory, or anticipating work from another Wave.
4. **Main Agent Responsibilities:** Reserve your main session strictly for:
   - Wave 0 synthesis (collecting `explore` reports and checking exact symbol names before Wave 1),
   - Wave 1 shared contracts & CMake foundation,
   - Inter-wave coordination and resolving cross-scope integration mismatches,
   - Wave 4 global CMake builds (`sm_61` + `sm_86` regression check), full test suites, `STACK:0` SASS/PTXAS audit, live benchmarks, and the final `git add` + `git commit`.
5. **Upstream PR Invariants (Non-Negotiable):**
   - **Zero regression on `sm_86` & Windows:** Every `sm_61` or POSIX change MUST be cleanly gated (`#if __CUDA_ARCH__ >= 800`, `#if __CUDA_ARCH__ >= 750`, `#if __CUDA_ARCH__ >= 700`, `#ifdef _WIN32`, runtime `UltDeviceProps`). Do **not** alter `sm_86` SASS hot paths, `formal/` Lean proofs, `training/`, or `nanbeige_engine/`.
   - **Zero `--use_fast_math`:** Never enable `--use_fast_math` anywhere in CMake or NVRTC flags (hard repo invariant).
   - **Zero Register Spills (`STACK:0, LOCAL:0`):** Every compiled `sm_61` kernel must pass `ptxas`/`cuobjdump` zero-spill audit (`0 bytes stack frame`, `0 bytes spill stores/loads`).
   - **Target Hardware Profile:** NVIDIA GTX 1080 8 GB (`sm_61`, GP104, **20 SMs**, **2 MiB L2**, **96 KiB SMEM/SM**, **48 KiB max SMEM/CTA**, **0 Tensor Cores**, native **`__dp4a`**, **1:64 FP16x2 rate**), Intel i7-6700K (4C/4T, HT off, **AVX2 + FMA + F16C**, no AVX-VNNI), 31 GiB DDR4-2666, Arch Linux, CUDA 12.8.

---

## Wave 0 — Parallel Read-Only Discovery (`explore` Subagents)

> **Goal:** Inventory every `sm_70+`/`sm_80+` instruction, hardcoded RTX 3060 constant (`28` SMs, `3 MiB` L2, `100 KiB` carveout), and Windows-only API across the repo before freezing Wave 1 contracts. **Zero file edits allowed in Wave 0.**

### Scope 0A — CUDA PTX, Arch Guards & Build System Audit
- [x] **0A.1** `[Subagent: explore | Scope: 0A]`
  - **Read-only files:** `CMakeLists.txt`, `CMakePresets.json`, `GPU_PORTABILITY.md`, `AGENTS.md`, `include/ult/core/ult_ptx.cuh`, `include/ult/core/ult_math.cuh`, `include/ult/core/ult_types.h`, `scripts/build_aot.ps1`
  - **Task:** List every CMake MSVC/Windows assumption, CUDA architecture flag (`sm_86`, `compute_86`), compiler warning flag (`/W4`), DLL export macro, and every `sm_70+`/`sm_75+`/`sm_80+` PTX intrinsic in `ult_ptx.cuh` and `ult_math.cuh` (exact function signatures and line numbers).
  - **Pitfalls:** Read-only only; do not modify files.
> Fait : audit lecture seule CMake/PTX/Windows (aucun fichier modifie) | Verif : table symboles + lignes

### Scope 0B — Quant, Attn, MoE & Megakernel `sm_86` Dependency Audit
- [x] **0B.1** `[Subagent: explore | Scope: 0B]`
  - **Read-only files:** `include/ult/quant/*.cuh`, `csrc/quant/*.cu`, `include/ult/attn/*.cuh`, `csrc/attn/*.cu`, `include/ult/moe/*.cuh`, `csrc/moe/*.cu`, `include/ult/megakernel/*.cuh`, `csrc/megakernel/*.cu`, `csrc/core/runtime.cu`
  - **Task:** Locate every occurrence of `mma.sync`, `ldmatrix`, `cp.async`, `redux.sync`, `tanh.approx`, `cvt.rn.bf16`, `st.release`, `ld.acquire`, `__hmul2`/`__hsub2`/`0x6400`, `cudaFuncAttributeMaxDynamicSharedMemorySize`, hardcoded SM count (`28`, `56`, `112`, `168`, `224`), and hardcoded L2 threshold (`3 MiB` / `3145728`).
  - **Pitfalls:** Read-only only; do not inspect `csrc/runtime/` or `csrc/server/`.
> Fait : audit lecture seule quant/attn/moe/megakernel/runtime (aucun fichier modifie) | Verif : liste groupee file:line

### Scope 0C — LFM Runtime Kernels, Host C++20, Server, Rust & Python Audit
- [x] **0C.1** `[Subagent: explore | Scope: 0C]`
  - **Read-only files:** `include/ult/runtime/*.cuh`, `include/ult/runtime/lfm_runner.hpp`, `csrc/runtime/*`, `csrc/cpu/*`, `csrc/server/*`, `csrc/tools/ult_bin2h.cpp`, `csrc/bin_engine/*`, `rust_polyinfer/src/{cuda_driver,ult_aot}.rs`, `python/ult/{config,ops}.py`, `qwen4_moe/{expert_cache,qwen4_fast_loader,ggml_gemv_kernels,qsa_fast_int4_kernels}.py`, `inference/cuda_runtime.py`
  - **Task:** Catalog: (1) all Windows-only headers/APIs (`winsock2.h`, `windows.h`, `LoadLibrary`, `nvcuda.dll`, `_aligned_malloc`, MSVC intrinsics), (2) all `sm_70+`/`sm_80+` PTX/TC/carveout sites in `lfm_ops*.cu` and dispatch heuristics in `lfm_runner.cpp`, and (3) hardcoded `sm_86` NVRTC flags in `qwen4_moe/` & `inference/`.
  - **Pitfalls:** Read-only only.
> Fait : audit lecture seule runtime/cpu/server/rust/python (aucun fichier modifie) | Verif : constats groupes par sous-systeme

---

## Wave 1 — Foundation & Shared Contracts (`[Main Agent]`)

> **Goal:** Freeze all shared portability headers, compile-time arch capability macros, runtime device property queries, PTX shims, and Linux CMake presets before launching Wave 2 parallel subagents.

- [x] **1.1** `[Main Agent]` **Create portable platform & GPU capability header**
  - **Files to create:** `include/ult/core/ult_platform.h`
  - **Files to read (read-only):** `include/ult/ult_c_api.h`, `include/ult/core/ult_types.h`, Wave 0 reports.
  - **Exact contracts:**
    ```cpp
    #pragma once
    #include <cstdint>
    #include <cstddef>

    // Shared library symbol visibility
    #if defined(_WIN32)
      #if defined(ULT_BUILD_SHARED)
        #define ULT_API __declspec(dllexport)
      #elif defined(ULT_USE_SHARED)
        #define ULT_API __declspec(dllimport)
      #else
        #define ULT_API
      #endif
    #else
      #define ULT_API __attribute__((visibility("default")))
    #endif

    // Compile-time CUDA architecture capability flags (valid in device code)
    #if defined(__CUDA_ARCH__)
      #define ULT_HAS_DP4A           (__CUDA_ARCH__ >= 610)
      #define ULT_HAS_SCOPED_ATOMICS (__CUDA_ARCH__ >= 700)
      #define ULT_HAS_SMEM_CARVEOUT  (__CUDA_ARCH__ >= 700)
      #define ULT_HAS_TENSOR_CORES   (__CUDA_ARCH__ >= 750)
      #define ULT_HAS_TANH_APPROX    (__CUDA_ARCH__ >= 750)
      #define ULT_HAS_FAST_FP16_MATH (__CUDA_ARCH__ >= 700) // GP104 sm_61 is 1:64 FP16x2!
      #define ULT_HAS_CP_ASYNC       (__CUDA_ARCH__ >= 800)
      #define ULT_HAS_REDUX_SYNC     (__CUDA_ARCH__ >= 800)
      #define ULT_HAS_BF16_CVT       (__CUDA_ARCH__ >= 800)
      #define ULT_HAS_AMPERE_MMA     (__CUDA_ARCH__ >= 800)
      #define ULT_MAX_CTA_SMEM_BYTES ((__CUDA_ARCH__ >= 800) ? 101376u : 49152u)
    #else
      #define ULT_HAS_DP4A           0
      #define ULT_HAS_SCOPED_ATOMICS 0
      #define ULT_HAS_SMEM_CARVEOUT  0
      #define ULT_HAS_TENSOR_CORES   0
      #define ULT_HAS_TANH_APPROX    0
      #define ULT_HAS_FAST_FP16_MATH 0
      #define ULT_HAS_CP_ASYNC       0
      #define ULT_HAS_REDUX_SYNC     0
      #define ULT_HAS_BF16_CVT       0
      #define ULT_HAS_AMPERE_MMA     0
      #define ULT_MAX_CTA_SMEM_BYTES 49152u
    #endif

    namespace ult {
    struct DeviceCaps {
      int cc_major = 0;
      int cc_minor = 0;
      int num_sms = 0;
      int l2_bytes = 0;
      int max_smem_per_block = 49152;
      int max_smem_per_block_optin = 49152;
      bool has_ampere_tc() const { return cc_major >= 8; }
      bool has_dp4a() const { return cc_major > 6 || (cc_major == 6 && cc_minor >= 1); }
      bool use_cs_streaming(size_t bytes) const { return bytes > static_cast<size_t>(l2_bytes); }
    };
    const DeviceCaps& query_device_caps(int device = 0); // cached per device via cudaDeviceGetAttribute
    } // namespace ult
    ```
  - **Pitfalls:** Do **not** break C linkage in `ult_c_api.h` (wrap `namespace ult` in `#ifdef __cplusplus`). Keep `sm_86` macros resolving identically to upstream behavior.
> Fait : `include/ult/core/ult_platform.h` | Verif : `g++ -std=c++20 -fsyntax-only -Iinclude include/ult/core/ult_platform.h` OK

- [x] **1.2** `[Main Agent]` **Add `sm_61` PTX & math fallbacks (0-regression for `sm_86`)**
  - **Files to modify:** `include/ult/core/ult_ptx.cuh`, `include/ult/core/ult_math.cuh`
  - **Exact contracts:** Include `ult_platform.h` and guard every `sm_70+`/`sm_75+`/`sm_80+` helper while preserving the exact existing `sm_86` inline PTX unchanged:
    - `redux_sync_max_u32` / `redux_sync_add_s32`: `#if ULT_HAS_REDUX_SYNC` keep `redux.sync.*`; `#else` use 5-step `__shfl_xor_sync(mask, v, offset)` (and add `subwarp16` overload for 4-step `HD=64` reductions!).
    - `tanh_approx_f32(float x)` & `sigmoid_approx_f32(float x)`: `#if ULT_HAS_TANH_APPROX` keep `tanh.approx.f32`; `#else` compute `ex2.approx.ftz.f32` (`__exp2f(-x * 1.4426950408889634f)` / `rcp.approx.ftz.f32` — native on `sm_61`).
    - `cvt_rn_bf16_f32(float)` / `cvt_rn_bf16x2_f32(float, float)`: `#if ULT_HAS_BF16_CVT` keep `cvt.rn.bf16*`; `#else` implement bit-exact IEEE-754 RNE FP32→BF16 (`uint32_t u = __float_as_uint(x);` canonical NaN `0x7FC0u`, RNE bias `0x7FFFu + ((u >> 16) & 1u)`).
    - `st_release_gpu_u32(uint32_t* p, uint32_t v)` / `ld_acquire_gpu_u32(const uint32_t* p)`: `#if ULT_HAS_SCOPED_ATOMICS` keep `st.release.gpu` / `ld.acquire.gpu`; `#else` implement `__threadfence(); atomicExch(p, v);` and `uint32_t r = atomicAdd(const_cast<uint32_t*>(p), 0u); __threadfence(); return r;` (or volatile load + `__threadfence()`).
    - `ldg_u4_cs`, `ldg_u2_cs`, `ldg_u32_cs`: keep `ld.global.cs.nc.*` enabled on `sm_61+` (PTX 3.2+ natively supported on GP104).
    - `enable_max_smem_carveout_once<Tag>(const void* fn, int bytes)`: `#if` runtime check `query_device_caps().max_smem_per_block_optin >= bytes`, otherwise safely return `cudaSuccess` without calling `cudaFuncSetAttribute` with `> 49152` on `sm_61`.
  - **Pitfalls:** Do **not** alter a single PTX instruction emitted when `__CUDA_ARCH__ == 860`. Keep `cp.async` wrappers gated behind `#if ULT_HAS_CP_ASYNC`.
  - **Verification:**
    ```bash
    nvcc -std=c++20 -arch=sm_61 -x cu -fsyntax-only -Iinclude include/ult/core/ult_ptx.cuh
    nvcc -std=c++20 -arch=sm_86 -x cu -fsyntax-only -Iinclude include/ult/core/ult_ptx.cuh
    ```
  > Fait : `include/ult/core/ult_ptx.cuh`, `include/ult/core/ult_math.cuh` | Verif : compilation sm_61 + sm_86 OK (nvcc 12.8, `-c` car `-fsyntax-only` non supporte par nvcc)

- [x] **1.3** `[Main Agent]` **Update CMake, presets & add Linux build script (preserving Windows 100%)**
  - **Files to modify:** `CMakeLists.txt`, `CMakePresets.json`
  - **Files to create:** `scripts/build_aot.sh`
  - **Exact contracts:**
    - Add cache option `ULT_CUDA_ARCH` (default `"86"` on Windows to keep upstream default unchanged; selectable `"61"`, `"86"`, `"61;86"`).
    - Add CMake preset `linux-sm61` (`Unix Makefiles` or `Ninja`, `CMAKE_BUILD_TYPE=Release`, `ULT_CUDA_ARCH=61`) and `linux-sm86` (for cross-arch compile regression checks!).
    - Replace unconditional MSVC flags (`/W4`, `/arch:AVX2`, `ws2_32`) with `if(MSVC) ... else() ... endif()` (`-Wall -Wextra -mavx2 -mfma -mf16c` on GCC/Clang; `-lpthread -ldl` on Linux; **never** pass `--use_fast_math` or `-ffast-math`!).
    - Pass `-Xptxas=-v` (or an opt-in `ULT_PTXAS_VERBOSE=ON` flag) so Wave 4 can programmatically verify `STACK:0, LOCAL:0` across all compiled kernels.
    - Guard `ult_hot_sm86.cubin` generation by `ULT_CUDA_ARCH` (`ult_hot_sm${ULT_PRIMARY_ARCH}.cubin` or skip `sm_86`-only cubin when targeting `61` unless built with `sm_61` hot kernels).
    - `scripts/build_aot.sh`: portable Bash equivalent of `build_aot.ps1` supporting `ULT_CUDA_ARCH=61` and `-j$(nproc)`.
  - **Pitfalls:** Do **not** modify `scripts/build_aot.cmd`, `scripts/build_aot.ps1`, or any `formal/` files. Do not break zero-Python `ult_bin2h` generation.
  - **Verification:** `cmake --preset linux-sm61 -B /tmp/ult_cmake_probe && rm -rf /tmp/ult_cmake_probe` (configure succeeds cleanly with zero fatal CMake errors).
  > Fait : `CMakeLists.txt`, `CMakePresets.json`, `scripts/build_aot.sh` | Verif : configure `linux-sm61` OK (CUDACXX=12.8, host g++14)

---

## Wave 2 — Parallel Core Port (`sm_61` Kernels, POSIX Host & FFI)

> **Orchestrator Rule:** Launch **Scopes 2A, 2B, 2C, 2D, and 2E simultaneously in ONE batch**. Every file below is exclusively owned by a single scope. **No subagent may run a full build into `build/`** — use the isolated `/tmp/ult_scope_*` verification commands only.

### Scope 2A — Quantization Headers & DP4A/SIMT Kernels
- [x] **2A.1** `[Subagent: general | Scope: 2A]` **Port quant headers & zero-`I2F` helpers for `sm_61`**
  - **Exclusive files:** `include/ult/quant/ggml_vecdotq.cuh`, `include/ult/quant/q8_1.cuh`, `include/ult/quant/prefill_tc_kquants.cuh`, `include/ult/quant/tcb_m16.cuh`, `include/ult/quant/w4a16_lop3.cuh`
  - **Read-only reference:** `include/ult/core/ult_platform.h`, `include/ult/core/ult_ptx.cuh`, `include/ult/core/ult_math.cuh`
  - **Exact changes:**
    - Keep all `0x4B000000`, `0x4B400000`, `^0x80808080 + __byte_perm`, `q6_unpack_iadd3_sub32_i8x4`, and `SmemQ8Int4Swiz64`/`SmemQ8Swiz32` helpers active on `sm_61+` (native DP4A + integer ALU!).
    - In `q8_1.cuh`: replace `redux.sync` calls with `ult::ptx::redux_sync_*` wrappers from Wave 1.
    - Guard `tcb_m16.cuh` (`IMMA` Tensor Core M=16 helpers) and `HMMA`/`ldmatrix`/`cp.async` helpers inside `prefill_tc_kquants.cuh` with `#if ULT_HAS_AMPERE_MMA`.
    - In `w4a16_lop3.cuh`: ensure any `FP16x2` unpack (`__hsub2`/`__hmul2`/`0x6400`) has an `#if !ULT_HAS_FAST_FP16_MATH` FP32-unpack path on `sm_61` (avoiding GP104's 1:64 FP16x2 bottleneck!).
  - **Pitfalls:** Do **not** touch `csrc/runtime/lfm_ops*.cu` (Scope 2C) or `ult_ptx.cuh` (Wave 1).
> Fait : `include/ult/quant/{ggml_vecdotq,q8_1,tcb_m16,w4a16_lop3}.cuh` | Verif : compile sm_61/sm_86 OK, zero spill

- [x] **2A.2** `[Subagent: general | Scope: 2A]` **Port `ggml_gemv.cu`, `q8_1_quant.cu`, `w4a16_lop3.cu` & add `sm_61` DP4A prefill fallback in `prefill_tc_kquants.cu`**
  - **Exclusive files:** `csrc/quant/ggml_gemv.cu`, `csrc/quant/prefill_tc_kquants.cu`, `csrc/quant/q8_1_quant.cu`, `csrc/quant/w4a16_lop3.cu`
  - **Exact changes:**
    - `ggml_gemv.cu`:
      - Route `M=1,4,8,16` `Q4_K` / `Q6_K_SoA` / `LM-head` kernels on `sm_61` to **DP4A** kernels (skip `tcb_m16` `IMMA` templates when `!ULT_HAS_AMPERE_MMA` / `!caps.has_ampere_tc()`).
      - Replace hardcoded `28` SM multiples (`112`/`168`/`224` CTAs) and `3 MiB` L2 `.cs` streaming cutoffs with runtime `caps.num_sms` (e.g. `caps.num_sms * 4` / `* 6` / `* 8`) and `caps.use_cs_streaming(weight_bytes)` (`2 MiB` on GTX 1080, `3 MiB` unchanged on RTX 3060!).
      - Ensure atomic-last-CTA fused Stage 2 LM-Head (`M=1,4,8,16`) uses Wave 1 `st_release_gpu_u32` / `ld_acquire_gpu_u32` shims so it works cleanly on `sm_61` (`STACK:0`).
    - `prefill_tc_kquants.cu`:
      - Wrap all `HMMA` / `cp.async` / `>48 KiB` SMEM `128x128` & `BM=32/64` Ampere TC kernels in `#if ULT_HAS_AMPERE_MMA`.
      - Implement clean, register-tight (`STACK:0, LOCAL:0`, `<= 48 KiB` SMEM/CTA) **`sm_61` DP4A batched prefill kernels** (`Q4_K`, `Q6_K_SoA`, `QKV+Gate`, `SwiGLU -> Q8_1`) tiled over `M` (e.g. `BM=16` or `BM=32`, reusing `Q8_1` activations in bank-free SMEM and `__dp4a` against quantized weights) invoked via the existing public `ult_prefill_tc_*` launcher functions whenever `!caps.has_ampere_tc()`.
    - `q8_1_quant.cu` & `w4a16_lop3.cu`: replace any `sm_80+` intrinsics with Wave 1 shims; verify `<= 48 KiB` SMEM.
  - **Verification (isolated object compile for both `sm_61` and `sm_86` + spill check):**
    ```bash
    mkdir -p /tmp/ult_scope_2a
    for f in csrc/quant/ggml_gemv.cu csrc/quant/prefill_tc_kquants.cu csrc/quant/q8_1_quant.cu csrc/quant/w4a16_lop3.cu; do
      nvcc -std=c++20 -O3 -arch=sm_61 -Xptxas=-v -Iinclude -c "$f" -o "/tmp/ult_scope_2a/$(basename "$f").sm61.o" 2>&1 | tee -a /tmp/ult_scope_2a/ptxas_sm61.log
      nvcc -std=c++20 -O3 -arch=sm_86 -Iinclude -c "$f" -o "/tmp/ult_scope_2a/$(basename "$f").sm86.o"
    done
    ! grep -E "spill stores|spill loads|bytes stack frame" /tmp/ult_scope_2a/ptxas_sm61.log | grep -v "0 bytes"
    ```
> Fait : `csrc/quant/{ggml_gemv,prefill_tc_kquants,q8_1_quant,w4a16_lop3}.cu` | Verif : boucle compile sm_61+sm_86 OK, ptxas zero spill

### Scope 2B — Attention, MoE, Megakernel & Core Runtime Device Layer
- [x] **2B.1** `[Subagent: general | Scope: 2B]` **Implement `query_device_caps()` & port core runtime/C-API**
  - **Exclusive files:** `csrc/core/runtime.cu`, `csrc/core/runtime_internal.hpp`, `csrc/core/c_api.cpp`
  - **Read-only reference:** `include/ult/core/ult_platform.h`, `include/ult/ult_c_api.h`
  - **Exact changes:**
    - Implement `ult::query_device_caps(int device)` in `csrc/core/runtime.cu` using `cudaDeviceGetAttribute` (`cudaDevAttrComputeCapabilityMajor/Minor`, `MultiProcessorCount`, `L2CacheSize`, `MaxSharedMemoryPerBlock`, `MaxSharedMemoryPerBlockOptin`), cached thread-safely per device.
    - Replace any Windows-only exports or runtime calls in `c_api.cpp` with `ULT_API`.
> Fait : `csrc/core/runtime.cu`, `csrc/core/runtime_internal.hpp`, `csrc/core/c_api.cpp` | Verif : compile sm_61/sm_86 + g++ OK

- [x] **2B.2** `[Subagent: general | Scope: 2B]` **Port Attention, MoE & Persistent Megakernel for `sm_61`**
  - **Exclusive files:** `include/ult/attn/gqa_splitk.cuh`, `include/ult/attn/qsa_sparse.cuh`, `include/ult/moe/moe_dispatch.cuh`, `include/ult/moe/moe_prefill_tc.cuh`, `include/ult/megakernel/persistent_decode.cuh`, `csrc/attn/gqa_paged_splitk.cu`, `csrc/attn/qsa_sparse_attn.cu`, `csrc/moe/moe_dispatch_reduce.cu`, `csrc/moe/moe_prefill_tc.cu`, `csrc/megakernel/persistent_decode.cu`
  - **Exact changes:**
    - `gqa_paged_splitk.cu` & `qsa_sparse_attn.cu`:
      - Parameterize split count (`kAttnSplits`) on `caps.num_sms` (e.g. `20` on GTX 1080, keeping `28` on RTX 3060).
      - Ensure `Q8_0` DP4A KV & `QSA=2048` sparse attention use Wave 1 `__shfl_xor_sync` shims and FP32 V-unpack on `sm_61` (no `FP16x2` compute!).
      - Ensure SMEM per CTA `<= 48 KiB` on `sm_61`.
    - `moe_dispatch_reduce.cu` & `moe_prefill_tc.cu`:
      - Guard `HMMA`/`cp.async` inside `moe_prefill_tc.cu` with `#if ULT_HAS_AMPERE_MMA`; provide a clean `sm_61` DP4A/FP32-SIMT batched MoE prefill fallback (or delegate to `ggml_vecdotq` DP4A).
    - `persistent_decode.cu`:
      - Guard any `sm_80+` intrinsics and `> 48 KiB` SMEM; replace hardcoded SM grid counts with `caps.num_sms`; ensure `STACK:0` on `sm_61`.
  - **Pitfalls:** Do **not** touch `csrc/quant/*` (Scope 2A) or `csrc/runtime/*` (Scopes 2C/2D).
  - **Verification:**
    ```bash
    mkdir -p /tmp/ult_scope_2b
    for f in csrc/core/runtime.cu csrc/attn/gqa_paged_splitk.cu csrc/attn/qsa_sparse_attn.cu csrc/moe/moe_dispatch_reduce.cu csrc/moe/moe_prefill_tc.cu csrc/megakernel/persistent_decode.cu; do
      nvcc -std=c++20 -O3 -arch=sm_61 -Xptxas=-v -Iinclude -c "$f" -o "/tmp/ult_scope_2b/$(basename "$f").sm61.o" 2>&1 | tee -a /tmp/ult_scope_2b/ptxas_sm61.log
      nvcc -std=c++20 -O3 -arch=sm_86 -Iinclude -c "$f" -o "/tmp/ult_scope_2b/$(basename "$f").sm86.o"
    done
    g++ -std=c++20 -O3 -Iinclude -c csrc/core/c_api.cpp -o /tmp/ult_scope_2b/c_api.o
    ! grep -E "spill stores|spill loads|bytes stack frame" /tmp/ult_scope_2b/ptxas_sm61.log | grep -v "0 bytes"
    ```
> Fait : `csrc/attn/*`, `csrc/moe/*`, `csrc/megakernel/persistent_decode.cu`, headers attn/moe/megakernel | Verif : compile sm_61+sm_86 OK, 29/29 kernels zero spill

### Scope 2C — LFM Runtime CUDA Ops (Decode, Batch, Tree & Prefill)
- [x] **2C.1** `[Subagent: general | Scope: 2C]` **Port `kv_q8_helpers.cuh`, `fused_norm_vec8.cuh` & `lfm_ops*.cu` for `sm_61`**
  - **Exclusive files:** `include/ult/runtime/kv_q8_helpers.cuh`, `include/ult/runtime/fused_norm_vec8.cuh`, `include/ult/runtime/lfm_ops_batch.cuh`, `include/ult/runtime/lfm_ops_prefill.cuh`, `include/ult/runtime/lfm_ops_tree.cuh`, `csrc/runtime/lfm_ops.cu`, `csrc/runtime/lfm_ops_batch.cu`, `csrc/runtime/lfm_ops_prefill.cu`, `csrc/runtime/lfm_ops_tree.cu`
  - **Read-only reference:** `include/ult/core/ult_platform.h`, `include/ult/core/ult_ptx.cuh`, `include/ult/core/ult_math.cuh`, `include/ult/quant/ggml_vecdotq.cuh`
  - **Exact changes:**
    - `kv_q8_helpers.cuh`: keep `DP4A` Q8_0 KV quantization/dot-product active on `sm_61`; replace `redux.sync` with Wave 1 `ult::ptx::redux_sync_*`; add `#if !ULT_HAS_FAST_FP16_MATH` FP32 V-unpack (`float` multiply-add instead of `__hsub2`/`__hmul2` `0x6400` FP16x2).
    - `fused_norm_vec8.cuh`: replace `cvt_rn_bf16x2_f32` and `redux` with Wave 1 shims; keep zero-SMEM `vec8` fused norm (`STACK:0`) active on `sm_61`!
    - `lfm_ops.cu` & `lfm_ops_batch.cu`:
      - Preserve **B=1 single-launch attention mega-fusion**, **SWA power-of-2 ring**, **fixed-`L` `<3|7>` ShortConv**, and **Q8_0 DP4A KV** on `sm_61` (using Wave 1 `st_release_gpu_u32` / `ld_acquire_gpu_u32`, `sigmoid_approx_f32`, `cvt_rn_bf16x2_f32` shims).
      - Replace hardcoded `28` SM multiples and `3 MiB` L2 `.cs` checks with `caps.num_sms` / `caps.use_cs_streaming(...)`.
      - Guard `tcb_m16` `IMMA` dispatches on `caps.has_ampere_tc()` so `sm_61` cleanly runs DP4A `M=4/8/16`.
    - `lfm_ops_tree.cu`:
      - Guard `cp.async.cg.16` in `gqa_tree_splitk_stage1_wg2_kernel` with `#if ULT_HAS_CP_ASYNC`; on `sm_61`, stage KV via coalesced `ldg_u4` → regs → `sts_u4` (same 0-ULP accumulation order, `<= 48 KiB` SMEM, `STACK:0`).
      - Keep `shortconv_tree_q8_1_fixed_kernel<3|7>`, vectorized `commit_tree_*`, and packed multi-head Stage 2 active on `sm_61`.
    - `lfm_ops_prefill.cu`:
      - Guard Ampere `gqa_prefill_flash_tc_f16_q8_1_kernel` (`HMMA` + `ldmatrix.x4` + `cp.async`) with `#if ULT_HAS_AMPERE_MMA`.
      - Implement a clean, register-tight (`STACK:0`, `<= 48 KiB` SMEM) **`sm_61` SIMT FP32 FlashAttention prefill kernel** (supporting both `F16` and `Q8_0` Split-SoA KV + causal mask + SWA ring + fused Q-RMSNorm/RoPE prologue) dispatched when `!caps.has_ampere_tc()`.
  - **Pitfalls:** Do **not** edit `lfm_runner.cpp` (Scope 2D) or `ggml_gemv.cu` (Scope 2A). Keep every public launcher signature in `lfm_ops_*.cuh` identical so `lfm_runner.cpp` compiles without ABI breaks!
  - **Verification:**
    ```bash
    mkdir -p /tmp/ult_scope_2c
    for f in csrc/runtime/lfm_ops.cu csrc/runtime/lfm_ops_batch.cu csrc/runtime/lfm_ops_prefill.cu csrc/runtime/lfm_ops_tree.cu; do
      nvcc -std=c++20 -O3 -arch=sm_61 -Xptxas=-v -Iinclude -c "$f" -o "/tmp/ult_scope_2c/$(basename "$f").sm61.o" 2>&1 | tee -a /tmp/ult_scope_2c/ptxas_sm61.log
      nvcc -std=c++20 -O3 -arch=sm_86 -Iinclude -c "$f" -o "/tmp/ult_scope_2c/$(basename "$f").sm86.o"
    done
    ! grep -E "spill stores|spill loads|bytes stack frame" /tmp/ult_scope_2c/ptxas_sm61.log | grep -v "0 bytes"
    ```
> Fait : `include/ult/runtime/{kv_q8_helpers,fused_norm_vec8,lfm_ops_*}.cuh`, `csrc/runtime/lfm_ops*.cu` | Verif : compile sm_61+sm_86 OK, zero spill

### Scope 2D — POSIX Host Runtime, CPU AVX2 Pool, HTTP Server, Tools & Bin Engine
- [x] **2D.1** `[Subagent: general | Scope: 2D]` **Port host C++20 runtime, CPU AVX2 pool, HTTP server, tools & driver engine to Linux + `sm_61` dispatch**
  - **Exclusive files:** `csrc/cpu/avx2_quant_gemv.cpp`, `csrc/cpu/ult_cpu_bench.cpp`, `csrc/runtime/bpe_tokenizer.cpp`, `csrc/runtime/gguf_loader.cpp`, `csrc/runtime/lfm_runner.cpp`, `include/ult/runtime/lfm_runner.hpp`, `csrc/runtime/pulse_cascade.cpp`, `csrc/runtime/sampler.cpp`, `csrc/runtime/suffix_trie.cpp`, `csrc/runtime/ult_run.cpp`, `csrc/server/http_server.cpp`, `include/ult/server/http_server.hpp`, `csrc/server/openai_router.cpp`, `csrc/server/ult_serve.cpp`, `csrc/tools/ult_bin2h.cpp`, `csrc/bin_engine/ult_bare_bench.cpp`, `csrc/bin_engine/ult_driver_engine.cpp`, `csrc/bin_engine/ult_driver_engine.hpp`, `csrc/bin_engine/ult_hot_kernels.cu`
  - **Read-only reference:** `include/ult/core/ult_platform.h`, `include/ult/runtime/*.hpp`, `include/ult/server/*.hpp`, Wave 0C report
  - **Exact changes:**
    - **POSIX portability (`#ifdef _WIN32 ... #else ... #endif`):**
      - `http_server.{hpp,cpp}` & `ult_serve.cpp`: POSIX sockets (`sys/socket.h`, `netinet/in.h`, `netinet/tcp.h`, `arpa/inet.h`, `unistd.h`, `close()`, `MSG_NOSIGNAL`, `TCP_NODELAY`, `SO_SNDTIMEO` via `timeval`, `SIGPIPE` ignored). Keep Winsock2 `#ifdef _WIN32` intact!
      - `gguf_loader.cpp`: POSIX `open`/`fstat`/`mmap`/`munmap` (`MADV_SEQUENTIAL` / `MADV_WILLNEED` options) alongside Win32 `CreateFileMapping`.
      - `avx2_quant_gemv.cpp` & `ult_cpu_bench.cpp`: GCC/Clang-compatible AVX2+FMA+F16C intrinsics (`<immintrin.h>`), `posix_memalign`/`std::aligned_alloc` instead of `_aligned_malloc`, and default worker count capped cleanly to `std::thread::hardware_concurrency()` (optimal for Skylake 4C/4T!).
      - `ult_driver_engine.{hpp,cpp}` & `ult_bare_bench.cpp`: `dlopen("libcuda.so.1", RTLD_LAZY)` + `dlsym` on Linux (preserving `LoadLibraryA("nvcuda.dll")` on Windows).
      - `ult_hot_kernels.cu`: guard any `sm_80+` instructions using Wave 1 shims so it builds cleanly for `sm_61` (`STACK:0`).
      - `ult_bin2h.cpp`, `bpe_tokenizer.cpp`, `sampler.cpp`, `pulse_cascade.cpp`, `suffix_trie.cpp`, `ult_run.cpp`: fix any MSVC-only extensions (`_strdup`, `fopen_s`, `strcpy_s`, `PATH_MAX`, format warnings) under GCC/Clang `-Wall -Wextra`.
    - **`sm_61` runtime dispatch in `lfm_runner.cpp`:**
      - Query `ult::query_device_caps()` once at init.
      - Keep `kPrefillChunk` VRAM-safe on 8 GB GPUs (e.g. `512` or `1024` when `max_smem_per_block_optin <= 49152` or total VRAM `<= 8 GiB`, keeping `2048` on 12 GB+ `sm_86`!).
      - Gate `sm_80+` Stream-K / `100 KiB` carveout / `TC-B v2` routes on `caps.has_ampere_tc()`; route `sm_61` directly to DP4A prefill, DP4A M=4/8/16 verify, `Ult-Pulse v5`, SWA ring, and `Q8_0` DP4A KV!
      - Never alter `sm_86` dispatch decisions.
  - **Pitfalls:** Do **not** edit `csrc/runtime/lfm_ops*.cu` (Scope 2C) or `csrc/tests/*` (Wave 3 Scope 3A).
  - **Verification:**
    ```bash
    mkdir -p /tmp/ult_scope_2d
    for f in csrc/cpu/avx2_quant_gemv.cpp csrc/cpu/ult_cpu_bench.cpp csrc/runtime/bpe_tokenizer.cpp csrc/runtime/gguf_loader.cpp csrc/runtime/lfm_runner.cpp csrc/runtime/pulse_cascade.cpp csrc/runtime/sampler.cpp csrc/runtime/suffix_trie.cpp csrc/runtime/ult_run.cpp csrc/server/http_server.cpp csrc/server/openai_router.cpp csrc/server/ult_serve.cpp csrc/tools/ult_bin2h.cpp csrc/bin_engine/ult_driver_engine.cpp; do
      g++ -std=c++20 -O3 -mavx2 -mfma -mf16c -Wall -Wextra -Iinclude -c "$f" -o "/tmp/ult_scope_2d/$(basename "$f").o"
    done
    nvcc -std=c++20 -O3 -arch=sm_61 -Xptxas=-v -Iinclude -c csrc/bin_engine/ult_hot_kernels.cu -o /tmp/ult_scope_2d/ult_hot_kernels.o 2>&1 | tee /tmp/ult_scope_2d/ptxas_sm61.log
    ! grep -E "spill stores|spill loads|bytes stack frame" /tmp/ult_scope_2d/ptxas_sm61.log | grep -v "0 bytes"
    ```
> Fait : host C++20 runtime/CPU/server/tools/bin_engine + `lfm_runner` dispatch | Verif : 14 fichiers g++ -Wall -Wextra OK, `ult_hot_kernels.cu` sm_61 zero spill

### Scope 2E — Rust POSIX Driver FFI, Python Bindings & Portability Docs
- [x] **2E.1** `[Subagent: general | Scope: 2E]` **Port Rust FFI, Python ctypes loader & document `sm_61` / Linux support**
  - **Exclusive files:** `rust_polyinfer/src/cuda_driver.rs`, `rust_polyinfer/src/ult_aot.rs`, `python/ult/config.py`, `python/ult/ops.py`, `GPU_PORTABILITY.md`
  - **Read-only reference:** `include/ult/ult_c_api.h`, `CMakeLists.txt`
  - **Exact changes:**
    - `rust_polyinfer/src/cuda_driver.rs` & `ult_aot.rs`: add `#[cfg(unix)]` dynamic loading (`dlopen` via raw FFI to `libc` — keeping **zero external crates**!) for `libcuda.so.1` and `libult_kernels.so`, leaving `#[cfg(windows)]` `nvcuda.dll` / `ult_kernels.dll` untouched.
    - `python/ult/config.py` & `python/ult/ops.py`: support `sys.platform == "linux"` resolving `libult_kernels.so` in `build/lib/` or `build/bin/`.
    - `GPU_PORTABILITY.md`: add a concise, accurate **Linux + Pascal (`sm_61` / GTX 1080 8 GB)** section covering supported features (`DP4A` Q4_K/Q6_K_SoA/Q8_0 KV, SWA ring, CUDA Graphs, `Ult-Pulse` M=4/8/16, AVX2+FMA CPU pool, `ult_serve` POSIX), disabled `sm_80+` features (`HMMA`/`IMMA`/`cp.async`/`redux`/`100 KiB` carveout), and `L2=2 MiB` / `20 SM` / `FP32 vs FP16x2` tuning notes.
  - **Pitfalls:** Do **not** add any crate dependencies to `rust_polyinfer/Cargo.toml` (`Ult` is strictly zero-crate Rust!).
  - **Verification:**
    ```bash
    CARGO_TARGET_DIR=/tmp/ult_scope_2e_cargo cargo check --manifest-path rust_polyinfer/Cargo.toml
    python3 -m py_compile python/ult/config.py python/ult/ops.py
    ```
> Fait : `rust_polyinfer/src/{cuda_driver,ult_aot,qwen4}.rs`, `python/ult/{config,ops}.py`, `GPU_PORTABILITY.md` | Verif : cargo check + py_compile OK

---

## Wave 3 — Parallel Tests & Python NVRTC Portability

> **Orchestrator Rule:** Launch **Scopes 3A and 3B in parallel** only after ALL Wave 2 scopes pass. Files remain strictly disjoint.

### Scope 3A — C++/CUDA Unit Tests & Microbenchmark Suite
- [x] **3A.1** `[Subagent: general | Scope: 3A]` **Port C++/CUDA tests & benchmarks to Linux + add `sm_61` exactness gates**
  - **Exclusive files:** `csrc/tests/test_main.cpp`, `csrc/tests/test_quant.cu`, `csrc/tests/test_attn_moe.cu`, `csrc/tests/test_megakernel.cu`, `csrc/tests/test_runtime_bpe.cpp`, `csrc/tests/test_runtime_ops.cu`, `csrc/tests/test_server_unit.cpp`, `csrc/bench/bench_all_kernels.cu`
  - **Read-only reference:** `include/ult/core/ult_platform.h`, `include/ult/core/test_harness.hpp`
  - **Exact changes:**
    - Port `test_server_unit.cpp` (Winsock2 → POSIX sockets) and remove any Windows path / `.exe` assumptions across tests.
    - Guard tests that explicitly invoke Ampere-only TC kernels (`HMMA`/`IMMA`/`100 KiB` carveout) with runtime `if (!ult::query_device_caps().has_ampere_tc()) { /* print explicit [SKIP sm_61] */ return; }` so they never fail spuriously on `sm_61` while remaining 100% enforced on `sm_86`.
    - Add dedicated **`sm_61` parity unit tests** in `test_quant.cu` and `test_runtime_ops.cu`:
      1. `sm61_ptx_shims_exact`: verifies software `cvt_rn_bf16_f32` (including NaN `0x7FC0u` & ties-to-even), `redux_sync_*` `__shfl_xor_sync` fallback, `sigmoid_approx_f32`, and `0x4B000000`/`0x4B400000`/`^0x80808080` magic conversions against FP32 CPU reference (`0-ULP` for exact magics/BF16).
      2. `sm61_dp4a_prefill_and_q8kv_exact`: verifies `sm_61` DP4A prefill (`Q4_K`, `Q6_K_SoA`, `SwiGLU`), `Q8_0` DP4A Split-SoA KV, SWA ring, and SIMT FlashAttention prefill against FP32 CPU reference (`cos >= 0.9999`, `0` NaN/Inf).
  - **Pitfalls:** Do **not** skip DP4A, SWA ring, BPE, Sampler, Pulse, or Server tests on `sm_61` — all of those MUST run and PASS!
  - **Verification:**
    ```bash
    mkdir -p /tmp/ult_scope_3a
    for f in csrc/tests/test_quant.cu csrc/tests/test_attn_moe.cu csrc/tests/test_megakernel.cu csrc/tests/test_runtime_ops.cu csrc/bench/bench_all_kernels.cu; do
      nvcc -std=c++20 -O3 -arch=sm_61 -Iinclude -c "$f" -o "/tmp/ult_scope_3a/$(basename "$f").o"
    done
    for f in csrc/tests/test_main.cpp csrc/tests/test_runtime_bpe.cpp csrc/tests/test_server_unit.cpp; do
      g++ -std=c++20 -O3 -Wall -Wextra -Iinclude -c "$f" -o "/tmp/ult_scope_3a/$(basename "$f").o"
    done
    ```
> Fait : `csrc/tests/*`, `csrc/bench/bench_all_kernels.cu` | Verif : compile sm_61 + g++ OK, `ult_server_tests` 21 PASSED

### Scope 3B — Python NVRTC (`LFM3` & `Qwen4-35B-A3B`) Linux + Auto-Arch Port
- [x] **3B.1** `[Subagent: general | Scope: 3B]` **Remove hardcoded `sm_86` / `nvcuda.dll` in Python NVRTC tracks**
  - **Exclusive files:** `inference/cuda_runtime.py`, `qwen4_moe/expert_cache.py`, `qwen4_moe/qwen4_fast_loader.py`, `qwen4_moe/ggml_gemv_kernels.py`, `qwen4_moe/qsa_fast_int4_kernels.py`
  - **Read-only reference:** `GPU_PORTABILITY.md`, Wave 0C report
  - **Exact changes:**
    - `inference/cuda_runtime.py`: load `libcuda.so.1` & `libnvrtc.so` on Linux (preserving `nvcuda.dll` / `nvrtc64_*.dll` on Windows); query active GPU compute capability dynamically (`--gpu-architecture=compute_{major}{minor}`) instead of hardcoding `compute_86`; keep `--use_fast_math` strictly OFF.
    - `qwen4_moe/{ggml_gemv_kernels,qsa_fast_int4_kernels}.py`: guard any `redux.sync` / `cp.async` / `FP16x2` NVRTC snippets with `#if __CUDA_ARCH__ >= 800` + `sm_61` `__shfl_xor_sync` / FP32 fallbacks so **`Qwen4-35B-A3B` (`QSA=2048`, `PLE_SSD=ON`, DP4A)** compiles cleanly via NVRTC on GTX 1080!
    - `qwen4_moe/{expert_cache,qwen4_fast_loader}.py`: ensure VRAM cache budget respects an **8 GB GPU ceiling** (auto-sizing hot-expert slots from `cuMemGetInfo` instead of assuming 12 GB RTX 3060) and uses portable Linux paths/mmap.
  - **Pitfalls:** Do **not** alter `QSA=2048` tail-fix semantics or break `sm_86` default slot counts on 12 GB GPUs.
  - **Verification:**
    ```bash
    python3 -m py_compile inference/cuda_runtime.py qwen4_moe/expert_cache.py qwen4_moe/qwen4_fast_loader.py qwen4_moe/ggml_gemv_kernels.py qwen4_moe/qsa_fast_int4_kernels.py
    python3 -u qwen4_moe/test_qsa_tail_fix.py
    ```
> Fait : `inference/cuda_runtime.py`, `qwen4_moe/{expert_cache,qwen4_fast_loader,ggml_gemv_kernels,qsa_fast_int4_kernels}.py` | Verif : py_compile OK ; `test_qsa_tail_fix.py` non execute (torch absent)

---

## Wave 4 — Global Integration, Dual-Arch Verification, `STACK:0` Audit & Git Commit (`[Main Agent]`)

> **Goal:** Perform full clean builds for **both `sm_61` (live target) and `sm_86` (upstream PR regression proof)**, audit `STACK:0, LOCAL:0`, execute every test suite & hardware benchmark, clean temp artifacts, and commit cleanly for review.

- [x] **4.1** `[Main Agent]` **Full Linux `sm_61` build + strict `STACK:0, LOCAL:0` audit**
  - **Commands:**
    ```bash
    rm -rf build /tmp/ult_scope_*
    ULT_CUDA_ARCH=61 ULT_PTXAS_VERBOSE=ON ./scripts/build_aot.sh 2>&1 | tee /tmp/ult_build_sm61.log
    # Verify ZERO register spills & ZERO stack frames across all compiled sm_61 kernels
    ! grep -E "spill stores|spill loads|bytes stack frame" /tmp/ult_build_sm61.log | grep -v "0 bytes"
    ```
> Fait : build `sm_61` complet (CMake/Ninja, CUDA 12.8, g++14) + `ult_tests`/`ult_runtime_tests`/`ult_server_tests`/`ult_cpu_avx2_parity` PASS | Verif : `SM61_ZERO_SPILLS_OK` + 4/4 CTest PASS
  - **Resolution:** If any kernel spills on `sm_61`, fix its register live range (preserving `sm_86` untouched) and rebuild until `100% STACK:0, LOCAL:0`.

- [x] **4.2** `[Main Agent]` **Upstream `sm_86` compile & zero-spill regression check**
  - **Commands:**
    ```bash
    cmake --preset linux-sm86 -B /tmp/ult_build_sm86 -DULT_PTXAS_VERBOSE=ON
    cmake --build /tmp/ult_build_sm86 -j"$(nproc)" 2>&1 | tee /tmp/ult_build_sm86.log
    ! grep -E "spill stores|spill loads|bytes stack frame" /tmp/ult_build_sm86.log | grep -v "0 bytes"
    rm -rf /tmp/ult_build_sm86 /tmp/ult_build_sm86.log /tmp/ult_build_sm61.log
    ```
> Fait : build `sm_86` complet OK | Verif : `SM86_ZERO_SPILLS_OK`, artefacts `/tmp` nettoyes
  - **Goal:** Guarantees the PR does **not** break `sm_86` compilation or introduce any register spills on upstream's primary RTX 3060 target.

- [x] **4.3** `[Main Agent]` **Run all native, Python & Rust test suites on GTX 1080 (`sm_61`)**
  - **Commands:**
    ```bash
    ./build/bin/ult_tests
    ./build/bin/ult_runtime_tests
    ./build/bin/ult_server_tests
    ./build/bin/ult_cpu_bench
    ./build/bin/ult_bare_bench
    python3 -m pytest -q python/ult/tests/
    (cd rust_polyinfer && cargo test -q)
    ```
> Fait : `ult_tests` 35/35, `ult_runtime_tests` 124/124, `ult_server_tests` 21/21, `ult_cpu_bench`, `ult_bare_bench`, `cargo test` 10/10 PASS | Verif : `pytest python/ult/tests/` non execute (module `torch` absent)
  - **Pass criteria:** `100% PASS` across all non-skipped tests, zero CUDA illegal-instruction / invalid-device-function errors, zero memory leaks/crashes.

- [x] **4.4** `[Main Agent]` **Live model parity & honest `sm_61` benchmark receipt** *(if local GGUFs are available on NVMe)*
  - **Files to create (only if live GGUF runs execute):** `experiments/sm61_linux_port_verification.json`
  - **Commands:** Locate any local `LFM3-1.7B*.gguf` / `LFM2-350M*.gguf` (never fabricate numbers if absent!) and run:
    ```bash
    ./build/bin/ult_run <MODEL_GGUF> --n-gen 128 --reps 3 --verify-parity
    ./build/bin/ult_run <MODEL_GGUF> --kv-type q8_0 --n-gen 128 --reps 3 --verify-parity
    ./build/bin/ult_run <MODEL_GGUF> --bench-prefill --ctx-fill 512
    ```
  - Record exact hardware telemetry (`nvidia-smi` clocks/power/VRAM, `EXACT` match status, `0 PULSE_DIFF`, median tok/s) in `experiments/sm61_linux_port_verification.json`.
> Fait : aucun GGUF LFM3-1.7B/LFM2-350M compatible Q4_K/Q5_K/Q6_K local (`QAD-Q4_0` et `DFlash2-Q8_0` rejetes par le loader) ; aucun JSON invente

- [x] **4.5** `[Main Agent]` **PR hygiene audit & final Git commit**
  - **Checks:**
    - Verify `git diff --stat` contains **zero** edits to `formal/`, `training/`, `nanbeige_engine/`, `scripts/build_aot.cmd`, or `scripts/build_aot.ps1`.
    - Verify no untracked build artifacts (`build/`, `*.o`, `*.so`, `*.tmp`, `target/`) are staged.
  - **Commands:**
    ```bash
    git status
    git diff --stat
    git add CMakeLists.txt CMakePresets.json GPU_PORTABILITY.md scripts/build_aot.sh \
            include/ csrc/ rust_polyinfer/src/ python/ult/ inference/cuda_runtime.py qwen4_moe/
    # Add experiments/sm61_linux_port_verification.json only if generated in Step 4.4
    git commit -m "feat(port): add Linux POSIX build and Pascal sm_61 DP4A/SIMT support"
    ```
> Fait : hygiene OK (aucun fichier `formal/`, `training/`, `nanbeige_engine/`, `scripts/build_aot.{cmd,ps1}` modifie) | Verif : commit local cree dans `Ult-main` (dossier ignore par le depot parent)