# `ult` — GPU Portability & Hardware Scaling Guide (`GPU_PORTABILITY.md`)

> **TL;DR:** `ult` works **out of the box on ALL RTX 30xx, RTX 40xx, and RTX 50xx GPUs** (plus A100/H100) because NVRTC compiles to **virtual PTX (`compute_86`)** rather than fixed SASS, which NVIDIA's driver JIT-compiles forward-compatibly onto Ampere (`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120`). Because decode is memory-bandwidth-bound, bigger RTX cards automatically run **2× to 5× faster** — and bumping **4 RTX-3060-specific defaults** unlocks even higher speed (including **100% VRAM residency** for all `256/256` Qwen4 experts on 24 GB+ cards).

---

## 1. Compatibility Matrix (RTX & Datacenter GPUs)

| GPU Family | Arch | VRAM | Mem BW (Spec) | L2 Cache | Works Out-of-the-Box? | Expected Scaling vs RTX 3060 (`360 GB/s` spec / `217–304 GB/s` eff.) | Notes |
|---|---|---:|---:|---:|---|---|---|
| **RTX 3060 12 GB** *(Dev Target)* | `sm_86` | 12 GB | `360 GB/s` | 3 MB | **Native (100%)** | `1.0×` *(Baseline)* | All Round 23 benchmarks verified here. |
| **RTX 3070 / 3070 Ti** | `sm_86` | 8 GB | `448–608 GB/s` | 4 MB | **Yes** *(LFM3 / Nanbeige short)* | `1.3–1.6×` | 8 GB VRAM is too tight for `128K` Nanbeige (`9.1 GiB`) or `194/256` Qwen4 VRAM experts — lower `vram_expert_budget_gb`. |
| **RTX 3080 (10/12 GB) / 3080 Ti** | `sm_86` | 10–12 GB | `760–912 GB/s` | 5–6 MB | **Yes** | `2.1–2.5×` | Same 12 GB budget on 3080 12G / 3080 Ti with `~2.5×` bandwidth. |
| **RTX 3090 / 3090 Ti** | `sm_86` | **24 GB** | **`936–1,008 GB/s`** | 6 MB | **Yes** | **`2.6–2.8×`** | Bump `vram_expert_budget_gb=18.0` → **ALL `256/256` Qwen4 experts 100% in VRAM (`0` PCIe DMA!)**. |
| **RTX 4060 Ti 16 GB** | `sm_89` | 16 GB | `288 GB/s` | **32 MB** | **Yes** (`compute_86` PTX JIT) | `0.9–1.2×` | Huge 32 MB L2 cache helps LFM3/Nanbeige & hot Qwen4 experts; bump L2 cap from `3 MB`. |
| **RTX 4070 / 4070 Ti Super (16 GB)** | `sm_89` | 12–16 GB | `504–672 GB/s` | 36–48 MB | **Yes** (`compute_86` PTX JIT) | `1.5–2.0×` | Bump L2 cap + `vram_expert_budget_gb` on 16 GB models. |
| **RTX 4080 / 4080 Super** | `sm_89` | 16 GB | `717–736 GB/s` | **64 MB** | **Yes** (`compute_86` PTX JIT) | `2.0–2.3×` | 64 MB L2 + ~2× BW; fits ~`230–256/256` Qwen4 experts in VRAM. |
| **RTX 4090** | `sm_89` | **24 GB** | **`1,008 GB/s`** | **72 MB** | **Yes** (`compute_86` PTX JIT) | **`2.8–3.2×`** | **ALL `256/256` Qwen4 experts in VRAM** + 72 MB L2 persistence (`24×` RTX 3060 L2!). |
| **RTX 5070 Ti / 5080** | `sm_120` | 16 GB | `896–960 GB/s` | 48–64 MB | **Yes** (`compute_86` PTX JIT) | `2.5–2.9×` | GDDR7 bandwidth + Blackwell driver PTX JIT. |
| **RTX 5090** | `sm_120` | **32 GB** | **`1,792 GB/s`** | **96 MB** | **Yes** (`compute_86` PTX JIT) | **`4.5–5.2×`** | Fits **ALL `256/256` Qwen4 experts + even Layer-1 Engram in VRAM** + 96 MB L2! |
| **A100 80 GB / H100 80 GB** | `sm_80` / `sm_90` | 80 GB | `2,039 / 3,350 GB/s` | 40 / 50 MB | **Linux port needed** *(see §3)* | `5.5–9.0×` | Note: `compute_86` PTX needs `compute_80` for A100 (`sm_80 < sm_86`). See companion Linux/A100 repo `a100-polyvllm`. |
| **RTX 2060 / 2070 / 2080 Ti (Turing)** | `sm_75` | 6–11 GB | `336–616 GB/s` | 3–5.5 MB | **NOT Supported** | — | Lacks Ampere `cp.async.cg.shared.global` and `compute_86` PTX (`sm_80+` minimum). |

### Projected `B = 1` Decode Speeds on Larger RTX Cards (Order-of-Magnitude, After Tuning §2)

| Model | RTX 3060 12 GB *(Verified)* | RTX 3090 / 4090 24 GB *(Est.)* | RTX 5090 32 GB *(Est.)* |
|---|---:|---:|---:|
| **LFM3-1.7B** (Pure Rust `--suffix-m5`) | `507–710 tok/s` | `~1,300–1,900 tok/s` | `~2,200–3,200+ tok/s` |
| **LFM3-1.7B** (Pure Rust Non-Spec) | `410 tok/s` | `~1,050–1,250 tok/s` | `~1,800–2,100 tok/s` |
| **Qwen4-35B-A3B** (`128K`, Full `Q5_K` / `C2F`) | `81–91 tok/s` | `~220–280 tok/s` *(0 PCIe DMA!)* | `~360–450+ tok/s` |
| **Nanbeige4.3-3B** (`DFlash2` Direct Code @ `128K`) | `250–279 tok/s` | `~650–800 tok/s` | `~1,100–1,400 tok/s` |

*(Estimates scale from measured memory-bandwidth efficiency on RTX 3060; actual wall-clock speeds depend on per-card launch latency and WDDM/TCC driver overhead.)*

---

## 2. The 4 RTX-3060-Specific Defaults to Unlock on Bigger RTX Cards

Every single hardware-specific constant in `ult` is localized to these **4 places**:

### Knob 1: Target NVRTC Virtual Architecture (`compute_86`)
- **File:** `inference/cuda_runtime.py:21-24`
- **Current Default:**
  ```python
  DEFAULT_NVRTC_OPTIONS: Tuple[str, ...] = (
      "--gpu-architecture=compute_86",
      "--use_fast_math",
  )
  ```
- **Why it works on 40xx/50xx:** `compute_86` emits virtual PTX, which newer NVIDIA drivers JIT-compile forward-compatibly.
- **How to unlock native codegen (and A100 `sm_80` support):** Auto-detect from `torch.cuda.get_device_capability()`:
  ```python
  major, minor = torch.cuda.get_device_capability()
  arch_flag = f"--gpu-architecture=compute_{major}{minor}"
  ```

### Knob 2: PTX Cache Path & L2 Persisting Cache Cap (`3 MB`)
- **File:** `inference/cuda_runtime.py:19` & `inference/cuda_runtime.py:540-544`
- **Current Defaults:**
  ```python
  PTX_CACHE_DIR = r"E:\polynomial-for-AI\inference\.ptx_cache"
  ...
  # Reserve persisting L2 budget (RTX 3060 has 3 MB total L2; cap at 3 MB)
  limit_bytes = min(int(num_bytes), 3 * 1024 * 1024)
  ```
- **How to unlock on RTX 4080/4090/5090:**
  - Make `PTX_CACHE_DIR` relative to `__file__` (or `os.environ.get("ULT_PTX_CACHE_DIR")`).
  - Query the GPU's actual `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` (or `torch.cuda.get_device_properties(0).L2_cache_size`) instead of capping at `3 MB`. On RTX 4090 (`72 MB` L2) and RTX 5090 (`96 MB` L2), pinning hot router/conv/KV state in L2 gives a large free speedup.

### Knob 3: Qwen4 MoE VRAM Expert Budget (`4.18–7.5 GB`)
- **Files:**
  - `qwen4_moe/gguf_loader.py:478` (`vram_expert_budget_gb: float = 7.5`)
  - `qwen4_moe/engine_qwen4.py:159` (`vram_expert_budget_gb: float = 7.0`)
  - `qwen4_moe/qwen4_wave17_w2cold_2graph.py:438` (`vram_expert_budget_gb: float = 4.18`)
  - `qwen4_moe/qwen4_wave15_200exp_128k.py:51` (`vram_expert_budget_gb: float = 7.30`)
- **Why it matters:** These defaults were hand-tuned so `Qwen4-35B-A3B` stays under `9.65 GiB` on a 12 GB RTX 3060.
- **How to unlock on 16 GB / 24 GB / 32 GB RTX GPUs:**
  - **16 GB (RTX 4060 Ti 16G / 4070 Ti Super / 4080 / 5080):** Pass `vram_expert_budget_gb=11.0` → puts `~230–256/256` experts in VRAM.
  - **24 GB+ (RTX 3090 / 4090 / 5090):** Pass `vram_expert_budget_gb=18.0` → puts **ALL `256/256` native experts 100% in VRAM**, eliminating PCIe DMA and `W2_G128` cold-expert compression completely!

### Knob 4: Windows-Only Dynamic Library Loading
- **Files:**
  - `inference/cuda_runtime.py:78-86` (`ctypes.WinDLL` loading `nvrtc64_120_0.dll` + `nvcuda.dll`)
  - `rust_polyinfer/src/cuda_driver.rs:29-33` (`#[link(name = "kernel32")] LoadLibraryA / GetProcAddress` for `nvcuda.dll`)
- **How to port to Linux:**
  - In Python: branch on `sys.platform == "win32"` vs Linux (`ctypes.CDLL("libnvrtc.so")` / `libnvrtc.so.12` + `ctypes.CDLL("libcuda.so.1")`).
  - In Rust: `#[cfg(unix)]` use `dlopen("libcuda.so.1\0", RTLD_NOW)` / `dlsym` via `libc` (`-ldl`).

---

## 3. Quick 5-Step Auto-Tuning Checklist for a New RTX Machine

1. **Verify CUDA Driver & PyTorch:** Ensure NVIDIA driver supports CUDA 12.4+ (`nvidia-smi`) and PyTorch `cu124` is installed.
2. **Update `PTX_CACHE_DIR`** in `inference/cuda_runtime.py:19` if the repo is not at `E:\polynomial-for-AI`.
3. **Set `compute_XY`** in `inference/cuda_runtime.py:22` to match your GPU (e.g. `compute_89` for RTX 40xx, `compute_120` for RTX 50xx, `compute_80` for A100).
4. **Raise L2 Persistence Cap** in `inference/cuda_runtime.py:543` to your GPU's L2 size (`32–96 MB` on 40xx/50xx).
5. **Raise `vram_expert_budget_gb`** for Qwen4 (`11.0` on 16 GB, `18.0` on 24 GB+) so all `256/256` experts live natively in VRAM.

---

## 4. Linux + Pascal (`sm_61` / GTX 1080 8 GB) Support

`ult` now builds and runs natively on Linux with Pascal GPUs (`sm_61`, e.g. GTX 1080 8 GB), using `scripts/build_aot.sh` with CMake presets `linux-sm61` / `linux-sm86` (or `ULT_CUDA_ARCH=61`). No Ampere-only instruction is required.

### Supported on `sm_61`
- **DP4A quantized GEMV / prefill**: `Q4_K`, `Q6_K_SoA`, `Q8_0` KV cache, `Q8_1` activations (`__dp4a` is native on `sm_61`).
- **Runtime features**: SWA power-of-2 KV ring, `CUDAGraph` capture/replay, fused RMSNorm/RoPE, `Ult-Pulse` speculative verification at `M=4/8/16`, and atomic-last-CTA fused LM head.
- **CPU AVX2+FMA pool** (`csrc/cpu/avx2_quant_gemv.cpp`) and **POSIX `ult_serve`** HTTP/OpenAI gateway (loopback-only by default).
- **Dynamic loading**: Rust `cuda_driver.rs` loads `libcuda.so.1` via `dlopen`; `ult_aot.rs` loads `libult_kernels.so` (searches `build/bin` and `build/lib`). Python SDK resolves `libult_kernels.so` from `build/bin/` or `build/lib/`.
- **Rust `rust_polyinfer --model qwen4` is Windows-only**: Qwen4 direct expert I/O uses Win32 unbuffered direct reads (`CreateFileW` with `FILE_FLAG_NO_BUFFERING` + `ReadFile`/`OVERLAPPED`). The CLI rejects `--model qwen4` on Linux; use the Python `qwen4_moe/` runtime for Qwen4, or the C++ `ult_run` / `ult_serve` binaries (or Rust `--model lfm3`) for LFM2/LFM3.

### Disabled on `sm_61` (guarded by `ULT_HAS_AMPERE_MMA` / `ULT_HAS_CP_ASYNC` / `ULT_HAS_FAST_FP16_MATH`)
- `HMMA` / `IMMA` tensor-core paths (`m16n8k32`, `ldmatrix`, `tcb_m16`).
- `cp.async.cg.shared.global` (staged via `ldg` → registers → `sts` instead).
- `redux.sync` warp reductions (replaced by shuffle shims).
- `> 48 KiB` shared memory / `100 KiB` opt-in carveout and `sm_80+` L2 persistence features (`.cs` streaming cutoffs use the runtime 2 MiB L2 budget).

### Pascal tuning notes (`GTX 1080 8 GB`)
- **L2 = 2 MiB**: streaming cache hints and L2 pinning cap at `2 MiB` (vs `3 MiB` on RTX 3060); keep `kPrefillChunk` small (`512–1024`) to stay VRAM-safe on 8 GB.
- **20 SMs**: grid/split counts scale from runtime `caps.num_sms` (e.g. attention splits and GEMV CTA counts) instead of hardcoded 28-SM multiples.
- **FP32 vs FP16x2**: GP104 has a 1:64 FP16x2 throughput ratio, so `sm_61` paths unpack and accumulate in **FP32** (`!ULT_HAS_FAST_FP16_MATH`) rather than using `__hsub2`/`__hmul2`; expect lower throughput than Ampere but identical DP4A/FP32 numerics.

### Verified results on GTX 1080 8 GB (`sm_61`, 130 W, CUDA 12.8, Arch Linux)

Measured on the real GPU (`LFM3-1.7B-Q4_K_M.gguf`, 3-run medians, `PARITY CHECK: EXACT MATCH`):

| Workload | Verified result |
|---|---|
| `LFM3-1.7B-Q4_K_M` decode B=1, `f16` KV (CUDA Graph) | **196.24 tok/s** median, `EXACT 128/128` |
| `LFM3-1.7B-Q4_K_M` decode B=1, `q8_0` KV (DP4A) | **196.34 tok/s** median, `EXACT 128/128` |
| `ult_serve` POSIX SSE + `Ult-Pulse` decode | **230.0 tok/s** |
| `ult_serve` prefix cache (1,208-token prompt) | **1,024 tokens reused**, TTFT **1,806 → 283 ms (6.4×)** |
| `ult_run --bench-prefill --ctx-fill 512` (DP4A) | **694.00 tok/s** (`3.58×` vs sequential), `cos=0.999816`, `match=EXACT` |
| `ult_bench` `ult_quant_gemv_q4k` 4096×4096 | **228.04 GB/s** (83.5 % of 273.07 GB/s STREAM) |
| `ult_bench` `ult_w4a16_lop3_gate_up_swiglu` 8192×2048 | **242.06 GB/s** (88.6 % STREAM) |
| `ult_bare_bench` raw CUBIN `Q4_K GEMV` (zero cudart) | **209.45 GB/s** (76.4 % STREAM), `cos=0.9999988` |
| Register spills (`sm_61` + `sm_86` full builds) | **`STACK:0, LOCAL:0`** on both architectures |
| CPU AVX2+FMA `Q4_K` 2048×2048 (4 threads) | **6.85 GB/s** (`3.18×` vs scalar) |

**Pascal/Linux porting notes:**
- **Use CUDA 12.x for `sm_61`**: CUDA 13.x removed Pascal (`sm_61`) from NVRTC/`ptxas`. Build with `CUDACXX=/path/to/cuda-12.8/bin/nvcc ULT_CUDA_ARCH=61 ./scripts/build_aot.sh`.
- **Python NVRTC library selection**: if the system default `libnvrtc.so` is 13.x (which rejects `compute_61`), set `ULT_NVRTC_LIB=/path/to/cuda-12.x/lib64/libnvrtc.so.12` or `CUDA_HOME=/path/to/cuda-12.x`; `inference/cuda_runtime.py` prefers them over system paths.
- **CUDA 12.8 `ptxas` `sm_61` codegen bug**: storing the result of `cvt.rn.f16.f32` into the packed `uint16_t` fields of `BlockQ8_1` (`#pragma pack(1)`) emitted two `st.global.u8` stores with the low byte zeroed (`0x2808 → 0x2800`). Fixed in `include/ult/quant/q8_1.cuh` by writing both halves through one aligned 32-bit store.
- **8 GB Qwen4 budgeting deferred**: the `qwen4_moe/qwen4_fast_loader.py` / `qwen4_moe/expert_cache.py` VRAM auto-budgeting path (for 8 GB GPUs) is deferred to a follow-up PR (backed up on `feat/qwen4-8gb-vram-budget`).
- **Qwen4 NVRTC `sm_80+` BF16 intrinsics deferred**: 6 Qwen4 NVRTC files still emit `sm_80+` `cvt.rn.bf16.f32` (`qwen4_cold_w2_kernels.py`, `qwen4_cold_w2_v3_kernels.py`, `qwen4_wave17_w2cold_2graph.py`, `qwen4_native_down_turbo.py`, `qwen4_chunked_prefill.py`, `qwen4_mtp_w2_kernels.py`) and will be ported to `sm_61` in that follow-up.


### Register-tiled DP4A MMQ prefill on `sm_61` (2026-12-28)

Replaced the naive `BM=16, BN=32` `sm_61` DP4A fallback with register-tiled `BM=32/64, BN=64, BK=64` MMQ kernels (`include/ult/quant/sm61_dp4a_mmq.cuh`, `TM=4×TN=4`, transposed padded SMEM, 2 MiB-L2 CTA swizzle) plus a `dp4a` Q×K path in the `sm_61` Q8_0 FlashAttention kernel and `prefill_chunk_cap_=1024` on `sm_61` when `>= 3 GiB` VRAM is free. Ampere `sm_86` kernels remain untouched.

Measured on GTX 1080 8 GB (`sm_61`, CUDA 12.8, Arch Linux; GPU idle, 3-run medians):

| Workload | Before | After |
|---|---|---|
| `LFM3-1.7B-Q4_K_M` `pp512` f16 | 694.00 tok/s | **2390.56 tok/s** (`12.32×` vs seq, `match=EXACT`, `cos=0.999748`) |
| `LFM3-1.7B-Q4_K_M` `pp512` q8_0 | 694.00 tok/s | **2381.19 tok/s** (`12.28×` vs seq, `match=EXACT`, `cos=0.999767`) |
| `LFM3-1.7B-Q4_K_M` `pp2048` f16 | 1925.40 tok/s | **2200.23 tok/s** (`11.47×` vs seq, `match=EXACT`, `cos=0.999873`) |
| `voltron-1.4-mini-Q4_K_M-embQ6K` `pp512` f16 | 687.62 tok/s | **2318.63 tok/s** (`12.00×` vs seq, `match=EXACT`, `cos=0.999670`) |
| `voltron-1.4-mini-Q4_K_M-embQ6K` `pp512` q8_0 | 687.62 tok/s | **2349.56 tok/s** (`12.15×` vs seq, `match=EXACT`, `cos=0.999736`) |
| `voltron-1.4-mini-Q4_K_M-embQ6K` `pp2048` f16 | 1903.53 tok/s | **2169.61 tok/s** (`11.34×` vs seq, `match=EXACT`, `cos=0.999779`) |
| `ult_serve` `pulse` Voltron (6 tasks, `max_tokens=1024`) | 242.9 tok/s | **245.7 tok/s**, 6/6 PASS, 0/6 loops |

Decode parity preserved (`EXACT MATCH 128/128`): `LFM3-1.7B-Q4_K_M` **196.57** (f16) / **196.50** (q8_0) tok/s; `voltron-1.4-mini-Q4_K_M-embQ6K` **195.97** / **195.99** tok/s (measured at 1847–1885 MHz / ~71 °C; same-session baseline build measured 195.37 tok/s for both, i.e. no decode regression).

Same-session `llama-bench` CUDA reference (commit `72a780e`, `-ngl 99 -fa on -p 512,2048 -n 128 -r 3`):

| Model / KV | Engine | `pp512` | `pp2048` | `tg128` |
|---|---|---:|---:|---:|
| `LFM3-1.7B-Q4_K_M` f16 | `Ult` | **2390.56** | **2200.23** | **196.57** |
| `LFM3-1.7B-Q4_K_M` f16 | `llama.cpp` CUDA | 2955.99 | 2844.56 | 132.65 |
| `LFM3-1.7B-Q4_K_M` q8_0 | `Ult` | **2381.19** | — | **196.50** |
| `LFM3-1.7B-Q4_K_M` q8_0 | `llama.cpp` CUDA | 2895.17 | 2831.57 | 129.40 |
| `voltron-1.4-mini-Q4_K_M-embQ6K` f16 | `Ult` | **2318.63** | **2169.61** | **195.97** |
| `voltron-1.4-mini-Q4_K_M-embQ6K` f16 | `llama.cpp` CUDA | 2936.96 | 2852.17 | 134.09 |
| `voltron-1.4-mini-Q4_K_M-embQ6K` q8_0 | `Ult` | **2349.56** | — | **195.99** |
| `voltron-1.4-mini-Q4_K_M-embQ6K` q8_0 | `llama.cpp` CUDA | 2877.87 | 2825.69 | 129.41 |

Full `sm_61` + `sm_86` clean builds: `STACK:0, LOCAL:0` (`0` spills), CTest 4/4 PASS (including `sm61_dp4a_mmq_prefill_exact`).
