#ifndef ULT_CORE_ULT_PTX_CUH
#define ULT_CORE_ULT_PTX_CUH

#include <cstdint>
#include "ult_platform.h"
#if defined(__CUDACC__)
#  include <cuda_runtime.h>
#endif

namespace ult {
namespace ptx {

#if defined(__CUDACC__)

template <uint8_t ImmLut>
__device__ __forceinline__ uint32_t lop3_b32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;"
        : "=r"(d)
        : "r"(a), "r"(b), "r"(c), "n"(static_cast<int>(ImmLut)));
    return d;
}

__device__ __forceinline__ int32_t dp4a_s32(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;"
        : "=r"(d)
        : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint16_t cvt_rn_bf16_f32(float x) {
#if ULT_HAS_BF16_CVT
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
#else
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    if ((u & 0x7FFFFFFFu) == 0x7F800000u) return static_cast<uint16_t>(u >> 16);
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
#endif
}

/* Packs lo -> bits [15:0], hi -> bits [31:16] via single hardware F2FP.BF16_V2.F32.
 * PTX operand order: cvt.rn.bf16x2.f32 d, a(high), b(low). */
__device__ __forceinline__ uint32_t cvt_rn_bf16x2_f32(float lo, float hi) {
#if ULT_HAS_BF16_CVT
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return static_cast<uint32_t>(cvt_rn_bf16_f32(lo)) |
           (static_cast<uint32_t>(cvt_rn_bf16_f32(hi)) << 16);
#endif
}

__device__ __forceinline__ float ex2_approx_ftz_f32(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float rcp_approx_ftz_f32(float x) {
    float out;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float tanh_approx_f32(float x) {
#if ULT_HAS_TANH_APPROX
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(x));
    return th;
#else
    const float ax = fabsf(x);
    const float e  = ex2_approx_ftz_f32(-2.0f * ax * 1.4426950408889634f); /* always in [0, 1] */
    return copysignf((1.0f - e) * rcp_approx_ftz_f32(1.0f + e), x);
#endif
}

/* Wave 48E: 1-SFU Ampere sigmoid via tanh.approx.f32 (0.5 + 0.5 * tanh(0.5 * x)). */
__device__ __forceinline__ float sigmoid_approx_f32(float x) {
#if ULT_HAS_TANH_APPROX
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * x));
    return fmaf(0.5f, th, 0.5f);
#else
    const float e = ex2_approx_ftz_f32(-x * 1.4426950408889634f);
    return rcp_approx_ftz_f32(1.0f + e);
#endif
}

/* Wave 23: Hardware Ampere (sm_80+) single-instruction warp reductions. */
__device__ __forceinline__ uint32_t redux_sync_max_u32(uint32_t v) {
#if ULT_HAS_REDUX_SYNC
    uint32_t out;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(v));
    return out;
#else
    uint32_t o;
    o = __shfl_xor_sync(0xffffffffu, v, 16); v = v > o ? v : o;
    o = __shfl_xor_sync(0xffffffffu, v, 8);  v = v > o ? v : o;
    o = __shfl_xor_sync(0xffffffffu, v, 4);  v = v > o ? v : o;
    o = __shfl_xor_sync(0xffffffffu, v, 2);  v = v > o ? v : o;
    o = __shfl_xor_sync(0xffffffffu, v, 1);  v = v > o ? v : o;
    return v;
#endif
}

__device__ __forceinline__ int32_t redux_sync_add_s32(int32_t v) {
#if ULT_HAS_REDUX_SYNC
    int32_t out;
    asm("redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(v));
    return out;
#else
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
#endif
}

/* Exact 16-lane subwarp reductions: butterfly within each half-warp independently.
 * Never use half-masked redux.sync here; it serializes with WARPSYNC.EXCLUSIVE on Ampere. */
__device__ __forceinline__ uint32_t redux_sync_max_u32_subwarp16(uint32_t v) {
    uint32_t o;
    o = __shfl_xor_sync(0xffffffffu, v, 8, 16); v = v > o ? v : o;
    o = __shfl_xor_sync(0xffffffffu, v, 4, 16); v = v > o ? v : o;
    o = __shfl_xor_sync(0xffffffffu, v, 2, 16); v = v > o ? v : o;
    o = __shfl_xor_sync(0xffffffffu, v, 1, 16); v = v > o ? v : o;
    return v;
}

__device__ __forceinline__ int32_t redux_sync_add_s32_subwarp16(int32_t v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 4, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 16);
    return v;
}

#if ULT_HAS_CP_ASYNC
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr)
                 : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_l2_256(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr)
                 : "memory");
}

__device__ __forceinline__ void cp_async_ca_16_l2_256(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    static_assert(N >= 0 && N <= 7, "cp.async.wait_group count must be in [0, 7]");
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}
#endif /* ULT_HAS_CP_ASYNC */

#if ULT_HAS_AMPERE_MMA
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&dst)[4], const void* smem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&dst)[4], const void* smem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const int32_t (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}

__device__ __forceinline__ void mma_m16n8k16_s8(
    int32_t (&d)[4],
    const uint32_t (&a)[2],
    const uint32_t (&b)[1],
    const int32_t (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5}, "
        "{%6}, "
        "{%7, %8, %9, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]),
          "r"(b[0]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ void mma_m16n8k8_f16(
    float (&d)[4],
    const uint32_t (&a)[2],
    const uint32_t (&b)[1],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5}, "
        "{%6}, "
        "{%7, %8, %9, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]),
          "r"(b[0]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}
#endif /* ULT_HAS_AMPERE_MMA */

__device__ __forceinline__ uint4 ldg_u4(const void* ptr) {
    uint4 val;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint4 ldg_u4_cs(const void* ptr) {
    uint4 val;
    asm("ld.global.cs.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint2 ldg_u2_cs(const void* ptr) {
    uint2 val;
    asm("ld.global.cs.nc.v2.u32 {%0, %1}, [%2];"
        : "=r"(val.x), "=r"(val.y)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint32_t ldg_u32_cs(const void* ptr) {
    uint32_t val;
    asm("ld.global.cs.nc.u32 %0, [%1];"
        : "=r"(val)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint4 ldg_u4_l1_noalloc(const void* ptr) {
#if ULT_HAS_AMPERE_MMA
    uint4 val;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr));
    return val;
#else
    return ldg_u4(ptr);
#endif
}

/* Acquire-ordered GPU-scope load for lock-free atomic ticket grid barrier (sm_70+). */
__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
#if ULT_HAS_SCOPED_ATOMICS
    uint32_t val;
    asm volatile("ld.global.acquire.gpu.u32 %0, [%1];"
                 : "=r"(val)
                 : "l"(ptr)
                 : "memory");
    return val;
#else
    uint32_t val = atomicAdd(const_cast<uint32_t*>(ptr), 0u);
    __threadfence();
    return val;
#endif
}

/* Release-ordered GPU-scope store for lock-free grid barrier (sm_70+). */
__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t val) {
#if ULT_HAS_SCOPED_ATOMICS
    asm volatile("st.global.release.gpu.u32 [%0], %1;"
                 :
                 : "l"(ptr), "r"(val)
                 : "memory");
#else
    __threadfence();
    atomicExch(ptr, val);
#endif
}

/* Release-ordered GPU-scope atomic increment for ticket grid barrier (sm_70+). */
__device__ __forceinline__ uint32_t atom_add_release_gpu_u32(uint32_t* ptr, uint32_t inc) {
#if ULT_HAS_SCOPED_ATOMICS
    uint32_t old;
    asm volatile("atom.global.release.gpu.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(ptr), "r"(inc)
                 : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(ptr, inc);
#endif
}

/* Acquire-Release GPU-scope atomic increment for sense-reversing grid barriers (sm_70+).
 * Guarantees the last arriver acquires all prior CTA writes before flipping sense. */
__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu_u32(uint32_t* ptr, uint32_t inc) {
#if ULT_HAS_SCOPED_ATOMICS
    uint32_t old;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(ptr), "r"(inc)
                 : "memory");
    return old;
#else
    __threadfence();
    uint32_t old = atomicAdd(ptr, inc);
    __threadfence();
    return old;
#endif
}

/* Wave 38: Inline PTX warp-butterfly shuffles (avoids __shfl_xor_sync CALL trampolines). */
__device__ __forceinline__ float shfl_xor_sync_f32(uint32_t mask, float val, int lane_mask) {
    float out;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, %3;"
                 : "=f"(out) : "f"(val), "r"(lane_mask), "r"(mask));
    return out;
}

__device__ __forceinline__ int32_t shfl_xor_sync_s32(uint32_t mask, int32_t val, int lane_mask) {
    int32_t out;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, %3;"
                 : "=r"(out) : "r"(val), "r"(lane_mask), "r"(mask));
    return out;
}

__device__ __forceinline__ uint32_t shfl_xor_sync_u32(uint32_t mask, uint32_t val, int lane_mask) {
    uint32_t out;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, %3;"
                 : "=r"(out) : "r"(val), "r"(lane_mask), "r"(mask));
    return out;
}

template <int Tag>
inline cudaError_t enable_max_smem_carveout_once(const void* fn, int bytes) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return cudaSuccess;
    }
    const ult::DeviceCaps& caps = ult::query_device_caps(dev);
    if (bytes > 49152 && caps.max_smem_per_block_optin < bytes) {
        return cudaSuccess;
    }
    thread_local int cached_dev = -1;
    if (dev != cached_dev) {
        cached_dev = dev;
        if (bytes > 49152) {
            cudaError_t err = cudaFuncSetAttribute(
                fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            if (err != cudaSuccess) return err;
        }
        (void)cudaFuncSetAttribute(
            fn, cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
    }
    return cudaSuccess;
}

#endif /* defined(__CUDACC__) */

} /* namespace ptx */
} /* namespace ult */

#endif /* ULT_CORE_ULT_PTX_CUH */
