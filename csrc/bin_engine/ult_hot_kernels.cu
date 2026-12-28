#include <cstdint>

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/core/ult_types.h"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/w4a16_lop3.cuh"

/* =========================================================================
 * Standalone raw sm_86 CUBIN ELF machine-code kernels (ZERO cudart linkage!)
 * Loaded directly from .rdata via cuModuleLoadDataEx (nvcuda.dll Driver API).
 * ========================================================================= */

namespace {

constexpr int kHotWarps = 4;
constexpr int kHotThreads = kHotWarps * 32;
constexpr int kHotTileG128 = 16;
constexpr int kHotTileWords = kHotTileG128 * 16;

__device__ __forceinline__ void stage_x_tile(
    uint4*          __restrict__ s_xh2,
    float*          __restrict__ s_xsum,
    const uint16_t* __restrict__ x_bf16,
    int                          g_base,
    int                          tile_words,
    int                          tid
) {
    for (int w_base = 0; w_base < tile_words; w_base += kHotThreads) {
        const int  w_idx = w_base + tid;
        const bool valid = (w_idx < tile_words);
        float local_sum = 0.0f;
        if (valid) {
            const int64_t x_off = (static_cast<int64_t>(g_base) << 7) + static_cast<int64_t>(w_idx << 3);
            const uint4 xv = ult::ptx::ldg_u4(x_bf16 + x_off);
            const float x0 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu)));
            const float x1 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.x >> 16)));
            const float x2 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu)));
            const float x3 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.y >> 16)));
            const float x4 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.z & 0xFFFFu)));
            const float x5 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.z >> 16)));
            const float x6 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.w & 0xFFFFu)));
            const float x7 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(xv.w >> 16)));

            uint4 xh2;
            xh2.x = ult::quant::pack_f32_to_h2(x0, x4);
            xh2.y = ult::quant::pack_f32_to_h2(x1, x5);
            xh2.z = ult::quant::pack_f32_to_h2(x2, x6);
            xh2.w = ult::quant::pack_f32_to_h2(x3, x7);
            s_xh2[w_idx] = xh2;
            local_sum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        }
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 8, 16);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 4, 16);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 2, 16);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 1, 16);
        if (valid && ((w_idx & 15) == 0)) {
            s_xsum[w_idx >> 4] = local_sum;
        }
    }
}

} /* namespace */

extern "C" __global__ __launch_bounds__(kHotThreads, 8)
void ult_cubin_w4a16_gemv_bf16(
    const uint32_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_scales_bf16,
    const uint16_t* __restrict__ w_zeros_bf16,
    const uint16_t* __restrict__ x_bf16,
    uint16_t*       __restrict__ out_bf16,
    int                          out_features,
    int                          in_features,
    int                          apply_silu
) {
    __shared__ uint4 s_xh2[kHotTileWords];
    __shared__ float s_xsum[kHotTileG128];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kHotWarps + warp_id;

    const int n_g128         = in_features >> 7;
    const int row_words      = in_features >> 3;
    const int64_t row_w_off  = static_cast<int64_t>(row) * static_cast<int64_t>(row_words);
    const int64_t row_sc_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_g128);

    float acc = 0.0f;
    for (int g_base = 0; g_base < n_g128; g_base += kHotTileG128) {
        const int tile_g     = ((n_g128 - g_base) < kHotTileG128) ? (n_g128 - g_base) : kHotTileG128;
        const int tile_words = tile_g * 16;
        stage_x_tile(s_xh2, s_xsum, x_bf16, g_base, tile_words, tid);
        __syncthreads();

        if (row < out_features) {
            const int g_in_step = lane >> 2;
            const int q4_lane   = lane & 3;
            for (int gl = g_in_step; gl < tile_g; gl += 8) {
                const int g_idx = g_base + gl;
                const uint32_t* w_ptr = w_q4 + row_w_off + (static_cast<int64_t>(g_idx) << 4) + (q4_lane << 2);
                const uint4* x_ptr = s_xh2 + (gl << 4) + (q4_lane << 2);
                const uint4 w4 = ult::ptx::ldg_u4(w_ptr);
#if ULT_HAS_FAST_FP16_MATH
                uint32_t acc_h2 = 0u;
                acc_h2 = ult::quant::dot_word8_lop3_h2(w4.x, x_ptr[0], acc_h2);
                acc_h2 = ult::quant::dot_word8_lop3_h2(w4.y, x_ptr[1], acc_h2);
                acc_h2 = ult::quant::dot_word8_lop3_h2(w4.z, x_ptr[2], acc_h2);
                acc_h2 = ult::quant::dot_word8_lop3_h2(w4.w, x_ptr[3], acc_h2);
                const float dot_centered = ult::quant::h2_sum_to_f32(acc_h2);
#else
                float dot_f = 0.0f;
                dot_f = ult::quant::dot_word8_lop3_f32(w4.x, x_ptr[0], dot_f);
                dot_f = ult::quant::dot_word8_lop3_f32(w4.y, x_ptr[1], dot_f);
                dot_f = ult::quant::dot_word8_lop3_f32(w4.z, x_ptr[2], dot_f);
                dot_f = ult::quant::dot_word8_lop3_f32(w4.w, x_ptr[3], dot_f);
                const float dot_centered = dot_f;
#endif
                const float sc = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_scales_bf16 + row_sc_off + g_idx)));
                if (q4_lane == 0) {
                    const float zr = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_zeros_bf16 + row_sc_off + g_idx)));
                    acc += sc * fmaf(8.0f - zr, s_xsum[gl], dot_centered);
                } else {
                    acc = fmaf(sc, dot_centered, acc);
                }
            }
        }
        __syncthreads();
    }

    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16((apply_silu != 0) ? ult::silu_exact(sum) : sum);
    }
}

extern "C" __global__ __launch_bounds__(kHotThreads, 8)
void ult_cubin_w4a16_swiglu_bf16(
    const uint32_t* __restrict__ w_gate_q4,
    const uint16_t* __restrict__ w_gate_scales_bf16,
    const uint16_t* __restrict__ w_gate_zeros_bf16,
    const uint32_t* __restrict__ w_up_q4,
    const uint16_t* __restrict__ w_up_scales_bf16,
    const uint16_t* __restrict__ w_up_zeros_bf16,
    const uint16_t* __restrict__ x_bf16,
    uint16_t*       __restrict__ out_bf16,
    int                          out_features,
    int                          in_features
) {
    __shared__ uint4 s_xh2[kHotTileWords];
    __shared__ float s_xsum[kHotTileG128];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kHotWarps + warp_id;

    const int n_g128         = in_features >> 7;
    const int row_words      = in_features >> 3;
    const int64_t row_w_off  = static_cast<int64_t>(row) * static_cast<int64_t>(row_words);
    const int64_t row_sc_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_g128);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int g_base = 0; g_base < n_g128; g_base += kHotTileG128) {
        const int tile_g     = ((n_g128 - g_base) < kHotTileG128) ? (n_g128 - g_base) : kHotTileG128;
        const int tile_words = tile_g * 16;
        stage_x_tile(s_xh2, s_xsum, x_bf16, g_base, tile_words, tid);
        __syncthreads();

        if (row < out_features) {
            const int g_in_step = lane >> 2;
            const int q4_lane   = lane & 3;
            for (int gl = g_in_step; gl < tile_g; gl += 8) {
                const int g_idx = g_base + gl;
                const int64_t w_off = row_w_off + (static_cast<int64_t>(g_idx) << 4) + (q4_lane << 2);
                const uint4* x_ptr = s_xh2 + (gl << 4) + (q4_lane << 2);
                const uint4 x0 = x_ptr[0], x1 = x_ptr[1], x2 = x_ptr[2], x3 = x_ptr[3];
                const uint4 wg = ult::ptx::ldg_u4(w_gate_q4 + w_off);
                const uint4 wu = ult::ptx::ldg_u4(w_up_q4 + w_off);

#if ULT_HAS_FAST_FP16_MATH
                uint32_t g_h2 = 0u;
                g_h2 = ult::quant::dot_word8_lop3_h2(wg.x, x0, g_h2);
                g_h2 = ult::quant::dot_word8_lop3_h2(wg.y, x1, g_h2);
                g_h2 = ult::quant::dot_word8_lop3_h2(wg.z, x2, g_h2);
                g_h2 = ult::quant::dot_word8_lop3_h2(wg.w, x3, g_h2);

                uint32_t u_h2 = 0u;
                u_h2 = ult::quant::dot_word8_lop3_h2(wu.x, x0, u_h2);
                u_h2 = ult::quant::dot_word8_lop3_h2(wu.y, x1, u_h2);
                u_h2 = ult::quant::dot_word8_lop3_h2(wu.z, x2, u_h2);
                u_h2 = ult::quant::dot_word8_lop3_h2(wu.w, x3, u_h2);
                const float g_dot = ult::quant::h2_sum_to_f32(g_h2);
                const float u_dot = ult::quant::h2_sum_to_f32(u_h2);
#else
                float g_f = 0.0f;
                g_f = ult::quant::dot_word8_lop3_f32(wg.x, x0, g_f);
                g_f = ult::quant::dot_word8_lop3_f32(wg.y, x1, g_f);
                g_f = ult::quant::dot_word8_lop3_f32(wg.z, x2, g_f);
                g_f = ult::quant::dot_word8_lop3_f32(wg.w, x3, g_f);
                float u_f = 0.0f;
                u_f = ult::quant::dot_word8_lop3_f32(wu.x, x0, u_f);
                u_f = ult::quant::dot_word8_lop3_f32(wu.y, x1, u_f);
                u_f = ult::quant::dot_word8_lop3_f32(wu.z, x2, u_f);
                u_f = ult::quant::dot_word8_lop3_f32(wu.w, x3, u_f);
                const float g_dot = g_f;
                const float u_dot = u_f;
#endif
                const float g_sc = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_gate_scales_bf16 + row_sc_off + g_idx)));
                const float u_sc = ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_up_scales_bf16 + row_sc_off + g_idx)));
                if (q4_lane == 0) {
                    const float xs = s_xsum[gl];
                    g_acc += g_sc * fmaf(8.0f - ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_gate_zeros_bf16 + row_sc_off + g_idx))), xs, g_dot);
                    u_acc += u_sc * fmaf(8.0f - ult::finite_or_zero(ult::bf16_to_f32(__ldg(w_up_zeros_bf16 + row_sc_off + g_idx))), xs, u_dot);
                } else {
                    g_acc = fmaf(g_sc, g_dot, g_acc);
                    u_acc = fmaf(u_sc, u_dot, u_acc);
                }
            }
        }
        __syncthreads();
    }

    const float g_sum = ult::warp_reduce_sum(g_acc);
    const float u_sum = ult::warp_reduce_sum(u_acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(ult::silu_exact(g_sum) * u_sum);
    }
}

__device__ __forceinline__ float q4k_chunk64_dot(
    const BlockQ4_K* __restrict__ blk,
    int                           c,
    const BlockQ8_1* __restrict__ bq0,
    const BlockQ8_1* __restrict__ bq1
) {
    float d = 0.0f, dmin = 0.0f;
    uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
    ult::quant::q4k_load_header_u4_cs(blk, d, dmin, d03, m03, d47, m47);
    const int shift0 = (c & 1) * 16;
    const int shift1 = shift0 + 8;
    const uint32_t d_pack = (c < 2) ? d03 : d47;
    const uint32_t m_pack = (c < 2) ? m03 : m47;
    const float sc0 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift0);
    const float sc1 = ult::quant::q4k_u8_to_f32_shift(d_pack, shift1);
    const float mn0 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift0);
    const float mn1 = ult::quant::q4k_u8_to_f32_shift(m_pack, shift1);

    const uint8_t* qs_ptr = blk->qs + c * 32;
    const uint4 v0 = ult::quant::ldg_u4_cs_exact(qs_ptr);
    const uint4 v1 = ult::quant::ldg_u4_cs_exact(qs_ptr + 16);
    const int32_t* x0 = reinterpret_cast<const int32_t*>(bq0->qs);
    const int32_t* x1 = reinterpret_cast<const int32_t*>(bq1->qs);
    const uint32_t q0[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
    int32_t dot0 = 0;
    int32_t dot1 = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        dot0 = ult::quant::dp4a(static_cast<int32_t>(q0[k] & 0x0F0F0F0Fu), x0[k], dot0);
        dot1 = ult::quant::dp4a(static_cast<int32_t>((q0[k] >> 4) & 0x0F0F0F0Fu), x1[k], dot1);
    }
    const float dx0 = ult::f16_to_f32(bq0->d_f16);
    const float sx0 = ult::f16_to_f32(bq0->s_f16);
    const float dx1 = ult::f16_to_f32(bq1->d_f16);
    const float sx1 = ult::f16_to_f32(bq1->s_f16);
    const float sum_d = fmaf(sc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dot0),
                             sc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dot1));
    const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
    return fmaf(d, sum_d, -dmin * sum_m);
}

extern "C" __global__ __launch_bounds__(kHotThreads, 6)
void ult_cubin_q4k_gemv_bf16(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks
) {
    constexpr int kChunkBlks = 16; /* 128 Q8_1 blocks = 4608 B shared */
    constexpr int kWordsPerQ8 = static_cast<int>(sizeof(BlockQ8_1) / sizeof(uint32_t));
    static_assert(sizeof(BlockQ8_1) % sizeof(uint32_t) == 0, "BlockQ8_1 must be uint32-copyable");
    __shared__ __align__(16) BlockQ8_1 s_q8[kChunkBlks * 8];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kHotWarps + warp_id;
    const bool valid_row = (row < out_features);
    const int b_lane = lane >> 2;
    const int c      = lane & 3;
    const BlockQ4_K* row_w = weights + static_cast<size_t>(valid_row ? row : 0) *
                                      static_cast<size_t>(n_blocks);
    float acc = 0.0f;
    for (int b_base = 0; b_base < n_blocks; b_base += kChunkBlks) {
        const int rem = n_blocks - b_base;
        const int chunk_blks = (rem < kChunkBlks) ? rem : kChunkBlks;
        const int n_q8 = chunk_blks << 3;
        const int n_words = n_q8 * kWordsPerQ8;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(activations + (b_base << 3));
        uint32_t* dst = reinterpret_cast<uint32_t*>(s_q8);
        for (int i = tid; i < n_words; i += kHotThreads) {
            dst[i] = __ldg(src + i);
        }
        __syncthreads();
        if (valid_row) {
            for (int b = b_lane; b < chunk_blks; b += 8) {
                const BlockQ8_1* bq0 = s_q8 + ((b << 3) + (2 * c));
                acc += q4k_chunk64_dot(row_w + b_base + b, c, bq0, bq0 + 1);
            }
        }
        __syncthreads();
    }
    acc = ult::warp_reduce_sum(acc);
    if (lane == 0 && valid_row) {
        out_bf16[row] = ult::f32_to_bf16(acc);
    }
}

extern "C" __global__ __launch_bounds__(128, 8)
void ult_cubin_stream_read_u4(
    const uint4* __restrict__ src,
    uint4*       __restrict__ sink,
    int                       n_vec16
) {
    const int tid = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 128;
    uint32_t acc = 0u;
    for (int i = tid; i < n_vec16; i += stride) {
        const uint4 v = ult::ptx::ldg_u4(src + i);
        acc ^= (v.x ^ v.y ^ v.z ^ v.w);
    }
    if (acc == 0xDEADBEEFu && tid == 0) {
        sink[0] = make_uint4(acc, 0u, 0u, 0u);
    }
}
