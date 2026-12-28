#ifndef ULT_QUANT_SM61_DP4A_MMQ_CUH
#define ULT_QUANT_SM61_DP4A_MMQ_CUH

/* Register-tiled DP4A MMQ building blocks for Pascal sm_61 prefill.
 *
 * Tile geometry: BM=64 (or 32), BN=64, BK=64 (2 x BlockQ8_1 sub-blocks),
 * 256 threads (BM=64) / 128 threads (BM=32), TM=4 x TN=4 per thread.
 *
 * SMEM layout is transposed [k_word][row] with a +4 int32 row pad so
 * LDS.128 on 4 consecutive rows/cols is bank-friendly and 16B-aligned.
 * Single stage = 11,264 B; double-buffered = 22,528 B (<= 24 KiB/CTA).
 *
 * No cp.async / HMMA / IMMA / FP16x2 / tanh.approx / redux.sync here.
 * All fp16 conversions are scalar IEEE helpers (zero --use_fast_math).
 * Q6_K_SoA keeps its exact 16-weight scale granularity (4 scales per BK=64).
 */

#include <stdint.h>
#include <stddef.h>

#include "ult/core/ult_platform.h"
#include "ult/core/ult_types.h"
#include "ult/core/ult_math.cuh"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/q8_1.cuh"

#if defined(__CUDACC__)

namespace ult {
namespace quant {

constexpr int kMmqBN        = 64;
constexpr int kMmqBK        = 64;
constexpr int kMmqKWords    = 16;   /* BK/4 int32 words */
constexpr int kMmqRowStride = 68;   /* 64 rows + 4 pad (16B aligned) */

struct alignas(16) SmemMmqA {
    int32_t qs[kMmqKWords][kMmqRowStride]; /* qs[k_word][row] */
    float   d[64][2];                      /* per-row BlockQ8_1 d (sub-block 0/1) */
    float   s[64][2];                      /* per-row BlockQ8_1 s (d * sum_q8) */
};

struct alignas(16) SmemMmqB {
    int32_t qs[kMmqKWords][kMmqRowStride]; /* qs[k_word][col], unpacked int8x4 */
    float   sc[64][4];                     /* pre-multiplied scales (4 x 16w for Q6, 2 x 32w for Q4) */
    float   mn[64][2];                     /* pre-multiplied -dmin*mn (Q4_K only) */
};

static_assert(sizeof(SmemMmqA) <= 6144, "SmemMmqA budget");
static_assert(sizeof(SmemMmqB) <= 6144, "SmemMmqB budget");
static_assert((sizeof(SmemMmqA) + sizeof(SmemMmqB)) * 2 <= 24576, "double-buffer SMEM budget");

/* Safe 16-bit global load for possibly-odd-aligned pointers. */
__device__ __forceinline__ uint16_t mmq_ldg_u16(const void* ptr) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if ((addr & 1u) == 0u) {
        return __ldg(static_cast<const uint16_t*>(ptr));
    }
    const uint8_t* b = static_cast<const uint8_t*>(ptr);
    return static_cast<uint16_t>(__ldg(b + 0)) |
           static_cast<uint16_t>(static_cast<uint16_t>(__ldg(b + 1)) << 8);
}

/* Safe 16B global load for arbitrary alignment (4B / byte fallback). */
__device__ __forceinline__ uint4 mmq_ldg_u4(const void* ptr) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if ((addr & 15u) == 0u) {
        return ult::ptx::ldg_u4(ptr);
    }
    if ((addr & 3u) == 0u) {
        const uint32_t* q = static_cast<const uint32_t*>(ptr);
        return make_uint4(__ldg(q + 0), __ldg(q + 1), __ldg(q + 2), __ldg(q + 3));
    }
    const uint8_t* b = static_cast<const uint8_t*>(ptr);
    auto rd32 = [&](int off) -> uint32_t {
        return static_cast<uint32_t>(__ldg(b + off + 0)) |
               (static_cast<uint32_t>(__ldg(b + off + 1)) << 8) |
               (static_cast<uint32_t>(__ldg(b + off + 2)) << 16) |
               (static_cast<uint32_t>(__ldg(b + off + 3)) << 24);
    };
    return make_uint4(rd32(0), rd32(4), rd32(8), rd32(12));
}

/* Pascal ptxas guard: pack BlockQ8_1 header into ONE aligned 32-bit store. */
__device__ __forceinline__ uint32_t mmq_pack_q8_1_ds_u32(float d, float s) {
    return static_cast<uint32_t>(ult::f32_to_f16(d)) |
           (static_cast<uint32_t>(ult::f32_to_f16(s)) << 16);
}

/* 2D CTA swizzle for the 2 MiB Pascal L2: groups of group_n N-tiles are swept
 * across all M-tiles so A and the grouped B tiles stay L2-resident together. */
__device__ __forceinline__ void mmq_swizzle_tile_2d(
    int bx, int by, int n_tiles, int m_tiles, int group_n,
    int& n_tile, int& m_tile
) {
    const int gid = bx + n_tiles * by;
    const int group_span = group_n * m_tiles;
    const int g = gid / group_span;
    const int rem = gid - g * group_span;
    const int n0 = g * group_n;
    int nc = n_tiles - n0;
    if (nc > group_n) nc = group_n;
    if (nc < 1) nc = 1;
    m_tile = rem / nc;
    n_tile = n0 + (rem - m_tile * nc);
}

/* -------------------------------------------------------------------------
 * Cooperative A loader: [BM, 64] BlockQ8_1 -> SmemMmqA (transposed).
 * Threads: BM*4 (256 for BM=64, 128 for BM=32); 4 threads per row.
 * ------------------------------------------------------------------------- */
template <int BM>
__device__ __forceinline__ void mmq_load_a_q8_64x64(
    SmemMmqA&                     sm,
    const BlockQ8_1* __restrict__ activations,
    int                           m_base,
    int                           kb,
    int                           M,
    int                           n_q8,
    int                           tid
) {
    const int row = tid >> 2;
    if (row >= BM) return;
    const int lane  = tid & 3;
    const int block = lane >> 1; /* 0/1: which BlockQ8_1 within BK=64 */
    const int chunk = lane & 1;  /* 0/1: which 4 int32 words of the 8 */
    const int gm    = m_base + row;
    const int kbase = block * 8 + chunk * 4;

    int32_t vals[4] = {0, 0, 0, 0};
    if (gm < M) {
        const BlockQ8_1* src = activations + static_cast<int64_t>(gm) * n_q8 + (kb * 2 + block);
        const int32_t* qsrc = reinterpret_cast<const int32_t*>(src->qs) + chunk * 4;
        const uint4 u = mmq_ldg_u4(qsrc);
        vals[0] = static_cast<int32_t>(u.x);
        vals[1] = static_cast<int32_t>(u.y);
        vals[2] = static_cast<int32_t>(u.z);
        vals[3] = static_cast<int32_t>(u.w);
        if (chunk == 0) {
            sm.d[row][block] = ult::f16_to_f32(mmq_ldg_u16(&src->d_f16));
            sm.s[row][block] = ult::f16_to_f32(mmq_ldg_u16(&src->s_f16));
        }
    } else if (chunk == 0) {
        sm.d[row][block] = 0.0f;
        sm.s[row][block] = 0.0f;
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        sm.qs[kbase + t][row] = vals[t];
    }
}

/* -------------------------------------------------------------------------
 * Cooperative B loader (Q4_K): [64 cols, BK=64] -> SmemMmqB.
 * BK=64 maps to one 64-weight chunk c=kb&3 of a 256-weight BlockQ4_K.
 * ------------------------------------------------------------------------- */
__device__ __forceinline__ void mmq_load_b_q4k_64x64(
    SmemMmqB&                      sm,
    const BlockQ4_K* __restrict__ weights,
    int                            n_base,
    int                            N,
    int                            n_blocks,
    int                            kb,
    int                            tid,
    int                            nthreads
) {
    const int sb = kb >> 2;
    const int c  = kb & 3;
    for (int item = tid; item < 64 * 4; item += nthreads) {
        const int col  = item >> 2;
        const int lane = item & 3;
        const int gn   = n_base + col;
        if (lane < 2) {
            int32_t lo[4] = {0, 0, 0, 0};
            int32_t hi[4] = {0, 0, 0, 0};
            if (gn < N) {
                const BlockQ4_K* blk = weights + static_cast<int64_t>(gn) * n_blocks + sb;
                const uint4 u = mmq_ldg_u4(blk->qs + c * 32 + lane * 16);
                const uint32_t v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    lo[t] = static_cast<int32_t>(v[t] & 0x0F0F0F0Fu);
                    hi[t] = static_cast<int32_t>((v[t] >> 4) & 0x0F0F0F0Fu);
                }
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int k = lane * 4 + t;
                sm.qs[k][col]     = lo[t];
                sm.qs[8 + k][col] = hi[t];
            }
        } else if (lane == 2) {
            float sc0 = 0.0f, sc1 = 0.0f, mn0 = 0.0f, mn1 = 0.0f;
            if (gn < N) {
                const BlockQ4_K* blk = weights + static_cast<int64_t>(gn) * n_blocks + sb;
                const uint4 hdr = mmq_ldg_u4(blk);
                const float d    = ult::f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
                const float dmin = ult::f16_to_f32(static_cast<uint16_t>(hdr.x >> 16));
                const uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
                const uint32_t d03 = s0 & 0x3F3F3F3Fu;
                const uint32_t m03 = s1 & 0x3F3F3F3Fu;
                const uint32_t d47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
                const uint32_t m47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
                const uint32_t dp = (c < 2) ? d03 : d47;
                const uint32_t mp = (c < 2) ? m03 : m47;
                const int sh = (c & 1) * 16;
                sc0 = d * q4k_u8_to_f32_shift(dp, sh);
                sc1 = d * q4k_u8_to_f32_shift(dp, sh + 8);
                mn0 = -dmin * q4k_u8_to_f32_shift(mp, sh);
                mn1 = -dmin * q4k_u8_to_f32_shift(mp, sh + 8);
            }
            sm.sc[col][0] = sc0;
            sm.sc[col][1] = sc1;
            sm.mn[col][0] = mn0;
            sm.mn[col][1] = mn1;
        }
    }
}

/* -------------------------------------------------------------------------
 * Cooperative B loader (Q6_K_SoA): [64 cols, BK=64] -> SmemMmqB.
 * BK=64 contains 4 x 16-weight sub-blocks; each lane unpacks one sub-block
 * with its own signed int8 scale (pre-multiplied by super-block d).
 * ------------------------------------------------------------------------- */
__device__ __forceinline__ void mmq_load_b_q6k_soa_64x64(
    SmemMmqB&                      sm,
    const uint8_t* __restrict__    weights_soa,
    size_t                         row_stride,
    int                            n_base,
    int                            N,
    int                            n_blocks,
    int                            kb,
    int                            tid,
    int                            nthreads
) {
    const int sb = kb >> 2;
    const int c  = kb & 3;
    for (int item = tid; item < 64 * 4; item += nthreads) {
        const int col  = item >> 2;
        const int lane = item & 3; /* local 16-weight sub-block index 0..3 */
        const int gn   = n_base + col;
        int32_t words[4] = {0, 0, 0, 0};
        float sc_eff = 0.0f;
        if (gn < N) {
            const uint8_t* rp = weights_soa + static_cast<size_t>(gn) * row_stride;
            const int s_global = c * 4 + lane; /* 0..15 within super-block */
            const int n_half = s_global >> 3;
            const int ab = s_global >> 1;      /* 32-weight activation block 0..7 */
            const int d_dot = ab & 3;
            const int h = s_global & 1;
            const int ql_off = n_half * 64 + h * 16 + ((d_dot & 1) ? 32 : 0);
            const int qh_off = n_half * 32 + h * 16;
            const uint4 ql = mmq_ldg_u4(rp + static_cast<size_t>(sb) * 128u + ql_off);
            const uint4 qh = mmq_ldg_u4(rp + static_cast<size_t>(n_blocks) * 128u +
                                        static_cast<size_t>(sb) * 64u + qh_off);
            const uint32_t qlv[4] = {ql.x, ql.y, ql.z, ql.w};
            const uint32_t qhv[4] = {qh.x, qh.y, qh.z, qh.w};
            const bool high_nib = (d_dot >= 2);
            const int qsh = 2 * d_dot;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t nib = high_nib ? ((qlv[t] >> 4) & 0x0F0F0F0Fu)
                                              : (qlv[t] & 0x0F0F0F0Fu);
                const uint32_t hi2 = (qhv[t] >> qsh) & 0x03030303u;
                const uint32_t w = nib | (hi2 << 4);
                words[t] = q6_sub32_i8x4(w);
            }
            const int8_t sc8 = __ldg(reinterpret_cast<const int8_t*>(
                rp + static_cast<size_t>(n_blocks) * 192u + static_cast<size_t>(kb) * 4u + lane));
            const uint16_t d_bits = mmq_ldg_u16(
                rp + static_cast<size_t>(n_blocks) * 208u + static_cast<size_t>(sb) * 2u);
            sc_eff = ult::f16_to_f32(d_bits) * static_cast<float>(sc8);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            sm.qs[lane * 4 + t][col] = words[t];
        }
        sm.sc[col][lane] = sc_eff;
    }
}

/* -------------------------------------------------------------------------
 * Outer-product DP4A micro-kernels: TM=4 rows x TN=4 cols per thread.
 * ------------------------------------------------------------------------- */
template <int BM>
__device__ __forceinline__ void mmq_compute_q4k_tile(
    const SmemMmqA& a,
    const SmemMmqB& b,
    float           acc[4][4],
    int             tid
) {
    const int tm = tid >> 4; /* 0 .. BM/4-1 */
    const int tn = tid & 15; /* 0..15 */
    const int r0 = tm * 4;
    const int c0 = tn * 4;

#pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
        int32_t idot[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) idot[i][j] = 0;

#pragma unroll 2
        for (int k4 = 0; k4 < 8; ++k4) {
            const int k = sb * 8 + k4;
            const uint4 av = *reinterpret_cast<const uint4*>(&a.qs[k][r0]);
            const uint4 bv = *reinterpret_cast<const uint4*>(&b.qs[k][c0]);
            const int32_t a0 = static_cast<int32_t>(av.x);
            const int32_t a1 = static_cast<int32_t>(av.y);
            const int32_t a2 = static_cast<int32_t>(av.z);
            const int32_t a3 = static_cast<int32_t>(av.w);
            const int32_t b0 = static_cast<int32_t>(bv.x);
            const int32_t b1 = static_cast<int32_t>(bv.y);
            const int32_t b2 = static_cast<int32_t>(bv.z);
            const int32_t b3 = static_cast<int32_t>(bv.w);
            idot[0][0] = dp4a(a0, b0, idot[0][0]);
            idot[0][1] = dp4a(a0, b1, idot[0][1]);
            idot[0][2] = dp4a(a0, b2, idot[0][2]);
            idot[0][3] = dp4a(a0, b3, idot[0][3]);
            idot[1][0] = dp4a(a1, b0, idot[1][0]);
            idot[1][1] = dp4a(a1, b1, idot[1][1]);
            idot[1][2] = dp4a(a1, b2, idot[1][2]);
            idot[1][3] = dp4a(a1, b3, idot[1][3]);
            idot[2][0] = dp4a(a2, b0, idot[2][0]);
            idot[2][1] = dp4a(a2, b1, idot[2][1]);
            idot[2][2] = dp4a(a2, b2, idot[2][2]);
            idot[2][3] = dp4a(a2, b3, idot[2][3]);
            idot[3][0] = dp4a(a3, b0, idot[3][0]);
            idot[3][1] = dp4a(a3, b1, idot[3][1]);
            idot[3][2] = dp4a(a3, b2, idot[3][2]);
            idot[3][3] = dp4a(a3, b3, idot[3][3]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float da = a.d[r0 + i][sb];
            const float sa = a.s[r0 + i][sb];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float scb = b.sc[c0 + j][sb];
                const float mnb = b.mn[c0 + j][sb];
                acc[i][j] = fmaf(scb * da, q4k_i32_to_f32_magic(idot[i][j]), acc[i][j]);
                acc[i][j] = fmaf(mnb, sa, acc[i][j]);
            }
        }
    }
}

template <int BM>
__device__ __forceinline__ void mmq_compute_q6k_tile(
    const SmemMmqA& a,
    const SmemMmqB& b,
    float           acc[4][4],
    int             tid
) {
    const int tm = tid >> 4;
    const int tn = tid & 15;
    const int r0 = tm * 4;
    const int c0 = tn * 4;

#pragma unroll
    for (int s16 = 0; s16 < 4; ++s16) {
        int32_t idot[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) idot[i][j] = 0;

        for (int k4 = 0; k4 < 4; ++k4) {
            const int k = s16 * 4 + k4;
            const uint4 av = *reinterpret_cast<const uint4*>(&a.qs[k][r0]);
            const uint4 bv = *reinterpret_cast<const uint4*>(&b.qs[k][c0]);
            const int32_t a0 = static_cast<int32_t>(av.x);
            const int32_t a1 = static_cast<int32_t>(av.y);
            const int32_t a2 = static_cast<int32_t>(av.z);
            const int32_t a3 = static_cast<int32_t>(av.w);
            const int32_t b0 = static_cast<int32_t>(bv.x);
            const int32_t b1 = static_cast<int32_t>(bv.y);
            const int32_t b2 = static_cast<int32_t>(bv.z);
            const int32_t b3 = static_cast<int32_t>(bv.w);
            idot[0][0] = dp4a(a0, b0, idot[0][0]);
            idot[0][1] = dp4a(a0, b1, idot[0][1]);
            idot[0][2] = dp4a(a0, b2, idot[0][2]);
            idot[0][3] = dp4a(a0, b3, idot[0][3]);
            idot[1][0] = dp4a(a1, b0, idot[1][0]);
            idot[1][1] = dp4a(a1, b1, idot[1][1]);
            idot[1][2] = dp4a(a1, b2, idot[1][2]);
            idot[1][3] = dp4a(a1, b3, idot[1][3]);
            idot[2][0] = dp4a(a2, b0, idot[2][0]);
            idot[2][1] = dp4a(a2, b1, idot[2][1]);
            idot[2][2] = dp4a(a2, b2, idot[2][2]);
            idot[2][3] = dp4a(a2, b3, idot[2][3]);
            idot[3][0] = dp4a(a3, b0, idot[3][0]);
            idot[3][1] = dp4a(a3, b1, idot[3][1]);
            idot[3][2] = dp4a(a3, b2, idot[3][2]);
            idot[3][3] = dp4a(a3, b3, idot[3][3]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float da = a.d[r0 + i][s16 >> 1];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float scb = b.sc[c0 + j][s16];
                acc[i][j] = fmaf(scb * da, q4k_i32_to_f32_magic(idot[i][j]), acc[i][j]);
            }
        }
    }
}

} /* namespace quant */
} /* namespace ult */

#endif /* __CUDACC__ */

#endif /* ULT_QUANT_SM61_DP4A_MMQ_CUH */
