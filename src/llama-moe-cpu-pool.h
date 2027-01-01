#pragma once

// The MoE cache's async CPU pass: one job (the whole FFN of a token's missed experts in one layer)
// and the spinning pool that runs it. In a header so bench/test code runs exactly this code.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define MOE_CPU_PAUSE() _mm_pause()
#if defined(__GNUC__) || defined(__clang__)
#define MOE_CPU_X86_DISPATCH 1  // target("avx2") functions, picked at run time
#endif
#else
#define MOE_CPU_PAUSE() std::this_thread::yield()
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <memory>
#include <unordered_map>

namespace moe_cpu {

// Bit-identical AVX2 version of quantize_row_q8_K_ref (ggml's x86 build uses the scalar reference,
// ~8.6 us for a 2560-wide row, all of it on the async pass's critical path). Same max-element rule
// (first element of the largest magnitude), same iscale = -127/max, and _mm256_round_ps rounds half to
// even exactly like nearest_int. Returns false where AVX2 is unavailable (the caller falls back).
#if defined(MOE_CPU_X86_DISPATCH)
__attribute__((target("avx2"))) inline void moe_quantize_row_q8_K_avx2(const float * x, void * vy, int64_t k) {
    constexpr int QK = 256;
    uint8_t * y = (uint8_t *) vy;
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int64_t ib = 0; ib < k / QK; ++ib, x += QK, y += 4 + QK + QK/16*2) {
        __m256 vmax = _mm256_setzero_ps();
        for (int j = 0; j < QK; j += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + j)));
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);
        float * d = (float *) y;
        int8_t * qs = (int8_t *) (y + 4);
        int16_t * bsums = (int16_t *) (y + 4 + QK);
        if (amax == 0.0f) {
            *d = 0.0f;
            memset(qs, 0, QK);
            memset(bsums, 0, QK/16*sizeof(int16_t)); // the reference leaves them; zero is what they sum to
            continue;
        }
        float max = 0.0f;
        const __m256 va = _mm256_set1_ps(amax);
        for (int j = 0; j < QK; j += 8) {
            const int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(x + j)), va, _CMP_EQ_OQ));
            if (msk) {
                max = x[j + __builtin_ctz(msk)];
                break;
            }
        }
        const float iscale = -127.f/max;
        const __m256 vs = _mm256_set1_ps(iscale);
        const __m256i v127 = _mm256_set1_epi32(127);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (int j = 0; j < QK; j += 32) {
            __m256i q[4];
            for (int t = 0; t < 4; ++t) {
                const __m256 v = _mm256_round_ps(_mm256_mul_ps(vs, _mm256_loadu_ps(x + j + 8*t)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                q[t] = _mm256_min_epi32(_mm256_cvtps_epi32(v), v127);
            }
            // bsums over 16 consecutive values: q[0]+q[1] and q[2]+q[3]
            for (int h = 0; h < 2; ++h) {
                const __m256i sum = _mm256_add_epi32(q[2*h], q[2*h + 1]);
                __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
                s4 = _mm_hadd_epi32(s4, s4);
                s4 = _mm_hadd_epi32(s4, s4);
                bsums[(j + 16*h)/16] = (int16_t) _mm_cvtsi128_si32(s4);
            }
            const __m256i p16 = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
            _mm256_storeu_si256((__m256i *) (qs + j), _mm256_permutevar8x32_epi32(p16, perm));
        }
        *d = 1/iscale;
    }
}
#endif

inline bool moe_quantize_row_q8_K(const float * x, void * vy, int64_t k) {
#if defined(MOE_CPU_X86_DISPATCH)
    static const bool avx2 = __builtin_cpu_supports("avx2");
    if (avx2 && k % 256 == 0) {
        moe_quantize_row_q8_K_avx2(x, vy, k);
        return true;
    }
#endif
    (void) x; (void) vy; (void) k;
    return false;
}

// MXFP4 weights x int8 activations for several activation vectors at once (the batched job), with AVX512-VNNI.
// ggml's x86 vec_dot for MXFP4 is AVX2, one row by one vector: it decodes the 4-bit values again for every
// vector. MEASURED (NemoChonk Nano, batched job, 44 threads): ~6 GMAC/s per core with it, compute-bound.
//
// Activations are Q8_0 values (quantized by ggml's from_float, so the int8 values and the scales are ggml's)
// in the q8p layout, made once per vector: [n int8][d: n/32 floats, each repeated 8 times][c: n/32 floats]
// with c_b = -12 d_b sum(q in block b). A weight block is s_b * k_i, k in kvalues_mxfp4 (-12..12), s_b the
// E8M0 scale halved; vpdpbusd needs unsigned x signed, so it multiplies u = k + 12 (0..24) and the
// sum over the block is s_b (d_b sum(u q) + c_b). Two blocks per zmm. Results differ from vec_dot only in
// the order of the float sums.
inline size_t moe_q8p_bytes(int64_t n) {
    const int64_t nb = n/32;
    return (size_t) ((n + nb*32 + nb*4 + 63)/64*64);
}

// block b of a q8p vector from a block_q8_0 (fp16 d, int8 qs[32])
inline void moe_q8p_block(const uint8_t * blk, int64_t n, int64_t b, uint8_t * dst) {
    ggml_fp16_t dh;
    memcpy(&dh, blk, sizeof(dh));
    const float d = ggml_fp16_to_fp32(dh);
    memcpy(dst + b*32, blk + 2, 32);
    int sum = 0;
    for (int i = 0; i < 32; ++i) {
        sum += (int8_t) blk[2 + i];
    }
    float * dexp = (float *) (dst + n) + (b/2)*16 + (b%2)*8;
    for (int i = 0; i < 8; ++i) {
        dexp[i] = d;
    }
    float * c = (float *) (dst + n + (n/32)*32);
    c[b] = -12.0f*d*(float) sum;
}

inline float moe_e8m0_half(uint8_t x) {  // = ggml_e8m0_to_fp32_half
    const uint32_t bits = x < 2 ? 0x00200000u << x : (uint32_t) (x - 1) << 23;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

// moe_e8m0_half as a table, for kernels that broadcast the scales from memory
struct moe_e8m0_table {
    float v[256];
    moe_e8m0_table() {
        for (int i = 0; i < 256; ++i) {
            v[i] = moe_e8m0_half((uint8_t) i);
        }
    }
};
inline const moe_e8m0_table moe_e8m0_tab;

#if defined(MOE_CPU_X86_DISPATCH)
// out[t] = row . xs[t] for t < T <= 8; n a multiple of 64; row: n/32 block_mxfp4 (E8M0 scale, 16 bytes of codes)
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline void moe_dot_mxfp4_q8p(int n, const uint8_t * row, const uint8_t * const * xs, int T, float * out) {
    const int nb = n/32;
    const __m512i tbl = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m512i m4  = _mm512_set1_epi8(0x0f);
    __m512 acc[8];
    for (int t = 0; t < T; ++t) {
        acc[t] = _mm512_setzero_ps();
    }
    alignas(64) float sw[512];  // n <= 16384
    for (int b = 0; b < nb; b += 2) {
        const uint8_t * w0 = row + (size_t) b*17;
        const uint8_t * w1 = w0 + 17;
        const __m128i q0 = _mm_loadu_si128((const __m128i *) (w0 + 1));
        const __m128i q1 = _mm_loadu_si128((const __m128i *) (w1 + 1));
        // lanes: low codes of block b (elements 0..15), high codes (16..31), then the same for block b+1
        __m512i X = _mm512_inserti32x4(_mm512_castsi128_si512(q0), q0, 1);
        X = _mm512_inserti32x4(X, q1, 2);
        X = _mm512_inserti32x4(X, q1, 3);
        X = _mm512_mask_srli_epi16(X, (__mmask32) 0xFF00FF00u, X, 4);
        const __m512i U = _mm512_shuffle_epi8(tbl, _mm512_and_si512(X, m4));
        const float s0 = moe_e8m0_half(w0[0]);
        const float s1 = moe_e8m0_half(w1[0]);
        sw[b] = s0;
        sw[b + 1] = s1;
        const __m512 S = _mm512_mask_blend_ps((__mmask16) 0xFF00, _mm512_set1_ps(s0), _mm512_set1_ps(s1));
        for (int t = 0; t < T; ++t) {
            const uint8_t * x = xs[t];
            const __m512i A  = _mm512_load_si512((const void *) (x + (size_t) b*32));
            const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), U, A);
            const __m512  D  = _mm512_load_ps((const float *) (x + n) + b*8);
            acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(S, D), acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        const float * c = (const float *) (xs[t] + n + (size_t) nb*32);
        __m512 cs = _mm512_setzero_ps();
        int b = 0;
        for (; b + 16 <= nb; b += 16) {
            cs = _mm512_fmadd_ps(_mm512_load_ps(sw + b), _mm512_loadu_ps(c + b), cs);
        }
        float corr = _mm512_reduce_add_ps(cs);
        for (; b < nb; ++b) {
            corr += sw[b]*c[b];
        }
        out[t] = _mm512_reduce_add_ps(acc[t]) + corr;
    }
}
// Tiled MXFP4 x q8p kernel for the batched job: 32 weight rows against up to 6 activation vectors at once.
// ggml's rows are unpacked once per 16-row group (moe_g16_unpack: a transpose, no repacked copy of the experts)
// into a scratch where, per 32-element block, zmm g holds the u8 codes (k + 12) of elements 4g..4g+3 of the
// 16 rows; one vpdpbusd against a broadcast of 4 activation bytes then does 4 MACs for each of the 16 rows,
// the int32 sums run over a whole block, and the two scales are applied once per block. Two groups and 6
// vectors = 12 independent vpdpbusd chains (latency 5, two per cycle). Same int32 block sums as
// moe_dot_mxfp4_q8p, so results differ from vec_dot only in the order of the float sums.
// MEASURED (dev-tests/bench-gemm-mxfp4.cpp, NemoChonk Flash expert shapes, 80 vectors per expert):
// 115 GMAC/s on one core, 103-109 per thread with 44 threads (moe_dot_mxfp4_q8p: 13-17; ggml vec_dot: 9-10);
// 8.7 vs 7.0 GMAC/s at 1 vector per expert.
inline size_t moe_g16_scratch_bytes(int64_t n) {
    return (size_t) (n/32)*(512 + 64);
}

// rows w[0..15] (stride rowb, ggml block_mxfp4: e8m0 then 16 bytes of codes) -> scratch for moe_g32_tile
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline void moe_g16_unpack(const uint8_t * w, size_t rowb, int64_t n, uint8_t * scr) {
    const int64_t nb = n/32;
    const __m512i tbl = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m512i m4  = _mm512_set1_epi8(0x0f);
    // 16 rows x 4 dwords -> 4 zmm of one dword per row: a 4x4 transpose in each zmm, then across the zmms. MEASURED against
    // vpgatherdd (bench-unpack-mxfp4, 44 threads, experts from DRAM, unpack + tile): 1.07x at 6 tokens per expert, 1.09x at 10, 1.08x
    // at 24. A software prefetch per row and block makes it 2x slower.
    const __m512i idx = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    float * sw = (float *) (scr + nb*512);
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t * blk = w + b*17;
        uint8_t * u = scr + b*512;
        __m512i t[4];
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            const uint8_t * r = blk + 1 + (size_t) (4*k)*rowb;
            __m512i z = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *) r));
            z = _mm512_inserti32x4(z, _mm_loadu_si128((const __m128i *) (r + rowb)),   1);
            z = _mm512_inserti32x4(z, _mm_loadu_si128((const __m128i *) (r + 2*rowb)), 2);
            z = _mm512_inserti32x4(z, _mm_loadu_si128((const __m128i *) (r + 3*rowb)), 3);
            t[k] = _mm512_permutexvar_epi32(idx, z);
        }
        const __m512i a0 = _mm512_shuffle_i32x4(t[0], t[1], 0x44), a1 = _mm512_shuffle_i32x4(t[0], t[1], 0xEE);
        const __m512i a2 = _mm512_shuffle_i32x4(t[2], t[3], 0x44), a3 = _mm512_shuffle_i32x4(t[2], t[3], 0xEE);
        const __m512i P[4] = {
            _mm512_shuffle_i32x4(a0, a2, 0x88), _mm512_shuffle_i32x4(a0, a2, 0xDD),
            _mm512_shuffle_i32x4(a1, a3, 0x88), _mm512_shuffle_i32x4(a1, a3, 0xDD),
        };
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            _mm512_store_si512((void *) (u + j*64),       _mm512_shuffle_epi8(tbl, _mm512_and_si512(P[j], m4)));
            _mm512_store_si512((void *) (u + (j + 4)*64), _mm512_shuffle_epi8(tbl, _mm512_and_si512(_mm512_srli_epi16(P[j], 4), m4)));
        }
#pragma GCC unroll 16
        for (int i = 0; i < 16; ++i) {
            sw[b*16 + i] = moe_e8m0_tab.v[blk[(size_t) i*rowb]];
        }
    }
}

// The activations of moe_g32_tile, "q8g": [n int8 (ggml's Q8_0 values)][d: n/32 floats][ci: n/32 int32], ci_b = -12 sum(q
// in block b) (the codes are stored as k + 12). Half the size of q8p, which repeats each d 8 times for
// moe_dot_mxfp4_q8p: with q8p, one expert's ~60 down-projection inputs (15 KB each at n_ff 7168) did not fit in L2
// next to the unpacked rows, and each was read again for every 32-row group.
inline size_t moe_q8g_bytes(int64_t n) {
    return (size_t) ((n + (n/32)*8 + 63)/64*64);
}

// outs[t][0..31] = (rows of scr0, then rows of scr1) . xs[t] (q8g vectors of n), t < T
template <int T>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline void moe_g32_tile(
        const uint8_t * scr0, const uint8_t * scr1, int64_t n, const uint8_t * const * xs, float * const * outs) {
    const int64_t nb = n/32;
    const float * sw0p = (const float *) (scr0 + nb*512);
    const float * sw1p = (const float *) (scr1 + nb*512);
    const uint8_t * x[T];
    __m512 acc0[T], acc1[T];
#pragma GCC unroll 8
    for (int t = 0; t < T; ++t) { x[t] = xs[t]; acc0[t] = _mm512_setzero_ps(); acc1[t] = _mm512_setzero_ps(); }
    for (int64_t b = 0; b < nb; ++b) {
        __m512i s0[T], s1[T];
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) { s0[t] = s1[t] = _mm512_set1_epi32(((const int32_t *) (x[t] + n + nb*4))[b]); }
#pragma GCC unroll 8
        for (int g = 0; g < 8; ++g) {
            const __m512i U0 = _mm512_load_si512((const void *) (scr0 + b*512 + g*64));
            const __m512i U1 = _mm512_load_si512((const void *) (scr1 + b*512 + g*64));
#pragma GCC unroll 8
            for (int t = 0; t < T; ++t) {
                const __m512i A = _mm512_set1_epi32(((const int32_t *) (x[t] + b*32))[g]);
                s0[t] = _mm512_dpbusd_epi32(s0[t], U0, A);
                s1[t] = _mm512_dpbusd_epi32(s1[t], U1, A);
            }
        }
        const __m512 sw0 = _mm512_load_ps(sw0p + b*16), sw1 = _mm512_load_ps(sw1p + b*16);
#pragma GCC unroll 8
        for (int t = 0; t < T; ++t) {
            const __m512 d = _mm512_set1_ps(((const float *) (x[t] + n))[b]);
            acc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s0[t]), _mm512_mul_ps(sw0, d), acc0[t]);
            acc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s1[t]), _mm512_mul_ps(sw1, d), acc1[t]);
        }
    }
#pragma GCC unroll 8
    for (int t = 0; t < T; ++t) { _mm512_storeu_ps(outs[t], acc0[t]); _mm512_storeu_ps(outs[t] + 16, acc1[t]); }
}

constexpr int moe_g32_tok = 6;  // vectors per moe_g32_tile call

// e^x for 16 floats (Cephes expf: x = k ln2 + r, degree-6 polynomial in r, scaled by 2^k), ~2 ulp
__attribute__((target("avx512f"))) inline __m512 moe_exp16(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-88.0f)), _mm512_set1_ps(88.0f));
    const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(k, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(_mm512_mul_ps(p, r), r, _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(p, k);
}

// tanh(y) for y >= 0: a 4-term series below 0.125, (1 - e^-2y)/(1 + e^-2y) above, 1 from 9
__attribute__((target("avx512f"))) inline __m512 moe_tanh16_pos(__m512 y) {
    const __m512 y2 = _mm512_mul_ps(y, y);
    __m512 s = _mm512_fmadd_ps(y2, _mm512_set1_ps(-17.0f/315.0f), _mm512_set1_ps(2.0f/15.0f));
    s = _mm512_fmadd_ps(s, y2, _mm512_set1_ps(-1.0f/3.0f));
    s = _mm512_fmadd_ps(_mm512_mul_ps(s, y2), y, y);
    const __m512 t = moe_exp16(_mm512_mul_ps(y, _mm512_set1_ps(-2.0f)));
    __m512 m = _mm512_div_ps(_mm512_sub_ps(_mm512_set1_ps(1.0f), t), _mm512_add_ps(_mm512_set1_ps(1.0f), t));
    m = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(y, _mm512_set1_ps(0.125f), _CMP_LT_OQ), m, s);
    return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(y, _mm512_set1_ps(9.0f), _CMP_GE_OQ), m, _mm512_set1_ps(1.0f));
}

// h[0..31] = moe_relu_sqr(u[i], limit), vectorized (the scalar version spent most of a batched job in tanhf)
__attribute__((target("avx512f"))) inline void moe_relu_sqr32(const float * u, float * h, float limit) {
    for (int i = 0; i < 32; i += 16) {
        __m512 x = _mm512_max_ps(_mm512_loadu_ps(u + i), _mm512_setzero_ps());  // relu first: tanh is odd
        if (limit > 0.0f) {
            x = _mm512_mul_ps(_mm512_set1_ps(limit), moe_tanh16_pos(_mm512_mul_ps(x, _mm512_set1_ps(1.0f/limit))));
        }
        _mm512_storeu_ps(h + i, _mm512_mul_ps(x, x));
    }
}

// h[0..31] = moe_swiglu(g[i], u[i], limit), vectorized
__attribute__((target("avx512f"))) inline void moe_swiglu32(const float * g, const float * u, float * h, float limit) {
    for (int i = 0; i < 32; i += 16) {
        __m512 gv = _mm512_loadu_ps(g + i), uv = _mm512_loadu_ps(u + i);
        if (limit > 0.0f) {
            gv = _mm512_min_ps(gv, _mm512_set1_ps(limit));
            uv = _mm512_min_ps(_mm512_max_ps(uv, _mm512_set1_ps(-limit)), _mm512_set1_ps(limit));
        }
        const __m512 sg = _mm512_div_ps(gv, _mm512_add_ps(_mm512_set1_ps(1.0f), moe_exp16(_mm512_sub_ps(_mm512_setzero_ps(), gv))));
        _mm512_storeu_ps(h + i, _mm512_mul_ps(sg, uv));
    }
}

// block b of a q8g vector of n straight from 32 floats, rounded as ggml's x86 quantize_row_q8_0 rounds them
// (d = amax/127 stored as fp16, q = nearest-even of x*127/amax); COFF = -12 for MXFP4, -128 for IQ4_NL
template <int COFF = -12>
__attribute__((target("avx512f,avx512bw,f16c"))) inline void moe_q8g_quant32(const float * h, int64_t n, int64_t b, uint8_t * dst) {
    const __m512 v0 = _mm512_loadu_ps(h), v1 = _mm512_loadu_ps(h + 16);
    const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
    const float d  = amax / 127.0f;
    const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
    const float dh = _cvtsh_ss(_cvtss_sh(d, 0));
    const __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, _mm512_set1_ps(id)));
    const __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, _mm512_set1_ps(id)));
    _mm_storeu_si128((__m128i *) (dst + b*32),      _mm512_cvtsepi32_epi8(q0));
    _mm_storeu_si128((__m128i *) (dst + b*32 + 16), _mm512_cvtsepi32_epi8(q1));
    const int sum = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
    ((float *) (dst + n))[b] = dh;
    ((int32_t *) (dst + n + (n/32)*4))[b] = COFF*sum;
}

inline void moe_g32_tile_n(int T, const uint8_t * scr0, const uint8_t * scr1, int64_t n, const uint8_t * const * xs, float * const * outs) {
    switch (T) {
        case 1: moe_g32_tile<1>(scr0, scr1, n, xs, outs); break;
        case 2: moe_g32_tile<2>(scr0, scr1, n, xs, outs); break;
        case 3: moe_g32_tile<3>(scr0, scr1, n, xs, outs); break;
        case 4: moe_g32_tile<4>(scr0, scr1, n, xs, outs); break;
        case 5: moe_g32_tile<5>(scr0, scr1, n, xs, outs); break;
        default: moe_g32_tile<6>(scr0, scr1, n, xs, outs); break;
    }
}

// rows w[0..15] (stride rowb, ggml block_iq4_nl: fp16 d then 16 bytes of codes) -> scratch for moe_g32_tile
// kvalues_iq4nl + 128 in [1, 241] (fits uint8_t, zero vpdpbusd overflow); uses q8g with ci = -128 * sum(q)
__attribute__((target("avx512f,avx512bw,avx512vnni,f16c"))) inline void moe_g16_unpack_iq4nl(const uint8_t * w, size_t rowb, int64_t n, uint8_t * scr) {
    const int64_t nb = n/32;
    const __m512i tbl = _mm512_broadcast_i32x4(_mm_setr_epi8(
        (char) 1,   (char) 24,  (char) 45,  (char) 63,
        (char) 79,  (char) 93,  (char) 106, (char) 118,
        (char) 129, (char) 141, (char) 153, (char) 166,
        (char) 181, (char) 197, (char) 217, (char) 241));
    const __m512i m4  = _mm512_set1_epi8(0x0f);
    const __m512i idx = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    float * sw = (float *) (scr + nb*512);
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t * blk = w + b*18;
        uint8_t * u = scr + b*512;
        __m512i t[4];
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            const uint8_t * r = blk + 2 + (size_t) (4*k)*rowb;
            __m512i z = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *) r));
            z = _mm512_inserti32x4(z, _mm_loadu_si128((const __m128i *) (r + rowb)),   1);
            z = _mm512_inserti32x4(z, _mm_loadu_si128((const __m128i *) (r + 2*rowb)), 2);
            z = _mm512_inserti32x4(z, _mm_loadu_si128((const __m128i *) (r + 3*rowb)), 3);
            t[k] = _mm512_permutexvar_epi32(idx, z);
        }
        const __m512i a0 = _mm512_shuffle_i32x4(t[0], t[1], 0x44), a1 = _mm512_shuffle_i32x4(t[0], t[1], 0xEE);
        const __m512i a2 = _mm512_shuffle_i32x4(t[2], t[3], 0x44), a3 = _mm512_shuffle_i32x4(t[2], t[3], 0xEE);
        const __m512i P[4] = {
            _mm512_shuffle_i32x4(a0, a2, 0x88), _mm512_shuffle_i32x4(a0, a2, 0xDD),
            _mm512_shuffle_i32x4(a1, a3, 0x88), _mm512_shuffle_i32x4(a1, a3, 0xDD),
        };
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            _mm512_store_si512((void *) (u + j*64),       _mm512_shuffle_epi8(tbl, _mm512_and_si512(P[j], m4)));
            _mm512_store_si512((void *) (u + (j + 4)*64), _mm512_shuffle_epi8(tbl, _mm512_and_si512(_mm512_srli_epi16(P[j], 4), m4)));
        }
        alignas(32) uint16_t hs[16];
#pragma GCC unroll 16
        for (int i = 0; i < 16; ++i) {
            memcpy(&hs[i], blk + (size_t) i*rowb, 2);
        }
        _mm512_store_ps(sw + b*16, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *) hs)));
    }
}

// Tiled Q4_K x block_q8_K kernel for the batched job: 32 rows against up to 6 native block_q8_K vectors.
// Scratch per 256-element super-block of 16 rows: [u: 8*512 B][sw: 8*16 floats][sm: 8*16 floats] = 5120 B.
inline size_t moe_g16_q4k_scratch_bytes(int64_t n) {
    return (size_t) (n/256)*(4096 + 512 + 512);
}

__attribute__((target("avx512f,avx512bw,avx512vnni,f16c"))) inline void moe_g16_unpack_q4k(const uint8_t * w, size_t rowb, int64_t n, uint8_t * scr) {
    constexpr size_t Q4K_BLK = 144;
    const int64_t nb = n/256;
    const __m512i m4  = _mm512_set1_epi8(0x0f);
    const __m512i idx = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    for (int64_t ib = 0; ib < nb; ++ib) {
        const uint8_t * blk = w + (size_t) ib*Q4K_BLK;
        uint8_t * base = scr + (size_t) ib*5120;
        float * sw = (float *) (base + 4096);
        float * sm = (float *) (base + 4096 + 512);
        alignas(32) uint16_t hd[16], hdmin[16];
        alignas(64) uint8_t  sc_all[8][16], m_all[8][16];
#pragma GCC unroll 16
        for (int r = 0; r < 16; ++r) {
            const uint8_t * rb = blk + (size_t) r*rowb;
            memcpy(&hd[r],    rb,     2);
            memcpy(&hdmin[r], rb + 2, 2);
            uint32_t utmp[4];
            memcpy(utmp, rb + 4, 12);
            utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0fu) | (((utmp[1] >> 6) & 0x03030303u) << 4);
            const uint32_t uaux = utmp[1] & 0x3f3f3f3fu;
            utmp[1] = (utmp[2] & 0x0f0f0f0fu) | (((utmp[0] >> 6) & 0x03030303u) << 4);
            utmp[2] = uaux;
            utmp[0] &= 0x3f3f3f3fu;
            const uint8_t * sb = (const uint8_t *) utmp;
            for (int j = 0; j < 8; ++j) {
                sc_all[j][r] = sb[j];
                m_all[j][r]  = sb[8 + j];
            }
        }
        const __m512 vd    = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *) hd));
        const __m512 vdmin = _mm512_sub_ps(_mm512_setzero_ps(), _mm512_cvtph_ps(_mm256_load_si256((const __m256i *) hdmin)));
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
            const __m512 vsc = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i *) sc_all[j])));
            const __m512 vm  = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i *) m_all[j])));
            _mm512_store_ps(sw + j*16, _mm512_mul_ps(vd,    vsc));
            _mm512_store_ps(sm + j*16, _mm512_mul_ps(vdmin, vm));
        }
        for (int c = 0; c < 4; ++c) {
            uint8_t * u_lo = base + (size_t) (2*c)    *512;
            uint8_t * u_hi = base + (size_t) (2*c + 1)*512;
#pragma GCC unroll 2
            for (int h = 0; h < 2; ++h) {
                const uint8_t * qbase = blk + 16 + c*32 + h*16;
                __m512i t[4];
#pragma GCC unroll 4
                for (int k = 0; k < 4; ++k) {
                    const uint8_t * r = qbase + (size_t) (4*k)*rowb;
                    __m512i z = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *) r));
                    z = _mm512_inserti32x4(z, _mm_loadu_si128((const __m128i *) (r + rowb)),   1);
                    z = _mm512_inserti32x4(z, _mm_loadu_si128((const __m128i *) (r + 2*rowb)), 2);
                    z = _mm512_inserti32x4(z, _mm_loadu_si128((const __m128i *) (r + 3*rowb)), 3);
                    t[k] = _mm512_permutexvar_epi32(idx, z);
                }
                const __m512i a0 = _mm512_shuffle_i32x4(t[0], t[1], 0x44), a1 = _mm512_shuffle_i32x4(t[0], t[1], 0xEE);
                const __m512i a2 = _mm512_shuffle_i32x4(t[2], t[3], 0x44), a3 = _mm512_shuffle_i32x4(t[2], t[3], 0xEE);
                const __m512i P[4] = {
                    _mm512_shuffle_i32x4(a0, a2, 0x88), _mm512_shuffle_i32x4(a0, a2, 0xDD),
                    _mm512_shuffle_i32x4(a1, a3, 0x88), _mm512_shuffle_i32x4(a1, a3, 0xDD),
                };
#pragma GCC unroll 4
                for (int g = 0; g < 4; ++g) {
                    _mm512_store_si512((void *) (u_lo + (h*4 + g)*64), _mm512_and_si512(P[g], m4));
                    _mm512_store_si512((void *) (u_hi + (h*4 + g)*64), _mm512_and_si512(_mm512_srli_epi16(P[g], 4), m4));
                }
            }
        }
    }
}

// outs[t][0..31] = (rows of scr0, scr1) . xs[t] (native ggml block_q8_K arrays of n), t < T
template <int T>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline void moe_g32_tile_q4k(
        const uint8_t * scr0, const uint8_t * scr1, int64_t n, const uint8_t * const * xs, float * const * outs) {
    constexpr size_t Q8K_BLK = 292; // sizeof(block_q8_K): float d + int8 qs[256] + int16 bsums[16]
    const int64_t nsub = n/32;
    const uint8_t * x[T];
    __m512 acc0[T], acc1[T];
#pragma GCC unroll 6
    for (int t = 0; t < T; ++t) { x[t] = xs[t]; acc0[t] = _mm512_setzero_ps(); acc1[t] = _mm512_setzero_ps(); }
    for (int64_t jb = 0; jb < nsub; ++jb) {
        const int64_t ib = jb >> 3;
        const int64_t j  = jb & 7;
        const uint8_t * b0  = scr0 + (size_t) ib*5120;
        const uint8_t * b1  = scr1 + (size_t) ib*5120;
        const uint8_t * u0  = b0 + j*512;
        const uint8_t * u1  = b1 + j*512;
        __m512i s0[T], s1[T];
#pragma GCC unroll 6
        for (int t = 0; t < T; ++t) { s0[t] = s1[t] = _mm512_setzero_si512(); }
#pragma GCC unroll 8
        for (int g = 0; g < 8; ++g) {
            const __m512i U0 = _mm512_load_si512((const void *) (u0 + g*64));
            const __m512i U1 = _mm512_load_si512((const void *) (u1 + g*64));
#pragma GCC unroll 6
            for (int t = 0; t < T; ++t) {
                int32_t q4;
                memcpy(&q4, x[t] + (size_t) ib*Q8K_BLK + 4 + j*32 + g*4, 4);
                const __m512i A = _mm512_set1_epi32(q4);
                s0[t] = _mm512_dpbusd_epi32(s0[t], U0, A);
                s1[t] = _mm512_dpbusd_epi32(s1[t], U1, A);
            }
        }
        const __m512 vsw0 = _mm512_load_ps((const float *) (b0 + 4096) + j*16);
        const __m512 vsw1 = _mm512_load_ps((const float *) (b1 + 4096) + j*16);
#pragma GCC unroll 6
        for (int t = 0; t < T; ++t) {
            float yd;
            memcpy(&yd, x[t] + (size_t) ib*Q8K_BLK, 4);
            const __m512 vdy = _mm512_set1_ps(yd);
            acc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s0[t]), _mm512_mul_ps(vsw0, vdy), acc0[t]);
            acc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s1[t]), _mm512_mul_ps(vsw1, vdy), acc1[t]);
        }
        const __m512 vsm0 = _mm512_load_ps((const float *) (b0 + 4608) + j*16);
        const __m512 vsm1 = _mm512_load_ps((const float *) (b1 + 4608) + j*16);
#pragma GCC unroll 6
        for (int t = 0; t < T; ++t) {
            const uint8_t * xb = x[t] + (size_t) ib*Q8K_BLK;
            float yd;
            int16_t bs0, bs1;
            memcpy(&yd,  xb, 4);
            memcpy(&bs0, xb + 260 + (2*j)*2, 2);
            memcpy(&bs1, xb + 260 + (2*j + 1)*2, 2);
            const __m512 vs8 = _mm512_set1_ps(yd*(float) ((int) bs0 + (int) bs1));
            acc0[t] = _mm512_fmadd_ps(vsm0, vs8, acc0[t]);
            acc1[t] = _mm512_fmadd_ps(vsm1, vs8, acc1[t]);
        }
    }
#pragma GCC unroll 6
    for (int t = 0; t < T; ++t) { _mm512_storeu_ps(outs[t], acc0[t]); _mm512_storeu_ps(outs[t] + 16, acc1[t]); }
}

inline void moe_g32_tile_q4k_n(int T, const uint8_t * scr0, const uint8_t * scr1, int64_t n, const uint8_t * const * xs, float * const * outs) {
    switch (T) {
        case 1: moe_g32_tile_q4k<1>(scr0, scr1, n, xs, outs); break;
        case 2: moe_g32_tile_q4k<2>(scr0, scr1, n, xs, outs); break;
        case 3: moe_g32_tile_q4k<3>(scr0, scr1, n, xs, outs); break;
        case 4: moe_g32_tile_q4k<4>(scr0, scr1, n, xs, outs); break;
        case 5: moe_g32_tile_q4k<5>(scr0, scr1, n, xs, outs); break;
        default: moe_g32_tile_q4k<6>(scr0, scr1, n, xs, outs); break;
    }
}
#endif

enum moe_g_fmt : uint8_t {
    MOE_G_NONE   = 0,
    MOE_G_MXFP4  = 1,
    MOE_G_Q4_K   = 2,
    MOE_G_IQ4_NL = 3,
};

inline bool moe_vnni_ok() {
#if defined(MOE_CPU_X86_DISPATCH)
    static const bool ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("f16c") &&
                           __builtin_cpu_supports("avx2") && getenv("GGML_MOE_CPU_NO_VNNI") == nullptr;
    return ok;
#else
    return false;
#endif
}

inline moe_g_fmt moe_g_up_fmt(ggml_type t, int64_t n, bool allow_q4k) {
    if (!moe_vnni_ok() || n > 16384) {
        return MOE_G_NONE;
    }
    if (t == GGML_TYPE_MXFP4 && n % 64 == 0 && ggml_get_type_traits_cpu(t)->vec_dot_type == GGML_TYPE_Q8_0) {
        return MOE_G_MXFP4;
    }
    if (allow_q4k && t == GGML_TYPE_Q4_K && n % 256 == 0 && ggml_get_type_traits_cpu(t)->vec_dot_type == GGML_TYPE_Q8_K) {
        return MOE_G_Q4_K;
    }
    return MOE_G_NONE;
}

inline moe_g_fmt moe_g_down_fmt(ggml_type t, int64_t n, bool allow_q4k) {
    if (!moe_vnni_ok() || n > 16384) {
        return MOE_G_NONE;
    }
    if (t == GGML_TYPE_MXFP4 && n % 64 == 0 && ggml_get_type_traits_cpu(t)->vec_dot_type == GGML_TYPE_Q8_0) {
        return MOE_G_MXFP4;
    }
    if (allow_q4k && t == GGML_TYPE_IQ4_NL && n % 64 == 0 && ggml_get_type_traits_cpu(t)->vec_dot_type == GGML_TYPE_Q8_0) {
        return MOE_G_IQ4_NL;
    }
    if (allow_q4k && t == GGML_TYPE_Q4_K && n % 256 == 0 && ggml_get_type_traits_cpu(t)->vec_dot_type == GGML_TYPE_Q8_K) {
        return MOE_G_Q4_K;
    }
    return MOE_G_NONE;
}

// the batched job can use moe_dot_mxfp4_q8p for rows of type t and n columns
inline bool moe_q8p_ok(ggml_type t, int64_t n) {
#if defined(MOE_CPU_X86_DISPATCH)
    static const bool vnni = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                             __builtin_cpu_supports("avx512vnni") && getenv("GGML_MOE_CPU_NO_VNNI") == nullptr;
    return vnni && t == GGML_TYPE_MXFP4 && n % 64 == 0 && n <= 16384 &&
           ggml_get_type_traits_cpu(t)->vec_dot_type == GGML_TYPE_Q8_0;
#else
    (void) t; (void) n;
    return false;
#endif
}

#if defined(MOE_CPU_X86_DISPATCH)
// out[r] = rows[r] . x for R MXFP4 rows and one q8g vector, n a multiple of 64: the single-token job. The rows are read in
// place, two 32-element blocks per zmm as in moe_dot_mxfp4_q8p; the vector's part of a block is loaded once for all R rows,
// and ci starts the int32 sum of its block, so there is no separate correction. No software prefetch: one per row and step
// (two per cache line) cost 5-9%, every 4th step 4-6%. MEASURED (bench-pro-bw, 44 threads, 6 experts from DRAM, us per job, R = 4 / 8 / 16):
// NemoChonk Flash 460 / 427 / 408, Pro 1259 / 1188 / 1183; reading the same bytes without computing takes 353 and 1048.
template <int R>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline void moe_gemv_mxfp4_q8g(int64_t n, const uint8_t * w, size_t rowb, const uint8_t * x, float * out) {
    const int64_t nb = n/32;
    const float   * xd  = (const float   *) (x + n);
    const int32_t * xci = (const int32_t *) (x + n + nb*4);
    const __m512i tbl = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m512i m4  = _mm512_set1_epi8(0x0f);
    __m512 acc[R];
#pragma GCC unroll 16
    for (int r = 0; r < R; ++r) { acc[r] = _mm512_setzero_ps(); }
    for (int64_t b = 0; b < nb; b += 2) {
        const __m512i A = _mm512_loadu_si512((const void *) (x + b*32));
        const __m512  D = _mm512_mask_blend_ps((__mmask16) 0xFF00, _mm512_set1_ps(xd[b]), _mm512_set1_ps(xd[b + 1]));
        const __m512i C = _mm512_mask_set1_epi32(_mm512_maskz_set1_epi32((__mmask16) 0x0001, xci[b]), (__mmask16) 0x0100, xci[b + 1]);
#pragma GCC unroll 16
        for (int r = 0; r < R; ++r) {
            const uint8_t * w0 = w + (size_t) r*rowb + b*17;
            const uint8_t * w1 = w0 + 17;
            // the codes and the scales are broadcast from memory: the inserts and the scales' integer code (moe_e8m0_half) need port 5,
            // like the shuffle, and with them this kernel was no faster in the server than ggml's vec_dot
            __m512i X = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) (w0 + 1)));
            X = _mm512_mask_broadcast_i32x4(X, (__mmask16) 0xFF00, _mm_loadu_si128((const __m128i *) (w1 + 1)));
            X = _mm512_mask_srli_epi16(X, (__mmask32) 0xFF00FF00u, X, 4);
            const __m512i U  = _mm512_shuffle_epi8(tbl, _mm512_and_si512(X, m4));
            const __m512i dp = _mm512_dpbusd_epi32(C, U, A);
            const __m512  S  = _mm512_mask_broadcastss_ps(_mm512_set1_ps(moe_e8m0_tab.v[w0[0]]), (__mmask16) 0xFF00, _mm_load_ss(&moe_e8m0_tab.v[w1[0]]));
            acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(S, D), acc[r]);
        }
    }
#pragma GCC unroll 16
    for (int r = 0; r < R; ++r) { out[r] = _mm512_reduce_add_ps(acc[r]); }
}

// out[0..n_rows) = the rows at w . x
inline void moe_gemv_mxfp4_rows(int n_rows, int64_t n, const uint8_t * w, size_t rowb, const uint8_t * x, float * out) {
    int r = 0;
    for (; r + 16 <= n_rows; r += 16) { moe_gemv_mxfp4_q8g<16>(n, w + (size_t) r*rowb, rowb, x, out + r); }
    for (; r + 8 <= n_rows; r += 8) { moe_gemv_mxfp4_q8g<8>(n, w + (size_t) r*rowb, rowb, x, out + r); }
    for (; r + 4 <= n_rows; r += 4) { moe_gemv_mxfp4_q8g<4>(n, w + (size_t) r*rowb, rowb, x, out + r); }
    for (; r < n_rows; ++r)         { moe_gemv_mxfp4_q8g<1>(n, w + (size_t) r*rowb, rowb, x, out + r); }
}
#endif

// Copy n bytes that MANY threads copy at the same moment (a buffer another core just wrote), one
// 64-byte line at a time, each thread starting at a different line. MEASURED (bench-moe-pool, 44
// threads on 2 sockets): all threads memcpy'ing the same 2.5 KB front to back cost ~25 us each --
// every reader queued on the same line at the same time; spreading the start lines cut it ~3x.
inline void moe_copy_spread(void * dst, const void * src, size_t n, int ith, int nth) {
    const size_t nl = (n + 63) / 64;
    const size_t l0 = nl * (size_t) ith / (size_t) std::max(nth, 1);
    for (size_t k = 0; k < nl; ++k) {
        const size_t o = ((l0 + k) % nl) * 64;
        memcpy((uint8_t *) dst + o, (const uint8_t *) src + o, std::min<size_t>(64, n - o));
    }
}




inline uint64_t moe_now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// start reading a range of (possibly mmap'd, not yet resident) weights ahead of a copy: faulting an mmap of a
// network file page by page measured ~200-300 MB/s on a 2-socket Cascade Lake box (DeepSeek-V4-Pro, 766 GiB of experts)
inline void moe_willneed(const void * p, size_t n) {
#if defined(__linux__)
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095;
    madvise((void *) a, n + ((uintptr_t) p - a), MADV_WILLNEED);
#else
    GGML_UNUSED(p);
    GGML_UNUSED(n);
#endif
}

// first row of node s's share of R rows over n nodes (shard mode)
inline int moe_shard_lo(int R, int s, int n) {
    return (int) ((int64_t) R * s / n);
}

// silu(gate) * up, with the gate capped at limit and up clamped to [-limit, limit] when limit > 0
// (ggml_swiglu_clamp, used by DeepSeek-V4 and a few other archs)
inline float moe_swiglu(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = std::min(g, limit);
        u = std::clamp(u, -limit, limit);
    }
    return g/(1.0f + expf(-g)) * u;
}

// relu(u)^2 for the gate-less experts of NemoChonk (LLM_FFN_RELU_SQR), with u first squashed to
// limit*tanh(u/limit) when limit > 0, as build_relu_clamp does in the graph
inline float moe_relu_sqr(float u, float limit) {
    if (limit > 0.0f) {
        u = limit*tanhf(u/limit);
    }
    u = u > 0.0f ? u : 0.0f;
    return u*u;
}

// A batched job: the routed experts of MANY tokens in one layer (a ubatch too large for the per-token
// jobs, see moe_cpu_server::serve_batch). The (token, expert) pairs are grouped by expert, so each
// weight row is read from memory once and dotted against every token that selected the expert while
// it is in L1. Same three steps and the same two barriers as a mode-2 job, with the same vec_dot
// calls per (row, token), so each pair's result is what a per-token job gives:
//   1. (expert, row) items, balanced by cost: up (and gate) rows -> F32 h of each pair
//   2. h quantized to the down vec_dot type, (pair, block) items
//   3. output rows r of every expert: out_p[r] = down_e[r] . hq_p for each pair p of expert e
// In shard mode each node's threads take only that node's rows in steps 1 and 3.
struct moe_cpu_bjob {
    int    n_embd = 0, n_ff = 0, blk = 0;
    float  limit = 0.0f;
    bool   relu_sqr = false;
    bool   shard = false;
    int    n_nodes = 1;
    size_t blk_bytes = 0, hq_row = 0, xq_bytes = 0;
    size_t gate_row = 0, up_row = 0, down_row = 0;

    int n_exp  = 0;               // distinct experts of the batch
    int n_pair = 0;               // (token, expert) pairs
    std::vector<const uint8_t *> gate, up, down; // [n_nodes][n_exp]
    std::vector<int>     off;     // [n_exp + 1]: the pairs of expert e are off[e] .. off[e+1]-1
    std::vector<int>     ptok;    // [n_pair] token of a pair
    std::vector<float *> pout;    // [n_pair] output row of a pair (n_embd floats, no router weight)
    std::vector<int64_t> cost;    // [n_exp + 1] prefix sums of the step-1 cost of the experts (per row)

    const uint8_t * xq = nullptr; // [n_tok][xq_bytes] input quantized to the up (= gate) vec_dot type
    float         * hf = nullptr; // [n_pair][n_ff]
    uint8_t       * hq = nullptr; // [n_pair][hq_row]

    ggml_vec_dot_t    vd_gate = nullptr, vd_up = nullptr, vd_down = nullptr;
    ggml_from_float_t q_h     = nullptr;

    // moe_dot_mxfp4_q8p for the up (and gate) rows: xq holds q8p vectors; for the down rows: hq holds q8p vectors
    bool k_up = false, k_down = false;
    // moe_g32_tile / moe_g32_tile_q4k for both projections (MXFP4/Q4_K up, MXFP4/IQ4_NL/Q4_K down, whole 32-row groups per node):
    // items are (expert, 32-row group), and step 1 quantizes h itself (a group of up rows = one Q8_0 block of h; with Q4_K down
    // the items of step 1 are 256 rows = one block_q8_K)
    bool k_g = false;
    moe_g_fmt g_up = MOE_G_NONE, g_down = MOE_G_NONE;
    const float * x    = nullptr; // k_g: the F32 input [n_tok][x_ld], quantized into xq by step 0 of the job
    int64_t       x_ld = 0;
    int           n_tok = 0;
    // k_g, weighted sum: step 4 writes out_sum[t][n_out] = sum over k of w[t][k] * the row of pair pidx[t][k]
    // (the pairs' rows are then a private buffer, not the host memory the device reads)
    const float *    w       = nullptr;
    float *          out_sum = nullptr;
    int              n_used  = 0;
    int64_t          n_out   = 0;
    std::vector<int> pidx;        // [n_tok][n_used], -1 for a skipped id
    uint64_t         gen4    = 0; // generation of step 4's barrier: weighted-sum jobs posted so far
    // k_g: the next chunk of items of steps 1 and 3 on each node (dynamic split), reset before each job
    struct alignas(64) chunk_ctr { std::atomic<int> v { 0 }; };
    chunk_ctr next1[8], next3[8];
};

// out[i] = sum over k of w[k] * rows[k][i], in the order of k as the graph adds them (mul, then add); memory-bound,
// plain loops that the compiler vectorizes
inline void moe_wsum_rows(float * out, const float * const * rows, const float * w, int n_rows, int64_t n) {
    bool first = true;
    for (int k = 0; k < n_rows; ++k) {
        const float * r = rows[k];
        if (r == nullptr) {
            continue;
        }
        const float wk = w[k];
        if (first) {
            for (int64_t i = 0; i < n; ++i) { out[i] = r[i]*wk; }
        } else {
            for (int64_t i = 0; i < n; ++i) { out[i] += r[i]*wk; }
        }
        first = false;
    }
    if (first) {
        std::fill(out, out + n, 0.0f);
    }
}

// One async CPU-miss job: the whole FFN of the missed experts of ONE token in one layer, reduced
// with the router weights into out[n_embd]. Two phases and ONE barrier:
//   1. items (miss m, block b of rows of n_ff): gate and up rows -> swiglu -> quantize that block of
//      h straight into the down projection's vec_dot type. A block is the vec_dot block size, so
//      each block is quantized independently and no thread needs another thread's h.
//   2. rows r of n_embd: out[r] = sum_m w_m * down_m[r] . hq_m -- each thread owns its rows, so no
//      reduction and no second barrier.
// Compare the graph path, where each CPU mul_mat_id is its own op with its own src1 quantization and
// barriers, plus a GPU<->CPU split transition per matmul.
struct moe_cpu_job {
    static constexpr int max_miss = 64;
    static constexpr int max_miss_local = 16;  // mode 1: per-thread quantized h copies
    // mode 2: bytes of one miss's quantized h in the per-thread copy (n_ff 7168, NemoChonk Flash: 7616 at Q8_0, 8960 as q8g)
    static constexpr size_t max_hq_row = 10240;
    static constexpr size_t max_xg_row = 20480;  // gemv: bytes of the q8g input (n_embd <= 16384)

    int n_miss = 0;
    int n_embd = 0;
    int n_ff   = 0;
    int blk    = 0;          // block size of the down vec_dot type, divides n_ff
    float limit = 0.0f;      // swiglu clamp limit, 0 = none (see moe_swiglu); the tanh limit of relu_sqr
    bool relu_sqr = false;   // no gate: h = moe_relu_sqr(up . x), gate[] is unused
    // GGML_MOE_CPU_MIRROR=2: each NUMA node holds only its share of every expert's rows (moe_shard_lo), and
    // the threads of a node compute exactly those rows, so every weight read is node-local without a copy per node
    bool shard = false;
    size_t blk_bytes = 0;    // bytes of one quantized block of h
    size_t hq_row    = 0;    // bytes of one quantized h vector

    static constexpr int max_nodes = 8;
    // per NUMA node: with GGML_MOE_CPU_MIRROR each node has its own copy of the expert weights and a
    // worker reads the one on its node; without it every node entry is the same (shared) pointer
    int n_nodes = 1;
    const uint8_t * gate[max_nodes][max_miss];
    const uint8_t * up  [max_nodes][max_miss];
    const uint8_t * down[max_nodes][max_miss];
    float           wt  [max_miss];

    size_t gate_row = 0, up_row = 0, down_row = 0; // bytes per weight row

    size_t       xq_bytes = 0;      // bytes of xq_gate (and of xq_up, which must be the same size)
    const void * xq_gate = nullptr; // x quantized to the gate vec_dot type
    const void * xq_up   = nullptr;
    uint8_t    * hq      = nullptr; // [n_miss][hq_row]
    float      * out     = nullptr; // [n_embd]
    // per-miss outputs instead of out: out_rows[m][n_embd] = down_m . h_m, without the router weight
    // (the MoE cache's CPU share: the device scales and sums the rows). nullptr = reduce into out
    float      * out_rows[max_miss] = {};
    bool         per_row = false;
    float      * ybuf    = nullptr; // [n_miss][n_embd] per-expert down outputs (phase 2 items), then reduced into out
    // 0 = blocked items: 32-row phase 1 blocks quantized in place, (expert, row block) phase 2 items,
    //     serial reduction by the last finisher -- the fallback for jobs too big for mode 2's buffers.
    // 2 = balanced rows: phase 1 splits all (miss, row) pairs evenly and writes h as F32; behind a
    //     second barrier the threads quantize h in parallel; in phase 2 each thread copies every miss's
    //     quantized h and owns a range of OUTPUT rows across all misses, writing out directly (no
    //     reduction). MEASURED (bench-moe-pool, 44 threads, 1/2/3/5 misses): mode 0 46/62/97/129 us,
    //     mode 2 43/63/81/124 us; in the server the average job went 80.4 -> 71.5 us.
    int          mode    = 2;
    // mode 2 with MXFP4 weights on AVX512-VNNI: x and h are q8g vectors, phase 1 runs moe_gemv_mxfp4_q8g on groups of 32 rows
    // and quantizes h right away. Results differ from vec_dot only in the order of the float sums. Off with GGML_MOE_CPU_NO_GEMV
    bool         gemv    = false;
    int          dbg     = 0;       // bench only: 1 = skip phase 1 (hq pre-filled), 2 = phase 2 reads the rows without the dot

    ggml_vec_dot_t    vd_gate = nullptr, vd_up = nullptr, vd_down = nullptr;
    ggml_from_float_t q_h     = nullptr;

    // set: this job only carries a batched job (run_batch); the fields above are unused
    const moe_cpu_bjob * batch = nullptr;

    // GGML_MOE_CPU_F32=1 (accuracy reference): dequantize each weight row and dot it with the F32
    // activation instead of quantizing the activation to the vec_dot type
    bool               f32 = false;
    const float      * x   = nullptr;  // [n_embd]
    float            * hf  = nullptr;  // [n_miss][n_ff]
    ggml_to_float_t    tf_gate = nullptr, tf_up = nullptr, tf_down = nullptr;
};

// One queued unit of work. Either a ready job (post()), or a DEFERRED one (post_deferred()): pool
// thread 0 first waits until *flag_in reaches seq -- written by a device stream once the job's inputs
// have landed in host memory -- then calls setup() to build the job, and the last thread to finish
// sets *flag_out = seq, which a device stream may be waiting on. The poster never blocks.
struct moe_cpu_task {
    const moe_cpu_job * job = nullptr;
    const volatile uint32_t * flag_in  = nullptr;
    uint32_t                * flag_out = nullptr;
    uint32_t seq = 0;
    void (*setup)(void * ctx, moe_cpu_task & t) = nullptr;
    void * ctx = nullptr;
    int    il  = -1;

    // owned by deferred tasks, sized by setup() on first use
    moe_cpu_job          own;
    std::vector<uint8_t> xq, xq2, hq;
    std::vector<float>   hf, ybuf;
};

// A pool of threads that SPIN between jobs (with a sleep fallback after spin_ns of idling), so a job
// dispatched once per layer starts within ~1 us instead of paying a futex wake-up for every worker.
// Jobs are a FIFO ring; every thread runs every job. All counters are monotonic -- job g (1-based)
// passes a barrier when its counter reaches g*n_threads -- so consecutive jobs need no resets and a
// fast thread can start job g+1 while a slow one finishes job g.
struct moe_cpu_pool {
    static constexpr int ring_size = 128;

    int n_threads = 0;
    uint64_t spin_ns = 0;
    std::vector<std::thread> threads;
    std::vector<moe_cpu_task> ring;

    // Every hot atomic on its OWN cache line, and every waiter spins on a flag written ONCE per
    // phase, never on a counter that each thread increments. MEASURED 2026-11-28 (bench-moe-pool, 44
    // threads over 2 sockets): with these packed into one or two lines, phase 2 cost ~500 us FLAT --
    // the same for 3 experts of work as for 10, ~11 us per thread -- because each worker's fetch_add
    // on `finished` had to pull the line from 40+ cores spinning on `gen` beside it, half of them
    // across the socket link.
    alignas(64) std::atomic<uint64_t> gen       { 0 };  // jobs posted; idle workers spin here
    alignas(64) std::atomic<uint64_t> setup_gen { 0 };  // = g once thread 0 has set job g up
    alignas(64) std::atomic<uint64_t> arrived   { 0 };  // phase 1 arrivals (RMW only)
    alignas(64) std::atomic<uint64_t> bar_gen   { 0 };  // = g once all arrived; barrier waiters spin here
    alignas(64) std::atomic<uint64_t> arrived2  { 0 };  // arrivals after the parallel quantize
    alignas(64) std::atomic<uint64_t> bar2_gen  { 0 };
    alignas(64) std::atomic<uint64_t> arrived4  { 0 };  // batched weighted-sum jobs only: arrivals before step 4
    alignas(64) std::atomic<uint64_t> bar4_gen  { 0 };
    alignas(64) std::atomic<uint64_t> finished  { 0 };  // phase 2 completions (RMW only)
    alignas(64) std::atomic<uint64_t> done_gen  { 0 };  // = g once all finished; the poster spins here
    alignas(64) std::atomic<uint64_t> t_done    { 0 };
    alignas(64) std::atomic<uint64_t> t_start   { 0 };  // thread 0 done with setup
    alignas(64) std::atomic<uint64_t> t_last_start { 0 };
    alignas(64) std::atomic<uint64_t> t_bar     { 0 };  // last worker through phase 1
    alignas(64) std::atomic<bool>     stop      { false };
    uint64_t posted = 0;                                // poster-side copy of gen
    // deferred jobs with misses: flag seen -> set up, and flag seen -> done (ns sums), for stats
    alignas(64) std::atomic<uint64_t> d_setup_ns { 0 }, d_job_ns { 0 }, d_n { 0 };
    uint64_t t_flag = 0; // thread 0 only, read by the last finisher after the finished barrier

    // debug (bench): per-thread phase-2 begin/end, written only when dbg_p2 is non-empty
    std::vector<uint64_t> dbg_p2b, dbg_p2e;

    std::mutex              mtx;
    std::condition_variable cv;
    std::atomic<int>        n_sleeping { 0 };

    moe_cpu_pool(int n, uint64_t spin_ns, const std::vector<int> & cpus) : n_threads(n), spin_ns(spin_ns), ring(ring_size) {
        for (int i = 0; i < n; ++i) {
            threads.emplace_back([this, i] { worker(i); });
#if defined(__linux__)
            if (!cpus.empty()) {
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(cpus[i % cpus.size()], &set);
                pthread_setaffinity_np(threads.back().native_handle(), sizeof(set), &set);
            }
#else
            GGML_UNUSED(cpus);
#endif
        }
    }

    ~moe_cpu_pool() {
        stop.store(true);
        {
            std::lock_guard<std::mutex> lk(mtx);
            cv.notify_all();
        }
        for (auto & t : threads) {
            t.join();
        }
    }

    // the next free task of the ring (waits if every slot still holds an unfinished job)
    moe_cpu_task & next_task() {
        while (posted - done_gen.load(std::memory_order_acquire) >= (uint64_t) ring_size) {
            MOE_CPU_PAUSE();
        }
        return ring[posted % ring_size];
    }

    void publish() {
        posted = gen.fetch_add(1, std::memory_order_seq_cst) + 1;
        if (n_sleeping.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mtx);
            cv.notify_all();
        }
    }

    void post(const moe_cpu_job * j) {
        moe_cpu_task & t = next_task();
        t.job = j;
        t.flag_in = nullptr;
        t.flag_out = nullptr;
        t.setup = nullptr;
        publish();
    }

    // returns the job number (compare with done_gen)
    uint64_t post_deferred(const volatile uint32_t * flag_in, uint32_t * flag_out, uint32_t seq,
                           void (*setup)(void *, moe_cpu_task &), void * ctx, int il) {
        moe_cpu_task & t = next_task();
        t.job = nullptr;
        t.flag_in = flag_in;
        t.flag_out = flag_out;
        t.seq = seq;
        t.setup = setup;
        t.ctx = ctx;
        t.il = il;
        publish();
        return posted;
    }

    bool done() const {
        return done_gen.load(std::memory_order_acquire) == posted;
    }

    bool done(uint64_t g) const {
        return done_gen.load(std::memory_order_acquire) >= g;
    }

    void wait() const {
        while (!done()) {
            MOE_CPU_PAUSE();
        }
    }

    void wait(uint64_t g) const {
        while (!done(g)) {
            MOE_CPU_PAUSE();
        }
    }

    void worker(int ith) {
#if defined(__x86_64__) || defined(_M_X64)
        // flush-to-zero + denormals-are-zero (MXCSR bits 15 and 6), unless GGML_MOE_CPU_NO_FTZ
        if (!getenv("GGML_MOE_CPU_NO_FTZ")) {
            _mm_setcsr(_mm_getcsr() | 0x8040);
        }
#endif
        uint64_t g = 0; // jobs this thread has run
        while (true) {
            uint64_t t0 = 0;
            int spins = 0;
            while (gen.load(std::memory_order_acquire) == g) {
                if (stop.load(std::memory_order_relaxed)) {
                    return;
                }
                MOE_CPU_PAUSE();
                if (++spins == 256) {
                    spins = 0;
                    const uint64_t t = moe_now_ns();
                    if (t0 == 0) {
                        t0 = t;
                    } else if (t - t0 > spin_ns) {
                        std::unique_lock<std::mutex> lk(mtx);
                        n_sleeping.fetch_add(1, std::memory_order_seq_cst);
                        cv.wait(lk, [&] { return gen.load(std::memory_order_seq_cst) != g || stop.load(); });
                        n_sleeping.fetch_sub(1, std::memory_order_seq_cst);
                        t0 = 0;
                    }
                }
            }
            if (stop.load()) {
                return;
            }
            const uint64_t my = g + 1;
            moe_cpu_task & task = ring[g % ring_size];
            if (ith == 0) {
                if (task.flag_in != nullptr) {
                    // the device writes the flag once the inputs are in host memory
                    while ((int32_t) (*task.flag_in - task.seq) < 0) {
                        if (stop.load(std::memory_order_relaxed)) {
                            return;
                        }
                        MOE_CPU_PAUSE();
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    t_flag = moe_now_ns();
                    task.setup(task.ctx, task);
                    if (task.job->n_miss > 0) {
                        d_setup_ns.fetch_add(moe_now_ns() - t_flag, std::memory_order_relaxed);
                    }
                    if (task.job->n_miss == 0 && task.flag_out != nullptr) {
                        // nothing to compute (setup zeroed the output): release the device now
                        __atomic_store_n(task.flag_out, task.seq, __ATOMIC_RELEASE);
                    }
                }
                t_start.store(moe_now_ns(), std::memory_order_relaxed);
                t_last_start.store(moe_now_ns(), std::memory_order_relaxed);
                setup_gen.store(my, std::memory_order_release);
            } else {
                while (setup_gen.load(std::memory_order_acquire) < my) {
                    if (stop.load(std::memory_order_relaxed)) {
                        return;
                    }
                    MOE_CPU_PAUSE();
                }
            }
            const moe_cpu_job & j = *task.job;
            run(j, ith, my);
            if (finished.fetch_add(1, std::memory_order_acq_rel) + 1 == my*(uint64_t) n_threads) {
                if (j.n_miss > 0) {
                    finish(j);
                }
                t_done.store(moe_now_ns(), std::memory_order_release);
                if (task.flag_in != nullptr && j.n_miss > 0) {
                    d_job_ns.fetch_add(moe_now_ns() - t_flag, std::memory_order_relaxed);
                    d_n.fetch_add(1, std::memory_order_relaxed);
                }
                if (task.flag_out != nullptr) {
                    __atomic_store_n(task.flag_out, task.seq, __ATOMIC_RELEASE);
                }
                done_gen.store(my, std::memory_order_release);
            }
            g = my;
        }
    }

    std::vector<int> cpu_node; // cpu -> NUMA node, empty if unknown

    // shard mode: node of each pool thread, its rank among that node's threads, and threads per node
    std::vector<int> thr_node, thr_rank, node_cnt;

    // false if some node in [0, n_nodes) has no pool thread (its share of the rows would never be computed)
    bool init_nodes(const std::vector<int> & cpus, int n_nodes) {
        if (cpus.empty() || cpu_node.empty()) {
            return false;
        }
        thr_node.assign(n_threads, 0);
        thr_rank.assign(n_threads, 0);
        node_cnt.assign(n_nodes, 0);
        for (int i = 0; i < n_threads; ++i) {
            const int c = cpus[i % cpus.size()];
            const int nd = c < (int) cpu_node.size() ? std::min(std::max(cpu_node[c], 0), n_nodes - 1) : 0;
            thr_node[i] = nd;
            thr_rank[i] = node_cnt[nd]++;
        }
        for (int nd = 0; nd < n_nodes; ++nd) {
            if (node_cnt[nd] == 0) {
                return false;
            }
        }
        return true;
    }

    int node_of_this_thread(int n_nodes) const {
#if defined(__linux__)
        if (n_nodes > 1 && !cpu_node.empty()) {
            const int c = sched_getcpu();
            if (c >= 0 && c < (int) cpu_node.size()) {
                return std::min(std::max(cpu_node[c], 0), n_nodes - 1);
            }
        }
#endif
        GGML_UNUSED(n_nodes);
        return 0;
    }

    // the last worker to finish: out = sum_m w_m * y_m (phase 2 left per-expert rows in ybuf)
    static void finish(const moe_cpu_job & j) {
        if (j.batch != nullptr || j.f32 || j.mode == 2) {
            return;
        }
        if (j.per_row) {
            for (int m = 0; m < j.n_miss; ++m) {
                memcpy(j.out_rows[m], j.ybuf + (size_t) m*j.n_embd, j.n_embd*sizeof(float));
            }
            return;
        }
        for (int r = 0; r < j.n_embd; ++r) {
            float acc = 0.0f;
            for (int m = 0; m < j.n_miss; ++m) {
                acc += j.wt[m]*j.ybuf[(size_t) m*j.n_embd + r];
            }
            j.out[r] = acc;
        }
    }

    void barrier(std::atomic<uint64_t> & cnt, std::atomic<uint64_t> & bgen, uint64_t my_gen) {
        if (cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == my_gen*(uint64_t) n_threads) {
            bgen.store(my_gen, std::memory_order_release);
        } else {
            while (bgen.load(std::memory_order_acquire) < my_gen) {
                MOE_CPU_PAUSE();
            }
        }
    }

    // node of thread ith and its rank and count among that node's threads (shard mode), or all threads as one node
    void thread_place(bool shard, int n_nodes, int ith, int & nd, int & k, int & K) const {
        nd = shard ? thr_node[ith] : node_of_this_thread(n_nodes);
        k  = shard ? thr_rank[ith] : ith;
        K  = shard ? node_cnt[nd]  : n_threads;
    }

    // batched jobs: when thread 0 started, and when the two barriers opened (for stats)
    alignas(64) std::atomic<uint64_t> bt0 { 0 }, bt1 { 0 }, bt2 { 0 };
    // batched jobs with moe_g32_tile: each thread's busy time in steps 1 and 3 of the last job (for stats)
    struct alignas(64) busy_ns { uint64_t s1 = 0, s3 = 0; };
    std::vector<busy_ns> bbusy;

    // thread k of K's share of the items (expert e, unit u < nu) of a batched job, split by cost (pairs of e + 1 per
    // unit): fn(e, u0, u1) for each expert's run of units
    template <typename F> static void batch_share(const moe_cpu_bjob & b, int nu, int k, int K, F && fn) {
        if (nu <= 0) {
            return;
        }
        const int64_t C  = b.cost[b.n_exp] * nu;
        const int64_t c0 = C * k / K;
        const int64_t c1 = C * (k + 1) / K;
        auto locate = [&](int64_t c, int & e, int & r) {
            e = (int) (std::upper_bound(b.cost.begin(), b.cost.begin() + b.n_exp + 1, c / nu) - b.cost.begin()) - 1;
            e = std::min(std::max(e, 0), b.n_exp - 1);
            const int64_t per = b.cost[e + 1] - b.cost[e];
            const int64_t rel = c - b.cost[e] * nu;
            r = (int) std::min<int64_t>(nu, (rel + per - 1) / per);
            if (r >= nu) { e++; r = 0; }
        };
        int e0, r0, e1, r1;
        locate(c0, e0, r0);
        locate(c1, e1, r1);
        if (k == K - 1) { e1 = b.n_exp; r1 = 0; }
        for (int e = e0; e < b.n_exp && (e < e1 || (e == e1 && r1 > 0)); ++e) {
            const int ua = e == e0 ? r0 : 0;
            const int ub = e == e1 ? r1 : nu;
            if (ub > ua) {
                fn(e, ua, ub);
            }
        }
    }

    // the items (expert e, unit u < nu) of a batched job in K*16 chunks of about equal cost (pairs of e + row cost per
    // unit), taken in order by the node's K threads from ctr: fn(e, u0, u1) for each expert's run of units of a chunk.
    // A static split by cost left the slowest thread 13-17% behind the mean (NemoChonk Flash, ~800-token ubatches).
    template <typename F> static void batch_dyn(const moe_cpu_bjob & b, int nu, int K, std::atomic<int> & ctr, F && fn) {
        if (nu <= 0) {
            return;
        }
        const int n_chunks = 16*K;
        for (int c = ctr.fetch_add(1, std::memory_order_relaxed); c < n_chunks; c = ctr.fetch_add(1, std::memory_order_relaxed)) {
            batch_share(b, nu, c, n_chunks, fn);
        }
    }

#if defined(MOE_CPU_X86_DISPATCH)
    // the batched job with moe_g32_tile (b.k_g): step 0 quantizes the input of every token (split by token), then
    // items (expert, 32-row group) in steps 1 and 3; step 1 quantizes each group's 32 values of h (one Q8_0 block)
    // into hq, so there is no F32 h
    void run_batch_g(const moe_cpu_bjob & b, int ith, uint64_t my_gen) {
        int nd, k, K;
        thread_place(b.shard, b.n_nodes, ith, nd, k, K);
        static thread_local std::vector<uint8_t> scr_v;
        static thread_local std::vector<float>   gbuf;   // SwiGLU: the gate rows' results for one expert's pairs
        static thread_local std::vector<float>   hbuf;   // Q4_K down: 256 rows of h for one expert's pairs, a block_q8_K has one scale for all of them
        const size_t sb_up   = b.g_up == MOE_G_Q4_K ? moe_g16_q4k_scratch_bytes(b.n_embd) : moe_g16_scratch_bytes(b.n_embd);
        const size_t sb_down = b.g_down == MOE_G_Q4_K ? moe_g16_q4k_scratch_bytes(b.n_ff) : moe_g16_scratch_bytes(b.n_ff);
        const size_t sb      = std::max(sb_up, sb_down);
        if (scr_v.size() < 2*sb + 64) {
            scr_v.resize(2*sb + 64);
        }
        uint8_t * scr0 = (uint8_t *) (((uintptr_t) scr_v.data() + 63) & ~(uintptr_t) 63);
        uint8_t * scr1 = scr0 + sb;
        constexpr int TT = moe_g32_tok;

        // step 0: the input of tokens [t0, t1), quantized to q8g (MXFP4) or block_q8_K (Q4_K)
        {
            const int t0 = (int) ((int64_t) b.n_tok * ith / n_threads);
            const int t1 = (int) ((int64_t) b.n_tok * (ith + 1) / n_threads);
            for (int t = t0; t < t1; ++t) {
                const float * xt = b.x + (size_t) t*b.x_ld;
                uint8_t * dst = (uint8_t *) b.xq + (size_t) t*b.xq_bytes;
                if (b.g_up == MOE_G_Q4_K) {
                    moe_quantize_row_q8_K_avx2(xt, dst, b.n_embd);
                } else {
                    for (int64_t q = 0; q < b.n_embd/32; ++q) {
                        moe_q8g_quant32(xt + q*32, b.n_embd, q, dst);
                    }
                }
            }
        }
        barrier(arrived, bar_gen, my_gen);
        if (ith == 0) { bt1.store(moe_now_ns(), std::memory_order_relaxed); }

        const uint64_t tb1 = moe_now_ns();
        // step 1: this node's up (and gate) rows, by 32-row group -> h -> hq
        {
            const int f0 = b.shard ? moe_shard_lo(b.n_ff, nd, b.n_nodes)     : 0;
            const int f1 = b.shard ? moe_shard_lo(b.n_ff, nd + 1, b.n_nodes) : b.n_ff;
            const bool iq4_down = b.g_down == MOE_G_IQ4_NL;
            const bool q4k_up   = b.g_up   == MOE_G_Q4_K;
            const bool q4k_down = b.g_down == MOE_G_Q4_K;
            const int  n_sub    = q4k_down ? 256/32 : 1; // 32-row groups per item
            batch_dyn(b, (f1 - f0) / (32*n_sub), K, const_cast<moe_cpu_bjob &>(b).next1[nd].v, [&](int e, int i0, int i1) {
                const int u0 = i0*n_sub, u1 = i1*n_sub;
                const int p0 = b.off[e], np = b.off[e + 1] - p0;
                if (q4k_down && hbuf.size() < (size_t) np*256) {
                    hbuf.resize((size_t) np*256);
                }
                // the values [r, r + 32) of h of pair p, quantized for the down rows
                auto put_h = [&](const float * h, int p, int r) {
                    uint8_t * hq = b.hq + (size_t) p*b.hq_row;
                    if (q4k_down) {
                        float * hb = hbuf.data() + (size_t) (p - p0)*256;
                        memcpy(hb + r%256, h, 32*sizeof(float));
                        if (r%256 == 256 - 32) {
                            moe_quantize_row_q8_K_avx2(hb, hq + (size_t) (r/256)*b.blk_bytes, 256);
                        }
                    } else if (iq4_down) {
                        moe_q8g_quant32<-128>(h, b.n_ff, r/32, hq);
                    } else {
                        moe_q8g_quant32<-12>(h, b.n_ff, r/32, hq);
                    }
                };
                const uint8_t * wu = b.up  [nd*b.n_exp + e];
                const uint8_t * wg = b.gate[nd*b.n_exp + e];
                if (!b.relu_sqr && gbuf.size() < (size_t) np*32) {
                    gbuf.resize((size_t) np*32);
                }
                for (int u = u0; u < u1; ++u) {
                    const int r = f0 + 32*u;
                    const uint8_t * xs[TT];
                    float * outs[TT];
                    // Q4_K with T=1 token: gate and up intentionally use ggml vec_dot on native block_q8_K here
                    // because 16-row transpose unpack costs more than 1 dot per row.
                    // MEASURED (44 threads, 512 experts of 640 x 2560, cold DRAM), vec_dot vs tiled:
                    //   Q4_K gate+up: T=1 6.28 vs 7.41 ms (0.85x), T=2 8.05 vs 7.50 (1.07x), T=3 10.45 vs 7.65 (1.37x), T=4 12.88 vs 7.82 (1.65x)
                    //   IQ4_NL down:  T=1 4.38 vs 4.11 ms (1.07x), T=2 6.72 vs 4.19 (1.60x), T=3  8.65 vs 4.27 (2.02x), T=4 10.98 vs 4.40 (2.49x)
                    if (q4k_up && np == 1) {
                        const uint8_t * x0 = b.xq + (size_t) b.ptok[p0]*b.xq_bytes;
                        alignas(64) float u32[32], g32[32], h[32];
                        for (int rr = 0; rr < 32; ++rr) {
                            b.vd_up(b.n_embd, &u32[rr], 0, wu + (size_t) (r + rr)*b.up_row, 0, x0, 0, 1);
                        }
                        if (b.relu_sqr) {
                            moe_relu_sqr32(u32, h, b.limit);
                        } else {
                            for (int rr = 0; rr < 32; ++rr) {
                                b.vd_gate(b.n_embd, &g32[rr], 0, wg + (size_t) (r + rr)*b.gate_row, 0, x0, 0, 1);
                            }
                            moe_swiglu32(g32, u32, h, b.limit);
                        }
                        put_h(h, p0, r);
                        continue;
                    }
                    if (!b.relu_sqr) {
                        if (q4k_up) {
                            moe_g16_unpack_q4k(wg + (size_t) r*b.gate_row,        b.gate_row, b.n_embd, scr0);
                            moe_g16_unpack_q4k(wg + (size_t) (r + 16)*b.gate_row, b.gate_row, b.n_embd, scr1);
                        } else {
                            moe_g16_unpack(wg + (size_t) r*b.gate_row,        b.gate_row, b.n_embd, scr0);
                            moe_g16_unpack(wg + (size_t) (r + 16)*b.gate_row, b.gate_row, b.n_embd, scr1);
                        }
                        for (int q = 0; q < np; q += TT) {
                            const int T = std::min(TT, np - q);
                            for (int t = 0; t < T; ++t) {
                                xs[t]   = b.xq + (size_t) b.ptok[p0 + q + t]*b.xq_bytes;
                                outs[t] = gbuf.data() + (size_t) (q + t)*32;
                            }
                            if (q4k_up) {
                                moe_g32_tile_q4k_n(T, scr0, scr1, b.n_embd, xs, outs);
                            } else {
                                moe_g32_tile_n(T, scr0, scr1, b.n_embd, xs, outs);
                            }
                        }
                    }
                    if (q4k_up) {
                        moe_g16_unpack_q4k(wu + (size_t) r*b.up_row,        b.up_row, b.n_embd, scr0);
                        moe_g16_unpack_q4k(wu + (size_t) (r + 16)*b.up_row, b.up_row, b.n_embd, scr1);
                    } else {
                        moe_g16_unpack(wu + (size_t) r*b.up_row,        b.up_row, b.n_embd, scr0);
                        moe_g16_unpack(wu + (size_t) (r + 16)*b.up_row, b.up_row, b.n_embd, scr1);
                    }
                    alignas(64) float ub[TT][32];
                    for (int q = 0; q < np; q += TT) {
                        const int T = std::min(TT, np - q);
                        for (int t = 0; t < T; ++t) {
                            xs[t]   = b.xq + (size_t) b.ptok[p0 + q + t]*b.xq_bytes;
                            outs[t] = ub[t];
                        }
                        if (q4k_up) {
                            moe_g32_tile_q4k_n(T, scr0, scr1, b.n_embd, xs, outs);
                        } else {
                            moe_g32_tile_n(T, scr0, scr1, b.n_embd, xs, outs);
                        }
                        for (int t = 0; t < T; ++t) {
                            alignas(64) float h[32];
                            if (b.relu_sqr) {
                                moe_relu_sqr32(ub[t], h, b.limit);
                            } else {
                                moe_swiglu32(gbuf.data() + (size_t) (q + t)*32, ub[t], h, b.limit);
                            }
                            put_h(h, p0 + q + t, r);
                        }
                    }
                }
            });
        }
        const uint64_t te1 = moe_now_ns();
        barrier(arrived2, bar2_gen, my_gen);
        if (ith == 0) { bt2.store(moe_now_ns(), std::memory_order_relaxed); }

        const uint64_t tb3 = moe_now_ns();
        // step 3: this node's output rows, by 32-row group of every expert
        {
            const int nl = (b.n_embd + 15) / 16;
            const int R0 = b.shard ? std::min(b.n_embd, moe_shard_lo(nl, nd, b.n_nodes) * 16)     : 0;
            const int R1 = b.shard ? std::min(b.n_embd, moe_shard_lo(nl, nd + 1, b.n_nodes) * 16) : b.n_embd;
            const bool iq4_down = b.g_down == MOE_G_IQ4_NL;
            const bool q4k_down = b.g_down == MOE_G_Q4_K;
            batch_dyn(b, (R1 - R0) / 32, K, const_cast<moe_cpu_bjob &>(b).next3[nd].v, [&](int e, int u0, int u1) {
                const int p0 = b.off[e], np = b.off[e + 1] - p0;
                const uint8_t * wd = b.down[nd*b.n_exp + e];
                for (int u = u0; u < u1; ++u) {
                    const int r = R0 + 32*u;
                    if (q4k_down && np == 1) { // as in step 1
                        for (int rr = r; rr < r + 32; ++rr) {
                            b.vd_down(b.n_ff, b.pout[p0] + rr, 0, wd + (size_t) rr*b.down_row, 0, b.hq + (size_t) p0*b.hq_row, 0, 1);
                        }
                        continue;
                    }
                    if (q4k_down) {
                        moe_g16_unpack_q4k(wd + (size_t) r*b.down_row,        b.down_row, b.n_ff, scr0);
                        moe_g16_unpack_q4k(wd + (size_t) (r + 16)*b.down_row, b.down_row, b.n_ff, scr1);
                    } else if (iq4_down) {
                        moe_g16_unpack_iq4nl(wd + (size_t) r*b.down_row,        b.down_row, b.n_ff, scr0);
                        moe_g16_unpack_iq4nl(wd + (size_t) (r + 16)*b.down_row, b.down_row, b.n_ff, scr1);
                    } else {
                        moe_g16_unpack(wd + (size_t) r*b.down_row,        b.down_row, b.n_ff, scr0);
                        moe_g16_unpack(wd + (size_t) (r + 16)*b.down_row, b.down_row, b.n_ff, scr1);
                    }
                    const uint8_t * xs[TT];
                    float * outs[TT];
                    for (int q = 0; q < np; q += TT) {
                        const int T = std::min(TT, np - q);
                        for (int t = 0; t < T; ++t) {
                            xs[t]   = b.hq + (size_t) (p0 + q + t)*b.hq_row;
                            outs[t] = b.pout[p0 + q + t] + r;
                        }
                        if (q4k_down) {
                            moe_g32_tile_q4k_n(T, scr0, scr1, b.n_ff, xs, outs);
                        } else {
                            moe_g32_tile_n(T, scr0, scr1, b.n_ff, xs, outs);
                        }
                    }
                }
            });
        }
        if ((size_t) ith < bbusy.size()) {
            bbusy[ith].s1 = te1 - tb1;
            bbusy[ith].s3 = moe_now_ns() - tb3;
        }

        // step 4 (weighted sum): tokens [t0, t1), each the sum of its pairs' rows with the router weights
        if (b.out_sum != nullptr) {
            barrier(arrived4, bar4_gen, b.gen4);
            const int t0 = (int) ((int64_t) b.n_tok * ith / n_threads);
            const int t1 = (int) ((int64_t) b.n_tok * (ith + 1) / n_threads);
            const float * rows[64];
            for (int t = t0; t < t1; ++t) {
                for (int k = 0; k < b.n_used; ++k) {
                    const int p = b.pidx[(size_t) t*b.n_used + k];
                    rows[k] = p < 0 ? nullptr : b.pout[p];
                }
                moe_wsum_rows(b.out_sum + (size_t) t*b.n_out, rows, b.w + (size_t) t*b.n_used, b.n_used, b.n_out);
            }
        }
    }
#endif

    void run_batch(const moe_cpu_bjob & b, int ith, uint64_t my_gen) {
        if (ith == 0) { bt0.store(moe_now_ns(), std::memory_order_relaxed); }
#if defined(MOE_CPU_X86_DISPATCH)
        if (b.k_g) {
            run_batch_g(b, ith, my_gen);
            return;
        }
#endif
        int nd, k, K;
        thread_place(b.shard, b.n_nodes, ith, nd, k, K);
        const int nth = n_threads;

        // step 1: this node's rows [f0, f1) of every expert; thread k of K takes an even share of the cost,
        // where a row of expert e costs (pairs of e + 1): one dot per pair, plus reading the row
        {
            const int f0 = b.shard ? moe_shard_lo(b.n_ff, nd, b.n_nodes)     : 0;
            const int f1 = b.shard ? moe_shard_lo(b.n_ff, nd + 1, b.n_nodes) : b.n_ff;
            const int nr = f1 - f0;
            const int64_t C  = b.cost[b.n_exp] * nr;
            const int64_t c0 = C * k / K;
            const int64_t c1 = C * (k + 1) / K;
            // first item at or after cost c: expert e, row offset
            auto locate = [&](int64_t c, int & e, int & r) {
                e = (int) (std::upper_bound(b.cost.begin(), b.cost.begin() + b.n_exp + 1, c / nr) - b.cost.begin()) - 1;
                e = std::min(std::max(e, 0), b.n_exp - 1);
                const int64_t per = b.cost[e + 1] - b.cost[e];          // cost of one row of e
                const int64_t rel = c - b.cost[e] * nr;                 // cost into expert e
                r = (int) std::min<int64_t>(nr, (rel + per - 1) / per);
                if (r >= nr) { e++; r = 0; }
            };
            int e0, r0, e1, r1;
            locate(c0, e0, r0);
            locate(c1, e1, r1);
            if (k == K - 1) { e1 = b.n_exp; r1 = 0; }
            for (int e = e0; e < b.n_exp && (e < e1 || (e == e1 && r1 > 0)); ++e) {
                const int ra = e == e0 ? r0 : 0;
                const int rb = e == e1 ? r1 : nr;
                const uint8_t * wu = b.up  [nd*b.n_exp + e];
                const uint8_t * wg = b.gate[nd*b.n_exp + e];
                for (int i = ra; i < rb; ++i) {
                    const int r = f0 + i;
                    const uint8_t * ru = wu + (size_t) r*b.up_row;
#if defined(MOE_CPU_X86_DISPATCH)
                    if (b.k_up) {
                        for (int p0 = b.off[e]; p0 < b.off[e + 1]; p0 += 8) {
                            const int T = std::min(8, b.off[e + 1] - p0);
                            const uint8_t * xs[8];
                            for (int t = 0; t < T; ++t) {
                                xs[t] = b.xq + (size_t) b.ptok[p0 + t]*b.xq_bytes;
                            }
                            float u[8], g[8];
                            moe_dot_mxfp4_q8p(b.n_embd, ru, xs, T, u);
                            if (b.relu_sqr) {
                                for (int t = 0; t < T; ++t) {
                                    b.hf[(size_t) (p0 + t)*b.n_ff + r] = moe_relu_sqr(u[t], b.limit);
                                }
                                continue;
                            }
                            moe_dot_mxfp4_q8p(b.n_embd, wg + (size_t) r*b.gate_row, xs, T, g);
                            for (int t = 0; t < T; ++t) {
                                b.hf[(size_t) (p0 + t)*b.n_ff + r] = moe_swiglu(g[t], u[t], b.limit);
                            }
                        }
                        continue;
                    }
#endif
                    for (int p = b.off[e]; p < b.off[e + 1]; ++p) {
                        const uint8_t * x = b.xq + (size_t) b.ptok[p]*b.xq_bytes;
                        float u;
                        b.vd_up(b.n_embd, &u, 0, ru, 0, x, 0, 1);
                        if (b.relu_sqr) {
                            b.hf[(size_t) p*b.n_ff + r] = moe_relu_sqr(u, b.limit);
                            continue;
                        }
                        float g;
                        b.vd_gate(b.n_embd, &g, 0, wg + (size_t) r*b.gate_row, 0, x, 0, 1);
                        b.hf[(size_t) p*b.n_ff + r] = moe_swiglu(g, u, b.limit);
                    }
                }
            }
        }
        barrier(arrived, bar_gen, my_gen);
        if (ith == 0) { bt1.store(moe_now_ns(), std::memory_order_relaxed); }

        // step 2: quantize h, all threads
        {
            const int nb = b.n_ff / b.blk;
            const int64_t B = (int64_t) b.n_pair * nb;
            const int64_t a = B * ith / nth;
            const int64_t z = B * (ith + 1) / nth;
            for (int64_t i = a; i < z; ++i) {
                const int64_t p = i / nb;
                const int64_t q = i % nb;
                if (b.k_down) {
                    uint8_t blk[34];
                    b.q_h(b.hf + p*b.n_ff + q*b.blk, blk, b.blk);
                    moe_q8p_block(blk, b.n_ff, q, b.hq + p*b.hq_row);
                    continue;
                }
                b.q_h(b.hf + p*b.n_ff + q*b.blk, b.hq + p*b.hq_row + q*b.blk_bytes, b.blk);
            }
        }
        barrier(arrived2, bar2_gen, my_gen);
        if (ith == 0) { bt2.store(moe_now_ns(), std::memory_order_relaxed); }

        // step 3: this node's whole 64-byte lines of the outputs, split among its threads; every expert for those rows
        {
            const int nl = (b.n_embd + 15) / 16;
            const int L0 = b.shard ? moe_shard_lo(nl, nd, b.n_nodes)     : 0;
            const int L1 = b.shard ? moe_shard_lo(nl, nd + 1, b.n_nodes) : nl;
            const int r0 = std::min(b.n_embd, (L0 + (int) ((int64_t) (L1 - L0) * k / K)) * 16);
            const int r1 = std::min(b.n_embd, (L0 + (int) ((int64_t) (L1 - L0) * (k + 1) / K)) * 16);
            for (int e = 0; e < b.n_exp && r1 > r0; ++e) {
                const uint8_t * wd = b.down[nd*b.n_exp + e];
                for (int r = r0; r < r1; ++r) {
                    const uint8_t * rd = wd + (size_t) r*b.down_row;
#if defined(MOE_CPU_X86_DISPATCH)
                    if (b.k_down) {
                        for (int p0 = b.off[e]; p0 < b.off[e + 1]; p0 += 8) {
                            const int T = std::min(8, b.off[e + 1] - p0);
                            const uint8_t * xs[8];
                            float y[8];
                            for (int t = 0; t < T; ++t) {
                                xs[t] = b.hq + (size_t) (p0 + t)*b.hq_row;
                            }
                            moe_dot_mxfp4_q8p(b.n_ff, rd, xs, T, y);
                            for (int t = 0; t < T; ++t) {
                                b.pout[p0 + t][r] = y[t];
                            }
                        }
                        continue;
                    }
#endif
                    for (int p = b.off[e]; p < b.off[e + 1]; ++p) {
                        b.vd_down(b.n_ff, b.pout[p] + r, 0, rd, 0, b.hq + (size_t) p*b.hq_row, 0, 1);
                    }
                }
            }
        }
    }

    void run(const moe_cpu_job & j, int ith, uint64_t my_gen) {
        if (j.batch != nullptr) {
            run_batch(*j.batch, ith, my_gen);
            return;
        }
        if (j.n_miss == 0) {
            // keep the monotonic barrier counters in step with the job count
            barrier(arrived, bar_gen, my_gen);
            barrier(arrived2, bar2_gen, my_gen);
            return;
        }
        const int nth = n_threads;
        const int nd  = j.shard ? thr_node[ith] : node_of_this_thread(j.n_nodes);

        // phase 1: gate/up -> swiglu -> quantized h, by (miss, block)
#if defined(MOE_CPU_X86_DISPATCH)
        if (j.gemv) {
            GGML_ASSERT(j.per_row && j.mode == 2 && j.xq_bytes <= moe_cpu_job::max_xg_row);  // hq holds q8g vectors: no vec_dot
            alignas(64) uint8_t x_loc[moe_cpu_job::max_xg_row];
            moe_copy_spread(x_loc, j.xq_gate, j.xq_bytes, ith, nth);
            const int f0 = j.shard ? moe_shard_lo(j.n_ff, nd, j.n_nodes)     : 0;
            const int f1 = j.shard ? moe_shard_lo(j.n_ff, nd + 1, j.n_nodes) : j.n_ff;
            const int k  = j.shard ? thr_rank[ith] : ith;
            const int K  = j.shard ? node_cnt[nd]  : nth;
            const int ng = (f1 - f0)/32;
            const int G  = j.n_miss*ng;
            for (int i = (int) ((int64_t) G*k/K); i < (int) ((int64_t) G*(k + 1)/K); ++i) {
                const int m = i/ng;
                const int r = f0 + (i % ng)*32;
                alignas(64) float u[32], g[32], h[32];
                moe_gemv_mxfp4_rows(32, j.n_embd, j.up[nd][m] + (size_t) r*j.up_row, j.up_row, x_loc, u);
                if (j.relu_sqr) {
                    moe_relu_sqr32(u, h, j.limit);
                } else {
                    moe_gemv_mxfp4_rows(32, j.n_embd, j.gate[nd][m] + (size_t) r*j.gate_row, j.gate_row, x_loc, g);
                    moe_swiglu32(g, u, h, j.limit);
                }
                moe_q8g_quant32(h, j.n_ff, r/32, j.hq + (size_t) m*j.hq_row);
            }
        } else
#endif
        {
            const int nb = j.n_ff / j.blk;
            const int n_items = j.n_miss * nb;
            const int i0 = (int) ((int64_t) n_items * ith / nth);
            const int i1 = (int) ((int64_t) n_items * (ith + 1) / nth);
            float h[256];
            // private copies of the quantized input, for the same reason as hq in phase 2: the poster
            // wrote it a moment ago on another core, and 44 threads dotting against that shared copy
            // was measured to stall far beyond what one memcpy per thread costs
            alignas(64) uint8_t xg_loc[8192];
            alignas(64) uint8_t xu_loc[8192];
            const void * xg = j.xq_gate;
            const void * xu = j.xq_up;
            if ((i1 > i0 || j.mode == 2) && !j.f32 && j.xq_bytes <= sizeof(xg_loc)) {
                moe_copy_spread(xg_loc, j.xq_gate, j.xq_bytes, ith, nth);
                xg = xg_loc;
                if (j.xq_up == j.xq_gate) {
                    xu = xg_loc;
                } else {
                    moe_copy_spread(xu_loc, j.xq_up, j.xq_bytes, ith, nth);
                    xu = xu_loc;
                }
            }
            if (j.f32) {
                std::vector<float> row(std::max(j.n_embd, j.n_ff));
                for (int i = i0; i < i1; ++i) {
                    const int m = i / nb;
                    const int b = i % nb;
                    for (int k = 0; k < j.blk; ++k) {
                        const int r = b*j.blk + k;
                        double g = 0.0, u = 0.0;
                        j.tf_up(j.up[nd][m] + r*j.up_row, row.data(), j.n_embd);
                        for (int c = 0; c < j.n_embd; ++c) { u += (double) row[c]*j.x[c]; }
                        if (j.relu_sqr) {
                            j.hf[m*j.n_ff + r] = moe_relu_sqr((float) u, j.limit);
                            continue;
                        }
                        j.tf_gate(j.gate[nd][m] + r*j.gate_row, row.data(), j.n_embd);
                        for (int c = 0; c < j.n_embd; ++c) { g += (double) row[c]*j.x[c]; }
                        if (j.limit > 0.0f) {
                            g = std::min(g, (double) j.limit);
                            u = std::clamp(u, (double) -j.limit, (double) j.limit);
                        }
                        j.hf[m*j.n_ff + r] = (float) (g/(1.0 + exp(-g)) * u);
                    }
                }
            } else if (j.mode == 2) {
                // even split of all (miss, row) pairs: thread ith takes rows [a, b) of the concatenation;
                // in shard mode the concatenation is of this node's rows [f0, f1) and split among its threads
                const int f0 = j.shard ? moe_shard_lo(j.n_ff, nd, j.n_nodes)     : 0;
                const int f1 = j.shard ? moe_shard_lo(j.n_ff, nd + 1, j.n_nodes) : j.n_ff;
                const int k  = j.shard ? thr_rank[ith] : ith;
                const int K  = j.shard ? node_cnt[nd]  : nth;
                const int nr = f1 - f0;
                const int R = j.n_miss * nr;
                const int a = (int) ((int64_t) R * k / K);
                const int b = (int) ((int64_t) R * (k + 1) / K);
                for (int i = (j.dbg & 1) ? b : a; i < b; ++i) {
                    const int m = i / nr;
                    const int r = f0 + i % nr;
                    float g, u;
                    j.vd_up(j.n_embd, &u, 0, j.up[nd][m] + (size_t) r*j.up_row, 0, xu, 0, 1);
                    if (j.relu_sqr) {
                        j.hf[(size_t) m*j.n_ff + r] = moe_relu_sqr(u, j.limit);
                        continue;
                    }
                    j.vd_gate(j.n_embd, &g, 0, j.gate[nd][m] + (size_t) r*j.gate_row, 0, xg, 0, 1);
                    j.hf[(size_t) m*j.n_ff + r] = moe_swiglu(g, u, j.limit);
                }

            } else
            for (int i = (j.dbg & 1) ? i1 : i0; i < i1; ++i) {
                const int m = i / nb;
                const int b = i % nb;
                for (int k = 0; k < j.blk; ++k) {
                    const int r = b*j.blk + k;
                    float g, u;
                    j.vd_up(j.n_embd, &u, 0, j.up[nd][m] + r*j.up_row, 0, xu, 0, 1);
                    if (j.relu_sqr) {
                        h[k] = moe_relu_sqr(u, j.limit);
                        continue;
                    }
                    j.vd_gate(j.n_embd, &g, 0, j.gate[nd][m] + r*j.gate_row, 0, xg, 0, 1);
                    h[k] = moe_swiglu(g, u, j.limit);
                }
                j.q_h(h, j.hq + m*j.hq_row + b*j.blk_bytes, j.blk);
            }
        }

        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == my_gen*(uint64_t) nth) {
            t_bar.store(moe_now_ns(), std::memory_order_relaxed);
            bar_gen.store(my_gen, std::memory_order_release);
        } else {
            while (bar_gen.load(std::memory_order_acquire) < my_gen) {
                MOE_CPU_PAUSE();
            }
        }

        // the second barrier runs for EVERY job (the counters are monotonic), the quantize only in mode 2
        {
            if (j.mode == 2 && !j.f32 && !j.gemv && j.n_miss > 0) {
            // quantize h to the down projection's vec_dot type in parallel, block by block, so phase 2
            // copies 680 bytes per miss instead of 2.5 KB of F32 (the copy is contended, see below)
            const int nb = j.n_ff / j.blk;
            const int B  = j.n_miss * nb;
            const int a  = (int) ((int64_t) B * ith / nth);
            const int b  = (int) ((int64_t) B * (ith + 1) / nth);
            for (int i = a; i < b; ++i) {
                const int m = i / nb;
                const int k = i % nb;
                j.q_h(j.hf + (size_t) m*j.n_ff + k*j.blk, j.hq + m*j.hq_row + k*j.blk_bytes, j.blk);
            }
            }
            if (arrived2.fetch_add(1, std::memory_order_acq_rel) + 1 == my_gen*(uint64_t) nth) {
                bar2_gen.store(my_gen, std::memory_order_release);
            } else {
                while (bar2_gen.load(std::memory_order_acquire) < my_gen) {
                    MOE_CPU_PAUSE();
                }
            }
        }

        // phase 2: down rows, weighted and summed over the misses
        if (!dbg_p2b.empty()) { dbg_p2b[ith] = moe_now_ns(); }
        if (j.f32) {
            // whole 64-byte lines of out per thread, so no two threads write the same line
            const int nl = (j.n_embd + 15) / 16;
            const int r0 = std::min(j.n_embd, (int) ((int64_t) nl * ith / nth) * 16);
            const int r1 = std::min(j.n_embd, (int) ((int64_t) nl * (ith + 1) / nth) * 16);
            std::vector<float> row(j.n_ff);
            for (int r = r0; r < r1; ++r) {
                double acc = 0.0;
                for (int m = 0; m < j.n_miss; ++m) {
                    j.tf_down(j.down[nd][m] + r*j.down_row, row.data(), j.n_ff);
                    double d = 0.0;
                    for (int c = 0; c < j.n_ff; ++c) { d += (double) row[c]*j.hf[m*j.n_ff + c]; }
                    if (j.per_row) {
                        j.out_rows[m][r] = (float) d;
                    }
                    acc += j.wt[m]*d;
                }
                if (!j.per_row) {
                    j.out[r] = (float) acc;
                }
            }
        } else if (j.mode == 2) {
            // a private copy of every miss's quantized h (written moments ago by all the other threads:
            // copy first, never dot against the shared buffer -- see moe_copy_spread), then this
            // thread's own output rows over ALL the misses, so out is written with no reduction step
            alignas(64) uint8_t hqloc[moe_cpu_job::max_miss_local][moe_cpu_job::max_hq_row];
            const int nm = j.n_miss;
            GGML_ASSERT(nm <= moe_cpu_job::max_miss_local && j.hq_row <= sizeof(hqloc[0]));
            const int nl = (j.n_embd + 15) / 16;   // whole 64-byte lines of out per thread
            // shard mode: this node's lines [L0, L1), split among its threads
            const int L0 = j.shard ? moe_shard_lo(nl, nd, j.n_nodes)     : 0;
            const int L1 = j.shard ? moe_shard_lo(nl, nd + 1, j.n_nodes) : nl;
            const int k  = j.shard ? thr_rank[ith] : ith;
            const int K  = j.shard ? node_cnt[nd]  : nth;
            const int nln = L1 - L0;
            // the same lines of every miss for a thread, unless that gives one > 1.2x the mean. The other split made Qwen3.8-Flash-Next 2% slower
            // (80 lines for 22 threads: 1.1x; 3 runs each, 99 against 95 us per job); the MXFP4 kernel wants it for its 16-row groups
            const bool split_pairs = j.per_row && (j.gemv || (int64_t) ((nln + K - 1)/K)*K*10 > (int64_t) 12*nln);
            if (split_pairs) {
                // each miss has its own output, so split the (miss, line) pairs, not the lines of every miss alike: with 48 lines
                // for 22 threads (NemoChonk Flash) that gave a thread 2 or 3 lines of each miss, and phase 2 lasted 1.38x
                // the mean. A thread also copies the h of its own misses only. The same dots, so the same bits.
                const int64_t N = (int64_t) nm*nln;
                const int a = (int) (N*k/K);
                const int b = (int) (N*(k + 1)/K);
                for (int i = a; i < b; ) {
                    const int m  = i/nln;
                    const int e  = std::min(b, (m + 1)*nln);
                    const int r0 = std::min(j.n_embd, (L0 + i - m*nln)*16);
                    const int r1 = std::min(j.n_embd, (L0 + e - m*nln)*16);
                    moe_copy_spread(hqloc[0], j.hq + (size_t) m*j.hq_row, j.hq_row, ith, nth);
                    const uint8_t * w = j.down[nd][m] + (size_t) r0*j.down_row;
                    float * o = j.out_rows[m];
#if defined(MOE_CPU_X86_DISPATCH)
                    if (j.gemv) {
                        moe_gemv_mxfp4_rows(r1 - r0, j.n_ff, w, j.down_row, hqloc[0], o + r0);
                    } else
#endif
                    for (int r = r0; r < r1; ++r, w += j.down_row) {
                        j.vd_down(j.n_ff, o + r, 0, w, 0, hqloc[0], 0, 1);
                    }
                    i = e;
                }
            }
            const int r0 = std::min(j.n_embd, (L0 + (int) ((int64_t) (L1 - L0) * k / K)) * 16);
            const int r1 = std::min(j.n_embd, (L0 + (int) ((int64_t) (L1 - L0) * (k + 1) / K)) * 16);
            if (!split_pairs && r1 > r0) {
                for (int m = 0; m < nm; ++m) {
                    moe_copy_spread(hqloc[m], j.hq + m*j.hq_row, j.hq_row, ith, nth);
                }
                if (j.per_row) {
                    for (int m = 0; m < nm; ++m) {
                        float * o = j.out_rows[m];
                        for (int r = r0; r < r1; ++r) {
                            j.vd_down(j.n_ff, o + r, 0, j.down[nd][m] + (size_t) r*j.down_row, 0, hqloc[m], 0, 1);
                        }
                    }
                } else
                for (int r = r0; r < r1; ++r) {
                    float acc = 0.0f;
                    for (int m = 0; m < nm; ++m) {
                        float y;
                        j.vd_down(j.n_ff, &y, 0, j.down[nd][m] + (size_t) r*j.down_row, 0, hqloc[m], 0, 1);
                        acc += j.wt[m]*y;
                    }
                    j.out[r] = acc;
                }
            }
        } else {
            // items of (expert, contiguous block of rows), like phase 1, into per-expert outputs that the
            // last thread to finish reduces with the router weights (finish()). Splitting by ROWS across
            // all the misses -- every thread reading a slice of every expert -- MEASURED anti-scaling past
            // ~4 threads (44 threads: ~520 us for 3 experts' down, ~7x the per-row cost of a lone thread)
            // although the same dot over private per-thread regions scales to 152 GB/s at 44 threads: 44
            // interleaved streams inside the same few hundred KB thrash DRAM row buffers.
            const int rows = std::max(16, (int) (((int64_t) j.n_embd * j.n_miss / nth + 15) / 16 * 16));
            const int nb2  = (j.n_embd + rows - 1) / rows;
            const int n_items = j.n_miss * nb2;
            const int i0 = (int) ((int64_t) n_items * ith / nth);
            const int i1 = (int) ((int64_t) n_items * (ith + 1) / nth);
            for (int i = i0; i < i1; ++i) {
                const int m  = i / nb2;
                const int r0 = (i % nb2) * rows;
                const int r1 = std::min(j.n_embd, r0 + rows);
                const uint8_t * w  = j.down[nd][m];
                const uint8_t * hm = j.hq + m*j.hq_row;
                // read the activation from a PRIVATE copy. MEASURED (bench-moe-pool, 44 threads, 3 experts):
                // phase 2 took 300-600 us dotting straight against the shared hq that phase-1 threads had
                // just written across both sockets, 44 us against a per-item memcpy of the same 680 bytes.
                alignas(64) uint8_t hloc[4096];
                if (j.hq_row <= sizeof(hloc)) {
                    memcpy(hloc, hm, j.hq_row);
                    hm = hloc;
                }
                float * y = j.ybuf + (size_t) m*j.n_embd;
                if (j.dbg & 2) {
                    for (int r = r0; r < r1; ++r) {
                        const uint64_t * p = (const uint64_t *) (w + (size_t) r*j.down_row);
                        uint64_t a = 0;
                        for (size_t k = 0; k < j.down_row/8; ++k) { a += p[k]; }
                        y[r] = (float) a;
                    }
                } else
                for (int r = r0; r < r1; ++r) {
                    j.vd_down(j.n_ff, y + r, 0, w + (size_t) r*j.down_row, 0, hm, 0, 1);
                }
            }
        }
        if (!dbg_p2e.empty()) { dbg_p2e[ith] = moe_now_ns(); }
    }
};

// "0-15", "0-46:2", "0,2,4"
inline std::vector<int> moe_parse_cpu_list(const char * s) {
    std::vector<int> res;
    if (s == nullptr) {
        return res;
    }
    const std::string str(s);
    size_t pos = 0;
    while (pos < str.size()) {
        size_t end = str.find(',', pos);
        if (end == std::string::npos) {
            end = str.size();
        }
        const std::string tok = str.substr(pos, end - pos);
        const size_t dash = tok.find('-');
        if (!tok.empty()) {
            if (dash == std::string::npos) {
                res.push_back(atoi(tok.c_str()));
            } else {
                const int a = atoi(tok.substr(0, dash).c_str());
                std::string rest = tok.substr(dash + 1);
                int step = 1;
                const size_t colon = rest.find(':');
                if (colon != std::string::npos) {
                    step = std::max(1, atoi(rest.substr(colon + 1).c_str()));
                    rest = rest.substr(0, colon);
                }
                const int b = atoi(rest.c_str());
                for (int c = a; c <= b; c += step) {
                    res.push_back(c);
                }
            }
        }
        pos = end + 1;
    }
    return res;
}



// The CPU share of the MoE cache through the pool: llama_moe_cache's host part calls serve() for the
// misses that the device left to the host in one layer (up to 8 tokens), and the pool computes them
// with node-local weights (mirror) instead of a ggml CPU graph. Enabled with GGML_MOE_CPU_THREADS.
//   GGML_MOE_CPU_THREADS=N   pool threads (0 or unset: off, the ggml CPU graph computes the share)
//   GGML_MOE_CPU_CPUS=list   pin thread i to the i-th CPU of the list, e.g. 4-47
//   GGML_MOE_CPU_MIRROR=1    copy the host experts to every NUMA node (2x their size per extra node)
//   GGML_MOE_CPU_MIRROR=2    a second copy of the host experts, split by rows over the NUMA nodes
//   GGML_MOE_CPU_MIRROR=3    the same split without a copy: the experts are loaded to pages on those nodes
//   GGML_MOE_CPU_SPIN_US=N   idle spin before a thread sleeps (default 3000)
//   GGML_MOE_CPU_MODE=0      blocked items instead of balanced rows
//   GGML_MOE_CPU_F32=1       F32 reference (dequantized weights, no activation quantization)
struct moe_cpu_server {
    struct layer {
        const ggml_tensor * gate = nullptr;
        const ggml_tensor * up   = nullptr; // == gate for a fused gate_up tensor (up rows follow the gate rows)
        const ggml_tensor * down = nullptr;
        size_t up_off = 0;                  // byte offset of the up rows inside an expert of `up`
        float limit = 0.0f;                 // swiglu clamp limit, 0 = none; the tanh limit of relu_sqr
        bool relu_sqr = false;              // gate-less relu^2 experts: gate == up and is never read
    };

    struct scratch {
        moe_cpu_job job;
        std::vector<uint8_t> xqg, xqu, hq;
        std::vector<float> hf, ybuf;
    };

    std::unique_ptr<moe_cpu_pool> pool;
    std::vector<layer> layers;
    std::vector<scratch> tok; // per token of a call
    int  mode = 2;
    bool f32  = false;
    bool no_gemv = false; // GGML_MOE_CPU_NO_GEMV=1: MXFP4 single-token jobs with ggml's vec_dot

    int n_nodes = 1;
    std::vector<int> cpu_node;
    std::unordered_map<const ggml_tensor *, std::vector<uint8_t *>> mirror;
    // shard mode: per tensor, per node, a pointer p and expert stride such that p + e*stride + r*nb[1] is row r of
    // expert e for the rows of that node's share (the buffer holds only those rows)
    std::unordered_map<const ggml_tensor *, std::vector<std::pair<uint8_t *, size_t>>> shard;
    std::vector<std::pair<void *, size_t>> mirror_maps;

    // serve_batch: the job and its buffers, reused
    // uninitialized memory from a 64-byte boundary; the threads that write it first fault its pages in
    struct raw_buf {
        void * p   = nullptr;
        size_t cap = 0;
        raw_buf() = default;
        raw_buf(const raw_buf &) = delete;
        raw_buf & operator=(const raw_buf &) = delete;
        ~raw_buf() { free(p); }
        // room for n bytes; when it has to grow, for n_max (the old content is lost)
        void * get(size_t n, size_t n_max) {
            if (n > cap) {
                free(p);
                cap = (std::max(n, n_max) + 4095) & ~(size_t) 4095;
                p   = aligned_alloc(4096, cap);
                GGML_ASSERT(p != nullptr);
            }
            return p;
        }
    };
    struct batch_scratch {
        moe_cpu_bjob job;
        moe_cpu_job  carrier;
        std::vector<int> cnt, slot, fill;
        // the pairs' buffers: never cleared, never copied. The job writes every element that it reads, and the number of pairs changes
        // with every layer: as std::vectors, resized per call, they cost 3.9 ms of a 34 ms call (NemoChonk Flash), on one thread
        raw_buf xq, hq, hf, prow;
    } bat;

    // stats
    size_t   n_calls = 0, n_jobs = 0, n_miss = 0;
    uint64_t ns = 0;
    size_t   n_bcalls = 0, n_btok = 0, n_bpair = 0, n_bexp = 0;
    uint64_t n_sum_jobs = 0; // batched weighted-sum jobs posted (the generation of the pool's step-4 barrier)
    // pairs of the 64 and 128 experts with the most tokens in each batched call (how much of the work the fewest weights hold)
    size_t   n_btop64 = 0, n_btop128 = 0;
    uint64_t bns = 0, bns_prep = 0, bns_s1 = 0, bns_s2 = 0, bns_s3 = 0;
    // moe_g32_tile jobs: per-thread busy time in steps 1 and 3, mean over threads and max, summed over calls
    size_t   n_gcalls = 0;
    uint64_t gns_s1_mean = 0, gns_s1_max = 0, gns_s3_mean = 0, gns_s3_max = 0;

    static int env_int(const char * name, int def) {
        const char * v = getenv(name);
        return v && *v ? atoi(v) : def;
    }

    static int threads_from_env() {
        return std::max(0, env_int("GGML_MOE_CPU_THREADS", 0));
    }

    explicit moe_cpu_server(size_t n_layer, int max_tokens) : layers(n_layer), tok(max_tokens) {
        cpu_node = read_cpu_node(n_nodes);
        mode = env_int("GGML_MOE_CPU_MODE", 2) == 0 ? 0 : 2;
        f32  = env_int("GGML_MOE_CPU_F32", 0) != 0;
        no_gemv = env_int("GGML_MOE_CPU_NO_GEMV", 0) != 0;
    }

    ~moe_cpu_server() {
        pool.reset();
#if defined(__linux__)
        for (auto & [p, sz] : mirror_maps) {
            munmap(p, sz);
        }
#endif
    }

    // a layer whose experts are a plain SwiGLU FFN (or, with relu_sqr, a gate-less relu^2 FFN) of host tensors with CPU
    // vec_dot kernels; else false (the ggml graph serves it)
    bool set_layer(int il, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down, const ggml_tensor * gate_up,
            float limit = 0.0f, bool relu_sqr = false) {
        layer l;
        l.limit = limit;
        l.relu_sqr = relu_sqr;
        if (relu_sqr) {
            if (gate != nullptr || gate_up != nullptr) {
                return false;
            }
            l.gate = l.up = up;
        } else if (gate_up != nullptr) {
            l.gate = l.up = gate_up;
            l.up_off = (size_t) (gate_up->ne[1]/2) * gate_up->nb[1];
        } else {
            l.gate = gate;
            l.up   = up;
        }
        l.down = down;
        if (l.gate == nullptr || l.up == nullptr || l.down == nullptr) {
            return false;
        }
        for (const ggml_tensor * t : { l.gate, l.up, l.down }) {
            const auto * tr = ggml_get_type_traits_cpu(t->type);
            if (tr == nullptr || tr->vec_dot == nullptr || t->data == nullptr || !ggml_is_contiguous(t)) {
                return false;
            }
        }
        const int64_t n_ff = l.down->ne[0];
        if (l.gate->ne[1] != (gate_up ? 2*n_ff : n_ff) || l.gate->ne[0] != l.down->ne[1]) {
            return false;
        }
        const ggml_type vt_down = ggml_get_type_traits_cpu(l.down->type)->vec_dot_type;
        if (n_ff % ggml_blck_size(vt_down) != 0) {
            return false;
        }
        layers[il] = l;
        return true;
    }

    bool has_layer(int il) const {
        return il >= 0 && il < (int) layers.size() && layers[il].down != nullptr;
    }

    void start(int n_threads) {
        uint64_t spin_ns = (uint64_t) std::max(0, env_int("GGML_MOE_CPU_SPIN_US", 3000)) * 1000ull;
        const std::vector<int> cpus = moe_parse_cpu_list(getenv("GGML_MOE_CPU_CPUS"));
        const int mirror_mode = env_int("GGML_MOE_CPU_MIRROR", 0);
        if (mirror_mode == 1) {
            build_mirror();
        }
        pool = std::make_unique<moe_cpu_pool>(n_threads, spin_ns, cpus);
        pool->cpu_node = cpu_node;
        if (mirror_mode == 2 || mirror_mode == 3) {
            if (n_nodes < 2 || mode != 2 || f32 || !pool->init_nodes(cpus, n_nodes)) {
                fprintf(stderr, "%s: GGML_MOE_CPU_MIRROR=2/3 needs >= 2 NUMA nodes, GGML_MOE_CPU_CPUS with threads on every node, "
                    "mode 2 and no F32 reference; the experts stay where they are\n", __func__);
            } else if (mirror_mode == 2) {
                build_shard();
            } else {
                use_placed();
            }
        }
    }

    const uint8_t * expert(const ggml_tensor * t, int nd, int64_t e) const {
        if (!shard.empty()) {
            const auto it = shard.find(t);
            if (it != shard.end()) {
                return it->second[nd].first + e*it->second[nd].second;
            }
        }
        return base(t, nd) + e*t->nb[2];
    }

    const uint8_t * base(const ggml_tensor * t, int nd) const {
        if (!mirror.empty()) {
            const auto it = mirror.find(t);
            if (it != mirror.end()) {
                return it->second[nd];
            }
        }
        return (const uint8_t *) t->data;
    }

    // the job for the misses of one token: ids[k] >= 0 are experts left to the host, row k of out_rows gets their result
    int build_job(scratch & sc, const layer & l, const int32_t * ids, int n_ids, const float * x, float * out, int64_t out_stride) const {
        moe_cpu_job & job = sc.job;
        job.n_nodes = mirror.empty() && shard.empty() ? 1 : n_nodes;
        job.shard   = !shard.empty();
        job.per_row = true;
        int nm = 0;
        for (int k = 0; k < n_ids; ++k) {
            const int32_t e = ids[k];
            if (e < 0) {
                continue;
            }
            GGML_ASSERT(nm < moe_cpu_job::max_miss);
            for (int nd = 0; nd < job.n_nodes; ++nd) {
                job.gate[nd][nm] = expert(l.gate, nd, e);
                job.up  [nd][nm] = expert(l.up,   nd, e) + l.up_off;
                job.down[nd][nm] = expert(l.down, nd, e);
            }
            job.wt[nm]       = 1.0f;
            job.out_rows[nm] = out + k*out_stride;
            nm++;
        }
        job.n_miss = nm;
        if (nm == 0) {
            return 0;
        }
        const int n_embd = (int) l.gate->ne[0];
        const int n_ff   = (int) l.down->ne[0];
        const auto * tr_gate = ggml_get_type_traits_cpu(l.gate->type);
        const auto * tr_up   = ggml_get_type_traits_cpu(l.up->type);
        const auto * tr_down = ggml_get_type_traits_cpu(l.down->type);
        const ggml_type vt_gate = tr_gate->vec_dot_type;
        const ggml_type vt_up   = tr_up->vec_dot_type;
        const ggml_type vt_down = tr_down->vec_dot_type;
        auto quantize_x = [&](ggml_type vt, std::vector<uint8_t> & dst) {
            dst.resize(ggml_row_size(vt, n_embd));
            if (vt != GGML_TYPE_Q8_K || !moe_quantize_row_q8_K(x, dst.data(), n_embd)) {
                ggml_get_type_traits_cpu(vt)->from_float(x, dst.data(), n_embd);
            }
        };
        job.gemv = job.per_row && mode == 2 && !f32 && !no_gemv && nm <= moe_cpu_job::max_miss_local && n_ff % (32*job.n_nodes) == 0 &&
                   moe_q8p_ok(l.gate->type, n_embd) && moe_q8p_ok(l.up->type, n_embd) && moe_q8p_ok(l.down->type, n_ff) &&
                   moe_q8g_bytes(n_ff) <= moe_cpu_job::max_hq_row && moe_q8g_bytes(n_embd) <= moe_cpu_job::max_xg_row;
        if (job.gemv) {
#if defined(MOE_CPU_X86_DISPATCH)
            sc.xqg.resize(moe_q8g_bytes(n_embd));
            for (int b = 0; b < n_embd/32; ++b) {
                moe_q8g_quant32(x + b*32, n_embd, b, sc.xqg.data());
            }
#endif
            job.xq_up = sc.xqg.data();
        } else {
            quantize_x(vt_gate, sc.xqg);
            if (vt_up == vt_gate) {
                job.xq_up = sc.xqg.data();
            } else {
                quantize_x(vt_up, sc.xqu);
                job.xq_up = sc.xqu.data();
            }
        }
        job.n_embd    = n_embd;
        job.n_ff      = n_ff;
        job.limit     = l.limit;
        job.relu_sqr  = l.relu_sqr;
        job.blk       = (int) ggml_blck_size(vt_down);
        job.blk_bytes = ggml_type_size(vt_down);
        job.hq_row    = job.gemv ? moe_q8g_bytes(n_ff) : ggml_row_size(vt_down, n_ff);
        sc.hq.resize(job.hq_row*nm);
        sc.ybuf.resize((size_t) nm*n_embd);
        sc.hf.resize((size_t) nm*n_ff);
        job.ybuf      = sc.ybuf.data();
        job.hf        = sc.hf.data();
        job.gate_row  = l.gate->nb[1];
        job.up_row    = l.up->nb[1];
        job.down_row  = l.down->nb[1];
        job.xq_gate   = sc.xqg.data();
        job.xq_bytes  = (job.xq_up == job.xq_gate || sc.xqg.size() == sc.xqu.size()) ? sc.xqg.size() : SIZE_MAX;
        job.hq        = sc.hq.data();
        job.out       = nullptr;
        job.vd_gate   = tr_gate->vec_dot;
        job.vd_up     = tr_up->vec_dot;
        job.vd_down   = tr_down->vec_dot;
        job.q_h       = ggml_get_type_traits_cpu(vt_down)->from_float;
        job.f32       = f32;
        job.mode      = (nm <= moe_cpu_job::max_miss_local && job.hq_row <= moe_cpu_job::max_hq_row) ? mode : 0;
        // mode 0 reads whole experts, which shard mode does not hold on any one node (build_shard refuses such layers)
        GGML_ASSERT(!job.shard || job.mode == 2);
        if (f32) {
            job.x       = x;
            job.tf_gate = ggml_get_type_traits(l.gate->type)->to_float;
            job.tf_up   = ggml_get_type_traits(l.up->type)->to_float;
            job.tf_down = ggml_get_type_traits(l.down->type)->to_float;
        }
        return nm;
    }

    // ids: [n_used, n_tokens], -1 for the experts not left to the host; x: [n_in, n_tokens]; out: [n_out, n_used, n_tokens]
    void serve(int il, const int32_t * ids, int n_used, int n_tokens, const float * x, int64_t n_in, float * out, int64_t n_out) {
        const uint64_t t0 = moe_now_ns();
        const layer & l = layers[il];
        GGML_ASSERT(n_tokens <= (int) tok.size());
        uint64_t last = 0;
        for (int t = 0; t < n_tokens; ++t) {
            const int nm = build_job(tok[t], l, ids + (size_t) t*n_used, n_used, x + (size_t) t*n_in, out + (size_t) t*n_used*n_out, n_out);
            if (nm > 0) {
                pool->post(&tok[t].job);
                last = pool->posted;
                n_jobs++;
                n_miss += nm;
            }
        }
        if (last > 0) {
            pool->wait(last);
        }
        n_calls++;
        ns += moe_now_ns() - t0;
    }

    // serve_batch can compute layer il: gate and up dot against the same quantized input, and no F32 reference
    bool batch_ok(int il) const {
        if (!has_layer(il) || f32 || pool == nullptr) {
            return false;
        }
        const layer & l = layers[il];
        return ggml_get_type_traits_cpu(l.gate->type)->vec_dot_type == ggml_get_type_traits_cpu(l.up->type)->vec_dot_type;
    }

    // every routed expert of a ubatch of n_tokens tokens in layer il, as ONE batched job (moe_cpu_bjob)
    // ids: [n_used, n_tokens], -1 to skip; x: [n_in, n_tokens]; out: [n_out, n_used, n_tokens], rows of skipped ids untouched
    // w != nullptr: out is [n_out, n_tokens], each token's rows summed with its router weights w [n_used, n_tokens]
    void serve_batch(int il, const int32_t * ids, int n_used, int n_tokens, const float * x, int64_t n_in, float * out, int64_t n_out,
            const float * w = nullptr) {
        const uint64_t t0 = moe_now_ns();
        const layer & l = layers[il];
        moe_cpu_bjob & b = bat.job;
        const int n_embd = (int) l.gate->ne[0];
        const int n_ff   = (int) l.down->ne[0];
        const int n_exp_all = (int) l.down->ne[2];
        GGML_ASSERT(n_in == n_embd && n_out == l.down->ne[1]);

        // group the pairs by expert (counting sort, experts in index order)
        bat.cnt.assign(n_exp_all + 1, 0);
        for (int i = 0; i < n_used*n_tokens; ++i) {
            if (ids[i] >= 0) {
                GGML_ASSERT(ids[i] < n_exp_all);
                bat.cnt[ids[i] + 1]++;
            }
        }
        bat.slot.assign(n_exp_all, -1);
        b.n_exp = 0;
        b.off.assign(1, 0);
        for (int e = 0; e < n_exp_all; ++e) {
            if (bat.cnt[e + 1] > 0) {
                bat.slot[e] = b.n_exp++;
                b.off.push_back(b.off.back() + bat.cnt[e + 1]);
            }
        }
        b.n_pair = b.off.back();
        {
            std::vector<int> c(bat.cnt.begin() + 1, bat.cnt.end());
            const size_t m = std::min<size_t>(128, c.size());
            std::partial_sort(c.begin(), c.begin() + m, c.end(), std::greater<int>());
            for (size_t i = 0; i < m; ++i) {
                n_btop64  += i < 64 ? c[i] : 0;
                n_btop128 += c[i];
            }
        }
        if (b.n_pair == 0) {
            if (w != nullptr) {
                memset(out, 0, (size_t) n_tokens*n_out*sizeof(float));
            }
            return;
        }
        b.ptok.resize(b.n_pair);
        b.pout.resize(b.n_pair);
        b.pidx.assign(w != nullptr ? (size_t) n_tokens*n_used : 0, -1);
        const size_t max_pair = (size_t) n_tokens*n_used;
        float * prow = w == nullptr ? nullptr :
            (float *) bat.prow.get((size_t) b.n_pair*n_out*sizeof(float), max_pair*n_out*sizeof(float)); // weighted sum: the rows of the pairs
        bat.fill.assign(b.off.begin(), b.off.end() - 1);
        for (int t = 0; t < n_tokens; ++t) {
            for (int k = 0; k < n_used; ++k) {
                const int32_t e = ids[(size_t) t*n_used + k];
                if (e < 0) {
                    continue;
                }
                const int p = bat.fill[bat.slot[e]]++;
                b.ptok[p] = t;
                if (w != nullptr) {
                    b.pidx[(size_t) t*n_used + k] = p;
                    b.pout[p] = prow + (size_t) p*n_out;
                } else {
                    b.pout[p] = out + ((size_t) t*n_used + k)*n_out;
                }
            }
        }


        // weights of each expert on each node
        b.shard   = !shard.empty();
        b.n_nodes = mirror.empty() && shard.empty() ? 1 : n_nodes;
        b.gate.resize((size_t) b.n_nodes*b.n_exp);
        b.up  .resize((size_t) b.n_nodes*b.n_exp);
        b.down.resize((size_t) b.n_nodes*b.n_exp);
        for (int e = 0; e < n_exp_all; ++e) {
            const int s = bat.slot[e];
            if (s < 0) {
                continue;
            }
            for (int nd = 0; nd < b.n_nodes; ++nd) {
                b.gate[nd*b.n_exp + s] = expert(l.gate, nd, e);
                b.up  [nd*b.n_exp + s] = expert(l.up,   nd, e) + l.up_off;
                b.down[nd*b.n_exp + s] = expert(l.down, nd, e);
            }
        }

        // the input of every token, quantized for the up (and gate) rows
        const auto * tr_gate = ggml_get_type_traits_cpu(l.gate->type);
        const auto * tr_up   = ggml_get_type_traits_cpu(l.up->type);
        const auto * tr_down = ggml_get_type_traits_cpu(l.down->type);
        const ggml_type vt_up   = tr_up->vec_dot_type;
        const ggml_type vt_down = tr_down->vec_dot_type;
        b.k_up   = moe_q8p_ok(l.up->type, n_embd) && (l.relu_sqr || moe_q8p_ok(l.gate->type, n_embd));
        b.k_down = moe_q8p_ok(l.down->type, n_ff);
        // GGML_MOE_CPU_GEMM=0: disable tiled GEMM; GGML_MOE_TILED_Q4K=0: disable Q4_K/IQ4_NL tiled GEMM (A/B)
        static const bool gemm      = env_int("GGML_MOE_CPU_GEMM", 1) != 0;
        static const bool tiled_q4k = env_int("GGML_MOE_TILED_Q4K", 1) != 0;
        b.g_up   = moe_g_up_fmt(l.up->type, n_embd, tiled_q4k);
        if (!l.relu_sqr && moe_g_up_fmt(l.gate->type, n_embd, tiled_q4k) != b.g_up) {
            b.g_up = MOE_G_NONE;
        }
        b.g_down = moe_g_down_fmt(l.down->type, n_ff, tiled_q4k);
        b.k_g = gemm && b.g_up != MOE_G_NONE && b.g_down != MOE_G_NONE && n_embd % 32 == 0 && n_ff % 32 == 0;
        for (int nd = 0; nd < b.n_nodes && b.k_g && b.shard; ++nd) {
            const int nl = (n_embd + 15) / 16;
            const int gr = b.g_down == MOE_G_Q4_K ? 256 : 32;
            b.k_g = moe_shard_lo(n_ff, nd, b.n_nodes) % gr == 0 && moe_shard_lo(n_ff, nd + 1, b.n_nodes) % gr == 0 &&
                    std::min(n_embd, moe_shard_lo(nl, nd, b.n_nodes) * 16) % 32 == 0 &&
                    std::min(n_embd, moe_shard_lo(nl, nd + 1, b.n_nodes) * 16) % 32 == 0;
        }
        // step 1/3 cost of an item = pairs + what reading (old kernel) or unpacking (tiled kernel, MEASURED: ~13 pairs for
        // MXFP4, ~24 for Q4_K/IQ4_NL) its rows costs; with +1, threads that drew many experts of few tokens ran 22-29% longer
        const int64_t row_cost = b.k_g ? (b.g_up == MOE_G_Q4_K ? 24 : 13) : 1;
        b.cost.resize(b.n_exp + 1);
        b.cost[0] = 0;
        for (int e = 0; e < b.n_exp; ++e) {
            b.cost[e + 1] = b.cost[e] + (b.off[e + 1] - b.off[e]) + row_cost;
        }
        b.xq_bytes = (b.k_g && b.g_up == MOE_G_MXFP4) ? moe_q8g_bytes(n_embd) : b.k_up ? moe_q8p_bytes(n_embd) : ggml_row_size(vt_up, n_embd);
        uint8_t * xq = (uint8_t *) bat.xq.get(b.xq_bytes*n_tokens, 0);
        std::vector<uint8_t> q8(ggml_row_size(vt_up, n_embd));
        for (int t = 0; t < n_tokens; ++t) {
            uint8_t * dst = xq + (size_t) t*b.xq_bytes;
            const float * xt = x + (size_t) t*n_in;
            if (b.k_g) {
                break;  // step 0 of the job quantizes the input
            }
            if (b.k_up) {
                ggml_get_type_traits_cpu(vt_up)->from_float(xt, q8.data(), n_embd);
                for (int64_t q = 0; q < n_embd/32; ++q) {
                    moe_q8p_block(q8.data() + q*34, n_embd, q, dst);
                }
                continue;
            }
            if (vt_up != GGML_TYPE_Q8_K || !moe_quantize_row_q8_K(xt, dst, n_embd)) {
                ggml_get_type_traits_cpu(vt_up)->from_float(xt, dst, n_embd);
            }
        }

        b.n_embd    = n_embd;
        b.n_ff      = n_ff;
        b.limit     = l.limit;
        b.relu_sqr  = l.relu_sqr;
        b.blk       = (int) ggml_blck_size(vt_down);
        b.blk_bytes = ggml_type_size(vt_down);
        b.hq_row    = b.k_g && b.g_down != MOE_G_Q4_K ? moe_q8g_bytes(n_ff) : b.k_down ? moe_q8p_bytes(n_ff) : ggml_row_size(vt_down, n_ff);
        b.gate_row  = l.gate->nb[1];
        b.up_row    = l.up->nb[1];
        b.down_row  = l.down->nb[1];
        b.xq      = xq;
        b.x       = x;
        b.x_ld    = n_in;
        b.n_tok   = n_tokens;
        b.w       = w;
        b.n_used  = n_used;
        b.n_out   = n_out;
        b.out_sum = w != nullptr && b.k_g ? out : nullptr;
        if (b.out_sum != nullptr) {
            GGML_ASSERT(n_used <= 64);
            b.gen4 = ++n_sum_jobs;
        }
        b.hf      = b.k_g ? nullptr : (float *) bat.hf.get((size_t) b.n_pair*n_ff*sizeof(float), max_pair*n_ff*sizeof(float));
        b.hq      = (uint8_t *) bat.hq.get(b.hq_row*b.n_pair, b.hq_row*max_pair);
        b.vd_gate = tr_gate->vec_dot;
        b.vd_up   = tr_up->vec_dot;
        b.vd_down = tr_down->vec_dot;
        b.q_h     = ggml_get_type_traits_cpu(vt_down)->from_float;

        bat.carrier = moe_cpu_job();
        bat.carrier.batch  = &b;
        bat.carrier.n_miss = 1;
        bat.carrier.mode   = 2;
        if (pool->bbusy.size() < (size_t) pool->n_threads) {
            pool->bbusy.resize(pool->n_threads);
        }
        for (auto & c : b.next1) { c.v.store(0, std::memory_order_relaxed); }
        for (auto & c : b.next3) { c.v.store(0, std::memory_order_relaxed); }
        const uint64_t tp = moe_now_ns();
        pool->post(&bat.carrier);
        pool->wait(pool->posted);
        const uint64_t te = moe_now_ns();
        if (b.k_g) {
            uint64_t s1 = 0, s3 = 0, m1 = 0, m3 = 0;
            for (int i = 0; i < pool->n_threads; ++i) {
                s1 += pool->bbusy[i].s1; m1 = std::max(m1, pool->bbusy[i].s1);
                s3 += pool->bbusy[i].s3; m3 = std::max(m3, pool->bbusy[i].s3);
            }
            n_gcalls++;
            gns_s1_mean += s1 / pool->n_threads; gns_s1_max += m1;
            gns_s3_mean += s3 / pool->n_threads; gns_s3_max += m3;
        }
        // the old kernel's job has no step 4: the sum here
        if (w != nullptr && !b.k_g) {
            std::vector<const float *> rows(n_used);
            for (int t = 0; t < n_tokens; ++t) {
                for (int k = 0; k < n_used; ++k) {
                    const int p = b.pidx[(size_t) t*n_used + k];
                    rows[k] = p < 0 ? nullptr : b.pout[p];
                }
                moe_wsum_rows(out + (size_t) t*n_out, rows.data(), w + (size_t) t*n_used, n_used, n_out);
            }
        }
        bns_prep += tp - t0;
        bns_s1   += pool->bt1.load() - pool->bt0.load();
        bns_s2   += pool->bt2.load() - pool->bt1.load();
        bns_s3   += te - pool->bt2.load();

        n_bcalls++;
        n_btok  += n_tokens;
        n_bpair += b.n_pair;
        n_bexp  += b.n_exp;
        bns     += moe_now_ns() - t0;
    }

    static std::vector<int> read_cpu_node(int & n_nodes_out) {
        std::vector<int> res;
        n_nodes_out = 1;
#if defined(__linux__)
        for (int nd = 0; nd < moe_cpu_job::max_nodes; ++nd) {
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", nd);
            FILE * f = fopen(path, "r");
            if (!f) {
                break;
            }
            char buf[4096] = {0};
            const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
            fclose(f);
            buf[n] = 0;
            for (char * c = buf; *c; ++c) { if (*c == '\n') { *c = 0; break; } }
            for (int cpu : moe_parse_cpu_list(buf)) {
                if (cpu >= (int) res.size()) {
                    res.resize(cpu + 1, -1);
                }
                res[cpu] = nd;
            }
            n_nodes_out = nd + 1;
        }
#endif
        return res;
    }

    // node-local copies of the host experts, one per NUMA node, so the pool never reads across the
    // socket link. MEASURED 2026-11-28 (2-socket Cascade Lake, all-CPU, 10 experts per job): 16 threads
    // over both sockets on interleaved weights 825 us, 16 threads on ONE socket 544 us.
    void build_mirror() {
#if defined(__linux__)
        if (n_nodes < 2) {
            fprintf(stderr, "%s: GGML_MOE_CPU_MIRROR: only one NUMA node, nothing to mirror\n", __func__);
            return;
        }
        std::vector<const ggml_tensor *> tensors;
        for (const layer & l : layers) {
            if (l.down == nullptr) {
                continue;
            }
            for (const ggml_tensor * t : { l.gate, l.up, l.down }) {
                if (std::find(tensors.begin(), tensors.end(), t) == tensors.end()) {
                    tensors.push_back(t);
                }
            }
        }
        const uint64_t t0 = moe_now_ns();
        size_t total = 0;
        const size_t huge = 2u << 20;
        for (const ggml_tensor * t : tensors) {
            auto & copies = mirror[t];
            copies.resize(n_nodes, nullptr);
            const size_t sz = (ggml_nbytes(t) + huge - 1) / huge * huge;
            for (int nd = 0; nd < n_nodes; ++nd) {
                void * p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p == MAP_FAILED) {
                    throw std::runtime_error("GGML_MOE_CPU_MIRROR: mmap failed");
                }
                madvise(p, sz, MADV_HUGEPAGE);
                unsigned long mask = 1ul << nd;
                syscall(SYS_mbind, p, sz, 2 /* MPOL_BIND */, &mask, (unsigned long) moe_cpu_job::max_nodes + 1, 0);
                copies[nd] = (uint8_t *) p;
                mirror_maps.emplace_back(p, sz);
                total += sz;
            }
        }
        // copy with threads pinned to each node (first touch lands there too), all nodes at once
        const int per_node = 8;
        std::vector<std::thread> workers;
        for (int nd = 0; nd < n_nodes; ++nd) {
            std::vector<int> cpus;
            for (int c = 0; c < (int) cpu_node.size(); ++c) {
                if (cpu_node[c] == nd) {
                    cpus.push_back(c);
                }
            }
            for (int i = 0; i < per_node; ++i) {
                workers.emplace_back([&, nd, i, cpus] {
                    if (!cpus.empty()) {
                        cpu_set_t set;
                        CPU_ZERO(&set);
                        CPU_SET(cpus[i % cpus.size()], &set);
                        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
                    }
                    for (const ggml_tensor * t : tensors) {
                        const size_t n = ggml_nbytes(t);
                        const size_t a = n * i / per_node;
                        const size_t b = n * (i + 1) / per_node;
                        moe_willneed((const uint8_t *) t->data + a, b - a);
                        memcpy(mirror[t][nd] + a, (const uint8_t *) t->data + a, b - a);
                    }
                });
            }
        }
        for (auto & w : workers) {
            w.join();
        }
        fprintf(stderr, "%s: GGML_MOE_CPU_MIRROR: %zu expert tensors copied to %d NUMA nodes, %.1f GiB in %.1f s\n",
            __func__, tensors.size(), n_nodes, total/1024.0/1024.0/1024.0, (moe_now_ns() - t0)/1e9);
#endif
    }

    // rows [r0, r1) of the experts t that node nd computes in shard mode: whole 16-row lines of a down projection
    static void shard_rows(const ggml_tensor * t, bool down, int nd, int n_nodes, int & r0, int & r1) {
        const int R = (int) t->ne[1];
        if (down) {
            const int nl = (R + 15) / 16;
            r0 = std::min(R, moe_shard_lo(nl, nd, n_nodes) * 16);
            r1 = std::min(R, moe_shard_lo(nl, nd + 1, n_nodes) * 16);
        } else {
            r0 = moe_shard_lo(R, nd, n_nodes);
            r1 = moe_shard_lo(R, nd + 1, n_nodes);
        }
    }

    // the expert tensors of all layers, each once, as (tensor, is down); false if shard mode cannot compute some layer
    bool shard_tensors(std::vector<std::pair<const ggml_tensor *, bool>> & tensors) const {
        for (const layer & l : layers) {
            if (l.down == nullptr) {
                continue;
            }
            const ggml_type vt_down = ggml_get_type_traits_cpu(l.down->type)->vec_dot_type;
            if (ggml_row_size(vt_down, l.down->ne[0]) > moe_cpu_job::max_hq_row) {
                fprintf(stderr, "%s: GGML_MOE_CPU_MIRROR=2/3: an expert FFN of %lld rows is too wide for mode 2; the experts stay where they are\n",
                    __func__, (long long) l.down->ne[0]);
                return false;
            }
            if (l.gate == l.up && !l.relu_sqr) {
                fprintf(stderr, "%s: GGML_MOE_CPU_MIRROR=2/3 does not support fused gate_up experts; the experts stay where they are\n", __func__);
                return false;
            }
            for (const ggml_tensor * t : { l.gate, l.up }) {
                if (std::find(tensors.begin(), tensors.end(), std::make_pair(t, false)) == tensors.end()) {
                    tensors.emplace_back(t, false);
                }
            }
            if (std::find(tensors.begin(), tensors.end(), std::make_pair((const ggml_tensor *) l.down, true)) == tensors.end()) {
                tensors.emplace_back(l.down, true);
            }
        }
        return true;
    }

#if defined(__linux__)
    // GGML_MOE_CPU_MIRROR=3, before the experts are read: fault in the pages of the new mapping of t at base, each on the node that
    // computes most of its rows. The policy is the thread's, so the mapping is not cut into two areas per expert. Bound, not
    // preferred: when the page cache fills a node, preferred memory goes to the other node instead of evicting the cache.
    // MEASURED (bench-place, DeepSeek V4 Pro's experts, 44 threads, 6 per job): interleaved 2010 us, by rows 1443 us; with 2 MiB
    // pages 1519 us, since 10% of the bytes are then in pages that straddle two shares.
    // false if the policy could not be set (the pages are then wherever the kernel put them)
    static bool touch_rows(void * base, size_t size, const ggml_tensor * t, bool down, const std::vector<int> & cpu_node, int n_nodes, int per_node) {
        const size_t page = sysconf(_SC_PAGESIZE);
        madvise(base, size, MADV_NOHUGEPAGE);
        std::atomic<bool> ok { true };
        std::vector<std::thread> workers;
        for (int nd = 0; nd < n_nodes; ++nd) {
            for (int i = 0; i < per_node; ++i) {
                workers.emplace_back([&, nd, i] {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    for (int c = 0; c < (int) cpu_node.size() && c < CPU_SETSIZE; ++c) {
                        if (cpu_node[c] == nd) {
                            CPU_SET(c, &set);
                        }
                    }
                    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
                    unsigned long mask = 1ul << nd;
                    if (syscall(SYS_set_mempolicy, 2 /* MPOL_BIND */, &mask, (unsigned long) moe_cpu_job::max_nodes + 1) != 0) {
                        ok = false;
                    }
                    int r0, r1;
                    shard_rows(t, down, nd, n_nodes, r0, r1);
                    // the pages whose middle byte is in [a, b)
                    const auto first_page = [&](size_t a) { return (a + page/2 - 1)/page; };
                    const int64_t ne = t->ne[2];
                    for (int64_t e = ne*i/per_node; e < ne*(i + 1)/per_node; ++e) {
                        const size_t p0 = first_page(e*t->nb[2] + (size_t) r0*t->nb[1]);
                        const size_t p1 = first_page(e*t->nb[2] + (size_t) r1*t->nb[1]);
                        for (size_t p = p0; p < p1 && p*page < size; ++p) {
                            ((volatile char *) base)[p*page] = 0;
                        }
                    }
                });
            }
        }
        for (auto & w : workers) {
            w.join();
        }
        return ok;
    }

    // memory of node nd that is free or holds page cache, in bytes; 0 if unknown
    static size_t node_available(int nd) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", nd);
        FILE * f = fopen(path, "r");
        if (!f) {
            return 0;
        }
        size_t res = 0;
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            char key[64];
            unsigned long long kb = 0;
            if (sscanf(line, "Node %*d %63s %llu", key, &kb) == 2 &&
                    (!strcmp(key, "MemFree:") || !strcmp(key, "Active(file):") || !strcmp(key, "Inactive(file):"))) {
                res += kb*1024;
            }
        }
        fclose(f);
        return res;
    }
#endif

    // GGML_MOE_CPU_MIRROR=3: compute the experts by rows as with 2, but from the original tensors: no copy, no extra memory.
    // llama_moe_cache_alloc_placed put their pages on the nodes that compute them. If it could not, this is still correct.
    void use_placed() {
#if defined(__linux__)
        std::vector<std::pair<const ggml_tensor *, bool>> tensors;
        if (!shard_tensors(tensors)) {
            return;
        }
        size_t n_pages = 0, n_local = 0;
        for (const auto & [t, down] : tensors) {
            shard[t].assign(n_nodes, { (uint8_t *) t->data, t->nb[2] });
            // ask the kernel where a sample of the pages is
            for (int s = 0; s < 32*n_nodes; ++s) {
                const int nd = s % n_nodes;
                int r0, r1;
                shard_rows(t, down, nd, n_nodes, r0, r1);
                const size_t e = (size_t) t->ne[2]*s/(32*n_nodes);
                const size_t r = r0 + (size_t) (r1 - r0)*(s*37 % 101)/101;
                void * p = (void *) (((uintptr_t) t->data + e*t->nb[2] + r*t->nb[1]) & ~(uintptr_t) (sysconf(_SC_PAGESIZE) - 1));
                int status = -1;
                if (syscall(SYS_move_pages, 0, 1ul, &p, nullptr, &status, 0) == 0 && status >= 0) {
                    n_pages++;
                    n_local += status == nd;
                }
            }
        }
        const double local = n_pages ? 100.0*n_local/n_pages : 0.0;
        fprintf(stderr, "%s: GGML_MOE_CPU_MIRROR=3: %zu expert tensors computed by rows in place, %.1f%% of %zu sampled pages are on the node that computes them%s\n",
            __func__, tensors.size(), local, n_pages, local < 95.0 ? " (the experts were not placed, expect the speed of interleaved memory)" : "");
#endif
    }

    // GGML_MOE_CPU_MIRROR=2: ONE copy of the experts, split by rows over the NUMA nodes. Node s holds rows
    // [moe_shard_lo(n_ff, s), moe_shard_lo(n_ff, s+1)) of every gate/up expert and the matching whole 16-row
    // lines of every down expert, the rows its threads compute in run(). Same node-local reads as the
    // mirror, at 1x the expert size instead of n_nodes x (DeepSeek-V4-Pro: 766 GiB of experts, 1.5 TB RAM).
    void build_shard() {
#if defined(__linux__)
        std::vector<std::pair<const ggml_tensor *, bool>> tensors; // (tensor, is down)
        if (!shard_tensors(tensors)) {
            return;
        }
        const uint64_t t0 = moe_now_ns();
        size_t total = 0;
        const size_t huge = 2u << 20;
        for (const auto & [t, down] : tensors) {
            auto & parts = shard[t];
            parts.resize(n_nodes);
            for (int nd = 0; nd < n_nodes; ++nd) {
                int r0, r1;
                shard_rows(t, down, nd, n_nodes, r0, r1);
                const size_t stride = (size_t) (r1 - r0) * t->nb[1];
                const size_t sz = std::max(huge, (stride * t->ne[2] + huge - 1) / huge * huge);
                void * p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p == MAP_FAILED) {
                    throw std::runtime_error("GGML_MOE_CPU_MIRROR=2: mmap failed");
                }
                madvise(p, sz, MADV_HUGEPAGE);
                unsigned long mask = 1ul << nd;
                syscall(SYS_mbind, p, sz, 2 /* MPOL_BIND */, &mask, (unsigned long) moe_cpu_job::max_nodes + 1, 0);
                mirror_maps.emplace_back(p, sz);
                parts[nd] = { (uint8_t *) p - (size_t) r0 * t->nb[1], stride };
                total += sz;
            }
        }
        // copy each node's rows with threads pinned to that node (first touch lands there too), all nodes at once
        const int per_node = 8;
        std::vector<std::thread> workers;
        for (int nd = 0; nd < n_nodes; ++nd) {
            std::vector<int> cpus;
            for (int c = 0; c < (int) cpu_node.size(); ++c) {
                if (cpu_node[c] == nd) {
                    cpus.push_back(c);
                }
            }
            for (int i = 0; i < per_node; ++i) {
                workers.emplace_back([&, nd, i, cpus] {
                    if (!cpus.empty()) {
                        cpu_set_t set;
                        CPU_ZERO(&set);
                        CPU_SET(cpus[i % cpus.size()], &set);
                        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
                    }
                    for (const auto & [t, down] : tensors) {
                        int r0, r1;
                        shard_rows(t, down, nd, n_nodes, r0, r1);
                        const auto & part = shard[t][nd];
                        const int64_t ne = t->ne[2];
                        const int64_t e0 = ne * i / per_node, e1 = ne * (i + 1) / per_node;
                        moe_willneed((const uint8_t *) t->data + e0*t->nb[2], (size_t) (e1 - e0) * t->nb[2]);
                        for (int64_t e = e0; e < e1; ++e) {
                            memcpy(part.first + e*part.second + (size_t) r0 * t->nb[1],
                                   (const uint8_t *) t->data + e*t->nb[2] + (size_t) r0 * t->nb[1], (size_t) (r1 - r0) * t->nb[1]);
                        }
                    }
                });
            }
        }
        for (auto & w : workers) {
            w.join();
        }
        fprintf(stderr, "%s: GGML_MOE_CPU_MIRROR=2: %zu expert tensors split by rows over %d NUMA nodes, %.1f GiB in %.1f s\n",
            __func__, tensors.size(), n_nodes, total/1024.0/1024.0/1024.0, (moe_now_ns() - t0)/1e9);
#endif
    }
};

} // namespace moe_cpu
