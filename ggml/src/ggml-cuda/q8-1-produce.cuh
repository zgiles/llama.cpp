#pragma once

#include "common.cuh"

// Producer-side quantization of mat-vec inputs. A decode graph launches quantize_q8_1 before nearly every
// mat-vec (ggml_cuda_mul_mat_vec_q), most often right after the small elementwise kernel that produced its
// input. Such a producer can ask for a q8_1 slot (ggml_cuda_q8_1_produce_begin): when a mat-vec later in
// the same graph evaluation takes exactly its output as a single-row f32 src1, the producer writes the q8_1
// copy alongside its f32 output, into the q8_1 reuse cache (ggml_backend_cuda_context::q8_1_reuse), where
// the mat-vec finds it and skips its own quantize launch. The device helpers below repeat quantize_q8_1's
// arithmetic and reduction order, so the copy is bit-identical. GGML_CUDA_Q8_1_PRODUCE=0 disables it.

// claims a pending reuse slot for `out`, or nullptr; the producer that writes it calls ..._produced
block_q8_1 * ggml_cuda_q8_1_produce_begin(ggml_backend_cuda_context & ctx, const ggml_tensor * out);
void         ggml_cuda_q8_1_produced(ggml_backend_cuda_context & ctx);

// one value per lane: lane l of the warp holds element i = 32*b + l of q8_1 block b, all 32 lanes active
static __device__ __forceinline__ void ggml_cuda_q8_1_store1(block_q8_1 * y, const int64_t i, const float xi) {
    const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
    const float sum  = warp_reduce_sum<QK8_1>(xi);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    y[i / QK8_1].qs[i % QK8_1] = q;
    if (i % QK8_1 == 0) {
        y[i / QK8_1].ds = make_half2(d, sum);
    }
}

// four consecutive values per lane (float4 kernels): lanes 8*g .. 8*g+7 hold one q8_1 block, the lane
// holding elements i .. i+3 with i % 4 == 0, all 32 lanes active. quantize_q8_1 sums element e with e^16,
// e^8, e^4, e^2, e^1 in that order; here e^16, e^8, e^4 are lanes ^4, ^2, ^1 and e^2, e^1 are inside the lane.
static __device__ __forceinline__ void ggml_cuda_q8_1_store4(block_q8_1 * y, const int64_t i, const float4 v) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float s0 = v.x, s1 = v.y, s2 = v.z, s3 = v.w;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, WARP_SIZE));
        s0  += __shfl_xor_sync(0xffffffff, s0, offset, WARP_SIZE);
        s1  += __shfl_xor_sync(0xffffffff, s1, offset, WARP_SIZE);
        s2  += __shfl_xor_sync(0xffffffff, s2, offset, WARP_SIZE);
        s3  += __shfl_xor_sync(0xffffffff, s3, offset, WARP_SIZE);
    }
    const float sum = (s0 + s2) + (s1 + s3);

    const float d = amax / 127.0f;
    char4 q;
    q.x = amax == 0.0f ? 0 : (int8_t) roundf(v.x / d);
    q.y = amax == 0.0f ? 0 : (int8_t) roundf(v.y / d);
    q.z = amax == 0.0f ? 0 : (int8_t) roundf(v.z / d);
    q.w = amax == 0.0f ? 0 : (int8_t) roundf(v.w / d);

    block_q8_1 * b = y + i / QK8_1;
    *(char4 *) (b->qs + i % QK8_1) = q;
    if (i % QK8_1 == 0) {
        b->ds = make_half2(d, sum);
    }
}
