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
#include <cstring>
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
#endif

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

    int n_miss = 0;
    int n_embd = 0;
    int n_ff   = 0;
    int blk    = 0;          // block size of the down vec_dot type, divides n_ff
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
    float      * ybuf    = nullptr; // [n_miss][n_embd] per-expert down outputs (phase 2 items), then reduced into out
    // 0 = blocked items: 32-row phase 1 blocks quantized in place, (expert, row block) phase 2 items,
    //     serial reduction by the last finisher -- the fallback for jobs too big for mode 2's buffers.
    // 2 = balanced rows: phase 1 splits all (miss, row) pairs evenly and writes h as F32; behind a
    //     second barrier the threads quantize h in parallel; in phase 2 each thread copies every miss's
    //     quantized h and owns a range of OUTPUT rows across all misses, writing out directly (no
    //     reduction). MEASURED (bench-moe-pool, 44 threads, 1/2/3/5 misses): mode 0 46/62/97/129 us,
    //     mode 2 43/63/81/124 us; in the server the average job went 80.4 -> 71.5 us.
    int          mode    = 2;
    int          dbg     = 0;       // bench only: 1 = skip phase 1 (hq pre-filled), 2 = phase 2 reads the rows without the dot

    ggml_vec_dot_t    vd_gate = nullptr, vd_up = nullptr, vd_down = nullptr;
    ggml_from_float_t q_h     = nullptr;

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
        if (j.f32 || j.mode == 2) {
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

    void run(const moe_cpu_job & j, int ith, uint64_t my_gen) {
        if (j.n_miss == 0) {
            // keep the monotonic barrier counters in step with the job count
            barrier(arrived, bar_gen, my_gen);
            barrier(arrived2, bar2_gen, my_gen);
            return;
        }
        const int nth = n_threads;
        const int nd  = node_of_this_thread(j.n_nodes);

        // phase 1: gate/up -> swiglu -> quantized h, by (miss, block)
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
                        j.tf_gate(j.gate[nd][m] + r*j.gate_row, row.data(), j.n_embd);
                        for (int c = 0; c < j.n_embd; ++c) { g += (double) row[c]*j.x[c]; }
                        j.tf_up(j.up[nd][m] + r*j.up_row, row.data(), j.n_embd);
                        for (int c = 0; c < j.n_embd; ++c) { u += (double) row[c]*j.x[c]; }
                        j.hf[m*j.n_ff + r] = (float) (g/(1.0 + exp(-g)) * u);
                    }
                }
            } else if (j.mode == 2) {
                // even split of all (miss, row) pairs: thread ith takes rows [a, b) of the concatenation
                const int R = j.n_miss * j.n_ff;
                const int a = (int) ((int64_t) R * ith / nth);
                const int b = (int) ((int64_t) R * (ith + 1) / nth);
                for (int i = (j.dbg & 1) ? b : a; i < b; ++i) {
                    const int m = i / j.n_ff;
                    const int r = i % j.n_ff;
                    float g, u;
                    j.vd_gate(j.n_embd, &g, 0, j.gate[nd][m] + (size_t) r*j.gate_row, 0, xg, 0, 1);
                    j.vd_up  (j.n_embd, &u, 0, j.up[nd][m]   + (size_t) r*j.up_row,   0, xu, 0, 1);
                    j.hf[i] = g/(1.0f + expf(-g)) * u;
                }

            } else
            for (int i = (j.dbg & 1) ? i1 : i0; i < i1; ++i) {
                const int m = i / nb;
                const int b = i % nb;
                for (int k = 0; k < j.blk; ++k) {
                    const int r = b*j.blk + k;
                    float g, u;
                    j.vd_gate(j.n_embd, &g, 0, j.gate[nd][m] + r*j.gate_row, 0, xg, 0, 1);
                    j.vd_up  (j.n_embd, &u, 0, j.up[nd][m]   + r*j.up_row,   0, xu, 0, 1);
                    h[k] = g/(1.0f + expf(-g)) * u;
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
            if (j.mode == 2 && !j.f32 && j.n_miss > 0) {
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
                    acc += j.wt[m]*d;
                }
                j.out[r] = (float) acc;
            }
        } else if (j.mode == 2) {
            // a private copy of every miss's quantized h (written moments ago by all the other threads:
            // copy first, never dot against the shared buffer -- see moe_copy_spread), then this
            // thread's own output rows over ALL the misses, so out is written with no reduction step
            alignas(64) uint8_t hqloc[moe_cpu_job::max_miss_local][4352];
            const int nm = j.n_miss;
            GGML_ASSERT(nm <= moe_cpu_job::max_miss_local && j.hq_row <= sizeof(hqloc[0]));
            const int nl = (j.n_embd + 15) / 16;   // whole 64-byte lines of out per thread
            const int r0 = std::min(j.n_embd, (int) ((int64_t) nl * ith / nth) * 16);
            const int r1 = std::min(j.n_embd, (int) ((int64_t) nl * (ith + 1) / nth) * 16);
            if (r1 > r0) {
                for (int m = 0; m < nm; ++m) {
                    moe_copy_spread(hqloc[m], j.hq + m*j.hq_row, j.hq_row, ith, nth);
                }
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


} // namespace moe_cpu
