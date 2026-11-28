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
#else
#define MOE_CPU_PAUSE() std::this_thread::yield()
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace moe_cpu {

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

// A small pool of threads that SPIN between jobs (with a sleep fallback after spin_ns of idling),
// so a job dispatched once per layer, ~0.5 ms apart during decode, starts within ~1 us instead of
// paying a futex wake-up for every worker.
struct moe_cpu_pool {
    int n_threads = 0;
    uint64_t spin_ns = 0;
    std::vector<std::thread> threads;

    // Every hot atomic on its OWN cache line, and every waiter spins on a flag written ONCE per
    // phase, never on a counter that each thread increments. MEASURED 2026-11-28 (bench-moe-pool, 44
    // threads over 2 sockets): with these packed into one or two lines, phase 2 cost ~500 us FLAT --
    // the same for 3 experts of work as for 10, ~11 us per thread -- because each worker's fetch_add
    // on `finished` had to pull the line from 40+ cores spinning on `gen` beside it, half of them
    // across the socket link.
    alignas(64) const moe_cpu_job * job = nullptr;  // written by post() just before gen
    std::atomic<uint64_t> gen      { 0 };            // job sequence; idle workers spin here
    alignas(64) std::atomic<int>      arrived  { 0 };  // phase 1 arrivals (RMW only)
    alignas(64) std::atomic<uint64_t> bar_gen  { 0 };  // = gen once all arrived; barrier waiters spin here
    alignas(64) std::atomic<int>      finished { 0 };  // phase 2 completions (RMW only)
    alignas(64) std::atomic<uint64_t> done_gen { 0 };  // = gen once all finished; the poster spins here
    alignas(64) std::atomic<uint64_t> t_done   { 0 };
    alignas(64) std::atomic<uint64_t> t_start  { 0 };  // first worker to pick the job up
    alignas(64) std::atomic<uint64_t> t_last_start { 0 };  // last worker to pick it up
    alignas(64) std::atomic<uint64_t> t_bar    { 0 };  // last worker through phase 1
    alignas(64) std::atomic<bool>     stop     { false };
    uint64_t posted = 0;                               // poster-side copy of the current gen
    // debug (bench): per-thread phase-2 begin/end, written only when dbg_p2 is non-empty
    std::vector<uint64_t> dbg_p2b, dbg_p2e;

    std::mutex              mtx;
    std::condition_variable cv;
    std::atomic<int>        n_sleeping { 0 };

    moe_cpu_pool(int n, uint64_t spin_ns, const std::vector<int> & cpus) : n_threads(n), spin_ns(spin_ns) {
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

    // the caller must have waited for the previous job
    void post(const moe_cpu_job * j) {
        job = j;
        arrived.store(0, std::memory_order_relaxed);
        finished.store(0, std::memory_order_relaxed);
        t_start.store(0, std::memory_order_relaxed);
        t_last_start.store(0, std::memory_order_relaxed);
        posted = gen.fetch_add(1, std::memory_order_seq_cst) + 1;
        if (n_sleeping.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mtx);
            cv.notify_all();
        }
    }

    bool done() const {
        return done_gen.load(std::memory_order_acquire) == posted;
    }

    void wait() const {
        while (!done()) {
            MOE_CPU_PAUSE();
        }
    }

    void worker(int ith) {
#if defined(__x86_64__) || defined(_M_X64)
        // flush-to-zero + denormals-are-zero (MXCSR bits 15 and 6), unless GGML_MOE_CPU_NO_FTZ:
        // A/B switch while the phase-2 slowdown is being bisected
        if (!getenv("GGML_MOE_CPU_NO_FTZ")) {
            _mm_setcsr(_mm_getcsr() | 0x8040);
        }
#endif
        uint64_t seen = 0;
        while (true) {
            uint64_t t0 = 0;
            int spins = 0;
            while (gen.load(std::memory_order_acquire) == seen) {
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
                        cv.wait(lk, [&] { return gen.load(std::memory_order_seq_cst) != seen || stop.load(); });
                        n_sleeping.fetch_sub(1, std::memory_order_seq_cst);
                        t0 = 0;
                    }
                }
            }
            if (stop.load()) {
                return;
            }
            seen = gen.load(std::memory_order_acquire);
            {
                const uint64_t t = moe_now_ns();
                uint64_t z = 0;
                t_start.compare_exchange_strong(z, t);
                uint64_t prev = t_last_start.load(std::memory_order_relaxed);
                while (prev < t && !t_last_start.compare_exchange_weak(prev, t)) {}
            }
            run(*job, ith, seen);
            if (finished.fetch_add(1, std::memory_order_acq_rel) + 1 == n_threads) {
                finish(*job);
                t_done.store(moe_now_ns(), std::memory_order_release);
                done_gen.store(seen, std::memory_order_release);
            }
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
        if (j.f32) {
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

    void run(const moe_cpu_job & j, int ith, uint64_t my_gen) {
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
            if (i1 > i0 && !j.f32 && j.xq_bytes <= sizeof(xg_loc)) {
                memcpy(xg_loc, j.xq_gate, j.xq_bytes);
                xg = xg_loc;
                if (j.xq_up == j.xq_gate) {
                    xu = xg_loc;
                } else {
                    memcpy(xu_loc, j.xq_up, j.xq_bytes);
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

        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) {
            t_bar.store(moe_now_ns(), std::memory_order_relaxed);
            bar_gen.store(my_gen, std::memory_order_release);
        } else {
            while (bar_gen.load(std::memory_order_acquire) != my_gen) {
                MOE_CPU_PAUSE();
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
