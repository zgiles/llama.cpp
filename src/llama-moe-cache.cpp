#include "llama-moe-cache.h"

#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "llama-moe-cpu-pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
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
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

using namespace moe_cpu;

namespace {

// (the async CPU pass's job and pool are in llama-moe-cpu-pool.h)

// SLRU of the experts of a group of layers, the slot of each expert is kept in the slot map of its layer
struct moe_cache_slru {
    int32_t n_expert = 0;
    int32_t n_slots  = 0;

    std::vector<int32_t *> slot_map; // [n_layer] data of the slot maps, -1 if the expert is not cached
    std::vector<int32_t *> miss_map; // [n_layer] data of the miss maps, CPU-miss mode only (see the header)
    std::vector<int32_t>   key_of;   // [n_slots] il*n_expert + expert, -1 if empty

    // CPU-miss mode. A miss is computed on the CPU from host memory (~130-180 GB/s, x2 with NUMA
    // mirroring) instead of uploaded over PCIe. MEASURED 2026-11-07 on qwen3.8-flash-next: the
    // upload path moves 132 MiB/token at an 89.6% hit rate, which over PCIe 3.0 x16 (~12 GB/s) is
    // ~11.5 ms of a 19.72 ms decode step -- 58% of decode spent on the slowest link in the box
    // while 96 cores sit idle. With misses computed instead of fetched, admission stops being
    // mandatory and becomes an investment, so it is also capped: see fill_budget.
    bool    cpu_miss    = false;
    int32_t fill_budget = 2;  // max experts admitted per layer per step in CPU-miss mode

    // CPU-miss mode points each non-resident expert at a zero-filled DUMMY slot, so the device
    // pass yields up = gate = 0 -> silu(0)*0 = 0 -> down(0) = 0 for a miss (the bank is
    // buffer_clear(0)'d and every quant type we serve dequantizes an all-zero block to 0.0).
    //
    // It must be a POOL of distinct slots, not one shared slot. CUDA's mul_mat_id requires that
    // within a token the expert ids of its slots are all distinct -- top-k routing guarantees it,
    // and the scatter path relies on it: it quantizes each token's activation once and scatters it
    // to that token's slots through an inverse map that assumes unique destinations. Pointing every
    // miss at ONE slot makes a token "select the same expert" many times, which collides those
    // destinations. MEASURED: compute-sanitizer reports an invalid global write in
    // quantize_mmq_q8_1 via quantize_scatter_mmq_q8_1_cuda.
    //
    // A pool fixes it without touching any CUDA kernel, because residency is a property of the
    // EXPERT, not of the token: give each distinct missing expert its own dummy slot and a token's
    // ids stay distinct automatically, since its selected experts already are.
    int32_t dummy_base = -1;  // first dummy slot; the pool is [dummy_base, n_slots)
    int32_t n_dummy    = 0;
    int32_t n_real     = 0;   // slots the LRU may allocate: n_slots - n_dummy

    // probation and protected LRU lists; hits promote slots to the protected half
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    int32_t head[2] = { -1, -1 };
    int32_t tail[2] = { -1, -1 };
    std::vector<bool> is_protected;
    int32_t n_protected = 0;

    // When each (layer, expert) last missed, as a plan-call counter, plus the counter itself.
    // Pure instrumentation for now: it answers the question that decides whether an admission
    // doorkeeper is worth building -- are misses mostly one-shot experts we should never cache,
    // or recurring ones the cache simply has not retained? A doorkeeper only pays in the first
    // case, and nothing in the literature predicts the split for a 512-expert model.
    std::vector<uint32_t> missed_at;    // [n_layer*n_expert], 0 = never missed
    uint32_t              n_plan = 0;
    size_t                n_miss_first  = 0;  // this expert had not missed before
    size_t                n_miss_window = 0;  // missed again within miss_window plan calls
    size_t                n_miss_far    = 0;  // missed before, but longer ago than that
    // The recurrence window, in plan() CALLS. plan() runs once per layer per token, so a window
    // expressed in calls must be scaled by the layer count to mean anything in tokens: an expert
    // in layer L can only recur at the NEXT token's layer L, which is n_layer calls later.
    // MEASURED 2026-11-11 with this at a flat 16: "repeat within 16 plans" came back 0.0% and
    // "older" 91.5%, which says nothing except that 16 calls is under a third of one token.
    // Set from n_layer in init(); GGML_MOE_CACHE_MISS_WINDOW overrides it in TOKENS.
    uint32_t              miss_window   = 16;
    uint32_t              win_tokens_report = 16;  // what to print, in tokens
    bool                  lru_insert    = false;  // GGML_MOE_CACHE_LRU_INSERT
    uint32_t              admit_window  = 0;      // CPU-miss doorkeeper, in plan() calls (0 = off)
    bool                  do_validate   = false;  // GGML_MOE_CACHE_VALIDATE
    // GGML_MOE_CACHE_TRACE=path: append every plan() call as int16 {il, n_ids, ids[n_ids]}, for
    // offline cache simulation (hit rate vs size, eviction/admission policies, the Belady bound)
    std::shared_ptr<FILE> trace;

    std::vector<uint32_t> seen; // [n_expert]
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;

    // Never-assigned real slots exist only after start-up: an eviction reassigns its slot at
    // once, so no slot ever becomes free again and a cursor over [0, n_real) finds them all.
    int32_t free_cursor = 0;

    // a real slot that holds no expert yet, -1 once the cache has filled
    int32_t free_slot() {
        while (free_cursor < n_real && key_of[free_cursor] >= 0) {
            free_cursor++;
        }
        return free_cursor < n_real ? free_cursor : -1;
    }

    // Prompt-batch fill: place expert e of layer il in a FREE slot. Never evicts, so it cannot
    // displace anything decode has cached; returns the slot or -1.
    int32_t fill_free(int32_t il, int32_t e) {
        int32_t * slots = slot_map[il];
        if (slots[e] >= 0 && slots[e] < dummy_base) {
            return -1;
        }
        const int32_t s = free_slot();
        if (s < 0) {
            return -1;
        }
        key_of[s] = il*n_expert + e;
        slots[e]  = s;
        move(s, false);  // probation MRU: the first victims once decode starts admitting
        return s;
    }

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots, int32_t n_expert_used_hint) {
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        // Reserve a real slot rather than appending one. Appending changed the expert view from
        // n_slots to n_slots+1, which moves ne02 and makes the null slot the LAST expert, consuming
        // the over-read pad that CUDA MMQ relies on -- MEASURED to fault with an illegal memory
        // access even with the CPU pass disabled entirely. Reserving keeps every CUDA-visible shape
        // byte-identical to upstream at the cost of one cached expert out of ~7580.
        // worst case distinct misses in one step is max_batch tokens x n_expert_used experts;
        // beyond that plan() admits the excess instead of running out of dummies
        n_dummy    = cpu_miss ? std::min(n_slots/2, 32*n_expert_used_hint) : 0;
        n_real     = n_slots - n_dummy;
        dummy_base = cpu_miss ? n_real : INT32_MAX; // not -1: the residency test compares >= to it
        GGML_ASSERT(!cpu_miss || (n_dummy > 0 && n_real > 0 && dummy_base > 0));
        slot_map.assign(n_layer, nullptr);
        miss_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_real; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_real ? s + 1 : -1;
        }
        head[0] = 0;
        tail[0] = n_real - 1;
        is_protected.assign(n_slots, false);
        missed_at.assign((size_t) n_layer*n_expert, 0);
        // default to 16 tokens' worth of plan() calls
        uint32_t win_tokens = 16;
        if (const char * env = getenv("GGML_MOE_CACHE_MISS_WINDOW")) {
            const int v = atoi(env);
            if (v > 0) {
                win_tokens = (uint32_t) v;
            }
        }
        miss_window = win_tokens * (uint32_t) std::max(n_layer, 1);
        if (const char * env = getenv("GGML_MOE_CACHE_ADMIT_RECENT")) {
            admit_window = (uint32_t) std::max(0, atoi(env)) * (uint32_t) std::max(n_layer, 1);
        }
        win_tokens_report = win_tokens;
        seen.assign(n_expert, 0);
        if (const char * env = getenv("GGML_MOE_CACHE_TRACE"); env && *env) {
            if (FILE * f = fopen(env, "wb")) {
                setvbuf(f, nullptr, _IOFBF, 1 << 20);
                trace.reset(f, [](FILE * f) { fclose(f); });
            }
        }
    }

    // GGML_MOE_CACHE_VALIDATE=1: assert the SLRU lists are well formed. A doubly linked list
    // with two segments and an LRU-end insertion point is easy to corrupt in a way that stays
    // invisible (a wrong hit rate, not a crash), so this walks both lists and checks that every
    // real slot appears exactly once, that prev/next agree, and that is_protected matches the
    // segment the slot was actually found in.
    void validate() const {
        std::vector<int> seen_in(n_real, -1);
        int32_t total = 0;
        for (int segment = 0; segment < 2; ++segment) {
            int32_t last = -1;
            for (int32_t s = head[segment]; s >= 0; s = next[s]) {
                GGML_ASSERT(s < n_real);
                GGML_ASSERT(seen_in[s] == -1);        // no slot in two places, no cycles
                GGML_ASSERT(prev[s] == last);          // prev agrees with the walk
                GGML_ASSERT(is_protected[s] == (segment == 1));
                seen_in[s] = segment;
                last = s;
                total++;
            }
            GGML_ASSERT(tail[segment] == last);        // tail is the end of the walk
        }
        GGML_ASSERT(total == n_real);                  // every real slot is in exactly one list
        GGML_ASSERT(n_protected == (int32_t) std::count(seen_in.begin(), seen_in.end(), 1));
    }

    // Admission point for a miss. The upload itself is unavoidable -- the expert has to be in a
    // slot to be computed this step -- so the only thing a policy can buy is not displacing a
    // recurring expert with a one-shot.
    //
    // Default (lru_insert off) is plain SLRU: admit at the probation MRU end, which evicts the
    // probation LRU entry even when the newcomer has never been seen before and the victim is a
    // recurring expert merely waiting to be re-hit.
    //
    // With lru_insert, an expert that has NEVER missed before is admitted at the probation LRU
    // end instead, making it the next victim unless it earns promotion by being hit again (which
    // touch() handles). Experts with a miss history keep the MRU insertion point. This is the
    // classic LRU-insertion-point policy and needs no extra segment or slots.
    void admit(int32_t s, int32_t il, int32_t e) {
        const bool unproven = lru_insert && missed_at[(size_t) il*n_expert + e] == 0;
        move(s, false, unproven);
    }

    // Classify a miss as one-shot or recurring. Called from BOTH miss paths: the miss stream is
    // identical whether the miss is uploaded (production) or computed on the CPU, and gating this
    // on cpu_miss meant the measurement only accrued in the one mode nobody runs.
    void classify_miss(int32_t il, int32_t e) {
        uint32_t & last = missed_at[(size_t) il*n_expert + e];
        if (last == 0) {
            n_miss_first++;
        } else if (n_plan - last <= miss_window) {
            n_miss_window++;
        } else {
            n_miss_far++;
        }
        last = n_plan;
    }

    // move slot s to the most recently used end of a segment
    // at_lru: insert at the segment's LRU end (next to be evicted) instead of its MRU end.
    // Used to admit unproven experts without displacing a recurring one -- see admit().
    void move(int32_t s, bool protect, bool at_lru = false) {
        const bool from = is_protected[s];
        if (from == protect && s == (at_lru ? head[from] : tail[from])) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        if (at_lru) {
            next[s] = head[protect];
            prev[s] = -1;
            if (head[protect] >= 0) {
                prev[head[protect]] = s;
            } else {
                tail[protect] = s;
            }
            head[protect] = s;
        } else {
            prev[s] = tail[protect];
            next[s] = -1;
            if (tail[protect] >= 0) {
                next[tail[protect]] = s;
            } else {
                head[protect] = s;
            }
            tail[protect] = s;
        }
        is_protected[s] = protect;
        n_protected += int(protect) - int(from);
    }

    void touch(int32_t s) {
        move(s, true);
        if (n_protected > n_slots/2) {
            move(head[1], false);
        }
    }

    // may_fail: in CPU-miss mode an unavailable victim just means "do not admit this expert", the
    // CPU computes it. Without it, declining is not an option and no victim is a hard logic error.
    int32_t victim(int32_t il, bool may_fail = false) const {
        for (int segment = 0; segment < 2; ++segment) {
            for (int32_t s = head[segment]; s >= 0; s = next[s]) {
                const int32_t key = key_of[s];
                // keep every expert selected by this request, including earlier fills
                if (key < 0 || key / n_expert != il || seen[key % n_expert] != seen_gen) {
                    return s;
                }
            }
        }
        if (may_fail) {
            return -1;
        }
        GGML_ABORT("no SLRU victim");
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids in layer il, evicting from probation first
    // returns false if the ids select more distinct experts than there are slots
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, std::vector<fill> & fills, size_t & n_hit) {
        fills.clear();
        n_hit = 0;

        if (trace) {
            int16_t rec[2 + 1024];
            const size_t n = std::min<size_t>(n_ids, 1024);
            rec[0] = (int16_t) il;
            rec[1] = (int16_t) n;
            for (size_t i = 0; i < n; ++i) {
                rec[2 + i] = (int16_t) ids[i];
            }
            fwrite(rec, sizeof(int16_t), 2 + n, trace.get());
        }

        n_plan++;
        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_real) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // A dummy-slotted expert is NOT resident, but its slot index is >= 0 and would therefore
        // pass the `slots[e] >= 0` residency test below. Clear it for the experts selected this
        // step so residency stays one comparison everywhere else. Entries left stale from earlier
        // steps are never read: the device only gathers the rows named by this step's ids.
        if (cpu_miss) {
            for (int32_t e : uniq) {
                if (slots[e] >= dummy_base) {
                    slots[e] = -1;
                }
            }
        }

        // promote hits before choosing victims for misses
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                touch(slots[e]);
                n_hit++;
            }
        }

        // CPU-miss mode: the misses are computed on the CPU, so they must NOT be uploaded and must
        // NOT evict the hot set -- that eviction-on-every-miss is what makes the cache and
        // speculative decoding destroy each other today (a K-token draft force-admits the whole
        // per-layer expert union, and victim() refuses to evict the current request, so it evicts
        // the protected half instead). Here a miss is pointed at the null slot, recorded in the
        // miss map for the CPU pass, and only a bounded number are admitted as an investment.
        if (cpu_miss) {
            int32_t * misses       = miss_map[il];
            int32_t   budget       = fill_budget;
            int32_t   n_dummy_used = 0;   // per layer, per step: each miss takes a distinct dummy

            // every expert not selected this step reads -1 from the miss map, so a stale entry
            // from an earlier step can never feed a row to the CPU pass
            for (int32_t e : uniq) {
                misses[e] = -1;
            }

            std::sort(uniq.begin(), uniq.end());
            for (int32_t e : uniq) {
                if (slots[e] >= 0) {
                    continue; // resident: the device pass computes it, the CPU pass skips it
                }
                // admit a few, so a cold cache still converges on the hot set; with a doorkeeper
                // (GGML_MOE_CACHE_ADMIT_RECENT=W tokens) only an expert that already missed within the
                // last W tokens is worth its PCIe upload -- a first or rare miss stays on the CPU
                const uint32_t last_miss = missed_at[(size_t) il*n_expert + e];
                const bool recurring = admit_window == 0 || (last_miss != 0 && n_plan - last_miss <= admit_window);
                if (budget > 0 && recurring) {
                    const int32_t s = victim(il, /* may_fail */ true);
                    if (s >= 0) {
                        if (key_of[s] >= 0) {
                            slot_map[key_of[s] / n_expert][key_of[s] % n_expert] = -1;
                        }
                        key_of[s] = il*n_expert + e;
                        slots[e]  = s;
                        admit(s, il, e);
                        fills.push_back({ e, s });
                        budget--;
                        continue;
                    }
                }
                // Not admitted. Give this expert its OWN dummy slot so no token ever repeats an
                // expert id (see the pool comment above). If the pool is exhausted -- more distinct
                // misses in one step than max_batch x n_expert_used -- fall back to admitting, which
                // costs an upload but is always correct.
                if (n_dummy_used >= n_dummy) {
                    const int32_t s = victim(il, /* may_fail */ true);
                    if (s >= 0) {
                        if (key_of[s] >= 0) {
                            slot_map[key_of[s] / n_expert][key_of[s] % n_expert] = -1;
                        }
                        key_of[s] = il*n_expert + e;
                        slots[e]  = s;
                        admit(s, il, e);
                        fills.push_back({ e, s });
                        continue;
                    }
                    return false; // no dummy and no victim: let the caller abort loudly
                }
                slots[e]  = dummy_base + n_dummy_used++;
                misses[e] = e;

                classify_miss(il, e);
            }
            if (do_validate) {
                validate();
            }
            return true;
        }
        // sorted misses usually get consecutive slots, so the uploads can be merged
        std::sort(uniq.begin(), uniq.end());
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                continue;
            }
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_of[s] / n_expert][key_of[s] % n_expert] = -1;
            }
            key_of[s] = il*n_expert + e;
            slots[e] = s;
            admit(s, il, e);   // before classify_miss: admit() reads the history it overwrites
            fills.push_back({ e, s });
            classify_miss(il, e);
        }
        if (do_validate) {
            validate();
        }
        return true;
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // autonomous decode: admission uploads go on a second stream (see copy_auton)
        ggml_backend_t       side = nullptr;  // a second backend of the same device = its own stream
        ggml_backend_event_t mark = nullptr;  // "the compute stream got here", recorded per upload batch
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_slru slru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * miss_map = nullptr;   // I32 [1, n_expert] on the DEVICE, CPU-miss mode only
        std::vector<int32_t> miss_stage;    // host staging for miss_map, written by the slru
        uint64_t      planned  = 0;         // graph stamp of the last plan, so two host maps plan once
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks

        // async CPU-miss mode
        ggml_tensor * cpu_out = nullptr;    // F32 [n_embd, 1] in host memory, a "weight" like the slot map
        ggml_tensor * ax      = nullptr;    // device FFN input registered by the last graph build
        ggml_tensor * ax_base = nullptr;    // ax->view_src, or ax, taken at registration
        ggml_tensor * aw      = nullptr;    // device router weights registered by the last graph build
        const ggml_tensor * aup = nullptr, * agate = nullptr, * adown = nullptr; // host experts
        bool          out_ready = false;    // the slot-map callback produced (or zeroed) cpu_out this step
        bool          job_live  = false;    // ... and it is being computed by the pool
    };

    // CPU-miss mode is opt-in while it is being measured: GGML_MOE_CACHE_CPU_MISS=1, with an
    // optional admission budget in GGML_MOE_CACHE_FILL_BUDGET (experts admitted per layer per step).
    bool cpu_miss    = false;
    bool cpu_async   = false;
    bool lru_insert  = false;
    bool do_validate = false;

    // GGML_MOE_CACHE_PREFILL_FILL (default 1): prompt batches place the experts they upload anyway
    // in never-used slots, at most an equal share per layer (see prefill_fill)
    bool prefill_fill_on = true;
    std::vector<int32_t> n_prefill_filled; // per layer

    // GGML_MOE_CACHE_STATS_EVERY=N: log the hit rate and miss profile every N plan() calls
    uint64_t stats_every = 0;
    uint64_t n_planned   = 0;

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t bytes  = 0;
        size_t stale  = 0;  // copy_experts: stale dummy slots refused (served from host instead)
        size_t filled = 0;  // prefill_fill: experts placed in free slots by prompt batches
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, int32_t> layer_of; // slot map -> layer

    std::vector<int32_t> ids;
    std::vector<moe_cache_slru::fill> fills;

    // async CPU-miss mode
    std::unordered_map<const ggml_tensor *, int32_t> cpu_out_of; // cpu_out -> layer
    std::unique_ptr<moe_cpu_pool> pool;

    // GGML_MOE_CPU_MIRROR=1: node-local copies of the host expert weights, one per NUMA node, so the
    // pool never reads across the socket link. MEASURED 2026-11-28 (all-CPU, 10 experts per job): 16
    // threads over both sockets on the interleaved weights 825 us (~33 GB/s), 32 threads 816 us, 16
    // threads on ONE socket 544 us -- the link, not DRAM or cores, was the ceiling.
    int n_nodes = 1;
    std::vector<int> cpu_node;
    std::unordered_map<const ggml_tensor *, std::vector<uint8_t *>> mirror; // host expert -> per-node copy
    std::vector<std::pair<void *, size_t>> mirror_maps;

    const uint8_t * expert_base(const ggml_tensor * t, int nd) const {
        if (!mirror.empty()) {
            const auto it = mirror.find(t);
            if (it != mirror.end()) {
                return it->second[nd];
            }
        }
        return (const uint8_t *) t->data;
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

    void build_mirror() {
#if defined(__linux__)
        if (n_nodes < 2) {
            LLAMA_LOG_WARN("%s: GGML_MOE_CPU_MIRROR: only one NUMA node, nothing to mirror\n", __func__);
            return;
        }
        std::vector<const ggml_tensor *> tensors;
        for (const layer & l : layers) {
            if (l.cpu_out == nullptr) {
                continue;
            }
            for (const ggml_tensor * t : l.experts) {
                tensors.push_back(t);
            }
        }
        const uint64_t t0 = moe_now_ns();
        size_t total = 0;
        const size_t huge = 2u << 20;
        for (const ggml_tensor * t : tensors) {
            auto & copies = mirror[t];
            copies.resize(n_nodes, nullptr);
            const size_t sz = GGML_PAD(ggml_nbytes(t), huge);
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
                        const size_t n  = ggml_nbytes(t);
                        const size_t a  = n * i / per_node;
                        const size_t b  = n * (i + 1) / per_node;
                        memcpy(mirror[t][nd] + a, (const uint8_t *) t->data + a, b - a);
                    }
                });
            }
        }
        for (auto & w : workers) {
            w.join();
        }
        LLAMA_LOG_INFO("%s: GGML_MOE_CPU_MIRROR: %zu expert tensors copied to %d NUMA nodes, %.1f GiB in %.1f s\n",
            __func__, tensors.size(), n_nodes, total/1024.0/1024.0/1024.0, (moe_now_ns() - t0)/1e9);
#endif
    }
    moe_cpu_job          job;
    std::vector<float>   xbuf, wbuf, hfbuf, ybuf;
    bool                 cpu_f32 = false;
    std::vector<uint8_t> xq_gate, xq_up, hq;
    int      pool_threads = 16;
    int      pool_mode    = 2;
    uint64_t pool_spin_ns = 3000000;
    std::vector<int> pool_cpus;
    bool     main_pinned    = false;
    struct async_stats {
        size_t   steps = 0, jobs = 0, misses = 0;
        uint64_t job_ns = 0;    // post -> last worker done
        uint64_t wait_ns = 0;   // time the result callback spent waiting for the pool
        size_t   waited = 0;    // result callbacks that had to wait at all
        uint64_t start_ns = 0, last_start_ns = 0, p1_ns = 0, p2_ns = 0; // post->first start, post->last start, first start->barrier, barrier->done
        size_t   timed = 0;
        size_t   unready = 0;   // results requested with no job planned (a bug, see copy_cpu_out)
    } ast;
    // GGML_MOE_CACHE_HOST_PROFILE=1: where the host time of an async step goes, per layer
    bool hprof = false;
    struct host_prof {
        uint64_t tA0 = 0, tA2 = 0, tB2 = 0; int last_il = -1;
        uint64_t p_loop = 0, p_quant = 0, p_rest = 0; size_t n_p = 0;
        uint64_t a_sync = 0, a_plan = 0, a_up = 0, a_post = 0, a_tail = 0, ab = 0, b_wait = 0, b_up = 0, ba = 0, tok = 0;
        size_t   n_a = 0, n_b = 0, n_ba = 0, n_tok = 0, n_fill_layers = 0;
    } hp;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // async CPU-miss results, pinned
    ggml_context_ptr ctx_out;
    ggml_backend_buffer_ptr buf_out;
    ggml_backend_buffer_type_t buft_out = nullptr;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()) {
        n_prefill_filled.assign(model.layers.size(), 0);
        if (const char * env = getenv("GGML_MOE_CACHE_PREFILL_FILL")) {
            prefill_fill_on = atoi(env) != 0;
        }
        if (const char * env = getenv("GGML_MOE_CACHE_CPU_MISS")) {
            cpu_miss = atoi(env) != 0;
        }
        if (const char * env = getenv("GGML_MOE_CACHE_CPU_ASYNC")) {
            cpu_async = atoi(env) != 0;
            cpu_miss  = cpu_miss || cpu_async;
        }
        if (const char * env = getenv("GGML_MOE_CPU_THREADS")) {
            pool_threads = std::max(1, atoi(env));
        }
        if (const char * env = getenv("GGML_MOE_CPU_SPIN_US")) {
            pool_spin_ns = strtoull(env, nullptr, 10)*1000ull;
        }
        pool_cpus = moe_parse_cpu_list(getenv("GGML_MOE_CPU_CPUS"));
        if (const char * env = getenv("GGML_MOE_CPU_MODE")) {
            pool_mode = atoi(env) == 0 ? 0 : 2;
        }
        if (const char * env = getenv("GGML_MOE_CACHE_HOST_PROFILE")) {
            hprof = atoi(env) != 0;
        }
        if (const char * env = getenv("GGML_MOE_CPU_F32")) {
            cpu_f32 = atoi(env) != 0;
        }
        if (const char * env = getenv("GGML_MOE_CACHE_STATS_EVERY")) {
            stats_every = strtoull(env, nullptr, 10);
        }
        if (const char * env = getenv("GGML_MOE_CACHE_LRU_INSERT")) {
            lru_insert = atoi(env) != 0;
        }
        if (const char * env = getenv("GGML_MOE_CACHE_VALIDATE")) {
            do_validate = atoi(env) != 0;
        }
        if (cpu_miss) {
            // ggml_add_id indexes an expert bias by the TRUE expert id, not by the slot, so a
            // null-slotted expert would still have its bias added and contribute a non-zero row.
            // Summing the device and CPU passes would then double-count it. Refuse instead.
            for (const auto & l : model.layers) {
                if (l.ffn_gate_up_exps_b || l.ffn_up_exps_b || l.ffn_gate_exps_b || l.ffn_down_exps_b) {
                    LLAMA_LOG_WARN("%s: this model has expert bias, CPU-miss mode is not supported, disabling it\n", __func__);
                    cpu_miss  = false;
                    cpu_async = false;
                    break;
                }
            }
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // one extra slot at the end, CUDA MMQ can read past the last expert
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        size_t n_tensors_out  = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            size_t        budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            // the miss maps live in the same device buffer but are not covered by alloc_size
            if (cpu_miss) {
                const size_t miss_bytes = g.layers.size()*n_expert*sizeof(int32_t);
                budget = budget > miss_bytes ? budget - miss_bytes : 0;
            }
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            // cpu_miss MUST be set before init(): init() sizes the dummy pool from it, and with it
            // still false the pool is empty and dummy_base is -1 -- which makes the residency reset
            // `slots[e] >= dummy_base` always true (every expert reads as not resident, hit rate
            // 0.00%) and the pool-exhausted test always true (every miss is uploaded). MEASURED
            // that way round: 0 hits, 38772 misses, 102 GB uploaded, 7.78 t/s against 43.25.
            g.slru.cpu_miss    = cpu_miss;
            g.slru.lru_insert  = lru_insert;
            g.slru.do_validate = do_validate;
            if (const char * env = getenv("GGML_MOE_CACHE_FILL_BUDGET")) { g.slru.fill_budget = atoi(env); }
            g.slru.init(model.layers.size(), n_expert, g.n_slots, n_expert_used);
            // + one miss map per layer in CPU-miss mode; without this the device context runs out
            // of tensor metadata slots and ggml_new_tensor_2d returns null
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size()) + (cpu_miss ? g.layers.size() : 0);
            n_tensors_host  += g.layers.size();
            n_tensors_out   += cpu_async ? g.layers.size() : 0;
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        if (n_tensors_out > 0) {
            ctx_out = init_ctx(n_tensors_out + 1); // + the autonomous mode's pinned buffers
        }
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = il;
                if (cpu_miss) {
                    // DEVICE side, deliberately: a second HOST map would be a second scheduler
                    // input and would therefore fire the copy callback a second time, in an order
                    // the scheduler does not guarantee. Keeping one host weight keeps one callback,
                    // which uploads this tensor from the staging vector after it has planned.
                    l.miss_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.miss_map, "moe_cache.miss_map-%d", il);
                    l.miss_stage.assign(g.ref[0]->ne[2], -1);
                }
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (cpu_async) {
                    // n_embd = rows of the down projection
                    const ggml_tensor * down = model.layers[il].ffn_down_exps;
                    // the pool quantizes h block by block in the down projection's vec_dot type
                    const bool blk_ok = down != nullptr &&
                        down->ne[0] % ggml_blck_size(ggml_get_type_traits_cpu(down->type)->vec_dot_type) == 0 &&
                        ggml_blck_size(ggml_get_type_traits_cpu(down->type)->vec_dot_type) <= 256;
                    if (blk_ok) {
                        l.cpu_out = ggml_new_tensor_2d(ctx_out.get(), GGML_TYPE_F32, down->ne[1], 1);
                        ggml_format_name(l.cpu_out, "moe_cache.cpu_out-%d", il);
                        cpu_out_of[l.cpu_out] = il;
                        // autonomous mode, per layer: x, w, ids, view, two flags (each 64-byte aligned)
                        au_stride = std::max(au_stride, GGML_PAD(down->ne[1]*sizeof(float), 64) +
                            2*GGML_PAD((size_t) std::max<int64_t>(n_expert_used, 1)*sizeof(int32_t), 64) +
                            GGML_PAD((size_t) g.ref[0]->ne[2]*sizeof(int32_t), 64) + 128);
                        if (buft_out == nullptr) {
                            // PINNED host memory: an async upload from pageable memory makes CUDA
                            // synchronize the stream first, which would serialize the CPU pass
                            // behind the device pass it is meant to overlap
                            buft_out = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[g.id].backend));
                            if (buft_out == nullptr) {
                                buft_out = ggml_backend_cpu_buffer_type();
                            }
                        }
                    }
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (ctx_out && au_stride > 0) {
            au_buf = ggml_new_tensor_1d(ctx_out.get(), GGML_TYPE_I8, (int64_t) (au_stride*layers.size()));
            ggml_set_name(au_buf, "moe_cache.autonomous");
        }
        if (ctx_out) {
            buf_out = llama_memory_bufs::alloc_buf(ctx_out.get(), buft_out, no_alloc, "MoE cache CPU results");
            if (!no_alloc) {
                ggml_backend_buffer_clear(buf_out.get(), 0);
            }
            ggml_backend_buffer_set_usage(buf_out.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // all slots are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        g.slru.slot_map[il] = (int32_t *) layers[il].slot_map->data;
                    }
                    if (layers[il].miss_map != nullptr) {
                        g.slru.miss_map[il] = layers[il].miss_stage.data();
                    }
                }
            }
        }

        if (cpu_async && !no_alloc) {
            cpu_node = read_cpu_node(n_nodes);
            if (const char * env = getenv("GGML_MOE_CPU_MIRROR"); env && atoi(env) != 0) {
                build_mirror();
            }
            pool = std::make_unique<moe_cpu_pool>(pool_threads, pool_spin_ns, pool_cpus);
            pool->cpu_node = cpu_node;

            // GPU-autonomous decode: needs pinned buffers and the device's stream memory ops
            const char * env_au = getenv("GGML_MOE_CPU_AUTONOMOUS");
            if ((env_au == nullptr || atoi(env_au) != 0) && au_buf != nullptr && buft_out != ggml_backend_cpu_buffer_type() &&
                    n_expert_used > 0) {
                bool ok = true;
                for (const device & d : devices) {
                    ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
                    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                    stream_wait_t  w  = reg ? (stream_wait_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_stream_wait_u32")  : nullptr;
                    stream_write_t wr = reg ? (stream_write_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_stream_write_u32") : nullptr;
                    ok = ok && w != nullptr && wr != nullptr && (s_wait == nullptr || s_wait == w);
                    s_wait = w;
                    s_write = wr;
                }
                auton = ok;
                const char * env_ks = getenv("GGML_MOE_CACHE_KERNEL_SYNC");
                if (auton && (env_ks == nullptr || atoi(env_ks) != 0)) {
                    bool kok = true;
                    for (const device & d : devices) {
                        ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
                        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                        k_out_t ko = reg ? (k_out_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_copy_to_host_mapped_set_u32")    : nullptr;
                        k_in_t  ki = reg ? (k_in_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_wait_u32_copy_from_host_mapped") : nullptr;
                        kok = kok && ko != nullptr && ki != nullptr;
                        k_out = ko;
                        k_in  = ki;
                    }
                    if (!kok) {
                        k_out = nullptr;
                        k_in  = nullptr;
                    }
                }
            }
            if (auton) {
                // GGML_MOE_CACHE_SIDE_UPLOAD (default 1): admission uploads on a second stream
                const char * env_su = getenv("GGML_MOE_CACHE_SIDE_UPLOAD");
                bool side_ok = env_su == nullptr || atoi(env_su) != 0;
                for (device & d : devices) {
                    ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
                    ggml_backend_dev_props props;
                    if (side_ok && dev != nullptr) {
                        ggml_backend_dev_get_props(dev, &props);
                        side_ok = props.caps.events && props.caps.async;
                    }
                    if (side_ok) {
                        d.side = ggml_backend_dev_init(dev, nullptr);
                        d.mark = d.side ? ggml_backend_event_new(dev) : nullptr;
                        side_ok = d.side != nullptr && d.mark != nullptr;
                    }
                }
                side_up = side_ok;
                if (!side_up) {
                    free_side();
                }
                au.resize(layers.size());
                for (size_t il = 0; il < layers.size(); ++il) {
                    if (layers[il].cpu_out == nullptr) {
                        continue;
                    }
                    uint8_t * p = (uint8_t *) au_buf->data + il*au_stride;
                    const size_t n_embd   = layers[il].cpu_out->ne[0];
                    const size_t n_expert = groups[layers[il].ig].ref[0]->ne[2];
                    au_layer & a = au[il];
                    a.x    = (float *)   p; p += GGML_PAD(n_embd*sizeof(float), 64);
                    a.w    = (float *)   p; p += GGML_PAD(n_expert_used*sizeof(int32_t), 64);
                    a.ids  = (int32_t *) p; p += GGML_PAD(n_expert_used*sizeof(int32_t), 64);
                    a.view = (int32_t *) p; p += GGML_PAD(n_expert*sizeof(int32_t), 64);
                    a.flag_in  = (uint32_t *) p; p += 64;
                    a.flag_out = (uint32_t *) p;
                    *a.flag_in = *a.flag_out = 0;
                    if (side_up) {
                        a.up_done = ggml_backend_event_new(ggml_backend_get_device(devices[groups[layers[il].ig].id].backend));
                        GGML_ASSERT(a.up_done != nullptr);
                    }
                }
                LLAMA_LOG_INFO("%s: async CPU-miss mode: admission uploads %s\n", __func__, side_up ?
                    "on a side stream, visible one token later (GGML_MOE_CACHE_SIDE_UPLOAD=0 to disable)" : "on the compute stream");
            }
            LLAMA_LOG_INFO("%s: async CPU-miss mode: %s%s\n", __func__, auton ?
                "GPU-autonomous decode (device-side waits on pool flags, cache planning one token behind)" :
                "graph thread syncs per layer (GGML_MOE_CPU_AUTONOMOUS=0 or no stream memory ops)",
                !auton ? "" : k_out ? ", handshakes as kernels (GGML_MOE_CACHE_KERNEL_SYNC=0: memcpys + stream memory ops)" :
                                      ", handshakes as memcpys + stream memory ops");
            LLAMA_LOG_INFO("%s: async CPU-miss mode: %d spinning threads (spin %.1f ms)%s%s\n", __func__,
                pool_threads, pool_spin_ns/1e6, pool_cpus.empty() ? "" : ", pinned to GGML_MOE_CPU_CPUS=",
                pool_cpus.empty() ? "" : getenv("GGML_MOE_CPU_CPUS"));
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]));
                }
            }
        }
    }

    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    ~impl() {
        if (pool && !auton) {
            pool->wait();
        }
        log_stats();
        if (pool) {
            // autonomous: a job can only be outstanding if a graph was abandoned mid-token; its
            // thread 0 waits for a flag no device will write, and the pool's stop flag ends that
            pool.reset();
        }
        free_side();
#if defined(__linux__)
        for (auto & [p, sz] : mirror_maps) {
            munmap(p, sz);
        }
#endif
    }

    ggml_tensor * get_cpu_out(int32_t il, int64_t n_tokens) const {
        if (!cpu_async || !pool || n_tokens != 1 || get_slot_map(il, n_tokens, n_expert_used) == nullptr) {
            return nullptr;
        }
        return layers[il].cpu_out;
    }

    void arm_cpu_async(int32_t il, ggml_tensor * x, ggml_tensor * w, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * down) {
        layer & l = layers[il];
        l.ax      = x;
        l.ax_base = x->view_src ? x->view_src : x;
        l.aw      = w;
        l.aup   = up;
        l.agate = gate;
        l.adown = down;
    }

    // is t, or a view of base, read by a node of graph. Pointer comparisons only: t may be left
    // over from a graph that has since been rebuilt, so it must never be dereferenced here.
    static bool graph_reads(const ggml_cgraph * graph, const ggml_tensor * t, const ggml_tensor * base) {
        const int n_nodes = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(graph));
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(const_cast<ggml_cgraph *>(graph), i);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                const ggml_tensor * s = node->src[j];
                if (s == nullptr) {
                    continue;
                }
                if (s == t || s == base || s->view_src == base) {
                    return true;
                }
            }
        }
        return false;
    }

    // slot-map callback, after plan(): build the job for this token's misses and start it
    // Fill `job` with the misses among ids: experts whose slot in `slots` is a dummy (>= dummy_base).
    // Returns the number of misses; with none, out is zeroed and job.n_miss is 0. Called on the graph
    // thread (post_cpu_job) and on pool thread 0 (setup_task), so it only reads state that is fixed
    // while jobs are in flight, plus the buffers it is given.
    int build_job(moe_cpu_job & job, const layer & l, const int32_t * ids, size_t n_ids, const float * w,
                  const float * x, const int32_t * slots, int32_t dummy_base, float * out,
                  std::vector<uint8_t> & xqg, std::vector<uint8_t> & xqu, std::vector<uint8_t> & hqv,
                  std::vector<float> & hfv, std::vector<float> & yv) const {
        const int n_embd = (int) l.cpu_out->ne[0];

        job.n_nodes = mirror.empty() ? 1 : n_nodes;
        int n_miss = 0;
        for (size_t k = 0; k < n_ids; ++k) {
            const int32_t e = ids[k];
            if (slots[e] >= dummy_base) {
                GGML_ASSERT(n_miss < moe_cpu_job::max_miss);
                for (int nd = 0; nd < job.n_nodes; ++nd) {
                    job.gate[nd][n_miss] = expert_base(l.agate, nd) + e*l.agate->nb[2];
                    job.up  [nd][n_miss] = expert_base(l.aup,   nd) + e*l.aup->nb[2];
                    job.down[nd][n_miss] = expert_base(l.adown, nd) + e*l.adown->nb[2];
                }
                job.wt[n_miss] = w[k];
                n_miss++;
            }
        }
        job.n_miss = n_miss;
        if (n_miss == 0) {
            memset(out, 0, n_embd*sizeof(float));
            return 0;
        }

        const auto * tr_gate = ggml_get_type_traits_cpu(l.agate->type);
        const auto * tr_up   = ggml_get_type_traits_cpu(l.aup->type);
        const auto * tr_down = ggml_get_type_traits_cpu(l.adown->type);
        const ggml_type vt_gate = tr_gate->vec_dot_type;
        const ggml_type vt_up   = tr_up->vec_dot_type;
        const ggml_type vt_down = tr_down->vec_dot_type;
        const int n_ff = (int) l.adown->ne[0];

        // Q8_K (the vec_dot type of the K-quants) through the pool's AVX2 quantizer, bit-identical to
        // ggml's, which is the scalar reference on x86 (~8.6 us here, on the critical path)
        auto quantize_x = [&](ggml_type vt, std::vector<uint8_t> & dst) {
            dst.resize(ggml_row_size(vt, n_embd));
            if (vt != GGML_TYPE_Q8_K || !moe_quantize_row_q8_K(x, dst.data(), n_embd)) {
                ggml_get_type_traits_cpu(vt)->from_float(x, dst.data(), n_embd);
            }
        };
        quantize_x(vt_gate, xqg);
        if (vt_up == vt_gate) {
            job.xq_up = xqg.data();
        } else {
            quantize_x(vt_up, xqu);
            job.xq_up = xqu.data();
        }

        job.n_embd    = n_embd;
        job.n_ff      = n_ff;
        job.blk       = (int) ggml_blck_size(vt_down);
        job.blk_bytes = ggml_type_size(vt_down);
        job.hq_row    = ggml_row_size(vt_down, n_ff);
        hqv.resize(job.hq_row*n_miss);
        yv.resize((size_t) n_miss*n_embd);
        hfv.resize((size_t) n_miss*n_ff);
        job.ybuf      = yv.data();
        job.hf        = hfv.data();
        job.gate_row  = l.agate->nb[1];
        job.up_row    = l.aup->nb[1];
        job.down_row  = l.adown->nb[1];
        job.xq_gate   = xqg.data();
        // the pool copies these per thread; differing sizes would need two lengths, so fall back to shared reads
        job.xq_bytes  = (job.xq_up == job.xq_gate || xqg.size() == xqu.size()) ? xqg.size() : SIZE_MAX;
        job.hq        = hqv.data();
        job.out       = out;
        job.vd_gate   = tr_gate->vec_dot;
        job.vd_up     = tr_up->vec_dot;
        job.vd_down   = tr_down->vec_dot;
        job.q_h       = ggml_get_type_traits_cpu(vt_down)->from_float;
        job.f32       = cpu_f32;
        // balanced-rows mode unless the job outgrows its per-thread buffers (GGML_MOE_CPU_MODE overrides)
        job.mode      = (n_miss <= moe_cpu_job::max_miss_local && job.hq_row <= 4352) ? pool_mode : 0;
        if (cpu_f32) {
            job.x       = x;
            job.tf_gate = ggml_get_type_traits(l.agate->type)->to_float;
            job.tf_up   = ggml_get_type_traits(l.aup->type)->to_float;
            job.tf_down = ggml_get_type_traits(l.adown->type)->to_float;
        }
        return n_miss;
    }

    // slot-map callback, after plan(): build the job for this token's misses and start it
    void post_cpu_job(layer & l, int32_t il) {
        const group & g = groups[l.ig];
        ast.steps++;
        l.out_ready = true;
        const int n_miss = build_job(job, l, ids.data(), ids.size(), wbuf.data(), xbuf.data(), g.slru.slot_map[il],
                                     g.slru.dummy_base, (float *) l.cpu_out->data, xq_gate, xq_up, hq, hfbuf, ybuf);
        if (n_miss == 0) {
            l.job_live = false;
            return;
        }
        job_t_post = moe_now_ns();
        pool->post(&job);
        l.job_live = true;
        ast.jobs++;
        ast.misses += n_miss;
    }

    // ---- GPU-autonomous decode (GGML_MOE_CPU_AUTONOMOUS, default on where stream memory ops work) ----
    // The graph thread never waits on the device inside a token. The slot-map callback (A) queues on the
    // device stream copies of this layer's router ids, FFN input and router weights into PINNED per-layer
    // buffers followed by a flag write, posts a deferred job, uploads the slot map and returns; pool
    // thread 0 waits for the flag, builds the job (setup_task) and the pool computes the misses. The
    // result callback (B) queues a device-side wait on the pool's done flag and the upload, and returns.
    // So the host runs ahead and the device never idles on a host round trip -- it only waits for the
    // CPU result itself.
    //
    // Cache planning needs the ids on the host, so it moves ONE TOKEN LATER: callback A of layer L at
    // token t+1 plans with the ids of (t, L) (admissions, recency, stats) before building this step's
    // map. The map the device reads and the one the pool tests are the SAME snapshot (au_layer::view:
    // resident slot, else a zero-filled dummy), so every selected expert is computed exactly once.
    typedef bool (*stream_wait_t) (ggml_backend_t, const void *, uint32_t);
    typedef bool (*stream_write_t)(ggml_backend_t, void *, uint32_t);
    bool           auton   = false;
    stream_wait_t  s_wait  = nullptr;
    stream_write_t s_write = nullptr;
    // kernel-side handshakes (GGML_MOE_CACHE_KERNEL_SYNC, default 1): the inputs + flag_in, the
    // view, and the wait for flag_out + the result are each ONE small kernel on mapped pinned memory
    // instead of copy-engine memcpys and stream memory ops. MEASURED: dev-tests/fold-bench.cu and the
    // commit message; the memops are what makes the per-layer round trip slow, not the graph splits.
    typedef bool (*k_out_t)(ggml_backend_t, int, const ggml_tensor * const *, void * const *, uint32_t *, uint32_t);
    typedef bool (*k_in_t) (ggml_backend_t, const uint32_t *, uint32_t, ggml_tensor *, size_t, const void *, size_t);
    k_out_t k_out = nullptr;
    k_in_t  k_in  = nullptr;
    std::atomic<uint64_t> au_kfallback{0};
    struct au_layer {
        float    * x        = nullptr;  // [n_embd]   pinned, written by the device
        float    * w        = nullptr;  // [n_expert_used]
        int32_t  * ids      = nullptr;  // [n_expert_used]
        int32_t  * view     = nullptr;  // [n_expert] the slot map of this step (device and pool)
        uint32_t * flag_in  = nullptr;  // device -> pool: inputs landed (seq)
        uint32_t * flag_out = nullptr;  // pool -> device: result written (seq)
        uint64_t   task     = 0;        // pool job number of the last step
        uint32_t   seq      = 0;
        bool       pending  = false;    // ids holds a step not yet planned
        ggml_backend_event_t up_done = nullptr; // side stream: this layer's last admission uploads landed
        bool       up_pending = false;  // ... and the compute stream has not been made to wait for it
    };
    std::vector<au_layer> au;
    ggml_tensor * au_buf = nullptr;
    size_t        au_stride = 0;
    uint32_t      au_seq = 0;
    std::atomic<size_t> au_jobs { 0 }, au_misses { 0 }, au_fallback { 0 };
    uint64_t au_fill_ns = 0;
    size_t   au_fill_n  = 0;

    // Admission uploads on a side stream. On the compute stream an upload is a stream operation like
    // a kernel: the next kernel waits for the copy, ~220 us per 2.6 MiB expert over PCIe 3.0, a few
    // per token. Planning already runs a token behind, so an admitted expert is not needed by the
    // device this step: copy_auton hides it from this step's view (the pool computes it, like any
    // miss), queues its upload on the side stream after an event that orders it behind everything
    // the compute stream already has queued (earlier steps may still read the victim slot), and
    // records up_done; the next step of the layer makes the compute stream wait for up_done (long
    // since complete) before its view exposes the slot. Everything else that reads cache slots
    // (prompt batches, non-autonomous steps) first joins all outstanding uploads (join_side).
    bool side_up      = false;
    bool any_up_pend  = false;

    void join_side(ggml_backend_t backend) {
        if (!any_up_pend) {
            return;
        }
        for (au_layer & a : au) {
            if (a.up_pending) {
                ggml_backend_event_wait(backend, a.up_done);
                a.up_pending = false;
            }
        }
        any_up_pend = false;
    }

    void free_side() {
        for (au_layer & a : au) {
            if (a.up_done) {
                ggml_backend_event_free(a.up_done);
                a.up_done = nullptr;
            }
        }
        for (device & d : devices) {
            if (d.side) {
                ggml_backend_synchronize(d.side);
                ggml_backend_free(d.side);
                d.side = nullptr;
            }
            if (d.mark) {
                ggml_backend_event_free(d.mark);
                d.mark = nullptr;
            }
        }
    }

    static void setup_task_cb(void * ctx, moe_cpu_task & t) {
        static_cast<impl *>(ctx)->setup_task(t);
    }

    // pool thread 0, once the device has written this step's inputs
    void setup_task(moe_cpu_task & t) {
        const au_layer & a = au[t.il];
        const layer & l = layers[t.il];
        const group & g = groups[l.ig];
        t.job = &t.own;
        const int n_miss = build_job(t.own, l, a.ids, (size_t) n_expert_used, a.w, a.x, a.view, g.slru.dummy_base,
                                     (float *) l.cpu_out->data, t.xq, t.xq2, t.hq, t.hf, t.ybuf);
        if (n_miss > 0) {
            au_jobs.fetch_add(1, std::memory_order_relaxed);
            au_misses.fetch_add(n_miss, std::memory_order_relaxed);
        }
    }

    // queue the expert uploads of an admission plan on the device stream
    size_t upload_fills(ggml_backend_t backend, const layer & l, const group & g) {
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                i += n;
            }
        }
        return bytes;
    }

    // callback A of an async single-token step in autonomous mode
    bool copy_auton(ggml_backend_t backend, layer & l, int32_t il, group & g, const ggml_tensor * sel, const ggml_tensor * src, ggml_tensor * dst) {
        au_layer & a = au[il];
        const int32_t n_expert = g.slru.n_expert;
        GGML_ASSERT(ggml_nbytes(src) == (size_t) n_expert*sizeof(int32_t));

        // the previous step of this layer is complete (its ids are read below, its buffers reused)
        if (a.task != 0) {
            pool->wait(a.task);
        }

        // the previous step's admission uploads of this layer: the compute stream waits for them
        // (device side, long complete) before this step's view can expose those slots
        if (a.up_pending) {
            ggml_backend_event_wait(backend, a.up_done);
            a.up_pending = false;
        }

        // plan the PREVIOUS token's step of this layer
        fills.clear();
        if (a.pending) {
            size_t n_hit = 0;
            if (stats_every > 0 && ++n_planned % stats_every == 0) {
                log_stats();
            }
            if (!g.slru.plan(il, a.ids, (size_t) n_expert_used, fills, n_hit)) {
                GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
            }
            stats_small.hits   += n_hit;
            stats_small.misses += fills.size();
            a.pending = false;
        }

        // the map of this step, shared by the device and the pool: never touched again until the
        // pool is done with this step
        const int32_t * slots = g.slru.slot_map[il];
        const int32_t   db    = g.slru.dummy_base;
        const int32_t   nd    = std::max(g.slru.n_dummy, 1);
        for (int32_t e = 0; e < n_expert; ++e) {
            const int32_t s = slots[e];
            a.view[e] = (s >= 0 && s < db) ? s : db + e % nd;
        }
        device & d = devices[g.id];
        if (d.side != nullptr) {
            for (const auto & f : fills) {
                a.view[f.expert] = db + f.expert % nd;  // uploading: not visible until the next step
            }
        }

        // this step's inputs to pinned memory, then the flag the pool waits for
        const uint32_t seq = ++au_seq == 0 ? ++au_seq : au_seq;
        const ggml_tensor * k_srcs[3] = { sel, l.ax, l.aw };
        void * const        k_dsts[3] = { a.ids, a.x, a.w };
        if (k_out == nullptr || !k_out(backend, 3, k_srcs, k_dsts, a.flag_in, seq)) {
            if (k_out != nullptr) {
                au_kfallback.fetch_add(1, std::memory_order_relaxed);
            }
            ggml_backend_tensor_get_async(backend, sel,  a.ids, 0, ggml_nbytes(sel));
            ggml_backend_tensor_get_async(backend, l.ax, a.x,   0, ggml_nbytes(l.ax));
            ggml_backend_tensor_get_async(backend, l.aw, a.w,   0, ggml_nbytes(l.aw));
            if (!s_write(backend, a.flag_in, seq)) {
                ggml_backend_synchronize(backend);
                __atomic_store_n(a.flag_in, seq, __ATOMIC_RELEASE);
                au_fallback.fetch_add(1, std::memory_order_relaxed);
            }
        }
        a.seq  = seq;
        a.task = pool->post_deferred(a.flag_in, a.flag_out, seq, &setup_task_cb, this, il);

        // admissions after the flag, so the pool starts first (an upload from pageable memory blocks)
        if (!fills.empty()) {
            const uint64_t t0 = moe_now_ns();
            if (d.side != nullptr) {
                ggml_backend_event_record(d.mark, backend);
                ggml_backend_event_wait(d.side, d.mark);
                stats_small.bytes += upload_fills(d.side, l, g);
                ggml_backend_event_record(a.up_done, d.side);
                a.up_pending = true;
                any_up_pend  = true;
            } else {
                stats_small.bytes += upload_fills(backend, l, g);
            }
            au_fill_ns += moe_now_ns() - t0;
            au_fill_n++;
        }

        if (k_in == nullptr || !k_in(backend, nullptr, 0, dst, 0, a.view, ggml_nbytes(src))) {
            if (k_in != nullptr) {
                au_kfallback.fetch_add(1, std::memory_order_relaxed);
            }
            ggml_backend_tensor_set_async(backend, dst, a.view, 0, ggml_nbytes(src));
        }

        a.pending   = true;
        l.out_ready = true;
        ast.steps++;
        return true;
    }
    uint64_t job_t_post = 0;

    // the job posted last is finished: wait for it if needed, take its stats, mark every layer free
    void consume_job() {
        if (!pool->done()) {
            const uint64_t t0 = moe_now_ns();
            pool->wait();
            ast.wait_ns += moe_now_ns() - t0;
            ast.waited++;
        }
        // the last worker stores t_done just AFTER its finished increment, so done() can be seen first
        uint64_t td;
        while ((td = pool->t_done.load(std::memory_order_acquire)) < job_t_post) {
            MOE_CPU_PAUSE();
        }
        ast.job_ns += td - job_t_post;
        const uint64_t ts = pool->t_start.load(), tl = pool->t_last_start.load(), tb = pool->t_bar.load();
        if (ts >= job_t_post && tl >= ts && tb >= tl && td >= tb) {
            ast.start_ns      += ts - job_t_post;
            ast.last_start_ns += tl - job_t_post;
            ast.p1_ns         += tb - ts;
            ast.p2_ns         += td - tb;
            ast.timed++;
        }
        for (layer & o : layers) {
            o.job_live = false;
        }
    }

    // result callback: wait for the pool and upload cpu_out
    bool copy_cpu_out(ggml_backend_t backend, int32_t il, const ggml_tensor * src, ggml_tensor * dst) {
        layer & l = layers[il];
        if (auton && l.out_ready && au[il].task != 0 && !l.job_live) {
            // autonomous: the device waits for the pool's flag; the host goes on
            au_layer & a = au[il];
            l.out_ready = false;
            if (k_in != nullptr && k_in(backend, a.flag_out, a.seq, dst, 0, src->data, ggml_nbytes(src))) {
                return true;  // one kernel: wait for flag_out, then fetch the result
            }
            if (k_in != nullptr) {
                au_kfallback.fetch_add(1, std::memory_order_relaxed);
            }
            if (!s_wait(backend, a.flag_out, a.seq)) {
                pool->wait(a.task);
                au_fallback.fetch_add(1, std::memory_order_relaxed);
            }
            ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));
            return true;
        }
        const uint64_t tB0 = hprof ? moe_now_ns() : 0;
        if (hprof && hp.last_il == il && hp.tA2 != 0) { hp.ab += tB0 - hp.tA2; }
        uint64_t tB1 = tB0;
        if (!l.out_ready) {
            // the slot-map callback of this step did not start a job, so the misses of this layer
            // contribute nothing and the output is WRONG. Not expected (graph build arms the layer and
            // a rebuilt graph re-arms it); loud and counted rather than silent.
            if (ast.unready++ < 10) {
                LLAMA_LOG_ERROR("%s: layer %d: async CPU-miss result requested with no job planned, the missed experts are dropped\n", __func__, il);
            }
            memset(src->data, 0, ggml_nbytes(src));
        } else if (l.job_live) {
            consume_job();
        }
        if (hprof) { tB1 = moe_now_ns(); }
        l.out_ready = false;
        ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));
        if (hprof) {
            const uint64_t tB2 = moe_now_ns();
            hp.b_wait += tB1 - tB0; hp.b_up += tB2 - tB1; hp.n_b++;
            hp.tB2 = tB2;
        }
        return true;
    }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        return l.slot_map;
    }

    ggml_tensor * get_miss_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
        if (!cpu_miss || get_slot_map(il, n_tokens, n_expert_used) == nullptr) {
            return nullptr;
        }
        return layers[il].miss_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    // Prompt batches only READ the cache (see copy_experts), so after start-up the cache fills
    // only as fast as decode admits -- in CPU-miss mode one expert per layer per step, behind a
    // doorkeeper. A cold prompt therefore runs on a nearly empty cache and uploads almost every
    // expert of every ubatch from host memory. MEASURED 2026-11-29, cold 80K-token agent prompt:
    // 162 s TTFT in CPU-miss mode vs 130 s in cache-only mode, whose admit-every-miss policy fills
    // the cache from the prompt's small batches; 777K of the 928K expert copies came from host.
    //
    // The ubatch uploads each selected expert that is not cached anyway, so uploading it into a
    // FREE slot and copying it on the device costs no extra PCIe traffic, only a device-to-device
    // copy. Free slots exist only until the cache first fills, and this never evicts, so it cannot
    // displace what decode cached; steady-state behaviour is unchanged. Each layer takes at most an
    // equal share of the slots, so the first layers of the first ubatch cannot claim the whole
    // cache and decode starts from a balanced one (filled slots sit in probation, evicted first).
    std::vector<int32_t> fill_order;

    void prefill_fill(ggml_backend_t backend, const ggml_tensor * w, const std::vector<int32_t> & count) {
        if (!prefill_fill_on) {
            return;
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return;
        }
        const int32_t il = it->second.il;
        layer & l = layers[il];
        group & g = groups[l.ig];
        if (backend != devices[g.id].backend || g.slru.free_slot() < 0) {
            return;
        }
        const int32_t share = g.slru.n_real / std::max<int32_t>((int32_t) g.layers.size(), 1);
        int32_t & n_done = n_prefill_filled[il];
        // the experts this ubatch selected most first: a 2K-token ubatch selects nearly every expert
        // of a layer, and its most used ones are the best guess at what decode will want next
        fill_order.clear();
        for (int32_t e = 0; e < (int32_t) count.size(); ++e) {
            if (count[e] > 0) {
                fill_order.push_back(e);
            }
        }
        std::stable_sort(fill_order.begin(), fill_order.end(), [&](int32_t a, int32_t b) { return count[a] > count[b]; });
        fills.clear();
        for (int32_t e : fill_order) {
            if (n_done >= share) {
                break;
            }
            const int32_t s = g.slru.fill_free(il, e);
            if (s < 0) {
                if (g.slru.free_slot() < 0) {
                    break;
                }
                continue; // already resident
            }
            fills.push_back({ e, s });
            n_done++;
        }
        if (fills.empty()) {
            return;
        }
        std::sort(fills.begin(), fills.end(), [](const moe_cache_slru::fill & a, const moe_cache_slru::fill & b) { return a.expert < b.expert; });
        join_side(backend);
        stats_copy.filled += fills.size();
        upload_fills(backend, l, g);
        fills.clear();
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        // Resident means a REAL slot: in CPU-miss mode an expert the decode path computed on the CPU
        // keeps its dummy slot index (>= dummy_base, zero-filled) in the host map until it is
        // selected again (plan() only clears the selected experts), and copying that would compute
        // the expert with zero weights in every later prompt batch of this layer.
        const int32_t * slots = g.slru.slot_map[b.il];
        const int32_t   db    = g.slru.dummy_base;
        if (slots == nullptr || slots[e] < 0) {
            return 0;
        }
        if (slots[e] >= db) {
            stats_copy.stale++;
            return 0;
        }
        join_side(backend);
        int64_t n = 1;
        while (e + n <= last && slots[e + n] == slots[e] + n && slots[e + n] < db) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        // GGML_MOE_MAIN_CPUS: pin the thread that runs the graph (and spins in these callbacks and in
        // CUDA's synchronize) away from the pool, so it never time-slices a pool worker -- one
        // descheduled worker stalls the whole job at its barrier / completion
        if (!main_pinned && pool) {
            main_pinned = true;
#if defined(__linux__)
            const std::vector<int> cpus = moe_parse_cpu_list(getenv("GGML_MOE_MAIN_CPUS"));
            if (!cpus.empty()) {
                cpu_set_t set;
                CPU_ZERO(&set);
                for (int c : cpus) {
                    CPU_SET(c, &set);
                }
                pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
                LLAMA_LOG_INFO("%s: graph thread pinned to GGML_MOE_MAIN_CPUS=%s\n", __func__, getenv("GGML_MOE_MAIN_CPUS"));
            }
#endif
        }
        if (!cpu_out_of.empty()) {
            const auto it_out = cpu_out_of.find(src);
            if (it_out != cpu_out_of.end()) {
                return copy_cpu_out(backend, it_out->second, src, dst);
            }
        }
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il = it->second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);
        const uint64_t tA0 = hprof ? moe_now_ns() : 0;
        if (hprof && hp.tB2 != 0) {
            if (il == hp.last_il + 1) { hp.ba += tA0 - hp.tB2; hp.n_ba++; } else { hp.tok += tA0 - hp.tB2; hp.n_tok++; }
        }

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, but only if the split already has inputs
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // async CPU-miss step: a single-token graph whose build registered this layer's FFN input
        // and router weights, and whose split (this one) really consumes them -- the pointer check
        // guards against a registration left over from a graph that has since been rebuilt
        const bool async_step = pool && l.cpu_out != nullptr && l.ax != nullptr &&
            ggml_nelements(sel) == n_expert_used &&
            graph_reads(graph, l.ax, l.ax_base) && graph_reads(graph, l.aw, l.aw);
        if (async_step && auton) {
            // before anything reads device data into pageable memory: that would block on the stream
            return copy_auton(backend, l, il, g, sel, src, dst);
        }

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));

        if (auton) {
            // a step the autonomous path does not take (several tokens, ...): the queue must be idle,
            // and a deferred plan of this layer is dropped (only its recency/stat update is lost)
            pool->wait();
            au[il].pending = false;
            join_side(backend);
        }
        if (async_step) {
            if (std::any_of(layers.begin(), layers.end(), [](const layer & o) { return o.job_live; })) {
                consume_job(); // never expected: the result callback of the previous layer consumed it
            }
            xbuf.resize(ggml_nelements(l.ax));
            wbuf.resize(ggml_nelements(l.aw));
            ggml_backend_tensor_get_async(backend, l.ax, xbuf.data(), 0, ggml_nbytes(l.ax));
            ggml_backend_tensor_get_async(backend, l.aw, wbuf.data(), 0, ggml_nbytes(l.aw));
        }
        ggml_backend_synchronize(backend);
        const uint64_t tA1 = hprof ? moe_now_ns() : 0;

        size_t n_hit = 0;
        // llama-server never tears the model down, so a destructor-only report is unreadable in
        // the configuration that matters. Dump every N plans when asked.
        if (stats_every > 0 && ++n_planned % stats_every == 0) {
            log_stats();
        }

        if (!g.slru.plan(il, ids.data(), ids.size(), fills, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }

        // async CPU-miss step: start the misses' job BEFORE the uploads below -- an upload from
        // pageable host memory blocks this thread for its whole PCIe transfer
        const uint64_t tA1b = hprof ? moe_now_ns() : 0;
        if (async_step) {
            post_cpu_job(l, il);
        }
        const uint64_t tA1c = hprof ? moe_now_ns() : 0;

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                i += n;
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size();
        st.bytes  += bytes;

        // CPU-miss mode (per-matmul path): the same callback uploads the miss map, so planning and both
        // maps stay in one place and in one order. plan() has just filled the staging vector.
        const uint64_t tA1d = hprof ? moe_now_ns() : 0;
        if (!async_step && cpu_miss && l.miss_map != nullptr) {
            ggml_backend_tensor_set_async(backend, l.miss_map, l.miss_stage.data(),
                                          0, ggml_nbytes(l.miss_map));
        }

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));

        if (hprof && async_step) {
            const uint64_t tA2 = moe_now_ns();
            hp.a_sync += tA1 - tA0; hp.a_plan += tA1b - tA1; hp.a_post += tA1c - tA1b; hp.a_up += tA1d - tA1c; hp.a_tail += tA2 - tA1d;
            hp.n_a++; hp.n_fill_layers += bytes > 0;
            hp.tA2 = tA2; hp.last_il = il;
        }
        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu, hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);

        // How much of the miss stream is worth caching at all. A large "first" share means most
        // misses are one-shot experts an admission doorkeeper should simply refuse; a large
        // "window" share means the cache is evicting experts it will need again, which is a
        // sizing or eviction problem instead. Collected in every mode, not just CPU-miss.
        for (const group & g : groups) {
            const auto & q = g.slru;
            const size_t n = q.n_miss_first + q.n_miss_window + q.n_miss_far;
            if (n == 0) {
                continue;
            }
            LLAMA_LOG_INFO("llama_moe_cache: miss profile: first-ever = %.1f%%, repeat within %u tokens (%u plans) = %.1f%%, older = %.1f%% (of %zu uncached misses)\n",
                100.0*q.n_miss_first/n, q.win_tokens_report, q.miss_window,
                100.0*q.n_miss_window/n, 100.0*q.n_miss_far/n, n);
        }
        if (ast.unready > 0) {
            LLAMA_LOG_ERROR("llama_moe_cache: async CPU pass: %zu results were requested with no job planned (wrong output)\n", ast.unready);
        }
        if (hprof && hp.n_a > 0 && hp.n_b > 0) {
            const double na = hp.n_a, nb = hp.n_b;
            LLAMA_LOG_INFO("llama_moe_cache: host profile (us per layer-step, %zu A / %zu B, %zu with uploads): A sync %.1f plan %.1f post %.1f upload %.1f tail %.1f | A->B %.1f | B wait %.1f upload %.1f | B->next A %.1f | token gap %.1f us x %zu\n",
                hp.n_a, hp.n_b, hp.n_fill_layers, hp.a_sync/1e3/na, hp.a_plan/1e3/na, hp.a_post/1e3/na, hp.a_up/1e3/na, hp.a_tail/1e3/na,
                hp.ab/1e3/nb, hp.b_wait/1e3/nb, hp.b_up/1e3/nb, hp.n_ba ? hp.ba/1e3/hp.n_ba : 0.0, hp.n_tok ? hp.tok/1e3/hp.n_tok : 0.0, hp.n_tok);
            if (hp.n_p > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: host profile, posting a job (us): misses %.2f, quantize x %.2f, rest %.2f\n",
                    hp.p_loop/1e3/hp.n_p, hp.p_quant/1e3/hp.n_p, hp.p_rest/1e3/hp.n_p);
            }
        }
        if (auton && ast.steps > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: autonomous decode: %zu steps, %zu jobs, %.2f misses/job, %zu host-side fallbacks, %zu kernel-handshake fallbacks, %zu admission uploads taking %.1f us each on the graph thread\n",
                ast.steps, au_jobs.load(), au_jobs.load() ? (double) au_misses.load()/au_jobs.load() : 0.0, au_fallback.load(), au_kfallback.load(),
                au_fill_n, au_fill_n ? au_fill_ns/1e3/au_fill_n : 0.0);
            if (pool && pool->d_n.load() > 0) {
                const double n = (double) pool->d_n.load();
                LLAMA_LOG_INFO("llama_moe_cache: autonomous decode, per job with misses: inputs seen -> set up %.1f us, -> result %.1f us\n",
                    pool->d_setup_ns.load()/1e3/n, pool->d_job_ns.load()/1e3/n);
            }
        }
        if (ast.steps > 0 && (!auton || ast.jobs > 0)) {
            LLAMA_LOG_INFO("llama_moe_cache: async CPU pass: %zu steps, %zu jobs, %.2f misses/job, job %.1f us avg, result waited %zu times for %.1f us avg (%.1f us/step)\n",
                ast.steps, ast.jobs, ast.jobs ? (double) ast.misses/ast.jobs : 0.0,
                ast.jobs ? ast.job_ns/1e3/ast.jobs : 0.0, ast.waited, ast.waited ? ast.wait_ns/1e3/ast.waited : 0.0,
                ast.wait_ns/1e3/ast.steps);
            if (ast.timed > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: async CPU pass phases (avg us): post->first start %.1f, post->last start %.1f, phase 1 %.1f, phase 2 %.1f\n",
                    ast.start_ns/1e3/ast.timed, ast.last_start_ns/1e3/ast.timed, ast.p1_ns/1e3/ast.timed, ast.p2_ns/1e3/ast.timed);
            }
        }
        if (stats_copy.hits > 0 || stats_copy.stale > 0 || stats_copy.filled > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB, %zu stale dummy slots read from host instead, %zu free slots filled\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0, stats_copy.stale, stats_copy.filled);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size) :
    pimpl(new impl(model, no_alloc, backends, bufts, size)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl->get_slot_map(il, n_tokens, n_expert_used);
}

ggml_tensor * llama_moe_cache::get_miss_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl->get_miss_map(il, n_tokens, n_expert_used);
}

bool llama_moe_cache::cpu_miss() const {
    return pimpl->cpu_miss;
}

bool llama_moe_cache::cpu_async() const {
    return pimpl->cpu_async && pimpl->pool != nullptr;
}

ggml_tensor * llama_moe_cache::get_cpu_out(int32_t il, int64_t n_tokens) const {
    return pimpl->get_cpu_out(il, n_tokens);
}

void llama_moe_cache::arm_cpu_async(int32_t il, ggml_tensor * x, ggml_tensor * weights,
                                    const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * down) const {
    // const so a graph build can call it; it only records which tensors this layer's job reads
    pimpl->arm_cpu_async(il, x, weights, up, gate, down);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

void llama_moe_cache::prefill_fill(ggml_backend_t backend, const ggml_tensor * w, const std::vector<int32_t> & count) {
    pimpl->prefill_fill(backend, w, count);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
