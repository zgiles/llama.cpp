#include "llama-moe-cache.h"

#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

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
    bool                  do_validate   = false;  // GGML_MOE_CACHE_VALIDATE

    std::vector<uint32_t> seen; // [n_expert]
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;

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
        win_tokens_report = win_tokens;
        seen.assign(n_expert, 0);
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
                // admit a few, so a cold cache still converges on the hot set
                if (budget > 0) {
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
    };

    // CPU-miss mode is opt-in while it is being measured: GGML_MOE_CACHE_CPU_MISS=1, with an
    // optional admission budget in GGML_MOE_CACHE_FILL_BUDGET (experts admitted per layer per step).
    bool cpu_miss    = false;
    bool lru_insert  = false;
    bool do_validate = false;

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

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()) {
        if (const char * env = getenv("GGML_MOE_CACHE_CPU_MISS")) {
            cpu_miss = atoi(env) != 0;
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
                    cpu_miss = false;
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
        log_stats();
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
        const int32_t * slots = g.slru.slot_map[b.il];
        if (slots == nullptr || slots[e] < 0) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] == slots[e] + n) {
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
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il = it->second;
        const layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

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

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        size_t n_hit = 0;
        // llama-server never tears the model down, so a destructor-only report is unreadable in
        // the configuration that matters. Dump every N plans when asked.
        if (stats_every > 0 && ++n_planned % stats_every == 0) {
            log_stats();
        }

        if (!g.slru.plan(il, ids.data(), ids.size(), fills, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }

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

        // CPU-miss mode: the same callback uploads the miss map, so planning and both maps stay in
        // one place and in one order. plan() has just filled the staging vector.
        if (cpu_miss && l.miss_map != nullptr) {
            ggml_backend_tensor_set_async(backend, l.miss_map, l.miss_stage.data(),
                                          0, ggml_nbytes(l.miss_map));
        }

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));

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
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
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

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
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
