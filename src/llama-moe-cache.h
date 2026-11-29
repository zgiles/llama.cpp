#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size);
    ~llama_moe_cache();

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const;

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;

    // CPU-miss mode: the miss map of layer il. It holds the true expert id of every expert that is
    // NOT resident this step and -1 everywhere else, so one CPU mul_mat_id over the host weights
    // computes exactly the misses and zeroes every other row (see ggml-cpu.c, i02 == -1). Paired
    // with the slot map, which points every miss at a zero-filled null slot so the device pass
    // contributes 0 there: summing the two is then exact, not an approximation.
    // nullptr when CPU-miss mode is off, or the layer is not cached.
    ggml_tensor * get_miss_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;

    // true when a cache miss is computed on the CPU from host memory instead of uploaded over PCIe
    bool cpu_miss() const;

    // Async CPU-miss mode (GGML_MOE_CACHE_CPU_ASYNC=1, implies CPU-miss mode), single-token steps only.
    // Instead of a CPU mul_mat_id per expert matmul (2-3 GPU<->CPU round trips per layer), the slot
    // map's copy callback reads back the FFN input and the router weights together with the ids it
    // already syncs on, and hands the WHOLE missed-expert FFN (gate, up, swiglu, down, router weight,
    // sum) to a pool of spinning threads. It then returns at once, so the GPU computes the resident
    // experts while the CPU computes the misses. The result comes back through a second host weight
    // per layer, [n_embd, 1], whose copy callback waits for the job and uploads it; the graph adds it
    // to moe_out. A miss still reads its zero-filled dummy slot on the device, so the sum is exact.
    bool cpu_async() const;

    // the host [n_embd, 1] F32 result of the async CPU pass for layer il, nullptr if unavailable
    ggml_tensor * get_cpu_out(int32_t il, int64_t n_tokens) const;

    // graph build: register the device tensors the async CPU pass reads for layer il -- x is the
    // F32 FFN input [n_embd, 1], weights the final router weights [1, n_expert_used, 1]. up, gate
    // and down are the HOST expert tensors.
    void arm_cpu_async(int32_t il, ggml_tensor * x, ggml_tensor * weights,
                       const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * down) const;

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches, before copy_experts: place the most selected experts of w's layer (count:
    // tokens per expert id) that are not cached in never-used slots, uploading them; no-op once the
    // cache is full
    void prefill_fill(ggml_backend_t backend, const ggml_tensor * w, const std::vector<int32_t> & count);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
