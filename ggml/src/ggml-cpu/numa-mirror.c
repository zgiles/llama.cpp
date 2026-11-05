#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <stdint.h>   // uintptr_t, for page-aligning the migration range
#include <limits.h>   // INT_MIN, the "kernel did not write this status" sentinel

#if defined(__gnu_linux__)
#include <unistd.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>

#define GGML_NUMA_MIRROR_MAX_NODES 8
#define GGML_NUMA_MIRROR_MAX_BUFS  1024
#define GGML_NUMA_MIRROR_MAX_CPUS  1024

// mbind(2) — we call it directly rather than linking libnuma, which ggml does not otherwise need.
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#ifndef MPOL_MF_MOVE
#define MPOL_MF_MOVE 2
#endif
// move_pages(2) reports a PER-PAGE status array, which mbind(MPOL_MF_MOVE) does not. That is the
// whole reason the earlier in-place migration attempt failed invisibly: mbind returned 0 while the
// pages stayed put, and there was no way to see it.
#ifndef MPOL_MF_MOVE_ALL
#define MPOL_MF_MOVE_ALL 4
#endif

struct ggml_numa_mirror_buf {
    void * base;
    size_t size;
    void * copy[GGML_NUMA_MIRROR_MAX_NODES];
    // 1 = we mmap-ed this copy and must munmap it. 0 = it IS `base`, borrowed from ggml after an
    // in-place migration, and must NOT be unmapped here.
    char   owned[GGML_NUMA_MIRROR_MAX_NODES];
};

static struct {
    int    initialized;   // 0 = not yet probed
    int    enabled;
    int    n_nodes;
    int    n_bufs;
    struct ggml_numa_mirror_buf bufs[GGML_NUMA_MIRROR_MAX_BUFS];
    // cpu -> node, built once at init. sched_getcpu() is vDSO-backed; SYS_getcpu via syscall() is
    // not, and this is on the per-op path for every thread.
    signed char cpu_node[GGML_NUMA_MIRROR_MAX_CPUS];
} g_mirror = {0};

// parse a Linux cpulist ("0,2,4-8") into the cpu -> node table
static void ggml_numa_mirror_parse_cpulist(const char * s, int node) {
    while (*s) {
        char * end;
        long a = strtol(s, &end, 10);
        if (end == s) { break; }
        long b = a;
        s = end;
        if (*s == '-') {
            s++;
            b = strtol(s, &end, 10);
            if (end == s) { break; }
            s = end;
        }
        for (long c = a; c <= b && c < GGML_NUMA_MIRROR_MAX_CPUS; c++) {
            g_mirror.cpu_node[c] = (signed char) node;
        }
        if (*s == ',') { s++; }
    }
}

static int ggml_numa_mirror_count_nodes(void) {
    int n = 0;
    for (;; ++n) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/node/node%d", n);
        if (access(path, F_OK) != 0) {
            break;
        }
        if (n + 1 >= GGML_NUMA_MIRROR_MAX_NODES) {
            return GGML_NUMA_MIRROR_MAX_NODES;
        }
    }
    return n;
}

static void ggml_numa_mirror_init(void) {
    if (g_mirror.initialized) {
        return;
    }
    g_mirror.initialized = 1;

    const char * env = getenv("GGML_NUMA_MIRROR");
    if (!env || atoi(env) == 0) {
        return;
    }
    g_mirror.n_nodes = ggml_numa_mirror_count_nodes();
    if (g_mirror.n_nodes < 2) {
        GGML_LOG_INFO("%s: only %d NUMA node(s), mirroring disabled\n", __func__, g_mirror.n_nodes);
        return;
    }
    memset(g_mirror.cpu_node, -1, sizeof(g_mirror.cpu_node));
    for (int n = 0; n < g_mirror.n_nodes; n++) {
        char path[128], buf[4096];
        snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", n);
        FILE * f = fopen(path, "r");
        if (!f) { continue; }
        if (fgets(buf, sizeof(buf), f)) {
            ggml_numa_mirror_parse_cpulist(buf, n);
        }
        fclose(f);
    }
    g_mirror.enabled = 1;
    GGML_LOG_INFO("%s: NUMA weight mirroring enabled across %d nodes\n", __func__, g_mirror.n_nodes);
}

bool ggml_numa_mirror_enabled(void) {
    ggml_numa_mirror_init();
    return g_mirror.enabled != 0;
}

// which NUMA node is the calling thread running on right now
static inline int ggml_numa_mirror_this_node(void) {
    const int cpu = sched_getcpu();
    if (cpu < 0 || cpu >= GGML_NUMA_MIRROR_MAX_CPUS) {
        return -1;
    }
    return g_mirror.cpu_node[cpu];
}

// Migrate an ALREADY-POPULATED mapping onto `node`, so it can serve as that node's mirror copy
// instead of allocating and memcpy-ing a whole extra copy. Saves one full copy of every mirrored
// tensor: N copies -> N-1. On 2 nodes that is the difference between 3x and 2x the expert bytes,
// which is what decides whether a ~450 GiB expert set can be mirrored at all.
//
// Uses move_pages(2), NOT mbind(MPOL_MF_MOVE). An earlier attempt used mbind and failed silently:
// it returned success while the split stayed lopsided, and there was no per-page feedback to say
// why. move_pages fills a status[] array per page, so a refusal is visible and attributable.
//
// Returns true only if migration is VERIFIED by re-querying placement afterwards. Any shortfall
// returns false and the caller falls back to allocating a fresh node-local copy, which is the
// known-good path. So this is a pure optimisation attempt: it cannot make placement worse.
static bool ggml_numa_mirror_migrate_to(int node, void * base, size_t size) {
    if (getenv("GGML_NUMA_MIRROR_NO_MIGRATE")) {
        return false;   // escape hatch for A/B-ing against the old N-copy behaviour
    }
    const long psz = sysconf(_SC_PAGESIZE);
    if (psz <= 0) { return false; }
    const size_t page_size = (size_t) psz;
    // Only whole pages can move. The caller registers per-tensor sub-ranges of one larger backend
    // buffer (llama-model.cpp passes t->data/ggml_nbytes(t)), so a single page can hold the tail of
    // one tensor and the head of the next. Migrating only the aligned interior is therefore the
    // point, not a shortcut: it keeps two adjacent tensors from dragging a shared page back and
    // forth between nodes. The skipped edges are at most two pages per tensor.
    uintptr_t lo = ((uintptr_t) base + page_size - 1) & ~(uintptr_t)(page_size - 1);
    uintptr_t hi = ((uintptr_t) base + size) & ~(uintptr_t)(page_size - 1);
    if (hi <= lo) { return false; }
    const size_t n_pages = (size_t)(hi - lo) / page_size;

    // Set the VMA policy first so any page that is not yet populated faults in on the right node.
    unsigned long nodemask[GGML_NUMA_MIRROR_MAX_NODES / (8 * sizeof(unsigned long)) + 1] = {0};
    nodemask[node / (8 * sizeof(unsigned long))] |= 1UL << (node % (8 * sizeof(unsigned long)));
    (void) syscall(SYS_mbind, (void *) lo, (size_t)(hi - lo), MPOL_BIND, nodemask,
                   (unsigned long) GGML_NUMA_MIRROR_MAX_NODES + 1, 0);

    // Batch so the page/status arrays stay small regardless of tensor size.
    enum { BATCH = 1u << 15 };   // 32Ki pages = 128 MiB per call at 4 KiB pages
    void ** pages  = (void **) malloc(BATCH * sizeof(void *));
    int *    nodes = (int *)   malloc(BATCH * sizeof(int));
    int *    status= (int *)   malloc(BATCH * sizeof(int));
    if (!pages || !nodes || !status) { free(pages); free(nodes); free(status); return false; }

    size_t moved = 0, failed = 0, n_unmoved_reported = 0, n_unwritten = 0;
    int    first_errno = 0;
    int    status_kind[8]  = {0};
    int    status_count[8] = {0};
    int    n_status_kinds  = 0;
    for (size_t off = 0; off < n_pages; off += BATCH) {
        const size_t n = (n_pages - off < BATCH) ? (n_pages - off) : BATCH;
        for (size_t i = 0; i < n; i++) {
            pages[i]  = (void *) (lo + (off + i) * page_size);
            nodes[i]  = node;
            // Sentinel must collide with NEITHER a valid node id NOR a negative errno:
            // 0 would read as "landed on node 0" (false success) and -1 would read as -EPERM
            // (false reason). INT_MIN can only mean "the kernel never wrote this entry".
            status[i] = INT_MIN;
        }
        // MPOL_MF_MOVE only migrates pages this process maps exclusively, which is what an
        // anonymous --load-mode none buffer is. MOVE_ALL would also take shared pages but needs
        // CAP_SYS_NICE, so do not ask for privilege we may not have.
        // move_pages returns 0 on success, -1 on error, but MAY also return a positive count of
        // pages it could not move. Treat anything non-zero as worth recording.
        const long mp = syscall(SYS_move_pages, 0, (unsigned long) n, pages, nodes, status, MPOL_MF_MOVE);
        if (mp < 0) {
            if (!first_errno) { first_errno = errno; }
        } else if (mp > 0) {
            n_unmoved_reported += (size_t) mp;
        }
        for (size_t i = 0; i < n; i++) {
            if (status[i] == node) {
                moved++;
            } else {
                failed++;
                // Record the distinct reasons so the log says WHY, not just how many. status is
                // a negative errno per page; ENOMEM here means the target node is full, which is
                // a very different problem from EBUSY or EINVAL.
                const int st = status[i];
                if (st == INT_MIN) { n_unwritten++; }
                bool seen = false;
                for (int k = 0; k < n_status_kinds; k++) {
                    if (status_kind[k] == st) { status_count[k]++; seen = true; break; }
                }
                if (!seen && n_status_kinds < (int) (sizeof(status_kind)/sizeof(status_kind[0]))) {
                    status_kind[n_status_kinds] = st;
                    status_count[n_status_kinds] = 1;
                    n_status_kinds++;
                }
                if (!first_errno && st < 0 && st != INT_MIN) { first_errno = -st; }
            }
        }
    }

    // VERIFY by querying actual placement (nodes = NULL means "report, do not move"). This is the
    // step the mbind attempt lacked, and the reason its failure went unnoticed.
    size_t on_target = 0;
    for (size_t off = 0; off < n_pages; off += BATCH) {
        const size_t n = (n_pages - off < BATCH) ? (n_pages - off) : BATCH;
        for (size_t i = 0; i < n; i++) {
            pages[i]  = (void *) (lo + (off + i) * page_size);
            status[i] = -1;
        }
        if (syscall(SYS_move_pages, 0, (unsigned long) n, pages, NULL, status, 0) == 0) {
            for (size_t i = 0; i < n; i++) { if (status[i] == node) { on_target++; } }
        }
    }
    free(pages); free(nodes); free(status);

    // Require near-total success: a partially-migrated copy means half this node's reads still
    // cross the interconnect, which is the very thing mirroring exists to avoid.
    const double frac = n_pages ? (double) on_target / (double) n_pages : 0.0;
    if (frac < 0.98) {
        char reasons[192] = {0};
        size_t rl = 0;
        for (int k = 0; k < n_status_kinds && rl + 24 < sizeof(reasons); k++) {
            rl += (size_t) snprintf(reasons + rl, sizeof(reasons) - rl, "%s%d x status=%d",
                                    k ? ", " : "", status_count[k],
                                    status_kind[k] == INT_MIN ? 0 : status_kind[k]);
        }
        GGML_LOG_WARN("%s: in-place migration to node %d placed only %.1f%% of %zu pages "
                      "(moved=%zu failed=%zu unmoved_reported=%zu no_status=%zu errno=%d; %s); "
                      "falling back to a fresh copy\n",
                      __func__, node, 100.0 * frac, n_pages, moved, failed,
                      n_unmoved_reported, n_unwritten, first_errno,
                      reasons[0] ? reasons : "no per-page status");
        // The overwhelmingly common cause, and it is silent otherwise: llama.cpp puts weights in
        // the CUDA host buffer type (cudaMallocHost, page-locked) whenever a CUDA device exists,
        // and page-locked memory cannot be migrated. The tell is placement stuck at exactly
        // 50.0% under `numactl --interleave=all` with ~nothing moved. Say so once, with the fix.
        static bool hinted = false;
        if (!hinted && moved * 20 < n_pages) {
            hinted = true;
            GGML_LOG_WARN("%s: nearly every page was unmovable, which is what page-locked "
                          "(cudaMallocHost) weights look like. Mirroring will cost %d copies "
                          "instead of %d. Run with GGML_CUDA_NO_PINNED=1 to keep weights out of "
                          "the pinned host buffer and enable in-place migration.\n",
                          __func__, g_mirror.n_nodes + 1, g_mirror.n_nodes);
        }
        return false;
    }
    return true;
}

// allocate `size` bytes bound to `node`, and copy `src` into it
static void * ggml_numa_mirror_alloc_on(int node, const void * src, size_t size) {
    void * p = mmap(NULL, size, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        return NULL;
    }
    // ask for huge pages: distros commonly ship THP as "madvise", where it is never applied unless
    // requested. Advisory — if unavailable the kernel just keeps 4 KiB pages.
    (void) madvise(p, size, MADV_HUGEPAGE);

    // bind BEFORE touching, so the pages fault in on the node we want. mbind on an untouched
    // anonymous mapping sets the policy; the copy below then populates it locally.
    unsigned long nodemask[GGML_NUMA_MIRROR_MAX_NODES / (8 * sizeof(unsigned long)) + 1] = {0};
    nodemask[node / (8 * sizeof(unsigned long))] |= 1UL << (node % (8 * sizeof(unsigned long)));
    if (syscall(SYS_mbind, p, size, MPOL_BIND, nodemask,
                (unsigned long) GGML_NUMA_MIRROR_MAX_NODES + 1, MPOL_MF_MOVE) != 0) {
        // not fatal: without a binding this copy is just placed by first touch, which is still
        // correct, only not necessarily local. Report it so a silent perf loss is visible.
        GGML_LOG_WARN("%s: mbind to node %d failed, copy may not be node-local\n", __func__, node);
    }

    memcpy(p, src, size);
    return p;
}

bool ggml_numa_mirror_register(void * base, size_t size) {
    ggml_numa_mirror_init();
    if (!g_mirror.enabled || base == NULL || size == 0) {
        return false;
    }
    for (int i = 0; i < g_mirror.n_bufs; i++) {
        if (g_mirror.bufs[i].base == base) {
            return true; // already mirrored
        }
    }
    if (g_mirror.n_bufs >= GGML_NUMA_MIRROR_MAX_BUFS) {
        GGML_LOG_WARN("%s: too many mirrored buffers, skipping\n", __func__);
        return false;
    }

    struct ggml_numa_mirror_buf * b = &g_mirror.bufs[g_mirror.n_bufs];
    memset(b, 0, sizeof(*b));
    b->base = base;
    b->size = size;

    // Node `reuse_node` does not get a fresh copy: the ORIGINAL allocation is migrated onto it and
    // used directly. So we allocate n_nodes-1 copies instead of n_nodes, i.e. on 2 nodes the
    // resident cost is 2x the mirrored bytes instead of 3x, with one less full memcpy per tensor.
    // For a ~450 GiB expert set that is the difference between mirroring being possible and not.
    //
    // History, because this bit has bitten us once: the first attempt migrated with
    // mbind(MPOL_MF_MOVE), which returned success while the pages stayed put — the split came out
    // N0=37/N1=83 instead of a balanced ~60/60 — and ggml's log output is swallowed by llama.cpp's
    // log callback, so the errno was never visible. ggml_numa_mirror_migrate_to() therefore uses
    // move_pages(2), which reports per-page status, and re-queries placement afterwards rather
    // than trusting a return code. Any shortfall returns false and we fall through to allocating a
    // fresh node-local copy, which is the measured-balanced path we had before. Worst case this
    // costs the migration attempt and behaves exactly as the old code did.
    const int reuse_node = 0;
    for (int n = 0; n < g_mirror.n_nodes; n++) {
        if (n == reuse_node && ggml_numa_mirror_migrate_to(n, base, size)) {
            b->copy[n]  = base;
            b->owned[n] = 0;
            continue;
        }
        b->copy[n]  = ggml_numa_mirror_alloc_on(n, base, size);
        b->owned[n] = 1;
        if (!b->copy[n]) {
            GGML_LOG_WARN("%s: failed to allocate %.1f GiB mirror on node %d; "
                          "falling back to the shared copy\n",
                          __func__, size / (double) (1u << 30), n);
            for (int k = 0; k < n; k++) {
                if (b->owned[k]) { munmap(b->copy[k], size); }
            }
            return false;
        }
    }
    g_mirror.n_bufs++;
    GGML_LOG_INFO("%s: mirrored %.2f GiB across %d nodes \n",
                  __func__, size / (double) (1u << 30), g_mirror.n_nodes);
    return true;
}

const void * ggml_numa_mirror_local(const void * p) {
    if (!g_mirror.enabled || p == NULL) {
        return p;
    }
    const int node = ggml_numa_mirror_this_node();
    if (node < 0 || node >= g_mirror.n_nodes) {
        return p;
    }
    for (int i = 0; i < g_mirror.n_bufs; i++) {
        const struct ggml_numa_mirror_buf * b = &g_mirror.bufs[i];
        const size_t off = (const char *) p - (const char *) b->base;
        if (off < b->size && b->copy[node]) {
            return (const char *) b->copy[node] + off;
        }
    }
    return p;
}

void ggml_numa_mirror_free_all(void) {
    for (int i = 0; i < g_mirror.n_bufs; i++) {
        for (int n = 0; n < g_mirror.n_nodes; n++) {
            if (g_mirror.bufs[i].copy[n] && g_mirror.bufs[i].owned[n]) {
                munmap(g_mirror.bufs[i].copy[n], g_mirror.bufs[i].size);
            }
        }
    }
    g_mirror.n_bufs = 0;
}

#else // not linux

bool ggml_numa_mirror_enabled(void) { return false; }
bool ggml_numa_mirror_register(void * base, size_t size) { GGML_UNUSED(base); GGML_UNUSED(size); return false; }
const void * ggml_numa_mirror_local(const void * p) { return p; }
void ggml_numa_mirror_free_all(void) {}

#endif
