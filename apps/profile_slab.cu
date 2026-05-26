/**
 * profile_slab.cu
 *
 * Profiles a GPU slab allocator whose flat buffers store per-sphere data as
 * three separate SoA arrays:
 *
 *   d_positions  – float3  (12 B/sphere)
 *   d_normals    – float3  (12 B/sphere)
 *   d_sphere_ids – int32   ( 4 B/sphere)
 *                          ──────────────
 *                    total  28 B/sphere
 *
 * Each SphereSlot is a contiguous slice [offset, offset+capacity) in each
 * array and describes a subset of spheres, analogous to a foam slot in the
 * DynamicFoam GpuSlabAllocator.
 *
 * Operations timed:
 *
 *   copySlotData(src, dst)
 *     Three sequential D→D cudaMemcpy calls (Σ = N × 28 B).
 *     Models GpuSlabAllocator::copyFoamData (full-copy path).
 *
 *   compact_sequential()   [BASELINE]
 *     Sequential loop: one cudaMemcpy per live slot per buffer.
 *     N_live_slots × 3 individual API calls.
 *
 *   compact_batch()        [OPTION 3]
 *     One cudaMemcpyBatch call with N_live_slots × 3 entries.
 *     All offsets are pre-computed (prefix scan on host); the driver
 *     can pipeline and merge adjacent transfers internally.
 *     Requires CUDA >= 12.6.
 *
 *   compact_kernel()       [OPTION 2]
 *     Single __global__ kernel launch over all live-sphere elements.
 *     Per-slot src/dst/capacity tables are uploaded once; each thread
 *     binary-searches a prefix-sum table to find its slot, then copies
 *     all three arrays in one pass.  No per-slot API overhead whatsoever.
 *
 * Compact scenario (all three variants):
 *   Slab pre-filled with 2 × NUM_LIVE slots, alternating live/tombstoned
 *   (~50 % waste).  Total live spheres ~1 M for comparable bandwidth figures.
 *
 * Usage:  profile_slab
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// ---------------------------------------------------------------------------
// CUDA error checking
// ---------------------------------------------------------------------------

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            throw std::runtime_error(                                           \
                std::string("CUDA error ") + cudaGetErrorString(_e) +          \
                " at " __FILE__ ":" + std::to_string(__LINE__));                \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// RAII CUDA event
// ---------------------------------------------------------------------------

struct CudaEvent {
    cudaEvent_t e{};
    CudaEvent()  { CUDA_CHECK(cudaEventCreate(&e)); }
    ~CudaEvent() { cudaEventDestroy(e); }
    void record(cudaStream_t s = nullptr) { CUDA_CHECK(cudaEventRecord(e, s)); }
};

static float elapsed_ms(const CudaEvent& start, const CudaEvent& stop)
{
    float ms = 0.f;
    CUDA_CHECK(cudaEventSynchronize(stop.e));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start.e, stop.e));
    return ms;
}

// ---------------------------------------------------------------------------
// SphereSlot — contiguous slice in each flat slab buffer.
// ---------------------------------------------------------------------------

struct SphereSlot {
    int  offset   = 0;
    int  capacity = 0;
    int  count    = 0;
    bool dead     = false;
};

// =============================================================================
// compact_kernel (Option 2) — single-launch GPU compaction
//
// Each thread owns one global element index in the flattened live-sphere space.
// A device-side prefix-sum array maps that index to (slot s, local index j).
// The thread then copies element j from src_offsets[s] to dst_offsets[s]
// across all three SoA arrays in a single pass.
// =============================================================================

struct SlotMove {
    int src;  ///< Source offset in element space.
    int dst;  ///< Destination offset in element space.
    int cap;  ///< Number of elements in this slot.
};

__global__ void k_compact_spheres(
    float3* __restrict__ d_pos,
    float3* __restrict__ d_nrm,
    int*    __restrict__ d_ids,
    const SlotMove* __restrict__ moves,
    const int*      __restrict__ prefix,   ///< Exclusive prefix sum of .cap
    int num_slots,
    int total_elems)
{
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_elems) return;

    // Binary search: find which slot owns global element gid.
    int lo = 0, hi = num_slots - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (prefix[mid + 1] <= gid) lo = mid + 1;
        else                         hi = mid;
    }
    const int s = lo;
    const int j = gid - prefix[s];

    // Only copy if the slot actually moved (src != dst).
    if (moves[s].src != moves[s].dst) {
        d_pos[moves[s].dst + j] = d_pos[moves[s].src + j];
        d_nrm[moves[s].dst + j] = d_nrm[moves[s].src + j];
        d_ids[moves[s].dst + j] = d_ids[moves[s].src + j];
    }
}

// ---------------------------------------------------------------------------
// SphereSlabAllocator
// ---------------------------------------------------------------------------

class SphereSlabAllocator {
public:
    // ---- device buffers ----
    float3* d_positions  = nullptr;   ///< float3 per sphere; 12 B each.
    float3* d_normals    = nullptr;   ///< float3 per sphere; 12 B each.
    int*    d_sphere_ids = nullptr;   ///< int32  per sphere;  4 B each.

    // ---- host slot registry ----
    std::unordered_map<int, SphereSlot> slots;

    SphereSlabAllocator()  = default;
    ~SphereSlabAllocator() { free_all(); }

    // Non-copyable.
    SphereSlabAllocator(const SphereSlabAllocator&)             = delete;
    SphereSlabAllocator& operator=(const SphereSlabAllocator&) = delete;

    // -------------------------------------------------------------------------
    // init — allocate the flat GPU buffers.
    //   total_spheres : initial capacity estimate; grows with 2× strategy.
    // -------------------------------------------------------------------------
    void init(int total_spheres)
    {
        const size_t nc = std::max<size_t>(total_spheres, 64);
        CUDA_CHECK(cudaMalloc(&d_positions,  nc * sizeof(float3)));
        CUDA_CHECK(cudaMalloc(&d_normals,    nc * sizeof(float3)));
        CUDA_CHECK(cudaMalloc(&d_sphere_ids, nc * sizeof(int)));
        cap_       = nc;
        watermark_ = 0;
    }

    // -------------------------------------------------------------------------
    // allocate — reserve a 2×-overcommit slice for slot_id.
    // Returns a stable const reference to the new SphereSlot.
    // -------------------------------------------------------------------------
    const SphereSlot& allocate(int slot_id, int n_spheres)
    {
        const int need = n_spheres * 2;  // 2× overcommit

        if (watermark_ + need > static_cast<int>(cap_))
            grow(watermark_ + need);

        SphereSlot s;
        s.offset   = watermark_;
        s.capacity = need;
        s.count    = n_spheres;
        s.dead     = false;

        watermark_ += need;
        slots[slot_id] = s;
        return slots.at(slot_id);
    }

    // -------------------------------------------------------------------------
    // copySlotData — D→D full copy of src slot into a new dst slot.
    //
    // Allocates a new slot sized to the src's live count, then copies all
    // three arrays verbatim.  Analogous to GpuSlabAllocator::copyFoamData
    // (full-copy path, no particle-ID filtering).
    // -------------------------------------------------------------------------
    void copySlotData(int src_id, int dst_id)
    {
        const SphereSlot src = slots.at(src_id);   // snapshot before allocate
        const int n = src.count;

        // allocate() may realloc the buffers; capture offsets first.
        const SphereSlot& dst = allocate(dst_id, n);
        const int dst_off = dst.offset;
        const int src_off = src.offset;

        if (n > 0) {
            CUDA_CHECK(cudaMemcpy(d_positions  + dst_off,
                                  d_positions  + src_off, n * sizeof(float3), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_normals    + dst_off,
                                  d_normals    + src_off, n * sizeof(float3), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_sphere_ids + dst_off,
                                  d_sphere_ids + src_off, n * sizeof(int),    cudaMemcpyDeviceToDevice));
        }

        slots.at(dst_id).count = n;
    }

    // -------------------------------------------------------------------------
    // kill — tombstone a slot (leaves data in place; reclaimed by compact).
    // -------------------------------------------------------------------------
    void kill(int slot_id) { slots.at(slot_id).dead = true; }

    // -------------------------------------------------------------------------
    // compact_sequential — BASELINE: N_live × 3 sequential cudaMemcpy calls.
    // -------------------------------------------------------------------------
    void compact_sequential()
    {
        auto ordered = live_ordered();
        int w = 0;
        for (auto& [_, id] : ordered) {
            SphereSlot& s = slots[id];
            if (s.offset != w) {
                CUDA_CHECK(cudaMemcpy(d_positions  + w, d_positions  + s.offset,
                    s.capacity * sizeof(float3), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(d_normals    + w, d_normals    + s.offset,
                    s.capacity * sizeof(float3), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(d_sphere_ids + w, d_sphere_ids + s.offset,
                    s.capacity * sizeof(int),    cudaMemcpyDeviceToDevice));
            }
            s.offset = w;
            w += s.capacity;
        }
        watermark_ = w;
    }

    // -------------------------------------------------------------------------
    // compact_batch — OPTION 3: one cudaMemcpyBatch call (CUDA >= 12.6).
    //
    // All destination offsets are computed via a host-side prefix scan before
    // any GPU work begins, so the API call receives a fully independent array
    // of (dst, src, size) tuples and can schedule them in any order.
    // -------------------------------------------------------------------------
    void compact_batch()
    {
        auto ordered = live_ordered();
        const int n  = static_cast<int>(ordered.size());
        if (n == 0) return;

        // Pre-compute new (dst) offsets — pure host arithmetic, O(n).
        std::vector<int> new_offsets(n);
        {
            int w = 0;
            for (int i = 0; i < n; ++i) {
                new_offsets[i] = w;
                w += slots[ordered[i].second].capacity;
            }
            watermark_ = w;
        }

        // Build flat arrays for cudaMemcpyBatchAsync: 3 copies per slot.
        // Layout: [pos_0, nrm_0, ids_0,  pos_1, nrm_1, ids_1, ...]
        const int total_ops = n * 3;
        std::vector<void*>        dsts(total_ops);
        std::vector<const void*>  srcs(total_ops);
        std::vector<size_t>       sizes(total_ops);
        std::vector<size_t>       attr_idxs(total_ops, 0);  // all ops use attrs[0]

        for (int i = 0; i < n; ++i) {
            SphereSlot& s   = slots[ordered[i].second];
            const int src_w = s.offset;
            const int dst_w = new_offsets[i];
            const int cap   = s.capacity;
            // positions
            dsts [i*3+0] = d_positions  + dst_w;
            srcs [i*3+0] = d_positions  + src_w;
            sizes[i*3+0] = cap * sizeof(float3);
            // normals
            dsts [i*3+1] = d_normals    + dst_w;
            srcs [i*3+1] = d_normals    + src_w;
            sizes[i*3+1] = cap * sizeof(float3);
            // ids
            dsts [i*3+2] = d_sphere_ids + dst_w;
            srcs [i*3+2] = d_sphere_ids + src_w;
            sizes[i*3+2] = cap * sizeof(int);
            s.offset = dst_w;
        }

        // One attribute set: D->D, stream-ordered source access, no extra flags.
        // NOTE: cudaMemcpyBatchAsync requires a non-null stream.
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        attr.flags          = cudaMemcpyFlagDefault;
        // srcLocHint / dstLocHint zero-initialised — ignored for non-managed memory.

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMemcpyBatchAsync(
            dsts.data(),
            srcs.data(),
            sizes.data(),
            static_cast<size_t>(total_ops),
            &attr,
            attr_idxs.data(),
            1u,         // numAttrs
            stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    // -------------------------------------------------------------------------
    // compact_kernel — OPTION 2: single __global__ kernel over all elements.
    //
    // 1. Host prefix-scan computes new offsets and builds a SlotMove table.
    // 2. Table + prefix array are uploaded to device (two small H->D transfers).
    // 3. One kernel launch; threads copy all three arrays in one pass.
    // -------------------------------------------------------------------------
    void compact_kernel()
    {
        auto ordered = live_ordered();
        const int n  = static_cast<int>(ordered.size());
        if (n == 0) return;

        // Build moves and prefix on host.
        std::vector<SlotMove> moves(n);
        std::vector<int>      prefix(n + 1, 0);

        int w = 0;
        for (int i = 0; i < n; ++i) {
            SphereSlot& s  = slots[ordered[i].second];
            moves[i].src   = s.offset;
            moves[i].dst   = w;
            moves[i].cap   = s.capacity;
            prefix[i]      = w;
            s.offset       = w;
            w += s.capacity;
        }
        prefix[n]  = w;
        watermark_ = w;

        const int total_elems = w;
        if (total_elems == 0) return;

        // Upload tables.
        SlotMove* d_moves  = nullptr;
        int*      d_prefix = nullptr;
        CUDA_CHECK(cudaMalloc(&d_moves,  n       * sizeof(SlotMove)));
        CUDA_CHECK(cudaMalloc(&d_prefix, (n + 1) * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_moves,  moves.data(),  n       * sizeof(SlotMove), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_prefix, prefix.data(), (n + 1) * sizeof(int),      cudaMemcpyHostToDevice));

        // Launch: one thread per element in the flattened live-sphere space.
        const int block = 256;
        const int grid  = (total_elems + block - 1) / block;
        k_compact_spheres<<<grid, block>>>(
            d_positions, d_normals, d_sphere_ids,
            d_moves, d_prefix, n, total_elems);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaFree(d_moves));
        CUDA_CHECK(cudaFree(d_prefix));
    }

    // -------------------------------------------------------------------------
    // reset — free all device memory and clear the registry.
    // -------------------------------------------------------------------------
    void free_all()
    {
        auto f = [](void* p) { if (p) cudaFree(p); };
        f(d_positions);  d_positions  = nullptr;
        f(d_normals);    d_normals    = nullptr;
        f(d_sphere_ids); d_sphere_ids = nullptr;
        cap_ = 0;  watermark_ = 0;
        slots.clear();
    }

    int  watermark() const { return watermark_; }
    int  capacity()  const { return static_cast<int>(cap_); }

private:
    size_t cap_       = 0;
    int    watermark_ = 0;

    // Returns live slots sorted by current slab offset (ascending).
    std::vector<std::pair<int,int>> live_ordered()
    {
        std::vector<std::pair<int,int>> v;
        v.reserve(slots.size());
        for (auto& [id, s] : slots)
            if (!s.dead) v.push_back({s.offset, id});
        std::sort(v.begin(), v.end());
        return v;
    }

    void grow(int required)
    {
        const size_t nc = std::max<size_t>(static_cast<size_t>(required) * 2, 64UL);

        float3* np = nullptr;
        float3* nn = nullptr;
        int*    ni = nullptr;
        CUDA_CHECK(cudaMalloc(&np, nc * sizeof(float3)));
        CUDA_CHECK(cudaMalloc(&nn, nc * sizeof(float3)));
        CUDA_CHECK(cudaMalloc(&ni, nc * sizeof(int)));

        if (d_positions && watermark_ > 0) {
            CUDA_CHECK(cudaMemcpy(np, d_positions,  watermark_ * sizeof(float3), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(nn, d_normals,    watermark_ * sizeof(float3), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(ni, d_sphere_ids, watermark_ * sizeof(int),    cudaMemcpyDeviceToDevice));
        }

        CUDA_CHECK(cudaFree(d_positions));
        CUDA_CHECK(cudaFree(d_normals));
        CUDA_CHECK(cudaFree(d_sphere_ids));

        d_positions  = np;
        d_normals    = nn;
        d_sphere_ids = ni;
        cap_         = nc;
    }
};

// ---------------------------------------------------------------------------
// Fill helpers
// ---------------------------------------------------------------------------

static void fill_float3(std::vector<float3>& buf, int n)
{
    buf.resize(n);
    for (int i = 0; i < n; ++i)
        buf[i] = { static_cast<float>(i), static_cast<float>(i + 1), static_cast<float>(i + 2) };
}

static void fill_ints(std::vector<int>& buf, int n)
{
    buf.resize(n);
    for (int i = 0; i < n; ++i) buf[i] = i;
}

// Upload dummy sphere data for slot_id so d->d copies move real bytes.
static void stage_slot(SphereSlabAllocator& slab, int slot_id, int n)
{
    const SphereSlot& s = slab.slots.at(slot_id);
    std::vector<float3> pos, nrm;
    std::vector<int>    ids;
    fill_float3(pos, n);  fill_float3(nrm, n);  fill_ints(ids, n);
    CUDA_CHECK(cudaMemcpy(slab.d_positions  + s.offset, pos.data(), n * sizeof(float3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slab.d_normals    + s.offset, nrm.data(), n * sizeof(float3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(slab.d_sphere_ids + s.offset, ids.data(), n * sizeof(int),    cudaMemcpyHostToDevice));
}

// Build a fresh slab with num_all slots (odd-indexed tombstoned -> ~50% dead).
static void build_compact_slab(SphereSlabAllocator& slab, int n, int num_all)
{
    slab.free_all();
    slab.init(num_all * n * 2 + 128);
    for (int s = 0; s < num_all; ++s) { slab.allocate(s, n); stage_slot(slab, s, n); }
    for (int s = 1; s < num_all; s += 2) slab.kill(s);
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main()
try
{
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU  : %s  (SM %d.%d,  %d SMs,  %.1f GB)\n\n",
           prop.name, prop.major, prop.minor,
           prop.multiProcessorCount,
           prop.totalGlobalMem / 1e9);

    printf("Sphere layout (SoA): float3 position + float3 normal + int32 id = 28 B/sphere\n\n");

    const std::vector<int> counts = {
          100, 1'000, 10'000, 100'000, 250'000,
          500'000, 1'000'000, 2'000'000, 5'000'000, 10'000'000,
    };

    constexpr int   WARMUP  = 5;
    constexpr int   MEASURE = 20;
    constexpr float T60     = 1000.f / 60.f;   // 16.67 ms
    constexpr float T30     = 1000.f / 30.f;   // 33.33 ms

    CudaEvent ev_start, ev_stop;

    auto rt_tag = [&](float ms) -> const char* {
        return ms <= T60 ? "RT(60)" : (ms <= T30 ? "RT(30)" : "offline");
    };

    // =========================================================================
    // SECTION 1 — copySlotData  (three sequential D->D cudaMemcpy, one slot)
    // =========================================================================

    printf("=== copySlotData  (D->D, 3 x cudaMemcpy, one slot) ===\n");
    printf("%-12s  %10s  %12s  %12s  %10s  %s\n",
           "Spheres", "Data (MB)", "Copy (ms)", "BW (GB/s)", "Sph/ms", "RT?");
    printf("%-12s  %10s  %12s  %12s  %10s\n",
           "------------","----------","------------","------------","----------");

    for (int n : counts) {
        const size_t bytes = static_cast<size_t>(n) *
            (sizeof(float3) + sizeof(float3) + sizeof(int));

        SphereSlabAllocator slab;
        slab.init(n * 4);
        slab.allocate(0, n);  stage_slot(slab, 0, n);
        slab.allocate(1, n);

        const int src_off = slab.slots.at(0).offset;
        const int dst_off = slab.slots.at(1).offset;

        auto do_copy = [&] {
            CUDA_CHECK(cudaMemcpy(slab.d_positions  + dst_off,
                                  slab.d_positions  + src_off, n * sizeof(float3), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(slab.d_normals    + dst_off,
                                  slab.d_normals    + src_off, n * sizeof(float3), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(slab.d_sphere_ids + dst_off,
                                  slab.d_sphere_ids + src_off, n * sizeof(int),    cudaMemcpyDeviceToDevice));
        };

        for (int w = 0; w < WARMUP; ++w) do_copy();
        CUDA_CHECK(cudaDeviceSynchronize());

        double total = 0.0;
        for (int it = 0; it < MEASURE; ++it) {
            ev_start.record(); do_copy(); ev_stop.record();
            total += elapsed_ms(ev_start, ev_stop);
        }
        const float avg = static_cast<float>(total / MEASURE);
        printf("%-12d  %10.3f  %12.4f  %12.3f  %10.1f  %s\n",
               n, bytes / 1e6, avg, (bytes / 1e9) / (avg * 1e-3),
               n / static_cast<double>(avg), rt_tag(avg));
    }
    printf("\n");

    // =========================================================================
    // SECTION 2 — compact: three variants side-by-side
    //
    //   Sequential  — N_live x 3 individual cudaMemcpy calls (baseline).
    //   Batch       — one cudaMemcpyBatch(N_live x 3) call (Option 3).
    //   Kernel      — one __global__ launch over all elements (Option 2).
    //
    // Scenario: total live spheres ~= 1 M, ~50% slots tombstoned.  Slab is
    // rebuilt fresh each iteration so every variant sees the same work.
    // =========================================================================

    const int TOTAL_LIVE = 1'000'000;

    printf("=== compact()  [~50%% dead slots, ~1 M live spheres total] ===\n");
    printf("  All times in ms; bandwidth = live bytes / elapsed time.\n\n");
    printf("%-10s  %8s  %9s  %16s  %16s  %16s\n",
           "Sph/slot", "#live", "Live MB",
           "Sequential", "Batch (BatchAsync)", "Kernel");
    printf("%-10s  %8s  %9s  %16s  %16s  %16s\n",
           "----------","--------","---------",
           "ms [RT?]", "ms [RT?]", "ms [RT?]");
    fflush(stdout);

    for (int n : counts) {
        if (n > TOTAL_LIVE) break;

        const int    num_live  = std::max(1, TOTAL_LIVE / n);
        const int    num_all   = num_live * 2;
        const size_t bytes_live = static_cast<size_t>(num_live) * n *
            (sizeof(float3) + sizeof(float3) + sizeof(int));

        SphereSlabAllocator slab;

        // Helper: measure one compact variant (fn), rebuilding slab each iter.
        auto measure = [&](auto fn) -> float {
            // Warmup
            for (int w = 0; w < WARMUP; ++w) {
                build_compact_slab(slab, n, num_all);
                fn(slab);
                CUDA_CHECK(cudaDeviceSynchronize());
            }
            // Measure
            double total = 0.0;
            for (int it = 0; it < MEASURE; ++it) {
                build_compact_slab(slab, n, num_all);
                CUDA_CHECK(cudaDeviceSynchronize());
                ev_start.record();
                fn(slab);
                ev_stop.record();
                total += elapsed_ms(ev_start, ev_stop);
            }
            return static_cast<float>(total / MEASURE);
        };

        const float avg_seq = measure([](SphereSlabAllocator& s){ s.compact_sequential(); });
        const float avg_bat = measure([](SphereSlabAllocator& s){ s.compact_batch();      });
        const float avg_ker = measure([](SphereSlabAllocator& s){ s.compact_kernel();     });

        char cell_s[24], cell_b[24], cell_k[24];
        snprintf(cell_s, sizeof(cell_s), "%.4f [%s]", avg_seq, rt_tag(avg_seq));
        snprintf(cell_b, sizeof(cell_b), "%.4f [%s]", avg_bat, rt_tag(avg_bat));
        snprintf(cell_k, sizeof(cell_k), "%.4f [%s]", avg_ker, rt_tag(avg_ker));

        printf("%-10d  %8d  %9.3f  %16s  %16s  %16s\n",
               n, num_live, bytes_live / 1e6, cell_s, cell_b, cell_k);
    }
    printf("\n");

    // =========================================================================
    // SECTION 3 — fixed 1000 live slots, sweep sph/slot 50..1000
    //
    // More representative of a real simulation where the number of "bubbles"
    // (slots) is stable and each bubble tracks a varying number of spheres.
    // =========================================================================

    const int FIXED_LIVE = 1000;
    const std::vector<int> sph_counts = {
        50, 100, 150, 200, 300, 400, 500, 750, 1000
    };

    printf("=== compact()  [fixed %d live slots, sweep sph/slot] ===\n", FIXED_LIVE);
    printf("  All times in ms; ~50%% slots tombstoned (total slots = %d x 2).\n\n", FIXED_LIVE);
    printf("%-10s  %9s  %16s  %16s  %16s\n",
           "Sph/slot", "Live MB",
           "Sequential", "Batch (BatchAsync)", "Kernel");
    printf("%-10s  %9s  %16s  %16s  %16s\n",
           "----------", "---------",
           "ms [RT?]", "ms [RT?]", "ms [RT?]");
    fflush(stdout);

    for (int n : sph_counts) {
        const int    num_all   = FIXED_LIVE * 2;
        const size_t bytes_live = static_cast<size_t>(FIXED_LIVE) * n *
            (sizeof(float3) + sizeof(float3) + sizeof(int));

        SphereSlabAllocator slab2;

        auto measure2 = [&](auto fn) -> float {
            for (int w = 0; w < WARMUP; ++w) {
                build_compact_slab(slab2, n, num_all);
                fn(slab2);
                CUDA_CHECK(cudaDeviceSynchronize());
            }
            double total = 0.0;
            for (int it = 0; it < MEASURE; ++it) {
                build_compact_slab(slab2, n, num_all);
                CUDA_CHECK(cudaDeviceSynchronize());
                ev_start.record();
                fn(slab2);
                ev_stop.record();
                total += elapsed_ms(ev_start, ev_stop);
            }
            return static_cast<float>(total / MEASURE);
        };

        const float avg_seq = measure2([](SphereSlabAllocator& s){ s.compact_sequential(); });
        const float avg_bat = measure2([](SphereSlabAllocator& s){ s.compact_batch();      });
        const float avg_ker = measure2([](SphereSlabAllocator& s){ s.compact_kernel();     });

        char cell_s[24], cell_b[24], cell_k[24];
        snprintf(cell_s, sizeof(cell_s), "%.4f [%s]", avg_seq, rt_tag(avg_seq));
        snprintf(cell_b, sizeof(cell_b), "%.4f [%s]", avg_bat, rt_tag(avg_bat));
        snprintf(cell_k, sizeof(cell_k), "%.4f [%s]", avg_ker, rt_tag(avg_ker));

        printf("%-10d  %9.3f  %16s  %16s  %16s\n",
               n, bytes_live / 1e6, cell_s, cell_b, cell_k);
    }
    printf("\n");

    // =========================================================================
    // SECTION 4 — compact bandwidth summary (kernel variant only)
    // =========================================================================

    printf("=== compact bandwidth  [kernel variant] ===\n");
    printf("%-10s  %8s  %9s  %12s  %12s  %s\n",
           "Sph/slot","#live","Live MB","ms","GB/s","RT?");
    printf("%-10s  %8s  %9s  %12s  %12s\n",
           "----------","--------","---------","------------","------------");

    for (int n : counts) {
        if (n > TOTAL_LIVE) break;
        const int    num_live  = std::max(1, TOTAL_LIVE / n);
        const int    num_all   = num_live * 2;
        const size_t bytes_live = static_cast<size_t>(num_live) * n *
            (sizeof(float3) + sizeof(float3) + sizeof(int));

        SphereSlabAllocator slab;
        for (int w = 0; w < WARMUP; ++w) {
            build_compact_slab(slab, n, num_all);
            slab.compact_kernel();
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        double total = 0.0;
        for (int it = 0; it < MEASURE; ++it) {
            build_compact_slab(slab, n, num_all);
            CUDA_CHECK(cudaDeviceSynchronize());
            ev_start.record();
            slab.compact_kernel();
            ev_stop.record();
            total += elapsed_ms(ev_start, ev_stop);
        }
        const float avg = static_cast<float>(total / MEASURE);
        printf("%-10d  %8d  %9.3f  %12.4f  %12.3f  %s\n",
               n, num_live, bytes_live / 1e6, avg,
               (bytes_live / 1e9) / (avg * 1e-3), rt_tag(avg));
    }
    printf("\n");

    printf("Frame budget : 60 fps = %.2f ms,  30 fps = %.2f ms\n", T60, T30);
    printf("Measurement  : %d warm-up + %d timed iterations (CUDA events, D->D).\n",
           WARMUP, MEASURE);
    printf("Notes:\n");
    printf("  Sequential  -- N_live x 3 cudaMemcpy calls, serialised by host loop.\n");
    printf("  Batch       -- one cudaMemcpyBatchAsync(N_live x 3); offsets pre-computed on host.\n");
    printf("  Kernel      -- one __global__ launch; binary search maps thread->(slot,elem).\n");

    return 0;
}
catch (const std::exception& e)
{
    fprintf(stderr, "\nFATAL: %s\n", e.what());
    return 1;
}
