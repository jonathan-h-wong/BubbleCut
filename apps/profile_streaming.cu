/**
 * profile_streaming.cu
 *
 * Measures host-to-device streaming latency for sphere data:
 *   struct Sphere { vec3 center; vec3 normal; float radius; int id; }
 *                 = 7 floats + 1 int = 32 bytes per sphere
 *
 * Sweeps over an increasing number of spheres and records:
 *   - H→D transfer latency (CUDA events)
 *   - Effective bandwidth (GB/s)
 *   - Whether the transfer fits inside a 60 / 30 fps frame budget
 *
 * Two memory modes are compared:
 *   - Pageable  : standard malloc
 *   - Pinned    : cudaMallocHost (page-locked, DMA-able) – ideal for streaming
 *
 * Usage:  profile_streaming
 */

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers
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
// Sphere layout: 32 bytes
//   center  – float3  (12 B)
//   normal  – float3  (12 B)
//   radius  – float   ( 4 B)
//   id      – int32   ( 4 B)
// ---------------------------------------------------------------------------

struct Sphere {
    float cx, cy, cz;   // center
    float nx, ny, nz;   // normal
    float radius;
    int   id;
};
static_assert(sizeof(Sphere) == 32, "Sphere must be 32 bytes");

// ---------------------------------------------------------------------------
// RAII CUDA event
// ---------------------------------------------------------------------------

struct CudaEvent {
    cudaEvent_t e{};
    CudaEvent()  { CUDA_CHECK(cudaEventCreate(&e)); }
    ~CudaEvent() { cudaEventDestroy(e); }
    void record(cudaStream_t s = nullptr) { CUDA_CHECK(cudaEventRecord(e, s)); }
};

static float elapsed_ms(const CudaEvent& start, const CudaEvent& stop) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventSynchronize(stop.e));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start.e, stop.e));
    return ms;
}

// ---------------------------------------------------------------------------
// Fill sphere buffer with deterministic dummy data
// ---------------------------------------------------------------------------

static void fill_spheres(Sphere* buf, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        float f = static_cast<float>(i);
        buf[i] = { f, f + 1.f, f + 2.f,
                   0.f, 1.f, 0.f,
                   1.0f + (f * 0.001f),
                   static_cast<int>(i) };
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main()
{
    // ------------------------------------------------------------------
    // GPU info
    // ------------------------------------------------------------------
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU  : %s  (SM %d.%d,  %d SMs,  %.1f GB)\n\n",
           prop.name, prop.major, prop.minor,
           prop.multiProcessorCount,
           prop.totalGlobalMem / 1e9);

    // ------------------------------------------------------------------
    // Sphere counts to sweep
    // ------------------------------------------------------------------
    const std::vector<uint32_t> counts = {
        100,
        1'000,
        10'000,
        100'000,
        250'000,
        500'000,
        1'000'000,
        2'000'000,
        5'000'000,
        10'000'000,
    };

    constexpr uint32_t WARMUP_ITERS  = 5;
    constexpr uint32_t MEASURE_ITERS = 20;

    constexpr float TARGET_60FPS_MS = 1000.f / 60.f;   // 16.67 ms
    constexpr float TARGET_30FPS_MS = 1000.f / 30.f;   // 33.33 ms

    cudaStream_t stream = nullptr;

    // ------------------------------------------------------------------
    // Allocate largest GPU-side buffer once; reuse across counts
    // ------------------------------------------------------------------
    const uint32_t max_count = counts.back();
    const size_t   max_bytes = max_count * sizeof(Sphere);

    Sphere* d_spheres = nullptr;
    CUDA_CHECK(cudaMalloc(&d_spheres, max_bytes));

    // ------------------------------------------------------------------
    // Header
    // ------------------------------------------------------------------
    printf("Sphere struct: %zu bytes  (vec3 center | vec3 normal | float radius | int id)\n\n",
           sizeof(Sphere));

    auto print_header = [](const char* mode) {
        printf("=== %s host memory ===\n", mode);
        printf("%-12s  %10s  %12s  %12s  %10s  %8s  %8s  %s\n",
               "Spheres", "Data (MB)", "H→D (ms)", "BW (GB/s)", "Sph/ms", "@ 60fps?", "@ 30fps?", "Notes");
        printf("%-12s  %10s  %12s  %12s  %10s  %8s  %8s\n",
               "------------", "----------", "------------", "------------",
               "----------", "--------", "--------");
    };

    auto print_row = [&](uint32_t n, float avg_ms) {
        const size_t  bytes   = n * sizeof(Sphere);
        const double  mb      = bytes / 1e6;
        const double  bw_gbs  = (bytes / 1e9) / (avg_ms * 1e-3);
        const double  sph_per_ms = n / (double)avg_ms;
        const bool    ok60    = avg_ms <= TARGET_60FPS_MS;
        const bool    ok30    = avg_ms <= TARGET_30FPS_MS;
        const char*   note    = ok60 ? "RT (60fps)" : (ok30 ? "RT (30fps)" : "offline");

        printf("%-12u  %10.3f  %12.4f  %12.3f  %10.1f  %8s  %8s  %s\n",
               n, mb, avg_ms, bw_gbs, sph_per_ms,
               ok60 ? "YES" : "no",
               ok30 ? "YES" : "no",
               note);
    };

    CudaEvent ev_start, ev_stop;

    // ==================================================================
    // Pass 1: Pageable memory
    // ==================================================================
    {
        print_header("Pageable");

        Sphere* h_pageable = static_cast<Sphere*>(std::malloc(max_bytes));
        fill_spheres(h_pageable, max_count);

        for (uint32_t n : counts) {
            const size_t bytes = n * sizeof(Sphere);

            // Warmup
            for (uint32_t w = 0; w < WARMUP_ITERS; ++w) {
                CUDA_CHECK(cudaMemcpyAsync(d_spheres, h_pageable, bytes,
                                          cudaMemcpyHostToDevice, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            // Measure
            double total_ms = 0.0;
            for (uint32_t it = 0; it < MEASURE_ITERS; ++it) {
                ev_start.record(stream);
                CUDA_CHECK(cudaMemcpyAsync(d_spheres, h_pageable, bytes,
                                          cudaMemcpyHostToDevice, stream));
                ev_stop.record(stream);
                total_ms += elapsed_ms(ev_start, ev_stop);
            }

            print_row(n, static_cast<float>(total_ms / MEASURE_ITERS));
        }

        std::free(h_pageable);
        printf("\n");
    }

    // ==================================================================
    // Pass 2: Pinned (page-locked) memory  – best case for streaming
    // ==================================================================
    {
        print_header("Pinned (page-locked)");

        Sphere* h_pinned = nullptr;
        CUDA_CHECK(cudaMallocHost(&h_pinned, max_bytes));
        fill_spheres(h_pinned, max_count);

        for (uint32_t n : counts) {
            const size_t bytes = n * sizeof(Sphere);

            // Warmup
            for (uint32_t w = 0; w < WARMUP_ITERS; ++w) {
                CUDA_CHECK(cudaMemcpyAsync(d_spheres, h_pinned, bytes,
                                          cudaMemcpyHostToDevice, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            // Measure
            double total_ms = 0.0;
            for (uint32_t it = 0; it < MEASURE_ITERS; ++it) {
                ev_start.record(stream);
                CUDA_CHECK(cudaMemcpyAsync(d_spheres, h_pinned, bytes,
                                          cudaMemcpyHostToDevice, stream));
                ev_stop.record(stream);
                total_ms += elapsed_ms(ev_start, ev_stop);
            }

            print_row(n, static_cast<float>(total_ms / MEASURE_ITERS));
        }

        CUDA_CHECK(cudaFreeHost(h_pinned));
        printf("\n");
    }

    // ------------------------------------------------------------------
    // Footer
    // ------------------------------------------------------------------
    printf("Frame budget: 60fps = %.2f ms,  30fps = %.2f ms\n",
           TARGET_60FPS_MS, TARGET_30FPS_MS);
    printf("Measurement : %u iterations per count (CUDA events, H→D transfer only).\n",
           MEASURE_ITERS);

    CUDA_CHECK(cudaFree(d_spheres));
    return 0;
}
