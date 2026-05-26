/**
 * profile_ngp.cu
 *
 * Inference throughput profiler for a trained tiny-cuda-nn NGP network.
 * Loads weights from build/weights/ngp_3d_color_network.json and sweeps
 * over a range of batch sizes, timing GPU-side inference only.
 *
 * Design choices to mimic a real-time renderer:
 *   - Input positions are generated on the GPU (no host→device copy in the
 *     hot path).
 *   - Timing is done with CUDA events (device-side wall clock), so CPU
 *     overhead is excluded.
 *   - Output is never copied back to the host.
 *   - Each batch size is warmed up before measurement.
 *
 * Output: samples/second and frames-per-second for every batch size, with
 *         realtime feasibility indicators (60 fps / 30 fps targets).
 *
 * Usage:
 *   profile_ngp [weights_dir]
 *   (default weights_dir = WEIGHTS_OUTPUT_DIR injected by CMake)
 */

#include <tiny-cuda-nn/common.h>
#include <tiny-cuda-nn/config.h>

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t _e = (call);                                                  \
        if (_e != cudaSuccess) {                                                  \
            throw std::runtime_error(                                             \
                std::string("CUDA error ") + cudaGetErrorString(_e) +            \
                " at " __FILE__ ":" + std::to_string(__LINE__));                  \
        }                                                                         \
    } while (0)

// ---------------------------------------------------------------------------
// GPU kernel: fill column-major position buffer with random floats in [0,1]
// ---------------------------------------------------------------------------

__global__ void k_random_positions(float* __restrict__ out, uint32_t batch_size, uint64_t seed)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch_size) return;

    uint64_t rng = seed ^ ((uint64_t)i * 6364136223846793005ULL + 1442695040888963407ULL);
    auto lcg = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(rng >> 33) * (1.0f / static_cast<float>(1u << 31));
    };

    // column-major: dimension d, sample i  → d * batch_size + i
    out[0 * batch_size + i] = lcg();
    out[1 * batch_size + i] = lcg();
    out[2 * batch_size + i] = lcg();
}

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
// Main
// ---------------------------------------------------------------------------

int main(int argc, char** argv)
{
    // ------------------------------------------------------------------
    // Locate weight files
    // ------------------------------------------------------------------
    std::string weights_dir = WEIGHTS_OUTPUT_DIR;   // injected by CMake
    if (argc > 1) weights_dir = argv[1];

    std::string network_path = weights_dir + "/ngp_3d_color_network.json";
    std::string config_path  = weights_dir + "/ngp_3d_color_config.json";

    nlohmann::json saved_state, config;
    {
        std::ifstream fn(network_path);
        if (!fn) throw std::runtime_error("Cannot open " + network_path +
                                          "\nRun train_ngp first.");
        fn >> saved_state;
    }
    {
        std::ifstream fc(config_path);
        if (!fc) throw std::runtime_error("Cannot open " + config_path);
        fc >> config;
    }

    // ------------------------------------------------------------------
    // GPU info
    // ------------------------------------------------------------------
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU  : %s  (SM %d.%d,  %d SMs,  %.1f GB)\n",
           prop.name, prop.major, prop.minor,
           prop.multiProcessorCount,
           prop.totalGlobalMem / 1e9);

    // ------------------------------------------------------------------
    // Restore trained model
    // ------------------------------------------------------------------
    constexpr uint32_t N_IN  = 3;
    constexpr uint32_t N_OUT = 3;

    // Attach loss/optimizer config so create_from_config is happy
    config["loss"]      = {{"otype", "L2"}};
    config["optimizer"] = {{"otype", "Adam"}, {"learning_rate", 1e-2}};

    auto model = tcnn::create_from_config(N_IN, N_OUT, config);
    model.trainer->deserialize(saved_state);
    printf("Model: %u params loaded from %s\n\n",
           model.network->n_params(), network_path.c_str());

    cudaStream_t stream = nullptr;

    // ------------------------------------------------------------------
    // Batch sizes to sweep (powers of 2 up to 8M)
    // ------------------------------------------------------------------
    const std::vector<uint32_t> batch_sizes = {
        1 << 10,   //   1 024
        1 << 12,   //   4 096
        1 << 14,   //  16 384
        1 << 16,   //  65 536
        1 << 18,   // 262 144
        1 << 20,   //   1 048 576  (~1M)
        1 << 21,   //   2 097 152  (~2M)
        1 << 22,   //   4 194 304  (~4M)
        1 << 23,   //   8 388 608  (~8M)
    };

    constexpr uint32_t WARMUP_ITERS  = 5;
    constexpr uint32_t MEASURE_ITERS = 20;

    constexpr float TARGET_60FPS_MS  = 1000.0f / 60.0f;   // 16.67 ms
    constexpr float TARGET_30FPS_MS  = 1000.0f / 30.0f;   // 33.33 ms

    // ------------------------------------------------------------------
    // Header
    // ------------------------------------------------------------------
    printf("%-12s  %10s  %12s  %10s  %8s  %8s  %s\n",
           "Batch size", "Inf (ms)", "Samples/s", "Mpix/s", "@ 60fps?", "@ 30fps?", "Notes");
    printf("%-12s  %10s  %12s  %10s  %8s  %8s\n",
           "------------", "----------", "------------", "----------", "--------", "--------");

    CudaEvent ev_start, ev_stop;

    for (uint32_t batch_size : batch_sizes) {
        // Allocate buffers for this batch size
        tcnn::GPUMatrixDynamic<float> input( N_IN,  batch_size);
        tcnn::GPUMatrixDynamic<float> output(N_OUT, batch_size);

        const uint32_t threads = 256;
        const uint32_t blocks  = (batch_size + threads - 1) / threads;

        // Warm up (also ensures JIT compilation, if any, is done here)
        k_random_positions<<<blocks, threads, 0, stream>>>(input.data(), batch_size, 0xDEADBEEF);
        for (uint32_t w = 0; w < WARMUP_ITERS; ++w) {
            model.network->inference(stream, input, output);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Measure: CUDA events bracket only inference, not position generation
        double total_ms = 0.0;
        for (uint32_t it = 0; it < MEASURE_ITERS; ++it) {
            // Regenerate positions (GPU-only, outside the timed region)
            k_random_positions<<<blocks, threads, 0, stream>>>(
                input.data(), batch_size, static_cast<uint64_t>(it) * 2654435761ULL);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            // --- TIMED REGION ---
            ev_start.record(stream);
            model.network->inference(stream, input, output);
            ev_stop.record(stream);
            // --------------------

            total_ms += elapsed_ms(ev_start, ev_stop);
        }

        const double avg_ms      = total_ms / MEASURE_ITERS;
        const double samples_per_sec = (double)batch_size / (avg_ms * 1e-3);
        const double mega_per_sec    = samples_per_sec / 1e6;

        // How many samples fit in a 60fps / 30fps frame budget?
        const double samples_60fps = samples_per_sec * TARGET_60FPS_MS * 1e-3;
        const double samples_30fps = samples_per_sec * TARGET_30FPS_MS * 1e-3;
        const bool   ok_60   = (avg_ms <= TARGET_60FPS_MS);
        const bool   ok_30   = (avg_ms <= TARGET_30FPS_MS);
        const char*  note    = ok_60 ? "RT (60fps)" : (ok_30 ? "RT (30fps)" : "offline");

        printf("%-12u  %10.3f  %12.2f  %10.2f  %8s  %8s  %s\n",
               batch_size,
               (float)avg_ms,
               samples_per_sec,
               mega_per_sec,
               ok_60 ? "YES" : "no",
               ok_30 ? "YES" : "no",
               note);
    }

    printf("\n");
    printf("RT budget summary at 60 fps: %.2f ms/frame\n", TARGET_60FPS_MS);
    printf("RT budget summary at 30 fps: %.2f ms/frame\n", TARGET_30FPS_MS);
    printf("\nMeasurement: %u iterations per batch size (GPU events, inference-only).\n",
           MEASURE_ITERS);

    return 0;
}
