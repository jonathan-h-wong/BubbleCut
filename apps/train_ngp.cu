/**
 * profile_ngp.cu
 *
 * Train a tiny-cuda-nn NetworkWithInputEncoding (HashGrid + FullyFusedMLP) on a
 * synthetic 3D xyz -> RGB color volume, then serialize the weights for later use
 * in inference profiling.
 *
 * Network:  HashGrid encoding (16 levels) + FullyFusedMLP (64 neurons, 2 layers)
 * Input  :  3D position  (x, y, z) in [0, 1]
 * Output :  3D color     (r, g, b) in [0, 1]
 *
 * Weights are written to:
 *   <build_dir>/weights/ngp_3d_color_network.json   (network params + config)
 *   <build_dir>/weights/ngp_3d_color_config.json    (encoding/network config)
 */

#include <tiny-cuda-nn/common.h>
#include <tiny-cuda-nn/config.h>

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err = (call);                                                 \
        if (err != cudaSuccess) {                                                 \
            throw std::runtime_error(std::string("CUDA error at " __FILE__ ":") + \
                                     std::to_string(__LINE__) + " – " +          \
                                     cudaGetErrorString(err));                    \
        }                                                                         \
    } while (0)

// ---------------------------------------------------------------------------
// Training configuration
// ---------------------------------------------------------------------------

static constexpr uint32_t N_INPUT_DIMS   = 3;
static constexpr uint32_t N_OUTPUT_DIMS  = 3;
static constexpr uint32_t BATCH_SIZE     = 1 << 18;   // 262 144 – multiple of tcnn::BATCH_SIZE_GRANULARITY
static constexpr uint32_t N_TRAIN_STEPS  = 1000;

// ---------------------------------------------------------------------------
// Synthetic data kernel
// Fills column-major GPUMatrix buffers (n_dims x batch_size).
// Positions are random in [0,1]; colors are a smooth sin-based field.
// ---------------------------------------------------------------------------

__global__ void k_generate_batch(
    float* __restrict__ pos,     // [3 x BATCH_SIZE]  column-major
    float* __restrict__ col,     // [3 x BATCH_SIZE]  column-major
    uint32_t batch_size,
    uint64_t seed)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch_size) return;

    // Per-thread LCG seeded differently every step
    uint64_t rng = seed ^ ((uint64_t)i * 6364136223846793005ULL);
    auto next = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(rng >> 33) * (1.0f / static_cast<float>(1u << 31));
    };

    float x = next();
    float y = next();
    float z = next();

    // column-major: row r, col i  →  r * batch_size + i
    pos[0 * batch_size + i] = x;
    pos[1 * batch_size + i] = y;
    pos[2 * batch_size + i] = z;

    constexpr float TWO_PI = 6.28318530718f;
    col[0 * batch_size + i] = 0.5f + 0.5f * sinf(TWO_PI * x * 3.0f);
    col[1 * batch_size + i] = 0.5f + 0.5f * sinf(TWO_PI * y * 5.0f + 1.0f);
    col[2 * batch_size + i] = 0.5f + 0.5f * sinf(TWO_PI * z * 4.0f + 2.0f);
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main()
{
    // Print GPU info
    int device = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::cout << "GPU : " << prop.name
              << "  (SM " << prop.major << "." << prop.minor << ")\n";

    // ------------------------------------------------------------------
    // Build the network config (NGP-style HashGrid + FullyFusedMLP)
    // ------------------------------------------------------------------
    nlohmann::json config = {
        {"loss",      {{"otype", "L2"}}},
        {"optimizer", {
            {"otype",         "Adam"},
            {"learning_rate", 1e-2},
            {"beta1",         0.9},
            {"beta2",         0.99},
            {"epsilon",       1e-15},
        }},
        {"encoding", {
            {"otype",                "HashGrid"},
            {"n_levels",             16},
            {"n_features_per_level", 2},
            {"log2_hashmap_size",    19},
            {"base_resolution",      16},
            {"per_level_scale",      1.4472},   // ~2^(1/4) – instant-ngp default
        }},
        {"network", {
            {"otype",             "FullyFusedMLP"},
            {"activation",        "ReLU"},
            {"output_activation", "Sigmoid"},   // maps output to [0,1] for RGB
            {"n_neurons",         64},
            {"n_hidden_layers",   2},
        }},
    };

    // ------------------------------------------------------------------
    // Construct model (encoding + network + optimizer + loss)
    // ------------------------------------------------------------------
    auto model = tcnn::create_from_config(N_INPUT_DIMS, N_OUTPUT_DIMS, config);

    std::cout << "Model created.\n"
              << "  Batch size   : " << BATCH_SIZE  << "\n"
              << "  Train steps  : " << N_TRAIN_STEPS << "\n\n";

    // ------------------------------------------------------------------
    // Allocate GPU matrices  (column-major: n_dims x batch_size)
    // Input must be GPUMatrixDynamic<float> (Trainer<float,...> requirement)
    // Target must be GPUMatrix<float>
    // ------------------------------------------------------------------
    tcnn::GPUMatrixDynamic<float> batch_pos(N_INPUT_DIMS,  BATCH_SIZE);
    tcnn::GPUMatrix<float>        batch_col(N_OUTPUT_DIMS, BATCH_SIZE);

    cudaStream_t stream = nullptr;   // default stream

    // ------------------------------------------------------------------
    // Training loop
    // ------------------------------------------------------------------
    const uint32_t threads = 256;
    const uint32_t blocks  = (BATCH_SIZE + threads - 1) / threads;

    auto t0 = std::chrono::steady_clock::now();

    for (uint32_t step = 1; step <= N_TRAIN_STEPS; ++step) {
        // Fill a new random batch
        k_generate_batch<<<blocks, threads, 0, stream>>>(
            batch_pos.data(), batch_col.data(), BATCH_SIZE,
            static_cast<uint64_t>(step) * 2654435761ULL);
        CUDA_CHECK(cudaGetLastError());

        // One Adam step; retrieve loss from the returned ForwardContext
        auto ctx = model.trainer->training_step(batch_pos, batch_col);

        if (step % 100 == 0 || step == 1) {
            float loss = model.trainer->loss(stream, *ctx);
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            std::printf("  step %4u / %u   loss = %.6f   elapsed = %lldms\n",
                        step, N_TRAIN_STEPS, loss, static_cast<long long>(ms));
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    std::cout << "\nTraining complete.\n";

    // ------------------------------------------------------------------
    // Save weights
    // ------------------------------------------------------------------
    std::filesystem::path weights_dir =
        std::filesystem::path(WEIGHTS_OUTPUT_DIR);   // injected by CMake
    std::filesystem::create_directories(weights_dir);

    // 1) Full serialized state (network params + optimizer state)
    nlohmann::json network_state = model.trainer->serialize();
    {
        std::filesystem::path out = weights_dir / "ngp_3d_color_network.json";
        std::ofstream f(out);
        f << network_state.dump(2);
        std::cout << "Network state → " << std::filesystem::absolute(out) << "\n";
    }

    // 2) Standalone encoding+network config (for C++ inference loader)
    {
        std::filesystem::path out = weights_dir / "ngp_3d_color_config.json";
        std::ofstream f(out);
        f << config.dump(2);
        std::cout << "Config        → " << std::filesystem::absolute(out) << "\n";
    }

    std::cout << "\nDone. Weights ready for inference profiling.\n";
    return 0;
}
