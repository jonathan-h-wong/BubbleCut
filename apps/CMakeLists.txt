# ---------------------------------------------------------------------------
# Experiment app: interactive circle-of-circles scene with mouse cursor circle.
# Uses GLFW + ImGui (OpenGL3 backend) — same library stack as dynamic_foam.
# ---------------------------------------------------------------------------
find_package(glfw3  CONFIG REQUIRED)
find_package(imgui  CONFIG REQUIRED)
find_package(OpenGL        REQUIRED)
find_package(glm    CONFIG REQUIRED)

# Fetch the full imgui source so we can compile the GLFW + OpenGL3 backends.
# We pin to the same tag used by dynamic_foam for consistency.
include(FetchContent)
FetchContent_Declare(
    imgui_backends_exp
    URL "https://github.com/ocornut/imgui/archive/refs/tags/v1.91.9.tar.gz"
    DOWNLOAD_EXTRACT_TIMESTAMP ON
)
FetchContent_MakeAvailable(imgui_backends_exp)

add_executable(experiment_app
    experiment_app.cpp
    ${imgui_backends_exp_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_backends_exp_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)

target_include_directories(experiment_app PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${imgui_backends_exp_SOURCE_DIR}
    ${imgui_backends_exp_SOURCE_DIR}/backends
)

target_link_libraries(experiment_app PRIVATE
    glfw
    imgui::imgui
    OpenGL::GL
    glm::glm
)

# The imgui backend sources include experimental glm and use standard C++17
target_compile_features(experiment_app PRIVATE cxx_std_17)

if(MSVC)
    target_compile_options(experiment_app PRIVATE /W3 /MP /diagnostics:caret)
endif()

# ---------------------------------------------------------------------------
# NGP training profiler (requires CUDA + tiny-cuda-nn via FetchContent)
# Only built when ENABLE_NGP_PROFILER=ON (set automatically when CUDA is found)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# NGP training profiler (requires CUDA + tiny-cuda-nn via FetchContent)
# Only built when ENABLE_NGP_PROFILER=ON (set automatically when CUDA is found)
# ---------------------------------------------------------------------------
if(TARGET tiny-cuda-nn)
    set(_ngp_weights_dir "${CMAKE_BINARY_DIR}/weights")

    # --- Training ---
    add_executable(train_ngp train_ngp.cu)
    set_target_properties(train_ngp PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES 86
    )
    target_link_libraries(train_ngp PRIVATE tiny-cuda-nn nlohmann_json::nlohmann_json)
    target_compile_definitions(train_ngp PRIVATE
        WEIGHTS_OUTPUT_DIR="${_ngp_weights_dir}"
    )

    # --- Inference profiler ---
    add_executable(profile_ngp profile_ngp.cu)
    set_target_properties(profile_ngp PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES 86
    )
    target_link_libraries(profile_ngp PRIVATE tiny-cuda-nn nlohmann_json::nlohmann_json)
    target_compile_definitions(profile_ngp PRIVATE
        WEIGHTS_OUTPUT_DIR="${_ngp_weights_dir}"
    )

    # --- Streaming profiler (no network weights needed) ---
    add_executable(profile_streaming profile_streaming.cu)
    set_target_properties(profile_streaming PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES 86
    )
    target_link_libraries(profile_streaming PRIVATE tiny-cuda-nn)

    # --- Slab allocator profiler (D→D copy + compaction; no network needed) ---
    add_executable(profile_slab profile_slab.cu)
    set_target_properties(profile_slab PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES 86
    )
    target_link_libraries(profile_slab PRIVATE tiny-cuda-nn)

    message(STATUS "train_ngp / profile_ngp / profile_streaming / profile_slab targets enabled – weights → ${_ngp_weights_dir}")
endif()
