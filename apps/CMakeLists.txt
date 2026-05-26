# Main application
add_executable(bubble_cut_app main.cpp)
target_link_libraries(bubble_cut_app PRIVATE bubble_cut)
target_include_directories(bubble_cut_app PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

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
