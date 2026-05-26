cmake_minimum_required(VERSION 3.20)
project(bubble_cut CXX)

# C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Optional: tiny-cuda-nn NGP profiler
# Enabled automatically when a CUDA toolkit is present. Disable with:
#   cmake -DENABLE_NGP_PROFILER=OFF ...
# ---------------------------------------------------------------------------
include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    option(ENABLE_NGP_PROFILER "Build the instant-NGP training profiler" ON)
else()
    option(ENABLE_NGP_PROFILER "Build the instant-NGP training profiler" OFF)
endif()

if(ENABLE_NGP_PROFILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    message(STATUS "CUDA found (${CMAKE_CUDA_COMPILER_VERSION}) – fetching tiny-cuda-nn")

    include(FetchContent)
    FetchContent_Declare(
        tiny-cuda-nn
        GIT_REPOSITORY https://github.com/NVlabs/tiny-cuda-nn.git
        GIT_TAG        master
        GIT_SUBMODULES "dependencies/cutlass dependencies/fmt dependencies/cmrc"
        GIT_SUBMODULES_RECURSE ON
    )
    # Only build the tiny-cuda-nn library, not its samples
    set(TCNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(TCNN_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)

    # nlohmann/json is used directly in profile_ngp.cu (header-only)
    FetchContent_Declare(
        nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG        v3.11.3
        GIT_SHALLOW    ON
    )
    set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
    set(JSON_Install   OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(tiny-cuda-nn nlohmann_json)
endif()

# Point to library and entrypoint, which link dependencies internally
add_subdirectory(src)
add_subdirectory(apps)
