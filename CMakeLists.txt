cmake_minimum_required(VERSION 3.20)
project(bubble_cut CXX)

# C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Point to library and entrypoint, which link dependencies internally
add_subdirectory(src)
add_subdirectory(apps)
