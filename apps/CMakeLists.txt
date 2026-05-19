# Main application
add_executable(bubble_cut_app main.cpp)
target_link_libraries(bubble_cut_app PRIVATE bubble_cut)
target_include_directories(bubble_cut_app PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)
