# Find packages
# (add find_package calls here as dependencies are added to vcpkg.json)

# Source files
# set(BUBBLE_CUT_SOURCES
#     BubbleCut/bubble_cut.cpp
# )
# add_library(bubble_cut ${BUBBLE_CUT_SOURCES})

# # Link header files and dependencies
# target_include_directories(bubble_cut
#     PUBLIC
#         $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
#         $<INSTALL_INTERFACE:include>
#     PRIVATE
#         ${CMAKE_CURRENT_SOURCE_DIR}
# )

# # target_link_libraries(bubble_cut PUBLIC ...)

# # Compiler warnings
# if(MSVC)
#     target_compile_options(bubble_cut PRIVATE
#         $<$<COMPILE_LANGUAGE:CXX>:/W3>
#         $<$<COMPILE_LANGUAGE:CXX>:/MP>
#         $<$<COMPILE_LANGUAGE:CXX>:/WX>
#         $<$<COMPILE_LANGUAGE:CXX>:/diagnostics:caret>
#     )
# else()
#     target_compile_options(bubble_cut PRIVATE
#         -Wall -Wextra -Wpedantic
#     )
# endif()
