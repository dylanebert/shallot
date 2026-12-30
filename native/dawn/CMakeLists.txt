cmake_minimum_required(VERSION 3.24)
# Read only on a Mac, before project().
set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "")
project(shallot_dawn LANGUAGES C CXX)

set(DAWN_SOURCE_DIR "" CACHE PATH "Dawn checkout with its dependencies fetched and the patches applied")

# Fixed here, not left to Dawn's per-host defaults, so every host builds the same addon.
set(DAWN_BUILD_NODE_BINDINGS ON CACHE BOOL "" FORCE)
set(DAWN_BUILD_MONOLITHIC_LIBRARY OFF CACHE STRING "" FORCE)
set(DAWN_BUILD_PROTOBUF OFF CACHE BOOL "" FORCE)
set(DAWN_BUILD_SAMPLES OFF CACHE BOOL "" FORCE)
set(DAWN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(DAWN_USE_GLFW OFF CACHE BOOL "" FORCE)
set(TINT_BUILD_CMD_TOOLS OFF CACHE BOOL "" FORCE)
set(TINT_BUILD_TESTS OFF CACHE BOOL "" FORCE)

# Dawn's internal errors quote __FILE__.
if(NOT MSVC)
    add_compile_options("-ffile-prefix-map=${DAWN_SOURCE_DIR}/=")
endif()

add_subdirectory("${DAWN_SOURCE_DIR}" dawn)

# The wire and the choice between the two modes join the addon; its other targets stay Dawn's.
target_sources(dawn_node PRIVATE
    src/Block.cpp
    src/Mode.cpp
    src/RenderThread.cpp
    src/Testing.cpp
    src/Wire.cpp
)
target_include_directories(dawn_node PRIVATE src)
target_link_libraries(dawn_node PRIVATE dawn_wire)
