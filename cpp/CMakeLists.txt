cmake_minimum_required(VERSION 3.18)
project(sotif_geom_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_sotif_geom_cpp MODULE
    sotif_geom.cpp
    bindings.cpp
)

# Strict IEEE-754 optimization (no -ffast-math) to preserve NaN/Inf and atol=1e-6 parity.
if(MSVC)
    target_compile_options(_sotif_geom_cpp PRIVATE /O2 /W4)
else()
    target_compile_options(_sotif_geom_cpp PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

if(NOT DEFINED SOTIF_GEOM_OUTPUT_DIR)
    set(SOTIF_GEOM_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src/sotif_mine/geometry")
endif()

set_target_properties(_sotif_geom_cpp PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${SOTIF_GEOM_OUTPUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${SOTIF_GEOM_OUTPUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${SOTIF_GEOM_OUTPUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${SOTIF_GEOM_OUTPUT_DIR}"
)
