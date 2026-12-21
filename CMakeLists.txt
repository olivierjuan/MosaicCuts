cmake_minimum_required(VERSION 3.20)
project(mosaiccuts LANGUAGES CXX)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

add_library(gco STATIC
    native/vendor/gco/GCoptimization.cpp
    native/vendor/gco/LinkedBlockList.cpp
)
target_include_directories(gco PUBLIC native/vendor/gco)

add_library(maxflow STATIC
    native/vendor/maxflow/src/graph.cpp
    native/vendor/maxflow/src/maxflow.cpp
)
target_include_directories(maxflow PUBLIC native/vendor/maxflow/include)

set_target_properties(gco maxflow PROPERTIES POSITION_INDEPENDENT_CODE ON)

nanobind_add_module(_native
    native/bindings.cpp
)
target_include_directories(_native PRIVATE
    native/vendor/gco
    native/vendor/maxflow/include
)
target_link_libraries(_native PRIVATE gco maxflow)
target_compile_features(_native PRIVATE cxx_std_17)

install(TARGETS _native LIBRARY DESTINATION mosaiccuts)
