cmake_minimum_required(VERSION 3.28)

project(deep_learning
    VERSION 0.1.0
    DESCRIPTION "Neural networks from scratch, from a single neuron to U-Net"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(DL_BUILD_TESTS "Build unit tests" ON)
option(DL_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(DL_ENABLE_SANITIZERS "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(ProjectOptions)
include(DlHelpers)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

find_package(CLI11 REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(ONNX REQUIRED)
find_package(OpenMP REQUIRED) # threads of the blocked matrix product (GCC's libgomp)

if(DL_BUILD_TESTS)
    find_package(GTest REQUIRED)
    find_package(OnnxRuntime REQUIRED) # cmake/FindOnnxRuntime.cmake, uses $ONNXRUNTIME_ROOT
    include(GoogleTest)
    enable_testing() # before any add_subdirectory that calls add_test()
endif()

add_subdirectory(libs) # unit tests: libs/<lib>/src/*.test.cpp, next to the code they test
add_subdirectory(apps) # end-to-end CLI tests
