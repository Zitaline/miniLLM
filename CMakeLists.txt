cmake_minimum_required(VERSION 3.20)

project(MiniLLM VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_COMPILER "/usr/local/cuda-13.5/bin/nvcc")

option(MINI_LLM_BUILD_TESTS "Build tests" ON)
option(MINI_LLM_ENABLE_CUDA "Enable CUDA backend" OFF)
find_package(spdlog REQUIRED)
add_library(mini_llm
    src/base/status.cpp
    src/memory/allocator.cpp
    src/tensor/tensor.cpp
)

target_link_libraries(my_app PRIVATE spdlog::spdlog)

target_include_directories(mini_llm
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(mini_llm
    PUBLIC
    BLAS::BLAS
)

if(MINI_LLM_BUILD_TESTS)
    enable_testing()

    add_subdirectory(tests)
endif()