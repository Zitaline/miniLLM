cmake_minimum_required(VERSION 3.20)
project(miniLLM VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

option(MINI_LLM_ENABLE_CUDA "Enable CUDA backend" ON)
option(MINI_LLM_BUILD_TESTS "Build tests" ON)
option(MINI_LLM_BUILD_EXAMPLES "Build examples" ON)

find_package(spdlog REQUIRED)
find_package(Threads REQUIRED)

find_package(BLAS)

if(BLAS_FOUND)
    message(STATUS "BLAS found: ${BLAS_LIBRARIES}")
else()
    message(STATUS "BLAS not found, building without BLAS")
endif()

if(MINI_LLM_ENABLE_CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_ARCHITECTURES "80;89")
    find_package(CUDAToolkit REQUIRED)
    enable_language(CUDA)
endif()

add_library(mini_llm
    src/base/status.cpp
    src/memory/allocator.cpp
    src/memory/buffer.cpp
    src/tensor/tensor.cpp
)
target_include_directories(mini_llm PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(mini_llm PUBLIC cxx_std_20)
target_compile_options(mini_llm PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:$<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wshadow>>
    $<$<COMPILE_LANGUAGE:CXX>:$<$<CXX_COMPILER_ID:MSVC>:/W4>>
)
target_link_libraries(mini_llm PUBLIC spdlog::spdlog Threads::Threads)

if(BLAS_FOUND)
    if(TARGET BLAS::BLAS)
        target_link_libraries(mini_llm PUBLIC BLAS::BLAS)
    else()
        target_link_libraries(mini_llm PUBLIC ${BLAS_LIBRARIES})
    endif()
endif()

if(MINI_LLM_ENABLE_CUDA)
    target_compile_definitions(mini_llm PUBLIC MINI_LLM_USE_CUDA=1)
    target_link_libraries(mini_llm PUBLIC CUDA::cudart)
    target_sources(mini_llm PRIVATE
        kernels/cuda/softmax.cu
    )
endif()

if(MINI_LLM_BUILD_EXAMPLES)
    add_executable(tensor_demo examples/tensor_demo.cpp)
    target_link_libraries(tensor_demo PRIVATE mini_llm)
endif()

# if(MINI_LLM_BUILD_TESTS)
# enable_testing()
# add_subdirectory(tests)
# endif()
