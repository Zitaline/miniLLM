add_executable(test_tensors test_tensors.cpp)
target_link_libraries(test_tensors PRIVATE mini_llm)
target_compile_options(test_tensors PRIVATE -Wall -Wextra)

if(MINI_LLM_ENABLE_CUDA)
    target_compile_definitions(test_tensors PRIVATE MINI_LLM_USE_CUDA=1)
endif()

add_test(NAME test_tensors COMMAND test_tensors)