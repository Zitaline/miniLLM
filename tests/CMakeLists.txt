add_executable(test_tensors test_tensors.cpp)
target_link_libraries(test_tensors PRIVATE mini_llm)
target_compile_options(test_tensors PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
)

add_test(NAME test_tensors COMMAND test_tensors)
