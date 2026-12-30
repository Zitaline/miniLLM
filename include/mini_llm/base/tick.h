#pragma once
#include <chrono>
#include <cstdio>

/* TICK(name); ... TOCK(name); */
#define TICK(x) auto bench_##x = std::chrono::steady_clock::now();
#define TOCK(x)                                                                                   \
    do                                                                                            \
    {                                                                                             \
        const auto _mini_llm_elapsed = std::chrono::duration_cast<std::chrono::duration<double>>( \
            std::chrono::steady_clock::now() - bench_##x);                                        \
        printf("%s: %lfs\n", #x, _mini_llm_elapsed.count());                                      \
    } while (0)
