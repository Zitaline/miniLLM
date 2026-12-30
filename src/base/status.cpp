#include <mini_llm/base/status.h>
#include <mini_llm/base/device_type.h>

/* Global device singletons; nullptr until the runtime initializes them. */
base::Device *g_cpuDevice = nullptr;
base::Device *g_cudaDevice = nullptr;
