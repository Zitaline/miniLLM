#pragma once

#include <cstddef>
#include <mini_llm/base/device_type.h>
#include <mini_llm/base/status.h>
namespace memory
{
    enum class MemcpyType
    {
        mMemcpyCPU2CPU,
        mMemcpyCPU2CUDA,
        mMemcpyCUDA2CPU,
        mMemcpyCUDA2CUDA
    };
    class Allocator;
    class Buffer
    {
    public:
        Buffer(void *data, size_t nbytes, base::Device *device, bool use_external = false)
            : nbytes_(nbytes), device_(device), data_(data), use_external_(use_external) {}

        void *data() const { return data_; }
        size_t nbytes() const { return nbytes_; }
        bool is_external() const { return use_external_; }
        base::Device *device() const { return device_; }
        base::Status copy_from(const Buffer &src, Allocator *allocator) const;

    private:
        bool use_external_;
        size_t nbytes_ = 0;
        base::Device *device_;
        void *data_;
    };
};