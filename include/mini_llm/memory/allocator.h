#pragma once

#include <base/status.h>
#include <buffer.h>
#include <memory>
#include <map>
#include <vector>

namespace mini_llm
{
    enum class MemcpyType
    {
        mMemcpyCPU2CPU,
        mMemcpyCPU2CUDA,
        mMemcpyCUDA2CPU,
        mMemcpyCUDA2CUDA
    };
    class Allocator
    {
    public:
        virtual ~Allocator() = default;
        // virtual Status allocate(size_t bytes, std::shared_ptr<Buffer> &buffer) = 0;
        virtual Status allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer_) = 0;
        virtual Status deallocate(void *ptr) const = 0;
        virtual Status memcpy(const void *sp, const void *dp, size_t bytes,
                              MemcpyType cpyType = MemcpyType::mMemcpyCPU2CPU,
                              void *stream = nullptr, bool need_sync = false) const;
    };

};