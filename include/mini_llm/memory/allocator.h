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
        /* alloc memory only if there's no available */
        virtual Status allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer_) = 0;
        /* dealloc memory not free memory, cnt-- */
        virtual Status deallocate(void *ptr) const = 0;
        /* copy data from sp to dp, make sure to free the ptr if not used */
        virtual Status memcpy(const void *sp, const void *dp, size_t bytes,
                              MemcpyType cpyType = MemcpyType::mMemcpyCPU2CPU,
                              void *stream_ = nullptr, bool need_sync = false) const;
        virtual Status memset_zero(void *ptr, size_t byte_size, void *stream_, bool need_sync = false);
        /* free memory here */
        virtual Status release(void *ptr) const;

    private:
        Device device_;
    };
};