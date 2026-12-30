#pragma once

#include <base/status.h>
#include <buffer.h>
#include <memory>
#include <map>
#include <vector>

namespace memory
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
        virtual ~Allocator();
        Allocator();
        // virtual ~Allocator() = default;
        // virtual Status allocate(size_t bytes, std::shared_ptr<Buffer> &buffer) = 0;
        /* alloc memory only if there's no available */
        virtual base::Status allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer_) = 0;
        /* dealloc memory not free memory, cnt-- */
        virtual base::Status deallocate(void *ptr) const = 0;
        /* copy data from sp to dp, make sure to free the ptr if not used */
        virtual base::Status memcpy(const void *sp, const void *dp, size_t bytes,
                                    MemcpyType cpyType = MemcpyType::mMemcpyCPU2CPU,
                                    void *stream_ = nullptr, bool need_sync = false) const;
        virtual base::Status memset_zero(void *ptr, size_t byte_size, void *stream_, bool need_sync = false);
        /* free memory here */
        virtual base::Status release(void *ptr) const;

    private:
        base::Device device_;
    };

    class BaseCPUAllocator : public Allocator
    {
    public:
        BaseCPUAllocator();
        ~BaseCPUAllocator();
        base::Status allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer_) {}
        base::Status deallocate(void *ptr) const {}
        base::Status release(void *ptr) const {}

    private:
        base::Device device_;
        mutable std::map<int, std::vector<Buffer>> buffers_map_;
    };

    class BaseCUDAAllocator : public Allocator
    {
    public:
        ~BaseCUDAAllocator();
        BaseCUDAAllocator();
        base::Status allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer_) const {}
        base::Status deallocate(void *ptr) const {}
        base::Status release(void *ptr) const {}

    private:
        base::Device device_;
        // mutable std::map<int, size_t> no_busy_cnt_;
        // mutable std::map<int, std::vector<Buffer>> big_buffers_map_;
        // mutable std::map<int, std::vector<Buffer>> small_buffers_map_;
        mutable std::map<int, std::vector<Buffer>> buffers_map_;
    };

    class BaseCPUAllocatorFactory
    {
    public:
        static std::shared_ptr<BaseCPUAllocator> get_instance()
        {
            if (instance_ == nullptr)
                instance_ = std::make_shared<BaseCPUAllocator>();
            return instance_;
        }

    private:
        static std::shared_ptr<BaseCPUAllocator> instance_;
    };
    class BaseCUDAAllocatorFactory
    {
    public:
        static std::shared_ptr<BaseCUDAAllocator> get_instance()
        {
            if (instance_ == nullptr)
                instance_ = std::make_shared<BaseCUDAAllocator>();
            return instance_;
        }

    private:
        static std::shared_ptr<BaseCUDAAllocator> instance_;
    };
};