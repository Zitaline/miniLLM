#pragma once

#include <memory>
#include <map>
#include <vector>
#include <cstddef>

#include <mini_llm/base/device_type.h>
#include <mini_llm/base/status.h>
#include <mini_llm/memory/buffer.h>
namespace memory
{

    class Allocator : public base::NoCopyable
    {
    public:
        virtual ~Allocator() = default;
        Allocator() : device_(&base::Device::device(base::DeviceType::mUnknown)) {}

        // virtual Status allocate(size_t bytes, std::shared_ptr<Buffer> &buffer) = 0;
        /* alloc memory only if there's no available */
        virtual base::Status allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer) = 0;
        /* dealloc memory not free memory, cnt-- */
        virtual base::Status deallocate(void *ptr) = 0;
        /* free memory here */
        virtual base::Status release(void *ptr) = 0;

        /* copy data from sp to dp, make sure to free the ptr if not used */
        virtual base::Status memcpy(const void *sp, void *dp, size_t nbytes,
                                    MemcpyType cpyType = MemcpyType::mMemcpyCPU2CPU,
                                    void *stream = nullptr, bool need_sync = false) const;
        virtual base::Status memset_zero(void *ptr, size_t byte_size, void *stream_, bool need_sync = false);
        base::Device *device() const { return device_; }

    protected:
        size_t round_up(size_t nbytes) const;
        struct CacheEntry
        {
            void *ptr = nullptr;
            size_t block_size = 0;
            size_t use_cnt = 0;
        };
        mutable std::map<size_t, std::vector<CacheEntry>> buffers_map_;
        size_t alignment_ = 64;
        base::Device *device_ = nullptr;
    };

    class BaseCPUAllocator : public Allocator
    {
    public:
        BaseCPUAllocator();
        ~BaseCPUAllocator() override;
        base::Status allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer) override;
        base::Status deallocate(void *ptr) override;
        base::Status release(void *ptr) override;
    };

    class BaseCUDAAllocator : public Allocator
    {
    public:
        BaseCUDAAllocator();
        ~BaseCUDAAllocator() override;
        base::Status allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer) override;
        base::Status deallocate(void *ptr) override;
        base::Status release(void *ptr) override;
    };

    class BaseCPUAllocatorFactory
    {
    public:
        static std::shared_ptr<BaseCPUAllocator> get_instance();
    };

    class BaseCUDAAllocatorFactory
    {
    public:
        static std::shared_ptr<BaseCUDAAllocator> get_instance();
    };
};