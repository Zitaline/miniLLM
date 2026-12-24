#include <include/mini_llm/memory/allocator.h>
#include <include/mini_llm/memory/buffer.h>

#define ALIGNMENT 4

namespace mini_llm
{
    class BaseCPUAlloctor : public Allocator
    {
    public:
        explicit BaseCPUAlloctor();
        Status allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer_)
        {
            size_t alloc_sz = nbytes + (ALIGNMENT - nbytes % ALIGNMENT);
            void *d = malloc(alloc_sz);
            buffer_ = std::make_shared<Buffer>(d, alloc_sz, device_, this);
            return Status(StatusCode::mSuccess);
        }
        Status deallocate(void *ptr) const = 0;

    private:
        Device device_;
        mutable std::map<int, std::vector<Buffer>> buffers_map_;
    };

    class BaseCUDAAlloctor : public Allocator
    {
    public:
        explicit BaseCUDAAlloctor();
        Status allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer_) const;
        Status deallocate(void *ptr) const = 0;

    private:
        Device device;
        mutable std::map<int, size_t> no_busy_cnt_;
        mutable std::map<int, std::vector<Buffer>> big_buffers_map_;
        mutable std::map<int, std::vector<Buffer>> small_buffers_map_;
    };

    class BaseCPUAllocatorFactory
    {
    public:
        static std::shared_ptr<BaseCPUAlloctor> get_instance()
        {
            if (instance_ == nullptr)
                instance_ = std::make_shared<BaseCPUAlloctor>();
            return instance_;
        }

    private:
        static std::shared_ptr<BaseCPUAlloctor> instance_;
    };

    class BaseCUDAAllocatorFactory
    {
    public:
        static std::shared_ptr<BaseCUDAAlloctor> get_instance()
        {
            if (instance_ == nullptr)
                instance_ = std::make_shared<BaseCUDAAlloctor>();
            return instance_;
        }

    private:
        static std::shared_ptr<BaseCUDAAlloctor> instance_;
    };

    class BaseDeviceAlloctorFactory
    {
    public:
        static Status get_instance(DeviceType device_type, std::shared_ptr<Allocator> &allocator_)
        {
            if (device_type == DeviceType::mCPU)
            {
                allocator_ = BaseCPUAllocatorFactory::get_instance();
                return Status(StatusCode::mSuccess);
            }
            else if (device_type == DeviceType::mCUDA)
            {
                allocator_ = BaseCUDAAllocatorFactory::get_instance();
                return Status(StatusCode::mSuccess);
            }
            else
            {
                allocator_ = nullptr;
                return Status(StatusCode::mRuntimeError, "Device Type not Implement yet...");
            }
        }
    };
} // namespace mini_llm
