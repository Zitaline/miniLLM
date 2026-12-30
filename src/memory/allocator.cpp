#include <include/mini_llm/memory/allocator.h>
#include <include/mini_llm/memory/buffer.h>
#include <cuda_runtime_api.h>

#define ALIGNMENT 4

namespace memory
{
    base::Status Allocator::memcpy(const void *sp, const void *dp, size_t nbytes,
                                   MemcpyType cpyType = MemcpyType::mMemcpyCPU2CPU,
                                   void *stream = nullptr, bool need_sync = false) const
    {
        CHECK_NE(sp, nullptr);
        CHECK_NE(dp, nullptr);
        if (!nbytes)
            return base::Status(StatusCode::mRuntimeError);
        if (stream)
            cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
        if (cpyType == MemcpyType::mMemcpyCPU2CPU)
        {
            std::memcpy(dp, sp, nbytes);
        }
        else if (cpyType == MemcpyType::mMemcpyCPU2CUDA)
        {
            if (!stream_)
                cudaMemcpy(dp, sp, nbytes, cudaMemcpyHostToDevice);
            else
                cudaMemcpyAsync(dp, sp, nbytes, cudaMemcpyHostToDevice, stream_);
        }
        else if (cpyType == MemcpyType::mMemcpyCUDA2CPU)
        {
            if (!stream_)
                cudaMemcpy(dp, sp, nbytes, cudaMemcpyDeviceToHost);
            else
                cudaMemcpyAsync(dp, sp, nbytes, cudaMemcpyDeviceToHost, stream_);
        }
        else if (cpyType == MemcpyType::mMemcpyCUDA2CUDA)
        {

            if (!stream_)
                cudaMemcpy(dp, sp, nbytes, cudaMemcpyDeviceToDevice);
            else
                cudaMemcpyAsync(dp, sp, nbytes, cudaMemcpyDeviceToDevice, stream_);
        }
        if (need_sync)
            cudaDeviceSynchronize();
        return base::Status(base::StatusCode::mSuccess);
    }
    base::Status Allocator::memset_zero(void *ptr, size_t nbytes, void *stream, bool need_sync = false)
    {
        if (device_.deviceType == base::DeviceType::mCPU)
        {
            std::memset(ptr, 0, nbytes);
        }
        else if (device_.deviceType == base::DeviceType::mCUDA)
        {
            if (stream_)
            {
                cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
                cudaMemsetAsync(ptr, 0, nbytes, stream_);
            }
            else
            {
                cudaMemset(ptr, 0, nbytes);
            }
            if (need_sync)
                cudaDeviceSynchronize();
        }
        return base::Status(base::StatusCode::mSuccess);
    }

    class BaseCPUAlloctor : public Allocator
    {
    public:
        explicit BaseCPUAlloctor();
        ~BaseCPUAlloctor()
        {
            for (auto &it : buffers_map_)
            {
                auto &bs = it->second;
                ~bs();
            }
            buffers_map_.clear();
        }
        base::Status allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer_)
        {
            size_t alloc_sz = nbytes + (ALIGNMENT - nbytes % ALIGNMENT);
            // if there's some memory alloc before now avaible, try use it
            for (auto &it : buffers_map_)
            {
                // TODO: huge memory goes to heap
                // TODO: use bitmap
                if (it->first >= alloc_sz && it->first <= alloc_sz + 8) // make sure not too big
                {
                    if (buffer_ != nullptr)
                        return base::Status(base::StatusCode::mSuccess);
                    auto &bs = it->second;
                    for (int i = 0; i < bs.size(); i++)
                    {
                        if (bs[i].cnt == 0)
                        {
                            buffer_ = bs[i];
                            break;
                        }
                    }
                }
            }
            if (buffer_ != nullptr)
                return base::Status(base::StatusCode::mSuccess);
            // if there's no avaible memory, alloc
            void *d = malloc(alloc_sz);
            buffer_ = std::make_shared<Buffer>(d, alloc_sz, device_, this);
            buffers_map_.emplace_back(ptr, byte_size, true);
            return base::Status(base::StatusCode::mSuccess);
        }
        base::Status deallocate(void *ptr) const
        {
            if (!ptr)
                return base::Status(base::StatusCode::mRuntimeError);
            if (buffers_map_.empty())
                return base::Status(base::StatusCode::mRuntimeError);
            for (auto &it : buffers_map_)
            {
                auto &bs = it->second;
                for (int i = 0; i < bs.size(); i++)
                {
                    if (bs[i].data_ == ptr)
                    {
                        bs[i].cnt--;
                    }
                }
            }
            return base::Status(base::StatusCode::mSuccess);
        }
        base::Status release(void *ptr) const
        {
            if (!ptr)
                return base::Status(base::StatusCode::mRuntimeError);
            if (buffers_map_.empty())
                return base::Status(base::StatusCode::mRuntimeError);
            for (auto &it : buffers_map_)
            {
                auto &bs = it->second;
                for (int i = 0; i < bs.size(); i++)
                {
                    if (bs[i].data_ == ptr)
                    {
                        free(bs[i].data_);
                        bs[i].allocator_ = nullptr;
                        std::swap(bs[i], bs.back());
                        bs.pop_back();
                    }
                }
            }
        }

    private:
        base::Device device_;
        mutable std::map<int, std::vector<Buffer>> buffers_map_;
    };

    class BaseCUDAAlloctor : public Allocator
    {
    public:
        ~BaseCPUAlloctor()
        {
            for (auto &it : buffers_map_)
            {
                auto &bs = it->second;
                ~bs();
            }
            buffers_map_.clear();
        }
        explicit BaseCUDAAlloctor();
        base::Status allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer_) const
        {
            size_t alloc_sz = nbytes + (ALIGNMENT - nbytes % ALIGNMENT);
            // if there's some memory alloc before now avaible, try use it
            for (auto &it : buffers_map_)
            {
                // TODO: huge memory goes to heap
                // TODO: use bitmap
                if (it->first >= alloc_sz && it->first <= alloc_sz + 8) // make sure not too big
                {
                    if (buffer_ != nullptr)
                        return base::Status(base::StatusCode::mSuccess);
                    auto &bs = it->second;
                    for (int i = 0; i < bs.size(); i++)
                    {
                        if (bs[i].cnt == 0)
                        {
                            buffer_ = bs[i];
                            break;
                        }
                    }
                }
            }
            if (buffer_ != nullptr)
                return base::Status(base::StatusCode::mSuccess);
            // if there's no avaible memory, alloc
            cudaError_t cudaState = cudaGetDevice(&id);
            void *d;
            cudaState = cudaMalloc(&d, alloc_sz);
            if (cudaState != cudaSuccess)
            {
                char buf[256];
                snprintf(buf, 256,
                         "Error: CUDA error when allocating %lu MB memory! maybe there's no enough memory "
                         "left on  device.",
                         byte_size >> 20);
                return base::Status(base::StatusCode::mRuntimeError, buf);
            }
            buffer_ = std::make_shared<Buffer>(d, alloc_sz, device_, this);
            buffers_map_.emplace_back(ptr, byte_size, true);
            return base::Status(base::StatusCode::mSuccess);
        }
        base::Status deallocate(void *ptr) const
        {
            if (!ptr)
                return base::Status(base::StatusCode::mRuntimeError);
            if (buffers_map_.empty())
                return base::Status(base::StatusCode::mRuntimeError);
            for (auto &it : buffers_map_)
            {
                auto &bs = it->second;
                for (int i = 0; i < bs.size(); i++)
                {
                    if (bs[i].data_ == ptr)
                    {
                        bs[i].cnt--;
                    }
                }
            }
            return base::Status(base::StatusCode::mSuccess);
        }
        base::Status release(void *ptr) const
        {
            if (!ptr)
                return base::Status(base::StatusCode::mRuntimeError);
            if (buffers_map_.empty())
                return base::Status(base::StatusCode::mRuntimeError);
            for (auto &it : buffers_map_)
            {
                auto &bs = it->second;
                for (int i = 0; i < bs.size(); i++)
                {
                    if (bs[i].data_ == ptr)
                    {
                        cudaFree(bs[i].data_);
                        bs[i].allocator_ = nullptr;
                        std::swap(bs[i], bs.back());
                        bs.pop_back();
                    }
                }
            }
        }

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
        static base::Status get_instance(base::DeviceType device_type, std::shared_ptr<Allocator> &allocator_)
        {
            if (device_type == base::DeviceType::mCPU)
            {
                allocator_ = BaseCPUAllocatorFactory::get_instance();
                return base::Status(base::StatusCode::mSuccess);
            }
            else if (device_type == base::DeviceType::mCUDA)
            {
                allocator_ = BaseCUDAAllocatorFactory::get_instance();
                return base::Status(base::StatusCode::mSuccess);
            }
            else
            {
                allocator_ = nullptr;
                return base::Status(base::StatusCode::mRuntimeError, "Device Type not Implement yet...");
            }
        }
    };
} // namespace mini_llm
