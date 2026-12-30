#include <mini_llm/memory/allocator.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef MINI_LLM_USE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace memory
{
    namespace
    {
        size_t next_pow2(size_t n)
        {
            if (n <= 1)
                return 1;
            size_t p = 1;
            while (p < n)
                p <<= 1;
            return p;
        }
        base::Device *cpu_device()
        {
            return g_cpuDevice != nullptr ? g_cpuDevice : &base::Device::device(base::DeviceType::mCPU);
        }
        base::Device *cuda_device()
        {
            return g_cudaDevice != nullptr ? g_cudaDevice : &base::Device::device(base::DeviceType::mCUDA);
        }
        struct BufferDeleter
        {
            Allocator *allocator;
            void operator()(Buffer *buffer) const
            {
                if (allocator != nullptr && buffer != nullptr)
                    allocator->deallocate(buffer->data());
                delete buffer;
            }
        };

        std::shared_ptr<Buffer> make_view(Allocator *allocator, void *ptr, size_t nbytes,
                                          base::Device *device)
        {
            Buffer *raw = new Buffer(ptr, nbytes, device);
            try
            {
                return std::shared_ptr<Buffer>(raw, BufferDeleter{allocator});
            }
            catch (...)
            {
                delete raw;
                throw;
            }
        }
    }

    size_t Allocator::round_up(size_t nbytes) const
    {
        size_t aligned = (nbytes + alignment_ - 1) / alignment_ * alignment_;
        return next_pow2(aligned);
    }

    base::Status Allocator::memcpy(const void *src, void *dst, size_t nbytes,
                                   MemcpyType cpy_type,
                                   void *stream, bool need_sync) const
    {
        if (src == nullptr || dst == nullptr)
            return base::Status(base::StatusCode::mInvalidArgument, "memcpy: null pointer");
        if (nbytes == 0)
            return base::Status(base::StatusCode::mSuccess);

#ifdef MINI_LLM_USE_CUDA
        auto s = reinterpret_cast<cudaStream_t>(stream);
#else
        (void)stream;
#endif

        switch (cpy_type)
        {
        case MemcpyType::mMemcpyCPU2CPU:
            std::memcpy(dst, src, nbytes);
            break;
#ifdef MINI_LLM_USE_CUDA
        case MemcpyType::mMemcpyCPU2CUDA:
            if (s != nullptr)
                cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, s);
            else
                cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice);
            break;
        case MemcpyType::mMemcpyCUDA2CPU:
            if (s != nullptr)
                cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToHost, s);
            else
                cudaMemcpy(dst, src, nbytes, cudaMemcpyDeviceToHost);
            break;
        case MemcpyType::mMemcpyCUDA2CUDA:
            if (s != nullptr)
                cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, s);
            else
                cudaMemcpy(dst, src, nbytes, cudaMemcpyDeviceToDevice);
            break;
#else
        case MemcpyType::mMemcpyCPU2CUDA:
        case MemcpyType::mMemcpyCUDA2CPU:
        case MemcpyType::mMemcpyCUDA2CUDA:
            return base::Status(base::StatusCode::mUnsupported, "CUDA is not enabled");
#endif
        }
#ifdef MINI_LLM_USE_CUDA
        if (need_sync)
            cudaDeviceSynchronize();
#else
        (void)need_sync;
#endif
        return base::Status(base::StatusCode::mSuccess);
    }
    base::Status Allocator::memset_zero(void *ptr, size_t nbytes, void *stream, bool need_sync)
    {

        if (ptr == nullptr)
            return base::Status(base::StatusCode::mInvalidArgument, "memset_zero: null pointer");
        (void)stream;
        (void)need_sync;
        /* Base implementation is for host memory. */
        std::memset(ptr, 0, nbytes);
        return base::Status(base::StatusCode::mSuccess);
    }

    /* ----------------------------- CPU ----------------------------- */
    BaseCPUAllocator::BaseCPUAllocator()
    {
        device_ = cpu_device();
    }

    BaseCPUAllocator::~BaseCPUAllocator()
    {
        for (auto &bucket : buffers_map_)
        {
            for (auto &entry : bucket.second)
                std::free(entry.ptr);
        }
        buffers_map_.clear();
    }

    base::Status BaseCPUAllocator::release(void *ptr)
    {
        if (ptr == nullptr)
            return base::Status(base::StatusCode::mInvalidArgument, "release: null pointer");
        if (buffers_map_.empty())
            return base::Status(base::StatusCode::mRuntimeError);
        for (auto it = buffers_map_.begin(); it != buffers_map_.end(); ++it)
        {
            auto &entries = it->second;
            for (auto eit = entries.begin(); eit != entries.end(); ++eit)
            {
                if (eit->ptr == ptr)
                {
                    if (eit->use_cnt != 0)
                        return base::Status(base::StatusCode::mRuntimeError,
                                            "release: block is still in use");
                    std::free(eit->ptr);
                    entries.erase(eit);
                    if (entries.empty())
                        buffers_map_.erase(it);
                    return base::Status(base::StatusCode::mSuccess);
                }
            }
        }
        return base::Status(base::StatusCode::mInvalidArgument, "release: unknown pointer");
    }

    base::Status BaseCPUAllocator::allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer)
    {
        if (nbytes == 0)
            return base::Status(base::StatusCode::mInvalidArgument, "allocate: zero bytes");
        const size_t bucket = round_up(nbytes);
        for (auto &entry : buffers_map_[bucket])
        {
            if (entry.use_cnt == 0)
            {
                entry.use_cnt = 1;
                buffer = make_view(this, entry.ptr, nbytes, cpu_device());
                return base::Status(base::StatusCode::mSuccess);
            }
        }

        void *ptr = std::aligned_alloc(alignment_, bucket);
        if (ptr == nullptr)
            return base::Status(base::StatusCode::mOutOfMemory, "CPU allocation failed");

        buffers_map_[bucket].push_back(CacheEntry{ptr, bucket, 1});
        buffer = make_view(this, ptr, nbytes, cpu_device());
        return base::Status(base::StatusCode::mSuccess);
    }
    base::Status BaseCPUAllocator::deallocate(void *ptr)
    {
        if (ptr == nullptr)
            return base::Status(base::StatusCode::mInvalidArgument, "deallocate: null pointer");
        if (buffers_map_.empty())
            return base::Status(base::StatusCode::mRuntimeError);
        for (auto &bucket : buffers_map_)
        {
            for (auto &entry : bucket.second)
            {
                if (entry.ptr == ptr)
                {
                    if (entry.use_cnt > 0)
                        --entry.use_cnt;
                    return base::Status(base::StatusCode::mSuccess);
                }
            }
        }
        return base::Status(base::StatusCode::mInvalidArgument, "deallocate: unknown pointer");
    }

    /* ----------------------------- CUDA ----------------------------- */
    BaseCUDAAllocator::BaseCUDAAllocator()
    {
        device_ = cuda_device();
    }

    BaseCUDAAllocator::~BaseCUDAAllocator()
    {
#ifdef MINI_LLM_USE_CUDA
        for (auto &bucket : buffers_map_)
        {
            for (auto &entry : bucket.second)
                cudaFree(entry.ptr);
        }
#endif
        buffers_map_.clear();
    }
    base::Status BaseCUDAAllocator::release(void *ptr)
    {
#ifndef MINI_LLM_USE_CUDA
        (void)ptr;
        return base::Status(base::StatusCode::mUnsupported, "CUDA is not enabled");
#else
        if (ptr == nullptr)
            return base::Status(base::StatusCode::mInvalidArgument, "release: null pointer");
        for (auto it = buffers_map_.begin(); it != buffers_map_.end(); ++it)
        {
            auto &entries = it->second;
            for (auto eit = entries.begin(); eit != entries.end(); ++eit)
            {
                if (eit->ptr == ptr)
                {
                    if (eit->use_cnt != 0)
                        return base::Status(base::StatusCode::mRuntimeError,
                                            "release: block is still in use");
                    cudaFree(eit->ptr);
                    entries.erase(eit);
                    if (entries.empty())
                        buffers_map_.erase(it);
                    return base::Status(base::StatusCode::mSuccess);
                }
            }
        }
        return base::Status(base::StatusCode::mInvalidArgument, "release: unknown pointer");
#endif
    }

    base::Status BaseCUDAAllocator::deallocate(void *ptr)
    {
        if (ptr == nullptr)
            return base::Status(base::StatusCode::mInvalidArgument, "deallocate: null pointer");
        for (auto &bucket : buffers_map_)
        {
            for (auto &entry : bucket.second)
            {
                if (entry.ptr == ptr)
                {
                    if (entry.use_cnt > 0)
                        --entry.use_cnt;
                    return base::Status(base::StatusCode::mSuccess);
                }
            }
        }
        return base::Status(base::StatusCode::mInvalidArgument, "deallocate: unknown pointer");
    }

    base::Status BaseCUDAAllocator::allocate(size_t nbytes, std::shared_ptr<Buffer> &buffer)
    {

#ifndef MINI_LLM_USE_CUDA
        (void)nbytes;
        (void)buffer;
        return base::Status(base::StatusCode::mUnsupported, "CUDA is not enabled");
#else
        if (nbytes == 0)
            return base::Status(base::StatusCode::mInvalidArgument, "allocate: zero bytes");

        const size_t bucket = round_up(nbytes);
        for (auto &entry : buffers_map_[bucket])
        {
            if (entry.use_cnt == 0)
            {
                entry.use_cnt = 1;
                buffer = make_view(this, entry.ptr, nbytes, cuda_device());
                return base::Status(base::StatusCode::mSuccess);
            }
        }

        void *ptr = nullptr;
        const cudaError_t err = cudaMalloc(&ptr, bucket);
        if (err != cudaSuccess)
        {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "CUDA allocation failed for %zu bytes: %s", bucket, cudaGetErrorString(err));
            return base::Status(base::StatusCode::mOutOfMemory, msg);
        }
        buffers_map_[bucket].push_back(CacheEntry{ptr, bucket, 1});
        buffer = make_view(this, ptr, nbytes, cuda_device());
        return base::Status(base::StatusCode::mSuccess);
#endif
    }

    /* ---------------------------- factory ---------------------------- */
    std::shared_ptr<BaseCPUAllocator> BaseCPUAllocatorFactory::get_instance()
    {
        static std::shared_ptr<BaseCPUAllocator> instance = std::make_shared<BaseCPUAllocator>();
        return instance;
    }

    std::shared_ptr<BaseCUDAAllocator> BaseCUDAAllocatorFactory::get_instance()
    {
        static std::shared_ptr<BaseCUDAAllocator> instance = std::make_shared<BaseCUDAAllocator>();
        return instance;
    }
} // namespace mini_llm
