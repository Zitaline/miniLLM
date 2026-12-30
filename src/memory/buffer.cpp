#include <mini_llm/memory/buffer.h>
#include <mini_llm/memory/allocator.h>

namespace memory
{
    base::Status Buffer::copy_from(const Buffer &src, Allocator *allocator) const
    {
        if (allocator == nullptr)
        {
            return base::Status(base::StatusCode::mRuntimeError, "Buffer::copy_from: null allocator");
        }
        if (data_ == nullptr && src.data() == nullptr)
        {
            return base::Status(base::StatusCode::mInvalidArgument, "Buffer::copy_from: null data");
        }
        if (src.nbytes() != nbytes_)
        {
            return base::Status(base::StatusCode::mInvalidArgument, "Buffer::copy_from: size mismatch");
        }
        MemcpyType type = MemcpyType::mMemcpyCPU2CPU;
        const base::DeviceType from = src.device_ != nullptr ? src.device_->type() : base::DeviceType::mUnknown;
        const base::DeviceType to = device_ != nullptr ? device_->type() : base::DeviceType::mUnknown;
        if (from == base::DeviceType::mCUDA && to == base::DeviceType::mCPU)
        {
            type = MemcpyType::mMemcpyCUDA2CPU;
        }
        else if (from == base::DeviceType::mCPU && to == base::DeviceType::mCUDA)
        {
            type = MemcpyType::mMemcpyCPU2CUDA;
        }
        else if (from == base::DeviceType::mCUDA && to == base::DeviceType::mCUDA)
        {
            type = MemcpyType::mMemcpyCUDA2CUDA;
        }
        return allocator->memcpy(src.data(), data_, nbytes_, type);
    }
};