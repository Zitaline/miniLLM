#include <mini_llm/tensor/tensor.h>
#include <utility>
#include <mini_llm/memory/allocator.h>

namespace tensor
{
    namespace
    {
        base::Device *default_device()
        {
            return g_cpuDevice != nullptr ? g_cpuDevice : &base::Device::device(base::DeviceType::mCPU);
        }

        base::Device *cuda_device()
        {
            return g_cudaDevice != nullptr ? g_cudaDevice : &base::Device::device(base::DeviceType::mCUDA);
        }

        /* Fills nb_ (byte strides) and ne_ from dims, returns the element count. */
        size_t fill_strides(const std::vector<int> &dims, size_t elem_sz,
                            std::vector<int> &nb, std::vector<int> &ne)
        {
            nb.clear();
            ne = dims;
            nb.reserve(dims.size());
            size_t numel = 1;
            for (size_t i = 0; i < dims.size(); ++i)
            {
                nb.push_back(static_cast<int>((numel * elem_sz)));
                numel *= static_cast<size_t>(dims[i] >= 0 ? dims[i] : 0);
            }
            return numel;
        }

        base::Status check_dims(const std::vector<int> &dims)
        {
            if (dims.empty())
                return base::Status(base::StatusCode::mInvalidArgument, "tensor dims must not be empty");
            for (int d : dims)
            {
                if (d < 0)
                    return base::Status(base::StatusCode::mInvalidArgument, "tensor dim must be non-negative");
            }
            return base::Status(base::StatusCode::mSuccess);
        }

        std::shared_ptr<memory::Allocator> allocator_for(base::Device *device)
        {
            if (device != nullptr && device->type() == base::DeviceType::mCUDA)
                return memory::BaseCUDAAllocatorFactory::get_instance();
            return memory::BaseCPUAllocatorFactory::get_instance();
        }
    }

    Tensor::Tensor(base::DataType dtype, int d0, bool need_alloc, void *ptr)
    {
        dtype_ = dtype;
        size_ = fill_strides({d0}, base::data_type_sz(dtype), nb_, ne_);
        nbytes_ = size_ * base::data_type_sz(dtype);
        _init_buffer(need_alloc, ptr);
    }

    Tensor::Tensor(base::DataType dtype, int d0, int d1, bool need_alloc, void *ptr)
    {
        dtype_ = dtype;
        size_ = fill_strides({d0, d1}, base::data_type_sz(dtype), nb_, ne_);
        nbytes_ = size_ * base::data_type_sz(dtype);
        _init_buffer(need_alloc, ptr);
    }
    Tensor::Tensor(base::DataType dtype, int d0, int d1, int d2, bool need_alloc, void *ptr)
    {
        dtype_ = dtype;
        size_ = fill_strides({d0, d1, d2}, base::data_type_sz(dtype), nb_, ne_);
        nbytes_ = size_ * base::data_type_sz(dtype);
        _init_buffer(need_alloc, ptr);
    }
    Tensor::Tensor(base::DataType dtype, int d0, int d1, int d2, int d3, bool need_alloc, void *ptr)
    {
        dtype_ = dtype;
        size_ = fill_strides({d0, d1, d2, d3}, base::data_type_sz(dtype), nb_, ne_);
        nbytes_ = size_ * base::data_type_sz(dtype);
        _init_buffer(need_alloc, ptr);
    }

    base::Status Tensor::to_cpu()
    {

        if (buffer_ == nullptr)
            return base::Status(base::StatusCode::mRuntimeError, "no buffer init yet...");
        if (device_ == nullptr || device_->type() == base::DeviceType::mUnknown)
            return base::Status(base::StatusCode::mRuntimeError, "The device type of the tensor is unknown.");
        if (device_->type() == base::DeviceType::mCPU)
            return base::Status(base::StatusCode::mInvalidArgument, "Data Already in CPU");

        base::Device *cpu_device = default_device();
        std::shared_ptr<memory::Allocator> allocator = memory::BaseCPUAllocatorFactory::get_instance();
        std::shared_ptr<memory::Buffer> cpu_buffer;
        base::Status st = allocator->allocate(nbytes_, cpu_buffer);
        if (!st.ok())
            return st;
        st = allocator->memcpy(buffer_->data(), cpu_buffer->data(), nbytes_, memory::MemcpyType::mMemcpyCUDA2CPU);
        if (!st.ok())
            return st;
        buffer_ = std::move(cpu_buffer);
        device_ = cpu_device;
        return base::Status(base::StatusCode::mSuccess);
    }

    base::Status Tensor::to_cuda(cudaStream_t stream)
    {
        if (buffer_ == nullptr)
            return base::Status(base::StatusCode::mRuntimeError, "no buffer init yet...");
        if (device_ == nullptr || device_->type() == base::DeviceType::mUnknown)
            return base::Status(base::StatusCode::mRuntimeError, "The device type of the tensor is unknown.");
        if (device_->type() == base::DeviceType::mCUDA)
            return base::Status(base::StatusCode::mInvalidArgument, "Data Already in CUDA");

        base::Device *dev = cuda_device();
        std::shared_ptr<memory::Allocator> allocator = memory::BaseCUDAAllocatorFactory::get_instance();
        std::shared_ptr<memory::Buffer> gpu_buffer;
        base::Status st = allocator->allocate(nbytes_, gpu_buffer);
        if (!st.ok())
            return st;
        st = allocator->memcpy(buffer_->data(), gpu_buffer->data(), nbytes_,
                               memory::MemcpyType::mMemcpyCPU2CUDA, stream);
        if (!st.ok())
            return st;
        buffer_ = std::move(gpu_buffer);
        device_ = dev;
        return base::Status(base::StatusCode::mSuccess);
    }

    int32_t Tensor::get_dim(int32_t idx) const
    {
        if (idx < 0 || idx >= static_cast<int32_t>(ne_.size()))
            return -1;
        return ne_[static_cast<size_t>(idx)];
    }
    int64_t Tensor::numel() const
    {
        if (ne_.empty())
            return 0;
        int64_t t = 1;
        for (int tmp : ne_)
            t *= tmp;
        return t;
    }

    base::Status Tensor::reshape(std::vector<int> dims)
    {
        base::Status st = check_dims(dims);
        if (!st.ok())
            return st;
        size_t numel = 1;
        for (int d : dims)
            numel *= static_cast<size_t>(d);
        if (numel != size_)
            return base::Status(base::StatusCode::mInvalidArgument, "reshape changes element count");
        size_ = fill_strides(dims, base::data_type_sz(dtype_), nb_, ne_);
        return base::Status(base::StatusCode::mSuccess);
    }

    base::Status Tensor::view(const std::vector<int> &dims)
    {
        return reshape(dims);
    }

    base::Status Tensor::_allocate()
    {
        if (device_ == nullptr)
            device_ = default_device();
        if (buffer_ != nullptr)
            return base::Status(base::StatusCode::mSuccess);
        return allocator_for(device_)->allocate(nbytes_, buffer_);
    }

    base::Status Tensor::_init_buffer(bool need_alloc, void *ptr)
    {
        if (ptr != nullptr)
        {
            /* Wrap caller-owned memory; the buffer never frees it. */
            device_ = default_device();
            buffer_ = std::make_shared<memory::Buffer>(ptr, nbytes_, device_, true);
            return base::Status(base::StatusCode::mSuccess);
        }
        if (!need_alloc)
            return base::Status(base::StatusCode::mInvalidArgument,
                                "tensor has neither need_alloc nor external data");
        return _allocate();
    }

};