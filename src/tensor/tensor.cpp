#include <include/mini_llm/tensor/tensor.h>

namespace tensor
{
    Tensor::Tensor(base::DataType dtype, int dim0, bool need_alloc = false, void *ptr)
    {
        dtype_ = dtype;
        nb_.push_back(dim0 * base::data_type_sz(dtype));
        ne_.push_back(dim0);
        size_ = dim0;
        nbytes_ = size_ * base::data_type_sz(dtype);
        if (need_alloc)
        {
            base::Status status = _allocate();
        }
        else
        {
            _init_buffer(dtype, need_alloc, ptr);
        }
    }

    Tensor::Tensor(base::DataType dtype, int dim0, int dim1, bool need_alloc = false, void *ptr)
    {
        dtype_ = dtype;
        nb_.push_back(dim0 * base::data_type_sz(dtype));
        nb_.push_back(nb_[0] * dim1);
        ne_.push_back(dim0);
        ne_.push_back(dim1);
        size_ = dim0 * dim1;
        nbytes_ = size_ * base::data_type_sz(dtype);
        if (need_alloc)
        {
            base::Status status = _allocate();
        }
        else
        {
            _init_buffer(dtype, need_alloc, ptr);
        }
    }
    Tensor::Tensor(base::DataType dtype, int dim0, int dim1, int dim2, bool need_alloc = false, void *ptr)
    {
        dtype_ = dtype;
        nb_.push_back(dim0 * base::data_type_sz(dtype));
        nb_.push_back(nb_[0] * dim1);
        nb_.push_back(nb_[1] * dim2);
        ne_.push_back(dim0);
        ne_.push_back(dim1);
        ne_.push_back(dim2);
        size_ = dim0 * dim1 * dim2;
        nbytes_ = size_ * base::data_type_sz(dtype);
        if (need_alloc)
        {
            base::Status status = _allocate();
        }
        else
        {
            _init_buffer(dtype, need_alloc, ptr);
        }
    }
    Tensor::Tensor(base::DataType dtype, int dim0, int dim1, int dim2, int dim3, bool need_alloc = false, void *ptr)
    {
        dtype_ = dtype;
        nb_.push_back(dim0 * base::data_type_sz(dtype));
        nb_.push_back(nb_[0] * dim1);
        nb_.push_back(nb_[1] * dim2);
        nb_.push_back(nb_[2] * dim3);
        ne_.push_back(dim0);
        ne_.push_back(dim1);
        ne_.push_back(dim2);
        ne_.push_back(dim3);
        size_ = dim0 * dim1 * dim2 * dim3;
        nbytes_ = size_ * base::data_type_sz(dtype);

        if (need_alloc)
        {
            base::Status status = _allocate();
        }
        else
        {
            _init_buffer(dtype, need_alloc, ptr);
        }
    }
    base::Status Tensor::to_cpu()
    {
        if (this->buffer_ != nullptr)
        {
            if (this->device_->deviceType_ == base::DeviceType::mUnknown)
            {
                return base::Status(base::StatusCode::mRuntimeError, "The device type of the tensor is unknown.");
            }
            else if (this->device_->deviceType_ == base::DeviceType::mCPU)
            {

                return base::Status(base::StatusCode::mInvalidArgument, "Data Already in CPU");
            }
            else if (this->device_->deviceType_ == base::DeviceType::mCUDA)
            {
                auto cpu_buffer = std::make_shared<memory::Buffer>(nbytes_, g_cpuDevice, g_cpuDevice->allocator_);
                g_cpuDevice->allocator_->memcpy(buffer_->data(), cpu_buffer->data(),
                                                nbytes_, memory::MemcpyType::mMemcpyCUDA2CPU);
                this->buffer_ = cpu_buffer;
                this->device_ = g_cpuDevice;
                return base::Status(base::StatusCode::mSuccess, "");
            }
        }
        return base::Status(base::StatusCode::mRuntimeError, "no buffer init yet...");
    }
    base::Status Tensor::to_cuda(cudaStream_t stream = nullptr)
    {
        if (this->buffer_ != nullptr)
        {
            if (this->device_->deviceType_ == base::DeviceType::mUnknown)
            {
                return base::Status(base::StatusCode::mRuntimeError, "The device type of the tensor is unknown.");
            }
            else if (this->device_->deviceType_ == base::DeviceType::mCUDA)
            {

                return base::Status(base::StatusCode::mInvalidArgument, "Data Already in CUDA");
            }
            else if (this->device_->deviceType_ == base::DeviceType::mCPU)
            {
                auto gpu_buffer = std::make_shared<memory::Buffer>(nbytes_, g_cudaDevice, g_cudaDevice->allocator_);
                g_cpuDevice->allocator_->memcpy(buffer_->data(), gpu_buffer->data(),
                                                nbytes_, memory::MemcpyType::mMemcpyCPU2CUDA, stream);
                this->buffer_ = gpu_buffer;
                this->device_ = g_cudaDevice;
                return base::Status(base::StatusCode::mSuccess, "");
            }
        }
        return base::Status(base::StatusCode::mRuntimeError, "no buffer init yet...");
    }
    int32_t Tensor::get_dim(int32_t idx) const
    {
        return this->ne_.at(idx);
    }
    base::Status Tensor::reshape(const std::vector<int> *dims) {}
    int64_t Tensor::numel() const
    {
        int t = 1;
        for (auto &tmp : ne_)
        {
            t *= tmp;
        }
        return t;
    }

    base::Status Tensor::_allocate(base::DataType dtype)
    {
        if (this->device_ == nullptr)
        {
            // 默认cpu
            this->device_ = g_cpuDevice;
        }
        if (!this->buffer_)
        {
            // 找到device下的allocator，让它分配一个
            buffer_ = std::make_shared<memory::Buffer>(nbytes_, device_, device_->allocator_);
        }
    }

    base::Status Tensor::_init_buffer(base::DataType dtype, bool need_alloc, void *ptr)
    {
        if (!this->device_ && !need_alloc)
        {
            std::shared_ptr<memory::Buffer> buffer = std::make_shared<memory::Buffer>(nbytes_, device_, device_->allocator_, ptr);
            this->buffer_ = buffer;
        }
        else
        {
            _allocate(dtype);
        }
    }

};