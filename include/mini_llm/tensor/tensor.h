#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include <mini_llm/base/data_type.h>
#include <mini_llm/base/device_type.h>
#include <mini_llm/base/status.h>
#include <mini_llm/memory/buffer.h>

#ifdef MINI_LLM_USE_CUDA
#include <cuda_runtime_api.h>
#else
#ifndef MINI_LLM_CUDA_STREAM_T_DEFINED
#define MINI_LLM_CUDA_STREAM_T_DEFINED
using cudaStream_t = void *;
#endif
#endif

namespace tensor
{
    class Tensor // tensor is held by
    {
    public:
        Tensor() = default;
        Tensor(base::DataType dtype, int d0, bool need_alloc = false, void *ptr = nullptr);
        Tensor(base::DataType dtype, int d0, int d1, bool need_alloc = false, void *ptr = nullptr);
        Tensor(base::DataType dtype, int d0, int d1, int d2, bool need_alloc = false, void *ptr = nullptr);
        Tensor(base::DataType dtype, int d0, int d1, int d2, int d3, bool need_alloc = false, void *ptr = nullptr);
        base::Status to_cpu();
        base::Status to_cuda(cudaStream_t stream = nullptr);
        base::Status reshape(std::vector<int> dims);     // non-contiguous, because new buffer here
        base::Status view(const std::vector<int> &dims); // contiguous, because no new buffer here
        int64_t numel() const;
        int32_t get_dim(int32_t idx) const;
        std::vector<int> get_dims() const { return ne_; }
        std::vector<int> strides() const { return nb_; }
        bool is_cuda() const { return device_ != nullptr && device_->type() == base::DeviceType::mCUDA; }
        bool _is_empty() const { return ne_.empty() || size_ == 0; }
        base::DataType dtype() const { return dtype_; }
        base::Device *device() const { return device_; }
        size_t nbytes() const { return nbytes_; }
        const std::shared_ptr<memory::Buffer> &buffer() const { return buffer_; }

        template <typename T>
        T *_data() const { return static_cast<T *>(buffer_ ? buffer_->data() : nullptr); }

    private:
        base::Status _init_buffer(bool need_alloc, void *ptr); // new buffer, has data
        base::Status _allocate();                              // new buffer, no data

        std::string name_;
        std::vector<int> nb_; // TODO: stride, 在量化中需要除blck_size
        std::vector<int> ne_; // elem per dim, ne[0]存的是变化最快的那一维，在torch里的[B, S, dim]在ne是[dim, S, B]
        size_t size_ = 0;
        size_t nbytes_ = 0;
        base::DataType dtype_ = base::DataType::mFloat32;
        base::Device *device_ = nullptr;
        std::shared_ptr<memory::Buffer> buffer_; // TODO: tensor should not know buffer, just data ptr
    };
};