#pragma once

#include <base/status.h>
#include <base/data_type.h>
#include <buffer.h>
#include <vector>
#include <memory>

namespace tensor
{
    class Tensor // tensor is held by
    {
    public:
        Tensor() = default;
        Tensor(base::DataType dtype, int dim0, bool need_alloc = false);
        Tensor(base::DataType dtype, int dim0, int dim1, bool need_alloc = false);
        Tensor(base::DataType dtype, int dim0, int dim1, int dim2, bool need_alloc = false);
        Tensor(base::DataType dtype, int dim0, int dim1, int dim2, int dim3, bool need_alloc = false);
        base::Status to_cpu();
        base::Status to_cuda(cudaStream_t stream = nullptr);
        base::Status reshape(const std::vector<int> *dims);
        int64_t numel() const;

        template <typename T>
        T *_data();
        bool _is_emptry() const;
        void _init_buffer(base::DataType dtype, bool need_alloc);
        base::Status _allocate(const std::vector<int64_t> &shape, base::DataType dtype, Device device);
        base::Status _assign();
        base::Status _reset();

    private:
        std::vector<int> nb; // stride
        std::vector<int> ne; // elem per dim
        size_t size_ = 0;
        base::DataType dtype_ = base::DataType::mFloat32;
        base::Device device_;
        std::shared_ptr<memory::Buffer> buffer_; // TODO: tensor should not know buffer, just data ptr
    };
};