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
        Tensor(base::DataType dtype, int dim0, bool need_alloc = false, void *ptr);
        Tensor(base::DataType dtype, int dim0, int dim1, bool need_alloc = false, void *ptr);
        Tensor(base::DataType dtype, int dim0, int dim1, int dim2, bool need_alloc = false, void *ptr);
        Tensor(base::DataType dtype, int dim0, int dim1, int dim2, int dim3, bool need_alloc = false, void *ptr);
        base::Status to_cpu();
        base::Status to_cuda(cudaStream_t stream = nullptr);
        base::Status reshape(const std::vector<int> *dims); // non-contiguous, because new buffer here
        base::Status view(const std::vector<int> *dims);    // contiguous, because no new buffer here
        int64_t numel() const;
        int32_t get_dim(int32_t idx) const;

        template <typename T>
        T *_data();
        bool _is_emptry() const;
        base::Status _init_buffer(base::DataType dtype, bool need_alloc, void *ptr); // new buffer, has data
        base::Status _allocate(base::DataType dtype);                                // new buffer, no data
        base::Status _assign();
        base::Status _reset();

    private:
        std::vector<int> nb_; // stride
        std::vector<int> ne_; // elem per dim
        size_t size_ = 0;
        size_t nbytes_ = 0;
        base::DataType dtype_ = base::DataType::mFloat32;
        base::Device *device_ = g_cpuDevice;
        std::shared_ptr<memory::Buffer> buffer_; // TODO: tensor should not know buffer, just data ptr
    };
};