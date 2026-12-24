#pragma once

#include <base/status.h>
#include <base/data_type.h>
#include <buffer.h>
#include <vector>
#include <memory>

namespace mini_llm
{
    class Tensor
    {
    public:
        Tensor() = default;
        Status allocate(const std::vector<int64_t> &shape, DataType dtype, Device device);
        void *data();
        const void *data() const;
        const std::vector<int64_t> &shape() const;
        int64_t numel() const;
        size_t nbytes() const;

    private:
        std::vector<int64_t> shape_;
        DataType dtype_;
        Device device_;
        std::shared_ptr<Buffer> buffer_;
    };
};