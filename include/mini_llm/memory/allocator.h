#pragma once

#include <base/status.h>
#include <buffer.h>
#include <memory>

namespace mini_llm
{
    class Allocator
    {
    public:
        virtual ~Allocator() = default;
        virtual Status allocate(size_t bytes, std::shared_ptr<Buffer> &buffer) = 0;
    };
};