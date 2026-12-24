#pragma once
#include <base/device_type.h>
namespace mini_llm
{
    class Buffer
    {
    public:
        virtual ~Buffer() = default;
        virtual void *data() = 0;
        virtual size_t size() const = 0;
        virtual Device device() const = 0;
    };
};