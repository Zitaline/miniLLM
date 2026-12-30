#pragma once
#include <memory/allocator.h>
#include <base/device_type.h>
namespace memory
{
    class Buffer
    {
    public:
        ~Buffer();
        Buffer(void *data, size_t capacity, base::Device device,
               std::shared_ptr<Allocator> &allocator)
            : data_(data), capacity_(capacity), device_(device), allocator_(allocator) {};
        Buffer(const Buffer &) = delete;
        Buffer &operator=(const Buffer &) = delete;
        void *data() const
        {
            return data_;
        }

        size_t capacity() const
        {
            return capacity_;
        }
        virtual base::Device device() const = 0;
        bool is_external() const;
        void copy_from(const Buffer &buffer) const;

    private:
        int cnt = 0;
        size_t capacity_ = 0;
        base::Device device_;
        void *data_ = nullptr;
        bool use_external_ = false;
        std::shared_ptr<Allocator> allocator_;
    };
};