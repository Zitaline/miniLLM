#pragma once
#include <memory/allocator.h>
#include <base/device_type.h>
namespace memory
{
    class Buffer
    {
    public:
        ~Buffer()
        {

            if (!use_external_)
            {
                if (allocator_ != nullptr && data_ != nullptr)
                {
                    allocator_->release(data_);
                    data_ = nullptr;
                }
            }
        }
        Buffer(size_t nbytes, base::Device *device, std::shared_ptr<Allocator> &allocator, void *data = nullptr)
            : data_(data), nbytes_(nbytes), device_(device), allocator_(allocator) {};
        Buffer(const Buffer &) = delete;
        Buffer &operator=(const Buffer &) = delete;
        void *data() const
        {
            return data_;
        }

        size_t nbytes() const
        {
            return nbytes_;
        }
        bool is_external() const;
        void copy_from(const Buffer &buffer) const;

    private:
        bool use_external_;
        int cnt = 0;
        size_t nbytes_ = 0;
        base::Device *device_;
        void *data_ = nullptr;
        bool use_external_ = false;
        std::shared_ptr<Allocator> allocator_;
    };
};