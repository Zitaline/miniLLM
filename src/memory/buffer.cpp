#include <include/mini_llm/memory/buffer.h>

namespace memory
{
    Buffer::~Buffer()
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
};