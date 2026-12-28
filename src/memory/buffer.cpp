#include <include/mini_llm/memory/buffer.h>

namespace mini_llm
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