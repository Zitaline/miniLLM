#include <include/mini_llm/memory/buffer.h>

namespace mini_llm
{
    Buffer::~Buffer()
    {
        allocator_->release(data_);
    }
};