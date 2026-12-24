#include <include/mini_llm/memory/allocator.h>

namespace mini_llm
{
    class CPUAllocator : public Allocator
    {
    public:
        Status allocate(size_t bytes, std::shared_ptr<Buffer> &buffer)
        {
        }
    };
} // namespace mini_llm
