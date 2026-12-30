#ifdef MINI_LLM_USE_CUDA
#include <cuda_runtime_api.h>
#endif
#include <mini_llm/base/data_type.h>
#include <mini_llm/memory/allocator.h>
#include <mini_llm/memory/buffer.h>
#include <mini_llm/tensor/tensor.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static void test_shape()
{
    using namespace base;
    using namespace tensor;

    Tensor t0;
    assert(t0.numel() == 0); // 默认构造
    assert(t0._is_empty());

    Tensor t1(DataType::mFloat32, 6, true);
    assert(t1.get_dim(0) == 6);
    assert(t1.numel() == 6);
    assert(base::data_type_sz(DataType::mFloat32) == 4);

    Tensor t2(DataType::mFloat32, 2, 3, true);
    assert(t2.get_dim(0) == 2 && t2.get_dim(1) == 3);
    assert(t2.numel() == 6);

    Tensor t3(DataType::mFloat16, 2, 3, 4, true);
    assert(t3.numel() == 24);
    assert(t3.get_dim(2) == 4);
}

static void test_cpu_fill_and_readback()
{
    using namespace base;
    using namespace tensor;
    using namespace memory;

    Tensor t(DataType::mFloat32, 4, 2, true);
    assert(t.device() != nullptr && t.device()->type() == DeviceType::mCPU);
    assert(t.buffer() && t.buffer()->data());

    float *p = t._data<float>();
    assert(p != nullptr);
    for (int i = 0; i < 8; ++i)
        p[i] = float(i) * 0.5f;

    auto st = t.to_cpu(); // 已在 CPU，应返回非成功但不应崩溃
    printf("to_cpu on cpu -> %s\n",
           st.ok() ? "ok" : st.message().c_str());

    // 核验数据
    for (int i = 0; i < 8; ++i)
        assert(p[i] == float(i) * 0.5f);
}

static void test_view_reshape()
{
    using namespace base;
    using namespace tensor;

    Tensor t(DataType::mFloat32, 2, 3, true);
    float *p = t._data<float>();
    for (int i = 0; i < 6; ++i)
        p[i] = float(i);

    std::vector<int> dims{3, 2};
    base::Status st = t.view(dims);
    assert(st.ok());
    assert(t.get_dim(0) == 3 && t.get_dim(1) == 2);
    assert(t._data<float>()[0] == 0.0f); // view 共享数据
    st = t.reshape(std::vector<int>{6});
    assert(st.ok());
    assert(t.numel() == 6);
    st = t.reshape(std::vector<int>{2, 3});
    assert(st.ok());
    st = t.reshape(std::vector<int>{2, 4});
    assert(!st.ok()); // 元素数不一致应失败
    st = t.reshape(std::vector<int>{1, 6});
    assert(st.ok());
}

#ifdef MINI_LLM_USE_CUDA
static void test_cpu_to_cuda_roundtrip()
{
    printf("meep\n");
    using namespace base;
    using namespace tensor;

    Tensor t_cpu(DataType::mFloat32, 2, 2, true);
    float *p = t_cpu._data<float>();
    p[0] = 1.0f;
    p[1] = 2.0f;
    p[2] = 3.0f;
    p[3] = 4.0f;

    Tensor t_gpu(DataType::mFloat32, 2, 2, true);
    if (!t_gpu.buffer() || !t_gpu.buffer()->data())
    {
        printf("CUDA not available or alloc failed, skip\n");
        return;
    }
    base::Status st = t_cpu.to_cuda(nullptr);
    assert(st.ok());

    st = t_cpu.to_cpu();
    assert(st.ok());

    float *q = t_cpu._data<float>();
    for (int i = 0; i < 4; ++i)
        assert(std::fabs(q[i] - float(i + 1)) < 1e-6f);
}
#endif // MINI_LLM_USE_CUDA

int main()
{
    g_cpuDevice = &base::Device::device(base::DeviceType::mCPU);
    g_cudaDevice = &base::Device::device(base::DeviceType::mCUDA);
    test_shape();
    test_cpu_fill_and_readback();
    test_view_reshape();
#ifdef MINI_LLM_USE_CUDA
    test_cpu_to_cuda_roundtrip();
#endif
    printf("test_tensors: all passed\n");
    return 0;
}