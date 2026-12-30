#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
// #include <torch/extension.h>
// #include <torch/types.h>
#include <vector>

#define WARP_SZ 32
#define FLOAT4(val) (reinterpret_cast<float4 *>(&(val))[0])
#define HALF2(val) (reinterpret_cast<half2 *>(&(val))[0])
#define LDST128BITS(val) (reinterpret_cast<float4 *>(&(val))[0])

struct __align__(8) MD
{
    /* data */
    float m;
    float d;
};

template <const int kWarpSize = WARP_SZ>
__device__ __forceinline__ MD warp_reduce_md_op(MD value)
{
    unsigned int mask = 0xffffffff;
#pragma unroll
    for (int stride = kWarpSize >> 1; stride > 0; stride >>= 1)
    {
        MD other;
        other.m = __shfl_xor_sync(mask, value.m, stride);
        other.d = __shfl_xor_sync(mask, value.d, stride);

        bool value_bigger = (value.m > other.m);
        MD bigger_m = value_bigger ? value : other;
        MD smaller_m = value_bigger ? other : value;
        value.d = bigger_m.d + __expf(smaller_m.m - bigger_m.m) * smaller_m.d;
        value.m = bigger_m.m;
    }
    return value;
}
template <const int kWarpSize = WARP_SZ>
__device__ __forceinline__ float warp_reduce_sum_f32(float val)
{
#pragma unroll
    for (int mask = WARP_SZ >> 1; mask >= 1; mask >>= 1)
    {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}
template <const int kWarpSize = WARP_SZ>
__device__ __forceinline__ float warp_reduce_max_f32(float val)
{
#pragma unroll
    for (int mask = WARP_SZ >> 1; mask >= 1; mask >>= 1)
    {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

template <const int NUM_THREADS = 256>
__device__ float block_reduce_sum_f32(float val)
{
    int tid = threadIdx.x;
    int lane_idx = tid % WARP_SZ;
    int warp_idx = tid / WARP_SZ;
    constexpr int NUM_WARPS = (NUM_THREADS + WARP_SZ - 1) / WARP_SZ;
    __shared__ float smem[NUM_WARPS];

    float value = warp_reduce_sum_f32<NUM_WARPS>(val);
    if (lane_idx == 0)
        smem[warp_idx] = value;
    __syncthreads();

    value = (lane_idx < NUM_WARPS) ? smem[lane_idx] : 0.0f;
    value = warp_reduce_sum_f32<NUM_WARPS>(value);
    value = __shfl_sync(0xffffffff, value, 0, 32);
    return value;
}

template <const int NUM_THREADS = 256>
__device__ float block_reduce_max_f32(float val)
{
    int tid = threadIdx.x;
    int lane_idx = tid % WARP_SZ;
    int warp_idx = tid / WARP_SZ;
    constexpr int NUM_WARPS = (NUM_THREADS + WARP_SZ - 1) / WARP_SZ;
    static __shared__ float smem[NUM_WARPS];

    float value = warp_reduce_max_f32<NUM_WARPS>(val);
    if (lane_idx == 0)
        smem[warp_idx] = val;
    __syncthreads();

    value = (lane_idx < NUM_WARPS) ? smem[lane_idx] : -FLT_MAX;
    value = warp_reduce_max_f32<NUM_WARPS>(value);
    value = __shfl_sync(0xffffffff, value, 0, 32);
    return value;
}

// NOTE: softmax per-token
// Softmax x: (S,h), y: (S,h)
// grid(S*h/h), block(h), assume h<=1024
// one token per block, only support 64<=h<=1024 and 2^n
// HEAD_SIZE/KV_LEN=NUM_THREADS
template <const int NUM_THREADS = 256>
__global__ void softmax_f32_per_token_kernel(float *x, float *y, int N)
{
    int tid = threadIdx.x;
    int idx = tid + blockDim.x * blockIdx.x;
    float exp_val = (idx < N) ? expf(x[idx]) : 0.0f;
    float exp_sum = block_reduce_sum_f32<NUM_THREADS>(exp_val);
    if (idx < N)
        y[idx] = exp_val / exp_sum;
}

template <const int NUM_THREADS = 256 / 4>
__global__ void softmax_f32x4_per_token_kernel(float *x, float *y, int N)
{
    int tid = threadIdx.x;
    int idx = 4 * (tid + blockDim.x * blockIdx.x);
    float4 reg = FLOAT4(x[idx]);
    float4 reg_exp;
    reg_exp.x = (idx + 0 < N) ? expf(reg.x) : 0.0f;
    reg_exp.y = (idx + 1 < N) ? expf(reg.y) : 0.0f;
    reg_exp.z = (idx + 2 < N) ? expf(reg.z) : 0.0f;
    reg_exp.w = (idx + 3 < N) ? expf(reg.w) : 0.0f;
    float exp_val = reg_exp.x + reg_exp.y + reg_exp.z + reg_exp.w;
    float exp_sum = block_reduce_sum_f32<NUM_THREADS>(exp_val);
    if (idx + 3 < N)
    {
        float4 reg_y;
        reg_y.x = reg_exp.x / exp_sum;
        reg_y.y = reg_exp.y / exp_sum;
        reg_y.z = reg_exp.z / exp_sum;
        reg_y.w = reg_exp.w / exp_sum;
        FLOAT4(y[idx]) = FLOAT4(reg_y);
    }
}

template <const int NUM_THREADS = 256>
__global__ void safe_softmax_f32_per_token_kernel(float *x, float *y, int N)
{
    int tid = threadIdx.x;
    int idx = tid + blockDim.x * blockIdx.x;
    float val = (idx < N) ? x[idx] : -FLT_MAX;
    float max_val = block_reduce_max_f32<NUM_THREADS>(val);
    float exp_val = (idx < N) ? expf(val - max_val) : 0.0f;
    float exp_sum = block_reduce_sum_f32<NUM_THREADS>(exp_val);
    if (idx < N)
        y[idx] = exp_val / exp_sum;
}

template <const int NUM_THREADS = 256 / 4>
__global__ void safe_softmax_f32x4_per_token_kernel(float *x, float *y, int N)
{
    int tid = threadIdx.x;
    int idx = 4 * (tid + blockDim.x * blockIdx.x);
    float4 reg = FLOAT4(x[idx]);
    reg.x = (idx + 0 < N) ? reg.x : -FLT_MAX;
    reg.y = (idx + 1 < N) ? reg.y : -FLT_MAX;
    reg.z = (idx + 2 < N) ? reg.z : -FLT_MAX;
    reg.w = (idx + 3 < N) ? reg.w : -FLT_MAX;
    float val = fmax(reg.x, fmax(reg.y, fmax(reg.z, reg.w)));
    float max_val = block_reduce_max_f32<NUM_THREADS>(val);

    float4 reg_exp;
    reg_exp.x = (idx < N) ? expf(reg.x - max_val) : 0.0f;
    reg_exp.y = (idx + 1 < N) ? expf(reg.y - max_val) : 0.0f;
    reg_exp.z = (idx + 2 < N) ? expf(reg.z - max_val) : 0.0f;
    reg_exp.w = (idx + 3 < N) ? expf(reg.w - max_val) : 0.0f;
    float exp_val = reg_exp.x + reg_exp.y + reg_exp.z + reg_exp.w;
    float exp_sum = block_reduce_sum_f32<NUM_THREADS>(exp_val);
    if (idx + 3 < N)
    {
        float4 reg_y;
        reg_y.x = reg_exp.x / exp_sum;
        reg_y.y = reg_exp.y / exp_sum;
        reg_y.z = reg_exp.z / exp_sum;
        reg_y.w = reg_exp.w / exp_sum;
        FLOAT4(y[idx]) = FLOAT4(reg_y);
    }
}

template <const int NUM_THREADS = 256>
__global__ void online_safe_softmax_f32_per_token_kernel(float *x, float *y, int N)
{
    constexpr int NUM_WARPS = (NUM_THREADS + WARP_SZ - 1) / WARP_SZ;
    int tid = threadIdx.x;
    int idx = tid + blockDim.x * blockIdx.x;
    int warp_idx = tid / WARP_SZ;
    int lane_idx = tid % WARP_SZ;
    MD val;
    val.m = tid < N ? x[idx] : -FLT_MAX;
    val.d = tid < N ? 1.0f : 0.0f;
    MD res = warp_reduce_md_op<WARP_SZ>(val);
    __shared__ MD smem[NUM_WARPS];
    if (lane_idx == 0)
        smem[warp_idx] = res;
    __syncthreads();
    if (warp_idx == 0)
    {
        MD block_res = (lane_idx < NUM_WARPS) ? smem[lane_idx] : MD{-FLT_MAX, 0.0f};
        block_res = warp_reduce_md_op<NUM_WARPS>(block_res);
        if (tid == 0)
            smem[0] = block_res;
    }
    __syncthreads();
    MD final_res = smem[0];
    float d_total_inv = __fdividef(1.0f, final_res.d);
    if (idx < N)
        y[idx] = __expf(x[idx] - final_res.m) * d_total_inv;
}

template <const int NUM_THREADS = 256 / 4>
__global__ void online_safe_softmax_f32x4_per_token_kernel(float *x, float *y, int N)
{
    constexpr int NUM_WARPS = (NUM_THREADS + WARP_SZ - 1) / WARP_SZ;
    int tid = threadIdx.x;
    int idx = (tid + blockDim.x * blockIdx.x) * 4;
    int warp_idx = tid / WARP_SZ;
    int lane_idx = tid % WARP_SZ;
    float4 reg_x = FLOAT4(x[idx]);
    float4 reg;
    reg.x = (idx + 0 < N) ? reg_x.x : -FLT_MAX;
    reg.y = (idx + 1 < N) ? reg_x.y : -FLT_MAX;
    reg.z = (idx + 2 < N) ? reg_x.z : -FLT_MAX;
    reg.w = (idx + 3 < N) ? reg_x.w : -FLT_MAX;
    MD val;
    val.m = fmax(reg.x, fmax(reg.y, fmax(reg.z, reg.w)));

    float4 reg_exp;
    reg_exp.x = (idx + 0 < N) ? expf(reg.x - val.m) : 0.0f;
    reg_exp.y = (idx + 1 < N) ? expf(reg.y - val.m) : 0.0f;
    reg_exp.z = (idx + 2 < N) ? expf(reg.z - val.m) : 0.0f;
    reg_exp.w = (idx + 3 < N) ? expf(reg.w - val.m) : 0.0f;
    float exp_val = reg_exp.x + reg_exp.y + reg_exp.z + reg_exp.w;

    val.d = exp_val;
    MD res = warp_reduce_md_op<WARP_SZ>(val);
    __shared__ MD smem[NUM_WARPS];
    if (lane_idx == 0)
        smem[warp_idx] = res;
    __syncthreads();
    if (warp_idx == 0)
    {
        res = (lane_idx < NUM_WARPS) ? smem[lane_idx] : MD{-FLT_MAX, 0.0f};
        res = warp_reduce_md_op<NUM_WARPS>(res);
        if (tid == 0)
            smem[0] = res;
    }
    __syncthreads();
    res = smem[0];
    float d_total_inv = __fdividef(1.0f, res.d);
    if (idx < N)
    {
        float4 reg_y;
        reg_y.x = expf(reg.x - res.m) * d_total_inv;
        reg_y.y = expf(reg.y - res.m) * d_total_inv;
        reg_y.z = expf(reg.z - res.m) * d_total_inv;
        reg_y.w = expf(reg.w - res.m) * d_total_inv;
        FLOAT4(y[idx]) = reg_y;
    }
}