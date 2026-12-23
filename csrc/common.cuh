#pragma once
// Shared helpers: input checks, warp/block reductions, launch error checks.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

// Every Python-facing wrapper runs these checks before launching anything. The kernels index memory as a flat
// fp32 array on the GPU, so a CPU tensor, a strided view or a half-precision tensor would silently read the
// wrong bytes. Better to fail loudly in Python.
#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_FP32(x) TORCH_CHECK((x).scalar_type() == torch::kFloat32, #x " must be float32")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x); CHECK_FP32(x)

// Kernel launches are asynchronous and don't return an error code. cudaGetLastError() right after a launch
// catches launch-time problems (bad grid size, too much shared memory) and turns them into a Python exception.
#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t err__ = (call);                                                   \
        TORCH_CHECK(err__ == cudaSuccess, "CUDA error: ", cudaGetErrorString(err__)); \
    } while (0)

// The reduction operators, as small function objects so one reduction routine works for both sum and max.
struct Sum { __device__ __forceinline__ float operator()(float a, float b) const { return a + b; } };
struct Max { __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); } };

// Reduce one value across the 32 threads ("lanes") of a warp, without shared memory.
//
// __shfl_xor_sync(mask, v, off) lets each lane read register v from the lane whose index differs by XOR `off`.
// Pairing lanes at distance 16, then 8, 4, 2, 1 is a butterfly: after 5 steps every lane has combined all 32
// values, so every lane holds the full result. That's 5 register-to-register exchanges, much cheaper than
// writing to shared memory and synchronizing.
//
// The mask 0xffffffff says all 32 lanes take part, so the whole warp must reach this call together. That's
// why the kernels launch blocks that are whole warps (multiples of 32 threads).
template <typename Op>
__device__ __forceinline__ float warpReduce(float v, Op op) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = op(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

// Reduce one float across the whole block; result is broadcast to every thread.
// Requires blockDim.x to be a multiple of 32 (all launches here use 128 or 256).
//
// Two levels, because shuffles only work inside a warp:
//   1. Each warp reduces its own 32 values with warpReduce.
//   2. Lane 0 of each warp writes its warp's partial result to shared memory (at most 32 warps per block,
//      hence sm[32]). After __syncthreads, warp 0 (and only warp 0) reads those partials and reduces them with
//      another warpReduce.
// Lanes of warp 0 beyond the number of warps take `identity` (0 for a sum, -inf for a max), so they don't change the result.
template <typename Op>
__device__ float blockReduce(float v, Op op, float identity) {
    __shared__ float sm[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;  // position in the warp, and which warp
    v = warpReduce(v, op);
    if (lane == 0) sm[wid] = v;
    __syncthreads();  // every warp's partial must be written before warp 0 reads them
    const int nWarps = (blockDim.x + 31) >> 5;
    // Only warp 0 reads the partials. If every warp read sm[lane] here, warps 1..7 could still be reading sm[0]
    // while thread 0 overwrites it with the final value below: a real race (compute-sanitizer racecheck flags it),
    // even though those warps never use what they read.
    if (wid == 0) {
        v = (lane < nWarps) ? sm[lane] : identity;
        v = warpReduce(v, op);
    }
    // Only warp 0 has the final value. Thread 0 publishes it through shared memory so every thread gets it:
    // both kernels need the row's total in every thread for their second loop.
    if (threadIdx.x == 0) sm[0] = v;
    __syncthreads();  // wait until sm[0] holds the final value
    const float r = sm[0];
    __syncthreads();  // sm may be reused by the next call
    return r;
}

// float4 loads need addresses that are multiples of 16 bytes. A tensor view with a storage offset can break
// that, so the wrappers check before choosing the vectorized kernel.
inline bool is_aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }
