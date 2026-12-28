// Row softmax over the last dimension.
//
// online_softmax_kernel: one read pass computes both the row max m and the sum s of exp(x - m),
// rescaling s whenever m grows:   m' = max(m, x),  s' = s * exp(m - m') + exp(x - m').
// Partial (m, s) pairs merge with the same rule, which makes the reduction parallel.
// A second pass writes the output, so each row is read twice instead of three times.
//
// softmax3_kernel: the classic three-pass version (max, sum, write), kept as an ablation baseline.
//
// Why subtract the max at all: softmax(x) = exp(x_i) / sum_j exp(x_j) is unchanged if you subtract the same
// constant from every x. fp32 exp overflows to inf for inputs above about 88, so exp(1000) would give inf/inf =
// NaN. Subtracting the row max makes every exponent <= 0, so every exp is in (0, 1] and nothing overflows.
// The catch is that you need the max before you can start summing, which is what costs the classic version
// its extra pass over the row.
#include "common.cuh"

namespace {

// 256 threads (8 warps) per row: a multiple of 32 as the warp reductions require, and enough loads in flight to
// keep memory busy on long rows.
constexpr int kBlock = 256;

// The running state of an online softmax: m = largest value seen so far, s = sum of exp(x - m) over those values.
struct MS { float m, s; };

// Combine two partial states, e.g. from two threads that each scanned part of the row.
// Each partial sum was computed relative to its own max. To add them, re-express both relative to the larger
// max m: multiplying a.s by exp(a.m - m) converts "sum of exp(x - a.m)" into "sum of exp(x - m)".
// Both exponents are <= 0, so this can never overflow.
__device__ __forceinline__ MS msMerge(MS a, MS b) {
    const float m = fmaxf(a.m, b.m);
    if (m == -INFINITY) return {m, 0.f};  // both empty: avoid exp(-inf - -inf) = NaN
    return {m, a.s * expf(a.m - m) + b.s * expf(b.m - m)};
}

// Same butterfly as warpReduce in common.cuh, but the value being reduced is a pair (m, s), so each step
// shuffles both halves and combines them with msMerge instead of + or max.
__device__ __forceinline__ MS warpReduceMS(MS v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        MS o{__shfl_xor_sync(0xffffffff, v.m, off), __shfl_xor_sync(0xffffffff, v.s, off)};
        v = msMerge(v, o);
    }
    return v;
}

// Block-wide version, same two-level structure as blockReduce: reduce within each warp, park one (m, s) per warp
// in shared memory, let warp 0 merge those, then broadcast the final pair to every thread.
// Unused lanes in the second level read the "empty" state (-inf, 0), which msMerge treats as contributing nothing.
__device__ MS blockReduceMS(MS v) {
    __shared__ float sm_m[32], sm_s[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warpReduceMS(v);
    if (lane == 0) { sm_m[wid] = v.m; sm_s[wid] = v.s; }
    __syncthreads();  // all per-warp partials written before warp 0 reads them
    const int nWarps = (blockDim.x + 31) >> 5;
    // Only warp 0 reads the partials, for the same race-avoidance reason as blockReduce in common.cuh.
    if (wid == 0) {
        v = (lane < nWarps) ? MS{sm_m[lane], sm_s[lane]} : MS{-INFINITY, 0.f};
        v = warpReduceMS(v);
    }
    if (threadIdx.x == 0) { sm_m[0] = v.m; sm_s[0] = v.s; }
    __syncthreads();  // final pair published
    const MS r{sm_m[0], sm_s[0]};
    __syncthreads();  // everyone has read it before the shared arrays could be reused
    return r;
}

// Thread mapping: one block per row, so the whole row's reduction stays inside one block. Thread t reads
// elements t, t+256, t+512, ..., so on each iteration a warp reads 32 consecutive floats (coalesced).
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK)
online_softmax_kernel(const float* __restrict__ x, float* __restrict__ y, int cols) {
    const float* xr = x + (size_t)blockIdx.x * cols;  // size_t: rows * cols can exceed 2^31
    float* yr = y + (size_t)blockIdx.x * cols;

    // Pass 1 (the only full read for the reduction): each thread keeps its own running (m, s).
    // Start "empty": max -inf, sum 0.
    MS acc{-INFINITY, 0.f};
    for (int i = threadIdx.x; i < cols; i += BLOCK) {
        const float v = xr[i];
        if (v == -INFINITY) continue;  // masked entries contribute 0
        // (exp(-inf - m) is 0 anyway; skipping also avoids exp(-inf - -inf) = NaN while acc is still empty.)
        const float m = fmaxf(acc.m, v);
        // The online update. If v is a new max, the old sum was relative to the old max acc.m, so scale it down
        // by exp(acc.m - m) <= 1 before adding the new term. If v isn't a new max, m == acc.m, the scale is
        // exp(0) = 1, and this is a plain add of exp(v - m). Every exponent is <= 0: no overflow.
        acc.s = acc.s * expf(acc.m - m) + expf(v - m);
        acc.m = m;
    }
    // Merge the 256 per-thread states into the row's true max and sum; every thread receives the result.
    acc = blockReduceMS(acc);
    // One divide per row, then a multiply per element: multiplies are cheaper than divides.
    const float inv = 1.f / acc.s;  // fully masked row: s = 0 -> output NaN, same as PyTorch

    // Pass 2: write the output. This is the second (and last) read of the row; the classic version needs three.
    for (int i = threadIdx.x; i < cols; i += BLOCK) yr[i] = expf(xr[i] - acc.m) * inv;
}

// Experiment-only variant (G20): online softmax with one exponential per element in the common case.
// Identical to online_softmax_kernel except for the update inside pass 1. The original always computes
//     acc.s = acc.s * expf(acc.m - m) + expf(v - m)      two expf calls per element
// but when v is not a new max, m == acc.m and the first expf is exp(0) = 1: wasted work.
// Here the two cases are split:
//     v >  acc.m  (new max, rare after the first few elements): s = s * exp(old m - v) + exp(v - v) = s * exp(old m - v) + 1
//     v <= acc.m  (the common case):                            s = s + exp(v - m)
// Each branch calls expf once. The math is the same; the result can differ from the original by rounding only.
// First element: acc.m = -inf, so v > acc.m and s = 0 * exp(-inf) + 1 = 0 * 0 + 1 = 1, as it should be.
// A NaN input fails "v > acc.m", goes to the else branch and makes s NaN, the same as the original.
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK)
online_softmax_1exp_kernel(const float* __restrict__ x, float* __restrict__ y, int cols) {
    const float* xr = x + (size_t)blockIdx.x * cols;
    float* yr = y + (size_t)blockIdx.x * cols;
    MS acc{-INFINITY, 0.f};
    for (int i = threadIdx.x; i < cols; i += BLOCK) {
        const float v = xr[i];
        if (v == -INFINITY) continue;  // masked entries contribute 0 (same as the original)
        if (v > acc.m) {               // new max: rescale the old sum to the new max, then add exp(0) = 1
            acc.s = acc.s * expf(acc.m - v) + 1.f;
            acc.m = v;
        } else {                       // not a new max: no rescale needed
            acc.s += expf(v - acc.m);
        }
    }
    acc = blockReduceMS(acc);  // unchanged from the original from here on
    const float inv = 1.f / acc.s;
    for (int i = threadIdx.x; i < cols; i += BLOCK) yr[i] = expf(xr[i] - acc.m) * inv;
}

// The classic version, for comparison: one pass for the max, one for the sum, one to write.
// Same thread mapping and reductions, but the row is read three times.
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK)
softmax3_kernel(const float* __restrict__ x, float* __restrict__ y, int cols) {
    const float* xr = x + (size_t)blockIdx.x * cols;
    float* yr = y + (size_t)blockIdx.x * cols;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < cols; i += BLOCK) m = fmaxf(m, xr[i]);
    m = blockReduce(m, Max{}, -INFINITY);
    float s = 0.f;
    for (int i = threadIdx.x; i < cols; i += BLOCK) s += expf(xr[i] - m);
    s = blockReduce(s, Sum{}, 0.f);
    const float inv = 1.f / s;
    for (int i = threadIdx.x; i < cols; i += BLOCK) yr[i] = expf(xr[i] - m) * inv;
}

// Host side: treat any [..., cols] tensor as [rows, cols] and launch one block per row on PyTorch's current stream.
torch::Tensor softmax_impl(torch::Tensor x, bool online) {
    CHECK_INPUT(x);
    TORCH_CHECK(x.dim() >= 1 && x.size(-1) > 0, "x must have a non-empty last dim");
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    const int cols = (int)x.size(-1);
    const int64_t rows = x.numel() / cols;
    if (rows == 0) return y;
    TORCH_CHECK(rows <= INT32_MAX, "too many rows");
    auto stream = at::cuda::getCurrentCUDAStream();
    if (online)
        online_softmax_kernel<kBlock><<<(unsigned)rows, kBlock, 0, stream>>>(x.data_ptr<float>(), y.data_ptr<float>(), cols);
    else
        softmax3_kernel<kBlock><<<(unsigned)rows, kBlock, 0, stream>>>(x.data_ptr<float>(), y.data_ptr<float>(), cols);
    CUDA_CHECK(cudaGetLastError());
    return y;
}

}  // namespace

torch::Tensor softmax_forward(torch::Tensor x) { return softmax_impl(x, true); }
torch::Tensor softmax3_forward(torch::Tensor x) { return softmax_impl(x, false); }

// Experiment-only entry point for online_softmax_1exp_kernel (G20). Same checks and launch shape as softmax_impl.
torch::Tensor softmax_1exp_forward(torch::Tensor x) {
    CHECK_INPUT(x);
    TORCH_CHECK(x.dim() >= 1 && x.size(-1) > 0, "x must have a non-empty last dim");
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    const int cols = (int)x.size(-1);
    const int64_t rows = x.numel() / cols;
    if (rows == 0) return y;
    TORCH_CHECK(rows <= INT32_MAX, "too many rows");
    auto stream = at::cuda::getCurrentCUDAStream();
    online_softmax_1exp_kernel<kBlock><<<(unsigned)rows, kBlock, 0, stream>>>(x.data_ptr<float>(), y.data_ptr<float>(), cols);
    CUDA_CHECK(cudaGetLastError());
    return y;
}
