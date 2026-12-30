// Row softmax over the last dimension.
//
// online_softmax_kernel: one read pass computes both the row max m and the sum s of exp(x - m),
// rescaling s whenever m grows:   m' = max(m, x),  s' = s * exp(m - m') + exp(x - m').
// Partial (m, s) pairs merge with the same rule, which makes the reduction parallel.
// A second pass writes the output, so each row is read twice instead of three times.
//
// softmax3_kernel: the classic three-pass version (max, sum, write), kept as an ablation baseline.
//
// fk.softmax launches online_softmax_acc_kernel<.., kKahan> (below): the same algorithm with a compensated
// per-thread sum, chosen after the long-row accuracy study. online_softmax_kernel is the original serial version.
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

// ---------------------------------------------------------------------------------------------------------------
// Long-row accuracy study (bench/softmax_accuracy.py): online softmax with four ways to accumulate each thread's sum.
//
// Why: on long rows each thread adds cols / 256 terms one after another in float32 (512 adds at 128K columns).
// Every add rounds to the nearest float, and that error grows with the number of adds. The cross-thread part is
// already a tree (warp shuffles + block reduction), so only the per-thread loop changes between variants.
//
// What is identical in all four: the terms (expf(v - m) in float), the running max m, the 256-thread tree
// (blockReduceMS, float), the 1/s and the output pass. Only how a thread adds up its own terms differs:
//   SERIAL    s = s * f + t, plain float (exactly the code of online_softmax_kernel; bit-identical output)
//   KAHAN     float sum plus a float compensation c that collects each add's rounding error (Neumaier's form)
//   PAIRWISE  sums of 8 terms, combined in a binary tree (a counter of partial sums, one per level)
//   FP64      the running sum kept in double, converted to float once at the end
// Each per-thread result is rounded to float before the tree, so the tree's own error (8 levels) remains.
//
// The rescale. When a new element v is larger than the running max m, everything summed so far is relative to the
// old m and must be multiplied by f = exp(m_old - v) <= 1. For KAHAN that includes the compensation c (it is part
// of the same sum, in the same units); for PAIRWISE every stored partial sum; for FP64 the double sum.
//
// No compiler flag may reorder this arithmetic: setup.py builds without --use_fast_math. nvcc still fuses a * b + c
// into one FMA by default, which would change the error terms Kahan computes, so the compensation arithmetic uses
// __fadd_rn / __fsub_rn / __fmul_rn, which are never fused or reassociated.
enum Acc : int { kSerial = 0, kKahan = 1, kPairwise = 2, kFp64 = 3 };

// KAHAN, in Neumaier's form: classic Kahan assumes the running sum is larger than each new term, which fails right
// after a rescale (the new term is exp(0) = 1 and the rescaled old sum can be smaller). Neumaier's version checks
// which of the two is larger and computes the lost low-order part from that one, so it holds in both cases.
struct KahanSum {
    float s = 0.f, c = 0.f;  // true sum ~= s + c; c holds the rounding errors of the adds so far
    __device__ __forceinline__ void rescale(float f) {
        // s * f rounds too. fmaf(s, f, -p) gives that product's exact rounding error (one rounding, in FMA), and it
        // goes into c with the rescaled old compensation. Rescales are rare: about ln(k) of them in k random terms.
        const float p = __fmul_rn(s, f);
        const float e = fmaf(s, f, -p);
        c = __fadd_rn(__fmul_rn(c, f), e);
        s = p;
    }
    __device__ __forceinline__ void add(float t) {
        const float sum = __fadd_rn(s, t);
        // (big - sum) + small is exactly the part of `small` that did not fit into sum.
        const float err = (fabsf(s) >= fabsf(t)) ? __fadd_rn(__fsub_rn(s, sum), t) : __fadd_rn(__fsub_rn(t, sum), s);
        c = __fadd_rn(c, err);
        s = sum;
    }
    __device__ __forceinline__ float total() const { return __fadd_rn(s, c); }
};

// PAIRWISE: terms are summed serially in chunks of kChunk, and each finished chunk goes into a binary counter of
// partial sums: lvl[l] holds the sum of 2^l chunks. Inserting a chunk works like adding 1 to a binary number: while
// level l is occupied, add it to the carry and clear it, then park the carry at the first free level. Each term
// then goes through about kChunk + log2(chunks) adds instead of up to (cols / 256). kLevels = 21 covers 2^21 chunks
// = 16.7M terms per thread, more than an int column count can give 256 threads (2^31 / 256 = 8.4M), so the counter
// never overflows. All loops over lvl are fully unrolled with constant indices, so lvl stays in registers.
struct PairwiseSum {
    static constexpr int kChunk = 8, kLevels = 21;
    float chunk = 0.f;   // running sum of the current, unfinished chunk
    int inChunk = 0;     // terms in the current chunk
    unsigned nChunks = 0;  // finished chunks so far; bit l set <=> lvl[l] is occupied
    float lvl[kLevels];
    __device__ __forceinline__ PairwiseSum() {
#pragma unroll
        for (int l = 0; l < kLevels; ++l) lvl[l] = 0.f;
    }
    __device__ __forceinline__ void rescale(float f) {
        chunk = __fmul_rn(chunk, f);
#pragma unroll
        for (int l = 0; l < kLevels; ++l) lvl[l] = __fmul_rn(lvl[l], f);
    }
    __device__ __forceinline__ void add(float t) {
        chunk = __fadd_rn(chunk, t);
        if (++inChunk < kChunk) return;
        float carry = chunk;
        bool placed = false;
#pragma unroll
        for (int l = 0; l < kLevels; ++l) {
            if (!placed) {
                if ((nChunks >> l) & 1u) { carry = __fadd_rn(carry, lvl[l]); lvl[l] = 0.f; }
                else { lvl[l] = carry; placed = true; }
            }
        }
        ++nChunks;
        chunk = 0.f;
        inChunk = 0;
    }
    __device__ __forceinline__ float total() const {
        // Small to large: the unfinished chunk first, then each level, which holds the sum of more chunks than the last.
        float t = chunk;
#pragma unroll
        for (int l = 0; l < kLevels; ++l) t = __fadd_rn(t, lvl[l]);
        return t;
    }
};

// FP64: the same float terms, added into a double. double has 29 more mantissa bits than float, so k adds lose
// about k * 2^-53 instead of k * 2^-24. The RTX 4090 runs double arithmetic at 1/64 of the float rate; whether that
// shows up in a memory-bound kernel is one of the things the harness measures.
struct Fp64Sum {
    double s = 0.0;
    __device__ __forceinline__ void rescale(float f) { s = __dmul_rn(s, (double)f); }
    __device__ __forceinline__ void add(float t) { s = __dadd_rn(s, (double)t); }
    __device__ __forceinline__ float total() const { return __double2float_rn(s); }
};

template <int ACC> struct SumOf;
template <> struct SumOf<kKahan> { using type = KahanSum; };
template <> struct SumOf<kPairwise> { using type = PairwiseSum; };
template <> struct SumOf<kFp64> { using type = Fp64Sum; };

template <int BLOCK, int ACC>
__global__ void __launch_bounds__(BLOCK)
online_softmax_acc_kernel(const float* __restrict__ x, float* __restrict__ y, int cols) {
    const float* xr = x + (size_t)blockIdx.x * cols;
    float* yr = y + (size_t)blockIdx.x * cols;
    MS acc{-INFINITY, 0.f};
    if constexpr (ACC == kSerial) {
        // Exactly the loop of online_softmax_kernel, so SERIAL is bit-identical to the original fk.softmax
        // (checked on the GPU before the default switched to KAHAN).
        for (int i = threadIdx.x; i < cols; i += BLOCK) {
            const float v = xr[i];
            if (v == -INFINITY) continue;
            const float m = fmaxf(acc.m, v);
            acc.s = acc.s * expf(acc.m - m) + expf(v - m);
            acc.m = m;
        }
    } else {
        // Same update, split into "rescale if the max grew" and "add the new term", so the sum can be any type.
        typename SumOf<ACC>::type sum;
        float m = -INFINITY;
        for (int i = threadIdx.x; i < cols; i += BLOCK) {
            const float v = xr[i];
            if (v == -INFINITY) continue;  // masked entries contribute 0, as in the other kernels
            if (v > m) {                   // new max: bring everything summed so far to the new reference point
                sum.rescale(expf(m - v));  // first element: m = -inf, f = exp(-inf) = 0, and the sum is still 0
                m = v;
            }
            sum.add(expf(v - m));          // a NaN input fails v > m, gives expf(NaN) = NaN here: the row becomes NaN
        }
        acc = MS{m, sum.total()};          // a thread with no elements gives (-inf, 0): "empty" for msMerge
    }
    acc = blockReduceMS(acc);              // from here on identical to online_softmax_kernel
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
    if (online)  // default: Kahan per-thread sum (accuracy study: 8.5x lower long-row error than serial, same speed)
        online_softmax_acc_kernel<kBlock, kKahan><<<(unsigned)rows, kBlock, 0, stream>>>(x.data_ptr<float>(), y.data_ptr<float>(), cols);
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

// Experiment-only entry point for the long-row accuracy study: variant 0 SERIAL, 1 KAHAN, 2 PAIRWISE, 3 FP64.
// Same checks and launch shape as softmax_impl.
torch::Tensor softmax_variant_forward(torch::Tensor x, int64_t variant) {
    CHECK_INPUT(x);
    TORCH_CHECK(x.dim() >= 1 && x.size(-1) > 0, "x must have a non-empty last dim");
    TORCH_CHECK(variant >= 0 && variant <= 3, "variant must be 0 (serial), 1 (kahan), 2 (pairwise) or 3 (fp64)");
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    const int cols = (int)x.size(-1);
    const int64_t rows = x.numel() / cols;
    if (rows == 0) return y;
    TORCH_CHECK(rows <= INT32_MAX, "too many rows");
    auto stream = at::cuda::getCurrentCUDAStream();
    const float* xp = x.data_ptr<float>();
    float* yp = y.data_ptr<float>();
    switch (variant) {
        case 0: online_softmax_acc_kernel<kBlock, kSerial><<<(unsigned)rows, kBlock, 0, stream>>>(xp, yp, cols); break;
        case 1: online_softmax_acc_kernel<kBlock, kKahan><<<(unsigned)rows, kBlock, 0, stream>>>(xp, yp, cols); break;
        case 2: online_softmax_acc_kernel<kBlock, kPairwise><<<(unsigned)rows, kBlock, 0, stream>>>(xp, yp, cols); break;
        default: online_softmax_acc_kernel<kBlock, kFp64><<<(unsigned)rows, kBlock, 0, stream>>>(xp, yp, cols); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return y;
}
