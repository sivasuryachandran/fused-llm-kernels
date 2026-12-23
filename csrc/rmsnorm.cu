// RMSNorm and fused residual-add + RMSNorm.
//
//   h = x (+ residual)          residual <- h   (only in the fused version)
//   y = h / sqrt(mean(h^2) + eps) * w
//
// One block per row (token). The fused version reads x and residual once, writes the new
// residual stream and y, so it moves ~16*H bytes per row instead of ~24*H for "x + r" followed
// by a separate RMSNorm.
//
// Why this is a memory problem, not a math problem: per element we do about 4 flops (add, square, two
// multiplies) but move 12-16 bytes. Any GPU can do far more than 1 flop per byte moved, so the speed limit is
// DRAM bandwidth. Everything below is about touching memory as few times, and as efficiently, as possible.
#include "common.cuh"

namespace {

// 256 threads = 8 warps per block. Enough threads to keep many loads in flight per row, and a multiple of 32
// as blockReduce requires. With H = 2048 and float4, each thread handles 2 vectors (8 floats) per row.
constexpr int kBlock = 256;

// Vectorized path: H % 4 == 0 and all pointers 16-byte aligned.
//
// Thread mapping: one block per row, so the whole row's reduction stays inside one block and needs no
// communication between blocks. Thread t handles float4 elements t, t+256, t+512, ...
// That "block-stride" loop means that at each iteration consecutive threads read consecutive 16-byte chunks,
// so a warp reads 512 contiguous bytes: fully coalesced.
//
// HAS_RES is a template parameter, not a runtime flag, so the compiler builds two kernels and deletes the
// residual code entirely from the plain RMSNorm one: no branch at run time.
// __launch_bounds__(BLOCK) tells the compiler the block size, so it can budget registers per thread for it.
template <int BLOCK, bool HAS_RES>
__global__ void __launch_bounds__(BLOCK)
rmsnorm_vec4_kernel(const float* __restrict__ x, float* __restrict__ residual,
                    const float* __restrict__ w, float* __restrict__ y, int H, float eps) {
    // size_t, because rows * H can exceed 2^31 for large batches and an int offset would overflow.
    const size_t off = (size_t)blockIdx.x * H;
    // View the row as float4: one 16-byte load instruction instead of four 4-byte ones. Fewer instructions per
    // byte makes it easier to keep the memory system busy enough to approach peak bandwidth.
    const float4* x4 = reinterpret_cast<const float4*>(x + off);
    float4* r4 = HAS_RES ? reinterpret_cast<float4*>(residual + off) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* y4 = reinterpret_cast<float4*>(y + off);
    const int H4 = H >> 2;  // number of float4s in a row (H / 4)

    // Pass 1: compute h (adding the residual if fused), store the new residual, and accumulate this thread's
    // share of sum(h^2) in a register.
    float ss = 0.f;
    for (int i = threadIdx.x; i < H4; i += BLOCK) {
        float4 h = x4[i];
        if (HAS_RES) {
            const float4 b = r4[i];
            h = make_float4(h.x + b.x, h.y + b.y, h.z + b.z, h.w + b.w);
            r4[i] = h;  // new residual stream, written once
        }
        ss += h.x * h.x + h.y * h.y + h.z * h.z + h.w * h.w;
    }
    // Combine the 256 per-thread partial sums into the row's sum of squares; every thread gets the result.
    // Summing as a tree (warp shuffles, then across warps) also keeps rounding error low: it grows like
    // log2(H) * eps instead of H * eps for one long serial sum.
    ss = blockReduce(ss, Sum{}, 0.f);
    // eps keeps an all-zero row from dividing by zero (output 0, not NaN). rsqrtf is the GPU's fast
    // reciprocal square root: one instruction instead of a sqrt followed by a divide.
    const float inv = rsqrtf(ss / (float)H + eps);

    // Pass 2: scale and write y. The row is read again here; the second read mostly hits L2 cache, not DRAM.
    for (int i = threadIdx.x; i < H4; i += BLOCK) {
        // Same thread wrote r4[i] in the first loop, so there is no cross-thread race.
        // (Thread t visits the same indices i in both loops, so it reads back only what it wrote itself.)
        const float4 h = HAS_RES ? r4[i] : x4[i];
        // w is the same for every row, so after the first few blocks it lives in L2 and costs almost no DRAM traffic.
        const float4 g = w4[i];
        y4[i] = make_float4(h.x * inv * g.x, h.y * inv * g.y, h.z * inv * g.z, h.w * inv * g.w);
    }
}

// Scalar fallback for any H or alignment.
// Same algorithm and thread mapping, one float at a time. Used when H isn't a multiple of 4 or a tensor view
// starts at an address that isn't 16-byte aligned, where float4 loads would be illegal.
template <int BLOCK, bool HAS_RES>
__global__ void __launch_bounds__(BLOCK)
rmsnorm_scalar_kernel(const float* __restrict__ x, float* __restrict__ residual,
                      const float* __restrict__ w, float* __restrict__ y, int H, float eps) {
    const size_t off = (size_t)blockIdx.x * H;
    const float* xr = x + off;
    float* rr = HAS_RES ? residual + off : nullptr;
    float* yr = y + off;

    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += BLOCK) {
        float h = xr[i];
        if (HAS_RES) { h += rr[i]; rr[i] = h; }
        ss += h * h;
    }
    ss = blockReduce(ss, Sum{}, 0.f);
    const float inv = rsqrtf(ss / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += BLOCK) {
        const float h = HAS_RES ? rr[i] : xr[i];
        yr[i] = h * inv * w[i];
    }
}

// Host side: treat any [..., H] tensor as [rows, H], pick the vectorized or scalar kernel, and launch one block per row.
template <bool HAS_RES>
void launch_rmsnorm(const torch::Tensor& x, float* residual, const torch::Tensor& w, torch::Tensor& y,
                    double eps) {
    const int H = (int)x.size(-1);
    const int64_t rows = x.numel() / H;
    if (rows == 0) return;
    TORCH_CHECK(rows <= INT32_MAX, "too many rows");
    const float* xp = x.data_ptr<float>();
    const float* wp = w.data_ptr<float>();
    float* yp = y.data_ptr<float>();
    // Launch on PyTorch's current stream, so the kernel is ordered correctly with the surrounding PyTorch ops.
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool vec = (H % 4 == 0) && is_aligned16(xp) && is_aligned16(wp) && is_aligned16(yp) &&
                     (!HAS_RES || is_aligned16(residual));
    if (vec)
        rmsnorm_vec4_kernel<kBlock, HAS_RES><<<(unsigned)rows, kBlock, 0, stream>>>(xp, residual, wp, yp, H, (float)eps);
    else
        rmsnorm_scalar_kernel<kBlock, HAS_RES><<<(unsigned)rows, kBlock, 0, stream>>>(xp, residual, wp, yp, H, (float)eps);
    CUDA_CHECK(cudaGetLastError());
}

void check_norm_args(const torch::Tensor& x, const torch::Tensor& w) {
    CHECK_INPUT(x);
    CHECK_INPUT(w);
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dim");
    TORCH_CHECK(w.dim() == 1 && w.size(0) == x.size(-1), "w must be 1-D of size x.size(-1)");
    TORCH_CHECK(x.size(-1) > 0, "hidden size must be > 0");
    TORCH_CHECK(x.device() == w.device(), "x and w must be on the same device");
}

}  // namespace

// y = RMSNorm(x) * w
torch::Tensor rmsnorm_forward(torch::Tensor x, torch::Tensor w, double eps) {
    check_norm_args(x, w);
    // Make the tensor's GPU the current device, in case it isn't GPU 0.
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    launch_rmsnorm<false>(x, nullptr, w, y, eps);
    return y;
}

// residual <- x + residual (in place); returns y = RMSNorm(residual) * w
// In place, like a transformer's residual stream: the caller keeps using `residual` for the next layer,
// and writing it here saves a separate add kernel and one full read and write of the hidden state.
torch::Tensor add_rmsnorm_forward(torch::Tensor x, torch::Tensor residual, torch::Tensor w, double eps) {
    check_norm_args(x, w);
    CHECK_INPUT(residual);
    TORCH_CHECK(residual.sizes() == x.sizes(), "residual must have the same shape as x");
    TORCH_CHECK(residual.device() == x.device(), "residual must be on the same device as x");
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    launch_rmsnorm<true>(x, residual.data_ptr<float>(), w, y, eps);
    return y;
}
