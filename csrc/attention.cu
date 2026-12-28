// Tiled fused attention forward (FlashAttention-style), fp32, no N x N score matrix in memory.
//
// Q, K, V, O: [..., N, D] contiguous, flattened to [BH, N, D]. grid: (ceil(N / Br), BH), block: Br threads.
// Every version streams K and V through shared memory in tiles of Bc rows and keeps an online-softmax
// accumulator (m, l, o[D]) per query row, so global traffic is O(N * D) per head instead of O(N^2).
//
//   v1  one thread per query row; rescale o after every key                     (baseline)
//   v2  per-tile rescale: compute the Bc scores of a tile, take the tile max once, rescale o once per tile
//   v3  v2 + coalesced Q loads and O stores through padded shared memory
//
// All versions assume Nq == Nk (self-attention) when causal.
#include "common.cuh"

namespace {

constexpr int kBr = 64;  // query rows per block = threads per block

// ---------------------------------------------------------------------------------------------
// v1
// ---------------------------------------------------------------------------------------------
template <int D, int Bc>
__global__ void __launch_bounds__(kBr)
flash_attn_fwd_v1(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                  float* __restrict__ O, int N, float scale, bool causal) {
    const size_t base = (size_t)blockIdx.y * N * D;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float Ks[Bc][D];
    __shared__ float Vs[Bc][D];

    float q[D], o[D];
    float m = -INFINITY, l = 0.f;
    if (row < N) {
#pragma unroll
        for (int d = 0; d < D; ++d) { q[d] = Q[base + (size_t)row * D + d] * scale; o[d] = 0.f; }
    }
    // causal: keys beyond the last row of this block are masked for every row, skip those tiles
    const int kvEnd = causal ? min(N, (int)((blockIdx.x + 1) * blockDim.x)) : N;

    for (int j0 = 0; j0 < kvEnd; j0 += Bc) {
        for (int idx = threadIdx.x; idx < Bc * D; idx += blockDim.x) {  // coalesced cooperative load
            const int r = idx / D, c = idx % D, kr = j0 + r;
            Ks[r][c] = (kr < N) ? K[base + (size_t)kr * D + c] : 0.f;
            Vs[r][c] = (kr < N) ? V[base + (size_t)kr * D + c] : 0.f;
        }
        __syncthreads();
        if (row < N) {
            for (int r = 0; r < Bc; ++r) {
                const int kr = j0 + r;
                if (kr >= N || (causal && kr > row)) break;
                float s = 0.f;
#pragma unroll
                for (int d = 0; d < D; ++d) s += q[d] * Ks[r][d];  // all threads read the same address: broadcast
                const float m_new = fmaxf(m, s);
                const float corr = expf(m - m_new), p = expf(s - m_new);
                l = l * corr + p;
#pragma unroll
                for (int d = 0; d < D; ++d) o[d] = o[d] * corr + p * Vs[r][d];
                m = m_new;
            }
        }
        __syncthreads();  // tile fully used before it is overwritten
    }
    if (row < N) {
        const float inv = 1.f / l;
#pragma unroll
        for (int d = 0; d < D; ++d) O[base + (size_t)row * D + d] = o[d] * inv;
    }
}

// ---------------------------------------------------------------------------------------------
// Shared tile body for v2/v3: process one K/V tile with a single rescale of o.
// ---------------------------------------------------------------------------------------------
template <int D, int Bc>
__device__ __forceinline__ void tile_update(const float (&q)[D], float (&o)[D], float& m, float& l,
                                            const float (*Ks)[D], const float (*Vs)[D], int nvalid) {
    float s[Bc];
    float tmax = -INFINITY;
#pragma unroll
    for (int r = 0; r < Bc; ++r) {
        float acc = 0.f;
        if (r < nvalid) {
#pragma unroll
            for (int d = 0; d < D; ++d) acc += q[d] * Ks[r][d];
            tmax = fmaxf(tmax, acc);
        }
        s[r] = acc;
    }
    const float m_new = fmaxf(m, tmax);   // nvalid >= 1, so m_new is finite
    const float corr = expf(m - m_new);   // first tile: exp(-inf) = 0
    l *= corr;
#pragma unroll
    for (int d = 0; d < D; ++d) o[d] *= corr;
#pragma unroll
    for (int r = 0; r < Bc; ++r) {
        if (r < nvalid) {
            const float p = expf(s[r] - m_new);
            l += p;
#pragma unroll
            for (int d = 0; d < D; ++d) o[d] += p * Vs[r][d];
        }
    }
    m = m_new;
}

template <int D, int Bc>
__device__ __forceinline__ void load_kv_tile(const float* __restrict__ K, const float* __restrict__ V,
                                             float (*Ks)[D], float (*Vs)[D], size_t base, int j0, int N) {
    for (int idx = threadIdx.x; idx < Bc * D; idx += blockDim.x) {
        const int r = idx / D, c = idx % D, kr = j0 + r;
        Ks[r][c] = (kr < N) ? K[base + (size_t)kr * D + c] : 0.f;
        Vs[r][c] = (kr < N) ? V[base + (size_t)kr * D + c] : 0.f;
    }
}

__device__ __forceinline__ int valid_keys(int j0, int Bc, int N, int row, bool causal) {
    int n = min(Bc, N - j0);
    if (causal) n = min(n, row - j0 + 1);
    return n;
}

// ---------------------------------------------------------------------------------------------
// v2: per-tile rescale
// ---------------------------------------------------------------------------------------------
template <int D, int Bc>
__global__ void __launch_bounds__(kBr)
flash_attn_fwd_v2(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                  float* __restrict__ O, int N, float scale, bool causal) {
    const size_t base = (size_t)blockIdx.y * N * D;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float Ks[Bc][D];
    __shared__ float Vs[Bc][D];

    float q[D], o[D];
    float m = -INFINITY, l = 0.f;
    if (row < N) {
#pragma unroll
        for (int d = 0; d < D; ++d) { q[d] = Q[base + (size_t)row * D + d] * scale; o[d] = 0.f; }
    }
    const int kvEnd = causal ? min(N, (int)((blockIdx.x + 1) * blockDim.x)) : N;

    for (int j0 = 0; j0 < kvEnd; j0 += Bc) {
        load_kv_tile<D, Bc>(K, V, Ks, Vs, base, j0, N);
        __syncthreads();
        if (row < N) {
            const int nvalid = valid_keys(j0, Bc, N, row, causal);
            if (nvalid > 0) tile_update<D, Bc>(q, o, m, l, Ks, Vs, nvalid);
        }
        __syncthreads();
    }
    if (row < N) {
        const float inv = 1.f / l;
#pragma unroll
        for (int d = 0; d < D; ++d) O[base + (size_t)row * D + d] = o[d] * inv;
    }
}

// ---------------------------------------------------------------------------------------------
// v3: v2 + coalesced Q/O through shared memory. In v1/v2 thread t reads Q[row t][d]: consecutive
// threads are D floats apart, so each warp-wide load touches 32 different cache lines. Here the
// block loads its Br x D tile of Q with consecutive threads reading consecutive floats, then each
// thread copies its row out of shared memory. Rows are padded to D + 1 floats so that thread t
// reading QOs[t][d] hits bank (t + d) % 32: no bank conflicts. The same buffer stages O for the store.
// ---------------------------------------------------------------------------------------------
template <int D, int Bc>
__global__ void __launch_bounds__(kBr)
flash_attn_fwd_v3(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                  float* __restrict__ O, int N, float scale, bool causal) {
    const size_t base = (size_t)blockIdx.y * N * D;
    const int row0 = blockIdx.x * kBr;
    const int row = row0 + threadIdx.x;
    __shared__ float QOs[kBr][D + 1];
    __shared__ float Ks[Bc][D];
    __shared__ float Vs[Bc][D];

    for (int idx = threadIdx.x; idx < kBr * D; idx += blockDim.x) {
        const int r = idx / D, c = idx % D, qr = row0 + r;
        QOs[r][c] = (qr < N) ? Q[base + (size_t)qr * D + c] : 0.f;
    }
    __syncthreads();

    float q[D], o[D];
    float m = -INFINITY, l = 0.f;
#pragma unroll
    for (int d = 0; d < D; ++d) { q[d] = QOs[threadIdx.x][d] * scale; o[d] = 0.f; }

    const int kvEnd = causal ? min(N, row0 + kBr) : N;
    for (int j0 = 0; j0 < kvEnd; j0 += Bc) {
        load_kv_tile<D, Bc>(K, V, Ks, Vs, base, j0, N);
        __syncthreads();
        if (row < N) {
            const int nvalid = valid_keys(j0, Bc, N, row, causal);
            if (nvalid > 0) tile_update<D, Bc>(q, o, m, l, Ks, Vs, nvalid);
        }
        __syncthreads();
    }

    // Stage O in shared memory (QOs is free: every thread copied its q row before the first sync in the loop).
    const float inv = (row < N) ? 1.f / l : 0.f;
#pragma unroll
    for (int d = 0; d < D; ++d) QOs[threadIdx.x][d] = o[d] * inv;
    __syncthreads();
    for (int idx = threadIdx.x; idx < kBr * D; idx += blockDim.x) {
        const int r = idx / D, c = idx % D, orow = row0 + r;
        if (orow < N) O[base + (size_t)orow * D + c] = QOs[r][c];
    }
}

// ---------------------------------------------------------------------------------------------
// Experiment-only variant (G13): v2 with the fast hardware exponential.
// Identical to tile_update / flash_attn_fwd_v2 above except for ONE thing: expf(...) is replaced by __expf(...).
//   expf    accurate to ~1-2 ulp over the whole float range, implemented as a short instruction sequence
//   __expf  a hardware approximation (ex2.approx on the special-function unit after scaling by log2(e)):
//           fewer instructions, but its error grows with the size of the argument
// This answers "how much of the time is the exponential, and what does the fast one cost in accuracy?".
// setup.py's global flags are untouched (no --use_fast_math), so only this variant uses the fast exp.
// The default attention() still calls v2 with expf.
// ---------------------------------------------------------------------------------------------
template <int D, int Bc>
__device__ __forceinline__ void tile_update_fastexp(const float (&q)[D], float (&o)[D], float& m, float& l,
                                                    const float (*Ks)[D], const float (*Vs)[D], int nvalid) {
    float s[Bc];
    float tmax = -INFINITY;
#pragma unroll
    for (int r = 0; r < Bc; ++r) {
        float acc = 0.f;
        if (r < nvalid) {
#pragma unroll
            for (int d = 0; d < D; ++d) acc += q[d] * Ks[r][d];
            tmax = fmaxf(tmax, acc);
        }
        s[r] = acc;
    }
    const float m_new = fmaxf(m, tmax);
    const float corr = __expf(m - m_new);  // differs from tile_update: __expf instead of expf. exp(-inf) is still 0.
    l *= corr;
#pragma unroll
    for (int d = 0; d < D; ++d) o[d] *= corr;
#pragma unroll
    for (int r = 0; r < Bc; ++r) {
        if (r < nvalid) {
            const float p = __expf(s[r] - m_new);  // differs from tile_update: __expf instead of expf
            l += p;
#pragma unroll
            for (int d = 0; d < D; ++d) o[d] += p * Vs[r][d];
        }
    }
    m = m_new;
}

// Same as flash_attn_fwd_v2 line for line, except it calls tile_update_fastexp.
template <int D, int Bc>
__global__ void __launch_bounds__(kBr)
flash_attn_fwd_v2_fastexp(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                          float* __restrict__ O, int N, float scale, bool causal) {
    const size_t base = (size_t)blockIdx.y * N * D;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float Ks[Bc][D];
    __shared__ float Vs[Bc][D];

    float q[D], o[D];
    float m = -INFINITY, l = 0.f;
    if (row < N) {
#pragma unroll
        for (int d = 0; d < D; ++d) { q[d] = Q[base + (size_t)row * D + d] * scale; o[d] = 0.f; }
    }
    const int kvEnd = causal ? min(N, (int)((blockIdx.x + 1) * blockDim.x)) : N;

    for (int j0 = 0; j0 < kvEnd; j0 += Bc) {
        load_kv_tile<D, Bc>(K, V, Ks, Vs, base, j0, N);
        __syncthreads();
        if (row < N) {
            const int nvalid = valid_keys(j0, Bc, N, row, causal);
            if (nvalid > 0) tile_update_fastexp<D, Bc>(q, o, m, l, Ks, Vs, nvalid);  // the only change
        }
        __syncthreads();
    }
    if (row < N) {
        const float inv = 1.f / l;
#pragma unroll
        for (int d = 0; d < D; ++d) O[base + (size_t)row * D + d] = o[d] * inv;
    }
}

// ---------------------------------------------------------------------------------------------
// Experiment-only launcher (G13, G18, G21): the same kernels as launch() below, with the tile size Bc chosen
// at run time from a fixed list. No kernel logic changes here: each case is just another template instantiation.
//   v1 at Bc = 32 or 64   (G21: the library launches v1 at 64)
//   v2 at Bc = 16, 32, 64 (G18/G21: the library launches v2 at 32)
//   v2 with __expf at Bc = 32 (G13)
// Shared memory per block is 2 * Bc * D * 4 bytes: 32 KB at Bc = 64, D = 64, under the 48 KB static limit.
// ---------------------------------------------------------------------------------------------
template <int D>
void launch_variant(int version, int Bc, bool fastexp, const float* q, const float* k, const float* v, float* o,
                    int BH, int N, float scale, bool causal, cudaStream_t stream) {
    const dim3 grid((N + kBr - 1) / kBr, BH), block(kBr);
    if (fastexp) {
        TORCH_CHECK(version == 2 && Bc == 32, "fastexp variant exists only for v2 at Bc = 32");
        flash_attn_fwd_v2_fastexp<D, 32><<<grid, block, 0, stream>>>(q, k, v, o, N, scale, causal);
    } else if (version == 1 && Bc == 32) {
        flash_attn_fwd_v1<D, 32><<<grid, block, 0, stream>>>(q, k, v, o, N, scale, causal);
    } else if (version == 1 && Bc == 64) {
        flash_attn_fwd_v1<D, 64><<<grid, block, 0, stream>>>(q, k, v, o, N, scale, causal);
    } else if (version == 2 && Bc == 16) {
        flash_attn_fwd_v2<D, 16><<<grid, block, 0, stream>>>(q, k, v, o, N, scale, causal);
    } else if (version == 2 && Bc == 32) {
        flash_attn_fwd_v2<D, 32><<<grid, block, 0, stream>>>(q, k, v, o, N, scale, causal);
    } else if (version == 2 && Bc == 64) {
        flash_attn_fwd_v2<D, 64><<<grid, block, 0, stream>>>(q, k, v, o, N, scale, causal);
    } else {
        TORCH_CHECK(false, "no variant for version ", version, " with Bc = ", Bc);
    }
}

// ---------------------------------------------------------------------------------------------
// Host wrapper
// ---------------------------------------------------------------------------------------------
template <int D>
void launch(int version, const float* q, const float* k, const float* v, float* o, int BH, int N, float scale,
            bool causal, cudaStream_t stream) {
    const dim3 grid((N + kBr - 1) / kBr, BH), block(kBr);
    switch (version) {
        case 1: flash_attn_fwd_v1<D, 64><<<grid, block, 0, stream>>>(q, k, v, o, N, scale, causal); break;
        case 2: flash_attn_fwd_v2<D, 32><<<grid, block, 0, stream>>>(q, k, v, o, N, scale, causal); break;
        case 3: flash_attn_fwd_v3<D, 32><<<grid, block, 0, stream>>>(q, k, v, o, N, scale, causal); break;
        default: TORCH_CHECK(false, "unknown attention version ", version);
    }
}

}  // namespace

torch::Tensor attention_forward_version(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal,
                                        int64_t version) {
    CHECK_INPUT(q);
    CHECK_INPUT(k);
    CHECK_INPUT(v);
    TORCH_CHECK(q.dim() >= 2, "q must be [..., N, D]");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(), "q, k, v must have the same shape");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "q, k, v must be on the same device");
    const int64_t N = q.size(-2), D = q.size(-1);
    TORCH_CHECK(D == 32 || D == 64, "head dim must be 32 or 64, got ", D);
    TORCH_CHECK(N <= INT32_MAX, "sequence too long");
    const c10::cuda::CUDAGuard guard(q.device());
    auto o = torch::empty_like(q);
    if (q.numel() == 0) return o;
    const int64_t BH = q.numel() / (N * D);
    TORCH_CHECK(BH <= 65535, "batch*heads must be <= 65535 (grid.y limit)");
    const float scale = 1.f / sqrtf((float)D);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (D == 64)
        launch<64>((int)version, q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), o.data_ptr<float>(),
                   (int)BH, (int)N, scale, causal, stream);
    else
        launch<32>((int)version, q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), o.data_ptr<float>(),
                   (int)BH, (int)N, scale, causal, stream);
    CUDA_CHECK(cudaGetLastError());
    return o;
}

torch::Tensor attention_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    return attention_forward_version(q, k, v, causal, 2);  // v2 measured fastest on RTX 4090 (README)
}

// Experiment-only entry point for the variants above (G13, G18, G21). Same input checks as
// attention_forward_version; the default attention() and attention_version() paths are unchanged.
torch::Tensor attention_forward_variant(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal,
                                        int64_t version, int64_t Bc, bool fastexp) {
    CHECK_INPUT(q);
    CHECK_INPUT(k);
    CHECK_INPUT(v);
    TORCH_CHECK(q.dim() >= 2, "q must be [..., N, D]");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(), "q, k, v must have the same shape");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "q, k, v must be on the same device");
    const int64_t N = q.size(-2), D = q.size(-1);
    TORCH_CHECK(D == 32 || D == 64, "head dim must be 32 or 64, got ", D);
    TORCH_CHECK(N <= INT32_MAX, "sequence too long");
    const c10::cuda::CUDAGuard guard(q.device());
    auto o = torch::empty_like(q);
    if (q.numel() == 0) return o;
    const int64_t BH = q.numel() / (N * D);
    TORCH_CHECK(BH <= 65535, "batch*heads must be <= 65535 (grid.y limit)");
    const float scale = 1.f / sqrtf((float)D);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (D == 64)
        launch_variant<64>((int)version, (int)Bc, fastexp, q.data_ptr<float>(), k.data_ptr<float>(),
                           v.data_ptr<float>(), o.data_ptr<float>(), (int)BH, (int)N, scale, causal, stream);
    else
        launch_variant<32>((int)version, (int)Bc, fastexp, q.data_ptr<float>(), k.data_ptr<float>(),
                           v.data_ptr<float>(), o.data_ptr<float>(), (int)BH, (int)N, scale, causal, stream);
    CUDA_CHECK(cudaGetLastError());
    return o;
}
