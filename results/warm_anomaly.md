# The warm-PyTorch anomaly at 1K tokens (G7)

GPU: NVIDIA GeForce RTX 4090 | torch 2.6.0+cu124 (CUDA 12.4) | date 2026-12-28

`F.rms_norm(x + r)` at 1,024 × 2,048 fp32. The old run timed warm at 104.5 µs and cold at 61.4 µs.

## Five repeats (median of 100 timed calls each, µs)

| Repeat | Warm | Cold (write flush) | Cold (read flush) | Warm, kernels pre-queued behind a spin kernel |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 92.2 | 62.5 | 47.1 | 33.8 |
| 2 | 91.6 | 61.4 | 47.1 | 33.8 |
| 3 | 91.0 | 61.4 | 47.1 | 33.8 |
| 4 | 90.7 | 61.3 | 47.1 | 33.8 |
| 5 | 90.1 | 61.4 | 47.1 | 33.8 |

## Timeline (torch.profiler, 20 iterations per mode, flush kernels excluded)

**warm**: per iteration the GPU spends 29.2 µs running kernels over a 108.4 µs span from the first kernel's start to the last kernel's end (79.2 µs idle between kernels).

| Kernel | Calls per iteration | GPU time per iteration (µs) |
| --- | ---: | ---: |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul> >` | 1 | 6.1 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::pow_tensor_scalar_kernel_` | 1 | 4.9 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, fl` | 1 | 4.3 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char*, ` | 1 | 1.0 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase&)::{lam` | 1 | 1.0 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float` | 2 | 12.0 |

**cold_write_flush**: per iteration the GPU spends 57.3 µs running kernels over a 61.1 µs span from the first kernel's start to the last kernel's end (3.8 µs idle between kernels).

| Kernel | Calls per iteration | GPU time per iteration (µs) |
| --- | ---: | ---: |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul> >` | 1 | 30.2 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::pow_tensor_scalar_kernel_` | 1 | 7.3 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, fl` | 1 | 4.8 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char*, ` | 1 | 1.0 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase&)::{lam` | 1 | 1.0 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float` | 2 | 13.1 |

Chrome traces: `logs/gaps_run/warm_anomaly_trace_warm.json`, `logs/gaps_run/warm_anomaly_trace_cold_write_flush.json`.

Correctness of the timed op vs float64: 2.19e-07 (bound 1e-05).
