# Kernels launched by PyTorch's unfused add + RMSNorm (G5)

GPU: NVIDIA GeForce RTX 4090 | torch 2.6.0+cu124 (CUDA 12.4) | date 2026-12-28

`F.rms_norm` available: True. Shape 4096 × 2048, fp32, one call, after one warm-up call.

## x + r: 1 kernel launches

| Kernel | Calls | GPU time (µs) |
| --- | ---: | ---: |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul> >(int, at::` | 1 | 100.2 |

## F.rms_norm(h): 6 kernel launches

| Kernel | Calls | GPU time (µs) |
| --- | ---: | ---: |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::pow_tensor_scalar_kernel_impl<float` | 1 | 60.8 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsi` | 1 | 13.5 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char*, 2ul> >(int` | 1 | 1.1 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase&)::{lambda()#2}::` | 1 | 1.1 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, f` | 2 | 47.2 |

## F.rms_norm(x + r) (the baseline bench.py times): 7 kernel launches

| Kernel | Calls | GPU time (µs) |
| --- | ---: | ---: |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul> >(int, at::` | 1 | 108.7 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::pow_tensor_scalar_kernel_impl<float` | 1 | 28.3 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsi` | 1 | 10.2 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char*, 2ul> >(int` | 1 | 1.0 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::rsqrt_kernel_cuda(at::TensorIteratorBase&)::{lambda()#2}::` | 1 | 1.1 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, f` | 2 | 41.5 |

Correctness of the timed baseline vs float64: 2.15e-07 (bound 1e-05).
