"""Fused fp32 CUDA kernels: RMSNorm (+ residual), online softmax, tiled attention."""
import torch  # noqa: F401  (loads libtorch before the extension)

from . import _C

__all__ = ["rmsnorm", "add_rmsnorm", "softmax", "softmax3", "attention", "attention_version",
           "softmax_1exp", "attention_variant", "softmax_variant",
           "SOFTMAX_VARIANTS"]


def rmsnorm(x, w, eps=1e-6):
    """y = x / sqrt(mean(x^2, -1) + eps) * w."""
    return _C.rmsnorm(x, w, eps)


def add_rmsnorm(x, residual, w, eps=1e-6):
    """residual <- x + residual (in place); returns RMSNorm(residual) * w."""
    return _C.add_rmsnorm(x, residual, w, eps)


def softmax(x):
    """Softmax over the last dim, one-pass online max/sum."""
    return _C.softmax(x)


def softmax3(x):
    """Softmax over the last dim, classic three-pass (ablation baseline)."""
    return _C.softmax3(x)


def attention(q, k, v, causal=False):
    """softmax(q k^T / sqrt(d)) v for [..., N, D] tensors, D in {32, 64}. Uses v2, the fastest version measured (README)."""
    return _C.attention(q, k, v, causal)


def attention_version(q, k, v, causal, version):
    """Same as attention() with an explicit kernel version: 1, 2 or 3."""
    return _C.attention_version(q, k, v, causal, version)


# ---- Experiment-only variants (bench/gaps.py). The functions above are the library; these exist to measure things.


def softmax_1exp(x):
    """Online softmax that calls expf once per element when the running max doesn't change (G20)."""
    return _C.softmax_1exp(x)


def attention_variant(q, k, v, causal, version, Bc, fastexp=False):
    """Attention v1 (Bc 32/64) or v2 (Bc 16/32/64) at an explicit tile size; fastexp=True is v2 with __expf (Bc 32)."""
    return _C.attention_variant(q, k, v, causal, version, Bc, fastexp)


# Long-row accuracy study (bench/softmax_accuracy.py): how each thread adds up its own terms in online softmax.
SOFTMAX_VARIANTS = {"serial": 0, "kahan": 1, "pairwise": 2, "fp64": 3}


def softmax_variant(x, variant):
    """Online softmax with the per-thread sum done as 'serial' (= softmax), 'kahan', 'pairwise' or 'fp64'."""
    return _C.softmax_variant(x, SOFTMAX_VARIANTS[variant] if isinstance(variant, str) else int(variant))
