"""CPU-only checks of the kernel algorithms via the NumPy ports (no GPU needed). Same tolerances as the CUDA tests."""
import numpy as np
import pytest
from numpy_port import attention_port, online_softmax_port, rmsnorm_port


def softmax64(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(-1, keepdims=True)


def attention64(q, k, v, causal):
    q, k, v = (a.astype(np.float64) for a in (q, k, v))
    s = q @ k.transpose(0, 2, 1) / np.sqrt(q.shape[-1])
    if causal:
        n = s.shape[-1]
        s = np.where(np.triu(np.ones((n, n), bool), 1), -np.inf, s)
    return softmax64(s) @ v


@pytest.mark.parametrize("H", [4, 6, 896, 2048, 8192])
@pytest.mark.parametrize("res", [False, True])
def test_rmsnorm_port(H, res):
    rng = np.random.default_rng(H)
    x = rng.standard_normal((7, H)).astype(np.float32)
    r = rng.standard_normal((7, H)).astype(np.float32) if res else None
    w = (rng.random(H) + 0.5).astype(np.float32)
    y, h = rmsnorm_port(x, w, 1e-6, r)
    h64 = x.astype(np.float64) + (0 if r is None else r.astype(np.float64))
    ref = h64 / np.sqrt((h64 ** 2).mean(-1, keepdims=True) + 1e-6) * w
    err = (np.abs(y - ref) / np.abs(ref).max(-1, keepdims=True)).max()
    assert err < 1e-5
    if res:
        np.testing.assert_array_equal(h, x + r)


def test_rmsnorm_port_zeros():
    y, _ = rmsnorm_port(np.zeros((2, 64), np.float32), np.ones(64, np.float32))
    assert np.isfinite(y).all() and (y == 0).all()


@pytest.mark.parametrize("cols", [1, 31, 32, 33, 1000, 4096, 32768])
def test_softmax_port(cols):
    x = (3 * np.random.default_rng(cols).standard_normal((3, cols))).astype(np.float32)
    y = online_softmax_port(x)
    assert np.abs(y - softmax64(x)).max() <= 1e-6
    assert np.abs(y.astype(np.float64).sum(-1) - 1).max() <= 1e-5


def test_softmax_port_special():
    x = (1e4 + np.random.default_rng(0).standard_normal((2, 1000))).astype(np.float32)
    assert np.abs(online_softmax_port(x) - softmax64(x)).max() <= 1e-6
    x = np.random.default_rng(1).standard_normal((2, 100)).astype(np.float32)
    x[:, 17] = -np.inf
    y = online_softmax_port(x)
    assert (y[:, 17] == 0).all() and np.abs(y - softmax64(x)).max() <= 1e-6
    assert np.isnan(online_softmax_port(np.full((1, 64), -np.inf, np.float32))).all()


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("N", [1, 17, 63, 64, 65, 130])
@pytest.mark.parametrize("causal", [False, True])
def test_attention_port(version, N, causal):
    rng = np.random.default_rng(1234 + N)
    q, k, v = (rng.standard_normal((2, N, 64)).astype(np.float32) for _ in range(3))
    out = attention_port(q, k, v, causal, version)
    err = np.abs(out - attention64(q, k, v, causal)).max()
    assert err < 2e-5, f"v{version} err {err:.3e}"


@pytest.mark.parametrize("version", [1, 2])
def test_attention_port_sharp(version):
    rng = np.random.default_rng(7)
    q, k, v = (rng.standard_normal((1, 97, 64)).astype(np.float32) for _ in range(3))
    q *= 100
    # fp32 rounding of a score of size S is ~S*eps in the exponent: widen the bound by that (see README)
    smax = np.abs(q.astype(np.float64) @ k[0].astype(np.float64).T).max() / 8
    tol = 2e-5 + np.finfo(np.float32).eps * smax
    for causal in (False, True):
        out = attention_port(q, k, v, causal, version)
        assert np.abs(out - attention64(q, k, v, causal)).max() < tol
