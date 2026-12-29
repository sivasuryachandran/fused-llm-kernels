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


# ---- accuracy-study variants (same bounds as tests/test_softmax_variants.py; see that file for the derivation) ----
from numpy_port import VARIANTS, online_softmax_variant_port  # noqa: E402

_U = 2.0 ** -24


def _rowsum_tol(variant, cols):
    import math

    n_t = max(1, math.ceil(cols / 256))
    acc = {"serial": n_t - 1, "kahan": 2, "fp64": 0,
           "pairwise": min(n_t, 8) - 1 + max(0, math.ceil(math.log2(max(1, n_t / 8))))}[variant]
    return (acc + 2 * 8 + 6) * _U


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("cols", [1, 31, 1000, 65536, 262144])
def test_softmax_variant_port_bound(variant, cols):
    x = (5 * np.random.default_rng(cols).standard_normal((4, cols))).astype(np.float32)
    y = online_softmax_variant_port(x, variant)
    rs = np.abs(y.astype(np.float64).sum(-1) - 1).max()
    assert rs <= _rowsum_tol(variant, cols), (variant, cols, rs)
    span = float((x.max(-1, keepdims=True) - x).max())
    assert np.abs(y - softmax64(x)).max() <= _rowsum_tol(variant, cols) + span * _U


def test_softmax_variant_port_serial_is_original():
    x = (5 * np.random.default_rng(1).standard_normal((3, 70000))).astype(np.float32)
    assert np.array_equal(online_softmax_variant_port(x, "serial"), online_softmax_port(x))


def test_softmax_variant_port_compensation_helps_on_long_rows():
    # Not a bound: the design claim the study tests. On 262K columns the compensated and float64 sums must land
    # closer to 1 than the serial float sum (NumPy-port result: 1.44e-6 serial vs ~1.1e-7, measured before this test).
    x = (5 * np.random.default_rng(7).standard_normal((8, 262144))).astype(np.float32)
    rs = {v: np.abs(online_softmax_variant_port(x, v).astype(np.float64).sum(-1) - 1).max() for v in VARIANTS}
    assert rs["kahan"] < rs["serial"] and rs["fp64"] < rs["serial"], rs


@pytest.mark.parametrize("variant", VARIANTS)
def test_softmax_variant_port_special(variant):
    x = np.random.default_rng(2).standard_normal((2, 1000)).astype(np.float32)
    x[:, 17] = -np.inf
    y = online_softmax_variant_port(x, variant)
    assert (y[:, 17] == 0).all() and np.abs(y - softmax64(x)).max() <= 1e-6
    assert np.isnan(online_softmax_variant_port(np.full((1, 64), -np.inf, np.float32), variant)).all()
    r = np.linspace(-20, 20, 65536, dtype=np.float32)[None]  # max grows at every element: rescale every add
    yr = online_softmax_variant_port(r, variant)
    assert abs(yr.astype(np.float64).sum() - 1) <= _rowsum_tol(variant, 65536)
