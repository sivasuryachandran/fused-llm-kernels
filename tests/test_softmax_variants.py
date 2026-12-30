"""Accuracy-study variants of the online softmax (fk.softmax_variant): serial, kahan, pairwise, fp64.

Each test compares against torch.softmax in float64 of the same float32 input. Tolerances come from error bounds,
written out below, not from what the kernel happened to measure.

Notation: u = 2^-24 ~ 5.96e-8 (float32 unit roundoff). One block of B = 256 threads per row, so each thread sums
n_t = ceil(cols / 256) terms, then the 256 per-thread (max, sum) pairs merge in a log2(256) = 8-level float tree.

Row-sum bound. sum(y) - 1 = (sum of e_i * inv) - 1. Its error has three parts:
  (a) the per-thread accumulation, the only part the variants change (standard worst-case bounds):
        serial    ~ (n_t - 1) * u          each add can round, errors grow with the count
        pairwise  ~ (7 + log2(n_t / 8)) * u   7 serial adds inside a chunk of 8, then a binary tree over chunks
        kahan     ~ 2 * u                   compensated (Neumaier) sum, independent of n_t
        fp64      ~ 0 * u                   accumulated in double; one rounding to float at the end (counted in c)
  (b) the shared float tree: 8 levels, each level a multiply by exp(m_a - m) and an add  -> ~ 2 * 8 * u
  (c) the output: inverse 1/s, rounding the sum to float, y_i = e_i * inv, plus expf's own error (~2 ulp)
        -> ~ 6 * u per output; outputs are positive and sum to 1, so their weighted sum keeps the same bound.
  Total tolerance = (a + 16 + 6) * u. These are worst cases; typical errors are far smaller (random signs cancel).
Max absolute error per output is bounded by (row-sum bound) * max(y) + the argument rounding of x - m; with
max(y) <= 1 we reuse the row-sum bound plus |x - m|max * u for the argument (expf(v - m) sees v - m rounded).
"""
import math

import pytest
import torch
from conftest import requires_cuda
from reference import softmax_ref

pytestmark = requires_cuda

U = 2.0 ** -24
B = 256
VARIANTS = ["serial", "kahan", "pairwise", "fp64"]
COLS = [1, 31, 256, 1000, 4096, 32768, 262144]


def accum_ulps(variant, cols):
    n_t = max(1, math.ceil(cols / B))
    if variant == "serial":
        return n_t - 1
    if variant == "pairwise":
        return min(n_t, 8) - 1 + max(0, math.ceil(math.log2(max(1, n_t / 8))))
    if variant == "kahan":
        return 2
    return 0  # fp64


def rowsum_tol(variant, cols):
    return (accum_ulps(variant, cols) + 2 * 8 + 6) * U


def check(y, x, variant):
    cols = x.shape[-1]
    ref = softmax_ref(x)
    rs = (y.double().sum(-1) - 1).abs().max().item()
    assert rs <= rowsum_tol(variant, cols), f"{variant} cols={cols} row-sum err {rs:.3e} > {rowsum_tol(variant, cols):.3e}"
    span = (x.max(-1, keepdim=True).values - x).masked_fill(torch.isinf(x), 0).max().item()  # largest |x - m|
    abs_tol = rowsum_tol(variant, cols) + span * U
    err = (y.double() - ref).abs().max().item()
    assert err <= abs_tol, f"{variant} cols={cols} max abs err {err:.3e} > {abs_tol:.3e}"


@pytest.mark.parametrize("cols", COLS)
@pytest.mark.parametrize("rows", [1, 7, 64])
def test_softmax_default_is_kahan(fk, rows, cols):
    # fk.softmax launches the KAHAN instantiation since the accuracy study; any difference means the default changed.
    # (Before the switch this test checked that SERIAL was bit-identical to fk.softmax, and it passed on the GPU.)
    g = torch.Generator(device="cuda").manual_seed(rows * 131 + cols)
    x = 5 * torch.randn(rows, cols, device="cuda", generator=g)
    assert torch.equal(fk.softmax_variant(x, "kahan"), fk.softmax(x))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("cols", COLS)
@pytest.mark.parametrize("scale", [1.0, 5.0])
def test_random_within_bound(fk, variant, cols, scale):
    g = torch.Generator(device="cuda").manual_seed(cols * 7 + int(scale))
    x = scale * torch.randn(16, cols, device="cuda", generator=g)
    check(fk.softmax_variant(x, variant), x, variant)


@pytest.mark.parametrize("variant", VARIANTS)
def test_ascending_ramp_rescales_every_step(fk, variant):
    # The max grows at every element a thread reads, so every add follows a rescale: the path where a Kahan
    # compensation term that is not rescaled with the sum would show up.
    cols = 262144
    x = torch.linspace(-20, 20, cols, device="cuda").repeat(4, 1)
    check(fk.softmax_variant(x, variant), x, variant)


@pytest.mark.parametrize("variant", VARIANTS)
def test_outliers_within_bound(fk, variant):
    # The "hard" distribution of the harness: a few huge entries, the running max jumps by ~20 mid-row.
    g = torch.Generator(device="cuda").manual_seed(5)
    x = torch.randn(8, 131072, device="cuda", generator=g)
    pos = torch.randint(0, 131072, (8, 8), device="cuda", generator=g)
    x.scatter_(1, pos, 20 + 5 * torch.rand(8, 8, device="cuda", generator=g))
    check(fk.softmax_variant(x, variant), x, variant)


@pytest.mark.parametrize("variant", VARIANTS)
def test_large_values_no_overflow(fk, variant):
    x = torch.full((2, 4096), 1e30, device="cuda")
    x[:, 5] = 1e30 + 1e24
    y = fk.softmax_variant(x, variant)
    assert torch.isfinite(y).all()
    assert torch.allclose(y.double(), softmax_ref(x), atol=1e-6)


@pytest.mark.parametrize("variant", VARIANTS)
def test_one_neg_inf_gives_zero(fk, variant):
    x = torch.randn(3, 1000, device="cuda")
    x[:, 17] = float("-inf")
    y = fk.softmax_variant(x, variant)
    assert (y[:, 17] == 0).all()
    check(y, x, variant)


@pytest.mark.parametrize("variant", VARIANTS)
def test_all_neg_inf_is_nan_like_pytorch(fk, variant):
    # A fully masked row has no softmax; PyTorch returns NaN and so does fk.softmax. Keep the same contract.
    x = torch.full((2, 4096), float("-inf"), device="cuda")
    assert torch.isnan(fk.softmax_variant(x, variant)).all()


@pytest.mark.parametrize("variant", VARIANTS)
def test_threads_with_no_elements(fk, variant):
    # cols < 256: most threads see nothing and must contribute the identity (-inf, 0) to the tree.
    x = torch.randn(5, 3, device="cuda")
    check(fk.softmax_variant(x, variant), x, variant)


def test_variant_by_number_and_bad_variant(fk):
    x = torch.randn(2, 100, device="cuda")
    assert torch.equal(fk.softmax_variant(x, 1), fk.softmax_variant(x, "kahan"))
    with pytest.raises(Exception):
        fk.softmax_variant(x, 4)
    with pytest.raises(Exception):
        fk.softmax_variant(x, "fast")
