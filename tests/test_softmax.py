import pytest
import torch
from conftest import requires_cuda
from reference import softmax_ref

pytestmark = requires_cuda

COLS = [1, 31, 32, 33, 1000, 4096, 32768]
ATOL = 1e-6
SUM_TOL = 1e-5


def check(y, x):
    ref = softmax_ref(x)
    err = (y.double() - ref).abs().max().item()
    assert err <= ATOL, f"max abs err {err:.3e}"
    assert (y.double().sum(-1) - 1).abs().max().item() <= SUM_TOL


@pytest.mark.parametrize("impl", ["softmax", "softmax3"])
@pytest.mark.parametrize("cols", COLS)
@pytest.mark.parametrize("rows", [1, 7, 512])
def test_random(fk, impl, rows, cols):
    g = torch.Generator(device="cuda").manual_seed(rows * 31 + cols)
    x = 3 * torch.randn(rows, cols, device="cuda", generator=g)
    check(getattr(fk, impl)(x), x)


@pytest.mark.parametrize("impl", ["softmax", "softmax3"])
def test_large_values_no_overflow(fk, impl):
    x = 1e4 + torch.randn(8, 1000, device="cuda")  # exp(1e4) overflows a naive implementation
    check(getattr(fk, impl)(x), x)


@pytest.mark.parametrize("impl", ["softmax", "softmax3"])
def test_all_equal(fk, impl):
    x = torch.full((4, 777), 2.5, device="cuda")
    y = getattr(fk, impl)(x)
    assert torch.allclose(y, torch.full_like(y, 1 / 777), atol=ATOL, rtol=0)


@pytest.mark.parametrize("impl", ["softmax", "softmax3"])
def test_one_neg_inf(fk, impl):
    x = torch.randn(4, 100, device="cuda")
    x[:, 17] = float("-inf")
    y = getattr(fk, impl)(x)
    assert (y[:, 17] == 0).all()
    check(y, x)


@pytest.mark.parametrize("impl", ["softmax", "softmax3"])
def test_all_neg_inf_is_nan_like_pytorch(fk, impl):
    x = torch.full((2, 64), float("-inf"), device="cuda")
    y = getattr(fk, impl)(x)
    assert torch.isnan(y).all() and torch.isnan(torch.softmax(x, -1)).all()


def test_nd_shape(fk):
    x = torch.randn(2, 14, 128, 128, device="cuda")
    y = fk.softmax(x)
    assert y.shape == x.shape
    check(y.view(-1, 128), x.view(-1, 128))


def test_deterministic(fk):
    x = torch.randn(256, 4096, device="cuda")
    assert torch.equal(fk.softmax(x), fk.softmax(x))
