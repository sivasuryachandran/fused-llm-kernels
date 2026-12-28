import pytest
import torch
from conftest import requires_cuda
from reference import rmsnorm_ref

pytestmark = requires_cuda

HS = [4, 6, 896, 2048, 4096, 8192]  # 6: not a multiple of 4 -> scalar path
ROWS = [1, 7, 512, 4096]
RTOL = 1e-5  # see README "Why these tolerances"


def max_rel_err(out, ref):
    return ((out.double() - ref).abs() / ref.abs().clamp_min(1e-6)).max().item()


def max_err_scaled(out, ref):
    # relative to the row's scale, robust when individual outputs are ~0
    scale = ref.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    return ((out.double() - ref).abs() / scale).max().item()


@pytest.mark.parametrize("H", HS)
@pytest.mark.parametrize("rows", ROWS)
def test_rmsnorm(fk, rows, H):
    g = torch.Generator(device="cuda").manual_seed(rows * 10007 + H)
    x = torch.randn(rows, H, device="cuda", generator=g)
    w = torch.rand(H, device="cuda", generator=g) + 0.5
    y = fk.rmsnorm(x, w, 1e-6)
    ref, _ = rmsnorm_ref(x, w, 1e-6)
    assert max_err_scaled(y, ref) < RTOL


@pytest.mark.parametrize("H", HS)
@pytest.mark.parametrize("rows", ROWS)
def test_add_rmsnorm(fk, rows, H):
    g = torch.Generator(device="cuda").manual_seed(rows * 7919 + H)
    x = torch.randn(rows, H, device="cuda", generator=g)
    r = torch.randn(rows, H, device="cuda", generator=g)
    w = torch.rand(H, device="cuda", generator=g) + 0.5
    r_in = r.clone()
    y = fk.add_rmsnorm(x, r, w, 1e-6)
    ref_y, ref_h = rmsnorm_ref(x, w, 1e-6, residual=r_in)
    # the residual stream is a single fp32 add: must be bit-exact with PyTorch's fp32 add
    assert torch.equal(r, x + r_in)
    assert max_err_scaled(y, ref_y) < RTOL


def test_zeros_give_zeros_not_nan(fk):
    x = torch.zeros(3, 2048, device="cuda")
    w = torch.ones(2048, device="cuda")
    y = fk.rmsnorm(x, w, 1e-6)
    assert torch.isfinite(y).all() and (y == 0).all()


def test_one_huge_value(fk):
    # sum of squares of 1e30 overflows fp32 (1e60): output is 0 everywhere, same as a naive fp32 formula.
    # Documented limitation; values up to ~1e18 are safe. Check a large-but-safe value precisely.
    x = torch.randn(4, 896, device="cuda")
    x[:, 3] = 1e15
    w = torch.ones(896, device="cuda")
    y = fk.rmsnorm(x, w, 1e-6)
    ref, _ = rmsnorm_ref(x, w, 1e-6)
    assert torch.isfinite(y).all()
    assert max_err_scaled(y, ref) < RTOL


def test_nd_input_and_unaligned_offset(fk):
    base = torch.randn(2 * 3 * 64 + 1, device="cuda")
    x = base[1:].view(2, 3, 64)  # storage offset of 1 float: not 16-byte aligned -> scalar path
    assert x.is_contiguous() and x.data_ptr() % 16 != 0
    w = torch.rand(64, device="cuda") + 0.5
    y = fk.rmsnorm(x, w, 1e-6)
    ref, _ = rmsnorm_ref(x, w, 1e-6)
    assert y.shape == x.shape
    assert max_err_scaled(y, ref) < RTOL


def test_deterministic(fk):
    x = torch.randn(512, 2048, device="cuda")
    w = torch.rand(2048, device="cuda")
    assert torch.equal(fk.rmsnorm(x, w), fk.rmsnorm(x, w))


def test_rejects_bad_input(fk):
    with pytest.raises(RuntimeError):
        fk.rmsnorm(torch.randn(4, 8), torch.ones(8))  # CPU
    with pytest.raises(RuntimeError):
        fk.rmsnorm(torch.randn(4, 8, device="cuda").half(), torch.ones(8, device="cuda").half())
    with pytest.raises(RuntimeError):
        fk.rmsnorm(torch.randn(4, 8, device="cuda"), torch.ones(7, device="cuda"))


# ---- G14: where does one huge entry break RMSNorm? Documents the limit; does not fix it.
# One entry of magnitude a makes sum(h^2) about a^2, which overflows fp32 (max ~3.4e38) once a > ~1.84e19.
# Then rsqrtf(inf) = 0 and every output becomes 0: silently wrong, not inf or NaN.
@pytest.mark.parametrize("mag", [1e15, 1e16, 1e17, 1e18, 1e19])
def test_huge_entry_still_correct(fk, mag):
    x = torch.randn(4, 896, device="cuda")
    x[:, 3] = mag
    w = torch.ones(896, device="cuda")
    y = fk.rmsnorm(x, w, 1e-6)
    ref, _ = rmsnorm_ref(x, w, 1e-6)
    assert torch.isfinite(y).all()
    assert max_err_scaled(y, ref) < RTOL


@pytest.mark.parametrize("mag", [2e19, 1e20])
def test_huge_entry_past_the_limit_gives_zeros(fk, mag):
    x = torch.randn(4, 896, device="cuda")
    x[:, 3] = mag
    y = fk.rmsnorm(x, torch.ones(896, device="cuda"), 1e-6)
    assert torch.isfinite(y).all() and (y == 0).all(), "documented limit moved: update README Limitations"
