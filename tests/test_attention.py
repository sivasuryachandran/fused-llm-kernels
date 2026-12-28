import pytest
import torch
from conftest import requires_cuda
from reference import attention_ref

pytestmark = requires_cuda

ATOL = 2e-5
VERSIONS = [1, 2, 3]


def run(fk, q, k, v, causal, version):
    return fk.attention_version(q, k, v, causal, version)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("N", [1, 17, 63, 64, 65, 128, 1000, 2048])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("BH", [1, 12])
def test_attention_matches_fp64(fk, version, N, causal, BH):
    seed = 1234 + N
    torch.manual_seed(seed)
    q, k, v = (torch.randn(BH, N, 64, device="cuda") for _ in range(3))
    out = run(fk, q, k, v, causal, version)
    ref = attention_ref(q, k, v, causal)
    err = (out.double() - ref).abs().max().item()
    assert err < ATOL, f"v{version} max abs err {err:.3e}, seed {seed}"


@pytest.mark.parametrize("version", VERSIONS)
def test_head_dim_32_and_4d_shape(fk, version):
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 130, 32, device="cuda") for _ in range(3))
    for causal in (False, True):
        out = run(fk, q, k, v, causal, version)
        assert out.shape == q.shape
        assert (out.double() - attention_ref(q, k, v, causal)).abs().max().item() < ATOL


@pytest.mark.parametrize("version", VERSIONS)
def test_causal_row0_attends_only_to_itself(fk, version):
    torch.manual_seed(1)
    q, k, v = (torch.randn(4, 100, 64, device="cuda") for _ in range(3))
    out = run(fk, q, k, v, True, version)
    assert torch.allclose(out[:, 0], v[:, 0], atol=1e-6, rtol=0)


@pytest.mark.parametrize("version", VERSIONS)
def test_sharp_softmax(fk, version):
    torch.manual_seed(2)
    q, k, v = (torch.randn(2, 257, 64, device="cuda") for _ in range(3))
    q = q * 100  # very peaked attention weights, exercises the running-max rescale
    # Scores reach ~400 here. fp32 rounding of a score S is ~S*eps in the exponent, an error the
    # fp64 reference doesn't have, so the bound grows with max|S| (README: "Why these tolerances").
    smax = (q.double() @ k.double().transpose(-1, -2)).abs().max().item() / 8
    tol = ATOL + torch.finfo(torch.float32).eps * smax
    for causal in (False, True):
        out = run(fk, q, k, v, causal, version)
        assert torch.isfinite(out).all()
        assert (out.double() - attention_ref(q, k, v, causal)).abs().max().item() < tol


@pytest.mark.parametrize("version", VERSIONS)
def test_deterministic(fk, version):
    torch.manual_seed(3)
    q, k, v = (torch.randn(8, 512, 64, device="cuda") for _ in range(3))
    assert torch.equal(run(fk, q, k, v, True, version), run(fk, q, k, v, True, version))


def test_versions_agree(fk):
    torch.manual_seed(4)
    q, k, v = (torch.randn(4, 300, 64, device="cuda") for _ in range(3))
    o1, o2, o3 = (run(fk, q, k, v, True, ver) for ver in VERSIONS)
    assert torch.equal(o2, o3)  # v3 only changes how Q/O move, not the arithmetic
    assert (o1 - o2).abs().max().item() < 1e-5


def test_error_vs_N_curve(fk):
    """Diagnostic from the plan: error should grow ~log N, not ~N. Asserts a loose bound at N=4096."""
    torch.manual_seed(5)
    errs = {}
    for N in (256, 1024, 4096):
        q, k, v = (torch.randn(1, N, 64, device="cuda") for _ in range(3))
        errs[N] = (fk.attention(q, k, v, False).double() - attention_ref(q, k, v, False)).abs().max().item()
    print("attention max err vs N:", errs)
    assert errs[4096] < 5 * ATOL


def test_rejects_bad_head_dim(fk):
    q = torch.randn(1, 8, 48, device="cuda")
    with pytest.raises(RuntimeError):
        fk.attention(q, q, q, False)


# ---- G10: accuracy at N = 4,096 against float64, reference computed one head at a time.
# Same bound as test_error_vs_N_curve above for N = 4,096 (5 x ATOL).
@pytest.mark.slow
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("causal", [False, True])
def test_attention_n4096_matches_fp64(fk, version, causal):
    from reference import attention_ref_per_head

    torch.manual_seed(4096)
    q, k, v = (torch.randn(4, 4096, 64, device="cuda") for _ in range(3))
    err = (run(fk, q, k, v, causal, version).double() - attention_ref_per_head(q, k, v, causal)).abs().max().item()
    assert err < 5 * ATOL, f"v{version} causal={causal} N=4096 max abs err {err:.3e}"


# ---- G13 / G18 / G21: experiment-only variants (fk.attention_variant). Same tolerance as the library versions.
VARIANTS = [(1, 32, False), (1, 64, False), (2, 16, False), (2, 32, False), (2, 64, False), (2, 32, True)]


@pytest.mark.parametrize("version,Bc,fastexp", VARIANTS)
@pytest.mark.parametrize("N", [1, 17, 63, 64, 65, 130, 1000])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("D", [32, 64])
def test_variant_matches_fp64(fk, version, Bc, fastexp, N, causal, D):
    torch.manual_seed(77 + N)
    q, k, v = (torch.randn(3, N, D, device="cuda") for _ in range(3))
    out = fk.attention_variant(q, k, v, causal, version, Bc, fastexp)
    err = (out.double() - attention_ref(q, k, v, causal)).abs().max().item()
    assert err < ATOL, f"v{version} Bc={Bc} fastexp={fastexp} max abs err {err:.3e}"


def test_variant_at_library_tile_size_is_bit_identical(fk):
    # v1 at Bc = 64 and v2 at Bc = 32 are the same instantiations the library launches: results must match exactly.
    torch.manual_seed(8)
    q, k, v = (torch.randn(4, 300, 64, device="cuda") for _ in range(3))
    for causal in (False, True):
        assert torch.equal(fk.attention_variant(q, k, v, causal, 1, 64), run(fk, q, k, v, causal, 1))
        assert torch.equal(fk.attention_variant(q, k, v, causal, 2, 32), run(fk, q, k, v, causal, 2))


def test_variant_rejects_unknown_combination(fk):
    q = torch.randn(1, 8, 64, device="cuda")
    with pytest.raises(RuntimeError):
        fk.attention_variant(q, q, q, False, 3, 32)
    with pytest.raises(RuntimeError):
        fk.attention_variant(q, q, q, False, 2, 64, True)
