"""float64 reference implementations. Every kernel is checked against these on the same inputs."""
import torch


def rmsnorm_ref(x, w, eps=1e-6, residual=None):
    """Returns (y, h) in float64; h is the post-add residual stream."""
    h = x.double() if residual is None else x.double() + residual.double()
    y = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * w.double()
    return y, h


def softmax_ref(x):
    return torch.softmax(x.double(), dim=-1)


def attention_ref(q, k, v, causal):
    s = (q.double() @ k.double().transpose(-1, -2)) / q.shape[-1] ** 0.5
    if causal:
        n = s.shape[-1]
        mask = torch.ones(n, n, dtype=torch.bool, device=s.device).triu(1)
        s = s.masked_fill(mask, float("-inf"))
    return torch.softmax(s, dim=-1) @ v.double()
