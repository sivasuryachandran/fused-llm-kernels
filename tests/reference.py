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


def attention_ref_per_head(q, k, v, causal):
    """Same as attention_ref, one head at a time, so the float64 N x N score matrix exists for one head only.
    At N = 4,096 that is 134 MB per head instead of 4.3 GB for 32 heads (G10)."""
    qf, kf, vf = (t.reshape(-1, *t.shape[-2:]) for t in (q, k, v))
    out = torch.empty(qf.shape, dtype=torch.float64, device=q.device)
    for h in range(qf.shape[0]):
        out[h] = attention_ref(qf[h], kf[h], vf[h], causal)
    return out.reshape(q.shape)
