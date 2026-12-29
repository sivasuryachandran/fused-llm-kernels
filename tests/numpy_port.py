"""Line-by-line NumPy ports of the CUDA kernels in csrc/, in float32.

They follow the same thread-strided loops, warp xor-shuffle reductions, tile boundaries and online-softmax
updates as the kernels, vectorized over threads. They let the algorithms (indexing, masking, tile edges,
rescaling) be tested on a machine with no GPU (tests/test_numpy_port.py). They do not prove the CUDA code
compiles or is race-free: that is what tests/test_*.py and compute-sanitizer on a GPU are for.
"""
import numpy as np

f32 = np.float32
NEG_INF = f32(-np.inf)


# ---------------------------------------------------------------- reductions (common.cuh)
def warp_reduce(v, op):
    """v: [..., 32]. __shfl_xor_sync butterfly; every lane ends with the same value."""
    lanes = np.arange(32)
    for off in (16, 8, 4, 2, 1):
        v = op(v, v[..., lanes ^ off])
    return v


def block_reduce(v, op, identity):
    """v: [rows, BLOCK] per-thread partials -> [rows]."""
    rows, block = v.shape
    n_warps = (block + 31) // 32
    w = warp_reduce(v.reshape(rows, n_warps, 32), op)[..., 0]  # lane 0 of each warp -> sm[wid]
    sm = np.full((rows, 32), identity, dtype=f32)
    sm[:, :n_warps] = w
    return warp_reduce(sm, op)[:, 0]


def _add(a, b):
    return (a + b).astype(f32)


def _max(a, b):
    return np.fmax(a, b).astype(f32)


# ---------------------------------------------------------------- rmsnorm.cu
def rmsnorm_port(x, w, eps=1e-6, residual=None, block=256):
    """Returns (y, new_residual). Uses the vec4 kernel when H % 4 == 0, else the scalar kernel."""
    x = x.astype(f32)
    rows, H = x.shape
    h = x if residual is None else (x + residual.astype(f32)).astype(f32)
    vec = H % 4 == 0
    ss = np.zeros((rows, block), f32)
    if vec:
        h4 = h.reshape(rows, H // 4, 4)
        for i0 in range(0, H // 4, block):
            idx = np.arange(i0, min(i0 + block, H // 4))
            g = h4[:, idx]
            term = (((g[..., 0] * g[..., 0]) + g[..., 1] * g[..., 1]) + g[..., 2] * g[..., 2]) + g[..., 3] * g[..., 3]
            ss[:, idx - i0] = ss[:, idx - i0] + term.astype(f32)
    else:
        for i0 in range(0, H, block):
            idx = np.arange(i0, min(i0 + block, H))
            ss[:, idx - i0] = ss[:, idx - i0] + h[:, idx] * h[:, idx]
    total = block_reduce(ss, _add, f32(0))
    inv = (f32(1) / np.sqrt(total / f32(H) + f32(eps))).astype(f32)  # rsqrtf
    y = (h * inv[:, None] * w.astype(f32)[None, :]).astype(f32)
    return y, h


# ---------------------------------------------------------------- softmax.cu
def _ms_merge(am, as_, bm, bs):
    m = np.fmax(am, bm)
    with np.errstate(invalid="ignore"):
        s = as_ * np.exp(am - m) + bs * np.exp(bm - m)
    empty = m == NEG_INF
    return m.astype(f32), np.where(empty, f32(0), s).astype(f32)


def _warp_reduce_ms(m, s):
    lanes = np.arange(32)
    for off in (16, 8, 4, 2, 1):
        m, s = _ms_merge(m, s, m[..., lanes ^ off], s[..., lanes ^ off])
    return m, s


def online_softmax_port(x, block=256):
    x = x.astype(f32)
    rows, cols = x.shape
    m = np.full((rows, block), NEG_INF, f32)
    s = np.zeros((rows, block), f32)
    with np.errstate(invalid="ignore", over="ignore"):
        for i0 in range(0, cols, block):
            idx = np.arange(i0, min(i0 + block, cols))
            t = idx - i0
            v = x[:, idx]
            masked = v == NEG_INF
            mn = np.fmax(m[:, t], v)
            sn = s[:, t] * np.exp(m[:, t] - mn) + np.exp(v - mn)
            m[:, t] = np.where(masked, m[:, t], mn)
            s[:, t] = np.where(masked, s[:, t], sn)
        n_warps = block // 32
        wm, ws = _warp_reduce_ms(m.reshape(rows, n_warps, 32), s.reshape(rows, n_warps, 32))
        sm_m = np.full((rows, 32), NEG_INF, f32)
        sm_s = np.zeros((rows, 32), f32)
        sm_m[:, :n_warps], sm_s[:, :n_warps] = wm[..., 0], ws[..., 0]
        bm, bs = _warp_reduce_ms(sm_m, sm_s)
        bm, bs = bm[:, 0], bs[:, 0]
        with np.errstate(divide="ignore"):
            inv = (f32(1) / bs).astype(f32)
        return (np.exp(x - bm[:, None]) * inv[:, None]).astype(f32)


VARIANTS = ("serial", "kahan", "pairwise", "fp64")
PAIR_CHUNK, PAIR_LEVELS = 8, 21  # PairwiseSum::kChunk, kLevels


def online_softmax_variant_port(x, variant, block=256):
    """Port of online_softmax_acc_kernel: same per-thread loop, with the per-thread sum done as in csrc/softmax.cu.
    'serial' is online_softmax_port. numpy's float32 exp is not CUDA's expf, so results match the GPU's algorithm,
    not its bits."""
    if variant == "serial":
        return online_softmax_port(x, block)
    x = x.astype(f32)
    rows, cols = x.shape
    m = np.full((rows, block), NEG_INF, f32)
    if variant == "kahan":
        s, c = np.zeros((rows, block), f32), np.zeros((rows, block), f32)
    elif variant == "pairwise":
        chunk = np.zeros((rows, block), f32)
        in_chunk = np.zeros((rows, block), np.int64)
        n_chunks = np.zeros((rows, block), np.int64)
        lvl = np.zeros((PAIR_LEVELS, rows, block), f32)
    elif variant == "fp64":
        s64 = np.zeros((rows, block), np.float64)
    else:
        raise ValueError(variant)
    with np.errstate(invalid="ignore", over="ignore"):
        for i0 in range(0, cols, block):
            idx = np.arange(i0, min(i0 + block, cols))
            t = idx - i0
            v = x[:, idx]
            live = v != NEG_INF                      # masked entries are skipped
            mt = m[:, t]
            grow = live & (v > mt)                   # new max: rescale by f = exp(m_old - v)
            f = np.where(grow, np.exp(mt - v), f32(1)).astype(f32)
            mn = np.where(grow, v, mt)
            term = np.exp(v - mn).astype(f32)        # NaN input: v > m is False, term = exp(NaN) = NaN
            if variant == "kahan":
                st, ct = s[:, t], c[:, t]
                p = (st * f).astype(f32)
                e = (st.astype(np.float64) * f - p).astype(f32)  # fmaf(s, f, -p): exact product error, rounded once
                ct = np.where(grow, (ct * f).astype(f32) + e, ct).astype(f32)
                st = np.where(grow, p, st)
                tot = (st + term).astype(f32)
                err = np.where(np.abs(st) >= np.abs(term), (st - tot) + term, (term - tot) + st).astype(f32)
                s[:, t] = np.where(live, tot, st)
                c[:, t] = np.where(live, (ct + err).astype(f32), ct)
            elif variant == "pairwise":
                ch = np.where(grow, chunk[:, t] * f, chunk[:, t]).astype(f32)
                lv = np.where(grow[None], lvl[:, :, t] * f[None], lvl[:, :, t]).astype(f32)
                ch = np.where(live, (ch + term).astype(f32), ch)
                ic = in_chunk[:, t] + live
                full = ic == PAIR_CHUNK
                carry, placed = ch.copy(), ~full
                nc = n_chunks[:, t]
                for lv_i in range(PAIR_LEVELS):
                    bit = ((nc >> lv_i) & 1).astype(bool)
                    take = ~placed & bit
                    carry = np.where(take, (carry + lv[lv_i]).astype(f32), carry)
                    lv[lv_i] = np.where(take, f32(0), lv[lv_i])
                    put = ~placed & ~bit
                    lv[lv_i] = np.where(put, carry, lv[lv_i])
                    placed |= put
                lvl[:, :, t] = lv
                n_chunks[:, t] = nc + full
                chunk[:, t] = np.where(full, f32(0), ch)
                in_chunk[:, t] = np.where(full, 0, ic)
            else:  # fp64
                st = np.where(grow, s64[:, t] * np.float64(1) * f.astype(np.float64), s64[:, t])
                s64[:, t] = np.where(live, st + term.astype(np.float64), st)
            m[:, t] = np.where(live, mn, mt)
        if variant == "kahan":
            tot = (s + c).astype(f32)
        elif variant == "pairwise":
            tot = chunk.copy()
            for lv_i in range(PAIR_LEVELS):
                tot = (tot + lvl[lv_i]).astype(f32)
        else:
            tot = s64.astype(f32)
        tot = np.where(m == NEG_INF, f32(0), tot)  # empty thread -> (-inf, 0)
        n_warps = block // 32
        wm, ws = _warp_reduce_ms(m.reshape(rows, n_warps, 32), tot.reshape(rows, n_warps, 32))
        sm_m = np.full((rows, 32), NEG_INF, f32)
        sm_s = np.zeros((rows, 32), f32)
        sm_m[:, :n_warps], sm_s[:, :n_warps] = wm[..., 0], ws[..., 0]
        bm, bs = _warp_reduce_ms(sm_m, sm_s)
        bm, bs = bm[:, 0], bs[:, 0]
        with np.errstate(divide="ignore"):
            inv = (f32(1) / bs).astype(f32)
        return (np.exp(x - bm[:, None]) * inv[:, None]).astype(f32)


# ---------------------------------------------------------------- attention.cu
def _attn_head_v1(q, k, v, causal, Br=64, Bc=64):
    """One head. Rows of a block are vectorized; the key loop is sequential like the kernel."""
    N, D = q.shape
    out = np.zeros((N, D), f32)
    scale = f32(1.0 / np.sqrt(np.float32(D)))
    for b0 in range(0, N, Br):
        rows = np.arange(b0, min(b0 + Br, N))
        qs = (q[rows] * scale).astype(f32)
        o = np.zeros((len(rows), D), f32)
        m = np.full(len(rows), NEG_INF, f32)
        l = np.zeros(len(rows), f32)
        kv_end = min(N, b0 + Br) if causal else N
        for j0 in range(0, kv_end, Bc):
            for r in range(Bc):
                kr = j0 + r
                if kr >= N:
                    break
                active = (kr <= rows) if causal else np.ones(len(rows), bool)  # kernel: break when kr > row
                if not active.any():
                    break
                s = (qs @ k[kr]).astype(f32)
                m_new = np.fmax(m, s)
                corr = np.exp(m - m_new).astype(f32)
                p = np.exp(s - m_new).astype(f32)
                l = np.where(active, l * corr + p, l).astype(f32)
                o = np.where(active[:, None], o * corr[:, None] + p[:, None] * v[kr][None, :], o).astype(f32)
                m = np.where(active, m_new, m).astype(f32)
        out[rows] = o * (f32(1) / l)[:, None]
    return out


def _attn_head_v2(q, k, v, causal, Br=64, Bc=32):
    N, D = q.shape
    out = np.zeros((N, D), f32)
    scale = f32(1.0 / np.sqrt(np.float32(D)))
    for b0 in range(0, N, Br):
        rows = np.arange(b0, min(b0 + Br, N))
        qs = (q[rows] * scale).astype(f32)
        o = np.zeros((len(rows), D), f32)
        m = np.full(len(rows), NEG_INF, f32)
        l = np.zeros(len(rows), f32)
        kv_end = min(N, b0 + Br) if causal else N
        for j0 in range(0, kv_end, Bc):
            nvalid = np.minimum(Bc, N - j0) * np.ones(len(rows), int)
            if causal:
                nvalid = np.minimum(nvalid, rows - j0 + 1)
            act = nvalid > 0
            kt = k[j0:j0 + Bc]
            vt = v[j0:j0 + Bc]
            s = (qs @ kt.T).astype(f32)  # [rows, <=Bc]
            valid = np.arange(kt.shape[0])[None, :] < nvalid[:, None]
            s = np.where(valid, s, NEG_INF)
            tmax = s.max(1)
            m_new = np.fmax(m, tmax)
            with np.errstate(invalid="ignore"):
                corr = np.exp(m - m_new).astype(f32)
                p = np.where(valid, np.exp(s - m_new[:, None]), 0).astype(f32)
            l_new = (l * corr + p.sum(1)).astype(f32)
            o_new = (o * corr[:, None] + p @ vt).astype(f32)
            l = np.where(act, l_new, l)
            o = np.where(act[:, None], o_new, o)
            m = np.where(act, m_new, m)
        out[rows] = o * (f32(1) / l)[:, None]
    return out


def attention_port(q, k, v, causal, version=2):
    """q, k, v: [BH, N, D] float32. version 1 or 2 (v3 is v2's arithmetic with different memory movement)."""
    fn = _attn_head_v1 if version == 1 else _attn_head_v2
    q, k, v = (a.astype(f32) for a in (q, k, v))
    return np.stack([fn(q[h], k[h], v[h], causal) for h in range(q.shape[0])])
