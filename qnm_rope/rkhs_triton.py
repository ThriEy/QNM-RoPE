"""Single-warp FP32 fit for the eight-neighbor QNM cache (optional Triton)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _project8(z):
    # For a binding constraint, sum_j (z_j - theta)_+ = 1.
    # This sum is strictly decreasing below max(z), so evaluating it at
    # each z_i gives the active set directly, without sorting or bisection.
    x = tl.maximum(z, 0.0)
    excess = tl.sum(tl.maximum(x[None, :] - x[:, None], 0.0), 1)
    keep = (x > 0.0) & (excess < 1.0)
    n = tl.maximum(tl.sum(keep.to(tl.int32), 0), 1)
    theta = tl.maximum((tl.sum(tl.where(keep, x, 0.0), 0) - 1.0) / n, 0.0)
    return tl.maximum(x - theta, 0.0)


@triton.jit
def _fit8(K, A, C, E, tau, steps, Idx=None, Meta=None, M=0, L=0):
    j = tl.program_id(0)
    i = tl.arange(0, 8)
    d = tl.arange(0, 32)
    k = tl.load(K + j * 32 + d)
    if Idx is not None:
        h = j // M
        if j % M >= tl.load(Meta + h * 4 + 3):
            return
        near = h * L + tl.load(Idx + j * 8 + i)
        a = tl.load(A + near[:, None] * 32 + d[None, :])
    else:
        a = tl.load(A + j * 256 + i[:, None] * 32 + d[None, :])
    gram = tl.sum(a[:, None, :] * a[None, :, :], 2) / tau
    cross = tl.sum(a * k[None, :], 1) / tau
    diag = tl.sum(k * k, 0) / tau
    shift = tl.maximum(diag, tl.maximum(tl.max(cross, 0), tl.max(tl.max(gram, 1), 0)))
    G = tl.exp(tl.maximum(gram - shift, -60.0))
    g = tl.exp(tl.maximum(cross - shift, -60.0))
    kjj = tl.maximum(tl.exp(tl.maximum(diag - shift, -60.0)), 1.e-12)
    step = 1.0 / tl.maximum(tl.sqrt(tl.sum(tl.sum(G * G, 1), 0)), 1.e-6)
    c = (i == 0).to(tl.float32)
    y = c
    for t in range(steps):
        grad = tl.sum(G * y[None, :], 1) - g
        new = _project8(y - step * grad)
        y = new + (t / (t + 3.0)) * (new - c)
        c = new
    Gc = tl.sum(G * c[None, :], 1)
    sq = kjj - 2.0 * tl.sum(c * g, 0) + tl.sum(c * Gc, 0)
    tl.store(C + 8 * j + i, c)
    tl.store(E + j, tl.sqrt(tl.maximum(sq, 0.0) / kjj))


def fit8(target, neighbors, tau, iters):
    n = target.shape[0]
    c = target.new_empty((n, 8))
    err = target.new_empty(n)
    with torch.cuda.device(target.device):
        _fit8[(n,)](target.contiguous(), neighbors.contiguous(), c, err,
                    float(tau), iters, num_warps=1, enable_fp_fusion=False)
    return c, err

@triton.jit
def _gate8(Idx, C, E, V, Mu, DMu, Numer, Accepted, base, eps_k, eps_v,
           Sizes=None, Meta=None, M=0, L=0):
    j = tl.program_id(0)
    i = tl.arange(0, 8)
    d = tl.arange(0, 64)
    dst = tl.load(Idx + j * 8 + i)
    if Sizes is not None:
        h = j // M
        if j % M >= tl.load(Meta + h * 4 + 3):
            return
        dst = dst + h * L
        base = h * L + tl.load(Sizes + h) + tl.load(Meta + h * 4 + 2) - h * M
    c = tl.load(C + j * 8 + i)
    mu = tl.load(Mu + dst)
    v = tl.load(V + (base + j) * 64 + d)
    diff = tl.load(V + dst[:, None] * 64 + d[None, :]) - v[None, :]
    dm = tl.where(c > 1.e-4, c * tl.load(Mu + base + j), 0.)
    cost = 0.5 * tl.sum(mu * dm / tl.maximum(mu + dm, 1.e-12) * tl.sum(diff * diff, 1), 0)
    ok = (tl.load(E + j) <= eps_k) & (cost <= eps_v) & (tl.max(c, 0) > 1.e-4)
    tl.store(Accepted + j, ok)
    live = ok & (dm > 0.)
    # Read all gates from the original cache. Only the scratch accumulators
    # are shared by candidates with overlapping neighborhoods.
    tl.atomic_add(DMu + dst, dm, mask=live, sem="relaxed")
    tl.atomic_add(Numer + dst[:, None] * 64 + d[None, :], dm[:, None] * v[None, :],
                  mask=live[:, None], sem="relaxed")


def merge8(idx, c, err, v, mu, base, eps_k, eps_v):
    """Apply gated transfers to base rows; return stable surviving candidate indices."""
    n = idx.size(0)
    accepted = torch.empty(n, device=v.device, dtype=torch.bool)
    delta = torch.zeros_like(mu[:base])
    numer = mu[:base, None] * v[:base]
    with torch.cuda.device(v.device):
        _gate8[(n,)](idx, c, err, v, mu, delta, numer, accepted, base, eps_k, eps_v,
                     num_warps=2, enable_fp_fusion=False)
    keep = torch.nonzero(~accepted, as_tuple=True)[0]
    if keep.numel() < n:
        mu[:base].add_(delta)
        torch.div(numer, mu[:base, None].clamp_min(1.e-12), out=v[:base])
    return keep


@triton.jit
def _decode_tiles(Q, R, K, Rot, Value, G, NK, NR, NV, NG, FK, FV, Mu, Tmp,
                  near, far, tau, B: tl.constexpr):
    """Each program contributes (log normalizer, normalized value) for one tile."""
    tile = tl.program_id(0)
    i = tl.arange(0, B)
    d = tl.arange(0, 32)
    v = tl.arange(0, 64)
    q = tl.load(Q + d)
    r = tl.load(R + d)
    t = tl.load(G)
    n_tiles = tl.cdiv(near, B)
    f_tiles = tl.cdiv(far, B)
    buf = Tmp + tile * 65
    if tile == n_tiles + f_tiles:
        # Append the new token separately. All other tiles read the old prefix.
        current_k = tl.load(K + d)
        current_rot = tl.load(Rot + d)
        current_val = tl.load(Value + v)
        tl.store(NK + near * 32 + d, current_k)
        tl.store(NR + near * 32 + d, current_rot)
        tl.store(NG + near, t)
        tl.store(NV + near * 64 + v, current_val)
        current_score = (tl.sum(current_k * q, 0) + tl.sum(current_rot * r, 0)) / tau
        tl.store(buf, current_score)
        tl.store(buf + 1 + v, current_val)
    else:
        if tile < n_tiles:
            row = tile * B + i
            valid = row < near
            pos = row[:, None] * 32 + d[None, :]
            k = tl.load(NK + pos, valid[:, None], 0.)
            rot = tl.load(NR + pos, valid[:, None], 0.)
            dt = t - tl.load(NG + row, valid, 0.)
            decay = tl.exp(-tl.maximum(dt, 0.))
            score = (tl.sum(k * q[None, :], 1) + decay * tl.sum(rot * r[None, :], 1)) / tau
            val = tl.load(NV + row[:, None] * 64 + v[None, :], valid[:, None], 0.)
        else:
            row = (tile - n_tiles) * B + i
            valid = row < far
            k = tl.load(FK + row[:, None] * 32 + d[None, :], valid[:, None], 0.)
            mu = tl.load(Mu + row, valid, 1.)
            score = tl.sum(k * q[None, :], 1) / tau + tl.log(tl.maximum(mu, 1.e-12))
            val = tl.load(FV + row[:, None] * 64 + v[None, :], valid[:, None], 0.)
        score = tl.where(valid, score, -float("inf"))
        peak = tl.max(score, 0)
        w = tl.exp(score - peak)
        z = tl.sum(w, 0)
        tl.store(buf, peak + tl.log(z))
        tl.store(buf + 1 + v, tl.sum(val * w[:, None], 0) / z)


@triton.jit
def _decode_reduce(Tmp, Out, count, T: tl.constexpr):
    i = tl.arange(0, T)
    d = tl.program_id(0) * 16 + tl.arange(0, 16)
    log_z = tl.load(Tmp + i * 65, i < count, -float("inf"))
    w = tl.exp(log_z - tl.max(log_z, 0))
    val = tl.load(Tmp + i[:, None] * 65 + 1 + d[None, :], (i < count)[:, None], 0.)
    tl.store(Out + d, tl.sum(val * w[:, None], 0) / tl.sum(w, 0))


def decode_head(cache, q, k, r, rot, v, g):
    """Append one token and read both cache zones under a single softmax."""
    n = triton.cdiv(cache.n_loc, 64) + triton.cdiv(cache.n_sem, 64) + 1
    tmp = q.new_empty(n, 65)
    out = q.new_empty(64)
    with torch.cuda.device(q.device):
        _decode_tiles[(n,)](q, r, k, rot, v, g, cache._loc_k_sem, cache._loc_k_loc,
                            cache._loc_v, cache._loc_G, cache._sem_k_sem, cache._sem_v,
                            cache._sem_mu, tmp, cache.n_loc, cache.n_sem, cache.tau, 64,
                            enable_fp_fusion=False)
        _decode_reduce[(4,)](tmp, out, n, max(16, triton.next_power_of_2(n)),
                              enable_fp_fusion=False)
    return out
