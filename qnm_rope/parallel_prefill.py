"""Parallel FP32 prefill for a fresh layer of eight-neighbor dual-zone caches.

Only the initial, full chunks use this path. At layer exit we materialize
ordinary per-head caches so the existing incremental decoder can continue.
"""
import numpy as np
import torch
import triton
import triton.language as tl

from .rkhs_triton import _fit8, _gate8


def _routes(gamma, kl, eps):
    # The first eligible chunk depends on the key, never on previous merges.
    # Binary search using the same inequality as the reference, including ties.
    h, length = gamma.shape
    chunks = length // 64
    ends = gamma[:, 63::64].contiguous()
    norms = torch.linalg.vector_norm(kl, dim=2)
    lo = (torch.arange(length, device=gamma.device) // 64).expand(h, -1)
    hi = torch.full_like(lo, chunks)
    for _ in range(chunks.bit_length()):
        mid = (lo + hi) // 2
        gap = ends.gather(1, mid.clamp_max(chunks - 1)) - gamma
        ready = torch.exp(-gap.clamp_min(0)) * norms <= eps
        hi = torch.where(ready, mid, hi)
        lo = torch.where(ready | (lo == hi), lo, mid + 1)

    # Copy the schedule once. Within a migration chunk preserve key order.
    when = lo.cpu().numpy()
    order = np.argsort(when, axis=1, kind="stable").astype(np.int32)
    counts = np.stack([np.bincount(row, minlength=chunks + 1) for row in when])
    cumulative = counts[:, :chunks].cumsum(1)
    before = cumulative - counts[:, :chunks]
    near = np.arange(64, length + 1, 64)[None] - before
    # The first fit reserves the oldest eight arrivals. Every subsequent
    # fit has at least eight existing representatives, so fit sizes are known.
    committed = np.zeros(h, dtype=np.int32)
    meta = np.empty((chunks, h, 4), dtype=np.int32)
    for t in range(chunks):
        total = cumulative[:, t]
        fit = total - committed >= 64
        seed = np.where(fit & (committed == 0), 8, 0)
        candidates = np.where(fit, total - committed - seed, 0)
        meta[t] = np.stack((near[:, t], before[:, t] - committed, seed, candidates), 1)
        committed[:] = np.where(fit, total, committed)
    return when, order, meta, committed


@triton.jit
def _routes_kernel(When, Order, Meta, Routes, L, WIDTH, lookback, BLOCK: tl.constexpr):
    # Compact live near indices into chronological order. Pending arrivals
    # precede them and participate with unit mass and no rotary coordinates.
    h = tl.program_id(0)
    t = tl.program_id(1)
    p = t * tl.num_programs(0) + h
    n = tl.load(Meta + p * 4)
    pending = tl.load(Meta + p * 4 + 1)
    r = Routes + p * WIDTH
    j = tl.arange(0, BLOCK)
    end = (t + 1) * 64
    prev = end - n - pending
    tl.store(r + j, tl.load(Order + h * L + prev + j, j < pending, 0), j < pending)
    pos = pending
    for s in range(tl.maximum(0, end - lookback), end, BLOCK):
        live = tl.load(When + h * L + s + j, s + j < end, -1) >= t
        rank = tl.cumsum(live.to(tl.int32), 0) - 1
        tl.store(r + pos + rank, s + j, live)
        pos += tl.sum(live.to(tl.int32), 0)


@triton.jit
def _stage(K, V, KL, G, FK, FV, R, Loc, Times, Targets, Mu, M, Sizes, Meta, L, Width, t, KH, KT, VH, VT,
           FIT: tl.constexpr, B: tl.constexpr):
    h = tl.program_id(1)
    j = tl.program_id(0) * B + tl.arange(0, B)
    p = (t * tl.num_programs(1) + h) * 4
    n = tl.load(Meta + p)
    pend = tl.load(Meta + p + 1)
    ns = tl.load(Sizes + h)
    if FIT:
        count = tl.load(Meta + p + 2) + tl.load(Meta + p + 3)
        src = tl.load(R + h * L + (t + 1) * 64 - n - pend + j, j < count, 0)
    else:
        count = n + pend
        src = tl.load(R + (p // 4) * Width + j, j < count, 0)
    dst = h * L + ns + j
    k = tl.arange(0, 32)
    d = tl.arange(0, 64)
    idx = h * L + src
    ks = tl.load(K + h * KH + src[:, None] * KT + k[None, :], (j < count)[:, None], 0.)
    val = tl.load(V + h * VH + src[:, None] * VT + d[None, :], (j < count)[:, None], 0.)
    tl.store(FK + dst[:, None] * 32 + k[None, :], ks, (j < count)[:, None])
    tl.store(FV + dst[:, None] * 64 + d[None, :], val, (j < count)[:, None])
    if FIT:
        seed = tl.load(Meta + p + 2)
        tl.store(Mu + dst, 1., j < count)
        tl.store(Targets + (h * M + j - seed)[:, None] * 32 + k[None, :], ks,
                 ((j >= seed) & (j < count))[:, None])
    else:
        valid = (j >= pend) & (j < count)
        local = tl.load(KL + idx[:, None] * 32 + k[None, :], valid[:, None], 0.)
        tl.store(Loc + (h * Width + j)[:, None] * 32 + k[None, :], local, (j < Width)[:, None])
        tl.store(Times + h * Width + j, tl.load(G + idx, valid, 0.), j < Width)


@triton.jit
def _scores(S, Local, Mu, Times, G, Sizes, Meta, L, Width, t, N, tau, B: tl.constexpr):
    row = tl.program_id(0)
    h = row // 64
    j = tl.program_id(1) * B + tl.arange(0, B)
    ns = tl.load(Sizes + h)
    p = (t * (tl.num_programs(0) // 64) + h) * 4
    n = tl.load(Meta + p)
    pend = tl.load(Meta + p + 1)
    a = j - ns
    s = tl.load(S + row * N + j, j < N, 0.)
    mass = tl.load(Mu + h * L + j, j < ns, 1.)
    g = tl.load(G + h * L + t * 64 + row % 64)
    valid = (a >= pend) & (a < pend + n)
    gap = g - tl.load(Times + h * Width + a, valid, 0.)
    loc = tl.load(Local + row * Width + a, valid, 0.)
    z = (s + tl.exp(-tl.maximum(gap, 0.)) * loc) / tau + tl.log(mass)
    causal = a < pend + n - 63 + (row % 64)
    tl.store(S + row * N + j, tl.where(causal, z, -float("inf")), j < N)


@triton.jit
def _mask_search(S, Sizes, Meta, N, B: tl.constexpr):
    row = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.load(Sizes + h) + tl.load(Meta + h * 4 + 2)
    col = tl.program_id(2) * B + tl.arange(0, B)
    tl.store(S + (h * tl.num_programs(0) + row) * N + col, -float("inf"), (col >= n) & (col < N))


@triton.jit
def _survivors(Accept, Dst, Sizes, Meta, M, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    base = tl.load(Sizes + h) + tl.load(Meta + h * 4 + 2)
    count = tl.load(Meta + h * 4 + 3)
    i = tl.arange(0, BLOCK)
    keep = (i < count) & (tl.load(Accept + h * M + i, i < count, 0) == 0)
    rank = tl.cumsum(keep.to(tl.int32), 0)
    tl.store(Dst + h * M + i, tl.where(keep, base + rank - 1, -1), i < M)
    tl.store(Sizes + h, base + tl.sum(keep.to(tl.int32), 0))


@triton.jit
def _commit(K, V, FK, FV, Mu, Delta, Numer, Dst, Meta, Order, L, M, t, KH, KT, VH, VT, B: tl.constexpr):
    h = tl.program_id(1)
    b = tl.program_id(0)
    i = tl.arange(0, B)
    v = tl.arange(0, 64)
    nb = tl.cdiv(M, B)
    if b < nb:
        j = b * B + i
        dst = tl.load(Dst + h * M + j, j < M, -1)
        live = dst >= 0
        # Survivors are copied from immutable input rows, so compaction
        # never races a warp reading an overlapping candidate range.
        p = h * 4
        start = (t + 1) * 64 - tl.load(Meta + p) - tl.load(Meta + p + 1) + tl.load(Meta + p + 2)
        src = tl.load(Order + h * L + start + j, live, 0)
        out = h * L + dst
        k = tl.arange(0, 32)
        keys = tl.load(K + h * KH + src[:, None] * KT + k[None, :], live[:, None], 0.)
        val = tl.load(V + h * VH + src[:, None] * VT + v[None, :], live[:, None], 0.)
        tl.store(FK + out[:, None] * 32 + k[None, :], keys, live[:, None])
        tl.store(FV + out[:, None] * 64 + v[None, :], val, live[:, None])
        tl.store(Mu + out, 1., live)
    else:
        j = (b - nb) * B + i
        idx = h * L + j
        dm = tl.load(Delta + idx, j < (t + 1) * 64, 0.)
        changed = dm > 0.
        if tl.max(changed.to(tl.int32), 0) != 0:
            off = idx[:, None] * 64 + v[None, :]
            old = tl.load(Mu + idx, changed, 1.)
            x = tl.load(FV + off, changed[:, None], 0.)
            add = tl.load(Numer + off, changed[:, None], 0.)
            avg = (x * old[:, None] + add) / (old + dm)[:, None]
            tl.store(FV + off, avg, changed[:, None])
            tl.store(Mu + idx, old + dm, changed)
            tl.store(Delta + idx, 0., changed)
            tl.store(Numer + off, 0., changed[:, None])


def parallel_prefill(qs, ks, ql, kl, v, g, caches, out):
    """Process chunks serially, with all heads in a layer sharing each launch."""
    h, length = g.shape
    tau, eps = caches[0].tau, caches[0].eps_loc
    kl, g = kl.contiguous(), g.contiguous()
    strides = (*ks.stride()[:2], *v.stride()[:2])
    when, order, plan, committed = _routes(g, kl, eps)
    width = triton.cdiv(int((plan[:, :, 0] + plan[:, :, 1]).max()), 16) * 16
    batch = int(plan[:, :, 3].max())
    if width > 2048 or batch > 256:
        return False  # Long near fields or highly clustered migrations use the reference schedule.
    chunks = length // 64
    max_batch = max(16, triton.cdiv(batch, 16) * 16)
    lookback = (1 + int((when - np.arange(length) // 64).max())) * 64
    device = g.device

    def upload(a):
        return torch.as_tensor(a, device=device, dtype=torch.int32)

    meta, ordered = upload(plan), upload(order)
    ids = torch.empty((chunks, h, width), device=device, dtype=torch.int32)
    sizes = torch.zeros(h, device=device, dtype=torch.int32)
    _routes_kernel[(h, chunks)](upload(when), ordered, meta, ids, length, width, lookback, 256)
    # Transient layer workspace. Only compact, independently owned buffers
    # survive the call. The candidate counts are known before the GPU loop.
    fk, fv = ks.new_zeros(h, length, 32), v.new_zeros(h, length, 64)
    mu = torch.ones_like(g)
    delta, numer = torch.zeros_like(g), torch.zeros_like(fv)
    local = ks.new_empty(h, width, 32)
    times = ks.new_empty(h, width)
    targets = ks.new_zeros(h * max_batch, 32)
    c, err = ks.new_empty(h * max_batch, 8), ks.new_empty(h * max_batch)
    accepted = torch.empty(h * max_batch, dtype=torch.bool, device=device)
    dest = torch.empty(h * max_batch, dtype=torch.int32, device=device)
    removed = 0
    batch_sizes = plan[:, :, 3].max(axis=1)
    for t in range(chunks):
        stop = (t + 1) * 64
        # Absorbed rows never reappear. A stale lower bound on the number
        # removed is safe for every following chunk, including new arrivals.
        if length >= 8192 and t >= 64 and t % 32 == 0:
            live = np.array(sizes.tolist()) + plan[t, :, 0] + plan[t, :, 1]
            removed = (stop - int(live.max())) // 64 * 64
        cols = stop - removed
        M = max_batch if length < 8192 else max(16, triton.cdiv(int(batch_sizes[t]), 16) * 16)
        target = targets[:h * M].view(h, M, 32)
        rows = slice(stop - 64, stop)
        _stage[(triton.cdiv(width, 16), h)](
            ks, v, kl, g, fk, fv, ids, local, times, target, mu, M, sizes, meta,
            length, width, t, *strides, False, 16)
        scores = torch.bmm(qs[:, rows], fk[:, :cols].transpose(1, 2))
        pos = torch.bmm(ql[:, rows], local.transpose(1, 2))
        _scores[(h * 64, triton.cdiv(cols, 256))](
            scores, pos, mu, times, g, sizes, meta, length, width, t, cols, tau, 256)
        torch.bmm(scores.softmax(-1), fv[:, :cols], out=out[:, rows])
        del scores, pos
        if not batch_sizes[t]:
            continue
        _stage[(triton.cdiv(M + 8, 16), h)](
            ks, v, kl, g, fk, fv, ordered, local, times, target, mu, M, sizes, meta,
            length, width, t, *strides, True, 16)
        sim = torch.bmm(target, fk[:, :cols].transpose(1, 2))
        _mask_search[(M, h, triton.cdiv(cols, 256))](sim, sizes, meta[t], cols, 256)
        idx = torch.topk(sim, 8, dim=-1).indices
        del sim
        _fit8[(M * h,)](target, fk, c, err, tau, 25, idx, meta[t], M, length,
                        num_warps=1, enable_fp_fusion=False)
        _gate8[(M * h,)](idx, c, err, fv, mu, delta, numer, accepted, 0,
                         caches[0].eps_k, caches[0].eps_v, sizes, meta[t], M, length,
                         num_warps=2, enable_fp_fusion=False)
        _survivors[(h,)](accepted, dest, sizes, meta[t], M, triton.next_power_of_2(M))
        _commit[(triton.cdiv(M, 16) + triton.cdiv(cols, 16), h)](
            ks, v, fk, fv, mu, delta, numer, dest, meta[t], ordered, length, M, t, *strides, 16)
    del ids, numer, delta, local, times
    for i, (cache, count) in enumerate(zip(caches, sizes.tolist())):
        n_moved = int((when[i] < chunks).sum())
        pending = n_moved - int(committed[i])
        n_near = length - n_moved
        cache._ensure_cap(n_near, near=True)
        cache._ensure_cap(count + pending)
        near_ids = ordered[i, n_moved:]
        pend_ids = ordered[i, int(committed[i]):n_moved]
        for dst, src in zip(cache._near, (ks, kl, g, v)):
            getattr(cache, dst)[:n_near].copy_(src[i].index_select(0, near_ids))
        for dst, buf, src in zip(cache._far, (fk, fv, mu), (ks, v, None)):
            field = getattr(cache, dst)
            field[:count].copy_(buf[i, :count])
            if pending:
                if src is None:
                    field[count:count + pending].fill_(1.)
                else:
                    field[count:count + pending].copy_(src[i].index_select(0, pend_ids))
        cache._n_loc, cache._n_sem = n_near, count + pending
        cache.total_tokens = length
        cache.total_migrated = n_moved
        cache.total_absorbed = n_moved - cache.n_sem
        cache.pending_migrated = pending
    return True
