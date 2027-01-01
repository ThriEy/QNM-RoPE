"""Fused prompt and rolling operations for shared-content decoding.

All scratch is private to the compaction stream. No in-place changes to the
snapshot are made until commit. Rolling selection retains the same unsorted torch.topk.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _links(RIdx, RW, RNorm, RG, Owner, Clock, Bound, Numerator, Reverse, nr, cap_r, cap, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    r = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    addr = h * cap_r + r
    ok = r < nr
    owner = tl.load(Owner + addr, ok, -1)
    # Exactly one direct owner per atom. Split ripples have owner=-1.
    tl.store(Reverse + h * cap + owner, r, mask=owner >= 0)
    decay = tl.exp(-tl.maximum(tl.load(Clock + h) - tl.load(RG + addr, ok, 0.0), 0.0))
    a = tl.load(RNorm + addr, ok, 0.0) * decay * tl.load(Bound)
    amp = libdevice.expm1(a)
    link = addr[:, None] * 8 + tl.arange(0, 8)[None, :]
    dst = tl.load(RIdx + link, ok[:, None], -1)
    w = tl.load(RW + link, dst >= 0, 0.0)
    tl.atomic_add(Numerator + h * cap + dst, w * amp[:, None], mask=dst >= 0, sem="relaxed")


@triton.jit
def _priority(Far, Near, Alive, Deg, Tested, Last, Raw, Rev, Out, N, cap, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    p = h * cap + j
    valid = j < N
    deg = tl.load(Deg + p, valid, 0)
    mid = (deg == 1) & (tl.load(Rev + p, valid, -1) >= 0)
    far = (deg == 0) & (tl.load(Tested + p, valid, 1) == 0)
    last = tl.load(Last + p, valid, 0.0)
    mass = tl.load(Far + p, valid, 0.0) + tl.load(Near + p, valid, 0.0)
    b = tl.div_rn(tl.load(Raw + p, valid, 0.0), tl.maximum(mass, 1.0e-12))
    retry = mid & ((last == 0.0) | (b <= 0.5 * last))
    eligible = (j >= 8) & (tl.load(Alive + p, valid, 0) != 0) & (far | retry)
    score = tl.where(far, 3.0, tl.where(last == 0.0, 2.0, 1.0)) + tl.div_rn(0.5, 1.0 + b)
    tl.store(Out + h * N + j, tl.where(eligible, score, -1.0), valid)


@triton.jit(do_not_specialize=["stripe"])
def _stripe(
    K,
    U,
    Far,
    Near,
    Deg,
    Tested,
    Lo,
    Hi,
    Raw,
    Rev,
    Forbid,
    Atom,
    Mid,
    Pos,
    Valid,
    Mu,
    V,
    Keys,
    CL,
    CH,
    Bj,
    Priority,
    M,
    N,
    cap,
    stripe,
    stripes,
    ROLLING: tl.constexpr,
    CYCLE: tl.constexpr,
):
    row = tl.program_id(0)
    h = row // M
    if ROLLING:
        j = tl.load(Atom + row)
    else:
        j = 8 + stripe + (row % M) * stripes
        tl.store(Atom + row, j)
    p = h * cap + j
    deg = tl.load(Deg + p)
    r = tl.load(Rev + p)
    direct = (deg == 1) & (r >= 0)
    eligible = direct | ((deg == 0) & (tl.load(Tested + p) == 0))
    if CYCLE:
        eligible = direct | (deg == 0)
    if ROLLING:
        eligible = tl.load(Priority + h * N + j) >= 0.0
    valid = eligible & (tl.load(Forbid + h * N + j) == 0)
    tl.store(Forbid + h * N + j, 1, mask=valid)
    mass = tl.load(Far + p) + tl.load(Near + p)
    den = tl.maximum(mass, 1.0e-12)
    tl.store(Mid + row, direct)
    tl.store(Pos + row, r)
    tl.store(Valid + row, valid)
    tl.store(Mu + row, mass)
    tl.store(Bj + row, tl.div_rn(tl.load(Raw + p), den))
    dk = tl.arange(0, 32)
    dv = tl.arange(0, 64)
    tl.store(V + row * 64 + dv, tl.div_rn(tl.load(U + p * 64 + dv), den))
    tl.store(Keys + row * 32 + dk, tl.load(K + p * 32 + dk))
    tl.store(CL + row, tl.load(Lo + p))
    tl.store(CH + row, tl.load(Hi + p))


def _link_state(c, nr, now):
    H, cap = c.H, c.cap_c
    raw = torch.zeros((H, cap), device=c.device, dtype=torch.float32)
    reverse = torch.full((H, cap), -1, device=c.device, dtype=torch.int32)
    if nr:
        _links[(H, triton.cdiv(nr, 64))](
            c._r_idx,
            c._r_w,
            c._r_norm,
            c._r_G,
            c._r_owner,
            now,
            c._bound_tensor,
            raw,
            reverse,
            nr,
            c.cap_r,
            cap,
            64,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return raw, reverse


def layer_priority(c, N, nr, state=None):
    H, cap = c.H, c.cap_c
    raw, reverse = state if state is not None else _link_state(c, nr, c._clock)
    priority = torch.empty((H, N), device=c.device, dtype=torch.float32)
    _priority[(H, triton.cdiv(N, 256))](
        c._c_mu_far,
        c._c_mu_near,
        c._c_alive,
        c._c_ripple_deg,
        c._c_far_tested,
        c._c_last_envelope,
        raw,
        reverse,
        priority,
        N,
        cap,
        256,
        enable_fp_fusion=False,
    )
    return priority


def prepare(c, N, nr, now, M, stripe, stripes, refresh, cycle=False, selection=None):
    H, cap = c.H, c.cap_c

    def empty(dtype, *dims):
        return torch.empty((H, M, *dims), device=c.device, dtype=dtype)

    forbid = (c._c_alive[:, :N] == 0).contiguous()
    raw, reverse = _link_state(c, nr, now)
    if refresh:
        priority = layer_priority(c, N, nr, (raw, reverse))
        atoms = selection if selection is not None else priority.topk(M, dim=1, sorted=False).indices
    else:
        priority, atoms = raw, empty(torch.int64)
    fields = (
        atoms,
        empty(torch.int8),
        empty(torch.int64),
        empty(torch.uint8),
        empty(torch.float32),
        empty(torch.float32, 64),
        empty(torch.float32, 32),
        empty(torch.int32),
        empty(torch.int32),
        empty(torch.float32),
    )
    _stripe[(H * M,)](
        c._c_k_sem,
        c._c_u,
        c._c_mu_far,
        c._c_mu_near,
        c._c_ripple_deg,
        c._c_far_tested,
        c._c_hlo,
        c._c_hhi,
        raw,
        reverse,
        forbid,
        *fields,
        priority,
        M,
        N,
        cap,
        stripe,
        stripes,
        refresh,
        cycle,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return (*fields, raw, forbid)


@triton.jit
def _contributions(Pre, Coeff, Nbr, SourceV, SourceMu, SourceB, U, Far, Near, Sums, M, cap):
    # Scatter only surviving edges. No H x M x 8 x 64 gathered value buffer.
    row = tl.program_id(0)
    if tl.load(Pre + row) == 0:
        return
    i = tl.arange(0, 8)
    v = tl.arange(0, 64)
    dst = (row // M) * cap + tl.load(Nbr + row * 8 + i)
    w = tl.load(Coeff + row * 8 + i)
    live = w > 0
    mu = tl.load(Far + dst) + tl.load(Near + dst)
    delta = tl.load(SourceMu + row) * w
    f = tl.div_rn(delta, tl.maximum(mu + delta, 1.0e-12))
    u = tl.load(U + dst[:, None] * 64 + v[None, :], live[:, None], 0.0)
    diff = tl.load(SourceV + row * 64 + v)[None, :] - tl.div_rn(u, tl.maximum(mu[:, None], 1.0e-12))
    dist = tl.sqrt(tl.sum(diff * diff, 1))
    db = f * tl.load(SourceB + row)
    tl.atomic_add(Sums + 3 * dst, f * dist, mask=live, sem="relaxed")
    tl.atomic_add(Sums + 3 * dst + 1, db, mask=live, sem="relaxed")
    tl.atomic_add(Sums + 3 * dst + 2, db * dist, mask=live, sem="relaxed")


@triton.jit
def _finish(
    Pre,
    Coeff,
    Nbr,
    Far,
    Near,
    Deg,
    Raw,
    Sums,
    Mid,
    Counts,
    M,
    cap,
    tol,
    ROLLING: tl.constexpr,
    BLOCK: tl.constexpr,
):
    h = tl.program_id(0)
    r = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = h * M + r
    valid = r < M
    pre = tl.load(Pre + row, valid, 0) != 0
    mid = tl.load(Mid + row, valid, 0) != 0
    edge = row[:, None] * 8 + tl.arange(0, 8)[None, :]
    live = tl.load(Coeff + edge, pre[:, None], 0.0) > 0.0
    dst = h * cap + tl.load(Nbr + edge, live, 0)
    mu = tl.load(Far + dst, live, 0.0) + tl.load(Near + dst, live, 0.0)
    b = tl.div_rn(tl.load(Raw + dst, live, 0.0), tl.maximum(mu, 1.0e-12))
    d = tl.load(Sums + 3 * dst, live, 0.0)
    spread = tl.load(Sums + 3 * dst + 1, live, 0.0)
    cross = tl.load(Sums + 3 * dst + 2, live, 0.0)
    reject = tl.max((live & ~((cross + (b + spread) * d) <= tol)).to(tl.int32), 1) != 0
    touched = tl.max(tl.load(Deg + dst, live, 0), 1) > 0
    ok = pre & ~reject
    tl.store(Pre + row, ok, valid)
    tl.atomic_add(Counts, tl.sum((ok & touched & ~mid).to(tl.int32), 0), sem="relaxed")
    tl.atomic_add(Counts + 1, tl.sum((ok & touched & mid).to(tl.int32), 0), sem="relaxed")
    tl.atomic_add(Counts + 2, tl.sum((ok & ~touched & mid).to(tl.int32), 0), sem="relaxed")
    if ROLLING:
        tl.atomic_add(Counts + 3, tl.sum(ok.to(tl.int32), 0), sem="relaxed")
    tl.atomic_add(Counts + 4, tl.sum((pre & reject).to(tl.int32), 0), sem="relaxed")


def certify(c, pre, coeff, nbr, source_v, source_mu, tested, raw, mid, refresh):
    H, M = pre.shape
    cap = c.cap_c
    sums = torch.zeros((H, cap, 3), device=c.device, dtype=torch.float32)
    counts = torch.zeros(5, device=c.device, dtype=torch.int32)
    _contributions[(H * M,)](
        pre,
        coeff,
        nbr,
        source_v,
        source_mu,
        tested,
        c._c_u,
        c._c_mu_far,
        c._c_mu_near,
        sums,
        M,
        cap,
        num_warps=2,
        enable_fp_fusion=False,
    )
    # The kernel boundary is required: a receiver can be shared across rows.
    _finish[(H, triton.cdiv(M, 64))](
        pre,
        coeff,
        nbr,
        c._c_mu_far,
        c._c_mu_near,
        c._c_ripple_deg,
        raw,
        sums,
        mid,
        counts,
        M,
        cap,
        c.cfg.response_tol,
        refresh,
        64,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return counts


@triton.jit
def _metadata(Valid, Mid, Atoms, B, Tested, Last, M, cap, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    rows = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    p = h * M + rows
    live = tl.load(Valid + p, rows < M, 0) != 0
    dst = h * cap + tl.load(Atoms + p, live, 0)
    tl.store(Tested + dst, 1, live & (tl.load(Mid + p, live, 0) == 0))
    tl.store(Last + dst, tl.load(B + p, live, 0.0), live)


def mark_tested(c, job, M):
    _metadata[(c.H, triton.cdiv(M, 128))](
        job.valid_row,
        job.cand_is_mid,
        job.cand_atoms,
        job.tested_envelope,
        c._c_far_tested,
        c._c_last_envelope,
        M,
        c.cap_c,
        128,
    )
