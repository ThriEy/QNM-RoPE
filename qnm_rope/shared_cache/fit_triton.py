"""Eight-neighbor search, constrained fitting, retirement and transfer kernels."""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _project8(z):
    x = tl.maximum(z, 0.0)
    excess = tl.sum(tl.maximum(x[None, :] - x[:, None], 0.0), 1)
    keep = (x > 0.0) & (excess < 1.0)
    n = tl.maximum(tl.sum(keep.to(tl.int32), 0), 1)
    theta = tl.maximum((tl.sum(tl.where(keep, x, 0.0), 0) - 1.0) / n, 0.0)
    return tl.maximum(x - theta, 0.0)


@triton.jit
def _batched_topk8_kernel(
    Sim,  # (H, M, N) fp32
    ForbidMask,  # (H, N) uint8 (1 = skip)
    ValidRow,  # (H, M) uint8 (1 = valid candidate, 0 = padded skip)
    OutIdx,  # (H, M, 8) int64
    M,
    N,
    stride_sh,
    stride_sm,
    stride_fh,
    HAS_VALID: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid // M
    row = pid % M
    if HAS_VALID:
        if tl.load(ValidRow + h * M + row) == 0:
            out_ptr = OutIdx + (h * M + row) * 8
            for k in range(8):
                tl.store(out_ptr + k, tl.cast(0, tl.int64))
            return

    offs_base = tl.arange(0, BLOCK_N)
    row_ptr = Sim + h * stride_sh + row * stride_sm
    f_ptr = ForbidMask + h * stride_fh

    neg_inf = -3.4e38
    v0 = neg_inf
    i0 = 0
    v1 = neg_inf
    i1 = 0
    v2 = neg_inf
    i2 = 0
    v3 = neg_inf
    i3 = 0
    v4 = neg_inf
    i4 = 0
    v5 = neg_inf
    i5 = 0
    v6 = neg_inf
    i6 = 0
    v7 = neg_inf
    i7 = 0

    for start in range(0, N, BLOCK_N):
        offs = start + offs_base
        in_b = offs < N
        vals = tl.load(row_ptr + offs, mask=in_b, other=neg_inf)
        forb = tl.load(f_ptr + offs, mask=in_b, other=1)
        vals = tl.where(forb == 0, vals, neg_inf)

        if tl.max(vals, 0) > v7:
            for _ in range(8):
                cur_max = tl.max(vals, 0)
                if cur_max > v7:
                    is_max = vals == cur_max
                    cand_i = tl.min(tl.where(is_max, offs, N), 0)
                    vals = tl.where(offs == cand_i, neg_inf, vals)
                    c = cur_max
                    ci = cand_i
                    sw = c > v0
                    nv = tl.where(sw, c, v0)
                    ni = tl.where(sw, ci, i0)
                    c = tl.where(sw, v0, c)
                    ci = tl.where(sw, i0, ci)
                    v0 = nv
                    i0 = ni
                    sw = c > v1
                    nv = tl.where(sw, c, v1)
                    ni = tl.where(sw, ci, i1)
                    c = tl.where(sw, v1, c)
                    ci = tl.where(sw, i1, ci)
                    v1 = nv
                    i1 = ni
                    sw = c > v2
                    nv = tl.where(sw, c, v2)
                    ni = tl.where(sw, ci, i2)
                    c = tl.where(sw, v2, c)
                    ci = tl.where(sw, i2, ci)
                    v2 = nv
                    i2 = ni
                    sw = c > v3
                    nv = tl.where(sw, c, v3)
                    ni = tl.where(sw, ci, i3)
                    c = tl.where(sw, v3, c)
                    ci = tl.where(sw, i3, ci)
                    v3 = nv
                    i3 = ni
                    sw = c > v4
                    nv = tl.where(sw, c, v4)
                    ni = tl.where(sw, ci, i4)
                    c = tl.where(sw, v4, c)
                    ci = tl.where(sw, i4, ci)
                    v4 = nv
                    i4 = ni
                    sw = c > v5
                    nv = tl.where(sw, c, v5)
                    ni = tl.where(sw, ci, i5)
                    c = tl.where(sw, v5, c)
                    ci = tl.where(sw, i5, ci)
                    v5 = nv
                    i5 = ni
                    sw = c > v6
                    nv = tl.where(sw, c, v6)
                    ni = tl.where(sw, ci, i6)
                    c = tl.where(sw, v6, c)
                    ci = tl.where(sw, i6, ci)
                    v6 = nv
                    i6 = ni
                    sw = c > v7
                    v7 = tl.where(sw, c, v7)
                    i7 = tl.where(sw, ci, i7)

    out_ptr = OutIdx + (h * M + row) * 8
    tl.store(out_ptr + 0, i0.to(tl.int64))
    tl.store(out_ptr + 1, i1.to(tl.int64))
    tl.store(out_ptr + 2, i2.to(tl.int64))
    tl.store(out_ptr + 3, i3.to(tl.int64))
    tl.store(out_ptr + 4, i4.to(tl.int64))
    tl.store(out_ptr + 5, i5.to(tl.int64))
    tl.store(out_ptr + 6, i6.to(tl.int64))
    tl.store(out_ptr + 7, i7.to(tl.int64))


@triton.jit
def _batched_fit_gate8_readonly_kernel(
    CandK,  # (H, M, 32) fp32
    BaseK,  # (H, cap_c, 32) fp32
    NbrIdx,  # (H, M, 8) int64
    CandV,  # (H, M, 64) fp32 (normalized v_j)
    BaseU,  # (H, cap_c, 64) fp32 (mass-weighted U_i = mu_tot_i * v_i)
    CandMu,  # (H, M) fp32
    BaseMuFar,  # (H, cap_c) fp32
    BaseMuNear,  # (H, cap_c) fp32
    EpsV,  # (H, M) fp32
    ValidRow,  # (H, M) uint8
    COut,  # (H, M, 8) fp32
    Accepted,  # (H, M) uint8
    M,
    cap_c,
    tau,
    eps_k,
    HAS_VALID: tl.constexpr,
    iters: tl.constexpr,
    CHECK_APPLIED: tl.constexpr,
):
    """Strictly read-only on BaseK/BaseU/BaseMu -> 100% race-free, zero (H, Nc, 64) allocation!"""
    pid = tl.program_id(0)
    h = pid // M
    j = pid % M
    i = tl.arange(0, 8)
    dk = tl.arange(0, 32)
    dv = tl.arange(0, 64)

    if HAS_VALID:
        if tl.load(ValidRow + h * M + j) == 0:
            tl.store(Accepted + h * M + j, tl.cast(0, tl.uint8))
            tl.store(COut + (h * M + j) * 8 + i, 0.0)
            return

    dst = tl.load(NbrIdx + (h * M + j) * 8 + i)
    k = tl.load(CandK + (h * M + j) * 32 + dk)
    a = tl.load(BaseK + (h * cap_c + dst[:, None]) * 32 + dk[None, :])

    gram = tl.sum(a[:, None, :] * a[None, :, :], 2) / tau
    cross = tl.sum(a * k[None, :], 1) / tau
    diag = tl.sum(k * k, 0) / tau
    shift = tl.maximum(diag, tl.maximum(tl.max(cross, 0), tl.max(tl.max(gram, 1), 0)))
    G = tl.exp(tl.maximum(gram - shift, -60.0))
    g = tl.exp(tl.maximum(cross - shift, -60.0))
    kjj = tl.maximum(tl.exp(tl.maximum(diag - shift, -60.0)), 1.0e-12)
    step = 1.0 / tl.maximum(tl.sqrt(tl.sum(tl.sum(G * G, 1), 0)), 1.0e-6)

    c = (i == 0).to(tl.float32)
    y = c
    for t in range(iters):
        grad = tl.sum(G * y[None, :], 1) - g
        c_next = _project8(y - step * grad)
        y = c_next + (t / (t + 3.0)) * (c_next - c)
        c = c_next

    # Async transfers discard tiny coefficients. Test the actual transfer.
    if CHECK_APPLIED:
        c = tl.where(c > 1.0e-4, c, 0.0)
    Gc = tl.sum(G * c[None, :], 1)
    res_sq = tl.maximum(kjj - 2.0 * tl.sum(c * g, 0) + tl.sum(c * Gc, 0), 0.0)
    rel_err = tl.sqrt(res_sq / kjj)

    act = c > 1.0e-4
    c_eff = tl.where(act, c, 0.0)
    has_act = tl.max(c, 0) > 1.0e-4

    mu_j = tl.load(CandMu + h * M + j)
    dmu = c_eff * mu_j
    mu_i = tl.load(BaseMuFar + h * cap_c + dst) + tl.load(BaseMuNear + h * cap_c + dst)
    inv_mu_i = 1.0 / tl.maximum(mu_i, 1.0e-12)
    v_j = tl.load(CandV + (h * M + j) * 64 + dv)
    u_i = tl.load(BaseU + (h * cap_c + dst[:, None]) * 64 + dv[None, :])
    v_i = u_i * inv_mu_i[:, None]
    diff = v_i - v_j[None, :]
    dv_sq = tl.sum(diff * diff, 1)
    delta_E = 0.5 * tl.sum((mu_i * dmu) / tl.maximum(mu_i + dmu, 1.0e-12) * dv_sq, 0)

    eps_vj = tl.load(EpsV + h * M + j)
    ok = (rel_err <= eps_k) & has_act & (delta_E <= eps_vj)

    tl.store(Accepted + h * M + j, ok.to(tl.uint8))
    tl.store(COut + (h * M + j) * 8 + i, tl.where(ok, c_eff, 0.0))


@triton.jit
def _batched_retire_ripples_kernel(
    RG,  # (H, cap_r) fp32
    RNorm,  # (H, cap_r) fp32
    RIdx,  # (H, cap_r, 8) int64
    RW,  # (H, cap_r, 8) fp32
    ROwner,  # (H, cap_r) int64
    RAlive,  # (H, cap_r) uint8
    GNow,  # (H,) fp32
    CMuFar,  # (H, cap_c) fp32
    CMuNear,  # (H, cap_c) fp32
    CDeg,  # (H, cap_c) int32
    RetCount,  # (H,) int32
    Nr,
    cap_c,
    cap_r,
    eps_loc,
):
    pid = tl.program_id(0)
    n_check = Nr - 1
    h = pid // n_check
    r = pid % n_check

    if tl.load(RAlive + h * cap_r + r) == 0:
        return
    g_now = tl.load(GNow + h)
    g_r = tl.load(RG + h * cap_r + r)
    norm_r = tl.load(RNorm + h * cap_r + r)
    eta = tl.exp(-tl.maximum(g_now - g_r, 0.0)) * norm_r
    if eta > eps_loc:
        return

    i = tl.arange(0, 8)
    idx = tl.load(RIdx + (h * cap_r + r) * 8 + i)
    w = tl.load(RW + (h * cap_r + r) * 8 + i)
    valid = idx >= 0
    safe_idx = tl.where(valid, idx, 0)

    tl.atomic_add(CMuFar + h * cap_c + safe_idx, w, mask=valid, sem="relaxed")
    tl.atomic_add(CMuNear + h * cap_c + safe_idx, -w, mask=valid, sem="relaxed")
    tl.atomic_add(CDeg + h * cap_c + safe_idx, tl.cast(-1, tl.int32), mask=valid, sem="relaxed")

    tl.store(RAlive + h * cap_r + r, tl.cast(0, tl.uint8))
    tl.store(RIdx + (h * cap_r + r) * 8 + i, tl.cast(-1, tl.int64))
    tl.store(RW + (h * cap_r + r) * 8 + i, 0.0)
    tl.store(ROwner + h * cap_r + r, tl.cast(-1, tl.int64))
    tl.atomic_add(RetCount + h, 1, sem="relaxed")


@triton.jit
def _batched_coarsen_apply_finish_kernel(
    Accepted,  # (H, M) uint8
    ValidRow,  # (H, M) uint8
    CandAtom,  # (H, M) int64
    CandIsMid,  # (H, M) int8
    CandRPos,  # (H, M) int64
    CandMu,  # (H, M) fp32
    CandV,  # (H, M, 64) fp32
    NbrIdx,  # (H, M, 8) int64
    COut,  # (H, M, 8) fp32
    CAlive,  # (H, cap_c) uint8
    CMuFar,  # (H, cap_c) fp32
    CMuNear,  # (H, cap_c) fp32
    CU,  # (H, cap_c, 64) fp32
    CDeg,  # (H, cap_c) int32
    RIdx,  # (H, cap_r, 8) int64
    RW,  # (H, cap_r, 8) fp32
    ROwner,  # (H, cap_r) int64
    MidCount,  # (H,) int32
    FarCount,  # (H,) int32
    M,
    cap_c,
    cap_r,
):
    """O(H*M) kernel: atomically updates ONLY touched base atoms + tombstones absorbed atoms."""
    pid = tl.program_id(0)
    h = pid // M
    j = pid % M

    if tl.load(ValidRow + h * M + j) == 0:
        return
    if tl.load(Accepted + h * M + j) == 0:
        return

    i = tl.arange(0, 8)
    dv = tl.arange(0, 64)

    atom = tl.load(CandAtom + h * M + j)
    mu_j = tl.load(CandMu + h * M + j)
    v_j = tl.load(CandV + (h * M + j) * 64 + dv)
    nbr = tl.load(NbrIdx + (h * M + j) * 8 + i)
    w = tl.load(COut + (h * M + j) * 8 + i)
    live = w > 0.0
    dmu = w * mu_j

    # Direct O(1) atomic update on touched base atoms only!
    tl.atomic_add(
        CU + (h * cap_c + nbr[:, None]) * 64 + dv[None, :],
        dmu[:, None] * v_j[None, :],
        mask=live[:, None],
        sem="relaxed",
    )

    # A direct ripple can own a unit near component AND receive far mass.
    # Preserve both components when the owner is subsequently shared.
    old_far = tl.load(CMuFar + h * cap_c + atom)
    # Tombstone the absorbed candidate atom
    tl.store(CAlive + h * cap_c + atom, tl.cast(0, tl.uint8))
    tl.store(CMuFar + h * cap_c + atom, 0.0)
    tl.store(CMuNear + h * cap_c + atom, 0.0)
    tl.store(CU + (h * cap_c + atom) * 64 + dv, 0.0)
    tl.store(CDeg + h * cap_c + atom, tl.cast(0, tl.int32))

    if tl.load(CandIsMid + h * M + j) != 0:
        tl.atomic_add(CMuNear + h * cap_c + nbr, w, mask=live, sem="relaxed")
        tl.atomic_add(CMuFar + h * cap_c + nbr, old_far * w, mask=live, sem="relaxed")
        tl.atomic_add(CDeg + h * cap_c + nbr, tl.where(live, 1, 0), mask=live, sem="relaxed")
        r_pos = tl.load(CandRPos + h * M + j)
        tl.store(RIdx + (h * cap_r + r_pos) * 8 + i, tl.where(live, nbr, tl.cast(-1, tl.int64)))
        tl.store(RW + (h * cap_r + r_pos) * 8 + i, w)
        tl.store(ROwner + h * cap_r + r_pos, tl.cast(-1, tl.int64))
        tl.atomic_add(MidCount + h, 1, sem="relaxed")
    else:
        tl.atomic_add(CMuFar + h * cap_c + nbr, dmu, mask=live, sem="relaxed")
        tl.atomic_add(FarCount + h, 1, sem="relaxed")


def batched_topk8(
    sim: torch.Tensor,
    forbid_mask: torch.Tensor,
    valid_row: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    H, M, N = sim.shape
    out_idx = torch.empty((H, M, 8), dtype=torch.int64, device=sim.device)
    fmask = forbid_mask.to(torch.uint8).contiguous()
    has_v = valid_row is not None
    vrow = valid_row.to(torch.uint8).contiguous() if has_v else fmask
    with torch.cuda.device(sim.device):
        _batched_topk8_kernel[(H * M,)](
            sim,
            fmask,
            vrow,
            out_idx,
            M,
            N,
            sim.stride(0),
            sim.stride(1),
            fmask.stride(0),
            HAS_VALID=has_v,
            BLOCK_N=256,
            num_warps=4,
        )
    return out_idx


def batched_fit_gate8_readonly(
    cand_k: torch.Tensor,  # (H, M, 32)
    base_k: torch.Tensor,  # (H, cap_c, 32)
    nbr_idx: torch.Tensor,  # (H, M, 8)
    cand_v: torch.Tensor,  # (H, M, 64)
    base_u: torch.Tensor,  # (H, cap_c, 64)
    cand_mu: torch.Tensor,  # (H, M)
    base_mu_far: torch.Tensor,  # (H, cap_c)
    base_mu_near: torch.Tensor,  # (H, cap_c)
    eps_v_vec: torch.Tensor,  # (H, M)
    valid_row: Optional[torch.Tensor],
    tau: float,
    eps_k: float,
    iters: int = 25,
    check_applied: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit a batch without modifying the cache. Returns (accepted_u8, c_out)."""
    H, M, _ = cand_k.shape
    cap_c = base_k.shape[1]
    c_out = torch.empty((H, M, 8), dtype=torch.float32, device=cand_k.device)
    accepted_u8 = torch.empty((H, M), dtype=torch.uint8, device=cand_k.device)
    has_v = valid_row is not None
    vrow = valid_row.to(torch.uint8).contiguous() if has_v else accepted_u8

    with torch.cuda.device(cand_k.device):
        _batched_fit_gate8_readonly_kernel[(H * M,)](
            cand_k.contiguous(),
            base_k,
            nbr_idx.contiguous(),
            cand_v.contiguous(),
            base_u,
            cand_mu.contiguous(),
            base_mu_far,
            base_mu_near,
            eps_v_vec.contiguous(),
            vrow,
            c_out,
            accepted_u8,
            M,
            cap_c,
            float(tau),
            float(eps_k),
            HAS_VALID=has_v,
            iters=iters,
            CHECK_APPLIED=check_applied,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return accepted_u8, c_out
