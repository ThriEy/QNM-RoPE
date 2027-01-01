"""Screen by 64-bit Hamming distance, then rerank 16 keys by FP32 dot product."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_ORTH_CACHE: dict[Tuple[str, int], torch.Tensor] = {}


def get_orthogonal_rot32(device: torch.device) -> torch.Tensor:
    """Deterministic orthogonal 32x32 rotation matrix for the second 32 SimHash hyperplanes."""
    key = (str(device), 32)
    w = _ORTH_CACHE.get(key)
    if w is None:
        g = torch.Generator(device="cpu")
        g.manual_seed(2026021)
        mat = torch.randn((32, 32), generator=g, dtype=torch.float32)
        q, r = torch.linalg.qr(mat)
        diag = torch.sign(torch.diag(r))
        diag = torch.where(diag == 0, torch.ones_like(diag), diag)
        w = (q * diag.unsqueeze(0)).to(device=device, dtype=torch.float32).contiguous()
        _ORTH_CACHE[key] = w
    return w


@triton.jit
def _pack_sign32(x):
    """Pack 32 FP32 values (x >= 0) into a single int32 bitmask."""
    bits = (x >= 0.0).to(tl.int32)
    shifts = tl.arange(0, 32).to(tl.int32)
    return tl.sum(bits << shifts, 0)


@triton.jit
def _swar_popc32(x):
    """Portable 32-bit population count (works identically on uint32/int32 across all Triton builds)."""
    u = x.to(tl.uint32)
    u = u - ((u >> 1) & 0x55555555)
    u = (u & 0x33333333) + ((u >> 2) & 0x33333333)
    u = (u + (u >> 4)) & 0x0F0F0F0F
    return ((u * 0x01010101) >> 24).to(tl.int32)


@triton.jit
def _compute_simhash64_kernel(
    KIn,  # (..., 32) fp32 contiguous rows (N_rows, 32)
    WOrth,  # (32, 32) fp32 orthogonal rotation
    HashLo,  # (N_rows,) int32
    HashHi,  # (N_rows,) int32
    N_rows,
):
    row = tl.program_id(0)
    if row >= N_rows:
        return
    d = tl.arange(0, 32)
    k = tl.load(KIn + row * 32 + d)
    h_lo = _pack_sign32(k)
    # Orthogonal projection k @ WOrth (32x32)
    w = tl.load(WOrth + d[:, None] * 32 + d[None, :])
    k_rot = tl.sum(k[:, None] * w, 0)
    h_hi = _pack_sign32(k_rot)
    tl.store(HashLo + row, h_lo)
    tl.store(HashHi + row, h_hi)


def compute_simhash64(k_sem: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute 64-bit orthogonal SimHash (h_lo, h_hi) of shape k_sem.shape[:-1] in int32."""
    assert k_sem.shape[-1] == 32
    orig_shape = k_sem.shape[:-1]
    k_flat = k_sem.float().contiguous().view(-1, 32)
    n_rows = k_flat.shape[0]
    w_orth = get_orthogonal_rot32(k_sem.device)
    if k_sem.is_cuda and n_rows > 0:
        h_lo = torch.empty((n_rows,), dtype=torch.int32, device=k_sem.device)
        h_hi = torch.empty((n_rows,), dtype=torch.int32, device=k_sem.device)
        with torch.cuda.device(k_sem.device):
            _compute_simhash64_kernel[(n_rows,)](k_flat, w_orth, h_lo, h_hi, n_rows, num_warps=1)
        return h_lo.view(orig_shape), h_hi.view(orig_shape)

    # CPU fallback (bit-exact with Triton kernel)
    shifts = torch.arange(32, device=k_sem.device, dtype=torch.int64)
    lo_u = ((k_flat >= 0.0).to(torch.int64) << shifts).sum(dim=-1)
    k_rot = k_flat @ w_orth
    hi_u = ((k_rot >= 0.0).to(torch.int64) << shifts).sum(dim=-1)
    return lo_u.to(torch.int32).view(orig_shape), hi_u.to(torch.int32).view(orig_shape)


@triton.jit
def _batched_simhash64_topk8_kernel(
    CandK,  # (H, M, 32) fp32
    CandLo,  # (H, M) int32
    CandHi,  # (H, M) int32
    BaseK,  # (H, cap_c, 32) fp32
    BaseLo,  # (H, cap_c) int32
    BaseHi,  # (H, cap_c) int32
    ForbidMask,  # (H, stride_fh) uint8 (1 = skip)
    ValidRow,  # (H, M) uint8 (1 = valid candidate)
    OutIdx,  # (H, M, 8) int64
    M,
    N,  # active search width <= cap_c
    cap_c,
    stride_fh,
    start_col,  # optional sharded sweep start (0 for full scan)
    end_col,  # optional sharded sweep end (N for full scan)
    HAS_VALID: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Two-pass single-launch 64-bit SimHash Top-16 -> Exact FP32 Re-Rank Top-8.
    Zero (H, M, N) similarity matrix allocation; reads only 8 bytes/atom in Pass 1!"""
    pid = tl.program_id(0)
    h = pid // M
    row = pid % M
    if HAS_VALID:
        if tl.load(ValidRow + h * M + row) == 0:
            out_ptr = OutIdx + (h * M + row) * 8
            for k in range(8):
                tl.store(out_ptr + k, tl.cast(0, tl.int64))
            return

    q_lo = tl.load(CandLo + h * M + row)
    q_hi = tl.load(CandHi + h * M + row)
    blo_ptr = BaseLo + h * cap_c
    bhi_ptr = BaseHi + h * cap_c
    f_ptr = ForbidMask + h * stride_fh

    offs_base = tl.arange(0, BLOCK_N)
    BIG = 100
    # Top-16 lowest-Hamming angular shortlist in registers
    d0 = BIG
    i0 = 0
    d1 = BIG
    i1 = 0
    d2 = BIG
    i2 = 0
    d3 = BIG
    i3 = 0
    d4 = BIG
    i4 = 0
    d5 = BIG
    i5 = 0
    d6 = BIG
    i6 = 0
    d7 = BIG
    i7 = 0
    d8 = BIG
    i8 = 0
    d9 = BIG
    i9 = 0
    d10 = BIG
    i10 = 0
    d11 = BIG
    i11 = 0
    d12 = BIG
    i12 = 0
    d13 = BIG
    i13 = 0
    d14 = BIG
    i14 = 0
    d15 = BIG
    i15 = 0

    for blk in range(start_col, end_col, BLOCK_N):
        offs = blk + offs_base
        in_b = offs < end_col
        forb = tl.load(f_ptr + offs, mask=in_b, other=1)
        ok = in_b & (forb == 0)
        b_lo = tl.load(blo_ptr + offs, mask=ok, other=0)
        b_hi = tl.load(bhi_ptr + offs, mask=ok, other=0)
        ham = _swar_popc32(q_lo ^ b_lo) + _swar_popc32(q_hi ^ b_hi)
        ham = tl.where(ok, ham, BIG)

        if tl.min(ham, 0) < d15:
            for _ in range(16):
                cur_min = tl.min(ham, 0)
                if cur_min < d15:
                    is_min = ham == cur_min
                    ci = tl.min(tl.where(is_min, offs, N), 0)
                    ham = tl.where(offs == ci, BIG, ham)
                    c = cur_min
                    sw = c < d0
                    nv = tl.where(sw, c, d0)
                    ni = tl.where(sw, ci, i0)
                    c = tl.where(sw, d0, c)
                    ci = tl.where(sw, i0, ci)
                    d0 = nv
                    i0 = ni
                    sw = c < d1
                    nv = tl.where(sw, c, d1)
                    ni = tl.where(sw, ci, i1)
                    c = tl.where(sw, d1, c)
                    ci = tl.where(sw, i1, ci)
                    d1 = nv
                    i1 = ni
                    sw = c < d2
                    nv = tl.where(sw, c, d2)
                    ni = tl.where(sw, ci, i2)
                    c = tl.where(sw, d2, c)
                    ci = tl.where(sw, i2, ci)
                    d2 = nv
                    i2 = ni
                    sw = c < d3
                    nv = tl.where(sw, c, d3)
                    ni = tl.where(sw, ci, i3)
                    c = tl.where(sw, d3, c)
                    ci = tl.where(sw, i3, ci)
                    d3 = nv
                    i3 = ni
                    sw = c < d4
                    nv = tl.where(sw, c, d4)
                    ni = tl.where(sw, ci, i4)
                    c = tl.where(sw, d4, c)
                    ci = tl.where(sw, i4, ci)
                    d4 = nv
                    i4 = ni
                    sw = c < d5
                    nv = tl.where(sw, c, d5)
                    ni = tl.where(sw, ci, i5)
                    c = tl.where(sw, d5, c)
                    ci = tl.where(sw, i5, ci)
                    d5 = nv
                    i5 = ni
                    sw = c < d6
                    nv = tl.where(sw, c, d6)
                    ni = tl.where(sw, ci, i6)
                    c = tl.where(sw, d6, c)
                    ci = tl.where(sw, i6, ci)
                    d6 = nv
                    i6 = ni
                    sw = c < d7
                    nv = tl.where(sw, c, d7)
                    ni = tl.where(sw, ci, i7)
                    c = tl.where(sw, d7, c)
                    ci = tl.where(sw, i7, ci)
                    d7 = nv
                    i7 = ni
                    sw = c < d8
                    nv = tl.where(sw, c, d8)
                    ni = tl.where(sw, ci, i8)
                    c = tl.where(sw, d8, c)
                    ci = tl.where(sw, i8, ci)
                    d8 = nv
                    i8 = ni
                    sw = c < d9
                    nv = tl.where(sw, c, d9)
                    ni = tl.where(sw, ci, i9)
                    c = tl.where(sw, d9, c)
                    ci = tl.where(sw, i9, ci)
                    d9 = nv
                    i9 = ni
                    sw = c < d10
                    nv = tl.where(sw, c, d10)
                    ni = tl.where(sw, ci, i10)
                    c = tl.where(sw, d10, c)
                    ci = tl.where(sw, i10, ci)
                    d10 = nv
                    i10 = ni
                    sw = c < d11
                    nv = tl.where(sw, c, d11)
                    ni = tl.where(sw, ci, i11)
                    c = tl.where(sw, d11, c)
                    ci = tl.where(sw, i11, ci)
                    d11 = nv
                    i11 = ni
                    sw = c < d12
                    nv = tl.where(sw, c, d12)
                    ni = tl.where(sw, ci, i12)
                    c = tl.where(sw, d12, c)
                    ci = tl.where(sw, i12, ci)
                    d12 = nv
                    i12 = ni
                    sw = c < d13
                    nv = tl.where(sw, c, d13)
                    ni = tl.where(sw, ci, i13)
                    c = tl.where(sw, d13, c)
                    ci = tl.where(sw, i13, ci)
                    d13 = nv
                    i13 = ni
                    sw = c < d14
                    nv = tl.where(sw, c, d14)
                    ni = tl.where(sw, ci, i14)
                    c = tl.where(sw, d14, c)
                    ci = tl.where(sw, i14, ci)
                    d14 = nv
                    i14 = ni
                    sw = c < d15
                    d15 = tl.where(sw, c, d15)
                    i15 = tl.where(sw, ci, i15)

    # Pass 2: Exact FP32 dot-product re-ranking of the 16 shortlist candidates -> exact Top-8!
    dk = tl.arange(0, 32)
    qk = tl.load(CandK + (h * M + row) * 32 + dk)
    bk_base = BaseK + h * cap_c * 32

    s_idx = tl.arange(0, 16)
    cand_i = tl.where(
        s_idx == 0,
        i0,
        tl.where(
            s_idx == 1,
            i1,
            tl.where(
                s_idx == 2,
                i2,
                tl.where(
                    s_idx == 3,
                    i3,
                    tl.where(
                        s_idx == 4,
                        i4,
                        tl.where(
                            s_idx == 5,
                            i5,
                            tl.where(
                                s_idx == 6,
                                i6,
                                tl.where(
                                    s_idx == 7,
                                    i7,
                                    tl.where(
                                        s_idx == 8,
                                        i8,
                                        tl.where(
                                            s_idx == 9,
                                            i9,
                                            tl.where(
                                                s_idx == 10,
                                                i10,
                                                tl.where(
                                                    s_idx == 11,
                                                    i11,
                                                    tl.where(
                                                        s_idx == 12,
                                                        i12,
                                                        tl.where(
                                                            s_idx == 13, i13, tl.where(s_idx == 14, i14, i15)
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    cand_valid = tl.where(
        s_idx == 0,
        d0 < BIG,
        tl.where(
            s_idx == 1,
            d1 < BIG,
            tl.where(
                s_idx == 2,
                d2 < BIG,
                tl.where(
                    s_idx == 3,
                    d3 < BIG,
                    tl.where(
                        s_idx == 4,
                        d4 < BIG,
                        tl.where(
                            s_idx == 5,
                            d5 < BIG,
                            tl.where(
                                s_idx == 6,
                                d6 < BIG,
                                tl.where(
                                    s_idx == 7,
                                    d7 < BIG,
                                    tl.where(
                                        s_idx == 8,
                                        d8 < BIG,
                                        tl.where(
                                            s_idx == 9,
                                            d9 < BIG,
                                            tl.where(
                                                s_idx == 10,
                                                d10 < BIG,
                                                tl.where(
                                                    s_idx == 11,
                                                    d11 < BIG,
                                                    tl.where(
                                                        s_idx == 12,
                                                        d12 < BIG,
                                                        tl.where(
                                                            s_idx == 13,
                                                            d13 < BIG,
                                                            tl.where(s_idx == 14, d14 < BIG, d15 < BIG),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    k16 = tl.load(bk_base + cand_i[:, None] * 32 + dk[None, :], mask=cand_valid[:, None], other=0.0)
    exact_sim = tl.sum(k16 * qk[None, :], 1)
    neg_inf = -3.4e38
    exact_sim = tl.where(cand_valid, exact_sim, neg_inf)

    # Extract exact Top-8 from the 16 re-ranked candidates
    out_ptr = OutIdx + (h * M + row) * 8
    for k in range(8):
        best_s = tl.max(exact_sim, 0)
        is_best = exact_sim == best_s
        best_pos = tl.min(tl.where(is_best, s_idx, 16), 0)
        best_idx = tl.sum(tl.where(s_idx == best_pos, cand_i, 0), 0)
        tl.store(out_ptr + k, best_idx.to(tl.int64))
        exact_sim = tl.where(s_idx == best_pos, neg_inf, exact_sim)


def batched_simhash64_topk8(
    cand_k: torch.Tensor,  # (H, M, 32) fp32
    cand_lo: torch.Tensor,  # (H, M) int32
    cand_hi: torch.Tensor,  # (H, M) int32
    base_k: torch.Tensor,  # (H, cap_c, 32) fp32
    base_lo: torch.Tensor,  # (H, cap_c) int32
    base_hi: torch.Tensor,  # (H, cap_c) int32
    forbid_mask: torch.Tensor,  # (H, N) bool/uint8
    N: int,
    valid_row: Optional[torch.Tensor] = None,
    start_col: int = 0,
    end_col: Optional[int] = None,
) -> torch.Tensor:
    """Single-launch 64-bit SimHash Top-16 -> Exact FP32 Re-Rank Top-8 (zero (H,M,N) HBM alloc)."""
    H, M, _ = cand_k.shape
    cap_c = base_k.shape[1]
    e_col = N if end_col is None else min(int(end_col), N)
    s_col = max(0, min(int(start_col), e_col))
    out = torch.empty((H, M, 8), dtype=torch.int64, device=cand_k.device)
    if M == 0 or e_col <= s_col:
        out.zero_()
        return out
    forb_u8 = forbid_mask.to(torch.uint8).contiguous()
    has_valid = valid_row is not None
    v_u8 = valid_row.to(torch.uint8).contiguous() if has_valid else forb_u8
    with torch.cuda.device(cand_k.device):
        _batched_simhash64_topk8_kernel[(H * M,)](
            cand_k.contiguous(),
            cand_lo.contiguous(),
            cand_hi.contiguous(),
            base_k,
            base_lo,
            base_hi,
            forb_u8,
            v_u8,
            out,
            M,
            N,
            cap_c,
            forb_u8.stride(0),
            s_col,
            e_col,
            HAS_VALID=has_valid,
            BLOCK_N=256,
            num_warps=4,
        )
    return out
