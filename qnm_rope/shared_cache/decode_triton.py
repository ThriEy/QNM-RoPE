"""Split-K attention kernels for full KV and shared content with active rotary links."""

import torch
import triton
import triton.language as tl


@triton.jit
def _batched_decode_reduce_kernel(
    Tmp,  # (H, max_tiles, 65) fp32: [log_z, val_0..val_63]
    HeadTiles,  # (H,) int32: exact number of active tiles for each head h (or None-free uniform via tensor)
    Out,  # (H, 64) fp32
    stride_th,
    BLOCK_T: tl.constexpr,
):
    h = tl.program_id(0)
    d_blk = tl.program_id(1)
    d = d_blk * 16 + tl.arange(0, 16)
    n_tiles = tl.load(HeadTiles + h)

    base = Tmp + h * stride_th
    m = -3.4e38
    denom = 0.0
    acc = tl.zeros([16], dtype=tl.float32)

    t_offs = tl.arange(0, BLOCK_T)
    for start in range(0, n_tiles, BLOCK_T):
        t = start + t_offs
        valid = t < n_tiles
        log_z = tl.load(base + t * 65, mask=valid, other=-3.4e38)
        m_blk = tl.max(log_z, 0)
        m_new = tl.maximum(m, m_blk)
        scale_old = tl.exp(m - m_new)
        w = tl.where(valid, tl.exp(log_z - m_new), 0.0)
        vals = tl.load(base + t[:, None] * 65 + 1 + d[None, :], mask=valid[:, None], other=0.0)
        acc = acc * scale_old + tl.sum(vals * w[:, None], 0)
        denom = denom * scale_old + tl.sum(w, 0)
        m = m_new

    out = acc / tl.maximum(denom, 1.0e-30)
    tl.store(Out + h * 64 + d, out)


# ===========================================================================
# 2. Fair Baseline: 3-Launch Fused Triton Flash-Decoding for FULL QNM KV
# ===========================================================================


@triton.jit
def _full_qnm_append_kernel(
    KSemIn,  # (H, 32)
    KLocIn,  # (H, 32)
    VIn,  # (H, 64)
    GIn,  # (H,)
    KSem,  # (H, cap, 32)
    KLoc,  # (H, cap, 32)
    VAll,  # (H, cap, 64)
    GAll,  # (H, cap)
    HeadTiles,  # (H,) int32
    pos,
    cap,
):
    h = tl.program_id(0)
    dk = tl.arange(0, 32)
    dv = tl.arange(0, 64)
    tl.store(KSem + (h * cap + pos) * 32 + dk, tl.load(KSemIn + h * 32 + dk))
    tl.store(KLoc + (h * cap + pos) * 32 + dk, tl.load(KLocIn + h * 32 + dk))
    tl.store(VAll + (h * cap + pos) * 64 + dv, tl.load(VIn + h * 64 + dv))
    tl.store(GAll + h * cap + pos, tl.load(GIn + h))
    tl.store(HeadTiles + h, (pos + 64) // 64)


@triton.jit
def _full_qnm_decode_tiles_kernel(
    QSem,  # (H, 32)
    QLoc,  # (H, 32)
    GNow,  # (H,)
    KSem,  # (H, cap, 32)
    KLoc,  # (H, cap, 32)
    GAll,  # (H, cap)
    VAll,  # (H, cap, 64)
    Tmp,  # (H, max_tiles, 65)
    L_len,
    cap,
    max_tiles,
    tau,
    BLOCK_N: tl.constexpr,
):
    h = tl.program_id(0)
    tile = tl.program_id(1)
    i = tl.arange(0, BLOCK_N)
    dk = tl.arange(0, 32)
    dv = tl.arange(0, 64)

    row = tile * BLOCK_N + i
    valid = row < L_len

    qs = tl.load(QSem + h * 32 + dk)
    ql = tl.load(QLoc + h * 32 + dk)
    g_now = tl.load(GNow + h)

    ks = tl.load(KSem + (h * cap + row[:, None]) * 32 + dk[None, :], mask=valid[:, None], other=0.0)
    kl = tl.load(KLoc + (h * cap + row[:, None]) * 32 + dk[None, :], mask=valid[:, None], other=0.0)
    g_r = tl.load(GAll + h * cap + row, mask=valid, other=0.0)
    v = tl.load(VAll + (h * cap + row[:, None]) * 64 + dv[None, :], mask=valid[:, None], other=0.0)

    decay = tl.exp(-tl.maximum(g_now - g_r, 0.0))
    score = (tl.sum(ks * qs[None, :], 1) + decay * tl.sum(kl * ql[None, :], 1)) / tau
    score = tl.where(valid, score, -3.4e38)

    peak = tl.max(score, 0)
    w = tl.where(valid, tl.exp(score - peak), 0.0)
    z = tl.maximum(tl.sum(w, 0), 1.0e-30)
    val_tile = tl.sum(v * w[:, None], 0) / z

    out_ptr = Tmp + (h * max_tiles + tile) * 65
    tl.store(out_ptr, peak + tl.log(z))
    tl.store(out_ptr + 1 + dv, val_tile)


def prefill_attention(attn, qs, ks, ql, kl, v, gamma):
    """Apply the 32+32 head using the projections already registered in the cache."""
    from qnm_rope.kernels import qnm_attention

    out = qnm_attention(qs, ks, ql, kl, v, gamma, tau=attn.tau, use_triton=attn.cfg.use_triton)
    return attn.o_proj(out.transpose(1, 2).flatten(2))


class FullQNMDecodeCache:
    """Fair 3-launch fused Triton Flash-Decoding baseline for Full uncompressed QNM KV cache."""

    def __init__(
        self,
        n_heads: int,
        d_sem: int,
        d_loc: int,
        d_v: int,
        tau: float,
        max_capacity: int,
        device: torch.device,
    ) -> None:
        self.H = n_heads
        self.tau = float(tau)
        self.cap = max_capacity
        self.device = device
        self._k_sem = torch.empty((n_heads, max_capacity, d_sem), dtype=torch.float32, device=device)
        self._k_loc = torch.empty((n_heads, max_capacity, d_loc), dtype=torch.float32, device=device)
        self._G = torch.empty((n_heads, max_capacity), dtype=torch.float32, device=device)
        self._v = torch.empty((n_heads, max_capacity, d_v), dtype=torch.float32, device=device)
        self._len = 0
        max_tiles = triton.cdiv(max_capacity, 64)
        self._tmp = torch.empty((n_heads, max_tiles, 65), dtype=torch.float32, device=device)
        self._out = torch.empty((n_heads, d_v), dtype=torch.float32, device=device)
        self._head_tiles = torch.empty((n_heads,), dtype=torch.int32, device=device)

    def prefill_load(
        self,
        k_sem: torch.Tensor,  # (H, L, 32)
        k_loc: torch.Tensor,  # (H, L, 32)
        G: torch.Tensor,  # (H, L)
        v: torch.Tensor,  # (H, L, 64)
    ) -> None:
        L = k_sem.shape[1]
        self._k_sem[:, :L].copy_(k_sem)
        self._k_loc[:, :L].copy_(k_loc)
        self._G[:, :L].copy_(G)
        self._v[:, :L].copy_(v)
        self._len = L

    def physical_kv_bytes(self) -> int:
        return self.H * self.cap * 129 * 4

    def live_bytes(self) -> int:
        return self.H * self._len * 129 * 4

    @torch.no_grad()
    def decode_step(
        self,
        q_sem: torch.Tensor,  # (H, 32)
        k_sem: torch.Tensor,  # (H, 32)
        q_loc: torch.Tensor,  # (H, 32)
        k_loc: torch.Tensor,  # (H, 32)
        v: torch.Tensor,  # (H, 64)
        G_t: torch.Tensor,  # (H,)
    ) -> torch.Tensor:
        pos = self._len
        L_now = pos + 1
        self._len = L_now

        n_tiles = triton.cdiv(L_now, 64)
        max_tiles = self._tmp.shape[1]

        with torch.cuda.device(self.device):
            _full_qnm_append_kernel[(self.H,)](
                k_sem.contiguous(),
                k_loc.contiguous(),
                v.contiguous(),
                G_t.contiguous(),
                self._k_sem,
                self._k_loc,
                self._v,
                self._G,
                self._head_tiles,
                pos,
                self.cap,
                num_warps=1,
            )
            _full_qnm_decode_tiles_kernel[(self.H, n_tiles)](
                q_sem.contiguous(),
                q_loc.contiguous(),
                G_t.contiguous(),
                self._k_sem,
                self._k_loc,
                self._G,
                self._v,
                self._tmp,
                L_now,
                self.cap,
                max_tiles,
                self.tau,
                BLOCK_N=64,
                num_warps=2,
                enable_fp_fusion=False,
            )
            _batched_decode_reduce_kernel[(self.H, 4)](
                self._tmp,
                self._head_tiles,
                self._out,
                max_tiles * 65,
                BLOCK_T=64,
                num_warps=2,
                enable_fp_fusion=False,
            )
        return self._out


# ===========================================================================
# 3. QNM-RoPE-2: 3-Launch Fused Triton Unified Flash-Decoding
#    - Per-head tight live width (no head blocked by another head's Nc/Nr!)
#    - Self-cleaning MuRipple buffer (zero O(Nc) MuEff copy!)
#    - Single-kernel append + ripple scatter (zero Python tensor-slice writes!)
# ===========================================================================


@triton.jit
def _qnm2_decode_append_and_scatter_kernel(
    QLoc,  # (H, 32)
    KSemIn,  # (H, 32)
    KLocIn,  # (H, 32)
    VIn,  # (H, 64)
    GNow,  # (H,)
    BaseNc,  # (H,) int32 (read-only base count before step_offset)
    BaseNr,  # (H,) int32 (read-only base count before step_offset)
    HeadTiles,  # (H,) int32 (updated by the append block for Stage 3 reduce)
    CKSem,  # (H, cap_c, 32)
    CU,  # (H, cap_c, 64)
    CMuFar,  # (H, cap_c)
    CMuNear,  # (H, cap_c)
    CAlive,  # (H, cap_c) uint8
    CFarTested,  # (H, cap_c) uint8
    CLastEpsV,  # (H, cap_c) fp32
    CRipDeg,  # (H, cap_c) int32
    RKLoc,  # (H, cap_r, 32)
    RG,  # (H, cap_r)
    RNorm,  # (H, cap_r)
    RIdx,  # (H, cap_r, 8) int64
    RW,  # (H, cap_r, 8) fp32
    ROwner,  # (H, cap_r) int64
    RAlive,  # (H, cap_r) uint8
    MuRipple,  # (H, cap_c) fp32 (guaranteed 0.0 on entry!)
    step_offset,
    max_old_nr,
    cap_c,
    cap_r,
    tau,
):
    """Fused Launch 1:
      - Block r == max_old_nr (1 per head): appends current token into C & R and writes self ripple weight.
      - Blocks r < old_nr[h]: scatters dynamic ripple weights w_{r,c} * exp(s_loc) into MuRipple.
    Zero race: new c_pos == old_nc[h] is strictly greater than any index referenced by old ripples!"""
    pid = tl.program_id(0)
    stride_g = max_old_nr + 1
    h = pid // stride_g
    r = pid % stride_g

    dk = tl.arange(0, 32)
    ql = tl.load(QLoc + h * 32 + dk)
    g_now = tl.load(GNow + h)

    if r == max_old_nr:
        c_pos = tl.load(BaseNc + h) + step_offset
        r_pos = tl.load(BaseNr + h) + step_offset
        dv = tl.arange(0, 64)
        ks_in = tl.load(KSemIn + h * 32 + dk)
        kl_in = tl.load(KLocIn + h * 32 + dk)
        v_in = tl.load(VIn + h * 64 + dv)

        # Write Content Bank atom c_pos
        c_base = h * cap_c + c_pos
        tl.store(CKSem + c_base * 32 + dk, ks_in)
        tl.store(CU + c_base * 64 + dv, v_in)
        tl.store(CMuFar + c_base, 0.0)
        tl.store(CMuNear + c_base, 1.0)
        tl.store(CAlive + c_base, tl.cast(1, tl.uint8))
        tl.store(CFarTested + c_base, tl.cast(0, tl.uint8))
        tl.store(CLastEpsV + c_base, 0.0)
        tl.store(CRipDeg + c_base, tl.cast(1, tl.int32))

        # Write Ripple Overlay entry r_pos
        r_base = h * cap_r + r_pos
        tl.store(RKLoc + r_base * 32 + dk, kl_in)
        tl.store(RG + r_base, g_now)
        tl.store(RNorm + r_base, tl.sqrt(tl.sum(kl_in * kl_in, 0)))
        i8 = tl.arange(0, 8)
        tl.store(RIdx + r_base * 8 + i8, tl.where(i8 == 0, c_pos.to(tl.int64), tl.cast(-1, tl.int64)))
        tl.store(RW + r_base * 8 + i8, tl.where(i8 == 0, 1.0, 0.0))
        tl.store(ROwner + r_base, c_pos.to(tl.int64))
        tl.store(RAlive + r_base, tl.cast(1, tl.uint8))

        # Self ripple contribution (G_now - G_now == 0 -> decay == 1.0)
        s_loc_self = tl.sum(ql * kl_in, 0) / tau
        w_self = tl.exp(tl.minimum(tl.maximum(s_loc_self, -40.0), 40.0))
        tl.store(MuRipple + c_base, w_self)

        # Record exact per-head tile count for Stage 3 reduction
        new_nc = c_pos + 1
        tl.store(HeadTiles + h, (new_nc + 63) // 64)
        return

    old_nr = tl.load(BaseNr + h) + step_offset
    if r >= old_nr:
        return
    r_base = h * cap_r + r
    if tl.load(RAlive + r_base) == 0:
        return

    kl = tl.load(RKLoc + r_base * 32 + dk)
    g_r = tl.load(RG + r_base)
    decay = tl.exp(-tl.maximum(g_now - g_r, 0.0))
    s_loc = decay * tl.sum(ql * kl, 0) / tau
    w_loc = tl.exp(tl.minimum(tl.maximum(s_loc, -40.0), 40.0))

    i8 = tl.arange(0, 8)
    idx = tl.load(RIdx + r_base * 8 + i8)
    w = tl.load(RW + r_base * 8 + i8)
    valid = (idx >= 0) & (w > 0.0)
    safe_idx = tl.where(valid, idx, 0)
    tl.atomic_add(MuRipple + h * cap_c + safe_idx, w * w_loc, mask=valid, sem="relaxed")


@triton.jit
def _qnm2_decode_content_tiles_kernel(
    QSem,  # (H, 32)
    BaseNc,  # (H,) int32
    CKSem,  # (H, cap_c, 32)
    CU,  # (H, cap_c, 64)
    CMuFar,  # (H, cap_c)
    CMuNear,  # (H, cap_c)
    CAlive,  # (H, cap_c) uint8
    MuRipple,  # (H, cap_c) fp32 (read & self-cleaned to 0.0 where nonzero!)
    Tmp,  # (H, max_tiles, 65) fp32
    step_offset,
    cap_c,
    max_tiles,
    tau,
    BLOCK_N: tl.constexpr,
):
    """Fused Launch 2: Per-head tight Split-K Flash-Decoding over ONLY live compressed atoms!
    Self-cleans nonzero MuRipple entries back to 0.0 in-flight -> zero O(Nc) copy/zero overhead!"""
    h = tl.program_id(0)
    tile = tl.program_id(1)
    nc_h = tl.load(BaseNc + h) + step_offset + 1
    if tile * BLOCK_N >= nc_h:
        return

    i = tl.arange(0, BLOCK_N)
    dk = tl.arange(0, 32)
    dv = tl.arange(0, 64)

    row = tile * BLOCK_N + i
    in_b = row < nc_h
    c_off = h * cap_c + row
    alive = tl.load(CAlive + c_off, mask=in_b, other=0) != 0
    valid = in_b & alive

    qs = tl.load(QSem + h * 32 + dk)
    ks = tl.load(CKSem + c_off[:, None] * 32 + dk[None, :], mask=valid[:, None], other=0.0)
    u = tl.load(CU + c_off[:, None] * 64 + dv[None, :], mask=valid[:, None], other=0.0)
    mu_far = tl.load(CMuFar + c_off, mask=valid, other=0.0)
    mu_near = tl.load(CMuNear + c_off, mask=valid, other=0.0)
    mu_rip = tl.load(MuRipple + c_off, mask=in_b, other=0.0)

    # Self-clean ONLY the O(Nr) touched ripple accumulators back to 0.0 for the next decode step!
    tl.store(MuRipple + c_off, 0.0, mask=in_b & (mu_rip != 0.0))

    mu_eff = mu_far + mu_rip
    mu_tot = mu_far + mu_near

    score = tl.sum(ks * qs[None, :], 1) / tau + tl.log(tl.maximum(mu_eff, 1.0e-30))
    score = tl.where(valid, score, -3.4e38)

    peak = tl.max(score, 0)
    w = tl.where(valid, tl.exp(score - peak), 0.0)
    z = tl.maximum(tl.sum(w, 0), 1.0e-30)
    w_scaled = w / tl.maximum(mu_tot, 1.0e-12)
    val_tile = tl.sum(u * w_scaled[:, None], 0) / z

    out_ptr = Tmp + (h * max_tiles + tile) * 65
    tl.store(out_ptr, peak + tl.log(z))
    tl.store(out_ptr + 1 + dv, val_tile)
