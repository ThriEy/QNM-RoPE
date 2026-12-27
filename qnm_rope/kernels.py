"""FlashQNM: High-performance BF16/TF32 Triton Kernels & Exact PyTorch Reference for QNM-RoPE.

Computes causal QNM-RoPE attention without materializing O(L^2) attention matrices in HBM:

    A_{t, j} = ( <q_sem_t, k_sem_j> + exp(-(Gamma_t - Gamma_j)) * <q_loc_t, k_loc_j> ) / tau

where Gamma_t = sum_{s <= t} gamma_s >= 0 is a monotonic cumulative damping schedule, so
exp(-(Gamma_t - Gamma_j)) in (0, 1] for all causal pairs j <= t (overflow-free).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def _next_pow2(n: int) -> int:
    p = 16
    while p < n:
        p <<= 1
    return p


def can_use_triton_qnm(q_sem: torch.Tensor, q_loc: torch.Tensor, d_v: int) -> bool:
    """Return True if the FlashQNM Triton kernel can execute on the given tensors."""
    d_sem = q_sem.shape[-1]
    d_loc = q_loc.shape[-1]
    return (
        HAS_TRITON
        and q_sem.is_cuda
        and q_sem.dtype in (torch.bfloat16, torch.float32)
        and 16 <= d_sem <= 128
        and 16 <= d_loc <= 128
        and 16 <= d_v <= 128
    )


def pytorch_qnm_attention(
    q_sem: torch.Tensor,
    k_sem: torch.Tensor,
    q_loc: torch.Tensor,
    k_loc: torch.Tensor,
    v: torch.Tensor,
    Gamma: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    """Exact causal QNM-RoPE attention in PyTorch (CPU/GPU, FP32/FP64/BF16, overflow-free)."""
    orig_dtype = q_sem.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    L = q_sem.shape[2]
    with torch.amp.autocast("cuda", enabled=False):
        s_sem = torch.matmul(q_sem.to(compute_dtype), k_sem.to(compute_dtype).transpose(-1, -2))
        s_loc = torch.matmul(q_loc.to(compute_dtype), k_loc.to(compute_dtype).transpose(-1, -2))
        Gf = Gamma.to(compute_dtype)
        diff_G = (Gf.unsqueeze(-1) - Gf.unsqueeze(-2)).clamp(min=0.0)
        logits = (s_sem + torch.exp(-diff_G) * s_loc) / tau
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=q_sem.device), diagonal=1)
        logits = logits.masked_fill(causal, float("-inf"))
        P = F.softmax(logits, dim=-1)
        out = torch.matmul(P, v.to(compute_dtype))
    return out.to(orig_dtype)


if HAS_TRITON:

    @triton.jit
    def _triton_qnm_fwd_kernel(
        Qs_ptr, Ks_ptr, Ql_ptr, Kl_ptr, V_ptr, G_ptr, O_ptr, LSE_ptr,
        s_qsb, s_qsq, s_qsd,
        s_ksb, s_ksk, s_ksd,
        s_qlb, s_qlq, s_qld,
        s_klb, s_klk, s_kld,
        s_vb, s_vk, s_vd,
        s_gb, s_gt,
        s_ob, s_oq, s_od,
        s_lb, s_lq,
        L, d_sem, d_loc, d_v, inv_tau,
        USE_BF16: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_DS: tl.constexpr,
        BLOCK_DL: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ):
        bh = tl.program_id(0)
        qt = tl.program_id(1)
        q_start = qt * BLOCK_Q

        q_offs = q_start + tl.arange(0, BLOCK_Q)
        ds_offs = tl.arange(0, BLOCK_DS)
        dl_offs = tl.arange(0, BLOCK_DL)
        dv_offs = tl.arange(0, BLOCK_DV)

        q_mask = q_offs < L
        ds_mask = ds_offs < d_sem
        dl_mask = dl_offs < d_loc
        dv_mask = dv_offs < d_v

        qs = tl.load(
            Qs_ptr + bh * s_qsb + q_offs[:, None] * s_qsq + ds_offs[None, :] * s_qsd,
            mask=q_mask[:, None] & ds_mask[None, :],
            other=0.0,
        )
        ql = tl.load(
            Ql_ptr + bh * s_qlb + q_offs[:, None] * s_qlq + dl_offs[None, :] * s_qld,
            mask=q_mask[:, None] & dl_mask[None, :],
            other=0.0,
        )
        gq = tl.load(G_ptr + bh * s_gb + q_offs * s_gt, mask=q_mask, other=0.0).to(tl.float32)

        if USE_BF16:
            qs = qs.to(tl.bfloat16)
            ql = ql.to(tl.bfloat16)

        m_i = tl.full([BLOCK_Q], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
        acc = tl.zeros([BLOCK_Q, BLOCK_DV], dtype=tl.float32)

        k_end = tl.minimum(q_start + BLOCK_Q, L)
        for k_start in range(0, k_end, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < L
            causal = (k_offs[None, :] <= q_offs[:, None]) & q_mask[:, None] & k_mask[None, :]

            ks = tl.load(
                Ks_ptr + bh * s_ksb + k_offs[:, None] * s_ksk + ds_offs[None, :] * s_ksd,
                mask=k_mask[:, None] & ds_mask[None, :],
                other=0.0,
            )
            kl = tl.load(
                Kl_ptr + bh * s_klb + k_offs[:, None] * s_klk + dl_offs[None, :] * s_kld,
                mask=k_mask[:, None] & dl_mask[None, :],
                other=0.0,
            )
            v = tl.load(
                V_ptr + bh * s_vb + k_offs[:, None] * s_vk + dv_offs[None, :] * s_vd,
                mask=k_mask[:, None] & dv_mask[None, :],
                other=0.0,
            )
            gk = tl.load(G_ptr + bh * s_gb + k_offs * s_gt, mask=k_mask, other=0.0).to(tl.float32)

            if USE_BF16:
                s_sem = tl.dot(qs, tl.trans(ks.to(tl.bfloat16)))
                s_loc = tl.dot(ql, tl.trans(kl.to(tl.bfloat16)))
            else:
                s_sem = tl.dot(qs, tl.trans(ks), allow_tf32=True)
                s_loc = tl.dot(ql, tl.trans(kl), allow_tf32=True)

            decay = tl.exp(-tl.maximum(gq[:, None] - gk[None, :], 0.0))
            scores = tl.where(causal, (s_sem + decay * s_loc) * inv_tau, float("-inf"))

            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
            p = tl.where(causal, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            if USE_BF16:
                acc += tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
            else:
                acc += tl.dot(p, v, allow_tf32=True)
            m_i = m_new

        lse = m_i + tl.log(tl.maximum(l_i, 1e-12))
        out = acc / tl.maximum(l_i[:, None], 1e-12)
        tl.store(LSE_ptr + bh * s_lb + q_offs * s_lq, lse, mask=q_mask)
        tl.store(
            O_ptr + bh * s_ob + q_offs[:, None] * s_oq + dv_offs[None, :] * s_od,
            out.to(tl.bfloat16) if USE_BF16 else out,
            mask=q_mask[:, None] & dv_mask[None, :],
        )

    @triton.jit
    def _triton_qnm_bwd_dq_kernel(
        Qs_ptr, Ks_ptr, Ql_ptr, Kl_ptr, V_ptr, G_ptr, dO_ptr, LSE_ptr, Drow_ptr,
        dQs_ptr, dQl_ptr, dGq_ptr,
        s_qsb, s_qsq, s_qsd,
        s_ksb, s_ksk, s_ksd,
        s_qlb, s_qlq, s_qld,
        s_klb, s_klk, s_kld,
        s_vb, s_vk, s_vd,
        s_gb, s_gt,
        s_dob, s_doq, s_dod,
        s_lb, s_lq,
        L, d_sem, d_loc, d_v, inv_tau,
        USE_BF16: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_DS: tl.constexpr,
        BLOCK_DL: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ):
        bh = tl.program_id(0)
        qt = tl.program_id(1)
        q_start = qt * BLOCK_Q

        q_offs = q_start + tl.arange(0, BLOCK_Q)
        ds_offs = tl.arange(0, BLOCK_DS)
        dl_offs = tl.arange(0, BLOCK_DL)
        dv_offs = tl.arange(0, BLOCK_DV)

        q_mask = q_offs < L
        ds_mask = ds_offs < d_sem
        dl_mask = dl_offs < d_loc
        dv_mask = dv_offs < d_v

        qs = tl.load(
            Qs_ptr + bh * s_qsb + q_offs[:, None] * s_qsq + ds_offs[None, :] * s_qsd,
            mask=q_mask[:, None] & ds_mask[None, :],
            other=0.0,
        )
        ql = tl.load(
            Ql_ptr + bh * s_qlb + q_offs[:, None] * s_qlq + dl_offs[None, :] * s_qld,
            mask=q_mask[:, None] & dl_mask[None, :],
            other=0.0,
        )
        do = tl.load(
            dO_ptr + bh * s_dob + q_offs[:, None] * s_doq + dv_offs[None, :] * s_dod,
            mask=q_mask[:, None] & dv_mask[None, :],
            other=0.0,
        )
        gq = tl.load(G_ptr + bh * s_gb + q_offs * s_gt, mask=q_mask, other=0.0).to(tl.float32)
        lse = tl.load(LSE_ptr + bh * s_lb + q_offs * s_lq, mask=q_mask, other=0.0)
        d_row = tl.load(Drow_ptr + bh * s_lb + q_offs * s_lq, mask=q_mask, other=0.0)

        if USE_BF16:
            qs = qs.to(tl.bfloat16)
            ql = ql.to(tl.bfloat16)
            do = do.to(tl.bfloat16)

        dqs = tl.zeros([BLOCK_Q, BLOCK_DS], dtype=tl.float32)
        dql = tl.zeros([BLOCK_Q, BLOCK_DL], dtype=tl.float32)
        dgq = tl.zeros([BLOCK_Q], dtype=tl.float32)

        k_end = tl.minimum(q_start + BLOCK_Q, L)
        for k_start in range(0, k_end, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < L
            causal = (k_offs[None, :] <= q_offs[:, None]) & q_mask[:, None] & k_mask[None, :]

            ks = tl.load(
                Ks_ptr + bh * s_ksb + k_offs[:, None] * s_ksk + ds_offs[None, :] * s_ksd,
                mask=k_mask[:, None] & ds_mask[None, :],
                other=0.0,
            )
            kl = tl.load(
                Kl_ptr + bh * s_klb + k_offs[:, None] * s_klk + dl_offs[None, :] * s_kld,
                mask=k_mask[:, None] & dl_mask[None, :],
                other=0.0,
            )
            v = tl.load(
                V_ptr + bh * s_vb + k_offs[:, None] * s_vk + dv_offs[None, :] * s_vd,
                mask=k_mask[:, None] & dv_mask[None, :],
                other=0.0,
            )
            gk = tl.load(G_ptr + bh * s_gb + k_offs * s_gt, mask=k_mask, other=0.0).to(tl.float32)

            if USE_BF16:
                ks_c = ks.to(tl.bfloat16)
                kl_c = kl.to(tl.bfloat16)
                v_c = v.to(tl.bfloat16)
                s_sem = tl.dot(qs, tl.trans(ks_c))
                s_loc = tl.dot(ql, tl.trans(kl_c))
                dp = tl.dot(do, tl.trans(v_c))
            else:
                ks_c = ks
                kl_c = kl
                s_sem = tl.dot(qs, tl.trans(ks), allow_tf32=True)
                s_loc = tl.dot(ql, tl.trans(kl), allow_tf32=True)
                dp = tl.dot(do, tl.trans(v), allow_tf32=True)

            diff_g = gq[:, None] - gk[None, :]
            decay = tl.exp(-tl.maximum(diff_g, 0.0))
            scores = (s_sem + decay * s_loc) * inv_tau
            p = tl.where(causal, tl.exp(scores - lse[:, None]), 0.0)
            ds = tl.where(causal, p * (dp - d_row[:, None]) * inv_tau, 0.0)
            ds_loc = ds * decay

            if USE_BF16:
                dqs += tl.dot(ds.to(tl.bfloat16), ks_c)
                dql += tl.dot(ds_loc.to(tl.bfloat16), kl_c)
            else:
                dqs += tl.dot(ds, ks_c, allow_tf32=True)
                dql += tl.dot(ds_loc, kl_c, allow_tf32=True)

            dgq += tl.sum(tl.where(causal & (diff_g >= 0.0), -ds_loc * s_loc, 0.0), axis=1)

        tl.store(
            dQs_ptr + bh * s_qsb + q_offs[:, None] * s_qsq + ds_offs[None, :] * s_qsd,
            dqs,
            mask=q_mask[:, None] & ds_mask[None, :],
        )
        tl.store(
            dQl_ptr + bh * s_qlb + q_offs[:, None] * s_qlq + dl_offs[None, :] * s_qld,
            dql,
            mask=q_mask[:, None] & dl_mask[None, :],
        )
        tl.store(dGq_ptr + bh * s_gb + q_offs * s_gt, dgq, mask=q_mask)

    @triton.jit
    def _triton_qnm_bwd_dkv_kernel(
        Qs_ptr, Ks_ptr, Ql_ptr, Kl_ptr, V_ptr, G_ptr, dO_ptr, LSE_ptr, Drow_ptr,
        dKs_ptr, dKl_ptr, dV_ptr, dGk_ptr,
        s_qsb, s_qsq, s_qsd,
        s_ksb, s_ksk, s_ksd,
        s_qlb, s_qlq, s_qld,
        s_klb, s_klk, s_kld,
        s_vb, s_vk, s_vd,
        s_gb, s_gt,
        s_dob, s_doq, s_dod,
        s_lb, s_lq,
        L, d_sem, d_loc, d_v, inv_tau,
        USE_BF16: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_DS: tl.constexpr,
        BLOCK_DL: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ):
        bh = tl.program_id(0)
        kt = tl.program_id(1)
        k_start = kt * BLOCK_K

        k_offs = k_start + tl.arange(0, BLOCK_K)
        ds_offs = tl.arange(0, BLOCK_DS)
        dl_offs = tl.arange(0, BLOCK_DL)
        dv_offs = tl.arange(0, BLOCK_DV)

        k_mask = k_offs < L
        ds_mask = ds_offs < d_sem
        dl_mask = dl_offs < d_loc
        dv_mask = dv_offs < d_v

        ks = tl.load(
            Ks_ptr + bh * s_ksb + k_offs[:, None] * s_ksk + ds_offs[None, :] * s_ksd,
            mask=k_mask[:, None] & ds_mask[None, :],
            other=0.0,
        )
        kl = tl.load(
            Kl_ptr + bh * s_klb + k_offs[:, None] * s_klk + dl_offs[None, :] * s_kld,
            mask=k_mask[:, None] & dl_mask[None, :],
            other=0.0,
        )
        v = tl.load(
            V_ptr + bh * s_vb + k_offs[:, None] * s_vk + dv_offs[None, :] * s_vd,
            mask=k_mask[:, None] & dv_mask[None, :],
            other=0.0,
        )
        gk = tl.load(G_ptr + bh * s_gb + k_offs * s_gt, mask=k_mask, other=0.0).to(tl.float32)

        if USE_BF16:
            ks = ks.to(tl.bfloat16)
            kl = kl.to(tl.bfloat16)
            v = v.to(tl.bfloat16)

        dks = tl.zeros([BLOCK_K, BLOCK_DS], dtype=tl.float32)
        dkl = tl.zeros([BLOCK_K, BLOCK_DL], dtype=tl.float32)
        dv = tl.zeros([BLOCK_K, BLOCK_DV], dtype=tl.float32)
        dgk = tl.zeros([BLOCK_K], dtype=tl.float32)

        q_begin = (k_start // BLOCK_Q) * BLOCK_Q
        for q_start in range(q_begin, L, BLOCK_Q):
            q_offs = q_start + tl.arange(0, BLOCK_Q)
            q_mask = q_offs < L
            causal = (k_offs[None, :] <= q_offs[:, None]) & q_mask[:, None] & k_mask[None, :]

            qs = tl.load(
                Qs_ptr + bh * s_qsb + q_offs[:, None] * s_qsq + ds_offs[None, :] * s_qsd,
                mask=q_mask[:, None] & ds_mask[None, :],
                other=0.0,
            )
            ql = tl.load(
                Ql_ptr + bh * s_qlb + q_offs[:, None] * s_qlq + dl_offs[None, :] * s_qld,
                mask=q_mask[:, None] & dl_mask[None, :],
                other=0.0,
            )
            do = tl.load(
                dO_ptr + bh * s_dob + q_offs[:, None] * s_doq + dv_offs[None, :] * s_dod,
                mask=q_mask[:, None] & dv_mask[None, :],
                other=0.0,
            )
            gq = tl.load(G_ptr + bh * s_gb + q_offs * s_gt, mask=q_mask, other=0.0).to(tl.float32)
            lse = tl.load(LSE_ptr + bh * s_lb + q_offs * s_lq, mask=q_mask, other=0.0)
            d_row = tl.load(Drow_ptr + bh * s_lb + q_offs * s_lq, mask=q_mask, other=0.0)

            if USE_BF16:
                qs_c = qs.to(tl.bfloat16)
                ql_c = ql.to(tl.bfloat16)
                do_c = do.to(tl.bfloat16)
                s_sem = tl.dot(qs_c, tl.trans(ks))
                s_loc = tl.dot(ql_c, tl.trans(kl))
                dp = tl.dot(do_c, tl.trans(v))
            else:
                qs_c = qs
                ql_c = ql
                do_c = do
                s_sem = tl.dot(qs, tl.trans(ks), allow_tf32=True)
                s_loc = tl.dot(ql, tl.trans(kl), allow_tf32=True)
                dp = tl.dot(do, tl.trans(v), allow_tf32=True)

            diff_g = gq[:, None] - gk[None, :]
            decay = tl.exp(-tl.maximum(diff_g, 0.0))
            scores = (s_sem + decay * s_loc) * inv_tau
            p = tl.where(causal, tl.exp(scores - lse[:, None]), 0.0)
            ds = tl.where(causal, p * (dp - d_row[:, None]) * inv_tau, 0.0)
            ds_loc = ds * decay

            if USE_BF16:
                dv += tl.dot(tl.trans(p.to(tl.bfloat16)), do_c)
                dks += tl.dot(tl.trans(ds.to(tl.bfloat16)), qs_c)
                dkl += tl.dot(tl.trans(ds_loc.to(tl.bfloat16)), ql_c)
            else:
                dv += tl.dot(tl.trans(p), do_c, allow_tf32=True)
                dks += tl.dot(tl.trans(ds), qs_c, allow_tf32=True)
                dkl += tl.dot(tl.trans(ds_loc), ql_c, allow_tf32=True)

            dgk += tl.sum(tl.where(causal & (diff_g >= 0.0), ds_loc * s_loc, 0.0), axis=0)

        tl.store(
            dKs_ptr + bh * s_ksb + k_offs[:, None] * s_ksk + ds_offs[None, :] * s_ksd,
            dks,
            mask=k_mask[:, None] & ds_mask[None, :],
        )
        tl.store(
            dKl_ptr + bh * s_klb + k_offs[:, None] * s_klk + dl_offs[None, :] * s_kld,
            dkl,
            mask=k_mask[:, None] & dl_mask[None, :],
        )
        tl.store(
            dV_ptr + bh * s_vb + k_offs[:, None] * s_vk + dv_offs[None, :] * s_vd,
            dv,
            mask=k_mask[:, None] & dv_mask[None, :],
        )
        tl.store(dGk_ptr + bh * s_gb + k_offs * s_gt, dgk, mask=k_mask)


class _TritonQNMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_sem, k_sem, q_loc, k_loc, v, Gamma, tau: float):
        orig_dtype = q_sem.dtype
        use_bf16 = orig_dtype == torch.bfloat16
        B, H, L, d_sem = q_sem.shape
        d_loc = q_loc.shape[-1]
        d_v = v.shape[-1]
        BH = B * H
        inv_tau = 1.0 / tau

        with torch.amp.autocast("cuda", enabled=False):
            qs = q_sem.contiguous().view(BH, L, d_sem)
            ks = k_sem.contiguous().view(BH, L, d_sem)
            ql = q_loc.contiguous().view(BH, L, d_loc)
            kl = k_loc.contiguous().view(BH, L, d_loc)
            vf = v.to(torch.bfloat16 if use_bf16 else torch.float32).contiguous().view(BH, L, d_v)
            Gf = Gamma.float().contiguous().view(BH, L)

            O = torch.empty((BH, L, d_v), dtype=torch.bfloat16 if use_bf16 else torch.float32, device=q_sem.device)
            LSE = torch.empty((BH, L), dtype=torch.float32, device=q_sem.device)

            BDS, BDL, BDV = _next_pow2(d_sem), _next_pow2(d_loc), _next_pow2(d_v)
            BLOCK_Q = 64 if (use_bf16 or max(BDS, BDL, BDV) <= 64) else 32
            BLOCK_K = 64 if (use_bf16 or max(BDS, BDL, BDV) <= 64) else 32
            num_stages = 2 if (use_bf16 or max(BDS, BDL, BDV) <= 64) else 1
            _triton_qnm_fwd_kernel[(BH, triton.cdiv(L, BLOCK_Q))](
                qs, ks, ql, kl, vf, Gf, O, LSE,
                qs.stride(0), qs.stride(1), qs.stride(2),
                ks.stride(0), ks.stride(1), ks.stride(2),
                ql.stride(0), ql.stride(1), ql.stride(2),
                kl.stride(0), kl.stride(1), kl.stride(2),
                vf.stride(0), vf.stride(1), vf.stride(2),
                Gf.stride(0), Gf.stride(1),
                O.stride(0), O.stride(1), O.stride(2),
                LSE.stride(0), LSE.stride(1),
                L, d_sem, d_loc, d_v, inv_tau,
                USE_BF16=use_bf16,
                BLOCK_Q=BLOCK_Q,
                BLOCK_K=BLOCK_K,
                BLOCK_DS=BDS,
                BLOCK_DL=BDL,
                BLOCK_DV=BDV,
                num_stages=num_stages,
            )

        ctx.save_for_backward(qs, ks, ql, kl, vf, Gf, O, LSE)
        ctx.meta = (B, H, L, d_sem, d_loc, d_v, inv_tau, orig_dtype, Gamma.dtype, use_bf16)
        return O.view(B, H, L, d_v).to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_out):
        qs, ks, ql, kl, vf, Gf, O, LSE = ctx.saved_tensors
        B, H, L, d_sem, d_loc, d_v, inv_tau, orig_dtype, g_dtype, use_bf16 = ctx.meta
        BH = B * H

        with torch.amp.autocast("cuda", enabled=False):
            do = grad_out.to(torch.bfloat16 if use_bf16 else torch.float32).contiguous().view(BH, L, d_v)
            Drow = (O.float() * do.float()).sum(dim=-1).contiguous()

            dqs = torch.empty((BH, L, d_sem), dtype=torch.float32, device=qs.device)
            dql = torch.empty((BH, L, d_loc), dtype=torch.float32, device=qs.device)
            dgq = torch.empty((BH, L), dtype=torch.float32, device=qs.device)

            dks = torch.empty((BH, L, d_sem), dtype=torch.float32, device=qs.device)
            dkl = torch.empty((BH, L, d_loc), dtype=torch.float32, device=qs.device)
            dv = torch.empty((BH, L, d_v), dtype=torch.float32, device=qs.device)
            dgk = torch.empty((BH, L), dtype=torch.float32, device=qs.device)

            BDS, BDL, BDV = _next_pow2(d_sem), _next_pow2(d_loc), _next_pow2(d_v)
            BLOCK_Q = 64 if (use_bf16 and max(BDS, BDL, BDV) <= 64) else 32
            BLOCK_K = 64 if (use_bf16 and max(BDS, BDL, BDV) <= 64) else 32
            num_stages = 2 if (use_bf16 and max(BDS, BDL, BDV) <= 64) else 1

            _triton_qnm_bwd_dq_kernel[(BH, triton.cdiv(L, BLOCK_Q))](
                qs, ks, ql, kl, vf, Gf, do, LSE, Drow, dqs, dql, dgq,
                qs.stride(0), qs.stride(1), qs.stride(2),
                ks.stride(0), ks.stride(1), ks.stride(2),
                ql.stride(0), ql.stride(1), ql.stride(2),
                kl.stride(0), kl.stride(1), kl.stride(2),
                vf.stride(0), vf.stride(1), vf.stride(2),
                Gf.stride(0), Gf.stride(1),
                do.stride(0), do.stride(1), do.stride(2),
                LSE.stride(0), LSE.stride(1),
                L, d_sem, d_loc, d_v, inv_tau,
                USE_BF16=use_bf16,
                BLOCK_Q=BLOCK_Q,
                BLOCK_K=BLOCK_K,
                BLOCK_DS=BDS,
                BLOCK_DL=BDL,
                BLOCK_DV=BDV,
                num_stages=num_stages,
            )
            _triton_qnm_bwd_dkv_kernel[(BH, triton.cdiv(L, BLOCK_K))](
                qs, ks, ql, kl, vf, Gf, do, LSE, Drow, dks, dkl, dv, dgk,
                qs.stride(0), qs.stride(1), qs.stride(2),
                ks.stride(0), ks.stride(1), ks.stride(2),
                ql.stride(0), ql.stride(1), ql.stride(2),
                kl.stride(0), kl.stride(1), kl.stride(2),
                vf.stride(0), vf.stride(1), vf.stride(2),
                Gf.stride(0), Gf.stride(1),
                do.stride(0), do.stride(1), do.stride(2),
                LSE.stride(0), LSE.stride(1),
                L, d_sem, d_loc, d_v, inv_tau,
                USE_BF16=use_bf16,
                BLOCK_Q=BLOCK_Q,
                BLOCK_K=BLOCK_K,
                BLOCK_DS=BDS,
                BLOCK_DL=BDL,
                BLOCK_DV=BDV,
                num_stages=num_stages,
            )
            dG = dgq + dgk

        return (
            dqs.view(B, H, L, d_sem).to(orig_dtype),
            dks.view(B, H, L, d_sem).to(orig_dtype),
            dql.view(B, H, L, d_loc).to(orig_dtype),
            dkl.view(B, H, L, d_loc).to(orig_dtype),
            dv.view(B, H, L, d_v).to(orig_dtype),
            dG.view(B, H, L).to(g_dtype),
            None,
        )


def triton_qnm_attention(
    q_sem: torch.Tensor,
    k_sem: torch.Tensor,
    q_loc: torch.Tensor,
    k_loc: torch.Tensor,
    v: torch.Tensor,
    Gamma: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    """FlashQNM Triton forward & atomic-free backward (requires CUDA + Triton)."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed; use qnm_attention() or pytorch_qnm_attention().")
    return _TritonQNMFn.apply(q_sem, k_sem, q_loc, k_loc, v, Gamma, float(tau))


def qnm_attention(
    q_sem: torch.Tensor,
    k_sem: torch.Tensor,
    q_loc: torch.Tensor,
    k_loc: torch.Tensor,
    v: torch.Tensor,
    Gamma: torch.Tensor,
    tau: float,
    use_triton: bool = True,
) -> torch.Tensor:
    """Unified causal QNM-RoPE attention dispatcher (FlashQNM Triton with exact PyTorch fallback)."""
    if use_triton and can_use_triton_qnm(q_sem, q_loc, v.shape[-1]):
        return triton_qnm_attention(q_sem, k_sem, q_loc, k_loc, v, Gamma, tau)
    return pytorch_qnm_attention(q_sem, k_sem, q_loc, k_loc, v, Gamma, tau)
