"""Comprehensive unit tests for standalone QNM-RoPE."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from qnm_rope import (
    HAS_TRITON,
    QNMDualZoneCache,
    QNMTransformerConfig,
    QNMTransformerLM,
    RoPETransformerLM,
    can_use_triton_qnm,
    project_subsimplex,
    pytorch_qnm_attention,
    solve_subsimplex_rkhs_nnls,
    triton_qnm_attention,
)


def test_overflow_free_damping_and_strict_causality():
    """Verify overflow-free damping for extreme Gamma and strict zero future gradient."""
    torch.manual_seed(0)
    B, H, L, d_sem, d_loc, d_v = 2, 3, 24, 16, 16, 16
    q_sem = torch.randn(B, H, L, d_sem, requires_grad=True)
    k_sem = torch.randn(B, H, L, d_sem, requires_grad=True)
    q_loc = torch.randn(B, H, L, d_loc, requires_grad=True)
    k_loc = torch.randn(B, H, L, d_loc, requires_grad=True)
    v = torch.randn(B, H, L, d_v, requires_grad=True)
    # Huge cumulative damping Gamma_t up to 1e4 must never overflow or produce NaN
    gamma = torch.full((B, H, L), 500.0)
    Gamma = torch.cumsum(gamma, dim=-1).requires_grad_(True)

    out = pytorch_qnm_attention(q_sem, k_sem, q_loc, k_loc, v, Gamma, tau=math.sqrt(d_sem + d_loc))
    assert torch.isfinite(out).all()

    # Strict causality: output at position t0 must have zero gradient w.r.t. tokens > t0
    t0 = 10
    loss = out[:, :, t0, :].sum()
    loss.backward()
    for grad in (q_sem.grad, k_sem.grad, q_loc.grad, k_loc.grad, v.grad, Gamma.grad):
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert grad[:, :, t0 + 1 :].abs().max().item() == 0.0


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seq_len", [64, 130])
def test_triton_flashqnm_forward_and_backward_parity(dtype: torch.dtype, seq_len: int):
    """Compare FlashQNM Triton forward & all 6 backward gradients against exact PyTorch reference."""
    torch.manual_seed(123)
    device = torch.device("cuda")
    B, H, d_sem, d_loc, d_v = 2, 3, 32, 32, 64
    tau = math.sqrt(d_sem + d_loc)

    base = [
        torch.randn(B, H, seq_len, d_sem, device=device, dtype=dtype),
        torch.randn(B, H, seq_len, d_sem, device=device, dtype=dtype),
        torch.randn(B, H, seq_len, d_loc, device=device, dtype=dtype),
        torch.randn(B, H, seq_len, d_loc, device=device, dtype=dtype),
        torch.randn(B, H, seq_len, d_v, device=device, dtype=dtype),
        torch.cumsum(F.softplus(torch.randn(B, H, seq_len, device=device) * 0.2 - 2.0), dim=-1),
    ]
    grad_out = torch.randn(B, H, seq_len, d_v, device=device, dtype=dtype)

    ref_in = [t.detach().clone().requires_grad_(True) for t in base]
    tri_in = [t.detach().clone().requires_grad_(True) for t in base]
    assert can_use_triton_qnm(tri_in[0], tri_in[2], d_v)

    out_ref = pytorch_qnm_attention(*ref_in, tau=tau)
    out_ref.backward(grad_out)

    out_tri = triton_qnm_attention(*tri_in, tau=tau)
    out_tri.backward(grad_out)

    fwd_tol = 3e-2 if dtype == torch.bfloat16 else 5e-3
    bwd_tol = 8e-2 if dtype == torch.bfloat16 else 8e-3
    assert (out_ref.float() - out_tri.float()).abs().max().item() < fwd_tol

    for idx, (r, t) in enumerate(zip(ref_in, tri_in)):
        assert r.grad is not None and t.grad is not None
        max_err = (r.grad.float() - t.grad.float()).abs().max().item()
        scale = max(1.0, r.grad.float().abs().max().item())
        assert max_err / scale < bwd_tol, f"Grad mismatch at arg {idx}: rel_err={max_err / scale:.4e}"


def test_subsimplex_projection_and_rkhs_nnls_invariants():
    """Verify sub-simplex constraints (c >= 0, sum c <= 1) and RKHS reconstruction accuracy."""
    torch.manual_seed(7)
    raw = torch.randn(32, 8)
    proj = project_subsimplex(raw)
    assert (proj >= -1e-7).all()
    assert (proj.sum(dim=-1) <= 1.0 + 1e-6).all()

    # Exact match in neighbor set should yield ~0 RKHS error
    tau = 4.0
    nbr = F.normalize(torch.randn(4, 6, 16, dtype=torch.float64), dim=-1) * 2.0
    target_close = nbr[:, 2, :] + 1e-4 * torch.randn(4, 16, dtype=torch.float64)
    c_close, err_close = solve_subsimplex_rkhs_nnls(target_close, nbr, tau=tau, iters=30)
    assert (c_close >= -1e-9).all()
    assert (c_close.sum(dim=-1) <= 1.0 + 1e-9).all()
    assert err_close.max().item() < 1e-3

    # Opposite-sign key should have large RKHS reconstruction error
    target_opp = -nbr[:, 0, :]
    _, err_opp = solve_subsimplex_rkhs_nnls(target_opp, nbr, tau=tau, iters=30)
    assert err_opp.min().item() > 0.5


def test_exact_coarse_graining_and_fp64_energy_non_increase():
    """Identical (k_sem, v) absorption must preserve attention output to FP64 machine precision,
    and general batched absorption must satisfy E_V' <= E_V unconditionally."""
    torch.manual_seed(11)
    d_sem, d_loc, d_v = 8, 8, 8
    tau = math.sqrt(d_sem + d_loc)

    # 1. Exact coarse-graining invariance on identical keys & values
    c_ref = QNMDualZoneCache(d_sem, d_loc, d_v, tau=tau, eps_loc=1e-2, eps_k=1e-4, eps_v=1e-4, nnls_m=4, absorb_batch=8, dtype=torch.float64)
    c_abs = QNMDualZoneCache(d_sem, d_loc, d_v, tau=tau, eps_loc=1e-2, eps_k=1e-4, eps_v=1e-4, nnls_m=4, absorb_batch=8, dtype=torch.float64)

    base_k = F.normalize(torch.randn(2, d_sem, dtype=torch.float64), dim=-1) * 2.0
    base_v = torch.randn(2, d_v, dtype=torch.float64)
    g_cur = 0.0
    for t in range(30):
        idx = t % 2
        ks = base_k[idx]
        kl = F.normalize(torch.randn(d_loc, dtype=torch.float64), dim=-1)
        v = base_v[idx]
        g_cur += 2.0  # rapidly decays local component so slots migrate to H_sem
        c_ref.step(ks, ks, kl, kl, v, g_cur, enable_absorption=False)
        c_abs.step(ks, ks, kl, kl, v, g_cur, enable_absorption=True)

    assert c_abs.total_absorbed > 0
    assert c_abs.total_slots < c_ref.total_slots

    # Query after absorption with a fresh token (high Gamma so all old local terms are negligible)
    q_s = torch.randn(d_sem, dtype=torch.float64)
    q_l = torch.zeros(d_loc, dtype=torch.float64)
    v_q = torch.randn(d_v, dtype=torch.float64)
    g_cur += 30.0
    out_ref = c_ref.step(q_s, q_s, q_l, q_l, v_q, g_cur, enable_absorption=False)
    out_abs = c_abs.step(q_s, q_s, q_l, q_l, v_q, g_cur, enable_absorption=False)
    assert (out_ref - out_abs).abs().max().item() < 1e-10

    # 2. General noisy clusters: unconditional energy non-increase E_V' <= E_V
    c_eng = QNMDualZoneCache(d_sem, d_loc, d_v, tau=tau, eps_loc=0.5, eps_k=0.5, eps_v=5.0, nnls_m=4, absorb_batch=16, dtype=torch.float64)
    g_cur = 0.0
    for t in range(120):
        idx = t % 2
        ks = base_k[idx] + 0.05 * torch.randn(d_sem, dtype=torch.float64)
        kl = F.normalize(torch.randn(d_loc, dtype=torch.float64), dim=-1)
        v = base_v[idx] + 0.1 * torch.randn(d_v, dtype=torch.float64)
        g_cur += 0.5
        e_before = c_eng.value_energy() + 0.5 * float((v * v).sum().item())
        c_eng.step(ks, ks, kl, kl, v, g_cur, enable_absorption=True)
        e_after = c_eng.value_energy()
        assert e_after <= e_before + 1e-12
    assert c_eng.total_absorbed > 0


def test_qnm_transformer_dense_dual_and_generate_parity():
    """Verify QNMTransformerLM dense forward, Dual-Zone prefill, and incremental decode match exactly."""
    torch.manual_seed(42)
    cfg = QNMTransformerConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_k=16,
        d_v=16,
        d_sem=8,
        d_loc=8,
        max_seq_len=256,
        use_triton=False,
    )
    model = QNMTransformerLM(cfg).double().eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 40))

    with torch.no_grad():
        dense_logits = model(ids)
        dual_logits, stats_off = model.forward_with_absorption_stats(ids, enable_absorption=False)
        assert (dense_logits - dual_logits).abs().max().item() < 1e-12
        assert stats_off["retention_ratio"] == pytest.approx(1.0)

        # Greedy autoregressive decode from first 25 tokens must match full-sequence greedy logits
        prompt = ids[:, :25]
        gen_ids, gen_stats = model.generate(prompt, max_new_tokens=6, temperature=0.0, enable_absorption=False)
        assert gen_ids.shape == (1, 31)
        assert gen_stats["seq_len"] == 31.0

        # Check every generated token matches dense argmax step-by-step
        cur = prompt.clone()
        for step in range(6):
            step_logits = model(cur)[:, -1, :]
            expected_tok = torch.argmax(step_logits, dim=-1, keepdim=True)
            assert gen_ids[0, 25 + step].item() == expected_tok.item()
            cur = torch.cat([cur, expected_tok], dim=1)

        # Verify absorption ON produces finite logits and activates compression
        abs_logits, stats_on = model.forward_with_absorption_stats(
            ids[:, :8].repeat(1, 16),
            enable_absorption=True,
            eps_loc=0.9,
            eps_k=0.5,
            eps_v=5.0,
        )
        assert torch.isfinite(abs_logits).all()
        assert stats_on["avg_migrated"] > 0.0


def test_training_step_qnm_and_rope_baseline():
    """Smoke-test forward & backward pass of QNMTransformerLM and RoPETransformerLM."""
    torch.manual_seed(99)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = QNMTransformerConfig(
        vocab_size=256,
        d_model=128,
        n_layers=2,
        n_heads=2,
        d_k=64,
        d_v=64,
        d_sem=32,
        d_loc=32,
        max_seq_len=256,
        use_triton=True,
    )
    x = torch.randint(0, cfg.vocab_size, (2, 70), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 70), device=device)

    for ModelCls in (QNMTransformerLM, RoPETransformerLM):
        model = ModelCls(cfg).to(device)
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))
        loss.backward()
        assert torch.isfinite(loss)
        for p in model.parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all()
