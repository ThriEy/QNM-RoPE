"""End-to-end demonstration of QNM-RoPE with Transformer LM, FlashQNM Triton kernels,
and inference-time Dual-Zone Sub-Simplex RKHS Absorption.

Run:
    python -m examples.demo
"""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from qnm_rope import (
    HAS_TRITON,
    QNMDualZoneCache,
    QNMTransformerConfig,
    QNMTransformerLM,
    RoPETransformerLM,
)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def benchmark_fwd_bwd(
    model: torch.nn.Module,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    use_bf16: bool,
    iters: int = 10,
) -> float:
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    def run_once() -> None:
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        loss.backward()

    for _ in range(3):
        run_once()
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        run_once()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return (batch_size * seq_len * iters) / dt


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    print("=" * 72)
    print(f"QNM-RoPE Standalone Demo | Device: {device} | Triton: {HAS_TRITON} | BF16: {use_bf16}")
    print("=" * 72)

    cfg = QNMTransformerConfig(
        vocab_size=2048,
        d_model=256,
        n_layers=4,
        n_heads=4,
        d_k=64,
        d_v=64,
        d_sem=32,
        d_loc=32,
        max_seq_len=2048,
        gamma_mode="static",
        use_triton=True,
    )
    qnm_lm = QNMTransformerLM(cfg).to(device)
    rope_lm = RoPETransformerLM(cfg).to(device)

    p_qnm = count_params(qnm_lm)
    p_rope = count_params(rope_lm)
    print(f"\n[1] Parameter Count (d_model={cfg.d_model}, L={cfg.n_layers}, H={cfg.n_heads}, d_sem={cfg.d_sem}, d_loc={cfg.d_loc})")
    print(f"    QNMTransformerLM  : {p_qnm:,} params")
    print(f"    RoPETransformerLM : {p_rope:,} params (diff: +{p_qnm - p_rope:,} for static damping)")

    print("\n[2] Forward + Backward Throughput Benchmark")
    for seq_len in (512, 1024):
        bs = 4 if device.type == "cuda" else 1
        tps_qnm = benchmark_fwd_bwd(qnm_lm, bs, seq_len, cfg.vocab_size, device, use_bf16, iters=8 if device.type == "cuda" else 2)
        tps_rope = benchmark_fwd_bwd(rope_lm, bs, seq_len, cfg.vocab_size, device, use_bf16, iters=8 if device.type == "cuda" else 2)
        print(f"    L={seq_len:4d} (B={bs}): QNM-RoPE = {tps_qnm:9,.0f} tok/s | Standard RoPE = {tps_rope:9,.0f} tok/s")

    print("\n[3] End-to-End Toy Training Smoke Test (Synthetic Repeating-Motif LM)")
    opt = torch.optim.AdamW(qnm_lm.parameters(), lr=1e-3, weight_decay=0.01)
    motif = torch.randint(0, 64, (4, 16), device=device)
    seq = motif.repeat(1, 8)  # (4, 128)
    inp, tgt = seq[:, :-1], seq[:, 1:]
    losses = []
    for step in range(40):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = qnm_lm(inp)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), tgt.reshape(-1))
        loss.backward()
        opt.step()
        if step in (0, 19, 39):
            losses.append((step, float(loss.item())))
    for step, lv in losses:
        print(f"    step {step:2d}: loss = {lv:.4f}")

    print("\n[4] Inference-Time Dual-Zone KV Cache & Sub-Simplex RKHS Absorption")
    qnm_lm.eval()
    eval_ids = torch.randint(0, 64, (1, 16), device=device).repeat(1, 32)  # (1, 512) structured text
    with torch.no_grad():
        dense_logits = qnm_lm(eval_ids)
        dual_no_abs, stats_no_abs = qnm_lm.forward_with_absorption_stats(eval_ids, enable_absorption=False)
        max_diff = float((dense_logits - dual_no_abs).abs().max().item())

        dual_abs, stats_abs = qnm_lm.forward_with_absorption_stats(
            eval_ids,
            enable_absorption=True,
            eps_loc=0.5,
            eps_k=0.35,
            eps_v=2.0,
        )
        abs_mean_diff = float((dense_logits - dual_abs).abs().mean().item())

    print(f"    Dense vs. chunked (absorption OFF): max |logit_dense - logit_dual| = {max_diff:.3e}")
    print(f"    Dual-Zone (absorption ON, L={int(stats_abs['seq_len'])}):")
    print(f"      avg_loc_slots   = {stats_abs['avg_loc_slots']:.1f}")
    print(f"      avg_sem_slots   = {stats_abs['avg_sem_slots']:.1f}")
    print(f"      avg_total_slots = {stats_abs['avg_total_slots']:.1f} (retention = {100.0 * stats_abs['retention_ratio']:.1f}%)")
    print(f"      avg_migrated    = {stats_abs['avg_migrated']:.1f} | avg_absorbed = {stats_abs['avg_absorbed']:.1f}")
    print(f"      mean |logit diff| = {abs_mean_diff:.4f}")

    # FP64 exact energy non-increase check on a standalone cache
    cache = QNMDualZoneCache(
        d_sem=16, d_loc=16, d_v=16, tau=4.0,
        eps_loc=0.5, eps_k=0.4, eps_v=2.0, absorb_batch=32, device="cpu", dtype=torch.float64,
    )
    cluster_keys = F.normalize(torch.randn(4, 16, dtype=torch.float64), dim=-1) * 2.0
    cluster_vals = torch.randn(4, 16, dtype=torch.float64) * 0.5
    max_energy_violation = 0.0
    g_cur = 0.0
    for t in range(160):
        cid = t % 4
        ks = cluster_keys[cid] + 0.02 * torch.randn(16, dtype=torch.float64)
        kl = F.normalize(torch.randn(16, dtype=torch.float64), dim=-1)
        v = cluster_vals[cid] + 0.02 * torch.randn(16, dtype=torch.float64)
        g_cur += 0.2
        e_before = cache.value_energy() + 0.5 * float((v * v).sum().item())
        cache.step(ks, ks, kl, kl, v, g_cur, enable_absorption=True)
        e_after = cache.value_energy()
        max_energy_violation = max(max_energy_violation, e_after - e_before)
    print(
        f"    FP64 energy audit: absorbed={cache.total_absorbed}, slots={cache.total_slots}/160, "
        f"max(E_after - E_before)={max_energy_violation:.3e} (tolerance 1e-11)"
    )

    print("\n[5] Incremental Autoregressive Generation with QNMDualZoneCache")
    prompt = torch.randint(0, cfg.vocab_size, (1, 32), device=device)
    gen_ids, gen_stats = qnm_lm.generate(prompt, max_new_tokens=16, temperature=0.8, top_k=32, enable_absorption=True)
    print(
        f"    Generated shape: {tuple(gen_ids.shape)} | "
        f"avg_slots={gen_stats['avg_total_slots']:.1f}/{int(gen_stats['seq_len'])}"
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
