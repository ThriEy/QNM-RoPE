"""Declarative 15M Backbone Preset & 4-Axis QNM-RoPE Ablation Registry.

Provides exact, parameter-matched configurations for:
  1. The positional encodings listed in SUPPORTED_PE_TYPES
  2. The 4-axis QNM-RoPE ablation matrix:
     - Axis A: Subspace split ratio d_sem : d_loc in {0:64, 16:48, 32:32, 48:16, 64:0}
     - Axis B: Damping parameterization gamma_mode in {dynamic, static, fixed}
     - Axis C: QK-Norm mode in {subspace, joint, none}
     - Axis D: Slow anchor floor gamma_min=0 vs all-positive floor
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict

from qnm_rope import QNMTransformerConfig, SUPPORTED_PE_TYPES


def make_15m_config(
    pe_type: str = "qnm_rope",
    vocab_size: int = 32768,
    max_seq_len: int = 32768,
    train_seq_len: int = 1024,
) -> QNMTransformerConfig:
    """Standard ~15.2M total-parameter Decoder-only Transformer preset (d=256, L=8, H=4, d_k=64).

    With tied 32,768-vocab embeddings:
      - Embedding: ~8.39M
      - 8 Transformer blocks (SwiGLU h=768, QKVO): ~6.83M non-embedding
      - Total: ~15.22M parameters across all PE variants (within <0.1% parity)
      - Exact 3:1 SWAN-GPT layer ratio (6 local SWA-RoPE + 2 global NoPE)
      - Exact 1-to-1 4-head multi-scale damping floor (0.0, 0.002, 0.01, 0.04)
    """
    return QNMTransformerConfig(
        pe_type=pe_type,
        vocab_size=vocab_size,
        d_model=256,
        n_layers=8,
        n_heads=4,
        d_k=64,
        d_v=64,
        d_sem=32,
        d_loc=32,
        ffn_hidden_dim=768,
        max_seq_len=max_seq_len,
        logit_softcap=None,
        yarn_orig_max_seq_len=train_seq_len,
        swa_window=512,
        hybrid_global_every=4,  # L=8 -> layers 3,7 global NoPE; layers 0,1,2,4,5,6 local SWA-RoPE
        gamma_min_scale=(0.0, 0.002, 0.01, 0.04),
        gamma_bias_init=-4.0,
    )


def make_pe_comparison_suite(
    vocab_size: int = 32768,
    max_seq_len: int = 32768,
    train_seq_len: int = 1024,
) -> Dict[str, QNMTransformerConfig]:
    """Return all PE presets. For static QNM-RoPE use make_ablation_suite()["gamma_static_learnable"]."""
    return {
        pe: make_15m_config(pe_type=pe, vocab_size=vocab_size, max_seq_len=max_seq_len, train_seq_len=train_seq_len)
        for pe in SUPPORTED_PE_TYPES
    }


def make_ablation_suite(
    vocab_size: int = 32768,
    max_seq_len: int = 32768,
    train_seq_len: int = 1024,
) -> Dict[str, QNMTransformerConfig]:
    """Return the complete 4-axis QNM-RoPE ablation matrix anchored at the 15M default config."""
    base = make_15m_config(
        pe_type="qnm_rope",
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        train_seq_len=train_seq_len,
    )
    suite: Dict[str, QNMTransformerConfig] = {
        "qnm_default_32_32": base,
        # Axis A: d_sem : d_loc split ratio
        "split_0_64_pure_damped_rope": replace(base, d_sem=0, d_loc=64),
        "split_16_48": replace(base, d_sem=16, d_loc=48),
        "split_48_16": replace(base, d_sem=48, d_loc=16),
        "split_64_0_pure_nope_norm": replace(base, d_sem=64, d_loc=0),
        # Axis B: Damping parameterization
        "gamma_static_learnable": replace(base, gamma_mode="static"),
        "gamma_fixed_floor_only": replace(base, gamma_mode="fixed"),
        "zero_damping_32_32": replace(base, gamma_mode="fixed", gamma_min_scale=(0.0, 0.0, 0.0, 0.0)),
        "zero_damping_hope_grid": replace(
            base, gamma_mode="fixed", gamma_min_scale=(0.0, 0.0, 0.0, 0.0), rope_freq_mode="hope_high_freq"
        ),
        # Static-anchored single-variable ablations (exact 15,209,760 param parity with QNM-S)
        "static_split_0_64_pure_damped_rope": replace(base, gamma_mode="static", d_sem=0, d_loc=64),
        "static_qknorm_joint": replace(base, gamma_mode="static", qk_norm_mode="joint"),
        # Axis C: QK-Norm mode
        "qknorm_joint": replace(base, qk_norm_mode="joint"),
        "qknorm_none": replace(base, qk_norm_mode="none"),
        # Axis D: Anchor head floor
        "no_slow_anchor": replace(base, gamma_min_scale=(0.002, 0.006, 0.015, 0.04)),
        "qnm_d_zero_floor": replace(base, gamma_min_scale=(0.0, 0.0, 0.0, 0.0)),
    }
    return suite


if __name__ == "__main__":
    from qnm_rope import build_lm

    print("=== 15M PE Comparison Family (vocab=32768) ===")
    for name, cfg in make_pe_comparison_suite().items():
        m = build_lm(cfg)
        n_params = sum(p.numel() for p in m.parameters())
        n_non_emb = n_params - m.embed.weight.numel()
        print(f"  {name:14s} | total = {n_params:10,d} | non_emb = {n_non_emb:9,d}")

    print("\n=== 15M 4-Axis QNM-RoPE Ablation Suite ===")
    for name, cfg in make_ablation_suite().items():
        m = build_lm(cfg)
        n_params = sum(p.numel() for p in m.parameters())
        print(
            f"  {name:28s} | d_sem={cfg.d_sem:2d}, d_loc={cfg.d_loc:2d}, "
            f"gamma={cfg.gamma_mode:7s}, norm={cfg.qk_norm_mode:8s} | params={n_params:10,d}"
        )
