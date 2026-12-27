"""CPU-safe unit tests covering the full experimental harness:
  - Unified PE baseline family (parameter parity, forward/backward, tiled 32K-safe path)
  - 4-Axis QNM-RoPE ablation matrix
  - 4 Synthetic retrieval & division-of-labor tasks (Passkey, MQAR, VariableTracking, SelectiveCopy)
  - 4 KV-cache compression baselines (Full, SlidingWindow, StreamingLLM, H2O)
  - Multi-BPB 1K->32K extrapolation metrics & mechanism/subspace-intervention diagnostics
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from experiments.ablation_configs import make_ablation_suite, make_pe_comparison_suite
from qnm_rope import (
    IGNORE_INDEX,
    QNMTransformerConfig,
    QNMTransformerLM,
    SUPPORTED_PE_TYPES,
    build_lm,
    build_synthetic_dataset,
    compute_multi_bpb,
    evaluate_kv_compression,
    extract_gamma_profile,
    run_subspace_intervention,
)
from qnm_rope.baselines import _tiled_biased_causal_attention


@pytest.mark.parametrize("pe_type", list(SUPPORTED_PE_TYPES))
def test_all_pe_models_forward_backward_and_extrapolation(pe_type: str):
    """Every PE model in the comparison suite runs cleanly at 1x and 2x train length on CPU."""
    torch.manual_seed(0)
    cfg = QNMTransformerConfig(
        pe_type=pe_type,
        vocab_size=128,
        d_model=64,
        n_layers=3,
        n_heads=4,
        d_k=16,
        d_v=16,
        max_seq_len=256,
        yarn_orig_max_seq_len=32,
        swa_window=16,
        hybrid_global_every=3,
        use_triton=False,
    )
    model = build_lm(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))

    logits = model(x)
    assert logits.shape == (2, 32, cfg.vocab_size)
    loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))
    loss.backward()
    assert torch.isfinite(loss)
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()

    # Zero-shot 2x length extrapolation inference (including YaRN dynamic scale > 1)
    model.eval()
    with torch.no_grad():
        x_long = torch.randint(0, cfg.vocab_size, (1, 70))
        logits_long = model(x_long)
        assert logits_long.shape == (1, 70, cfg.vocab_size)
        assert torch.isfinite(logits_long).all()


@pytest.mark.parametrize("bias_type", ["alibi", "fox", "swa", "fire"])
def test_tiled_biased_causal_attention_matches_dense_exactly(bias_type: str):
    """Query-tiled 32K-safe evaluation path must match single-pass dense attention to FP64 machine precision."""
    torch.manual_seed(5)
    B, H, L, d = 1, 3, 45, 8
    q = torch.randn(B, H, L, d, dtype=torch.float64)
    k = torch.randn(B, H, L, d, dtype=torch.float64)
    v = torch.randn(B, H, L, d, dtype=torch.float64)
    slopes = torch.tensor([0.5, 0.25, 0.125], dtype=torch.float64)
    cum_decay = torch.cumsum(F.softplus(torch.randn(B, H, L, dtype=torch.float64) - 2.0), dim=-1)

    def fire_fn(q_idx, k_idx, dtype):
        dist = (q_idx - k_idx).clamp(min=0).to(dtype)
        x = torch.log(0.7 * dist + 1.0) / torch.log(0.7 * q_idx.to(dtype).clamp(min=2.0) + 1.0)
        return (-x.unsqueeze(0).unsqueeze(0)).expand(1, H, q_idx.shape[0], k_idx.shape[1])

    dense = _tiled_biased_causal_attention(
        q, k, v, scale=1.0 / (d ** 0.5), bias_type=bias_type,
        slopes=slopes, cum_decay=cum_decay, window=12, fire_bias_fn=fire_fn, q_tile=100,
    )
    tiled = _tiled_biased_causal_attention(
        q, k, v, scale=1.0 / (d ** 0.5), bias_type=bias_type,
        slopes=slopes, cum_decay=cum_decay, window=12, fire_bias_fn=fire_fn, q_tile=11,
    )
    assert (dense - tiled).abs().max().item() < 1e-13


def test_ablation_suite_all_configs_instantiate_and_run():
    """All 4-axis QNM-RoPE ablations (including d_sem=0 and d_loc=0) run forward & backward cleanly."""
    torch.manual_seed(1)
    for name, cfg in make_ablation_suite(vocab_size=128, max_seq_len=128, train_seq_len=32).items():
        # Shrink width/depth for fast CPU smoke test while keeping exact ablation knobs
        small_cfg = QNMTransformerConfig(
            pe_type="qnm_rope",
            vocab_size=64,
            d_model=64,
            n_layers=2,
            n_heads=2,
            d_k=32,
            d_v=32,
            d_sem=cfg.d_sem // 2 if cfg.d_sem is not None else 16,
            d_loc=cfg.d_loc // 2 if cfg.d_loc is not None else 16,
            gamma_mode=cfg.gamma_mode,
            qk_norm_mode=cfg.qk_norm_mode,
            gamma_min_scale=cfg.gamma_min_scale,
            use_triton=False,
        )
        m = build_lm(small_cfg)
        x = torch.randint(0, 64, (2, 20))
        y = torch.randint(0, 64, (2, 20))
        loss = F.cross_entropy(m(x).view(-1, 64), y.view(-1))
        loss.backward()
        assert torch.isfinite(loss), f"Non-finite loss for ablation {name}"


def test_15m_preset_parameter_parity():
    """Verify the 15M preset stays near 15M and parameter-matched across all PE baselines."""
    suite = make_pe_comparison_suite(vocab_size=32768, max_seq_len=2048, train_seq_len=1024)
    counts = {pe: sum(p.numel() for p in build_lm(cfg).parameters()) for pe, cfg in suite.items()}
    base = counts["rope"]
    assert 14_500_000 <= base <= 16_000_000
    for pe, c in counts.items():
        assert abs(c - base) / base < 0.002, f"Parameter drift too large for {pe}: {c} vs {base}"


@pytest.mark.parametrize("task", ["passkey", "mqar", "var_tracking", "selective_copy"])
def test_all_four_synthetic_tasks_and_length_scaling(task: str):
    """Verify all 4 synthetic retrieval benchmarks generate valid tokens & masked targets at 1x and 4x lengths."""
    for seq_len in (128, 512):
        ds = build_synthetic_dataset(task=task, seq_len=seq_len, n_samples=8, vocab_size=256, seed=42)
        inp, tgt = ds[0]
        assert inp.shape == (seq_len,)
        assert tgt.shape == (seq_len,)
        assert int(inp.min().item()) >= 0 and int(inp.max().item()) < 256
        valid = tgt != IGNORE_INDEX
        assert int(valid.sum().item()) >= 1
        assert int(tgt[valid].min().item()) >= 0 and int(tgt[valid].max().item()) < 256


def test_kv_compression_baselines_exact_full_parity_and_budget_bounds():
    """Verify Full KV matches dense forward to FP64 precision, and eviction baselines obey budget strictly."""
    torch.manual_seed(17)
    for pe in ("rope", "qnm_rope"):
        cfg = QNMTransformerConfig(
            pe_type=pe, vocab_size=64, d_model=32, n_layers=2, n_heads=2,
            d_k=16, d_v=16, d_sem=8, d_loc=8, use_triton=False,
        )
        model = build_lm(cfg).double().eval()
        ids = torch.randint(0, 64, (1, 48))

        with torch.no_grad():
            dense = model(ids)
            full_logits, full_stats = evaluate_kv_compression(model, ids, method="full", chunk_size=16)
            assert (dense - full_logits).abs().max().item() < 1e-12
            assert full_stats["retention_ratio"] == pytest.approx(1.0)

            for method in ("sliding_window", "streaming_llm", "h2o"):
                logits_m, stats_m = evaluate_kv_compression(model, ids, method=method, budget=16, n_sink=4, chunk_size=16)
                assert torch.isfinite(logits_m).all()
                assert stats_m["avg_total_slots"] <= 16.0 + 1e-6
                assert stats_m["retention_ratio"] <= 16.0 / 48.0 + 1e-6

            if isinstance(model, QNMTransformerLM):
                logits_q, stats_q = evaluate_kv_compression(
                    model, ids, method="qnm_dual_zone", eps_loc=0.5, eps_k=0.5, eps_v=2.0
                )
                assert torch.isfinite(logits_q).all()
                assert stats_q["seq_len"] == 48.0


def test_multi_bpb_and_mechanism_diagnostics():
    """Verify multi-BPB bucket decomposition (up to 32K) and QNM causal subspace intervention."""
    # Simulate a 32K token NLL stream with slight improvement in tail
    nll = torch.linspace(3.0, 2.5, steps=32767).unsqueeze(0)
    mb = compute_multi_bpb(nll, bytes_per_token=4.0, tail_window=1024, prefix_window=1024)
    assert mb["seq_len"] == 32768
    assert mb["tail_bpb"] < mb["prefix_bpb"]
    assert mb["delta_bpb"] < 0.0
    assert set(mb["bucket_bpb"].keys()) == {
        "0-1024", "1024-2048", "2048-4096", "4096-8192", "8192-16384", "16384-32768"
    }

    torch.manual_seed(3)
    cfg = QNMTransformerConfig(
        pe_type="qnm_rope", vocab_size=64, d_model=32, n_layers=2, n_heads=2,
        d_k=16, d_v=16, d_sem=8, d_loc=8, use_triton=False,
    )
    model = QNMTransformerLM(cfg).eval()
    ids = torch.randint(0, 64, (2, 24))
    prof = extract_gamma_profile(model, ids)
    assert prof["gamma_tokens"].shape == (2, 2, 2, 24)
    assert prof["half_life"].shape == (2, 2)
    assert torch.isfinite(prof["half_life"]).all()

    interv = run_subspace_intervention(model, ids[:, :-1], ids[:, 1:])
    for key in ("full_loss", "zero_loc_loss", "zero_sem_loss", "shuffle_loc_loss", "delta_loss_zero_loc", "delta_loss_zero_sem"):
        assert key in interv and torch.isfinite(torch.tensor(interv[key]))


def test_exact_token_bytes_bpb_and_train_lm_cpu_smoke(tmp_path):
    """Verify exact token_bytes True BPB (excluding 0-byte specials) and end-to-end CPU train_lm + run_suite."""
    import math
    import numpy as np
    from experiments.run_suite import build_commands
    from experiments.train_lm import build_arg_parser, train

    # 1. Exact True BPB exclusion of 0-byte special tokens
    nll = torch.tensor([[100.0, 2.0, 4.0, 6.0]])
    tb = torch.tensor([[0.0, 2.0, 2.0, 4.0]])
    mb = compute_multi_bpb(nll, token_bytes=tb, tail_window=2, prefix_window=2)
    expected_full = (2.0 + 4.0 + 6.0) / (math.log(2.0) * (2.0 + 2.0 + 4.0))
    assert mb["full_bpb"] == pytest.approx(expected_full, rel=1e-6)

    # 2. Tiny uint16 .bin shard + token_bytes.npy + 2-step CPU train_lm smoke test
    vocab = 64
    shard_dir = tmp_path / "train_shards"
    shard_dir.mkdir()
    rng = np.random.default_rng(0)
    rng.integers(0, vocab, size=2000, dtype=np.uint16).tofile(shard_dir / "shard_00.bin")
    val_bin = tmp_path / "val.bin"
    rng.integers(0, vocab, size=1000, dtype=np.uint16).tofile(val_bin)
    tb_path = tmp_path / "token_bytes.npy"
    tb_arr = np.full((vocab,), 4, dtype=np.int32)
    tb_arr[0] = 0
    np.save(tb_path, tb_arr)

    out_dir = tmp_path / "run_qnm"
    parser = build_arg_parser()
    args = parser.parse_args([
        "--pe", "qnm_rope",
        "--train-dir", str(shard_dir),
        "--val-bin", str(val_bin),
        "--token-bytes", str(tb_path),
        "--vocab-size", str(vocab),
        "--d-model", "32",
        "--n-layers", "2",
        "--n-heads", "2",
        "--seq-len", "32",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--max-steps", "2",
        "--val-seqs", "4",
        "--eval-extrap-lens", "32", "64",
        "--extrap-seqs", "2",
        "--device", "cpu",
        "--out-dir", str(out_dir),
    ])
    summary = train(args)
    assert (out_dir / "ckpt_final.pt").exists()
    assert (out_dir / "summary.json").exists()
    assert summary["final_val_bpb"] is not None and summary["final_val_bpb"] > 0.0
    assert "32" in summary["extrapolation"] and "64" in summary["extrapolation"]
    assert summary["mechanisms"] is not None

    # 3. Verify run_suite builds expected command counts
    import argparse
    s_args = argparse.Namespace(
        suite="main7", seeds=[42, 43, 44], train_dir=None, val_bin=None, token_bytes=None,
        vocab_size=32768, seq_len=1024, batch_size=16, grad_accum=4, total_tokens=300_000_000,
        schedule="wsd", extrap_lens=[1024, 2048], out_root=str(tmp_path / "q"), skip_existing=False, dry_run=True,
    )
    assert len(build_commands(s_args)) == 30  # 10 PE x 3 seeds
    s_args.suite = "ablations"
    s_args.seeds = [42]
    from experiments.ablation_configs import make_ablation_suite
    assert len(build_commands(s_args)) == len(make_ablation_suite())
    s_args.suite = "synthetic"
    assert len(build_commands(s_args)) == 4
