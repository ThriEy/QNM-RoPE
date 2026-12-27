"""1K -> 32K Multi-BPB Length Extrapolation, KV-Compression Pareto, & Mechanism Evaluator.

Evaluates trained checkpoints (or random-init smoke runs) across:
  1. Multi-BPB length extrapolation from L=1024 up to L=32768:
     - full_bpb, prefix_bpb ([0, 1K)), tail_bpb ([L-1K, L)), delta_bpb, and logarithmic bucket_bpb
  2. KV-Cache Compression Pareto (Full, SlidingWindow, StreamingLLM, H2O, QNM Dual-Zone RKHS Absorption)
  3. QNM-RoPE Mechanism Diagnostics (per-layer/head half-lives & causal subspace knock-out)

Example (run when GPU is free):
    python experiments/run_extrapolation_eval.py --pe qnm_rope --checkpoint ckpt.pt \
        --data-bin val.bin --eval-lens 1024 2048 4096 8192 16384 32768 --bytes-per-token 4.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from experiments.ablation_configs import make_15m_config
from qnm_rope import (
    QNMTransformerLM,
    SUPPORTED_PE_TYPES,
    build_lm,
    compute_multi_bpb,
    evaluate_kv_compression,
    evaluate_lm_multi_bpb,
    extract_gamma_profile,
    load_token_bytes,
    run_subspace_intervention,
)


def load_eval_sequences(
    data_bin: str | None,
    n_seqs: int,
    seq_len: int,
    vocab_size: int,
    seed: int = 42,
) -> torch.Tensor:
    """Load (n_seqs, seq_len) uint16 token chunks via zero-copy memmap, or synthesize deterministic test data."""
    if data_bin is None:
        g = torch.Generator().manual_seed(seed)
        return torch.randint(0, vocab_size, (n_seqs, seq_len), generator=g, dtype=torch.long)

    mm = np.memmap(data_bin, dtype=np.uint16, mode="r")
    needed = n_seqs * seq_len
    if mm.size < needed:
        raise ValueError(f"Binary file {data_bin} has only {mm.size} tokens; need {needed} for {n_seqs}x{seq_len}")
    return torch.from_numpy(np.array(mm[:needed], dtype=np.int64).reshape(n_seqs, seq_len))


def main() -> None:
    parser = argparse.ArgumentParser(description="1K->32K Multi-BPB extrapolation & KV-compression evaluator.")
    parser.add_argument("--pe", type=str, default="qnm_rope", choices=list(SUPPORTED_PE_TYPES))
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional state_dict checkpoint path.")
    parser.add_argument("--data-bin", type=str, default=None, help="Optional uint16 flat token stream for LM eval.")
    parser.add_argument("--token-bytes", type=str, default=None, help="Optional token_bytes.npy for exact True BPB.")
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--train-len", type=int, default=1024)
    parser.add_argument("--eval-lens", nargs="+", type=int, default=[1024, 2048, 4096, 8192, 16384, 32768])
    parser.add_argument("--n-seqs", type=int, default=4)
    parser.add_argument("--bytes-per-token", type=float, default=1.0)
    parser.add_argument("--run-kv-pareto", action="store_true")
    parser.add_argument("--kv-len", type=int, default=2048)
    parser.add_argument("--kv-budgets", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    max_len = max(args.eval_lens + [args.kv_len])
    cfg = make_15m_config(
        pe_type=args.pe,
        vocab_size=args.vocab_size,
        max_seq_len=max_len + 64,
        train_seq_len=args.train_len,
    )
    cfg.use_triton = device.type == "cuda"
    model = build_lm(cfg).to(device).eval()

    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    tb_table = load_token_bytes(args.token_bytes) if args.token_bytes is not None else None
    report: Dict[str, object] = {"pe_type": args.pe, "extrapolation": {}, "kv_pareto": [], "mechanisms": None}

    print(f"=== Multi-BPB Length Extrapolation ({args.pe}) ===")
    for L in args.eval_lens:
        seqs = load_eval_sequences(args.data_bin, args.n_seqs, L, args.vocab_size)
        metrics = evaluate_lm_multi_bpb(
            model, seqs, bytes_per_token=args.bytes_per_token, token_bytes_table=tb_table,
            tail_window=args.train_len, prefix_window=args.train_len, use_bf16=use_bf16,
        )
        report["extrapolation"][str(L)] = metrics
        print(
            f"  L={L:5d} | full_bpb={metrics['full_bpb']:.4f} | prefix_1k={metrics['prefix_bpb']:.4f} "
            f"| tail_1k={metrics['tail_bpb']:.4f} | delta={metrics['delta_bpb']:+.4f}"
        )

    if args.run_kv_pareto and args.pe in ("qnm_rope", "rope"):
        print(f"\n=== KV Compression Pareto (L={args.kv_len}) ===")
        seq = load_eval_sequences(args.data_bin, 1, args.kv_len, args.vocab_size).to(device)
        inp, tgt = seq[:, :-1], seq[:, 1:]
        pareto_rows: List[Dict[str, object]] = []

        def record(label: str, logits: torch.Tensor, stats: Dict[str, float]) -> None:
            nll = F.cross_entropy(logits.float().view(-1, args.vocab_size), tgt.reshape(-1), reduction="none").view(1, -1)
            tb_seq = tb_table[tgt.cpu()] if tb_table is not None else None
            mb = compute_multi_bpb(
                nll, bytes_per_token=args.bytes_per_token, token_bytes=tb_seq,
                tail_window=min(1024, inp.shape[1]),
            )
            row = {"label": label, "retention": stats["retention_ratio"], "full_bpb": mb["full_bpb"], "tail_bpb": mb["tail_bpb"]}
            pareto_rows.append(row)
            print(f"  {label:24s} | retention={100.0 * row['retention']:5.1f}% | full_bpb={row['full_bpb']:.4f} | tail_bpb={row['tail_bpb']:.4f}")

        logits_full, st_full = evaluate_kv_compression(model, inp, method="full")
        record("full", logits_full, st_full)

        for method in ("sliding_window", "streaming_llm", "h2o"):
            for b in args.kv_budgets:
                logits_m, st_m = evaluate_kv_compression(model, inp, method=method, budget=b)
                record(f"{method}_B{b}", logits_m, st_m)

        if isinstance(model, QNMTransformerLM):
            for eps_k, eps_v in ((0.10, 0.30), (0.15, 0.50), (0.25, 1.00), (0.35, 2.00)):
                logits_q, st_q = evaluate_kv_compression(
                    model, inp, method="qnm_dual_zone", eps_loc=0.05, eps_k=eps_k, eps_v=eps_v
                )
                record(f"qnm_rkhs_k{eps_k}_v{eps_v}", logits_q, st_q)

        report["kv_pareto"] = pareto_rows

    if isinstance(model, QNMTransformerLM):
        probe = load_eval_sequences(args.data_bin, 1, min(1024, args.train_len), args.vocab_size).to(device)
        prof = extract_gamma_profile(model, probe[:, :-1])
        interv = run_subspace_intervention(model, probe[:, :-1], probe[:, 1:])
        report["mechanisms"] = {
            "gamma_mean": prof["gamma_mean"].tolist(),
            "half_life": prof["half_life"].tolist(),
            "subspace_intervention": interv,
        }

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
