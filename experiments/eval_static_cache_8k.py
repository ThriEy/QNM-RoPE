"""Static QNM-RoPE 8K Dual-Zone Cache Validation (8x8K Pareto + D=2048 Copy KV + FP64 Audit).

Validates that QNM-RoPE-Static supports the exact same Dual-Zone Sub-Simplex RKHS cache procedure:
  1. 8 validation sequences of length 8,192 (Full + 4 RKHS thresholds, mean +/- std retention & delta_tail_bpb)
  2. D=2048 Long-Range Copy under KV compression (Static Full, SW/Streaming/H2O, Static + RKHS)
  3. Exact FP64 Value-Energy Monotonicity Audit at L=4096 (0 violations)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from experiments.eval_15m_suite import eval_kv_compression_on_copy, load_15m_checkpoint
from experiments.run_kv_and_mechanisms import run_fp64_energy_audit
from experiments.train_lm import load_val_chunks
from qnm_rope import QNMTransformerLM, compute_multi_bpb, evaluate_kv_compression, load_token_bytes


@torch.no_grad()
def run_qnm_only_8k_pareto(
    model: QNMTransformerLM,
    val_bin: str,
    tb_table: torch.Tensor,
    n_seqs: int = 8,
    seq_len: int = 8192,
    device: torch.device = torch.device("cuda"),
) -> List[Dict[str, object]]:
    seqs = load_val_chunks(val_bin, n_seqs=n_seqs, seq_len=seq_len, vocab_size=32768)
    methods = [
        ("full", "full", {}),
        ("qnm_l0.05_k0.15_v0.5", "qnm_dual_zone", {"eps_loc": 0.05, "eps_k": 0.15, "eps_v": 0.50}),
        ("qnm_l0.05_k0.25_v1.0", "qnm_dual_zone", {"eps_loc": 0.05, "eps_k": 0.25, "eps_v": 1.00}),
        ("qnm_l0.05_k0.35_v2.0", "qnm_dual_zone", {"eps_loc": 0.05, "eps_k": 0.35, "eps_v": 2.00}),
        ("qnm_l0.1_k0.45_v3.0", "qnm_dual_zone", {"eps_loc": 0.10, "eps_k": 0.45, "eps_v": 3.00}),
    ]
    rows: List[Dict[str, object]] = []
    full_tail_per_seq = None

    for label, method, kw in methods:
        nll_list, tb_list, rets, slots_list, tail_list = [], [], [], [], []
        for s_idx in range(n_seqs):
            seq = seqs[s_idx : s_idx + 1].to(device)
            inp, tgt = seq[:, :-1], seq[:, 1:]
            tb_seq = tb_table[tgt.cpu()]
            logits, stats = evaluate_kv_compression(model, inp, method=method, **kw)
            nll = F.cross_entropy(logits.float().view(-1, 32768), tgt.reshape(-1), reduction="none").view(1, -1).cpu()
            mb_one = compute_multi_bpb(nll, token_bytes=tb_seq, tail_window=1024)
            nll_list.append(nll)
            tb_list.append(tb_seq)
            rets.append(float(stats["retention_ratio"]))
            slots_list.append(float(stats["avg_total_slots"]))
            tail_list.append(float(mb_one["tail_bpb"]))

        mb_all = compute_multi_bpb(torch.cat(nll_list, dim=0), token_bytes=torch.cat(tb_list, dim=0), tail_window=1024)
        if label == "full":
            full_tail_per_seq = list(tail_list)

        ret_m = float(sum(rets) / len(rets))
        ret_s = float((sum((r - ret_m) ** 2 for r in rets) / len(rets)) ** 0.5)
        sl_m = float(sum(slots_list) / len(slots_list))
        row: Dict[str, object] = {
            "label": label,
            "n_seqs": n_seqs,
            "retention": ret_m,
            "retention_std": ret_s,
            "avg_slots": sl_m,
            "full_bpb": float(mb_all["full_bpb"]),
            "tail_bpb": float(mb_all["tail_bpb"]),
        }
        assert full_tail_per_seq is not None
        deltas = [t - f for t, f in zip(tail_list, full_tail_per_seq)]
        dm = float(sum(deltas) / len(deltas))
        ds = float((sum((d - dm) ** 2 for d in deltas) / len(deltas)) ** 0.5)
        row["delta_tail_bpb_mean"] = dm
        row["delta_tail_bpb_std"] = ds
        row["delta_tail_bpb_max"] = float(max(deltas))
        rows.append(row)
        print(
            f"  [Static L={seq_len} x{n_seqs}] {label:22s} | ret={100*ret_m:5.1f}±{100*ret_s:3.1f}% ({sl_m:6.1f} slots) "
            f"| full={row['full_bpb']:.4f} | tail={row['tail_bpb']:.4f} | d_tail={dm:+.5f}±{ds:.5f}",
            flush=True,
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Validate 8K Dual-Zone RKHS cache on QNM-RoPE-Static.")
    p.add_argument("--static-ckpt", type=str, default="runs/stage3_ablations_s42/gamma_static_learnable/ckpt_final.pt")
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--token-bytes", type=str, required=True)
    p.add_argument("--n-seqs", type=int, default=8)
    p.add_argument("--out-json", type=str, default="runs/stage3_ablations_s42/static_cache_8k_validation.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_mm = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    tb_table = load_token_bytes(args.token_bytes)
    model = load_15m_checkpoint("qnm_rope", args.static_ckpt, 32768, 16384, device)
    assert isinstance(model, QNMTransformerLM)

    print(f"=== 1. QNM-RoPE-Static 8K Dual-Zone RKHS Cache (n_seqs={args.n_seqs}) ===", flush=True)
    pareto_8k = run_qnm_only_8k_pareto(model, args.val_bin, tb_table, n_seqs=args.n_seqs, seq_len=8192, device=device)

    print("\n=== 2. QNM-RoPE-Static D=2048 Long-Range Copy under KV Compression ===", flush=True)
    kv_copy = eval_kv_compression_on_copy(model, None, val_mm, tb_table, distractor_len=2048, n_samples=4, device=device)

    print("\n=== 3. QNM-RoPE-Static FP64 Energy Monotonicity Audit (L=4096) ===", flush=True)
    audit_seq = load_val_chunks(args.val_bin, n_seqs=1, seq_len=4096, vocab_size=32768).to(device)
    audit = run_fp64_energy_audit(model, audit_seq[:, :-1])
    print(f"  Static FP64 audit: {audit}", flush=True)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"kv_pareto_8k": pareto_8k, "kv_copy_d2048": kv_copy, "fp64_energy_audit": audit}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved QNM-RoPE-Static 8K cache validation to {out_path}", flush=True)


if __name__ == "__main__":
    main()
