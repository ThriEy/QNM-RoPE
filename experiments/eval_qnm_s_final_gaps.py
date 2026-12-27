"""Final 2-minute zero-retraining gap-fill for canonical QNM-RoPE (QNM-S):
  1. Layer-wise causal subspace intervention (L0..L7) on 1K LM and D=2048 Copy.
  2. Fair iso-budget (65/70/75/80%) SW / StreamingLLM / H2O / Cosine-Merge baselines
     on 8K LM (n=8), merged with the already-evaluated 4 QNM-S RKHS tiers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from experiments.eval_15m_suite import (
    eval_layerwise_subspace_intervention_15m,
    load_15m_checkpoint,
)
from experiments.train_lm import load_val_chunks
from qnm_rope import QNMTransformerLM, compute_multi_bpb, evaluate_kv_compression, load_token_bytes


@torch.no_grad()
def eval_8k_baselines_for_qnm_s(
    model: QNMTransformerLM,
    val_bin: str,
    tb_table: torch.Tensor,
    n_seqs: int = 8,
    seq_len: int = 8192,
    device: torch.device = torch.device("cuda"),
) -> List[Dict[str, object]]:
    """Run Full + Iso-Budget (65/70/75/80%) SW/Streaming/H2O/Cosine-Merge on 8K LM (n=8)."""
    seqs = load_val_chunks(val_bin, n_seqs=n_seqs, seq_len=seq_len, vocab_size=32768)
    L_eff = seq_len - 1
    configs: List[Tuple[str, str, Dict[str, object]]] = [("full", "full", {})]
    for pct in (65, 70, 75, 80):
        b = int(round(L_eff * pct / 100.0))
        for m in ("sliding_window", "streaming_llm", "h2o", "cosine_merge"):
            configs.append((f"{m}_{pct}pct", m, {"budget": b}))

    rows: List[Dict[str, object]] = []
    full_tails: Optional[List[float]] = None

    for label, method, kw in configs:
        nll_list, tb_list, rets, slots_list, tails = [], [], [], [], []
        for s_idx in range(n_seqs):
            seq = seqs[s_idx : s_idx + 1].to(device)
            inp, tgt = seq[:, :-1], seq[:, 1:]
            tb_seq = tb_table[tgt.cpu()]
            logits, stats = evaluate_kv_compression(model, inp, method=method, **kw)
            nll = F.cross_entropy(logits.float().view(-1, 32768), tgt.reshape(-1), reduction="none").view(1, -1).cpu()
            mb1 = compute_multi_bpb(nll, token_bytes=tb_seq, tail_window=1024)
            nll_list.append(nll)
            tb_list.append(tb_seq)
            rets.append(float(stats["retention_ratio"]))
            slots_list.append(float(stats["avg_total_slots"]))
            tails.append(float(mb1["tail_bpb"]))

        mb_all = compute_multi_bpb(torch.cat(nll_list, dim=0), token_bytes=torch.cat(tb_list, dim=0), tail_window=1024)
        if label == "full":
            full_tails = list(tails)
        assert full_tails is not None
        deltas = [t - f for t, f in zip(tails, full_tails)]
        dm = float(sum(deltas) / len(deltas))
        ds = float((sum((d - dm) ** 2 for d in deltas) / len(deltas)) ** 0.5)
        rm = float(sum(rets) / len(rets))
        rs = float((sum((r - rm) ** 2 for r in rets) / len(rets)) ** 0.5)
        row = {
            "label": label,
            "n_seqs": n_seqs,
            "retention": rm,
            "retention_std": rs,
            "avg_slots": float(sum(slots_list) / len(slots_list)),
            "full_bpb": float(mb_all["full_bpb"]),
            "tail_bpb": float(mb_all["tail_bpb"]),
            "delta_tail_bpb_mean": dm,
            "delta_tail_bpb_std": ds,
        }
        rows.append(row)
        print(
            f"  [QNM-S Iso8K x{n_seqs}] {label:22s} | ret={100*rm:5.1f}±{100*rs:3.1f}% | full={row['full_bpb']:.4f} "
            f"| tail={row['tail_bpb']:.4f} | d_tail={dm:+.5f}±{ds:.5f}",
            flush=True,
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Final 2-minute zero-retraining gap-fill for canonical QNM-RoPE (QNM-S).")
    p.add_argument("--qnm-s-ckpt", type=str, default="runs/stage3_ablations_s42/gamma_static_learnable/ckpt_final.pt")
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--token-bytes", type=str, required=True)
    p.add_argument("--static-8k-json", type=str, default="runs/stage3_ablations_s42/static_cache_8k_validation.json")
    p.add_argument("--out-json", type=str, default="runs/stage3_ablations_s42/qnm_s_final_gaps.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_mm = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    tb_table = load_token_bytes(args.token_bytes)

    qnm_s = load_15m_checkpoint("qnm_rope", args.qnm_s_ckpt, 32768, 32768, device)
    assert isinstance(qnm_s, QNMTransformerLM)

    report: Dict[str, object] = {"qnm_s_ckpt": args.qnm_s_ckpt}

    print("=== 1. Layer-Wise Causal Subspace Intervention (L0..L7) on Canonical QNM-RoPE (QNM-S) ===", flush=True)
    report["layerwise_intervention_qnm_s"] = eval_layerwise_subspace_intervention_15m(qnm_s, val_mm, tb_table, device)

    print("\n=== 2. Fair Iso-Budget 8K LM Baselines on Canonical QNM-RoPE (QNM-S, n=8) ===", flush=True)
    rows_8k = eval_8k_baselines_for_qnm_s(qnm_s, args.val_bin, tb_table, n_seqs=8, seq_len=8192, device=device)

    # Append already-computed 4 QNM-S RKHS tiers from static_cache_8k_validation.json (same 8x8K stream)
    s8_path = Path(args.static_8k_json)
    if s8_path.exists():
        s8 = json.loads(s8_path.read_text(encoding="utf-8"))
        for r in s8.get("cache_8k_x8", []):
            if r.get("label") != "full":
                rows_8k.append(r)
    report["qnm_s_8k_isobudget"] = rows_8k

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved QNM-S final gap-fill report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
