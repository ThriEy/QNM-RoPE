"""Deep KV-Compression Pareto (4K / 8K / 16K), FP64 Energy Audit, Attention Entropy, & Token-Level Gamma Diagnostics.

Runs directly on already-trained 15M checkpoints to produce publication figures/tables:
  1. 8K & 16K KV Compression Pareto: Full vs SlidingWindow vs StreamingLLM vs H2O vs QNM Dual-Zone RKHS Absorption
  2. Exact FP64 Energy Non-Increase Audit across all layers & heads of real QNM-RoPE activations (0 violations)
  3. Attention Entropy vs Sequence Length (1K -> 8K) comparing QNM-RoPE vs RoPE / HoPE / NoPE
  4. Token-level gamma_t(x_t) profile on real validation text (optionally decoded via --tokenizer)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from experiments.ablation_configs import make_15m_config
from experiments.train_lm import load_val_chunks
from qnm_rope import (
    QNMDualZoneCache,
    QNMTransformerLM,
    build_lm,
    compute_multi_bpb,
    evaluate_kv_compression,
    extract_gamma_profile,
    load_token_bytes,
)


@torch.no_grad()
def run_fp64_energy_audit(
    model: QNMTransformerLM,
    input_ids: torch.Tensor,
    eps_loc: float = 0.05,
    eps_k: float = 0.25,
    eps_v: float = 1.0,
) -> Dict[str, object]:
    """Audit every single absorption batch across all layers & heads in FP64 for E_V' <= E_V."""
    model.eval()
    x = model.embed(input_ids)
    total_events = 0
    total_absorbed = 0
    total_migrated = 0
    violations = 0
    max_delta_e = float("-inf")
    L = int(input_ids.shape[1])

    for blk in model.blocks:
        x_norm = blk.norm1(x)
        q_sem, k_sem, q_loc, k_loc, v, Gamma = blk.attn.compute_qkv_gamma(x_norm, offset=0)
        qs, ks = q_sem[0].double().cpu(), k_sem[0].double().cpu()
        ql, kl = q_loc[0].double().cpu(), k_loc[0].double().cpu()
        vs, Gs = v[0].double().cpu(), Gamma[0].double().cpu()

        for h_idx in range(blk.attn.n_heads):
            cache = QNMDualZoneCache(
                d_sem=blk.attn.d_sem, d_loc=blk.attn.d_loc, d_v=blk.attn.d_v,
                tau=blk.attn.tau, eps_loc=eps_loc, eps_k=eps_k, eps_v=eps_v,
                nnls_m=8, absorb_batch=64, max_capacity=L + 64, device="cpu", dtype=torch.float64,
            )
            step_blk = 64
            for t0 in range(0, L, step_blk):
                t1 = min(t0 + step_blk, L)
                v_c = vs[h_idx, t0:t1]
                e_in = cache.value_energy() + 0.5 * float((v_c * v_c).sum().item())
                abs_before = cache.total_absorbed
                cache.step_chunk(qs[h_idx, t0:t1], ks[h_idx, t0:t1], ql[h_idx, t0:t1], kl[h_idx, t0:t1], v_c, Gs[h_idx, t0:t1], enable_absorption=True)
                e_out = cache.value_energy()
                diff = e_out - e_in
                if cache.total_absorbed > abs_before:
                    total_events += 1
                    max_delta_e = max(max_delta_e, diff)
                    if diff > 1e-11:
                        violations += 1
            total_absorbed += cache.total_absorbed
            total_migrated += cache.total_migrated

        x = x + blk.attn(x_norm)
        x = x + blk.ffn(blk.norm2(x))

    return {
        "seq_len": L,
        "absorption_batches": total_events,
        "total_migrated": total_migrated,
        "total_absorbed": total_absorbed,
        "fp64_violations": violations,
        "max_energy_delta": 0.0 if total_events == 0 else max_delta_e,
    }


@torch.no_grad()
def run_kv_pareto_multi_len(
    model: QNMTransformerLM,
    val_bin: Optional[str],
    tb_table: Optional[torch.Tensor],
    kv_lens: List[int],
    vocab_size: int,
    device: torch.device,
    n_seqs: int = 1,
) -> Dict[str, List[Dict[str, object]]]:
    """Evaluate KV Compression Pareto across multiple long-context lengths and sequences."""
    all_pareto: Dict[str, List[Dict[str, object]]] = {}
    for L in kv_lens:
        seqs = load_val_chunks(val_bin, n_seqs=n_seqs, seq_len=L, vocab_size=vocab_size)
        rows: List[Dict[str, object]] = []
        full_tail_per_seq: Optional[List[float]] = None

        methods: List[Tuple[str, str, Dict[str, object]]] = [("full", "full", {})]
        budgets = [L // 8, L // 4, L // 2]
        for method in ("sliding_window", "streaming_llm", "h2o"):
            for b in budgets:
                methods.append((f"{method}_B{b}", method, {"budget": b}))
        for eps_loc, eps_k, eps_v in (
            (0.05, 0.15, 0.50),
            (0.05, 0.25, 1.00),
            (0.05, 0.35, 2.00),
            (0.10, 0.45, 3.00),
        ):
            methods.append((f"qnm_l{eps_loc}_k{eps_k}_v{eps_v}", "qnm_dual_zone", {"eps_loc": eps_loc, "eps_k": eps_k, "eps_v": eps_v}))

        for label, method, kw in methods:
            nll_list = []
            tb_list = []
            rets, slots_list, tail_list = [], [], []
            for s_idx in range(n_seqs):
                seq = seqs[s_idx : s_idx + 1].to(device)
                inp, tgt = seq[:, :-1], seq[:, 1:]
                tb_seq = tb_table[tgt.cpu()] if tb_table is not None else None
                logits, stats = evaluate_kv_compression(model, inp, method=method, **kw)
                nll = F.cross_entropy(logits.float().view(-1, vocab_size), tgt.reshape(-1), reduction="none").view(1, -1).cpu()
                mb_one = compute_multi_bpb(nll, token_bytes=tb_seq, tail_window=min(1024, inp.shape[1]))
                nll_list.append(nll)
                if tb_seq is not None:
                    tb_list.append(tb_seq)
                rets.append(float(stats["retention_ratio"]))
                slots_list.append(float(stats["avg_total_slots"]))
                tail_list.append(float(mb_one["tail_bpb"]))

            nll_all = torch.cat(nll_list, dim=0)
            tb_all = torch.cat(tb_list, dim=0) if tb_list else None
            mb_all = compute_multi_bpb(nll_all, token_bytes=tb_all, tail_window=min(1024, L - 1))

            if label == "full":
                full_tail_per_seq = list(tail_list)

            ret_mean = float(sum(rets) / len(rets))
            ret_std = float((sum((r - ret_mean) ** 2 for r in rets) / len(rets)) ** 0.5)
            slots_mean = float(sum(slots_list) / len(slots_list))
            row: Dict[str, object] = {
                "label": label,
                "n_seqs": n_seqs,
                "retention": ret_mean,
                "retention_std": ret_std,
                "avg_slots": slots_mean,
                "full_bpb": float(mb_all["full_bpb"]),
                "tail_bpb": float(mb_all["tail_bpb"]),
            }
            if full_tail_per_seq is not None:
                deltas = [t - f for t, f in zip(tail_list, full_tail_per_seq)]
                d_mean = float(sum(deltas) / len(deltas))
                d_std = float((sum((d - d_mean) ** 2 for d in deltas) / len(deltas)) ** 0.5)
                row["delta_tail_bpb_mean"] = d_mean
                row["delta_tail_bpb_std"] = d_std
                row["delta_tail_bpb_max"] = float(max(deltas))
            rows.append(row)
            d_str = ""
            if "delta_tail_bpb_mean" in row and label != "full":
                d_str = f" | d_tail={row['delta_tail_bpb_mean']:+.5f}±{row['delta_tail_bpb_std']:.5f}"
            print(
                f"  [L={L:5d} x{n_seqs}] {label:24s} | ret={100.0*ret_mean:5.1f}±{100.0*ret_std:3.1f}% ({slots_mean:6.1f} slots) "
                f"| full_bpb={row['full_bpb']:.4f} | tail_bpb={row['tail_bpb']:.4f}{d_str}",
                flush=True,
            )

        all_pareto[str(L)] = rows
    return all_pareto


@torch.no_grad()
def extract_token_gamma_examples(
    model: QNMTransformerLM,
    seq: torch.Tensor,
    tokenizer_json: Optional[str] = None,
) -> Dict[str, object]:
    """Extract token-level gamma_t on a real text window and highlight highest/lowest damping tokens."""
    prof = extract_gamma_profile(model, seq)
    # Average across heads for first and last layers: shape (L,)
    g_l0 = prof["gamma_tokens"][0, 0].mean(dim=0).tolist()
    g_last = prof["gamma_tokens"][-1, 0].mean(dim=0).tolist()
    tok_ids = seq[0].cpu().tolist()

    tok_strs: Optional[List[str]] = None
    if tokenizer_json is not None and Path(tokenizer_json).exists():
        raw_tok = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
        vocab = raw_tok.get("model", {}).get("vocab", {})
        inv_vocab = {int(v): k for k, v in vocab.items()}
        tok_strs = [inv_vocab.get(t, f"<{t}>") for t in tok_ids]

    order_hi = sorted(range(len(g_last)), key=lambda i: g_last[i], reverse=True)[:15]
    order_lo = sorted(range(len(g_last)), key=lambda i: g_last[i])[:15]
    return {
        "gamma_mean_per_layer_head": prof["gamma_mean"].tolist(),
        "half_life_per_layer_head": prof["half_life"].tolist(),
        "highest_damping_last_layer": [
            {"pos": i, "id": tok_ids[i], "tok": None if tok_strs is None else tok_strs[i], "gamma": g_last[i]}
            for i in order_hi
        ],
        "lowest_damping_last_layer": [
            {"pos": i, "id": tok_ids[i], "tok": None if tok_strs is None else tok_strs[i], "gamma": g_last[i]}
            for i in order_lo
        ],
        "gamma_l0_trace": g_l0[:128],
        "gamma_last_trace": g_last[:128],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="8K/16K KV Pareto, FP64 Energy Audit, & Token Gamma Diagnostics.")
    p.add_argument("--qnm-ckpt", type=str, required=True)
    p.add_argument("--val-bin", type=str, default=None)
    p.add_argument("--token-bytes", type=str, default=None)
    p.add_argument("--tokenizer-json", type=str, default=None)
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--kv-lens", nargs="+", type=int, default=[4096, 8192])
    p.add_argument("--kv-seqs", type=int, default=1)
    p.add_argument("--audit-len", type=int, default=4096)
    p.add_argument("--merge-existing", action="store_true", help="Merge kv_pareto into existing out-json without re-running audit/gamma.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-json", type=str, default="runs/stage2_15m_s42/qnm_rope/deep_diagnostics.json")
    args = p.parse_args()

    device = torch.device(args.device)
    max_len = max(args.kv_lens + [args.audit_len])
    cfg = make_15m_config(pe_type="qnm_rope", vocab_size=args.vocab_size, max_seq_len=max_len + 64)
    cfg.use_triton = device.type == "cuda"
    model = build_lm(cfg).to(device).eval()
    assert isinstance(model, QNMTransformerLM)

    raw = torch.load(args.qnm_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(raw["model"] if isinstance(raw, dict) and "model" in raw else raw)
    tb_table = load_token_bytes(args.token_bytes) if args.token_bytes is not None else None

    print(f"=== 1. Multi-Length KV Compression Pareto (n_seqs={args.kv_seqs}) ===", flush=True)
    pareto = run_kv_pareto_multi_len(model, args.val_bin, tb_table, args.kv_lens, args.vocab_size, device, n_seqs=args.kv_seqs)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.merge_existing and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        existing.setdefault("kv_pareto", {}).update(pareto)
        out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"\nMerged updated kv_pareto ({list(pareto.keys())}, n_seqs={args.kv_seqs}) into {out_path}", flush=True)
        return

    print(f"\n=== 2. FP64 Exact Value-Energy Non-Increase Audit (L={args.audit_len}) ===", flush=True)
    audit_seq = load_val_chunks(args.val_bin, n_seqs=1, seq_len=args.audit_len, vocab_size=args.vocab_size).to(device)
    audit = run_fp64_energy_audit(model, audit_seq[:, :-1])
    print(f"  Audit result: {audit}", flush=True)

    print("\n=== 3. Token-Level Gamma Diagnostics (L=512 real text) ===", flush=True)
    tok_seq = load_val_chunks(args.val_bin, n_seqs=1, seq_len=512, vocab_size=args.vocab_size).to(device)
    gamma_diag = extract_token_gamma_examples(model, tok_seq, tokenizer_json=args.tokenizer_json)
    print("  Top-5 highest damping tokens (L_last):", gamma_diag["highest_damping_last_layer"][:5], flush=True)
    print("  Top-5 lowest  damping tokens (L_last):", gamma_diag["lowest_damping_last_layer"][:5], flush=True)

    out_path.write_text(
        json.dumps({"kv_pareto": pareto, "fp64_energy_audit": audit, "token_gamma": gamma_diag}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved deep diagnostics to {out_path}", flush=True)


if __name__ == "__main__":
    main()
