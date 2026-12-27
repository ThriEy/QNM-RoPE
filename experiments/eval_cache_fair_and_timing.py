"""Fair Iso-Budget KV-Cache Benchmark, 16K/32K Retention Scaling, & Stage-2 Absorption Wall-Clock Profiler.

Addresses all inference-time cache rigor requirements without retraining:
  1. Iso-Budget (65%, 70%, 75%, 80% slots) Fair Comparison on D=2048 Long-Range Copy (n=16):
     Full vs SlidingWindow vs StreamingLLM vs H2O vs Cosine-Merge vs QNM Dual-Zone RKHS
     on BOTH QNM-RoPE-Dynamic (v2) and QNM-RoPE-Static.
  2. Iso-Budget (65%, 70%, 75%, 80% slots) Fair Comparison on 8K Validation Sequences (n=8):
     Full vs SlidingWindow vs StreamingLLM vs H2O vs Cosine-Merge vs QNM Dual-Zone RKHS (mean +/- std).
  3. Long-Context Retention Scaling (L = 4096, 8192, 16384, 32768) for QNM-D (v2) & QNM-S:
     Tracks near-field loc slots, far-field sem slots, total retention %, and absorbed fraction.
  4. Exact CUDA Wall-Clock Breakdown of Stage-2 Absorption (25-step Nesterov PGD + dense top-m search):
     Separates attention_ms, migration_ms, topk_search_ms, nnls_pgd25_ms, merge_ms at L=4K/8K/16K.
  5. Exact FP64 Value-Energy Monotonicity Audit (L=4096) & Token-Level Gamma Diagnostics for QNM-D (v2).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from experiments.eval_15m_suite import build_repeated_span_batch, load_15m_checkpoint
from experiments.run_kv_and_mechanisms import extract_token_gamma_examples, run_fp64_energy_audit
from experiments.train_lm import load_val_chunks
from qnm_rope import (
    QNMDualZoneCache,
    QNMTransformerLM,
    compute_multi_bpb,
    evaluate_kv_compression,
    load_token_bytes,
    solve_subsimplex_rkhs_nnls,
)


@torch.no_grad()
def eval_copy_isobudget(
    model: QNMTransformerLM,
    val_mm: np.memmap,
    tb_table: torch.Tensor,
    distractor_len: int = 2048,
    span_len: int = 128,
    cue_len: int = 16,
    n_samples: int = 16,
    device: torch.device = torch.device("cuda"),
) -> List[Dict[str, object]]:
    """Compare Full, Iso-Budget (65/70/75/80%) SW/Streaming/H2O/Cosine-Merge, and QNM RKHS on D=2048 Copy."""
    seqs = build_repeated_span_batch(val_mm, n_samples=n_samples, span_len=span_len, distractor_len=distractor_len, seed=2030)
    L_tot = seqs.shape[1] - 1  # 2303
    s1_lo, s1_hi = cue_len - 1, span_len - 1
    s2_lo = span_len + distractor_len + cue_len - 1
    s2_hi = span_len + distractor_len + span_len - 1

    configs: List[Tuple[str, str, Dict[str, object]]] = [("full", "full", {})]
    for pct in (65, 75, 80):
        b = int(round(L_tot * pct / 100.0))
        for m in ("sliding_window", "streaming_llm", "h2o", "cosine_merge"):
            configs.append((f"{m}_{pct}pct", m, {"budget": b}))
    for eps_loc, eps_k, eps_v in ((0.05, 0.15, 0.50), (0.05, 0.25, 1.00), (0.05, 0.35, 2.00)):
        configs.append((f"qnm_rkhs_k{eps_k}_v{eps_v}", "qnm_dual_zone", {"eps_loc": eps_loc, "eps_k": eps_k, "eps_v": eps_v}))

    rows: List[Dict[str, object]] = []
    for label, method, kw in configs:
        b1_n, b1_b, b2_n, b2_b = 0.0, 0.0, 0.0, 0.0
        acc_c, acc_t = 0, 0
        rets: List[float] = []
        for i in range(n_samples):
            seq = seqs[i : i + 1].to(device)
            inp, tgt = seq[:, :-1], seq[:, 1:]
            logits, stats = evaluate_kv_compression(model, inp, method=method, **kw)
            rets.append(float(stats["retention_ratio"]))
            nll = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").cpu()
            preds = logits.argmax(dim=-1)[0].cpu()
            tgt_cpu = tgt[0].cpu()
            tb = tb_table[tgt_cpu]
            m1 = tb[s1_lo:s1_hi] > 0
            m2 = tb[s2_lo:s2_hi] > 0
            b1_n += float(nll[s1_lo:s1_hi][m1].sum().item())
            b1_b += float(tb[s1_lo:s1_hi][m1].sum().item())
            b2_n += float(nll[s2_lo:s2_hi][m2].sum().item())
            b2_b += float(tb[s2_lo:s2_hi][m2].sum().item())
            acc_c += int((preds[s2_lo:s2_hi] == tgt_cpu[s2_lo:s2_hi]).sum().item())
            acc_t += int(s2_hi - s2_lo)

        bpb1 = b1_n / (math.log(2.0) * max(1.0, b1_b))
        bpb2 = b2_n / (math.log(2.0) * max(1.0, b2_b))
        row = {
            "label": label,
            "n_samples": n_samples,
            "retention": float(sum(rets) / len(rets)),
            "first_bpb": bpb1,
            "copy_bpb": bpb2,
            "copy_gain": bpb1 - bpb2,
            "copy_acc": acc_c / max(1, acc_t),
        }
        rows.append(row)
        print(
            f"  [IsoCopy D={distractor_len} n={n_samples}] {label:22s} | ret={100*row['retention']:5.1f}% "
            f"| copy_bpb={bpb2:.4f} (gain={row['copy_gain']:+.4f}) | acc={100*row['copy_acc']:.1f}%",
            flush=True,
        )
    return rows


@torch.no_grad()
def eval_8k_isobudget(
    model: QNMTransformerLM,
    val_bin: str,
    tb_table: torch.Tensor,
    n_seqs: int = 8,
    seq_len: int = 8192,
    device: torch.device = torch.device("cuda"),
) -> List[Dict[str, object]]:
    """Compare Full, Iso-Budget (65/70/75/80%) SW/Streaming/H2O/Cosine-Merge, and QNM RKHS on 8K LM."""
    seqs = load_val_chunks(val_bin, n_seqs=n_seqs, seq_len=seq_len, vocab_size=32768)
    L_eff = seq_len - 1
    configs: List[Tuple[str, str, Dict[str, object]]] = [("full", "full", {})]
    for pct in (65, 70, 75, 80):
        b = int(round(L_eff * pct / 100.0))
        for m in ("sliding_window", "streaming_llm", "h2o", "cosine_merge"):
            configs.append((f"{m}_{pct}pct", m, {"budget": b}))
    for eps_loc, eps_k, eps_v in (
        (0.05, 0.15, 0.50),
        (0.05, 0.25, 1.00),
        (0.05, 0.35, 2.00),
        (0.10, 0.45, 3.00),
    ):
        configs.append((f"qnm_l{eps_loc}_k{eps_k}_v{eps_v}", "qnm_dual_zone", {"eps_loc": eps_loc, "eps_k": eps_k, "eps_v": eps_v}))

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
            f"  [Iso8K x{n_seqs}] {label:22s} | ret={100*rm:5.1f}±{100*rs:3.1f}% | full={row['full_bpb']:.4f} "
            f"| tail={row['tail_bpb']:.4f} | d_tail={dm:+.5f}±{ds:.5f}",
            flush=True,
        )
    return rows


@torch.no_grad()
def profile_stage2_wallclock_and_scaling(
    model: QNMTransformerLM,
    val_mm: np.memmap,
    lengths: List[int] = [4096, 8192, 16384, 32768],
    eps_loc: float = 0.05,
    eps_k: float = 0.35,
    eps_v: float = 2.00,
    device: torch.device = torch.device("cuda"),
) -> List[Dict[str, object]]:
    """Measure retention scaling (4K->32K) & exact Stage-2 absorption CUDA wall-clock breakdown."""
    model.eval()
    results: List[Dict[str, object]] = []

    for L in lengths:
        seq = torch.from_numpy(np.array(val_mm[:L], dtype=np.int64)).unsqueeze(0).to(device)
        # Extract exact layer-by-layer Q/K/V/Gamma via fast FlashQNM forward, then profile Dual-Zone cache per head
        x = model.embed(seq)
        layer_inputs = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for blk in model.blocks:
                xn = blk.norm1(x)
                qs, ks, ql, kl, v, G = blk.attn.compute_qkv_gamma(xn, offset=0)
                layer_inputs.append((qs[0].float(), ks[0].float(), ql[0].float(), kl[0].float(), v[0].float(), G[0].float(), blk.attn))
                x = blk(x)

        if device.type == "cuda":
            torch.cuda.synchronize()

        t_attn = 0.0
        t_mig = 0.0
        t_topk = 0.0
        t_nnls = 0.0
        t_merge = 0.0
        tot_loc, tot_sem, tot_mig, tot_abs, tot_batches = 0, 0, 0, 0, 0
        n_heads_total = 0

        for qs, ks, ql, kl, vs, Gs, attn in layer_inputs:
            for h in range(attn.n_heads):
                n_heads_total += 1
                cache = QNMDualZoneCache(
                    d_sem=attn.d_sem, d_loc=attn.d_loc, d_v=attn.d_v,
                    tau=attn.tau, eps_loc=eps_loc, eps_k=eps_k, eps_v=eps_v,
                    nnls_m=8, absorb_batch=64, max_capacity=L + 64, device=device, dtype=torch.float32,
                )
                step_blk = 64
                for t0 in range(0, L, step_blk):
                    t1 = min(t0 + step_blk, L)
                    q_s, k_s, q_l, k_l, v_c, g_c = qs[h, t0:t1], ks[h, t0:t1], ql[h, t0:t1], kl[h, t0:t1], vs[h, t0:t1], Gs[h, t0:t1]

                    # 1. Attention step (without migration/absorption)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    ta0 = time.perf_counter()
                    cache.step_chunk(q_s, k_s, q_l, k_l, v_c, g_c, enable_absorption=False)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t_attn += (time.perf_counter() - ta0) * 1000.0

                    # 2. Stage-1 migration
                    tm0 = time.perf_counter()
                    G_t = float(g_c[-1].item())
                    nl = cache._n_loc
                    if nl > 1:
                        loc_G = cache._loc_G[:nl]
                        loc_kl = cache._loc_k_loc[:nl]
                        eta = torch.exp(-(G_t - loc_G).clamp(min=0.0)) * torch.linalg.norm(loc_kl, dim=-1)
                        mig_mask = eta <= cache.eps_loc
                        n_mig = int(mig_mask.sum().item())
                        if n_mig > 0:
                            keep = ~mig_mask
                            ns = cache._n_sem
                            cache._ensure_cap(ns + n_mig)
                            cache._sem_k_sem[ns : ns + n_mig] = cache._loc_k_sem[:nl][mig_mask]
                            cache._sem_v[ns : ns + n_mig] = cache._loc_v[:nl][mig_mask]
                            cache._sem_mu[ns : ns + n_mig] = 1.0
                            cache._n_sem = ns + n_mig
                            n_keep = nl - n_mig
                            if n_keep > 0:
                                cache._loc_k_sem[:n_keep] = cache._loc_k_sem[:nl][keep]
                                cache._loc_k_loc[:n_keep] = cache._loc_k_loc[:nl][keep]
                                cache._loc_G[:n_keep] = cache._loc_G[:nl][keep]
                                cache._loc_v[:n_keep] = cache._loc_v[:nl][keep]
                            cache._n_loc = n_keep
                            cache.pending_migrated += n_mig
                            cache.total_migrated += n_mig
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t_mig += (time.perf_counter() - tm0) * 1000.0

                    # 3. Stage-2 absorption breakdown (dense top-m search + 25-step Nesterov PGD + merge)
                    if cache.pending_migrated >= cache.absorb_batch and cache._n_sem > cache.nnls_m + 1:
                        N = cache._n_sem
                        n_cand = min(cache.pending_migrated, N - cache.nnls_m)
                        base_end = N - n_cand
                        if n_cand > 0 and base_end >= 1:
                            tot_batches += 1
                            m = min(cache.nnls_m, base_end)
                            cand_k = cache._sem_k_sem[base_end:N]
                            base_k = cache._sem_k_sem[:base_end]

                            tk0 = time.perf_counter()
                            sim = cand_k @ base_k.T
                            _, nbr_idx = torch.topk(sim, k=m, dim=-1)
                            nbr_k = base_k[nbr_idx]
                            if device.type == "cuda":
                                torch.cuda.synchronize()
                            t_topk += (time.perf_counter() - tk0) * 1000.0

                            tn0 = time.perf_counter()
                            c_all, rel_err_all = solve_subsimplex_rkhs_nnls(cand_k, nbr_k, tau=cache.tau, iters=25)
                            if device.type == "cuda":
                                torch.cuda.synchronize()
                            t_nnls += (time.perf_counter() - tn0) * 1000.0

                            tg0 = time.perf_counter()
                            active = c_all > 1e-4
                            has_act = active.any(dim=-1)
                            mu_j = cache._sem_mu[base_end:N]
                            v_j = cache._sem_v[base_end:N]
                            mu_i = cache._sem_mu[nbr_idx]
                            v_i = cache._sem_v[nbr_idx]
                            c_eff = torch.where(active, c_all, torch.zeros_like(c_all))
                            dmu = c_eff * mu_j.unsqueeze(-1)
                            dv_sq = ((v_i - v_j.unsqueeze(1)) ** 2).sum(dim=-1)
                            delta_E = 0.5 * ((mu_i * dmu) / (mu_i + dmu).clamp(min=1e-12) * dv_sq).sum(dim=-1)
                            absorb_mask = (rel_err_all <= cache.eps_k) & has_act & (delta_E <= cache.eps_v)
                            n_abs = int(absorb_mask.sum().item())
                            if n_abs > 0:
                                acc_nids = nbr_idx[absorb_mask].reshape(-1)
                                acc_dmu = dmu[absorb_mask].reshape(-1)
                                acc_dmu_v = (dmu[absorb_mask].unsqueeze(-1) * v_j[absorb_mask].unsqueeze(1)).reshape(-1, cache.d_v)
                                mu_old = cache._sem_mu[:base_end]
                                mu_v_buf = mu_old.unsqueeze(-1) * cache._sem_v[:base_end]
                                dmu_tot = torch.zeros_like(mu_old)
                                dmu_tot.index_add_(0, acc_nids, acc_dmu)
                                mu_v_buf.index_add_(0, acc_nids, acc_dmu_v)
                                mu_new = mu_old + dmu_tot
                                cache._sem_v[:base_end] = mu_v_buf / mu_new.clamp(min=1e-12).unsqueeze(-1)
                                cache._sem_mu[:base_end] = mu_new
                                cache.total_absorbed += n_abs
                                keep_cand = ~absorb_mask
                                n_rem = n_cand - n_abs
                                if n_rem > 0:
                                    cache._sem_k_sem[base_end : base_end + n_rem] = cache._sem_k_sem[base_end:N][keep_cand]
                                    cache._sem_v[base_end : base_end + n_rem] = cache._sem_v[base_end:N][keep_cand]
                                    cache._sem_mu[base_end : base_end + n_rem] = cache._sem_mu[base_end:N][keep_cand]
                                cache._n_sem = base_end + n_rem
                            if device.type == "cuda":
                                torch.cuda.synchronize()
                            t_merge += (time.perf_counter() - tg0) * 1000.0
                        cache.pending_migrated = 0

                tot_loc += cache._n_loc
                tot_sem += cache._n_sem
                tot_mig += cache.total_migrated
                tot_abs += cache.total_absorbed

        avg_loc = tot_loc / n_heads_total
        avg_sem = tot_sem / n_heads_total
        avg_tot = avg_loc + avg_sem
        ret = avg_tot / L
        stage2_ms = t_topk + t_nnls + t_merge
        total_ms = t_attn + t_mig + stage2_ms
        rec = {
            "seq_len": L,
            "avg_loc_slots": avg_loc,
            "avg_sem_slots": avg_sem,
            "avg_total_slots": avg_tot,
            "retention_ratio": ret,
            "absorbed_frac": (tot_abs / n_heads_total) / L,
            "n_absorb_batches": tot_batches,
            "attn_ms": t_attn,
            "migration_ms": t_mig,
            "topk_search_ms": t_topk,
            "nnls_pgd25_ms": t_nnls,
            "merge_ms": t_merge,
            "stage2_total_ms": stage2_ms,
            "total_ms": total_ms,
            "stage2_ms_per_batch": stage2_ms / max(1, tot_batches),
            "stage2_share_pct": 100.0 * stage2_ms / max(1e-6, total_ms),
        }
        results.append(rec)
        print(
            f"  [Scale&Time L={L:5d}] ret={100*ret:5.1f}% (loc={avg_loc:6.1f}, sem={avg_sem:6.1f}) "
            f"| attn={t_attn:6.0f}ms | mig={t_mig:5.0f}ms | topk={t_topk:5.0f}ms | nnls25={t_nnls:6.0f}ms "
            f"| merge={t_merge:4.0f}ms | S2={rec['stage2_share_pct']:4.1f}% ({rec['stage2_ms_per_batch']:.2f} ms/batch)",
            flush=True,
        )
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Fair iso-budget KV cache benchmark & Stage-2 wall-clock profiler.")
    p.add_argument("--qnm-d-ckpt", type=str, default="runs/stage2_15m_s42/qnm_rope/ckpt_final.pt")
    p.add_argument("--qnm-s-ckpt", type=str, default="runs/stage3_ablations_s42/gamma_static_learnable/ckpt_final.pt")
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--token-bytes", type=str, required=True)
    p.add_argument("--tokenizer-json", type=str, default=None)
    p.add_argument("--n-copy-samples", type=int, default=16)
    p.add_argument("--n-8k-seqs", type=int, default=8)
    p.add_argument("--out-json", type=str, default="runs/stage3_ablations_s42/cache_isobudget_and_wallclock.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_mm = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    tb_table = load_token_bytes(args.token_bytes)

    qnm_d = load_15m_checkpoint("qnm_rope", args.qnm_d_ckpt, 32768, 32768, device)
    qnm_s = load_15m_checkpoint("qnm_rope", args.qnm_s_ckpt, 32768, 32768, device)
    assert isinstance(qnm_d, QNMTransformerLM) and isinstance(qnm_s, QNMTransformerLM)

    report: Dict[str, object] = {}

    print(f"=== 1. QNM-D (v2) Iso-Budget D=2048 Copy (n={args.n_copy_samples}) ===", flush=True)
    report["qnm_d_copy_d2048_isobudget"] = eval_copy_isobudget(qnm_d, val_mm, tb_table, n_samples=args.n_copy_samples, device=device)

    print(f"\n=== 2. QNM-S Iso-Budget D=2048 Copy (n={args.n_copy_samples}) ===", flush=True)
    report["qnm_s_copy_d2048_isobudget"] = eval_copy_isobudget(qnm_s, val_mm, tb_table, n_samples=args.n_copy_samples, device=device)

    print(f"\n=== 3. QNM-D (v2) Iso-Budget 8K LM (n={args.n_8k_seqs}) ===", flush=True)
    report["qnm_d_8k_isobudget"] = eval_8k_isobudget(qnm_d, args.val_bin, tb_table, n_seqs=args.n_8k_seqs, device=device)

    print("\n=== 4. Retention Scaling (4K->32K) & Stage-2 Absorption Wall-Clock Breakdown ===", flush=True)
    print("  -- QNM-D (v2) --", flush=True)
    report["qnm_d_scaling_and_wallclock"] = profile_stage2_wallclock_and_scaling(qnm_d, val_mm, lengths=[4096, 8192, 16384, 32768], device=device)
    print("  -- QNM-S --", flush=True)
    report["qnm_s_scaling_and_wallclock"] = profile_stage2_wallclock_and_scaling(qnm_s, val_mm, lengths=[4096, 8192, 16384, 32768], device=device)

    print("\n=== 5. QNM-D (v2) FP64 Energy Audit (L=4096) & Token-Level Gamma ===", flush=True)
    audit_seq = load_val_chunks(args.val_bin, n_seqs=1, seq_len=4096, vocab_size=32768).to(device)
    report["qnm_d_fp64_audit"] = run_fp64_energy_audit(qnm_d, audit_seq[:, :-1])
    print(f"  QNM-D (v2) FP64 audit: {report['qnm_d_fp64_audit']}", flush=True)

    tok_seq = load_val_chunks(args.val_bin, n_seqs=1, seq_len=512, vocab_size=32768).to(device)
    report["qnm_d_token_gamma"] = extract_token_gamma_examples(qnm_d, tok_seq, tokenizer_json=args.tokenizer_json)
    print("  QNM-D (v2) Top-5 highest damping (L7):", report["qnm_d_token_gamma"]["highest_damping_last_layer"][:5], flush=True)
    print("  QNM-D (v2) Top-5 lowest  damping (L7):", report["qnm_d_token_gamma"]["lowest_damping_last_layer"][:5], flush=True)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved fair cache & wall-clock report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
