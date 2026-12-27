"""Zero-Retraining Deep Evaluation Suite over Trained 15M Checkpoints (Official Literature Protocols).

Runs 5 established diagnostics directly on existing 15M checkpoints (zero retraining):
  1. Effective Context Length / Long-Range Repeated-Span Copy (Press et al. ICLR 22 / Sun et al. ACL 23 / Olsson et al. 22)
     across all trained 15M checkpoints at distractor distances D in {256, 512, 1024, 2048, 4096, 6144}.
  2. KV-Cache Compression under Long-Range Repeated-Span Copy (H2O NeurIPS 23 / StreamingLLM ICLR 24 protocol):
     Full vs SlidingWindow vs StreamingLLM vs H2O vs QNM Dual-Zone RKHS Absorption at D=2048/3072.
  3. Training-Free Log-Attention Scaling (YaRN / SWAN-GPT / SSMax protocol) on QNM-RoPE at 1K -> 32K.
  4. Attention Entropy H(p_t) & Far-Field Attention Mass (>1024 tok) across all trained 15M checkpoints (RNoPE-SWA / FoPE protocol).
  5. Layer-Wise Causal Subspace Intervention (L0..L7 zero_loc vs zero_sem) on BOTH local 1K LM and D=2048 Copy.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from experiments.ablation_configs import make_15m_config
from experiments.train_lm import load_val_chunks
from qnm_rope import (
    QNMTransformerConfig,
    QNMTransformerLM,
    build_lm,
    compute_multi_bpb,
    evaluate_kv_compression,
    evaluate_lm_multi_bpb,
    load_token_bytes,
)
from qnm_rope.baselines import FIREAttention, NoPEAttention, SlidingWindowRoPEAttention


def load_15m_checkpoint(pe_type: str, ckpt_path: str, vocab_size: int, max_seq_len: int, device: torch.device) -> torch.nn.Module:
    raw = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(raw, dict) and "model_cfg" in raw and pe_type != "yarn":
        cfg_dict = dict(raw["model_cfg"])
        cfg_dict["max_seq_len"] = max(int(cfg_dict.get("max_seq_len", max_seq_len)), max_seq_len + 64)
        cfg_dict["use_triton"] = device.type == "cuda"
        if isinstance(cfg_dict.get("gamma_min_scale"), list):
            cfg_dict["gamma_min_scale"] = tuple(cfg_dict["gamma_min_scale"])
        # Backward compatibility: legacy checkpoints saved before gamma_scale_mode used 1/d_model
        if "gamma_scale_mode" not in cfg_dict:
            cfg_dict["gamma_scale_mode"] = "inv_d" if cfg_dict.get("gamma_width_scale", True) else "none"
        cfg = QNMTransformerConfig(**cfg_dict)
    else:
        cfg = make_15m_config(pe_type=pe_type, vocab_size=vocab_size, max_seq_len=max_seq_len + 64, train_seq_len=1024)
        cfg.use_triton = device.type == "cuda"
    model = build_lm(cfg).to(device).eval()
    sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    model.load_state_dict(sd, strict=(pe_type != "yarn"))
    return model


def build_repeated_span_batch(
    val_mm: np.memmap,
    n_samples: int,
    span_len: int,
    distractor_len: int,
    seed: int = 2026,
) -> torch.Tensor:
    """Construct real-text repeated-span sequences: [Span S (span_len)] + [Real Distractors D] + [Span S (span_len)]."""
    rng = np.random.default_rng(seed)
    L_tot = 2 * span_len + distractor_len
    out = np.empty((n_samples, L_tot), dtype=np.int64)
    max_start = val_mm.size - max(span_len, distractor_len) - 1024
    for i in range(n_samples):
        s_off = int(rng.integers(0, max_start))
        d_off = int(rng.integers(0, max_start))
        while abs(d_off - s_off) < span_len + distractor_len:
            d_off = int(rng.integers(0, max_start))
        span = val_mm[s_off : s_off + span_len]
        dist = val_mm[d_off : d_off + distractor_len]
        out[i, :span_len] = span
        out[i, span_len : span_len + distractor_len] = dist
        out[i, span_len + distractor_len :] = span
    return torch.from_numpy(out)


@torch.no_grad()
def eval_repeated_span_copy(
    model: torch.nn.Module,
    val_mm: np.memmap,
    tb_table: torch.Tensor,
    distances: List[int],
    span_len: int = 128,
    cue_len: int = 16,
    n_samples: int = 16,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Dict[str, float]]:
    """Measure First-Span BPB, Second-Span Copy BPB, Copy Gain (Delta BPB), and Copy Exact Token Acc."""
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    res: Dict[str, Dict[str, float]] = {}

    for D in distances:
        seqs = build_repeated_span_batch(val_mm, n_samples=n_samples, span_len=span_len, distractor_len=D)
        bpb1_nats, bpb1_bytes = 0.0, 0.0
        bpb2_nats, bpb2_bytes = 0.0, 0.0
        acc2_corr, acc2_tot = 0, 0

        for i in range(n_samples):
            seq = seqs[i : i + 1].to(device)
            inp, tgt = seq[:, :-1], seq[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(inp)
            nll = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").cpu()
            preds = logits.argmax(dim=-1)[0].cpu()
            tgt_cpu = tgt[0].cpu()
            tb = tb_table[tgt_cpu]

            # First occurrence slice: positions [cue_len - 1, span_len - 1) predict tokens [cue_len, span_len)
            s1_lo, s1_hi = cue_len - 1, span_len - 1
            m1 = tb[s1_lo:s1_hi] > 0
            bpb1_nats += float(nll[s1_lo:s1_hi][m1].sum().item())
            bpb1_bytes += float(tb[s1_lo:s1_hi][m1].sum().item())

            # Second occurrence slice: starts at span_len + D; predict tokens [cue_len, span_len) of second span
            s2_base = span_len + D
            s2_lo, s2_hi = s2_base + cue_len - 1, s2_base + span_len - 1
            m2 = tb[s2_lo:s2_hi] > 0
            bpb2_nats += float(nll[s2_lo:s2_hi][m2].sum().item())
            bpb2_bytes += float(tb[s2_lo:s2_hi][m2].sum().item())
            acc2_corr += int((preds[s2_lo:s2_hi] == tgt_cpu[s2_lo:s2_hi]).sum().item())
            acc2_tot += int(s2_hi - s2_lo)

        bpb1 = bpb1_nats / (math.log(2.0) * max(1.0, bpb1_bytes))
        bpb2 = bpb2_nats / (math.log(2.0) * max(1.0, bpb2_bytes))
        res[str(D)] = {
            "first_bpb": bpb1,
            "copy_bpb": bpb2,
            "copy_gain": bpb1 - bpb2,
            "copy_acc": acc2_corr / max(1, acc2_tot),
        }
    return res


@torch.no_grad()
def eval_kv_compression_on_copy(
    qnm_model: QNMTransformerLM,
    rope_model: Optional[torch.nn.Module],
    val_mm: np.memmap,
    tb_table: torch.Tensor,
    distractor_len: int = 2048,
    span_len: int = 128,
    cue_len: int = 16,
    n_samples: int = 4,
    device: torch.device = torch.device("cuda"),
) -> List[Dict[str, object]]:
    """Compare Full, SlidingWindow, StreamingLLM, H2O, and QNM Dual-Zone RKHS on Long-Range Repeated-Span Copy!"""
    seqs = build_repeated_span_batch(val_mm, n_samples=n_samples, span_len=span_len, distractor_len=distractor_len, seed=777)
    L_tot = seqs.shape[1] - 1
    s2_lo = span_len + distractor_len + cue_len - 1
    s2_hi = span_len + distractor_len + span_len - 1
    s1_lo, s1_hi = cue_len - 1, span_len - 1

    configs = [
        ("qnm_full", qnm_model, "full", {}),
        ("qnm_sw_B512", qnm_model, "sliding_window", {"budget": 512}),
        ("qnm_stream_B512", qnm_model, "streaming_llm", {"budget": 512, "n_sink": 8}),
        ("qnm_h2o_B512", qnm_model, "h2o", {"budget": 512}),
        ("qnm_h2o_B1024", qnm_model, "h2o", {"budget": 1024}),
        ("qnm_rkhs_k0.15_v0.5", qnm_model, "qnm_dual_zone", {"eps_loc": 0.05, "eps_k": 0.15, "eps_v": 0.50}),
        ("qnm_rkhs_k0.25_v1.0", qnm_model, "qnm_dual_zone", {"eps_loc": 0.05, "eps_k": 0.25, "eps_v": 1.00}),
        ("qnm_rkhs_k0.35_v2.0", qnm_model, "qnm_dual_zone", {"eps_loc": 0.05, "eps_k": 0.35, "eps_v": 2.00}),
    ]
    if rope_model is not None:
        configs.extend([
            ("rope_full", rope_model, "full", {}),
            ("rope_stream_B512", rope_model, "streaming_llm", {"budget": 512, "n_sink": 8}),
            ("rope_h2o_B1024", rope_model, "h2o", {"budget": 1024}),
        ])

    rows: List[Dict[str, object]] = []
    for label, m, method, kw in configs:
        ret_sum, nats1, bytes1, nats2, bytes2, corr2, tot2 = 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0
        for i in range(n_samples):
            seq = seqs[i : i + 1].to(device)
            inp, tgt = seq[:, :-1], seq[:, 1:]
            logits, st = evaluate_kv_compression(m, inp, method=method, **kw)
            ret_sum += float(st["retention_ratio"])
            nll = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").cpu()
            preds = logits.argmax(dim=-1)[0].cpu()
            tgt_c = tgt[0].cpu()
            tb = tb_table[tgt_c]
            m1 = tb[s1_lo:s1_hi] > 0
            m2 = tb[s2_lo:s2_hi] > 0
            nats1 += float(nll[s1_lo:s1_hi][m1].sum().item())
            bytes1 += float(tb[s1_lo:s1_hi][m1].sum().item())
            nats2 += float(nll[s2_lo:s2_hi][m2].sum().item())
            bytes2 += float(tb[s2_lo:s2_hi][m2].sum().item())
            corr2 += int((preds[s2_lo:s2_hi] == tgt_c[s2_lo:s2_hi]).sum().item())
            tot2 += int(s2_hi - s2_lo)
        b1 = nats1 / (math.log(2.0) * max(1.0, bytes1))
        b2 = nats2 / (math.log(2.0) * max(1.0, bytes2))
        row = {
            "label": label,
            "distractor_len": distractor_len,
            "retention": ret_sum / n_samples,
            "first_bpb": b1,
            "copy_bpb": b2,
            "copy_gain": b1 - b2,
            "copy_acc": corr2 / max(1, tot2),
        }
        rows.append(row)
        print(
            f"  [KV-Copy D={distractor_len}] {label:22s} | ret={100*row['retention']:5.1f}% "
            f"| copy_bpb={row['copy_bpb']:.4f} (gain={row['copy_gain']:+.4f}) | copy_acc={row['copy_acc']:.3f}",
            flush=True,
        )
    return rows


@torch.no_grad()
def eval_qnm_log_scaling_zero_shot(
    qnm_model: QNMTransformerLM,
    val_bin: str,
    tb_table: torch.Tensor,
    alphas: List[float],
    eval_lens: List[int],
    n_seqs: int = 8,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Dict[str, float]]:
    """Test training-free SSMax/SWAN-style log-attention scaling on QNM-RoPE's V_sem queries at 1K->32K."""
    qnm_model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    orig_forwards = [blk.attn.compute_qkv_gamma for blk in qnm_model.blocks]
    out: Dict[str, Dict[str, float]] = {}

    for alpha in alphas:
        # Temporarily wrap compute_qkv_gamma to scale q_sem by (1 + alpha * max(0, ln((pos+1)/1024)))
        def make_wrapped(orig_fn, a_val):
            def wrapped(x_norm, offset=0, gamma_prefix=None, ablate_override=None):
                qs, ks, ql, kl, v, G = orig_fn(x_norm, offset=offset, gamma_prefix=gamma_prefix, ablate_override=ablate_override)
                if a_val != 0.0:
                    L = qs.shape[2]
                    pos = torch.arange(offset + 1, offset + L + 1, device=qs.device, dtype=torch.float32)
                    s = (1.0 + a_val * torch.log((pos / 1024.0).clamp(min=1.0))).view(1, 1, L, 1).to(qs.dtype)
                    qs = qs * s
                return qs, ks, ql, kl, v, G
            return wrapped

        for blk, ofn in zip(qnm_model.blocks, orig_forwards):
            blk.attn.compute_qkv_gamma = make_wrapped(ofn, alpha)

        row: Dict[str, float] = {}
        parts = []
        for el in eval_lens:
            seqs = load_val_chunks(val_bin, n_seqs=n_seqs, seq_len=el, vocab_size=qnm_model.cfg.vocab_size)
            mb = evaluate_lm_multi_bpb(
                qnm_model, seqs, token_bytes_table=tb_table, tail_window=1024, prefix_window=1024, use_bf16=use_bf16
            )
            row[f"L{el}_tail"] = float(mb["tail_bpb"])
            row[f"L{el}_full"] = float(mb["full_bpb"])
            parts.append(f"L={el}:{mb['tail_bpb']:.4f}")
        out[f"alpha_{alpha:.2f}"] = row
        print(f"  [QNM+LogScale alpha={alpha:.2f}] tail_1k: " + " | ".join(parts), flush=True)

    # Restore clean original methods
    for blk, ofn in zip(qnm_model.blocks, orig_forwards):
        blk.attn.compute_qkv_gamma = ofn
    return out


@torch.no_grad()
def eval_attention_entropy_and_far_mass(
    models: Dict[str, torch.nn.Module],
    seq: torch.Tensor,
    train_len: int = 1024,
) -> Dict[str, Dict[str, float]]:
    """Compute layer-averaged attention entropy H(p_t) and far-field mass (dist > train_len) at L=4096."""
    results: Dict[str, Dict[str, float]] = {}
    L = int(seq.shape[1])
    device = seq.device
    probe_positions = torch.arange(train_len, L, 16, device=device)  # sample every 16th query in [1024, L)
    q_idx = probe_positions.unsqueeze(1)
    k_idx = torch.arange(L, device=device).unsqueeze(0)
    causal_mask = k_idx > q_idx
    far_mask = (q_idx - k_idx) > train_len

    for name, m in models.items():
        m.eval()
        x = m.embed(seq)
        ent_all, far_all = [], []
        for blk in m.blocks:
            xn = blk.norm1(x)
            attn = blk.attn
            H = attn.n_heads
            d_k = attn.d_k
            scale = 1.0 / math.sqrt(d_k)

            # Reconstruct exact logits on probe_positions (Q_probe x L) in FP32
            if isinstance(m, QNMTransformerLM):
                qs, ks, ql, kl, _, G = attn.compute_qkv_gamma(xn, offset=0)
                logits = torch.zeros((H, probe_positions.shape[0], L), device=device, dtype=torch.float32)
                if attn.d_sem > 0:
                    logits = logits + torch.matmul(qs[0, :, probe_positions].float(), ks[0].float().transpose(-1, -2))
                if attn.d_loc > 0:
                    s_loc = torch.matmul(ql[0, :, probe_positions].float(), kl[0].float().transpose(-1, -2))
                    dG = (G[0, :, probe_positions].unsqueeze(-1) - G[0].unsqueeze(-2)).clamp(min=0.0)
                    logits = logits + torch.exp(-dG) * s_loc
                logits = logits * scale
            elif name == "rope":
                q, k, _ = attn.compute_qkv(xn, offset=0)
                logits = torch.matmul(q[0, :, probe_positions].float(), k[0].float().transpose(-1, -2)) * scale
            elif name == "yarn_zs":
                q = attn.q_norm(attn.q_proj(xn).view(1, L, H, d_k).transpose(1, 2))
                k = attn.k_norm(attn.k_proj(xn).view(1, L, H, d_k).transpose(1, 2))
                q, _ = attn.yarn(q, offset=0, total_len=L)
                k, _ = attn.yarn(k, offset=0, total_len=L)
                logits = torch.matmul(q[0, :, probe_positions].float(), k[0].float().transpose(-1, -2)) * scale
            elif name == "hope":
                q = attn._apply_hope(attn.q_norm(attn.q_proj(xn).view(1, L, H, d_k).transpose(1, 2)))
                k = attn._apply_hope(attn.k_norm(attn.k_proj(xn).view(1, L, H, d_k).transpose(1, 2)))
                logits = torch.matmul(q[0, :, probe_positions].float(), k[0].float().transpose(-1, -2)) * scale
            elif isinstance(attn, NoPEAttention):
                q = attn.q_norm(attn.q_proj(xn).view(1, L, H, d_k).transpose(1, 2))
                k = attn.k_norm(attn.k_proj(xn).view(1, L, H, d_k).transpose(1, 2))
                logits = torch.matmul(q[0, :, probe_positions].float(), k[0].float().transpose(-1, -2)) * scale
            elif isinstance(attn, SlidingWindowRoPEAttention):
                q = attn.rope(attn.q_norm(attn.q_proj(xn).view(1, L, H, d_k).transpose(1, 2)))
                k = attn.rope(attn.k_norm(attn.k_proj(xn).view(1, L, H, d_k).transpose(1, 2)))
                logits = torch.matmul(q[0, :, probe_positions].float(), k[0].float().transpose(-1, -2)) * scale
                swa_mask = (q_idx - k_idx) >= attn.window
                logits = logits.masked_fill(swa_mask.unsqueeze(0), float("-inf"))
            elif isinstance(attn, FIREAttention):
                q = attn.q_norm(attn.q_proj(xn).view(1, L, H, d_k).transpose(1, 2))
                k = attn.k_norm(attn.k_proj(xn).view(1, L, H, d_k).transpose(1, 2))
                logits = torch.matmul(q[0, :, probe_positions].float(), k[0].float().transpose(-1, -2)) * scale
                fb = attn._compute_fire_bias(q_idx, k_idx, torch.float32)[0]
                logits = logits + fb
            elif name == "alibi":
                q = attn.q_norm(attn.q_proj(xn).view(1, L, H, d_k).transpose(1, 2))
                k = attn.k_norm(attn.k_proj(xn).view(1, L, H, d_k).transpose(1, 2))
                logits = torch.matmul(q[0, :, probe_positions].float(), k[0].float().transpose(-1, -2)) * scale
                dist = (q_idx - k_idx).clamp(min=0).float()
                logits = logits - attn.slopes.to(device).view(H, 1, 1) * dist.unsqueeze(0)
            elif name == "fox":
                q = attn.q_norm(attn.q_proj(xn).view(1, L, H, d_k).transpose(1, 2))
                k = attn.k_norm(attn.k_proj(xn).view(1, L, H, d_k).transpose(1, 2))
                logits = torch.matmul(q[0, :, probe_positions].float(), k[0].float().transpose(-1, -2)) * scale
                gl = attn.forget_proj(xn).float().transpose(1, 2)
                cd = torch.cumsum(F.softplus(-gl), dim=-1)[0]
                diff = (cd[:, probe_positions].unsqueeze(-1) - cd.unsqueeze(-2)).clamp(min=0.0)
                logits = logits - diff
            elif name == "xpos":
                q = attn.rope(attn.q_norm(attn.q_proj(xn).view(1, L, H, d_k).transpose(1, 2)))[0].float()
                k = attn.rope(attn.k_norm(attn.k_proj(xn).view(1, L, H, d_k).transpose(1, 2)))[0].float()
                # Exact overflow-free relative XPos for probe queries
                xi = attn.xi.to(device).float()  # (d_k,)
                # Compute per-probe exact dot with exp(-dist * xi) in chunks of 32 probes
                logits = torch.empty((H, probe_positions.shape[0], L), device=device, dtype=torch.float32)
                for pi in range(0, probe_positions.shape[0], 32):
                    p_sl = probe_positions[pi : pi + 32]
                    dq = (p_sl.unsqueeze(1) - k_idx).clamp(min=0).float()  # (P, L)
                    # Factored via anchor = p_sl.max()
                    anc = float(p_sl.max().item())
                    qs_p = q[:, p_sl] * torch.exp((-(p_sl.float() - anc).unsqueeze(-1) * xi).clamp(-60, 60)).unsqueeze(0)
                    ks_p = k * torch.exp(((k_idx.squeeze(0).float() - anc).unsqueeze(-1) * xi).clamp(-60, 60)).unsqueeze(0)
                    logits[:, pi : pi + 32] = torch.matmul(qs_p, ks_p.transpose(-1, -2)) * scale
            else:
                x = x + attn(xn)
                x = x + blk.ffn(blk.norm2(x))
                continue

            logits = logits.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
            p = F.softmax(logits, dim=-1)
            ent = -(p * torch.log(p.clamp(min=1e-12))).sum(dim=-1).mean().item()
            f_mass = (p * far_mask.unsqueeze(0).float()).sum(dim=-1).mean().item()
            ent_all.append(ent)
            far_all.append(f_mass)

            x = x + attn(xn)
            x = x + blk.ffn(blk.norm2(x))

        results[name] = {
            "mean_entropy_nats": float(sum(ent_all) / max(1, len(ent_all))),
            "far_field_mass_gt_1k": float(sum(far_all) / max(1, len(far_all))),
        }
        print(
            f"  [AttnDiag L={L}] {name:10s} | entropy={results[name]['mean_entropy_nats']:.3f} nats "
            f"| far_mass(>1K)={100*results[name]['far_field_mass_gt_1k']:5.2f}%",
            flush=True,
        )
    return results


@torch.no_grad()
def eval_layerwise_subspace_intervention_15m(
    qnm_model: QNMTransformerLM,
    val_mm: np.memmap,
    tb_table: torch.Tensor,
    device: torch.device,
) -> Dict[str, List[Dict[str, float]]]:
    """Knock out V_loc vs V_sem individually at each layer L0..L7 on (a) local 1K LM and (b) D=2048 Copy."""
    qnm_model.eval()
    lm_seq = load_val_chunks(None, 1, 1024, 32768)
    lm_seq = torch.from_numpy(np.array(val_mm[: 4 * 1024], dtype=np.int64).reshape(4, 1024)).to(device)
    copy_seq = build_repeated_span_batch(val_mm, n_samples=4, span_len=128, distractor_len=2048, seed=888).to(device)
    s2_lo, s2_hi = 128 + 2048 + 16 - 1, 128 + 2048 + 128 - 1

    def eval_one(layer_ab: Optional[int], mode: Optional[str]) -> Tuple[float, float]:
        # (a) 1K LM loss
        x = qnm_model.embed(lm_seq[:, :-1])
        for li, blk in enumerate(qnm_model.blocks):
            x = blk(x, ablate_override=(mode if li == layer_ab else None))
        lg = qnm_model._project_logits(qnm_model.final_norm(x))
        lm_loss = float(F.cross_entropy(lg.float().view(-1, lg.shape[-1]), lm_seq[:, 1:].reshape(-1)).item())

        # (b) D=2048 Copy BPB on second span
        nats2, bytes2 = 0.0, 0.0
        for i in range(copy_seq.shape[0]):
            xc = qnm_model.embed(copy_seq[i : i + 1, :-1])
            for li, blk in enumerate(qnm_model.blocks):
                xc = blk(xc, ablate_override=(mode if li == layer_ab else None))
            lgc = qnm_model._project_logits(qnm_model.final_norm(xc))
            tgtc = copy_seq[i, 1:]
            nll = F.cross_entropy(lgc.float().view(-1, lgc.shape[-1]), tgtc.reshape(-1), reduction="none").cpu()
            tb = tb_table[tgtc.cpu()]
            m2 = tb[s2_lo:s2_hi] > 0
            nats2 += float(nll[s2_lo:s2_hi][m2].sum().item())
            bytes2 += float(tb[s2_lo:s2_hi][m2].sum().item())
        copy_bpb = nats2 / (math.log(2.0) * max(1.0, bytes2))
        return lm_loss, copy_bpb

    base_lm, base_copy = eval_one(None, None)
    rows: List[Dict[str, float]] = []
    print(f"  [LayerIntervention] Baseline: 1K_lm_loss={base_lm:.4f} | D2048_copy_bpb={base_copy:.4f}", flush=True)
    for li in range(len(qnm_model.blocks)):
        lm_zl, cp_zl = eval_one(li, "zero_loc")
        lm_zs, cp_zs = eval_one(li, "zero_sem")
        row = {
            "layer": float(li),
            "delta_lm_zero_loc": lm_zl - base_lm,
            "delta_lm_zero_sem": lm_zs - base_lm,
            "delta_copy_zero_loc": cp_zl - base_copy,
            "delta_copy_zero_sem": cp_zs - base_copy,
        }
        rows.append(row)
        print(
            f"  L{li} | 1K_LM: d_zero_loc={row['delta_lm_zero_loc']:+.4f}, d_zero_sem={row['delta_lm_zero_sem']:+.4f} "
            f"| D2048_Copy: d_zero_loc={row['delta_copy_zero_loc']:+.4f}, d_zero_sem={row['delta_copy_zero_sem']:+.4f}",
            flush=True,
        )
    return {"baseline_1k_lm_loss": base_lm, "baseline_d2048_copy_bpb": base_copy, "layers": rows}


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-retraining deep evaluation suite over trained 15M checkpoints.")
    p.add_argument("--ckpt-root", type=str, default="runs/stage2_15m_s42")
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--token-bytes", type=str, required=True)
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--out-json", type=str, default="runs/stage2_15m_s42/deep_15m_eval_suite.json")
    p.add_argument("--mode", type=str, default="pe_suite", choices=["pe_suite", "ablation_suite"])
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_mm = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    tb_table = load_token_bytes(args.token_bytes)
    root = Path(args.ckpt_root)

    models: Dict[str, torch.nn.Module] = {}
    if args.mode == "pe_suite":
        pe_candidates = ["qnm_rope", "rope", "hope", "xpos", "nope", "fox", "alibi", "hybrid_rnope", "fire"]
        for pe in pe_candidates:
            ck = root / pe / "ckpt_final.pt"
            if ck.exists():
                models[pe] = load_15m_checkpoint(pe, str(ck), args.vocab_size, max_seq_len=32768, device=device)
        if "rope" in models:
            models["yarn_zs"] = load_15m_checkpoint("yarn", str(root / "rope" / "ckpt_final.pt"), args.vocab_size, max_seq_len=32768, device=device)
    else:
        for sub in sorted(root.iterdir()):
            ck = sub / "ckpt_final.pt"
            if sub.is_dir() and ck.exists():
                models[sub.name] = load_15m_checkpoint("qnm_rope", str(ck), args.vocab_size, max_seq_len=32768, device=device)

    print(f"Loaded {len(models)} trained 15M checkpoints: {list(models.keys())}", flush=True)
    report: Dict[str, object] = {"mode": args.mode, "models_loaded": list(models.keys())}

    print("\n=== 1. Long-Range Real-Text Repeated-Span Copy (Effective Context Length) ===", flush=True)
    copy_dists = [256, 512, 1024, 2048, 4096, 6144]
    copy_all: Dict[str, object] = {}
    for name, m in models.items():
        r = eval_repeated_span_copy(m, val_mm, tb_table, distances=copy_dists, n_samples=16, device=device)
        copy_all[name] = r
        s = " | ".join(f"D={d}:{r[str(d)]['copy_bpb']:.3f}({r[str(d)]['copy_gain']:+.2f})" for d in copy_dists)
        print(f"  [{name:28s}] {s}", flush=True)
    report["repeated_span_copy"] = copy_all

    if args.mode == "pe_suite" and "qnm_rope" in models:
        qnm_m = models["qnm_rope"]
        assert isinstance(qnm_m, QNMTransformerLM)
        print("\n=== 2. KV-Cache Compression under Long-Range Copy (D=2048) ===", flush=True)
        report["kv_compression_on_copy_d2048"] = eval_kv_compression_on_copy(
            qnm_m, models.get("rope"), val_mm, tb_table, distractor_len=2048, n_samples=4, device=device
        )

        print("\n=== 3. Training-Free Log-Attention Scaling on QNM-RoPE (1K -> 32K) ===", flush=True)
        report["qnm_log_scaling_32k"] = eval_qnm_log_scaling_zero_shot(
            qnm_m, args.val_bin, tb_table, alphas=[0.0, 0.10, 0.20, 0.30, 0.40],
            eval_lens=[1024, 4096, 8192, 16384, 32768], n_seqs=8, device=device,
        )

        print("\n=== 4. Attention Entropy & Far-Field Mass (>1K) across All 15M Models (L=4096) ===", flush=True)
        probe_4k = torch.from_numpy(np.array(val_mm[:4096], dtype=np.int64).reshape(1, 4096)).to(device)
        report["attention_entropy_4k"] = eval_attention_entropy_and_far_mass(models, probe_4k, train_len=1024)

        print("\n=== 5. Layer-Wise Causal Subspace Intervention (L0..L7) on 15M QNM-RoPE ===", flush=True)
        report["layerwise_intervention_15m"] = eval_layerwise_subspace_intervention_15m(qnm_m, val_mm, tb_table, device)
    elif args.mode == "ablation_suite" and models:
        print("\n=== 2. Attention Entropy & Far-Field Mass (>1K) across Ablation Models (L=4096) ===", flush=True)
        probe_4k = torch.from_numpy(np.array(val_mm[:4096], dtype=np.int64).reshape(1, 4096)).to(device)
        report["attention_entropy_4k"] = eval_attention_entropy_and_far_mass(models, probe_4k, train_len=1024)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete 15M deep evaluation suite to {out_path}", flush=True)


if __name__ == "__main__":
    main()
