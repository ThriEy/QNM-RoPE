"""Targeted Diagnostic Suite Probing Where QNM-RoPE-Static Loses to QNM-RoPE-Dynamic.

Two complementary halves:
  Part 1 (Zero-Retraining on Trained 15M Checkpoints):
    1A. Packed-Document Boundary Interference (<|bos|> Contamination):
        Isolated Doc B vs Packed [Doc A (512 tok) + <|bos|> + Doc B (256 tok)],
        measuring BPB contamination on first 16/32/64/256 tokens of Doc B AND exact
        cross-document attention mass leaking across <|bos|> into unrelated Doc A.
    1B. Conflicting-Span Overwrite (Stale vs Fresh Copy):
        [Cue + Cont_old] + [Gap1 + <|bos|>] + [Cue + Cont_new] + [Gap2] + [Cue -> predict Cont_new].
        Measures fresh copy BPB/Acc and stale-interference margin (NLL_stale - NLL_fresh).
    1C. Stratified ClimbMix Val BPB (64 x 1024):
        Breaks down the 1K Val BPB gap by token regime: post-<|bos|> (<=32 tok),
        post-newline (<=4 tok after \\n), and mid-document body; plus short-range copy D=64..512.
    1D. Learned Damping Profile Comparison:
        Static learned gamma_h vs Dynamic mean gamma_t and Dynamic <|bos|>/newline spike ratio.

  Part 2 (Controlled Synthetic Expressivity Stress Tests, 2-layer d=128):
    2A. Multi-Document Reset-MQAR (Variable Document Lengths + Key Overwrite after <RESET>):
        Same keys bound to new values after <RESET> with variable gap lengths.
        Tests whether fixed token-rate decay (Static/ALiBi) can match content-driven reset (Dynamic/FoX).
    2B. Bursty-Filler Recall (Variable-Length <PAD> Bursts):
        Random-length meaningless filler bursts between KV bindings and queries.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.ablation_configs import make_15m_config
from experiments.eval_15m_suite import (
    build_repeated_span_batch,
    eval_repeated_span_copy,
    load_15m_checkpoint,
)
from qnm_rope import (
    QNMTransformerConfig,
    QNMTransformerLM,
    build_lm,
    load_token_bytes,
)


# ---------------------------------------------------------------------------
# Part 1: Zero-Retraining Probes on Trained 15M Checkpoints
# ---------------------------------------------------------------------------

def extract_real_documents(
    val_mm: np.memmap,
    bos_id: int = 0,
    min_len: int = 260,
    max_docs: int = 200,
    scan_limit: int = 400_000,
) -> List[np.ndarray]:
    """Slice real <|bos|>-delimited documents from val_climbmix.bin."""
    arr = np.array(val_mm[:scan_limit], dtype=np.int64)
    bos_pos = np.where(arr == bos_id)[0]
    docs: List[np.ndarray] = []
    for i in range(len(bos_pos) - 1):
        s, e = int(bos_pos[i]), int(bos_pos[i + 1])
        if e - s >= min_len:
            docs.append(arr[s:e])
            if len(docs) >= max_docs:
                break
    return docs


@torch.no_grad()
def _compute_cross_doc_attention_leakage(
    model: nn.Module,
    name: str,
    packed_seq: torch.Tensor,
    boundary: int,
) -> Dict[str, float]:
    """Compute exact attention mass from Doc B queries [boundary, L) leaking into Doc A [0, boundary)."""
    device = packed_seq.device
    L = int(packed_seq.shape[1])
    q_idx = torch.arange(boundary, L, device=device).unsqueeze(1)  # (Qb, 1)
    k_idx = torch.arange(L, device=device).unsqueeze(0)            # (1, L)
    causal_mask = k_idx > q_idx
    leak_mask = (k_idx < boundary).float()

    x = model.embed(packed_seq)
    layer_leaks_all: List[float] = []
    layer_leaks_early32: List[float] = []

    for blk in model.blocks:
        xn = blk.norm1(x)
        attn = blk.attn
        H = attn.n_heads
        d_k = attn.d_k
        scale = 1.0 / math.sqrt(d_k)

        if isinstance(model, QNMTransformerLM):
            qs, ks, ql, kl, _, G = attn.compute_qkv_gamma(xn, offset=0)
            logits = torch.zeros((H, L - boundary, L), device=device, dtype=torch.float32)
            if attn.d_sem > 0:
                logits = logits + torch.matmul(qs[0, :, boundary:].float(), ks[0].float().transpose(-1, -2))
            if attn.d_loc > 0:
                s_loc = torch.matmul(ql[0, :, boundary:].float(), kl[0].float().transpose(-1, -2))
                dG = (G[0, :, boundary:].unsqueeze(-1) - G[0].unsqueeze(-2)).clamp(min=0.0)
                logits = logits + torch.exp(-dG) * s_loc
            logits = logits * scale
        elif name == "rope":
            q, k, _ = attn.compute_qkv(xn, offset=0)
            logits = torch.matmul(q[0, :, boundary:].float(), k[0].float().transpose(-1, -2)) * scale
        elif name == "alibi":
            q = attn.q_norm(attn.q_proj(xn).view(1, L, H, d_k).transpose(1, 2))
            k = attn.k_norm(attn.k_proj(xn).view(1, L, H, d_k).transpose(1, 2))
            logits = torch.matmul(q[0, :, boundary:].float(), k[0].float().transpose(-1, -2)) * scale
            dist = (q_idx - k_idx).clamp(min=0).float()
            logits = logits - attn.slopes.to(device).view(H, 1, 1) * dist.unsqueeze(0)
        elif name == "fox":
            q = attn.q_norm(attn.q_proj(xn).view(1, L, H, d_k).transpose(1, 2))
            k = attn.k_norm(attn.k_proj(xn).view(1, L, H, d_k).transpose(1, 2))
            logits = torch.matmul(q[0, :, boundary:].float(), k[0].float().transpose(-1, -2)) * scale
            gl = attn.forget_proj(xn).float().transpose(1, 2)
            cd = torch.cumsum(F.softplus(-gl), dim=-1)[0]
            diff = (cd[:, boundary:].unsqueeze(-1) - cd.unsqueeze(-2)).clamp(min=0.0)
            logits = logits - diff
        else:
            x = x + attn(xn)
            x = x + blk.ffn(blk.norm2(x))
            continue

        logits = logits.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
        p = F.softmax(logits, dim=-1)  # (H, Qb, L)
        leak_per_q = (p * leak_mask.unsqueeze(0)).sum(dim=-1)  # (H, Qb)
        layer_leaks_all.append(float(leak_per_q.mean().item()))
        layer_leaks_early32.append(float(leak_per_q[:, :32].mean().item()))

        x = x + attn(xn)
        x = x + blk.ffn(blk.norm2(x))

    return {
        "leak_mean_all_docB": float(sum(layer_leaks_all) / max(1, len(layer_leaks_all))),
        "leak_early32_docB": float(sum(layer_leaks_early32) / max(1, len(layer_leaks_early32))),
        "leak_per_layer_early32": layer_leaks_early32,
    }


@torch.no_grad()
def eval_packed_doc_interference(
    models: Dict[str, nn.Module],
    docs: List[np.ndarray],
    tb_table: torch.Tensor,
    prefix_len: int = 512,
    doc_b_len: int = 256,
    n_pairs: int = 48,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    """Compare Isolated Doc B vs Packed [Doc A (512) + Doc B (256)] BPB & attention leakage."""
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    # Select pairs (Doc A of len >= prefix_len, Doc B of len >= doc_b_len)
    long_docs = [d for d in docs if len(d) >= prefix_len]
    short_docs = [d for d in docs if len(d) >= doc_b_len]
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(min(n_pairs, len(short_docs))):
        doc_b = short_docs[i][:doc_b_len]
        doc_a = long_docs[(i * 7 + 13) % len(long_docs)][:prefix_len]
        pairs.append((doc_a, doc_b))

    windows = [16, 32, 64, doc_b_len - 1]
    out: Dict[str, object] = {}

    for name, m in models.items():
        m.eval()
        iso_nats = {w: 0.0 for w in windows}
        iso_bytes = {w: 0.0 for w in windows}
        pk_nats = {w: 0.0 for w in windows}
        pk_bytes = {w: 0.0 for w in windows}
        leak_all_list, leak_e32_list = [], []

        for idx, (doc_a, doc_b) in enumerate(pairs):
            seq_iso = torch.from_numpy(doc_b).unsqueeze(0).to(device)
            seq_pk = torch.from_numpy(np.concatenate([doc_a, doc_b])).unsqueeze(0).to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lg_iso = m(seq_iso[:, :-1])
                lg_pk = m(seq_pk[:, :-1])

            tgt_b = seq_iso[0, 1:].cpu()
            tb_b = tb_table[tgt_b]
            nll_iso = F.cross_entropy(lg_iso.float().view(-1, lg_iso.shape[-1]), seq_iso[:, 1:].reshape(-1), reduction="none").cpu()
            # In packed seq, Doc B starts at index `prefix_len`, so predicting Doc B[1:] corresponds to logits[prefix_len : prefix_len + doc_b_len - 1]
            nll_pk_all = F.cross_entropy(lg_pk.float().view(-1, lg_pk.shape[-1]), seq_pk[:, 1:].reshape(-1), reduction="none").cpu()
            nll_pk = nll_pk_all[prefix_len : prefix_len + doc_b_len - 1]

            for w in windows:
                mask = tb_b[:w] > 0
                iso_nats[w] += float(nll_iso[:w][mask].sum().item())
                iso_bytes[w] += float(tb_b[:w][mask].sum().item())
                pk_nats[w] += float(nll_pk[:w][mask].sum().item())
                pk_bytes[w] += float(tb_b[:w][mask].sum().item())

            if idx < 8:
                lk = _compute_cross_doc_attention_leakage(m, name, seq_pk[:, :-1], boundary=prefix_len)
                leak_all_list.append(lk["leak_mean_all_docB"])
                leak_e32_list.append(lk["leak_early32_docB"])

        res_m: Dict[str, object] = {}
        for w in windows:
            b_iso = iso_nats[w] / (math.log(2.0) * max(1.0, iso_bytes[w]))
            b_pk = pk_nats[w] / (math.log(2.0) * max(1.0, pk_bytes[w]))
            res_m[f"first_{w}"] = {
                "isolated_bpb": b_iso,
                "packed_bpb": b_pk,
                "contam_delta_bpb": b_pk - b_iso,
            }
        res_m["attn_leak_all_docB"] = float(sum(leak_all_list) / max(1, len(leak_all_list)))
        res_m["attn_leak_early32_docB"] = float(sum(leak_e32_list) / max(1, len(leak_e32_list)))
        out[name] = res_m
        print(
            f"  [PackedDoc {name:12s}] first32: iso={res_m['first_32']['isolated_bpb']:.4f} "
            f"pk={res_m['first_32']['packed_bpb']:.4f} (d={res_m['first_32']['contam_delta_bpb']:+.4f}) "
            f"| full255: pk={res_m['first_255']['packed_bpb']:.4f} (d={res_m['first_255']['contam_delta_bpb']:+.4f}) "
            f"| leak32={100*res_m['attn_leak_early32_docB']:.2f}%",
            flush=True,
        )
    return out


@torch.no_grad()
def eval_conflicting_span_overwrite(
    models: Dict[str, nn.Module],
    val_mm: np.memmap,
    tb_table: torch.Tensor,
    cue_len: int = 16,
    cont_len: int = 48,
    gap1: int = 128,
    gap2_list: List[int] = [64, 128, 256, 512],
    n_samples: int = 32,
    bos_id: int = 0,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    """[Cue + Cont_old] + [Gap1 + <|bos|>] + [Cue + Cont_new] + [Gap2] + [Cue -> must copy Cont_new, not Cont_old]."""
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    rng = np.random.default_rng(2027)
    max_start = val_mm.size - 4096

    # Build deterministic sample tuples
    tuples = []
    for _ in range(n_samples):
        o1, o2, o3, o4 = [int(rng.integers(0, max_start)) for _ in range(4)]
        cue = np.array(val_mm[o1 : o1 + cue_len], dtype=np.int64)
        cont_old = np.array(val_mm[o1 + cue_len : o1 + cue_len + cont_len], dtype=np.int64)
        cont_new = np.array(val_mm[o2 : o2 + cont_len], dtype=np.int64)
        g1 = np.array(val_mm[o3 : o3 + gap1], dtype=np.int64)
        g1[-1] = bos_id  # Explicit document boundary between stale and fresh!
        g2_full = np.array(val_mm[o4 : o4 + max(gap2_list)], dtype=np.int64)
        tuples.append((cue, cont_old, cont_new, g1, g2_full))

    out: Dict[str, object] = {}
    for name, m in models.items():
        m.eval()
        out[name] = {}
        for g2 in gap2_list:
            fresh_nats, fresh_bytes = 0.0, 0.0
            stale_nats, stale_bytes = 0.0, 0.0
            acc_corr, acc_tot = 0, 0
            fresh_beats_stale = 0

            for cue, cont_old, cont_new, g1, g2_full in tuples:
                prefix = np.concatenate([cue, cont_old, g1, cue, cont_new, g2_full[:g2]])
                seq_fresh = torch.from_numpy(np.concatenate([prefix, cue, cont_new])).unsqueeze(0).to(device)
                seq_stale = torch.from_numpy(np.concatenate([prefix, cue, cont_old])).unsqueeze(0).to(device)
                eval_lo = len(prefix) + cue_len - 1
                eval_hi = eval_lo + cont_len

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    lg_f = m(seq_fresh[:, :-1])
                    lg_s = m(seq_stale[:, :-1])

                nll_f = F.cross_entropy(lg_f.float().view(-1, lg_f.shape[-1]), seq_fresh[:, 1:].reshape(-1), reduction="none").cpu()
                nll_s = F.cross_entropy(lg_s.float().view(-1, lg_s.shape[-1]), seq_stale[:, 1:].reshape(-1), reduction="none").cpu()
                preds_f = lg_f.argmax(dim=-1)[0].cpu()

                tgt_f = seq_fresh[0, 1:].cpu()
                tgt_s = seq_stale[0, 1:].cpu()
                tb_f = tb_table[tgt_f]
                tb_s = tb_table[tgt_s]

                mf = tb_f[eval_lo:eval_hi] > 0
                ms = tb_s[eval_lo:eval_hi] > 0
                fn = float(nll_f[eval_lo:eval_hi][mf].sum().item())
                sn = float(nll_s[eval_lo:eval_hi][ms].sum().item())
                fresh_nats += fn
                fresh_bytes += float(tb_f[eval_lo:eval_hi][mf].sum().item())
                stale_nats += sn
                stale_bytes += float(tb_s[eval_lo:eval_hi][ms].sum().item())
                acc_corr += int((preds_f[eval_lo:eval_hi] == tgt_f[eval_lo:eval_hi]).sum().item())
                acc_tot += cont_len
                if fn < sn:
                    fresh_beats_stale += 1

            f_bpb = fresh_nats / (math.log(2.0) * max(1.0, fresh_bytes))
            s_bpb = stale_nats / (math.log(2.0) * max(1.0, stale_bytes))
            out[name][str(g2)] = {
                "fresh_copy_bpb": f_bpb,
                "stale_copy_bpb": s_bpb,
                "recency_margin_bpb": s_bpb - f_bpb,  # >0 means model prefers fresh over stale
                "fresh_win_rate": fresh_beats_stale / n_samples,
                "fresh_copy_acc": acc_corr / max(1, acc_tot),
            }
        summary_s = " | ".join(
            f"G2={g}:fresh={out[name][str(g)]['fresh_copy_bpb']:.3f}(margin={out[name][str(g)]['recency_margin_bpb']:+.3f},win={100*out[name][str(g)]['fresh_win_rate']:.0f}%)"
            for g in gap2_list
        )
        print(f"  [Overwrite {name:12s}] {summary_s}", flush=True)
    return out


@torch.no_grad()
def eval_stratified_val_bpb(
    models: Dict[str, nn.Module],
    val_mm: np.memmap,
    tb_table: torch.Tensor,
    n_seqs: int = 64,
    seq_len: int = 1024,
    bos_id: int = 0,
    nl_ids: Tuple[int, ...] = (205, 10405),
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Dict[str, float]]:
    """Break down 1K ClimbMix Val BPB by structural token regime: post-<|bos|>, post-newline, body."""
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    arr = np.array(val_mm[: n_seqs * seq_len], dtype=np.int64).reshape(n_seqs, seq_len)

    # Classify every target position t in [0, seq_len-1) (corresponding to input arr[:, t], target arr[:, t+1])
    post_bos = np.zeros((n_seqs, seq_len - 1), dtype=bool)
    post_nl = np.zeros((n_seqs, seq_len - 1), dtype=bool)
    for b in range(n_seqs):
        dist_bos = 9999
        dist_nl = 9999
        for t in range(seq_len - 1):
            tok = int(arr[b, t])
            if tok == bos_id:
                dist_bos = 0
            else:
                dist_bos += 1
            if tok in nl_ids:
                dist_nl = 0
            else:
                dist_nl += 1
            if dist_bos < 32:
                post_bos[b, t] = True
            elif dist_nl < 4:
                post_nl[b, t] = True
    body = ~(post_bos | post_nl)

    masks = {
        "all": np.ones_like(body),
        "post_bos_32": post_bos,
        "post_newline_4": post_nl,
        "body": body,
    }
    seqs = torch.from_numpy(arr)
    out: Dict[str, Dict[str, float]] = {}

    for name, m in models.items():
        m.eval()
        nats = {k: 0.0 for k in masks}
        byt = {k: 0.0 for k in masks}
        for i in range(0, n_seqs, 8):
            chunk = seqs[i : i + 8].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lg = m(chunk[:, :-1])
            nll = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), chunk[:, 1:].reshape(-1), reduction="none").view(-1, seq_len - 1).cpu().numpy()
            tb = tb_table[chunk[:, 1:].cpu()].numpy()
            for k, mk in masks.items():
                sl = mk[i : i + 8] & (tb > 0)
                nats[k] += float(nll[sl].sum())
                byt[k] += float(tb[sl].sum())
        out[name] = {k: nats[k] / (math.log(2.0) * max(1.0, byt[k])) for k in masks}
        print(
            f"  [Stratified1K {name:12s}] all={out[name]['all']:.4f} | post_bos32={out[name]['post_bos_32']:.4f} "
            f"| post_nl4={out[name]['post_newline_4']:.4f} | body={out[name]['body']:.4f}",
            flush=True,
        )
    return out


@torch.no_grad()
def inspect_gamma_profiles(
    qnm_dyn: QNMTransformerLM,
    qnm_stat: QNMTransformerLM,
    val_mm: np.memmap,
    bos_id: int = 0,
    nl_id: int = 205,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    """Compare Static learned gamma_h vs Dynamic token-conditioned gamma_t (bos / nl / body)."""
    seq = torch.from_numpy(np.array(val_mm[:4096], dtype=np.int64)).unsqueeze(0).to(device)
    is_bos = (seq[0] == bos_id)
    is_nl = (seq[0] == nl_id)
    is_body = ~(is_bos | is_nl)

    stat_g, dyn_mean, dyn_bos, dyn_nl, dyn_body = [], [], [], [], []
    xd = qnm_dyn.embed(seq)
    xs = qnm_stat.embed(seq)
    for li in range(len(qnm_dyn.blocks)):
        gd = qnm_dyn.blocks[li].attn.compute_gamma(qnm_dyn.blocks[li].norm1(xd))[0]  # (H, L)
        gs = qnm_stat.blocks[li].attn.compute_gamma(qnm_stat.blocks[li].norm1(xs))[0]  # (H, L)
        stat_g.append(gs[:, 0].cpu().tolist())
        dyn_mean.append(gd.mean(dim=-1).cpu().tolist())
        dyn_bos.append(gd[:, is_bos].mean(dim=-1).cpu().tolist() if is_bos.any() else [0.0] * gd.shape[0])
        dyn_nl.append(gd[:, is_nl].mean(dim=-1).cpu().tolist() if is_nl.any() else [0.0] * gd.shape[0])
        dyn_body.append(gd[:, is_body].mean(dim=-1).cpu().tolist())
        xd = qnm_dyn.blocks[li](xd)
        xs = qnm_stat.blocks[li](xs)

    return {
        "static_gamma_lh": stat_g,
        "dynamic_mean_gamma_lh": dyn_mean,
        "dynamic_bos_gamma_lh": dyn_bos,
        "dynamic_nl_gamma_lh": dyn_nl,
        "dynamic_body_gamma_lh": dyn_body,
    }


# ---------------------------------------------------------------------------
# Part 2: Controlled Synthetic Expressivity Stress Tests
# ---------------------------------------------------------------------------

def sample_reset_mqar_batch(
    batch_size: int,
    n_docs: int,
    min_gap: int,
    max_gap: int,
    n_kv: int = 4,
    vocab_size: int = 128,
    device: torch.device = torch.device("cuda"),
    rng: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Multi-Document Reset-MQAR:
    Each sequence has `n_docs` documents separated by RESET_TOK (=1).
    Every document binds the SAME `n_kv` keys to FRESH random values, separated by random-length
    variable noise gaps in [min_gap, max_gap].
    At the end of the final document, all `n_kv` keys are queried: model MUST output the FINAL
    document's values (not stale values from earlier documents!).
    """
    RESET_TOK = 1
    PAD_TOK = 0
    # Key pool: [2, 2 + n_kv), Value pool: [2 + n_kv, 2 + n_kv + 32), Noise pool: [40, vocab_size)
    val_lo, val_hi = 2 + n_kv, 2 + n_kv + 32
    noise_lo = val_hi + 2

    seqs = []
    targs = []
    max_len = 0
    for _ in range(batch_size):
        tokens: List[int] = []
        targets: List[int] = []
        keys = torch.arange(2, 2 + n_kv, dtype=torch.long)
        last_vals = None
        for d in range(n_docs):
            if d > 0:
                tokens.append(RESET_TOK)
                targets.append(-100)
            vals = torch.randint(val_lo, val_hi, (n_kv,), generator=rng, dtype=torch.long)
            last_vals = vals
            perm = torch.randperm(n_kv, generator=rng)
            for idx in perm.tolist():
                tokens.extend([int(keys[idx]), int(vals[idx])])
                targets.extend([-100, -100])
            gap = int(torch.randint(min_gap, max_gap + 1, (1,), generator=rng).item())
            if gap > 0:
                noise = torch.randint(noise_lo, vocab_size, (gap,), generator=rng, dtype=torch.long).tolist()
                tokens.extend(noise)
                targets.extend([-100] * gap)
        # Query all n_kv keys at the end of final document
        assert last_vals is not None
        qperm = torch.randperm(n_kv, generator=rng)
        for idx in qperm.tolist():
            tokens.append(int(keys[idx]))
            targets.append(int(last_vals[idx]))
            tokens.append(int(last_vals[idx]))
            targets.append(-100)
        max_len = max(max_len, len(tokens))
        seqs.append(tokens)
        targs.append(targets)

    x = torch.full((batch_size, max_len), PAD_TOK, dtype=torch.long)
    y = torch.full((batch_size, max_len), -100, dtype=torch.long)
    for i, (tk, tg) in enumerate(zip(seqs, targs)):
        x[i, : len(tk)] = torch.tensor(tk, dtype=torch.long)
        y[i, : len(tg)] = torch.tensor(tg, dtype=torch.long)
    # Shift for next-token prediction: input x[:, :-1], target aligns with x[i, pos] predicting target[i, pos]
    return x[:, :-1].to(device), y[:, :-1].to(device)


def sample_bursty_filler_batch(
    batch_size: int,
    n_kv: int = 4,
    min_filler: int = 0,
    max_filler: int = 128,
    vocab_size: int = 128,
    device: torch.device = torch.device("cuda"),
    rng: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bursty-Filler Recall:
    Two-doc overwrite where Doc1 has stale values, Doc2 has fresh values followed by a
    highly variable burst of <FILLER> tokens (length in [min_filler, max_filler]).
    A fixed token-rate clock (Static) decays rapidly across long filler bursts and forgets Doc2,
    or decays too slowly on short bursts and leaks Doc1; Dynamic can freeze gamma(<FILLER>) ~ 0
    while spiking gamma(<RESET>) >> 1!
    """
    RESET_TOK = 1
    FILLER_TOK = 2
    key_lo = 4
    val_lo, val_hi = key_lo + n_kv, key_lo + n_kv + 32

    seqs, targs = [], []
    max_len = 0
    for _ in range(batch_size):
        tokens: List[int] = []
        targets: List[int] = []
        keys = torch.arange(key_lo, key_lo + n_kv, dtype=torch.long)
        # Stale Doc 1 (short!)
        v1 = torch.randint(val_lo, val_hi, (n_kv,), generator=rng, dtype=torch.long)
        for idx in torch.randperm(n_kv, generator=rng).tolist():
            tokens.extend([int(keys[idx]), int(v1[idx])])
            targets.extend([-100, -100])
        tokens.append(RESET_TOK)
        targets.append(-100)
        # Fresh Doc 2
        v2 = torch.randint(val_lo, val_hi, (n_kv,), generator=rng, dtype=torch.long)
        # Ensure v2 != v1 so overwrite is strictly required
        v2 = torch.where(v2 == v1, val_lo + (v2 - val_lo + 1) % 32, v2)
        for idx in torch.randperm(n_kv, generator=rng).tolist():
            tokens.extend([int(keys[idx]), int(v2[idx])])
            targets.extend([-100, -100])
        # Variable-length burst of FILLER_TOK
        f_len = int(torch.randint(min_filler, max_filler + 1, (1,), generator=rng).item())
        tokens.extend([FILLER_TOK] * f_len)
        targets.extend([-100] * f_len)
        # Query all keys
        for idx in torch.randperm(n_kv, generator=rng).tolist():
            tokens.append(int(keys[idx]))
            targets.append(int(v2[idx]))
            tokens.append(int(v2[idx]))
            targets.append(-100)
        max_len = max(max_len, len(tokens))
        seqs.append(tokens)
        targs.append(targets)

    x = torch.zeros((batch_size, max_len), dtype=torch.long)
    y = torch.full((batch_size, max_len), -100, dtype=torch.long)
    for i, (tk, tg) in enumerate(zip(seqs, targs)):
        x[i, : len(tk)] = torch.tensor(tk, dtype=torch.long)
        y[i, : len(tg)] = torch.tensor(tg, dtype=torch.long)
    return x[:, :-1].to(device), y[:, :-1].to(device)


def run_synthetic_static_vs_dynamic(
    seed: int = 42,
    steps: int = 800,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    """Train 2-layer d=128 models on Reset-MQAR & Bursty-Filler Recall to expose Static's expressivity limit."""
    variants = [
        ("qnm_dynamic", "qnm_rope", {"gamma_mode": "dynamic"}),
        ("qnm_static", "qnm_rope", {"gamma_mode": "static"}),
        ("fox", "fox", {}),
        ("alibi", "alibi", {}),
        ("rope", "rope", {}),
    ]
    results: Dict[str, object] = {}

    for task_name in ["reset_mqar", "bursty_filler"]:
        print(f"\n=== Part 2 Synthetic Task: {task_name} ===", flush=True)
        task_res: Dict[str, object] = {}
        for vname, pe, kw in variants:
            torch.manual_seed(seed)
            cfg = QNMTransformerConfig(
                pe_type=pe,
                vocab_size=128,
                d_model=128,
                n_layers=2,
                n_heads=4,
                d_k=32,
                d_v=32,
                d_sem=16,
                d_loc=16,
                ffn_hidden_dim=256,
                max_seq_len=1024,
                logit_softcap=None,
                use_triton=(device.type == "cuda"),
                gamma_min_scale=(0.0, 0.002, 0.01, 0.04),
                gamma_bias_init=-4.0,
                **kw,
            )
            model = build_lm(cfg).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
            gen = torch.Generator().manual_seed(seed + 101)
            last_loss = 0.0
            for step in range(steps):
                if task_name == "reset_mqar":
                    xb, yb = sample_reset_mqar_batch(64, n_docs=3, min_gap=4, max_gap=24, device=device, rng=gen)
                else:
                    xb, yb = sample_bursty_filler_batch(64, min_filler=0, max_filler=64, device=device, rng=gen)
                logits = model(xb)
                loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), yb.view(-1), ignore_index=-100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                last_loss = float(loss.item())

            model.eval()
            eval_scores: Dict[str, float] = {}
            with torch.no_grad():
                if task_name == "reset_mqar":
                    eval_cfgs = [
                        ("id_3doc_g4_24", dict(n_docs=3, min_gap=4, max_gap=24)),
                        ("short_doc_g0_4", dict(n_docs=3, min_gap=0, max_gap=4)),
                        ("long_gap_g64_128", dict(n_docs=3, min_gap=64, max_gap=128)),
                        ("many_docs_6doc", dict(n_docs=6, min_gap=4, max_gap=24)),
                    ]
                    for ename, ekw in eval_cfgs:
                        egen = torch.Generator().manual_seed(9999)
                        corr, tot = 0, 0
                        for _ in range(8):
                            xe, ye = sample_reset_mqar_batch(64, device=device, rng=egen, **ekw)
                            preds = model(xe).argmax(dim=-1)
                            mask = ye != -100
                            corr += int((preds[mask] == ye[mask]).sum().item())
                            tot += int(mask.sum().item())
                        eval_scores[ename] = corr / max(1, tot)
                else:
                    eval_cfgs = [
                        ("filler_0", dict(min_filler=0, max_filler=0)),
                        ("filler_32", dict(min_filler=32, max_filler=32)),
                        ("filler_64", dict(min_filler=64, max_filler=64)),
                        ("filler_192_ood", dict(min_filler=192, max_filler=192)),
                        ("filler_384_ood", dict(min_filler=384, max_filler=384)),
                    ]
                    for ename, ekw in eval_cfgs:
                        egen = torch.Generator().manual_seed(9999)
                        corr, tot = 0, 0
                        for _ in range(8):
                            xe, ye = sample_bursty_filler_batch(64, device=device, rng=egen, **ekw)
                            preds = model(xe).argmax(dim=-1)
                            mask = ye != -100
                            corr += int((preds[mask] == ye[mask]).sum().item())
                            tot += int(mask.sum().item())
                        eval_scores[ename] = corr / max(1, tot)

            # Inspect learned gamma on RESET vs FILLER vs NORMAL for qnm_dynamic!
            extra = {}
            if vname == "qnm_dynamic" and isinstance(model, QNMTransformerLM):
                with torch.no_grad():
                    probe = torch.tensor([[4, 10, 1, 5, 11, 2, 2, 2, 2, 4]], device=device)
                    x_p = model.embed(probe)
                    g_l0 = model.blocks[0].attn.compute_gamma(model.blocks[0].norm1(x_p))[0]  # (H, L)
                    x_p = model.blocks[0](x_p)
                    g_l1 = model.blocks[1].attn.compute_gamma(model.blocks[1].norm1(x_p))[0]  # (H, L)
                    extra["gamma_L0_reset_vs_filler_vs_kv"] = {
                        "reset_tok": float(g_l0[:, 2].mean().item()),
                        "filler_tok": float(g_l0[:, 5:9].mean().item()),
                        "kv_tok": float(g_l0[:, [0, 1, 3, 4]].mean().item()),
                    }
                    extra["gamma_L1_reset_vs_filler_vs_kv"] = {
                        "reset_tok": float(g_l1[:, 2].mean().item()),
                        "filler_tok": float(g_l1[:, 5:9].mean().item()),
                        "kv_tok": float(g_l1[:, [0, 1, 3, 4]].mean().item()),
                    }

            task_res[vname] = {"train_loss": last_loss, "eval": eval_scores, **extra}
            es = " | ".join(f"{k}={v:.3f}" for k, v in eval_scores.items())
            print(f"  [{vname:12s}] loss={last_loss:.4f} | {es}", flush=True)
            if extra:
                print(f"    -> Learned gamma(L0): {extra['gamma_L0_reset_vs_filler_vs_kv']}", flush=True)
                print(f"    -> Learned gamma(L1): {extra['gamma_L1_reset_vs_filler_vs_kv']}", flush=True)
        results[task_name] = task_res
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Probe QNM-RoPE-Static weaknesses vs QNM-RoPE-Dynamic.")
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--token-bytes", type=str, required=True)
    p.add_argument("--stage2-root", type=str, default="runs/stage2_15m_s42")
    p.add_argument("--stage3-root", type=str, default="runs/stage3_ablations_s42")
    p.add_argument("--out-json", type=str, default="runs/stage3_ablations_s42/static_vs_dynamic_probes.json")
    p.add_argument("--synth-steps", type=int, default=800)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_mm = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    tb_table = load_token_bytes(args.token_bytes)
    s2 = Path(args.stage2_root)
    s3 = Path(args.stage3_root)

    models: Dict[str, nn.Module] = {
        "qnm_dynamic": load_15m_checkpoint("qnm_rope", str(s2 / "qnm_rope" / "ckpt_final.pt"), 32768, 8192, device),
        "qnm_static": load_15m_checkpoint("qnm_rope", str(s3 / "gamma_static_learnable" / "ckpt_final.pt"), 32768, 8192, device),
        "fox": load_15m_checkpoint("fox", str(s2 / "fox" / "ckpt_final.pt"), 32768, 8192, device),
        "alibi": load_15m_checkpoint("alibi", str(s2 / "alibi" / "ckpt_final.pt"), 32768, 8192, device),
        "rope": load_15m_checkpoint("rope", str(s2 / "rope" / "ckpt_final.pt"), 32768, 8192, device),
    }

    report: Dict[str, object] = {}

    print("=== 1A. Packed-Document Boundary Interference (<|bos|> Contamination) ===", flush=True)
    docs = extract_real_documents(val_mm, bos_id=0, min_len=260, max_docs=200)
    print(f"  Extracted {len(docs)} real <|bos|>-delimited docs from val_climbmix.bin", flush=True)
    report["packed_doc_interference"] = eval_packed_doc_interference(models, docs, tb_table, device=device)

    print("\n=== 1B. Natural-Text Conflicting-Span Overwrite (Stale vs Fresh Copy) ===", flush=True)
    report["conflicting_span_overwrite"] = eval_conflicting_span_overwrite(models, val_mm, tb_table, device=device)

    print("\n=== 1C. Stratified 1K ClimbMix Val BPB (Post-BOS / Post-Newline / Body) ===", flush=True)
    report["stratified_1k_val_bpb"] = eval_stratified_val_bpb(models, val_mm, tb_table, device=device)

    print("\n=== 1C-ii. Short-to-Mid-Range Copy (D=64, 128, 256, 512) ===", flush=True)
    short_copy: Dict[str, object] = {}
    for name, m in models.items():
        r = eval_repeated_span_copy(m, val_mm, tb_table, distances=[64, 128, 256, 512], n_samples=16, device=device)
        short_copy[name] = r
        s = " | ".join(f"D={d}:{r[str(d)]['copy_bpb']:.3f}({r[str(d)]['copy_gain']:+.3f})" for d in [64, 128, 256, 512])
        print(f"  [ShortCopy {name:12s}] {s}", flush=True)
    report["short_range_copy"] = short_copy

    print("\n=== 1D. Learned Damping Profile Comparison (Static vs Dynamic) ===", flush=True)
    qnm_dyn = models["qnm_dynamic"]
    qnm_stat = models["qnm_static"]
    assert isinstance(qnm_dyn, QNMTransformerLM) and isinstance(qnm_stat, QNMTransformerLM)
    report["gamma_profiles"] = inspect_gamma_profiles(qnm_dyn, qnm_stat, val_mm, device=device)

    report["synthetic_stress_tests"] = run_synthetic_static_vs_dynamic(seed=42, steps=args.synth_steps, device=device)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Static vs Dynamic diagnostic suite to {out_path}", flush=True)


if __name__ == "__main__":
    main()
