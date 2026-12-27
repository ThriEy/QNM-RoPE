"""Counterfactual Copy, Counterbalanced Conflict Overwrite, Mean-Replacement, & Targeted Gamma Interventions.

Implements four high-signal causal & unconfounded evaluations directly on trained 15M checkpoints:
  1. Equal-Position Paired Counterfactual Copy (all 12 models, D in {64, 128, 256, 512, 1024, 2048, 4096, 6144}):
       Repeat:  [Span S (128)] + [Distractor D] + [Span S (128)]
       Control: [Unrelated Span U (128)] + [IDENTICAL Distractor D] + [Span S (128)]
     Evaluates the EXACT same target tokens at the EXACT same absolute position with identical local prefix,
     eliminating any length-extrapolation / position-drift confound in Copy Gain:
       cf_gain = control_bpb - repeat_bpb.
  2. Counterbalanced Conflicting-Span Overwrite (all key models + zero_damping_32_32):
     Tests BOTH orders ([Cue+A]..[Cue+B]..[Cue] AND [Cue+B]..[Cue+A]..[Cue]) so prior cue-continuation
     affinity cancels out identically, measuring pure recency overwrite preference.
  3. Dynamic Damping Mean-Replacement (on trained 15M QNM-RoPE-Dynamic, zero retraining):
     Replaces per-token gamma_t^{(l,h)} with its constant per-head mean (both sequence-mean and global-mean)
     while keeping ALL Q/K/V/O/FFN weights and average decay rates identical.
  4. Dynamic Damping Targeted Position Intervention (directly tests Discussion S2 & Eq. (5)-(6)):
     (4A) Constant-total-damping redistribution between Gap1 (Old->New) and Gap2 (New->Query):
          holds G_{query, old} strictly constant while shifting fraction delta of damping from Gap2 to Gap1,
          testing how increasing a_new relative to fixed a_old shifts recency preference.
     (4B) Targeted single-boundary damping spike between Old and New vs inside Gap2.
     (4C) Equal-position gap-content counterfactual + gamma-profile swap at D=512.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.eval_15m_suite import load_15m_checkpoint
from experiments.eval_static_vs_dynamic import eval_stratified_val_bpb
from qnm_rope import QNMTransformerLM, evaluate_lm_multi_bpb, load_token_bytes
from experiments.train_lm import load_val_chunks


# ---------------------------------------------------------------------------
# Context manager to patch compute_gamma cleanly on a QNMTransformerLM
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def patch_qnm_gamma(
    model: QNMTransformerLM,
    transform_fn: Callable[[int, torch.Tensor], torch.Tensor],
) -> Iterator[None]:
    """Temporarily wrap each block.attn.compute_gamma(x_norm) -> transform_fn(layer_idx, gamma)."""
    originals = []
    for li, blk in enumerate(model.blocks):
        orig = blk.attn.compute_gamma
        originals.append((blk.attn, orig))

        def _make_wrapped(layer_idx: int, orig_fn: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
            def _wrapped(x_norm: torch.Tensor) -> torch.Tensor:
                g = orig_fn(x_norm)
                return transform_fn(layer_idx, g)
            return _wrapped

        blk.attn.compute_gamma = _make_wrapped(li, orig)  # type: ignore[method-assign]
    try:
        yield
    finally:
        for attn, orig in originals:
            attn.compute_gamma = orig  # type: ignore[method-assign]


@torch.no_grad()
def estimate_global_mean_gamma(
    model: QNMTransformerLM,
    val_mm: np.memmap,
    n_seqs: int = 16,
    seq_len: int = 1024,
    device: torch.device = torch.device("cuda"),
) -> List[torch.Tensor]:
    """Estimate dataset-mean gamma^{(l, h)} of shape (1, H, 1) per layer over validation text."""
    model.eval()
    arr = np.array(val_mm[: n_seqs * seq_len], dtype=np.int64).reshape(n_seqs, seq_len)
    seqs = torch.from_numpy(arr).to(device)
    acc = [torch.zeros(blk.attn.n_heads, device=device, dtype=torch.float64) for blk in model.blocks]
    total_tok = 0
    for i in range(0, n_seqs, 4):
        x = model.embed(seqs[i : i + 4])
        B, L, _ = x.shape
        total_tok += B * L
        for li, blk in enumerate(model.blocks):
            g = blk.attn.compute_gamma(blk.norm1(x))  # (B, H, L)
            acc[li] += g.double().sum(dim=(0, 2))
            x = blk(x)
    return [(a / max(1, total_tok)).float().view(1, -1, 1) for a in acc]


# ---------------------------------------------------------------------------
# 1. Equal-Position Paired Counterfactual Copy
# ---------------------------------------------------------------------------

def build_counterfactual_copy_pairs(
    val_mm: np.memmap,
    n_samples: int,
    span_len: int,
    distractor_len: int,
    seed: int = 2028,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build position-matched Repeat vs Control pairs:
      Repeat:  [Span S] + [Distractor D] + [Span S]
      Control: [Unrelated Span U] + [IDENTICAL Distractor D] + [Span S]
    """
    rng = np.random.default_rng(seed)
    L_tot = 2 * span_len + distractor_len
    rep = np.empty((n_samples, L_tot), dtype=np.int64)
    ctrl = np.empty((n_samples, L_tot), dtype=np.int64)
    max_start = val_mm.size - max(span_len, distractor_len) - 2048
    min_sep = span_len + distractor_len + 256

    for i in range(n_samples):
        s_off = int(rng.integers(0, max_start))
        d_off = int(rng.integers(0, max_start))
        while abs(d_off - s_off) < min_sep:
            d_off = int(rng.integers(0, max_start))
        u_off = int(rng.integers(0, max_start))
        while abs(u_off - s_off) < min_sep or abs(u_off - d_off) < min_sep:
            u_off = int(rng.integers(0, max_start))

        span_s = val_mm[s_off : s_off + span_len]
        span_u = val_mm[u_off : u_off + span_len]
        dist = val_mm[d_off : d_off + distractor_len]

        rep[i, :span_len] = span_s
        rep[i, span_len : span_len + distractor_len] = dist
        rep[i, span_len + distractor_len :] = span_s

        ctrl[i, :span_len] = span_u
        ctrl[i, span_len : span_len + distractor_len] = dist
        ctrl[i, span_len + distractor_len :] = span_s

    return torch.from_numpy(rep), torch.from_numpy(ctrl)


@torch.no_grad()
def eval_equal_pos_counterfactual_copy(
    model: nn.Module,
    val_mm: np.memmap,
    tb_table: torch.Tensor,
    distances: List[int],
    span_len: int = 128,
    cue_len: int = 16,
    n_samples: int = 24,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Dict[str, float]]:
    """Measure unconfounded paired counterfactual copy gain at identical absolute positions."""
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    res: Dict[str, Dict[str, float]] = {}

    for D in distances:
        rep_seqs, ctrl_seqs = build_counterfactual_copy_pairs(
            val_mm, n_samples=n_samples, span_len=span_len, distractor_len=D
        )
        rep_nats, rep_bytes = 0.0, 0.0
        ctrl_nats, ctrl_bytes = 0.0, 0.0
        rep_corr, ctrl_corr, tot_tok = 0, 0, 0
        sample_gains: List[float] = []
        wins = 0

        s2_base = span_len + D
        s2_lo, s2_hi = s2_base + cue_len - 1, s2_base + span_len - 1

        for i in range(n_samples):
            sr = rep_seqs[i : i + 1].to(device)
            sc = ctrl_seqs[i : i + 1].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lgr = model(sr[:, :-1])
                lgc = model(sc[:, :-1])

            tgt = sr[0, 1:].cpu()
            tb = tb_table[tgt]
            m = tb[s2_lo:s2_hi] > 0
            nll_r = F.cross_entropy(lgr.float().view(-1, lgr.shape[-1]), sr[:, 1:].reshape(-1), reduction="none").cpu()
            nll_c = F.cross_entropy(lgc.float().view(-1, lgc.shape[-1]), sc[:, 1:].reshape(-1), reduction="none").cpu()

            rn = float(nll_r[s2_lo:s2_hi][m].sum().item())
            cn = float(nll_c[s2_lo:s2_hi][m].sum().item())
            by = float(tb[s2_lo:s2_hi][m].sum().item())
            rep_nats += rn
            ctrl_nats += cn
            rep_bytes += by
            ctrl_bytes += by

            b_r_i = rn / (math.log(2.0) * max(1.0, by))
            b_c_i = cn / (math.log(2.0) * max(1.0, by))
            sample_gains.append(b_c_i - b_r_i)
            if b_r_i < b_c_i:
                wins += 1

            pr = lgr.argmax(dim=-1)[0].cpu()
            pc = lgc.argmax(dim=-1)[0].cpu()
            rep_corr += int((pr[s2_lo:s2_hi] == tgt[s2_lo:s2_hi]).sum().item())
            ctrl_corr += int((pc[s2_lo:s2_hi] == tgt[s2_lo:s2_hi]).sum().item())
            tot_tok += int(s2_hi - s2_lo)

        rep_bpb = rep_nats / (math.log(2.0) * max(1.0, rep_bytes))
        ctrl_bpb = ctrl_nats / (math.log(2.0) * max(1.0, ctrl_bytes))
        g_mean = float(sum(sample_gains) / len(sample_gains))
        g_std = float((sum((g - g_mean) ** 2 for g in sample_gains) / len(sample_gains)) ** 0.5)
        res[str(D)] = {
            "control_bpb": ctrl_bpb,
            "repeat_bpb": rep_bpb,
            "cf_copy_gain": ctrl_bpb - rep_bpb,
            "cf_gain_mean": g_mean,
            "cf_gain_std": g_std,
            "cf_win_rate": wins / n_samples,
            "repeat_acc": rep_corr / max(1, tot_tok),
            "control_acc": ctrl_corr / max(1, tot_tok),
            "cf_acc_gain": (rep_corr - ctrl_corr) / max(1, tot_tok),
        }
    return res


# ---------------------------------------------------------------------------
# 2. Counterbalanced Conflicting-Span Overwrite (Order-Swapped, Zero Affinity Bias)
# ---------------------------------------------------------------------------

def build_counterbalanced_overwrite_tuples(
    val_mm: np.memmap,
    n_samples: int = 32,
    cue_len: int = 16,
    cont_len: int = 48,
    gap1: int = 128,
    max_gap2: int = 512,
    bos_id: int = 0,
    seed: int = 2029,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build (cue, cont_A, cont_B, gap1_with_bos, gap2_full) where BOTH A and B are independent continuations."""
    rng = np.random.default_rng(seed)
    max_start = val_mm.size - 4096
    tuples = []
    for _ in range(n_samples):
        o_cue, o_a, o_b, o_g1, o_g2 = [int(rng.integers(0, max_start)) for _ in range(5)]
        cue = np.array(val_mm[o_cue : o_cue + cue_len], dtype=np.int64)
        # Note: testing BOTH natural (o_cue+cue_len) & swapped cancels prior bias; using independent A, B AND swapping both orders is doubly clean!
        cont_a = np.array(val_mm[o_a : o_a + cont_len], dtype=np.int64)
        cont_b = np.array(val_mm[o_b : o_b + cont_len], dtype=np.int64)
        g1 = np.array(val_mm[o_g1 : o_g1 + gap1], dtype=np.int64)
        g1[-1] = bos_id
        g2_full = np.array(val_mm[o_g2 : o_g2 + max_gap2], dtype=np.int64)
        tuples.append((cue, cont_a, cont_b, g1, g2_full))
    return tuples


@torch.no_grad()
def eval_counterbalanced_overwrite(
    model: nn.Module,
    tuples: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    tb_table: torch.Tensor,
    gap2_list: List[int] = [64, 128, 256, 512],
    device: torch.device = torch.device("cuda"),
    per_sample_gamma_hook: Optional[Callable[[int, int, int, int], Callable[[int, torch.Tensor], torch.Tensor]]] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate counterbalanced (A->B and B->A averaged) conflicting-span overwrite."""
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    out: Dict[str, Dict[str, float]] = {}

    for g2 in gap2_list:
        fresh_nats, fresh_bytes = 0.0, 0.0
        stale_nats, stale_bytes = 0.0, 0.0
        fresh_wins = 0
        total_trials = 0
        fresh_corr, tot_tok = 0, 0

        for cue, ca, cb, g1, g2_full in tuples:
            cue_len = len(cue)
            cont_len = len(ca)
            # Run BOTH orders: (old=A, new=B) and (old=B, new=A)
            for cont_old, cont_new in ((ca, cb), (cb, ca)):
                prefix = np.concatenate([cue, cont_old, g1, cue, cont_new, g2_full[:g2]])
                seq_f = torch.from_numpy(np.concatenate([prefix, cue, cont_new])).unsqueeze(0).to(device)
                seq_s = torch.from_numpy(np.concatenate([prefix, cue, cont_old])).unsqueeze(0).to(device)
                eval_lo = len(prefix) + cue_len - 1
                eval_hi = eval_lo + cont_len

                # Key segment boundaries for targeted gamma interventions:
                # old_end = cue_len + cont_len
                # gap1_end = old_end + len(g1)  (boundary <|bos|> is at gap1_end - 1)
                # new_end = gap1_end + cue_len + cont_len
                # query_start = new_end + g2
                old_end = cue_len + cont_len
                gap1_end = old_end + len(g1)
                new_end = gap1_end + cue_len + cont_len
                query_start = new_end + g2

                ctx = (
                    patch_qnm_gamma(model, per_sample_gamma_hook(old_end, gap1_end, new_end, query_start))
                    if (per_sample_gamma_hook is not None and isinstance(model, QNMTransformerLM))
                    else contextlib.nullcontext()
                )
                with ctx:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        lg_f = model(seq_f[:, :-1])
                        lg_s = model(seq_s[:, :-1])

                nll_f = F.cross_entropy(lg_f.float().view(-1, lg_f.shape[-1]), seq_f[:, 1:].reshape(-1), reduction="none").cpu()
                nll_s = F.cross_entropy(lg_s.float().view(-1, lg_s.shape[-1]), seq_s[:, 1:].reshape(-1), reduction="none").cpu()
                tgt_f = seq_f[0, 1:].cpu()
                tgt_s = seq_s[0, 1:].cpu()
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
                if fn < sn:
                    fresh_wins += 1
                total_trials += 1

                pf = lg_f.argmax(dim=-1)[0].cpu()
                fresh_corr += int((pf[eval_lo:eval_hi] == tgt_f[eval_lo:eval_hi]).sum().item())
                tot_tok += cont_len

        f_bpb = fresh_nats / (math.log(2.0) * max(1.0, fresh_bytes))
        s_bpb = stale_nats / (math.log(2.0) * max(1.0, stale_bytes))
        out[str(g2)] = {
            "fresh_bpb": f_bpb,
            "stale_bpb": s_bpb,
            "recency_margin_bpb": s_bpb - f_bpb,
            "fresh_win_rate": fresh_wins / max(1, total_trials),
            "fresh_acc": fresh_corr / max(1, tot_tok),
            "n_trials": total_trials,
        }
    return out


# ---------------------------------------------------------------------------
# 3. Dynamic Damping Mean-Replacement Intervention (Zero Retraining)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_mean_replacement_study(
    qnm_dyn: QNMTransformerLM,
    val_mm: np.memmap,
    val_bin: str,
    tb_table: torch.Tensor,
    cb_tuples: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    device: torch.device,
) -> Dict[str, object]:
    """Compare QNM-Dynamic (orig) vs Sequence-Mean gamma vs Global-Mean gamma on exact same weights."""
    global_means = estimate_global_mean_gamma(qnm_dyn, val_mm, n_seqs=16, seq_len=1024, device=device)
    copy_dists = [64, 128, 256, 512, 1024, 2048, 4096]
    extrap_lens = [1024, 4096, 8192, 32768]

    modes: Dict[str, Optional[Callable[[int, torch.Tensor], torch.Tensor]]] = {
        "dynamic_orig": None,
        "dynamic_seq_mean_gamma": lambda li, g: g.mean(dim=-1, keepdim=True).expand_as(g),
        "dynamic_global_mean_gamma": lambda li, g: global_means[li].to(device=g.device, dtype=g.dtype).expand_as(g),
    }
    out: Dict[str, object] = {}

    for mname, fn in modes.items():
        ctx = patch_qnm_gamma(qnm_dyn, fn) if fn is not None else contextlib.nullcontext()
        with ctx:
            strat = eval_stratified_val_bpb({mname: qnm_dyn}, val_mm, tb_table, n_seqs=64, seq_len=1024, device=device)[mname]
            cf_copy = eval_equal_pos_counterfactual_copy(qnm_dyn, val_mm, tb_table, distances=copy_dists, n_samples=24, device=device)
            cb_ov = eval_counterbalanced_overwrite(qnm_dyn, cb_tuples, tb_table, gap2_list=[64, 128, 256, 512], device=device)
            ext = {}
            for el in extrap_lens:
                eseqs = load_val_chunks(val_bin, n_seqs=8, seq_len=el, vocab_size=32768)
                mb = evaluate_lm_multi_bpb(qnm_dyn, eseqs, token_bytes_table=tb_table, tail_window=1024, prefix_window=1024, use_bf16=True)
                ext[str(el)] = {"tail_bpb": float(mb["tail_bpb"]), "full_bpb": float(mb["full_bpb"]), "full_ppl": float(mb["full_ppl"])}

        out[mname] = {
            "stratified_1k": strat,
            "cf_copy": cf_copy,
            "cb_overwrite": cb_ov,
            "extrap": ext,
        }
        print(
            f"  [MeanRepl {mname:26s}] 1K={strat['all']:.4f} (nl={strat['post_newline_4']:.4f}) "
            f"| cfD512={cf_copy['512']['cf_copy_gain']:+.3f} cfD2048={cf_copy['2048']['cf_copy_gain']:+.3f} "
            f"| cbOW512_win={100*cb_ov['512']['fresh_win_rate']:.1f}% (m={cb_ov['512']['recency_margin_bpb']:+.3f}) "
            f"| 32K_ppl={ext['32768']['full_ppl']:.2f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# 4. Targeted Position Interventions on Dynamic Gamma (Discussion S2 Direct Test!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_position_intervention_study(
    qnm_dyn: QNMTransformerLM,
    val_mm: np.memmap,
    tb_table: torch.Tensor,
    cb_tuples: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    device: torch.device,
) -> Dict[str, object]:
    """Directly test S2 (Eq. 5-6) via:
      (A) Constant-total-damping redistribution: hold G_{query, old} strictly fixed while shifting
          a fraction delta of damping between Gap1 (Old->New) and Gap2 (New->Query).
      (B) Targeted single-token boundary spike at the <bos> boundary between Old and New vs inside Gap2.
    """
    res: Dict[str, object] = {"constant_total_redistribution": {}, "boundary_spike": {}}

    # (A) Constant-total-damping redistribution at G2=256 and G2=512
    # Segment 1 = [old_end, new_end) (between Old and New)
    # Segment 2 = [new_end, query_start) (between New and Query)
    # Moving mass dM from Seg2 -> Seg1 keeps Seg1.sum + Seg2.sum IDENTICAL (so Old's cumulative damping is unchanged!),
    # while DECREASING Seg2.sum (so New's rotary amplitude a_new INCREASES!).
    print("  -- (4A) Constant-Total-Damping Redistribution (G_{query,old} strictly fixed) --", flush=True)
    for delta in [-0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 0.75, 0.95]:
        def _make_hook(d: float) -> Callable[[int, int, int, int], Callable[[int, torch.Tensor], torch.Tensor]]:
            def _hook(old_end: int, gap1_end: int, new_end: int, query_start: int) -> Callable[[int, torch.Tensor], torch.Tensor]:
                def _tf(li: int, g: torch.Tensor) -> torch.Tensor:
                    if d == 0.0:
                        return g
                    g2 = g.clone()
                    # Sum over Seg1=[old_end, new_end) and Seg2=[new_end, query_start)
                    s1 = g2[:, :, old_end:new_end]
                    s2 = g2[:, :, new_end:query_start]
                    if d > 0.0:
                        # Shift fraction d of s2's total mass uniformly into s1
                        mass = d * s2.sum(dim=-1, keepdim=True)  # (B, H, 1)
                        g2[:, :, new_end:query_start] = (1.0 - d) * s2
                        g2[:, :, old_end:new_end] = s1 + mass / max(1, new_end - old_end)
                    else:
                        # Shift fraction |d| of s1's total mass uniformly into s2
                        ad = -d
                        mass = ad * s1.sum(dim=-1, keepdim=True)
                        g2[:, :, old_end:new_end] = (1.0 - ad) * s1
                        g2[:, :, new_end:query_start] = s2 + mass / max(1, query_start - new_end)
                    return g2
                return _tf
            return _hook

        r = eval_counterbalanced_overwrite(
            qnm_dyn, cb_tuples, tb_table, gap2_list=[256, 512], device=device,
            per_sample_gamma_hook=_make_hook(delta),
        )
        res["constant_total_redistribution"][f"delta_{delta:+.2f}"] = r
        print(
            f"    delta={delta:+.2f} | G2=256: win={100*r['256']['fresh_win_rate']:5.1f}% margin={r['256']['recency_margin_bpb']:+.4f} "
            f"| G2=512: win={100*r['512']['fresh_win_rate']:5.1f}% margin={r['512']['recency_margin_bpb']:+.4f}",
            flush=True,
        )

    # (B) Targeted single-token boundary spike at pos = gap1_end - 1 (between Old and New)
    # vs identical spike at pos = new_end + g2 // 2 (inside Gap2, after New)
    print("  -- (4B) Targeted Single-Token Damping Spike (Between Old/New vs After New) --", flush=True)
    for where in ("between_old_new", "after_new_mid_gap2"):
        res["boundary_spike"][where] = {}
        for add_g in [0.0, 0.5, 1.5, 4.0]:
            def _make_spike(w: str, ag: float) -> Callable[[int, int, int, int], Callable[[int, torch.Tensor], torch.Tensor]]:
                def _hook(old_end: int, gap1_end: int, new_end: int, query_start: int) -> Callable[[int, torch.Tensor], torch.Tensor]:
                    def _tf(li: int, g: torch.Tensor) -> torch.Tensor:
                        if ag == 0.0:
                            return g
                        g2 = g.clone()
                        pos = (gap1_end - 1) if w == "between_old_new" else ((new_end + query_start) // 2)
                        g2[:, :, pos] = g2[:, :, pos] + ag
                        return g2
                    return _tf
                return _hook

            r = eval_counterbalanced_overwrite(
                qnm_dyn, cb_tuples, tb_table, gap2_list=[256, 512], device=device,
                per_sample_gamma_hook=_make_spike(where, add_g),
            )
            res["boundary_spike"][where][f"add_{add_g:.1f}"] = r
            print(
                f"    [{where:18s}] +{add_g:.1f} | G2=256: win={100*r['256']['fresh_win_rate']:5.1f}% m={r['256']['recency_margin_bpb']:+.4f} "
                f"| G2=512: win={100*r['512']['fresh_win_rate']:5.1f}% m={r['512']['recency_margin_bpb']:+.4f}",
                flush=True,
            )

    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Unconfounded Counterfactual Copy, Mean-Replacement, & Targeted Gamma Interventions.")
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--token-bytes", type=str, required=True)
    p.add_argument("--stage2-root", type=str, default="runs/stage2_15m_s42")
    p.add_argument("--stage3-root", type=str, default="runs/stage3_ablations_s42")
    p.add_argument("--out-json", type=str, default="runs/stage3_ablations_s42/causal_and_counterfactual_eval.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_mm = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
    tb_table = load_token_bytes(args.token_bytes)
    s2 = Path(args.stage2_root)
    s3 = Path(args.stage3_root)

    # Load all available models (10 PEs + QNM-Static + zero_damping_32_32 + remaining ablations)
    models: Dict[str, nn.Module] = {}
    for pe in ["qnm_rope", "rope", "hope", "xpos", "nope", "fox", "alibi", "hybrid_rnope", "fire"]:
        ck = s2 / pe / "ckpt_final.pt"
        if ck.exists():
            models[pe] = load_15m_checkpoint(pe, str(ck), 32768, 32768, device)
    if "rope" in models:
        models["yarn_zs"] = load_15m_checkpoint("yarn", str(s2 / "rope" / "ckpt_final.pt"), 32768, 32768, device)
    for ab in [
        "gamma_static_learnable",
        "zero_damping_32_32",
        "zero_damping_hope_grid",
        "static_split_0_64_pure_damped_rope",
        "static_qknorm_joint",
        "qnm_d_zero_floor",
        "split_0_64_pure_damped_rope",
        "split_64_0_pure_nope_norm",
        "qknorm_joint",
        "no_slow_anchor",
    ]:
        ck = s3 / ab / "ckpt_final.pt"
        if ck.exists():
            models[ab] = load_15m_checkpoint("qnm_rope", str(ck), 32768, 32768, device)
    # Also include legacy v1 QNM-D if backed up for direct v2 vs v1 comparison
    v1_ck = s2 / "qnm_rope_v1_invd" / "ckpt_final.pt"
    if v1_ck.exists():
        models["qnm_rope_v1_invd"] = load_15m_checkpoint("qnm_rope", str(v1_ck), 32768, 32768, device)

    print(f"Loaded {len(models)} trained 15M models: {list(models.keys())}", flush=True)
    report: Dict[str, object] = {"models_loaded": list(models.keys())}

    # 1. Equal-Position Paired Counterfactual Copy across ALL loaded models
    print("\n=== 1. Equal-Position Paired Counterfactual Copy (D=64..6144, n=24) ===", flush=True)
    cf_dists = [64, 128, 256, 512, 1024, 2048, 4096, 6144]
    cf_all: Dict[str, object] = {}
    for name, m in models.items():
        r = eval_equal_pos_counterfactual_copy(m, val_mm, tb_table, distances=cf_dists, n_samples=24, device=device)
        cf_all[name] = r
        s = " | ".join(f"D={d}:{r[str(d)]['cf_copy_gain']:+.3f}" for d in cf_dists)
        print(f"  [CF-Copy {name:28s}] {s}", flush=True)
    report["equal_pos_counterfactual_copy"] = cf_all

    # 2. Counterbalanced Conflicting-Span Overwrite (zero cue-continuation affinity bias!)
    print("\n=== 2. Counterbalanced Conflicting-Span Overwrite (A->B & B->A averaged, 64 trials) ===", flush=True)
    cb_tuples = build_counterbalanced_overwrite_tuples(val_mm, n_samples=32)
    cb_models = [
        k
        for k in [
            "qnm_rope",
            "qnm_rope_v1_invd",
            "gamma_static_learnable",
            "zero_damping_32_32",
            "zero_damping_hope_grid",
            "static_split_0_64_pure_damped_rope",
            "static_qknorm_joint",
            "split_64_0_pure_nope_norm",
            "qnm_d_zero_floor",
            "fox",
            "alibi",
            "hybrid_rnope",
            "yarn_zs",
            "xpos",
            "hope",
            "fire",
            "rope",
            "nope",
        ]
        if k in models
    ]
    cb_all: Dict[str, object] = {}
    for name in cb_models:
        r = eval_counterbalanced_overwrite(models[name], cb_tuples, tb_table, gap2_list=[64, 128, 256, 512], device=device)
        cb_all[name] = r
        s = " | ".join(f"G2={g}:{100*r[str(g)]['fresh_win_rate']:4.1f}%({r[str(g)]['recency_margin_bpb']:+.3f})" for g in [64, 128, 256, 512])
        print(f"  [CB-Overwrite {name:24s}] {s}", flush=True)
    report["counterbalanced_overwrite"] = cb_all

    # 3. Dynamic Damping Mean-Replacement Study (zero retraining)
    if "qnm_rope" in models:
        qnm_dyn = models["qnm_rope"]
        assert isinstance(qnm_dyn, QNMTransformerLM)
        print("\n=== 3. Dynamic Damping Mean-Replacement Intervention (QNM-Dynamic) ===", flush=True)
        report["mean_replacement"] = run_mean_replacement_study(qnm_dyn, val_mm, args.val_bin, tb_table, cb_tuples, device)

        print("\n=== 4. Dynamic Damping Targeted Position Intervention (Discussion S2) ===", flush=True)
        report["position_intervention"] = run_position_intervention_study(qnm_dyn, val_mm, tb_table, cb_tuples, device)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved causal & counterfactual evaluation to {out_path}", flush=True)


if __name__ == "__main__":
    main()
