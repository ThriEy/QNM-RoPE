"""Multi-BPB Long-Context Extrapolation Metrics & QNM-RoPE Mechanism / Division-of-Labor Diagnostics."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import QNMTransformerLM

DEFAULT_POSITION_BUCKETS: Tuple[Tuple[int, int], ...] = (
    (0, 1024),
    (1024, 2048),
    (2048, 4096),
    (4096, 8192),
    (8192, 16384),
    (16384, 32768),
)


def load_token_bytes(path: str) -> torch.Tensor:
    """Load per-token UTF-8 byte length table from a .npy file as a 1D FP32 CPU tensor."""
    arr = np.load(path)
    return torch.from_numpy(np.asarray(arr, dtype=np.float32))


def _window_bpb(
    nll_slice: torch.Tensor,
    byte_slice: Optional[torch.Tensor],
    inv_ln2_bpt: float,
) -> float:
    if byte_slice is None:
        return float(nll_slice.mean().item()) * inv_ln2_bpt
    valid = byte_slice > 0
    denom_bytes = float(byte_slice[valid].sum().item())
    if denom_bytes <= 0.0:
        return float(nll_slice.mean().item()) * inv_ln2_bpt
    num_nats = float(nll_slice[valid].sum().item())
    return num_nats / (math.log(2.0) * denom_bytes)


def compute_multi_bpb(
    token_nll: torch.Tensor,
    bytes_per_token: float = 1.0,
    token_bytes: Optional[torch.Tensor] = None,
    tail_window: int = 1024,
    prefix_window: int = 1024,
    buckets: Tuple[Tuple[int, int], ...] = DEFAULT_POSITION_BUCKETS,
) -> Dict[str, object]:
    """Compute a comprehensive suite of long-context BPB / PPL extrapolation metrics.

    Args:
        token_nll: (B, T) per-token negative log-likelihood (nats) for positions 0..T-1
        bytes_per_token: fallback scalar UTF-8 bytes per token (used if `token_bytes` is None)
        token_bytes: optional (B, T) exact per-token UTF-8 byte counts (0-byte specials excluded)
        tail_window: trailing window size for `tail_bpb` (gold-standard extrapolation metric)
        prefix_window: initial in-distribution anchor window for `prefix_bpb`
        buckets: logarithmic position ranges for fine-grained BPB vs. distance profiles

    Returns:
        Dictionary with:
          - full_bpb, full_ppl
          - prefix_bpb (positions [0, prefix_window))
          - tail_bpb   (positions [T - tail_window, T))
          - delta_bpb  (tail_bpb - prefix_bpb; <= 0 indicates zero-shot extrapolation gain)
          - bucket_bpb ({ "0-1024": ..., "1024-2048": ..., ... })
    """
    if token_nll.ndim == 1:
        token_nll = token_nll.unsqueeze(0)
    nll = token_nll.float()
    tb = None
    if token_bytes is not None:
        tb = token_bytes.unsqueeze(0) if token_bytes.ndim == 1 else token_bytes
        tb = tb.to(device=nll.device, dtype=torch.float32)

    T = int(nll.shape[1])
    inv_ln2_bpt = 1.0 / (math.log(2.0) * max(1e-8, float(bytes_per_token)))

    full_nll = float(nll.mean().item())
    full_bpb = _window_bpb(nll, tb, inv_ln2_bpt)
    full_ppl = float(math.exp(min(full_nll, 80.0)))

    pref_len = min(T, int(prefix_window))
    tail_len = min(T, int(tail_window))
    prefix_bpb = _window_bpb(nll[:, :pref_len], None if tb is None else tb[:, :pref_len], inv_ln2_bpt)
    tail_bpb = _window_bpb(nll[:, T - tail_len :], None if tb is None else tb[:, T - tail_len :], inv_ln2_bpt)
    delta_bpb = tail_bpb - prefix_bpb

    bucket_bpb: Dict[str, float] = {}
    for lo, hi in buckets:
        if lo >= T:
            break
        hi_eff = min(hi, T)
        if hi_eff > lo:
            bucket_bpb[f"{lo}-{hi}"] = _window_bpb(
                nll[:, lo:hi_eff],
                None if tb is None else tb[:, lo:hi_eff],
                inv_ln2_bpt,
            )

    return {
        "seq_len": T + 1,
        "full_bpb": full_bpb,
        "full_ppl": full_ppl,
        "prefix_bpb": prefix_bpb,
        "tail_bpb": tail_bpb,
        "delta_bpb": delta_bpb,
        "bucket_bpb": bucket_bpb,
    }


@torch.no_grad()
def evaluate_lm_multi_bpb(
    model: nn.Module,
    sequences: torch.Tensor,
    bytes_per_token: float = 1.0,
    token_bytes_table: Optional[torch.Tensor] = None,
    tail_window: int = 1024,
    prefix_window: int = 1024,
    use_bf16: bool = False,
    lm_head_chunk: int = 2048,
) -> Dict[str, object]:
    """Run causal LM evaluation on (N, L) token sequences and return multi-BPB metrics.

    Chunks the final lm_head projection + cross-entropy along sequence length when
    `model` exposes `(embed, blocks, final_norm, lm_head)` so 32K+ evaluation stays
    under ~1 GB VRAM even with vocab_size=32768.
    """
    model.eval()
    nll_list: List[torch.Tensor] = []
    byte_list: List[torch.Tensor] = []
    device = next(model.parameters()).device
    has_decomposed = all(hasattr(model, a) for a in ("embed", "blocks", "final_norm", "lm_head"))

    for i in range(sequences.shape[0]):
        seq = sequences[i : i + 1].to(device)
        inp, tgt = seq[:, :-1], seq[:, 1:]
        T = int(tgt.shape[1])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            if has_decomposed and T > lm_head_chunk:
                x = model.embed(inp)
                for block in model.blocks:
                    x = block(x)
                hidden = model.final_norm(x)
                cap = getattr(getattr(model, "cfg", None), "logit_softcap", None)
                nll_parts: List[torch.Tensor] = []
                for t0 in range(0, T, lm_head_chunk):
                    t1 = min(t0 + lm_head_chunk, T)
                    lg = model.lm_head(hidden[:, t0:t1, :])
                    if cap is not None:
                        c_val = float(cap)
                        lg = c_val * torch.tanh(lg / c_val)
                    nll_c = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), tgt[:, t0:t1].reshape(-1), reduction="none")
                    nll_parts.append(nll_c.cpu())
                nll = torch.cat(nll_parts, dim=0)
            else:
                logits = model(inp)
                nll = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").cpu()
        nll_list.append(nll.view(1, -1))
        if token_bytes_table is not None:
            byte_list.append(token_bytes_table[tgt.cpu()])
    all_nll = torch.cat(nll_list, dim=0)
    all_bytes = torch.cat(byte_list, dim=0) if byte_list else None
    return compute_multi_bpb(
        all_nll,
        bytes_per_token=bytes_per_token,
        token_bytes=all_bytes,
        tail_window=tail_window,
        prefix_window=prefix_window,
    )


@torch.no_grad()
def extract_gamma_profile(
    model: QNMTransformerLM,
    input_ids: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Extract per-layer, per-head token-level damping rates gamma_t and effective half-lives."""
    model.eval()
    x = model.embed(input_ids)
    gammas: List[torch.Tensor] = []
    for block in model.blocks:
        x_norm = block.norm1(x)
        g = block.attn.compute_gamma(x_norm).detach().cpu()  # (B, H, L)
        gammas.append(g)
        x = x + block.attn(x_norm)
        x = x + block.ffn(block.norm2(x))

    gamma_tokens = torch.stack(gammas, dim=0)  # (n_layers, B, H, L)
    gamma_mean = gamma_tokens.mean(dim=(1, 3))  # (n_layers, H)
    half_life = math.log(2.0) / gamma_mean.clamp(min=1e-6)
    return {
        "gamma_tokens": gamma_tokens,
        "gamma_mean": gamma_mean,
        "half_life": half_life,
    }


@torch.no_grad()
def run_subspace_intervention(
    model: QNMTransformerLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> Dict[str, float]:
    """Causal knock-out study separating V_sem and V_loc functional roles."""
    model.eval()
    results: Dict[str, float] = {}
    valid = targets != ignore_index
    n_valid = max(1, int(valid.sum().item()))

    for mode_name, override in (
        ("full", None),
        ("zero_loc", "zero_loc"),
        ("zero_sem", "zero_sem"),
        ("shuffle_loc", "shuffle_loc"),
    ):
        logits = model(input_ids, ablate_override=override)
        loss = F.cross_entropy(
            logits.float().view(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=ignore_index,
        )
        preds = logits.argmax(dim=-1)
        acc = float((preds[valid] == targets[valid]).float().sum().item()) / n_valid
        results[f"{mode_name}_loss"] = float(loss.item())
        results[f"{mode_name}_acc"] = acc

    results["delta_loss_zero_loc"] = results["zero_loc_loss"] - results["full_loss"]
    results["delta_loss_zero_sem"] = results["zero_sem_loss"] - results["full_loss"]
    results["delta_loss_shuffle_loc"] = results["shuffle_loc_loss"] - results["full_loss"]
    return results
