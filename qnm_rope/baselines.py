"""Unified 10-Model PE Baseline Family sharing the exact same Transformer backbone.

Supported `pe_type` values in `build_lm(cfg)`:
  1. "qnm_rope"     : QNM-RoPE (Ours)
  2. "rope"         : Standard Rotary Position Embedding (Su et al., 2021/2024)
  3. "nope"         : No Positional Encoding (Kazemnejad et al., NeurIPS 2023)
  4. "alibi"        : Attention with Linear Biases (Press et al., ICLR 2022)
  5. "yarn"         : YaRN NTK-by-parts RoPE (Peng et al., ICLR 2024)
  6. "fox"          : Forgetting Transformer Attention (Lin et al., ICLR 2025)
  7. "hybrid_rnope" : SWAN-style Hybrid Local SWA-RoPE + Global NoPE layers
  8. "hope"         : High-frequency RoPE without long-term decay (ACL 2025)
  9. "xpos"         : Extrapolatable Position Embedding (Sun et al., ACL 2023, torchscale)
 10. "fire"         : Functional Interpolation for Relative Positions (Li et al., ICLR 2024)

All attention modules support memory-safe tiled evaluation up to 32K+ context length
without materializing O(L^2) attention matrices on GPU.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import QNMTransformerConfig, QNMTransformerLM, RoPETransformerLM
from .primitives import RMSNorm, RoPE, SwiGLU


SUPPORTED_PE_TYPES = (
    "qnm_rope",
    "rope",
    "nope",
    "alibi",
    "yarn",
    "fox",
    "hybrid_rnope",
    "hope",
    "xpos",
    "fire",
)


def _alibi_slopes(n_heads: int) -> torch.Tensor:
    """Exact geometric head slopes from Press et al. (ICLR 2022)."""
    def get_pow2_slopes(n: int):
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * (ratio ** i) for i in range(n)]

    if math.log2(n_heads).is_integer():
        slopes = get_pow2_slopes(n_heads)
    else:
        closest_pow2 = 2 ** math.floor(math.log2(n_heads))
        slopes = get_pow2_slopes(closest_pow2)
        extra = get_pow2_slopes(2 * closest_pow2)[0::2][: n_heads - closest_pow2]
        slopes = slopes + extra
    return torch.tensor(slopes, dtype=torch.float32)


def _tiled_biased_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    bias_type: str,
    slopes: Optional[torch.Tensor] = None,
    cum_decay: Optional[torch.Tensor] = None,
    window: Optional[int] = None,
    fire_bias_fn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.dtype], torch.Tensor]] = None,
    q_tile: int = 512,
) -> torch.Tensor:
    """Memory-safe query-tiled causal attention for ALiBi, FoX, SWA, and FIRE up to 32K+ tokens."""
    orig_dtype = q.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    B, H, L, d_v = v.shape

    if L <= q_tile or q.requires_grad:
        # Fast fused SDPA path on CUDA BF16/FP16 when L <= 2048 (3x faster than manual softmax)
        if q.is_cuda and orig_dtype in (torch.bfloat16, torch.float16) and L <= 2048:
            q_idx = torch.arange(L, device=q.device).unsqueeze(1)
            k_idx = torch.arange(L, device=q.device).unsqueeze(0)
            causal_mask = k_idx > q_idx
            if bias_type == "swa":
                assert window is not None
                causal_mask = causal_mask | ((q_idx - k_idx) >= window)
                attn_mask = ~causal_mask  # True = keep for PyTorch bool SDPA mask
            else:
                if bias_type == "alibi":
                    assert slopes is not None
                    dist = (q_idx - k_idx).clamp(min=0).float()
                    bias = -slopes.to(device=q.device, dtype=torch.float32).view(1, H, 1, 1) * dist.view(1, 1, L, L)
                elif bias_type == "fox":
                    assert cum_decay is not None
                    cf = cum_decay.float()
                    bias = -(cf.unsqueeze(-1) - cf.unsqueeze(-2)).clamp(min=0.0)
                elif bias_type == "fire":
                    assert fire_bias_fn is not None
                    bias = fire_bias_fn(q_idx, k_idx, torch.float32)
                else:
                    raise ValueError(f"Unknown bias_type: {bias_type}")
                attn_mask = bias.masked_fill(causal_mask, float("-inf")).to(orig_dtype)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=scale)

        with torch.amp.autocast("cuda", enabled=False):
            qf = q.to(compute_dtype)
            kf = k.to(compute_dtype)
            vf = v.to(compute_dtype)
            logits = torch.matmul(qf, kf.transpose(-1, -2)) * scale
            q_idx = torch.arange(L, device=q.device).unsqueeze(1)
            k_idx = torch.arange(L, device=q.device).unsqueeze(0)
            causal_mask = k_idx > q_idx

            if bias_type == "alibi":
                assert slopes is not None
                dist = (q_idx - k_idx).clamp(min=0).to(compute_dtype)
                logits = logits - slopes.to(device=q.device, dtype=compute_dtype).view(1, H, 1, 1) * dist.view(1, 1, L, L)
            elif bias_type == "fox":
                assert cum_decay is not None
                cf = cum_decay.to(compute_dtype)
                diff = (cf.unsqueeze(-1) - cf.unsqueeze(-2)).clamp(min=0.0)
                logits = logits - diff
            elif bias_type == "swa":
                assert window is not None
                causal_mask = causal_mask | ((q_idx - k_idx) >= window)
            elif bias_type == "fire":
                assert fire_bias_fn is not None
                logits = logits + fire_bias_fn(q_idx, k_idx, compute_dtype)

            logits = logits.masked_fill(causal_mask, float("-inf"))
            attn = F.softmax(logits, dim=-1)
            out = torch.matmul(attn, vf)
        return out.to(orig_dtype)

    out = torch.empty((B, H, L, d_v), dtype=orig_dtype, device=q.device)
    with torch.amp.autocast("cuda", enabled=False):
        kf_all = k.to(compute_dtype)
        vf_all = v.to(compute_dtype)
        cf_all = cum_decay.to(compute_dtype) if cum_decay is not None else None
        slopes_d = slopes.to(device=q.device, dtype=compute_dtype).view(1, H, 1, 1) if slopes is not None else None

        for q0 in range(0, L, q_tile):
            q1 = min(q0 + q_tile, L)
            k_start = max(0, q0 - window + 1) if (bias_type == "swa" and window is not None) else 0
            k_end = q1

            qf = q[:, :, q0:q1].to(compute_dtype)
            kf = kf_all[:, :, k_start:k_end]
            vf = vf_all[:, :, k_start:k_end]

            logits = torch.matmul(qf, kf.transpose(-1, -2)) * scale
            q_idx = torch.arange(q0, q1, device=q.device).unsqueeze(1)
            k_idx = torch.arange(k_start, k_end, device=q.device).unsqueeze(0)
            mask = k_idx > q_idx

            if bias_type == "alibi":
                assert slopes_d is not None
                dist = (q_idx - k_idx).clamp(min=0).to(compute_dtype)
                logits = logits - slopes_d * dist.view(1, 1, q1 - q0, k_end - k_start)
            elif bias_type == "fox":
                assert cf_all is not None
                diff = (cf_all[:, :, q0:q1].unsqueeze(-1) - cf_all[:, :, k_start:k_end].unsqueeze(-2)).clamp(min=0.0)
                logits = logits - diff
            elif bias_type == "swa":
                assert window is not None
                mask = mask | ((q_idx - k_idx) >= window)
            elif bias_type == "fire":
                assert fire_bias_fn is not None
                logits = logits + fire_bias_fn(q_idx, k_idx, compute_dtype)

            logits = logits.masked_fill(mask, float("-inf"))
            attn = F.softmax(logits, dim=-1)
            out[:, :, q0:q1] = torch.matmul(attn, vf).to(orig_dtype)
    return out


class YaRNRoPE(nn.Module):
    """YaRN (NTK-by-parts) Rotary Positional Embedding with dynamic scale extrapolation (Peng et al., ICLR 2024)."""

    def __init__(
        self,
        head_dim: int,
        orig_max_seq_len: int = 1024,
        theta: float = 10000.0,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"YaRNRoPE requires even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.orig_max_seq_len = int(orig_max_seq_len)
        self.theta = float(theta)
        self.beta_fast = float(beta_fast)
        self.beta_slow = float(beta_slow)
        base_inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("base_inv_freq", base_inv, persistent=False)

    def _inv_freq_and_mscale(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, float]:
        if seq_len <= self.orig_max_seq_len:
            return self.base_inv_freq.to(device=device, dtype=dtype), 1.0

        scale = float(seq_len) / float(self.orig_max_seq_len)
        dim = self.head_dim

        def find_correction_dim(num_rotations: float) -> float:
            return (dim * math.log(self.orig_max_seq_len / (num_rotations * 2.0 * math.pi))) / (
                2.0 * math.log(self.theta)
            )

        low = max(math.floor(find_correction_dim(self.beta_fast)), 0)
        high = min(math.ceil(find_correction_dim(self.beta_slow)), dim // 2 - 1)
        if low == high:
            high += 0.001

        idx = torch.arange(0, dim // 2, device=device, dtype=dtype)
        ramp = ((idx - low) / (high - low)).clamp(0.0, 1.0)
        base = self.base_inv_freq.to(device=device, dtype=dtype)
        inv_freq = base * (1.0 - ramp) + (base / scale) * ramp
        mscale = 0.1 * math.log(scale) + 1.0
        return inv_freq, mscale

    def forward(self, x: torch.Tensor, offset: int = 0, total_len: Optional[int] = None) -> Tuple[torch.Tensor, float]:
        L = x.shape[2]
        eff_len = max(offset + L, total_len or 0)
        t_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        inv_freq, mscale = self._inv_freq_and_mscale(eff_len, device=x.device, dtype=t_dtype)
        pos = torch.arange(offset, offset + L, device=x.device, dtype=t_dtype)
        freqs = torch.outer(pos, inv_freq)
        cos = (torch.cos(freqs) * mscale).view(1, 1, L, -1).to(x.dtype)
        sin = (torch.sin(freqs) * mscale).view(1, 1, L, -1).to(x.dtype)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2), mscale


class NoPEAttention(nn.Module):
    """No Positional Encoding (Kazemnejad et al., NeurIPS 2023) with QK-Norm & Flash/SDPA."""

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_v, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.d_v, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        B, L, D = x_norm.shape
        q = self.q_norm(self.q_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2))
        k = self.k_norm(self.k_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2))
        v = self.v_proj(x_norm).view(B, L, self.n_heads, self.d_v).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D))


class ALiBiAttention(nn.Module):
    """Attention with Linear Biases (Press et al., ICLR 2022) with QK-Norm."""

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v
        self.scale = 1.0 / math.sqrt(cfg.d_k)
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_v, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.d_v, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)
        self.register_buffer("slopes", _alibi_slopes(cfg.n_heads), persistent=True)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        B, L, D = x_norm.shape
        q = self.q_norm(self.q_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2))
        k = self.k_norm(self.k_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2))
        v = self.v_proj(x_norm).view(B, L, self.n_heads, self.d_v).transpose(1, 2)
        out = _tiled_biased_causal_attention(q, k, v, self.scale, bias_type="alibi", slopes=self.slopes)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D))


class YaRNAttention(nn.Module):
    """YaRN NTK-by-parts RoPE Attention (Peng et al., ICLR 2024) with QK-Norm & Flash/SDPA."""

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_v, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.d_v, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)
        self.yarn = YaRNRoPE(
            cfg.d_k,
            orig_max_seq_len=cfg.yarn_orig_max_seq_len,
            theta=cfg.rope_theta,
            beta_fast=cfg.yarn_beta_fast,
            beta_slow=cfg.yarn_beta_slow,
        )

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        B, L, D = x_norm.shape
        q = self.q_norm(self.q_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2))
        k = self.k_norm(self.k_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2))
        v = self.v_proj(x_norm).view(B, L, self.n_heads, self.d_v).transpose(1, 2)
        q, _ = self.yarn(q, offset=0, total_len=L)
        k, _ = self.yarn(k, offset=0, total_len=L)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D))


class FoXAttention(nn.Module):
    """Forgetting Transformer Attention (Lin et al., ICLR 2025): Softmax Attention with data-dependent forget gate."""

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v
        self.scale = 1.0 / math.sqrt(cfg.d_k)
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_v, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.d_v, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)

        self.forget_proj = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        nn.init.zeros_(self.forget_proj.weight)
        nn.init.constant_(self.forget_proj.bias, cfg.fox_bias_init)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        B, L, D = x_norm.shape
        q = self.q_norm(self.q_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2))
        k = self.k_norm(self.k_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2))
        v = self.v_proj(x_norm).view(B, L, self.n_heads, self.d_v).transpose(1, 2)

        with torch.amp.autocast("cuda", enabled=False):
            gate_logits = self.forget_proj(x_norm).float().transpose(1, 2)
            neg_log_f = F.softplus(-gate_logits)
            cum_decay = torch.cumsum(neg_log_f, dim=-1)

        out = _tiled_biased_causal_attention(q, k, v, self.scale, bias_type="fox", cum_decay=cum_decay)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D))


class SlidingWindowRoPEAttention(nn.Module):
    """Local Sliding-Window RoPE Attention used in SWAN-style Hybrid RNoPE layers."""

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v
        self.scale = 1.0 / math.sqrt(cfg.d_k)
        self.window = int(cfg.swa_window)
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_v, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.d_v, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)
        self.rope = RoPE(cfg.d_k, max_seq_len=cfg.max_seq_len, theta=cfg.rope_theta)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        B, L, D = x_norm.shape
        q = self.rope(self.q_norm(self.q_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2)))
        k = self.rope(self.k_norm(self.k_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2)))
        v = self.v_proj(x_norm).view(B, L, self.n_heads, self.d_v).transpose(1, 2)
        out = _tiled_biased_causal_attention(q, k, v, self.scale, bias_type="swa", window=self.window)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D))


class HoPEAttention(nn.Module):
    """HoPE: High-frequency rotary Position Encoding without long-term decay (ACL 2025).

    Retains high-frequency RoPE rotations (small indices where inv_freq is largest) while
    setting low-frequency dimensions (large indices) to zero frequency (position-independent).
    Represents the undamped (gamma=0) semantic+rotary counterpart to QNM-RoPE.
    """

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_v, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.d_v, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)

        # Standard RoPE inv_freq is descending (index 0 = highest freq 1.0, last = lowest freq)
        n_pairs = cfg.d_k // 2
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.d_k, 2, dtype=torch.float32) / cfg.d_k))
        n_neutral = int(round(n_pairs * cfg.hope_cutoff_ratio))
        n_keep = max(1, n_pairs - n_neutral)
        inv_freq[n_keep:] = 0.0  # Neutralize low-frequency tail -> position-independent
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply_hope(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[2]
        t_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        t = torch.arange(L, device=x.device, dtype=t_dtype)
        freqs = torch.outer(t, self.inv_freq.to(device=x.device, dtype=t_dtype))
        cos = torch.cos(freqs).view(1, 1, L, -1).to(x.dtype)
        sin = torch.sin(freqs).view(1, 1, L, -1).to(x.dtype)
        xe, xo = x[..., 0::2], x[..., 1::2]
        return torch.stack((xe * cos - xo * sin, xe * sin + xo * cos), dim=-1).flatten(-2)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        B, L, D = x_norm.shape
        q = self._apply_hope(self.q_norm(self.q_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2)))
        k = self._apply_hope(self.k_norm(self.k_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2)))
        v = self.v_proj(x_norm).view(B, L, self.n_heads, self.d_v).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D))


class XPosAttention(nn.Module):
    """XPos: Extrapolatable Position Embedding (Sun et al., ACL 2023 / Microsoft torchscale).

    Applies fixed per-dimension exponential decay zeta_i = (i/d + 0.4) / 1.4 with scale_base=512
    directly on top of RoPE across all head dimensions. Uses overflow-free relative block-shifted
    exponents so inference scales cleanly to 32K+ without FP32 overflow.
    """

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v
        self.scale = 1.0 / math.sqrt(cfg.d_k)
        self.scale_base = float(cfg.xpos_scale_base)
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_v, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.d_v, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)
        self.rope = RoPE(cfg.d_k, max_seq_len=cfg.max_seq_len, theta=cfg.rope_theta)

        # Official torchscale XPos decay per 2D pair: zeta_i = (i + 0.4 * d) / (1.4 * d) in (0.2857, 1.0)
        idx = torch.arange(0, cfg.d_k, 2, dtype=torch.float32)
        zeta = (idx + 0.4 * cfg.d_k) / (1.4 * cfg.d_k)
        # Per-token log-decay rate xi_i = -log(zeta_i) / scale_base > 0, repeated across even/odd pairs
        xi = (-torch.log(zeta) / self.scale_base).repeat_interleave(2)  # (d_k,)
        self.register_buffer("xi", xi, persistent=False)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        B, L, D = x_norm.shape
        orig_dtype = x_norm.dtype
        q = self.rope(self.q_norm(self.q_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2)))
        k = self.rope(self.k_norm(self.k_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2)))
        v = self.v_proj(x_norm).view(B, L, self.n_heads, self.d_v).transpose(1, 2)

        # Exact overflow-free relative XPos: for short/training L <= 2048, centered power scaling
        # has max exponent <= 1024 * max(xi) ~ 2.5 (exp(2.5) = 12.2, completely safe for SDPA!).
        if L <= 2048:
            t_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
            pos = (torch.arange(L, device=x_norm.device, dtype=t_dtype) - (L - 1) * 0.5).unsqueeze(-1)  # (L, 1)
            xi = self.xi.to(device=x_norm.device, dtype=t_dtype).unsqueeze(0)  # (1, d_k)
            q_scale = torch.exp(-pos * xi).view(1, 1, L, self.d_k).to(q.dtype)
            k_scale = torch.exp(pos * xi).view(1, 1, L, self.d_k).to(k.dtype)
            out = F.scaled_dot_product_attention(q * q_scale, k * k_scale, v, is_causal=True)
            return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D))

        # For 32K+ inference: overflow-free block-tiled exact XPos (q_tile=512, k_tile=512 online softmax!)
        compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        q_tile = 512
        k_tile = 512
        out = torch.empty((B, self.n_heads, L, self.d_v), dtype=orig_dtype, device=x_norm.device)
        with torch.amp.autocast("cuda", enabled=False):
            qf_all = q.to(compute_dtype)
            kf_all = k.to(compute_dtype)
            vf_all = v.to(compute_dtype)
            xi = self.xi.to(device=x_norm.device, dtype=compute_dtype).unsqueeze(0)  # (1, d_k)

            for q0 in range(0, L, q_tile):
                q1 = min(q0 + q_tile, L)
                q_pos = torch.arange(q0, q1, device=x_norm.device, dtype=compute_dtype)
                m_i = torch.full((B, self.n_heads, q1 - q0, 1), float("-inf"), dtype=compute_dtype, device=x_norm.device)
                l_i = torch.zeros((B, self.n_heads, q1 - q0, 1), dtype=compute_dtype, device=x_norm.device)
                acc = torch.zeros((B, self.n_heads, q1 - q0, self.d_v), dtype=compute_dtype, device=x_norm.device)

                for k0 in range(0, q1, k_tile):
                    k1 = min(k0 + k_tile, q1)
                    k_pos = torch.arange(k0, k1, device=x_norm.device, dtype=compute_dtype)
                    # Shift both q_pos and k_pos relative to anchor k1 - 1 so all exponents are <= 0 (overflow-free!)
                    anchor = float(k1 - 1)
                    dq = (q_pos - anchor).unsqueeze(-1)  # >= -(k_tile-1)
                    dk = (k_pos - anchor).unsqueeze(-1)  # <= 0
                    # For q_pos >= k_pos: exp(-(q_pos - k_pos)*xi) = exp(-(q_pos - anchor)*xi) * exp((k_pos - anchor)*xi)
                    qs_blk = qf_all[:, :, q0:q1] * torch.exp((-dq * xi).clamp(min=-60.0, max=60.0)).view(1, 1, q1 - q0, self.d_k)
                    ks_blk = kf_all[:, :, k0:k1] * torch.exp((dk * xi).clamp(min=-60.0, max=60.0)).view(1, 1, k1 - k0, self.d_k)

                    scores = torch.matmul(qs_blk, ks_blk.transpose(-1, -2)) * self.scale
                    mask = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
                    scores = scores.masked_fill(mask.view(1, 1, q1 - q0, k1 - k0), float("-inf"))

                    m_ij = scores.amax(dim=-1, keepdim=True)
                    m_new = torch.maximum(m_i, m_ij)
                    alpha = torch.where(torch.isinf(m_i), torch.zeros_like(m_i), torch.exp(m_i - m_new))
                    p = torch.where(mask.view(1, 1, q1 - q0, k1 - k0), torch.zeros_like(scores), torch.exp(scores - m_new))
                    l_i = l_i * alpha + p.sum(dim=-1, keepdim=True)
                    acc = acc * alpha + torch.matmul(p, vf_all[:, :, k0:k1])
                    m_i = m_new

                out[:, :, q0:q1] = (acc / l_i.clamp(min=1e-12)).to(orig_dtype)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D))


class FIREAttention(nn.Module):
    """FIRE: Functional Interpolation for Relative Positions (Li et al., ICLR 2024).

    Exact progressive interpolation bias:
        b(i, j) = f_theta( psi(i - j) / psi(max(i, L_min)) ),  psi(x) = log(c * x + 1)
    where c > 0, L_min > 0, and f_theta: R -> R^H is a 2-layer ReLU MLP.
    """

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v
        self.scale = 1.0 / math.sqrt(cfg.d_k)
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_v, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.d_v, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.d_k, eps=cfg.rms_norm_eps)

        # Learnable log-scale c and progressive threshold L_min
        self.c_raw = nn.Parameter(torch.tensor(0.0))       # softplus(0) ~ 0.693
        self.l_min_raw = nn.Parameter(torch.tensor(2.0))   # softplus(2) ~ 2.127
        h = int(cfg.fire_mlp_hidden)
        self.mlp_in = nn.Linear(1, h, bias=True)
        self.mlp_out = nn.Linear(h, cfg.n_heads, bias=False)

    def _compute_fire_bias(self, q_idx: torch.Tensor, k_idx: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        c = F.softplus(self.c_raw.to(dtype))
        l_min = F.softplus(self.l_min_raw.to(dtype)).clamp(min=1.0)
        dist = (q_idx - k_idx).clamp(min=0).to(dtype)
        norm_i = torch.maximum(q_idx.to(dtype), l_min)
        x = torch.log(c * dist + 1.0) / torch.log(c * norm_i + 1.0).clamp(min=1e-6)  # (Q, K) in [0, 1]
        h = F.relu(F.linear(x.unsqueeze(-1), self.mlp_in.weight.to(dtype), self.mlp_in.bias.to(dtype)))
        bias = F.linear(h, self.mlp_out.weight.to(dtype))  # (Q, K, H)
        return bias.permute(2, 0, 1).unsqueeze(0)  # (1, H, Q, K)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        B, L, D = x_norm.shape
        q = self.q_norm(self.q_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2))
        k = self.k_norm(self.k_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2))
        v = self.v_proj(x_norm).view(B, L, self.n_heads, self.d_v).transpose(1, 2)
        out = _tiled_biased_causal_attention(
            q, k, v, self.scale, bias_type="fire", fire_bias_fn=self._compute_fire_bias
        )
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D))


class GenericTransformerBlock(nn.Module):
    def __init__(self, cfg: QNMTransformerConfig, attn_module: nn.Module) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = attn_module
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        assert cfg.ffn_hidden_dim is not None
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class BaselineTransformerLM(nn.Module):
    """Parameter-matched Transformer LM parameterized by any non-QNM baseline attention."""

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        blocks = []
        for layer_idx in range(cfg.n_layers):
            if cfg.pe_type == "nope":
                attn = NoPEAttention(cfg)
            elif cfg.pe_type == "alibi":
                attn = ALiBiAttention(cfg)
            elif cfg.pe_type == "yarn":
                attn = YaRNAttention(cfg)
            elif cfg.pe_type == "fox":
                attn = FoXAttention(cfg)
            elif cfg.pe_type == "hybrid_rnope":
                is_global = ((layer_idx + 1) % max(1, cfg.hybrid_global_every) == 0) or (layer_idx == cfg.n_layers - 1)
                attn = NoPEAttention(cfg) if is_global else SlidingWindowRoPEAttention(cfg)
            elif cfg.pe_type == "hope":
                attn = HoPEAttention(cfg)
            elif cfg.pe_type == "xpos":
                attn = XPosAttention(cfg)
            elif cfg.pe_type == "fire":
                attn = FIREAttention(cfg)
            else:
                raise ValueError(f"Unsupported baseline pe_type: {cfg.pe_type}")
            blocks.append(GenericTransformerBlock(cfg, attn))

        self.blocks = nn.ModuleList(blocks)
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        resid_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        nn.init.normal_(self.embed.weight, mean=0.0, std=std)
        for block in self.blocks:
            for proj in (block.attn.q_proj, block.attn.k_proj, block.attn.v_proj):
                nn.init.normal_(proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_gate.weight, mean=0.0, std=std)
            nn.init.normal_(block.ffn.w_up.weight, mean=0.0, std=std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)
        if not self.cfg.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))
        if self.cfg.logit_softcap is not None:
            cap = float(self.cfg.logit_softcap)
            logits = cap * torch.tanh(logits / cap)
        return logits


def build_lm(cfg: QNMTransformerConfig) -> nn.Module:
    """Unified factory building any of the 10 PE models under identical backbone & init."""
    if cfg.pe_type not in SUPPORTED_PE_TYPES:
        raise ValueError(f"Unknown pe_type={cfg.pe_type!r}. Expected one of {SUPPORTED_PE_TYPES}")
    if cfg.pe_type == "qnm_rope":
        return QNMTransformerLM(cfg)
    if cfg.pe_type == "rope":
        return RoPETransformerLM(cfg)
    return BaselineTransformerLM(cfg)
