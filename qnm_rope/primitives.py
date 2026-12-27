"""Core Transformer building blocks: RMSNorm, RoPE, and SwiGLU."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in FP32 for AMP safety)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(dtype)


class RoPE(nn.Module):
    """Rotary Positional Embedding with incremental decoding offset support."""

    def __init__(self, head_dim: int, max_seq_len: int = 4096, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self.register_buffer("_cos", torch.empty(0), persistent=False)
        self.register_buffer("_sin", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device, dtype=torch.float32)

    def _build_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float64 if dtype == torch.float64 else torch.float32)
        inv_freq = self.inv_freq.to(device=device, dtype=t.dtype)
        freqs = torch.outer(t, inv_freq)  # (seq_len, head_dim // 2)
        self._cos = torch.cos(freqs)
        self._sin = torch.sin(freqs)
        self._cached_len = seq_len

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Apply RoPE to x of shape (B, H, L, head_dim) starting at position `offset`."""
        L = x.shape[2]
        needed = offset + L
        target_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        if needed > self._cached_len or self._cos.device != x.device or self._cos.dtype != target_dtype:
            self._build_cache(max(needed, self._cached_len * 2, 64), device=x.device, dtype=target_dtype)

        cos = self._cos[offset:needed].view(1, 1, L, -1).to(x.dtype)
        sin = self._sin[offset:needed].view(1, 1, L, -1).to(x.dtype)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
