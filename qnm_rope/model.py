"""Standalone QNM-RoPE Transformer Language Model & Ablation-Ready Attention."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .absorption import QNMDualZoneCache
from .kernels import HAS_TRITON, qnm_attention
from .primitives import RMSNorm, RoPE, SwiGLU
from .shared_cache import SharedCacheConfig


@dataclass
class QNMTransformerConfig:
    """Unified configuration for QNM-RoPE and all direct PE comparison baselines."""

    pe_type: str = "qnm_rope"  # qnm_rope | rope | nope | alibi | yarn | fox | hybrid_rnope | hope | xpos | fire
    vocab_size: int = 8192
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    d_k: int = 64
    d_v: int = 64
    d_sem: Optional[int] = None
    d_loc: Optional[int] = None
    ffn_hidden_dim: Optional[int] = None
    max_seq_len: int = 4096
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True
    logit_softcap: Optional[float] = 30.0

    # QNM-RoPE Abelian damping connection & ablation switches
    gamma_min_scale: Tuple[float, ...] = (0.0, 0.002, 0.01, 0.04)
    gamma_bias_init: float = -4.0
    gamma_width_scale: bool = True
    gamma_scale_mode: str = "inv_sqrt_d"  # inv_sqrt_d | inv_d | none
    rope_freq_mode: str = "standard"  # standard | hope_high_freq
    gamma_mode: str = "dynamic"  # dynamic | static | fixed
    qk_norm_mode: str = "subspace"  # subspace | joint | none
    ablate_subspace: Optional[str] = None  # None | zero_sem | zero_loc | shuffle_loc
    use_triton: bool = True

    # Baseline-specific hyperparameters
    yarn_orig_max_seq_len: int = 1024
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    fox_bias_init: float = 4.0  # sigmoid(4.0) ~ 0.982 initial retention
    swa_window: int = 512
    hybrid_global_every: int = 4  # SWAN-style 3 local SWA-RoPE : 1 global NoPE
    hope_cutoff_ratio: float = 0.5  # ACL 2025 HoPE: fraction of low-freq dims neutralized
    xpos_scale_base: float = 512.0  # ACL 2023 XPos: torchscale default scale_base
    fire_mlp_hidden: int = 32       # ICLR 2024 FIRE: 2-layer bias MLP hidden dim

    # Inference-time Dual-Zone KV Cache & Sub-Simplex RKHS Absorption thresholds
    eps_loc: float = 0.05
    eps_k: float = 0.15
    eps_v: float = 0.50
    nnls_m: int = 8
    absorb_batch: int = 64
    fused_rkhs: bool = False
    compact_cache: bool = False
    parallel_prefill: bool = False
    fused_decode: bool = False

    def __post_init__(self) -> None:
        if self.n_heads * self.d_k != self.d_model:
            raise ValueError(f"Expected n_heads * d_k == d_model, got {self.n_heads} * {self.d_k} != {self.d_model}")
        if self.n_heads * self.d_v != self.d_model:
            raise ValueError(f"Expected n_heads * d_v == d_model, got {self.n_heads} * {self.d_v} != {self.d_model}")
        if self.d_sem is None and self.d_loc is None:
            self.d_sem = self.d_k // 2
            self.d_loc = self.d_k - self.d_sem
        elif self.d_sem is None:
            assert self.d_loc is not None
            self.d_sem = self.d_k - self.d_loc
        elif self.d_loc is None:
            self.d_loc = self.d_k - self.d_sem
        if self.d_sem < 0 or self.d_loc < 0 or self.d_sem + self.d_loc != self.d_k:
            raise ValueError(f"Expected d_sem >= 0, d_loc >= 0, d_sem + d_loc == d_k, got {self.d_sem} + {self.d_loc} != {self.d_k}")
        if self.d_loc % 2 != 0:
            raise ValueError(f"d_loc must be even for RoPE, got {self.d_loc}")
        if self.gamma_mode not in ("dynamic", "static", "fixed"):
            raise ValueError(f"Invalid gamma_mode: {self.gamma_mode}")
        if self.gamma_scale_mode not in ("inv_sqrt_d", "inv_d", "none"):
            raise ValueError(f"Invalid gamma_scale_mode: {self.gamma_scale_mode}")
        if self.rope_freq_mode not in ("standard", "hope_high_freq"):
            raise ValueError(f"Invalid rope_freq_mode: {self.rope_freq_mode}")
        if self.qk_norm_mode not in ("subspace", "joint", "none"):
            raise ValueError(f"Invalid qk_norm_mode: {self.qk_norm_mode}")
        if self.ablate_subspace not in (None, "zero_sem", "zero_loc", "shuffle_loc"):
            raise ValueError(f"Invalid ablate_subspace: {self.ablate_subspace}")
        if self.ffn_hidden_dim is None:
            raw = int(round((8.0 / 3.0) * self.d_model))
            self.ffn_hidden_dim = ((raw + 63) // 64) * 64


class QNMAttention(nn.Module):
    """Multi-Head Causal Attention with QNM-RoPE (Quasi-Normal Mode Rotary Positional Encoding).

    Supports full ablation matrix:
      - d_sem : d_loc split ratios including pure local (d_sem=0) and pure semantic (d_loc=0)
      - gamma_mode: dynamic (input-dependent) | static (per-head learnable) | fixed (floor only)
      - qk_norm_mode: subspace (independent RMSNorm) | joint (full d_k RMSNorm) | none
      - ablate_subspace: causal knock-out hooks (zero_sem | zero_loc | shuffle_loc)
    """

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_k
        self.d_v = cfg.d_v
        assert cfg.d_sem is not None and cfg.d_loc is not None
        self.d_sem = cfg.d_sem
        self.d_loc = cfg.d_loc
        self.tau = math.sqrt(cfg.d_k)
        self.gamma_mode = cfg.gamma_mode
        self.qk_norm_mode = cfg.qk_norm_mode

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_k, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_v, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.d_v, cfg.d_model, bias=False)

        # Damping rate parameterization according to gamma_mode
        if not cfg.gamma_width_scale or cfg.gamma_scale_mode == "none":
            self.gamma_scale = 1.0
        elif cfg.gamma_scale_mode == "inv_d":
            self.gamma_scale = 1.0 / float(cfg.d_model)
        else:
            self.gamma_scale = 1.0 / math.sqrt(float(cfg.d_model))

        if self.gamma_mode == "dynamic":
            # Preserve RNG stream so dynamic/static/fixed variants share identical initial backbone weights
            _rng_state = torch.get_rng_state()
            self.gamma_proj: Optional[nn.Linear] = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
            torch.set_rng_state(_rng_state)
            nn.init.zeros_(self.gamma_proj.weight)
            nn.init.constant_(self.gamma_proj.bias, cfg.gamma_bias_init)
            self.register_parameter("gamma_static_raw", None)
        elif self.gamma_mode == "static":
            self.gamma_proj = None
            self.gamma_static_raw: Optional[nn.Parameter] = nn.Parameter(
                torch.full((cfg.n_heads,), float(cfg.gamma_bias_init), dtype=torch.float32)
            )
        else:
            self.gamma_proj = None
            self.register_parameter("gamma_static_raw", None)

        scales = cfg.gamma_min_scale
        gmin = [scales[i % len(scales)] for i in range(self.n_heads)]
        self.register_buffer("gamma_min", torch.tensor(gmin, dtype=torch.float32), persistent=True)

        # Normalization mode
        if self.qk_norm_mode == "subspace":
            self.q_sem_norm = RMSNorm(self.d_sem, eps=cfg.rms_norm_eps) if self.d_sem > 0 else None
            self.k_sem_norm = RMSNorm(self.d_sem, eps=cfg.rms_norm_eps) if self.d_sem > 0 else None
            self.q_loc_norm = RMSNorm(self.d_loc, eps=cfg.rms_norm_eps) if self.d_loc > 0 else None
            self.k_loc_norm = RMSNorm(self.d_loc, eps=cfg.rms_norm_eps) if self.d_loc > 0 else None
            self.q_joint_norm = None
            self.k_joint_norm = None
        elif self.qk_norm_mode == "joint":
            self.q_sem_norm = self.k_sem_norm = self.q_loc_norm = self.k_loc_norm = None
            self.q_joint_norm = RMSNorm(self.d_k, eps=cfg.rms_norm_eps)
            self.k_joint_norm = RMSNorm(self.d_k, eps=cfg.rms_norm_eps)
        else:
            self.q_sem_norm = self.k_sem_norm = self.q_loc_norm = self.k_loc_norm = None
            self.q_joint_norm = self.k_joint_norm = None

        self.rope = RoPE(self.d_loc, max_seq_len=cfg.max_seq_len, theta=cfg.rope_theta) if self.d_loc > 0 else None
        if self.rope is not None and cfg.rope_freq_mode == "hope_high_freq":
            # Match ACL 2025 HoPE's high-frequency rotary slice from full d_k spectrum
            inv_freq_hope = 1.0 / (cfg.rope_theta ** (torch.arange(0, self.d_loc, 2, dtype=torch.float32) / self.d_k))
            self.rope.inv_freq.copy_(inv_freq_hope)
            self.rope._build_cache(cfg.max_seq_len, device=self.rope.inv_freq.device, dtype=torch.float32)

    def compute_gamma(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Compute per-token non-negative damping rates gamma_t of shape (B, H, L) in FP32."""
        B, L, _ = x_norm.shape
        gmin = self.gamma_min.view(1, self.n_heads, 1)
        with torch.amp.autocast("cuda", enabled=False):
            if self.gamma_mode == "dynamic":
                assert self.gamma_proj is not None
                if self.gamma_scale != 1.0:
                    gamma_lin = F.linear(x_norm, self.gamma_proj.weight).float() * self.gamma_scale
                    gamma_raw = (gamma_lin + self.gamma_proj.bias.float()).transpose(1, 2)
                else:
                    gamma_raw = self.gamma_proj(x_norm).float().transpose(1, 2)
                return gmin + F.softplus(gamma_raw)
            if self.gamma_mode == "static":
                assert self.gamma_static_raw is not None
                rate = gmin + F.softplus(self.gamma_static_raw.float()).view(1, self.n_heads, 1)
                return rate.expand(B, self.n_heads, L)
            return gmin.expand(B, self.n_heads, L)

    def compute_qkv_gamma(
        self,
        x_norm: torch.Tensor,
        offset: int = 0,
        gamma_prefix: Optional[torch.Tensor] = None,
        ablate_override: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project normalized input into (q_sem, k_sem, q_loc, k_loc, v, Gamma)."""
        B, L, _ = x_norm.shape
        q = self.q_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x_norm).view(B, L, self.n_heads, self.d_v).transpose(1, 2)

        if self.qk_norm_mode == "joint":
            assert self.q_joint_norm is not None and self.k_joint_norm is not None
            q = self.q_joint_norm(q)
            k = self.k_joint_norm(k)

        q_sem, q_loc = q[..., : self.d_sem], q[..., self.d_sem :]
        k_sem, k_loc = k[..., : self.d_sem], k[..., self.d_sem :]

        if self.qk_norm_mode == "subspace":
            if self.q_sem_norm is not None and self.k_sem_norm is not None:
                q_sem = self.q_sem_norm(q_sem)
                k_sem = self.k_sem_norm(k_sem)
            if self.q_loc_norm is not None and self.k_loc_norm is not None:
                q_loc = self.q_loc_norm(q_loc)
                k_loc = self.k_loc_norm(k_loc)

        if self.rope is not None:
            q_loc = self.rope(q_loc, offset=offset)
            k_loc = self.rope(k_loc, offset=offset)

        # Optional causal subspace intervention hook for mechanism/division-of-labor studies
        ablate = ablate_override if ablate_override is not None else self.cfg.ablate_subspace
        if ablate == "zero_sem":
            q_sem = torch.zeros_like(q_sem)
            k_sem = torch.zeros_like(k_sem)
        elif ablate == "zero_loc":
            q_loc = torch.zeros_like(q_loc)
            k_loc = torch.zeros_like(k_loc)
        elif ablate == "shuffle_loc" and L > 1 and self.d_loc > 0:
            perm = torch.randperm(L, device=q_loc.device)
            k_loc = k_loc[:, :, perm, :]

        gamma = self.compute_gamma(x_norm)
        with torch.amp.autocast("cuda", enabled=False):
            Gamma = torch.cumsum(gamma, dim=-1)
            if gamma_prefix is not None:
                Gamma = Gamma + gamma_prefix.unsqueeze(-1)
        return q_sem, k_sem, q_loc, k_loc, v, Gamma

    def forward(self, x_norm: torch.Tensor, ablate_override: Optional[str] = None) -> torch.Tensor:
        B, L, D = x_norm.shape
        q_sem, k_sem, q_loc, k_loc, v, Gamma = self.compute_qkv_gamma(
            x_norm, offset=0, ablate_override=ablate_override
        )
        if self.d_loc == 0:
            # Pure semantic degeneration (equivalent to NoPE with subspace norm)
            out = F.scaled_dot_product_attention(q_sem, k_sem, v, is_causal=True, scale=1.0 / self.tau)
        elif self.d_sem == 0:
            # Pure damped RoPE degeneration: reuse FlashQNM with zero dummy semantic channel if needed
            if self.cfg.use_triton and q_loc.is_cuda:
                dummy = torch.zeros((B, self.n_heads, L, 16), dtype=q_loc.dtype, device=q_loc.device)
                out = qnm_attention(dummy, dummy, q_loc, k_loc, v, Gamma, tau=self.tau, use_triton=True)
            else:
                out = qnm_attention(q_sem, k_sem, q_loc, k_loc, v, Gamma, tau=self.tau, use_triton=False)
        else:
            out = qnm_attention(
                q_sem,
                k_sem,
                q_loc,
                k_loc,
                v,
                Gamma,
                tau=self.tau,
                use_triton=self.cfg.use_triton,
            )
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D))

    def init_dual_caches(
        self,
        max_capacity: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        eps_loc: Optional[float] = None,
        eps_k: Optional[float] = None,
        eps_v: Optional[float] = None,
    ) -> List[QNMDualZoneCache]:
        """Create one pre-allocated QNMDualZoneCache per attention head (for B=1 inference)."""
        return [
            QNMDualZoneCache(
                d_sem=self.d_sem,
                d_loc=self.d_loc,
                d_v=self.d_v,
                tau=self.tau,
                eps_loc=self.cfg.eps_loc if eps_loc is None else eps_loc,
                eps_k=self.cfg.eps_k if eps_k is None else eps_k,
                eps_v=self.cfg.eps_v if eps_v is None else eps_v,
                nnls_m=self.cfg.nnls_m,
                absorb_batch=self.cfg.absorb_batch,
                fused_rkhs=self.cfg.fused_rkhs,
                compact_cache=self.cfg.compact_cache,
                max_capacity=max_capacity,
                device=device,
                dtype=dtype,
            )
            for _ in range(self.n_heads)
        ]

    @torch.no_grad()
    def forward_dual_zone(
        self,
        x_norm: torch.Tensor,
        enable_absorption: bool = True,
        eps_loc: Optional[float] = None,
        eps_k: Optional[float] = None,
        eps_v: Optional[float] = None,
        caches: Optional[List[QNMDualZoneCache]] = None,
        offset: int = 0,
        gamma_prefix: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[QNMDualZoneCache], torch.Tensor]:
        """Run exact Dual-Zone inference (prefill or incremental chunk) for B=1."""
        B, L, D = x_norm.shape
        if B != 1:
            raise ValueError(f"Dual-Zone inference expects batch size B=1, got B={B}")
        q_sem, k_sem, q_loc, k_loc, v, Gamma = self.compute_qkv_gamma(
            x_norm,
            offset=offset,
            gamma_prefix=gamma_prefix,
        )

        cache_dtype = torch.float64 if x_norm.dtype == torch.float64 else torch.float32
        if caches is None:
            caches = self.init_dual_caches(
                max_capacity=offset + L + 64,
                device=x_norm.device,
                dtype=cache_dtype,
                eps_loc=eps_loc,
                eps_k=eps_k,
                eps_v=eps_v,
            )

        q_sem_s = q_sem[0].to(cache_dtype)
        k_sem_s = k_sem[0].to(cache_dtype)
        q_loc_s = q_loc[0].to(cache_dtype)
        k_loc_s = k_loc[0].to(cache_dtype)
        v_s = v[0].to(cache_dtype)
        G_s = Gamma[0].to(cache_dtype)

        out_heads = torch.empty((1, self.n_heads, L, self.d_v), dtype=cache_dtype, device=x_norm.device)
        step_blk = max(16, min(64, self.cfg.absorb_batch))

        prefix = 0
        if (self.cfg.parallel_prefill and enable_absorption and HAS_TRITON
                and x_norm.is_cuda and cache_dtype == torch.float32 and L >= 128 and offset == 0
                and (self.d_sem, self.d_loc, self.d_v) == (32, 32, 64)
                and step_blk == 64 and len(caches) == self.n_heads
                and all(c.fused_rkhs and c.absorb_batch == 64 and c.nnls_m == 8
                        and c.total_tokens == 0 and c.dtype == cache_dtype
                        and (c.eps_loc, c.eps_k, c.eps_v, c.tau) ==
                        (caches[0].eps_loc, caches[0].eps_k, caches[0].eps_v, self.tau)
                        for c in caches)):
            from .parallel_prefill import parallel_prefill
            stop = L // 64 * 64
            inputs = (q_sem_s, k_sem_s, q_loc_s, k_loc_s, v_s, G_s)
            with torch.cuda.device(x_norm.device), torch.amp.autocast("cuda", enabled=False):
                if parallel_prefill(*(x[:, :stop] for x in inputs), caches, out_heads[0, :, :stop]):
                    prefix = stop

        group_migration = L == 1 and enable_absorption and x_norm.is_cuda and self.cfg.fused_decode
        for h_idx in range(self.n_heads):
            cache = caches[h_idx]
            if L == 1:
                out_heads[0, h_idx, 0] = cache.step(
                    q_sem_s[h_idx, 0], k_sem_s[h_idx, 0], q_loc_s[h_idx, 0],
                    k_loc_s[h_idx, 0], v_s[h_idx, 0], G_s[h_idx, 0],
                    enable_absorption=enable_absorption, check_migrate=not group_migration,
                    fused_decode=self.cfg.fused_decode,
                )
            else:
                for t0 in range(prefix, L, step_blk):
                    t1 = min(t0 + step_blk, L)
                    out_heads[0, h_idx, t0:t1] = cache.step_chunk(
                        q_sem_s[h_idx, t0:t1],
                        k_sem_s[h_idx, t0:t1],
                        q_loc_s[h_idx, t0:t1],
                        k_loc_s[h_idx, t0:t1],
                        v_s[h_idx, t0:t1],
                        G_s[h_idx, t0:t1],
                        enable_absorption=enable_absorption,
                    )

        if group_migration:
            QNMDualZoneCache.migrate_decode_heads(caches, G_s[:, 0])
        out_flat = out_heads.to(x_norm.dtype).transpose(1, 2).contiguous().view(1, L, D)
        return self.o_proj(out_flat), caches, Gamma[:, :, -1]


class QNMTransformerBlock(nn.Module):
    """Pre-Norm Transformer block using QNMAttention and SwiGLU."""

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = QNMAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        assert cfg.ffn_hidden_dim is not None
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden_dim)

    def forward(self, x: torch.Tensor, ablate_override: Optional[str] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), ablate_override=ablate_override)
        x = x + self.ffn(self.norm2(x))
        return x


def _sample_token(next_logits, temperature, top_k):
    if temperature <= 0.0:
        next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
    else:
        scaled = next_logits / temperature
        if top_k is not None and top_k > 0:
            v_top, _ = torch.topk(scaled, k=min(top_k, scaled.shape[-1]))
            scaled = scaled.masked_fill(scaled < v_top[:, -1:], float("-inf"))
        probs = F.softmax(scaled, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
    return next_tok


class QNMTransformerLM(nn.Module):
    """Causal Autoregressive Transformer Language Model equipped with QNM-RoPE."""

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([QNMTransformerBlock(cfg) for _ in range(cfg.n_layers)])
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

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden)
        if self.cfg.logit_softcap is not None:
            cap = float(self.cfg.logit_softcap)
            logits = cap * torch.tanh(logits / cap)
        return logits

    def forward(self, input_ids: torch.Tensor, ablate_override: Optional[str] = None) -> torch.Tensor:
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x, ablate_override=ablate_override)
        return self._project_logits(self.final_norm(x))

    @staticmethod
    def _summarize_caches(layer_caches: List[List[QNMDualZoneCache]], total_len: int) -> Dict[str, float]:
        n_heads_total = sum(len(c) for c in layer_caches)
        total_slots = sum(h.total_slots for c in layer_caches for h in c)
        total_loc = sum(h.n_loc for c in layer_caches for h in c)
        total_sem = sum(h.n_sem for c in layer_caches for h in c)
        total_migrated = sum(h.total_migrated for c in layer_caches for h in c)
        total_absorbed = sum(h.total_absorbed for c in layer_caches for h in c)
        dense_slots = max(1, n_heads_total * total_len)
        return {
            "seq_len": float(total_len),
            "avg_loc_slots": total_loc / n_heads_total,
            "avg_sem_slots": total_sem / n_heads_total,
            "avg_total_slots": total_slots / n_heads_total,
            "retention_ratio": total_slots / dense_slots,
            "avg_migrated": total_migrated / n_heads_total,
            "cache_storage_bytes": float(sum(h.storage_bytes for c in layer_caches for h in c)),
            "avg_absorbed": total_absorbed / n_heads_total,
        }

    @torch.no_grad()
    def forward_with_absorption_stats(
        self,
        input_ids: torch.Tensor,
        enable_absorption: bool = True,
        eps_loc: Optional[float] = None,
        eps_k: Optional[float] = None,
        eps_v: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Run B=1 Dual-Zone inference across all layers and return (logits, cache_stats)."""
        x = self.embed(input_ids)
        layer_caches: List[List[QNMDualZoneCache]] = []
        for block in self.blocks:
            attn_out, caches, _ = block.attn.forward_dual_zone(
                block.norm1(x),
                enable_absorption=enable_absorption,
                eps_loc=eps_loc,
                eps_k=eps_k,
                eps_v=eps_v,
            )
            x = x + attn_out
            x = x + block.ffn(block.norm2(x))
            layer_caches.append(caches)
        logits = self._project_logits(self.final_norm(x))
        return logits, self._summarize_caches(layer_caches, input_ids.shape[1])

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        enable_absorption: bool = True,
        eps_loc: Optional[float] = None,
        eps_k: Optional[float] = None,
        eps_v: Optional[float] = None,
        *,
        shared_cache: Optional[SharedCacheConfig] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Decode one prompt. Pass SharedCacheConfig for CUDA shared content inference."""
        if shared_cache is not None:
            if not enable_absorption or any(v is not None for v in (eps_loc, eps_k, eps_v)):
                raise ValueError("Set compression thresholds on SharedCacheConfig only")
            from .shared_cache import cache_stats, decode_step, prefill

            caches, clocks, logits = prefill(self, input_ids, max_new_tokens, shared_cache)
            generated = [input_ids]
            for offset in range(max_new_tokens):
                token = _sample_token(logits[None], temperature, top_k)
                generated.append(token)
                logits = decode_step(self, caches, clocks, token, input_ids.shape[1] + offset)
            return torch.cat(generated, dim=1), cache_stats(caches)

        if input_ids.shape[0] != 1:
            raise ValueError(f"generate() expects batch size B=1, got B={input_ids.shape[0]}")
        prompt_len = input_ids.shape[1]
        max_cap = prompt_len + max_new_tokens + 64

        x = self.embed(input_ids)
        layer_caches: List[List[QNMDualZoneCache]] = []
        gamma_prefixes: List[torch.Tensor] = []
        for block in self.blocks:
            caches = block.attn.init_dual_caches(
                max_capacity=max_cap,
                device=x.device,
                dtype=torch.float64 if x.dtype == torch.float64 else torch.float32,
                eps_loc=eps_loc,
                eps_k=eps_k,
                eps_v=eps_v,
            )
            attn_out, caches, g_end = block.attn.forward_dual_zone(
                block.norm1(x),
                enable_absorption=enable_absorption,
                caches=caches,
                offset=0,
                gamma_prefix=None,
            )
            x = x + attn_out
            x = x + block.ffn(block.norm2(x))
            layer_caches.append(caches)
            gamma_prefixes.append(g_end)

        next_logits = self._project_logits(self.final_norm(x[:, -1:, :]))[:, -1, :]
        generated = [input_ids]
        pos = prompt_len

        for _ in range(max_new_tokens):
            next_tok = _sample_token(next_logits, temperature, top_k)
            generated.append(next_tok)
            x_step = self.embed(next_tok)
            for idx, block in enumerate(self.blocks):
                attn_out, layer_caches[idx], gamma_prefixes[idx] = block.attn.forward_dual_zone(
                    block.norm1(x_step),
                    enable_absorption=enable_absorption,
                    caches=layer_caches[idx],
                    offset=pos,
                    gamma_prefix=gamma_prefixes[idx],
                )
                x_step = x_step + attn_out
                x_step = x_step + block.ffn(block.norm2(x_step))
            next_logits = self._project_logits(self.final_norm(x_step))[:, -1, :]
            pos += 1

        out_ids = torch.cat(generated, dim=1)
        return out_ids, self._summarize_caches(layer_caches, out_ids.shape[1])


# ---------------------------------------------------------------------------
# Standard RoPE Transformer Baseline (kept here for direct backward-compat import)
# ---------------------------------------------------------------------------


class StandardRoPEAttention(nn.Module):
    """Standard Multi-Head Causal Attention with full-dim RoPE, QK-Norm, and PyTorch SDPA."""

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
        self.rope = RoPE(cfg.d_k, max_seq_len=cfg.max_seq_len, theta=cfg.rope_theta)

    def compute_qkv(self, x_norm: torch.Tensor, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = x_norm.shape
        q = self.q_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x_norm).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x_norm).view(B, L, self.n_heads, self.d_v).transpose(1, 2)
        q = self.rope(self.q_norm(q), offset=offset)
        k = self.rope(self.k_norm(k), offset=offset)
        return q, k, v

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        B, L, D = x_norm.shape
        q, k, v = self.compute_qkv(x_norm, offset=0)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, D))


class StandardRoPEBlock(nn.Module):
    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = StandardRoPEAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        assert cfg.ffn_hidden_dim is not None
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class RoPETransformerLM(nn.Module):
    """Parameter-matched Standard RoPE Transformer baseline sharing QNMTransformerConfig."""

    def __init__(self, cfg: QNMTransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([StandardRoPEBlock(cfg) for _ in range(cfg.n_layers)])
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
