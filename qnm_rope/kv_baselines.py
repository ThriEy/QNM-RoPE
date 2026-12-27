"""KV-Cache Compression Baselines (Full, Sliding Window, StreamingLLM, H2O) for fair Pareto comparison.

Supports evaluating both standard RoPE (`RoPETransformerLM`) and QNM-RoPE (`QNMTransformerLM`)
under identical token budgets so QNM Dual-Zone RKHS Absorption can be directly benchmarked
against standard eviction methods at equal retention ratios.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import QNMAttention, QNMTransformerLM, RoPETransformerLM, StandardRoPEAttention


class EvictionHeadCache:
    """Single-head KV cache supporting Full, SlidingWindow, StreamingLLM, and H2O eviction.

    Works uniformly for both standard RoPE keys (k_loc=None, G=None) and QNM-RoPE keys
    (k_sem, k_loc, G).
    """

    def __init__(
        self,
        method: str,
        tau: float,
        budget: int = 256,
        n_sink: int = 4,
        recent_ratio: float = 0.5,
        is_qnm: bool = False,
    ) -> None:
        if method not in ("full", "sliding_window", "streaming_llm", "h2o", "cosine_merge"):
            raise ValueError(f"Unknown eviction method: {method}")
        self.method = method
        self.tau = float(tau)
        self.budget = int(budget)
        self.n_sink = min(int(n_sink), max(0, self.budget - 1))
        self.n_recent = max(1, int(round(self.budget * recent_ratio)))
        self.n_heavy = max(0, self.budget - self.n_recent)
        self.is_qnm = is_qnm

        self.k_main: Optional[torch.Tensor] = None  # (N, d_k) or (N, d_sem)
        self.k_loc: Optional[torch.Tensor] = None   # (N, d_loc) if is_qnm
        self.G: Optional[torch.Tensor] = None       # (N,) if is_qnm
        self.v: Optional[torch.Tensor] = None       # (N, d_v)
        self.mu: Optional[torch.Tensor] = None      # (N,) multiplicity weight for cosine_merge
        self.scores: Optional[torch.Tensor] = None  # (N,) cumulative attention score for H2O
        self.total_tokens = 0

    @property
    def n_slots(self) -> int:
        return 0 if self.k_main is None else int(self.k_main.shape[0])

    @torch.no_grad()
    def step_chunk(
        self,
        q_main: torch.Tensor,
        k_main: torch.Tensor,
        v: torch.Tensor,
        q_loc: Optional[torch.Tensor] = None,
        k_loc: Optional[torch.Tensor] = None,
        G_c: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Process a chunk of Bc tokens causally and apply eviction if slot count exceeds budget."""
        Bc = int(q_main.shape[0])
        self.total_tokens += Bc
        n_prev = self.n_slots

        if self.k_main is None:
            self.k_main = k_main
            self.v = v
            self.mu = torch.ones(Bc, dtype=q_main.dtype, device=q_main.device)
            self.scores = torch.zeros(Bc, dtype=q_main.dtype, device=q_main.device)
            if self.is_qnm:
                self.k_loc = k_loc
                self.G = G_c
        else:
            self.k_main = torch.cat([self.k_main, k_main], dim=0)
            self.v = torch.cat([self.v, v], dim=0)
            assert self.mu is not None
            self.mu = torch.cat([self.mu, torch.ones(Bc, dtype=q_main.dtype, device=q_main.device)], dim=0)
            self.scores = torch.cat([self.scores, torch.zeros(Bc, dtype=q_main.dtype, device=q_main.device)], dim=0)
            if self.is_qnm:
                assert self.k_loc is not None and self.G is not None and k_loc is not None and G_c is not None
                self.k_loc = torch.cat([self.k_loc, k_loc], dim=0)
                self.G = torch.cat([self.G, G_c], dim=0)

        n_tot = self.n_slots
        if self.is_qnm:
            assert q_loc is not None and self.k_loc is not None and G_c is not None and self.G is not None
            diff_G = (G_c.unsqueeze(1) - self.G.unsqueeze(0)).clamp(min=0.0)
            logits = (q_main @ self.k_main.T + torch.exp(-diff_G) * (q_loc @ self.k_loc.T)) / self.tau
        else:
            logits = (q_main @ self.k_main.T) / self.tau
        if self.method == "cosine_merge" and self.mu is not None:
            logits = logits + torch.log(self.mu.clamp(min=1e-12)).unsqueeze(0)

        row_idx = torch.arange(n_prev, n_tot, device=q_main.device).unsqueeze(1)
        col_idx = torch.arange(0, n_tot, device=q_main.device).unsqueeze(0)
        logits = logits.masked_fill(col_idx > row_idx, float("-inf"))

        P = F.softmax(logits, dim=-1)  # (Bc, n_tot)
        out = P @ self.v  # (Bc, d_v)

        # Accumulate attention importance for H2O
        assert self.scores is not None
        self.scores = self.scores + P.sum(dim=0)

        if self.method != "full" and n_tot > self.budget:
            self._evict()

        return out

    def _evict(self) -> None:
        assert self.k_main is not None and self.v is not None and self.scores is not None
        n = self.n_slots
        if n <= self.budget:
            return

        if self.method == "sliding_window":
            keep_idx = torch.arange(n - self.budget, n, device=self.k_main.device)
        elif self.method == "streaming_llm":
            # Keep initial attention sinks + most recent sliding window
            sink_idx = torch.arange(0, self.n_sink, device=self.k_main.device)
            win = self.budget - self.n_sink
            recent_idx = torch.arange(n - win, n, device=self.k_main.device)
            keep_idx = torch.cat([sink_idx, recent_idx], dim=0)
        elif self.method == "h2o":
            # Keep top-n_heavy historical tokens by cumulative attention + n_recent newest tokens
            hist_end = max(0, n - self.n_recent)
            recent_idx = torch.arange(hist_end, n, device=self.k_main.device)
            if self.n_heavy > 0 and hist_end > 0:
                k_top = min(self.n_heavy, hist_end)
                _, top_idx = torch.topk(self.scores[:hist_end], k=k_top, largest=True, sorted=False)
                top_idx, _ = torch.sort(top_idx)
                keep_idx = torch.cat([top_idx, recent_idx], dim=0)
            else:
                keep_idx = recent_idx
        elif self.method == "cosine_merge":
            # Simple cosine-similarity merging baseline: protect recent window, merge oldest overflow slots
            # into their highest-cosine-similarity historical neighbor via multiplicity-weighted averaging.
            assert self.mu is not None
            n_over = n - self.budget
            n_prot = min(256, max(16, self.budget // 4))
            hist_end = max(n_over + 1, n - n_prot)
            if hist_end <= n_over:
                keep_idx = torch.arange(n - self.budget, n, device=self.k_main.device)
            else:
                # Candidate overflow slots = oldest n_over slots in history; targets = remaining [n_over, hist_end)
                cand_k = F.normalize(self.k_main[:n_over].float(), dim=-1)
                tgt_k = F.normalize(self.k_main[n_over:hist_end].float(), dim=-1)
                sim = cand_k @ tgt_k.T  # (n_over, hist_end - n_over)
                best_tgt = sim.argmax(dim=-1) + n_over  # indices in [n_over, hist_end)

                mu_c = self.mu[:n_over]
                mu_new = self.mu.clone()
                v_sum = self.v * self.mu.unsqueeze(-1)
                km_sum = self.k_main * self.mu.unsqueeze(-1)

                mu_new.index_add_(0, best_tgt, mu_c)
                v_sum.index_add_(0, best_tgt, self.v[:n_over] * mu_c.unsqueeze(-1))
                km_sum.index_add_(0, best_tgt, self.k_main[:n_over] * mu_c.unsqueeze(-1))

                self.mu = mu_new[n_over:]
                self.v = (v_sum[n_over:] / self.mu.clamp(min=1e-12).unsqueeze(-1)).to(self.v.dtype)
                self.k_main = (km_sum[n_over:] / self.mu.clamp(min=1e-12).unsqueeze(-1)).to(self.k_main.dtype)
                self.scores = self.scores[n_over:]
                if self.is_qnm:
                    assert self.k_loc is not None and self.G is not None
                    self.k_loc = self.k_loc[n_over:]
                    self.G = self.G[n_over:]
                return
        else:
            return

        self.k_main = self.k_main[keep_idx]
        self.v = self.v[keep_idx]
        if self.mu is not None:
            self.mu = self.mu[keep_idx]
        self.scores = self.scores[keep_idx]
        if self.is_qnm:
            assert self.k_loc is not None and self.G is not None
            self.k_loc = self.k_loc[keep_idx]
            self.G = self.G[keep_idx]


@torch.no_grad()
def evaluate_kv_compression(
    model: nn.Module,
    input_ids: torch.Tensor,
    method: str = "full",
    budget: int = 256,
    n_sink: int = 4,
    recent_ratio: float = 0.5,
    chunk_size: int = 64,
    eps_loc: Optional[float] = None,
    eps_k: Optional[float] = None,
    eps_v: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Evaluate a B=1 sequence under any KV compression method on QNMTransformerLM or RoPETransformerLM.

    Supported methods:
      - "full"            : exact uncompressed KV cache
      - "sliding_window"  : last `budget` tokens
      - "streaming_llm"   : first `n_sink` tokens + last (`budget - n_sink`) tokens
      - "h2o"             : Heavy-Hitter Oracle (top cumulative attention + recent window = `budget`)
      - "qnm_dual_zone"   : QNM-RoPE Dual-Zone Sub-Simplex RKHS Absorption (QNMTransformerLM only)
    """
    if input_ids.shape[0] != 1:
        raise ValueError(f"evaluate_kv_compression expects B=1, got B={input_ids.shape[0]}")

    if method == "qnm_dual_zone":
        if not isinstance(model, QNMTransformerLM):
            raise TypeError("method='qnm_dual_zone' requires QNMTransformerLM.")
        return model.forward_with_absorption_stats(
            input_ids,
            enable_absorption=True,
            eps_loc=eps_loc,
            eps_k=eps_k,
            eps_v=eps_v,
        )

    if not isinstance(model, (QNMTransformerLM, RoPETransformerLM)):
        raise TypeError("evaluate_kv_compression supports QNMTransformerLM and RoPETransformerLM.")

    x = model.embed(input_ids)
    L = int(input_ids.shape[1])
    total_slots = 0
    n_heads_total = 0
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32

    for block in model.blocks:
        x_norm = block.norm1(x)
        attn = block.attn
        n_heads = attn.n_heads
        n_heads_total += n_heads
        out_heads = torch.empty((1, n_heads, L, attn.d_v), dtype=work_dtype, device=x.device)

        if isinstance(attn, QNMAttention):
            q_sem, k_sem, q_loc, k_loc, v, Gamma = attn.compute_qkv_gamma(x_norm, offset=0)
            qs = q_sem[0].to(work_dtype)
            ks = k_sem[0].to(work_dtype)
            ql = q_loc[0].to(work_dtype)
            kl = k_loc[0].to(work_dtype)
            vs = v[0].to(work_dtype)
            Gs = Gamma[0].to(work_dtype)
            for h_idx in range(n_heads):
                cache = EvictionHeadCache(
                    method=method, tau=attn.tau, budget=budget, n_sink=n_sink,
                    recent_ratio=recent_ratio, is_qnm=True,
                )
                for t0 in range(0, L, chunk_size):
                    t1 = min(t0 + chunk_size, L)
                    out_heads[0, h_idx, t0:t1] = cache.step_chunk(
                        qs[h_idx, t0:t1], ks[h_idx, t0:t1], vs[h_idx, t0:t1],
                        q_loc=ql[h_idx, t0:t1], k_loc=kl[h_idx, t0:t1], G_c=Gs[h_idx, t0:t1],
                    )
                total_slots += cache.n_slots
        elif isinstance(attn, StandardRoPEAttention):
            q, k, v = attn.compute_qkv(x_norm, offset=0)
            qf = q[0].to(work_dtype)
            kf = k[0].to(work_dtype)
            vf = v[0].to(work_dtype)
            tau = math.sqrt(attn.d_k)
            for h_idx in range(n_heads):
                cache = EvictionHeadCache(
                    method=method, tau=tau, budget=budget, n_sink=n_sink,
                    recent_ratio=recent_ratio, is_qnm=False,
                )
                for t0 in range(0, L, chunk_size):
                    t1 = min(t0 + chunk_size, L)
                    out_heads[0, h_idx, t0:t1] = cache.step_chunk(
                        qf[h_idx, t0:t1], kf[h_idx, t0:t1], vf[h_idx, t0:t1]
                    )
                total_slots += cache.n_slots
        else:
            raise TypeError(f"Unsupported attention module: {type(attn)}")

        attn_out = attn.o_proj(out_heads.to(x.dtype).transpose(1, 2).contiguous().view(1, L, model.cfg.d_model))
        x = x + attn_out
        x = x + block.ffn(block.norm2(x))

    logits = model.lm_head(model.final_norm(x))
    if model.cfg.logit_softcap is not None:
        cap = float(model.cfg.logit_softcap)
        logits = cap * torch.tanh(logits / cap)

    dense_slots = max(1, n_heads_total * L)
    stats = {
        "method": method,
        "seq_len": float(L),
        "avg_total_slots": total_slots / max(1, n_heads_total),
        "retention_ratio": total_slots / dense_slots,
    }
    return logits, stats
