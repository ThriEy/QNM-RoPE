"""Inference-Time Dual-Zone KV Cache & Sub-Simplex RKHS Absorption for QNM-RoPE.

Partitions each attention head's KV cache into two disjoint zones:
  - Near-field zone H_loc: retains (k_sem, k_loc, Gamma, v) while the local positional
    amplitude eta_loc(r) = exp(-(Gamma_t - Gamma_r)) * ||k_loc_r||_2 > eps_loc.
  - Far-field zone  H_sem: stores purely semantic slots (k_sem, v, mu) with degeneracy
    weight mu_i > 0 once local positional phase has decayed below eps_loc.

Within H_sem, redundant far-field slots are compressed via batched Sub-Simplex RKHS
Non-Negative Least Squares (c >= 0, sum(c) <= 1) under the exponential kernel
K(a, b) = exp(a^T b / tau), gated by:
  1. Relative RKHS reconstruction error <= eps_k
  2. Parallel-axis value dissipation Delta E(j) <= eps_v

Because sum_i c_{j,i} <= 1 and merged values follow the degeneracy-weighted barycenter
    mu_i' = mu_i + sum_j c_{j,i} mu_j,
    v_i'  = (mu_i v_i + sum_j c_{j,i} mu_j v_j) / mu_i',
the total quadratic value energy E_V = 0.5 * sum_r mu_r ||v_r||_2^2 is unconditionally
non-increasing (E_V' <= E_V) across every absorption event, even under batched merges.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F

from .kernels import HAS_TRITON


def project_subsimplex(c: torch.Tensor) -> torch.Tensor:
    """Exact Euclidean projection onto the sub-simplex {c >= 0, sum(c) <= 1} along the last dim."""
    c_pos = torch.clamp(c, min=0.0)
    s = c_pos.sum(dim=-1, keepdim=True)
    need_proj = s > 1.0
    if not need_proj.any():
        return c_pos

    # Duchi et al. (2008) exact simplex projection for rows with sum > 1
    u, _ = torch.sort(c_pos, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - 1.0
    ind = torch.arange(1, c_pos.shape[-1] + 1, device=c.device, dtype=c.dtype).view(1, -1)
    cond = u - cssv / ind > 0
    rho = cond.sum(dim=-1, keepdim=True).clamp(min=1)
    theta = cssv.gather(-1, rho - 1) / rho.to(c.dtype)
    proj = torch.clamp(c_pos - theta, min=0.0)
    return torch.where(need_proj, proj, c_pos)


def solve_subsimplex_rkhs_nnls(
    k_target: torch.Tensor,
    k_neighbors: torch.Tensor,
    tau: float,
    iters: int = 30,
    *,
    fused: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Solve min_{c >= 0, sum(c) <= 1} ||phi(k_j) - sum_i c_i phi(k_i)||_H^2 / K(k_j, k_j)
    for the exponential RKHS kernel K(a, b) = exp(a^T b / tau).

    Args:
        k_target: (M, d_sem) candidate far-field semantic keys
        k_neighbors: (M, m, d_sem) top-m neighbor semantic keys in H_sem
        tau: attention temperature sqrt(d_k)
        iters: Nesterov projected gradient iterations
        fused: use the inference-only CUDA kernel on FP32 rows with 8 neighbors of width 32

    Returns:
        c: (M, m) optimal sub-simplex absorption weights (c >= 0, sum(c) <= 1)
        rel_err: (M,) relative RKHS reconstruction error sqrt(res^2 / K(k_j, k_j))
    """
    M, m, width = k_neighbors.shape
    if (fused and HAS_TRITON and M > 0 and (m, width) == (8, 32)
            and k_target.shape == (M, width) and k_target.is_cuda
            and k_neighbors.device == k_target.device
            and k_neighbors.dtype == k_target.dtype == torch.float32
            and not (torch.is_grad_enabled() and (k_target.requires_grad or k_neighbors.requires_grad))):
        from .rkhs_triton import fit8
        return fit8(k_target, k_neighbors, tau, iters)

    gram_dot = torch.bmm(k_neighbors, k_neighbors.transpose(1, 2)) / tau  # (M, m, m)
    cross_dot = torch.bmm(k_neighbors, k_target.unsqueeze(-1)).squeeze(-1) / tau  # (M, m)
    self_dot = (k_target * k_target).sum(dim=-1) / tau  # (M,)

    # Shift exponents per row for overflow-free evaluation (relative error is shift-invariant)
    shift = torch.maximum(
        self_dot,
        torch.maximum(gram_dot.amax(dim=(1, 2)), cross_dot.amax(dim=-1)),
    )
    G = torch.exp((gram_dot - shift.view(M, 1, 1)).clamp(min=-60.0))  # (M, m, m)
    g = torch.exp((cross_dot - shift.view(M, 1)).clamp(min=-60.0))  # (M, m)
    k_jj = torch.exp((self_dot - shift).clamp(min=-60.0)).clamp(min=1e-12)  # (M,)

    # Lipschitz upper bound L = ||G||_F >= lambda_max(G)
    L = torch.linalg.matrix_norm(G, ord="fro", dim=(1, 2)).clamp(min=1e-6)
    step = (1.0 / L).view(M, 1)

    c = torch.zeros((M, m), dtype=k_target.dtype, device=k_target.device)
    c[:, 0] = 1.0
    y = c.clone()

    for it in range(iters):
        grad = torch.bmm(G, y.unsqueeze(-1)).squeeze(-1) - g
        c_next = project_subsimplex(y - step * grad)
        mom = it / (it + 3.0)
        y = c_next + mom * (c_next - c)
        c = c_next

    Gc = torch.bmm(G, c.unsqueeze(-1)).squeeze(-1)
    res_sq = (k_jj - 2.0 * (c * g).sum(dim=-1) + (c * Gc).sum(dim=-1)).clamp(min=0.0)
    rel_err = torch.sqrt(res_sq / k_jj)
    return c, rel_err


class QNMDualZoneCache:
    """Single-head Dual-Zone KV Cache H_t = H_loc(t) U H_sem(t) with pre-allocated buffers,
    one-way near-to-far migration, and batched Sub-Simplex RKHS absorption.
    """

    def __init__(
        self,
        d_sem: int,
        d_loc: int,
        d_v: int,
        tau: float,
        eps_loc: float = 0.05,
        eps_k: float = 0.15,
        eps_v: float = 0.50,
        nnls_m: int = 8,
        absorb_batch: int = 64,
        max_capacity: int = 4096,
        device: Union[torch.device, str] = "cpu",
        dtype: torch.dtype = torch.float32,
        fused_rkhs: bool = False,
        compact_cache: bool = False,
    ) -> None:
        self.d_sem = d_sem
        self.d_loc = d_loc
        self.d_v = d_v
        self.tau = float(tau)
        self.eps_loc = float(eps_loc)
        self.eps_k = float(eps_k)
        self.eps_v = float(eps_v)
        self.nnls_m = int(nnls_m)
        self.absorb_batch = int(absorb_batch)
        self.device = torch.device(device)
        self.dtype = dtype
        self.fused_rkhs = fused_rkhs
        self.compact_cache = compact_cache
        cap = 128 if compact_cache else max(int(max_capacity), 256)

        # Pre-allocated Near-field zone H_loc: (k_sem, k_loc, Gamma, v) with implicit mu = 1
        self._loc_k_sem = torch.empty((cap, d_sem), dtype=dtype, device=self.device)
        self._loc_k_loc = torch.empty((cap, d_loc), dtype=dtype, device=self.device)
        self._loc_G = torch.empty((cap,), dtype=dtype, device=self.device)
        self._loc_v = torch.empty((cap, d_v), dtype=dtype, device=self.device)
        self._n_loc = 0

        # Pre-allocated Far-field zone H_sem: (k_sem, v, mu)
        self._sem_k_sem = torch.empty((cap, d_sem), dtype=dtype, device=self.device)
        self._sem_v = torch.empty((cap, d_v), dtype=dtype, device=self.device)
        self._sem_mu = torch.empty((cap,), dtype=dtype, device=self.device)
        self._n_sem = 0

        self.pending_migrated = 0
        self.total_tokens = 0
        self.total_migrated = 0
        self.total_absorbed = 0

    @property
    def n_loc(self) -> int:
        return self._n_loc

    @property
    def n_sem(self) -> int:
        return self._n_sem

    @property
    def total_slots(self) -> int:
        return self._n_loc + self._n_sem

    def reset(self) -> None:
        """Clear all stored slots while preserving pre-allocated buffers."""
        self._n_loc = 0
        self._n_sem = 0
        self.pending_migrated = 0
        self.total_tokens = 0
        self.total_migrated = 0
        self.total_absorbed = 0

    def value_energy(self) -> float:
        """Exact total quadratic value energy E_V = 0.5 * sum_r mu_r ||v_r||_2^2."""
        e = 0.0
        if self._n_loc > 0:
            v_loc = self._loc_v[: self._n_loc]
            e += 0.5 * float((v_loc * v_loc).sum().item())
        if self._n_sem > 0:
            v_sem = self._sem_v[: self._n_sem]
            mu_sem = self._sem_mu[: self._n_sem]
            e += 0.5 * float((mu_sem * (v_sem * v_sem).sum(dim=-1)).sum().item())
        return e

    _near = ("_loc_k_sem", "_loc_k_loc", "_loc_G", "_loc_v")
    _far = ("_sem_k_sem", "_sem_v", "_sem_mu")

    @property
    def storage_bytes(self) -> int:
        """Bytes of resident cache tensors including unused capacity, excluding temporary workspaces."""
        return sum(getattr(self, name).untyped_storage().nbytes() for name in self._near + self._far)

    def _ensure_cap(self, needed: int, *, near: bool = False) -> None:
        attrs = self._near if near else self._far
        cap = getattr(self, attrs[0]).size(0)
        if needed <= cap:
            return
        if self.compact_cache:
            # Independent geometric growth with 128-slot alignment. Only copy live rows.
            new_cap = ((max(needed, cap + cap // 8) + 127) // 128) * 128
        else:
            new_cap = max(needed, 2 * cap)
        live = self._n_loc if near else self._n_sem
        for name in attrs:
            old = getattr(self, name)
            new = old.new_empty((new_cap, *old.shape[1:]))
            new[:live].copy_(old[:live])
            setattr(self, name, new)

    @torch.no_grad()
    def step(
        self,
        q_sem: torch.Tensor,
        k_sem: torch.Tensor,
        q_loc: torch.Tensor,
        k_loc: torch.Tensor,
        v: torch.Tensor,
        G_t: Union[float, torch.Tensor],
        enable_absorption: bool = True,
        check_migrate: bool = True,
        fused_decode: bool = False,
    ) -> torch.Tensor:
        """Process 1 token into pre-allocated dual-zone buffers. Returns attention output (d_v,)."""
        self.total_tokens += 1
        nl = self._n_loc
        self._ensure_cap(nl + 1, near=True)

        g_val = G_t.reshape(()).to(self._loc_G) if isinstance(G_t, torch.Tensor) else float(G_t)
        q_sem = q_sem.to(dtype=self.dtype, device=self.device)
        k_sem = k_sem.to(dtype=self.dtype, device=self.device)
        q_loc = q_loc.to(dtype=self.dtype, device=self.device)
        k_loc = k_loc.to(dtype=self.dtype, device=self.device)
        v = v.to(dtype=self.dtype, device=self.device)

        if (fused_decode and HAS_TRITON and q_sem.is_cuda and self.dtype == torch.float32
                and (self.d_sem, self.d_loc, self.d_v) == (32, 32, 64)
                and self.total_slots < 65536 and isinstance(g_val, torch.Tensor)
                and all(t.is_contiguous() for t in (q_sem, k_sem, q_loc, k_loc, v))):
            from .rkhs_triton import decode_head
            out = decode_head(self, q_sem, k_sem, q_loc, k_loc, v, g_val)
            self._n_loc += 1
            if enable_absorption and check_migrate:
                self._migrate_and_maybe_absorb(g_val)
            return out

        self._loc_k_sem[nl] = k_sem
        self._loc_k_loc[nl] = k_loc
        self._loc_G[nl] = g_val
        self._loc_v[nl] = v
        nl += 1
        self._n_loc = nl

        loc_ks = self._loc_k_sem[:nl]
        loc_kl = self._loc_k_loc[:nl]
        loc_G = self._loc_G[:nl]
        loc_v = self._loc_v[:nl]

        diff_G = (g_val - loc_G).clamp(min=0.0)
        logits_loc = (loc_ks @ q_sem + torch.exp(-diff_G) * (loc_kl @ q_loc)) / self.tau

        ns = self._n_sem
        if ns > 0:
            sem_ks = self._sem_k_sem[:ns]
            sem_v = self._sem_v[:ns]
            sem_mu = self._sem_mu[:ns]
            logits_sem = (sem_ks @ q_sem) / self.tau + torch.log(sem_mu.clamp(min=1e-12))
            logits_all = torch.cat([logits_sem, logits_loc], dim=0)
            p_all = F.softmax(logits_all, dim=0)
            out = p_all[:ns] @ sem_v + p_all[ns:] @ loc_v
        else:
            p_loc = F.softmax(logits_loc, dim=0)
            out = p_loc @ loc_v

        if enable_absorption and check_migrate:
            self._migrate_and_maybe_absorb(g_val)

        return out

    @torch.no_grad()
    def step_chunk(
        self,
        q_sem_c: torch.Tensor,
        k_sem_c: torch.Tensor,
        q_loc_c: torch.Tensor,
        k_loc_c: torch.Tensor,
        v_c: torch.Tensor,
        G_c: torch.Tensor,
        enable_absorption: bool = True,
    ) -> torch.Tensor:
        """Batched prefill step over Bc tokens (exact causal match to token-by-token `step`)."""
        Bc = int(q_sem_c.shape[0])
        self.total_tokens += Bc
        nl0 = self._n_loc
        nl1 = nl0 + Bc
        self._ensure_cap(nl1, near=True)

        q_sem_c = q_sem_c.to(dtype=self.dtype, device=self.device)
        k_sem_c = k_sem_c.to(dtype=self.dtype, device=self.device)
        q_loc_c = q_loc_c.to(dtype=self.dtype, device=self.device)
        k_loc_c = k_loc_c.to(dtype=self.dtype, device=self.device)
        v_c = v_c.to(dtype=self.dtype, device=self.device)
        G_c = G_c.to(dtype=self.dtype, device=self.device)

        self._loc_k_sem[nl0:nl1] = k_sem_c
        self._loc_k_loc[nl0:nl1] = k_loc_c
        self._loc_G[nl0:nl1] = G_c
        self._loc_v[nl0:nl1] = v_c
        self._n_loc = nl1

        loc_ks = self._loc_k_sem[:nl1]
        loc_kl = self._loc_k_loc[:nl1]
        loc_G = self._loc_G[:nl1]
        loc_v = self._loc_v[:nl1]

        diff_G = (G_c.unsqueeze(1) - loc_G.unsqueeze(0)).clamp(min=0.0)  # (Bc, nl1)
        logits_loc = (q_sem_c @ loc_ks.T + torch.exp(-diff_G) * (q_loc_c @ loc_kl.T)) / self.tau
        row_idx = torch.arange(nl0, nl1, device=self.device).unsqueeze(1)
        col_idx = torch.arange(0, nl1, device=self.device).unsqueeze(0)
        logits_loc = logits_loc.masked_fill(col_idx > row_idx, float("-inf"))

        ns = self._n_sem
        if ns > 0:
            sem_ks = self._sem_k_sem[:ns]
            sem_v = self._sem_v[:ns]
            sem_mu = self._sem_mu[:ns]
            logits_sem = (q_sem_c @ sem_ks.T) / self.tau + torch.log(sem_mu.clamp(min=1e-12)).unsqueeze(0)
            logits_all = torch.cat([logits_sem, logits_loc], dim=1)
            v_all = torch.cat([sem_v, loc_v], dim=0)
        else:
            logits_all = logits_loc
            v_all = loc_v

        P_k = F.softmax(logits_all, dim=-1)
        out_c = P_k @ v_all

        if enable_absorption:
            self._migrate_and_maybe_absorb(float(G_c[-1].item()))

        return out_c

    @torch.no_grad()
    def flush_absorption(self) -> int:
        """Force absorption pass on any remaining pending migrated slots. Returns absorbed count."""
        if self.pending_migrated <= 0 or self._n_sem <= self.nnls_m:
            return 0
        before = self.total_absorbed
        self._absorb_batch(self.pending_migrated)
        self.pending_migrated = 0
        return self.total_absorbed - before

    def _migration_mask(self, G_t: Union[float, torch.Tensor]) -> torch.Tensor:
        loc_G = self._loc_G[:self._n_loc]
        loc_kl = self._loc_k_loc[:self._n_loc]
        eta = torch.exp(-(G_t - loc_G).clamp(min=0.0)) * torch.linalg.norm(loc_kl, dim=-1)
        return eta <= self.eps_loc

    @torch.no_grad()
    def _migrate_and_maybe_absorb(self, G_t: Union[float, torch.Tensor]) -> None:
        if self._n_loc > 1:
            mask = self._migration_mask(G_t)
            move = torch.nonzero(mask, as_tuple=True)[0]
            if move.numel():
                keep = torch.nonzero(~mask, as_tuple=True)[0]
                self._move_rows(move, keep)
        self._maybe_absorb()

    @staticmethod
    @torch.no_grad()
    def migrate_decode_heads(caches, gamma: torch.Tensor) -> None:
        """One host read for the layer. Keep per-token migration and stable row order."""
        masks = [(cache, cache._migration_mask(gamma[i]))
                 for i, cache in enumerate(caches) if cache.n_loc > 1]
        if masks:
            counts = torch.stack([mask.sum() for _, mask in masks]).tolist()
            for (cache, mask), count in zip(masks, counts):
                if count:
                    perm = torch.argsort(mask.to(torch.uint8), descending=True, stable=True)
                    cache._move_rows(perm[:count], perm[count:])
        for cache in caches:
            cache._maybe_absorb()

    def _move_rows(self, move: torch.Tensor, keep: torch.Tensor) -> None:
        nl, n_mig = self._n_loc, move.numel()
        ns = self._n_sem
        self._ensure_cap(ns + n_mig)
        self._sem_k_sem[ns : ns + n_mig] = self._loc_k_sem.index_select(0, move)
        self._sem_v[ns : ns + n_mig] = self._loc_v.index_select(0, move)
        self._sem_mu[ns : ns + n_mig] = 1.0
        self._n_sem = ns + n_mig

        n_keep = nl - n_mig
        if n_keep > 0:
            for attr in self._near:
                buf = getattr(self, attr)
                buf[:n_keep] = buf.index_select(0, keep)
        self._n_loc = n_keep

        self.pending_migrated += n_mig
        self.total_migrated += n_mig

    def _maybe_absorb(self) -> None:
        if self.pending_migrated >= self.absorb_batch and self._n_sem > self.nnls_m + 1:
            self._absorb_batch(self.pending_migrated)
            self.pending_migrated = 0

    @torch.no_grad()
    def _absorb_batch(self, n_candidates: int) -> None:
        """Attempt to absorb the most recently migrated n_candidates slots into existing H_sem."""
        N = self._n_sem
        n_cand = min(n_candidates, N - self.nnls_m)
        if n_cand <= 0:
            return
        base_end = N - n_cand
        if base_end < 1:
            return

        m = min(self.nnls_m, base_end)
        cand_k = self._sem_k_sem[base_end:N]
        base_k = self._sem_k_sem[:base_end]

        sim = cand_k @ base_k.T
        _, nbr_idx = torch.topk(sim, k=m, dim=-1)
        nbr_k = base_k[nbr_idx]

        if (self.fused_rkhs and HAS_TRITON and self.device.type == "cuda"
                and self.dtype == torch.float32 and (m, self.d_sem, self.d_v) == (8, 32, 64)):
            from .rkhs_triton import fit8, merge8
            c, err = fit8(cand_k, nbr_k, self.tau, 25)
            keep = merge8(nbr_idx, c, err, self._sem_v, self._sem_mu, base_end, self.eps_k, self.eps_v)
            n_rem = keep.numel()
            if 0 < n_rem < n_cand:
                for attr in self._far:
                    buf = getattr(self, attr)
                    buf[base_end:base_end + n_rem] = buf[base_end:N].index_select(0, keep)
            self.total_absorbed += n_cand - n_rem
            self._n_sem = base_end + n_rem
            return

        c_all, rel_err_all = solve_subsimplex_rkhs_nnls(cand_k, nbr_k, tau=self.tau, iters=25)

        active = c_all > 1e-4  # (n_cand, m)
        has_act = active.any(dim=-1)

        mu_j = self._sem_mu[base_end:N]  # (n_cand,)
        v_j = self._sem_v[base_end:N]  # (n_cand, d_v)

        mu_i = self._sem_mu[nbr_idx]  # (n_cand, m)
        v_i = self._sem_v[nbr_idx]  # (n_cand, m, d_v)

        c_eff = torch.where(active, c_all, torch.zeros_like(c_all))
        dmu = c_eff * mu_j.unsqueeze(-1)  # (n_cand, m)
        dv_sq = ((v_i - v_j.unsqueeze(1)) ** 2).sum(dim=-1)  # (n_cand, m)

        # Parallel-axis value dissipation gate
        delta_E = 0.5 * ((mu_i * dmu) / (mu_i + dmu).clamp(min=1e-12) * dv_sq).sum(dim=-1)
        energy_ok = delta_E <= self.eps_v

        absorb_mask = (rel_err_all <= self.eps_k) & has_act & energy_ok
        n_abs = int(absorb_mask.sum().item())
        if n_abs > 0:
            acc_nids = nbr_idx[absorb_mask].reshape(-1)
            acc_dmu = dmu[absorb_mask].reshape(-1)
            acc_dmu_v = (dmu[absorb_mask].unsqueeze(-1) * v_j[absorb_mask].unsqueeze(1)).reshape(-1, self.d_v)

            mu_old = self._sem_mu[:base_end]
            mu_v_buf = mu_old.unsqueeze(-1) * self._sem_v[:base_end]
            dmu_tot = torch.zeros_like(mu_old)
            dmu_tot.index_add_(0, acc_nids, acc_dmu)
            mu_v_buf.index_add_(0, acc_nids, acc_dmu_v)

            mu_new = mu_old + dmu_tot
            self._sem_v[:base_end] = mu_v_buf / mu_new.clamp(min=1e-12).unsqueeze(-1)
            self._sem_mu[:base_end] = mu_new
            self.total_absorbed += n_abs

            keep_cand = ~absorb_mask
            n_rem = n_cand - n_abs
            if n_rem > 0:
                self._sem_k_sem[base_end : base_end + n_rem] = self._sem_k_sem[base_end:N][keep_cand]
                self._sem_v[base_end : base_end + n_rem] = self._sem_v[base_end:N][keep_cand]
                self._sem_mu[base_end : base_end + n_rem] = self._sem_mu[base_end:N][keep_cand]
            self._n_sem = base_end + n_rem
