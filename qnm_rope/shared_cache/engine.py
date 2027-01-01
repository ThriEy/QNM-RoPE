"""QNM-RoPE 2.1. Async sharing of content across independently modulated positions.

Prefill registers the cache without running the solver. Decode appends on the main
stream. Layer scans may commit dependent batches on the background stream
with a write fence before the next read. Retirement and repacking stay on main.
A pending read prevents retirement as well as changes to existing content.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import triton

from ..model import QNMTransformerLM
from . import sharing_triton
from .config import SharedCacheConfig
from .decode_triton import (
    _batched_decode_reduce_kernel,
    _qnm2_decode_append_and_scatter_kernel,
    _qnm2_decode_content_tiles_kernel,
    prefill_attention,
)
from .fit_triton import (
    _batched_coarsen_apply_finish_kernel,
    _batched_retire_ripples_kernel,
    batched_fit_gate8_readonly,
    batched_topk8,
)
from .response_gate import modulation_envelope, response_gate
from .simhash import batched_simhash64_topk8, compute_simhash64


@dataclass
class _PendingAsyncJob:
    """Read-only Stage A results computed on `compaction_stream`, ready for O(budget) commit."""

    counts: torch.Tensor
    tested_envelope: torch.Tensor
    valid_row: torch.Tensor  # (H, M) bool
    cand_atoms: torch.Tensor  # (H, M) int64
    cand_is_mid: torch.Tensor  # (H, M) int8 (0 for far)
    cand_r_pos: torch.Tensor  # (H, M) int64 (-1 for far)
    cand_mu: torch.Tensor  # (H, M) fp32
    cand_v: torch.Tensor  # (H, M, 64) fp32
    nbr_idx: torch.Tensor  # (H, M, 8) int64
    accepted_u8: torch.Tensor  # (H, M) uint8
    c_out: torch.Tensor  # (H, M, 8) fp32
    done_event: torch.cuda.Event


class SharedLayerCache:
    """One layer of shared content records and independently retiring rotary keys."""

    def __init__(
        self,
        n_heads: int,
        d_sem: int,
        d_loc: int,
        d_v: int,
        tau: float,
        cfg: SharedCacheConfig,
        device: torch.device,
        compaction_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        if (d_sem, d_loc, d_v) != (32, 32, 64):
            raise ValueError("Shared cache requires d_sem=32, d_loc=32 and d_v=64")
        self._bound_over_tau = (cfg.q_loc_bound if cfg.q_loc_bound is not None else d_loc**0.5) / tau
        self.H = int(n_heads)
        self.d_sem = d_sem
        self.d_loc = d_loc
        self.d_v = d_v
        self.tau = float(tau)
        self.cfg = cfg
        self._layer_index, self._layer_count = 0, 1
        self._layer_fence = None
        self.device = device
        self._comp_stream = (
            compaction_stream
            if compaction_stream is not None
            else (
                torch.cuda.Stream(device=device) if (cfg.use_async_stream and device.type == "cuda") else None
            )
        )

        # State buffers initialized on load_prompt
        self.cap_c = 0
        self.cap_r = 0
        self._base_nc = torch.zeros((self.H,), dtype=torch.int32, device=device)
        self._base_nr = torch.zeros((self.H,), dtype=torch.int32, device=device)
        self._max_base_nc = 0
        self._max_base_nr = 0
        self._step_offset = 0
        self._decode_steps = 0

        # Async sweep state
        self._snap_nc = 0
        self._cursor = 8  # Protect anchors 0..7
        self._shard_cursor = 0
        self._pending: Optional[_PendingAsyncJob] = None
        self._sweep_compacted = False
        self._commits_done = 0

        # Counters on GPU (zero sync)
        self._h_idx = torch.arange(self.H, device=device, dtype=torch.int64).unsqueeze(1)
        self._mid_cnt = torch.zeros((self.H,), dtype=torch.int32, device=device)
        self._far_cnt = torch.zeros((self.H,), dtype=torch.int32, device=device)
        self._ret_cnt = torch.zeros((self.H,), dtype=torch.int32, device=device)

    @torch.no_grad()
    def load_prompt(
        self,
        k_sem: torch.Tensor,  # (H, L, 32) fp32
        k_loc: torch.Tensor,  # (H, L, 32) fp32
        v: torch.Tensor,  # (H, L, 64) fp32
        G: torch.Tensor,  # (H, L) fp32
        max_new_tokens: int = 512,
    ) -> None:
        """Register prompt content, active ripples and an optional index."""
        self._wait_layer_writes()
        if self._pending is not None:
            self._try_commit_pending(blocking=True)
        H, L, _ = k_sem.shape
        if not L or max_new_tokens < 0:
            raise ValueError("empty prompt or negative reserve")
        self._commits_done = self._shard_cursor = 0
        self._far_cnt.zero_()
        self._mid_cnt.zero_()
        self._sharing_counts = torch.zeros(5, device=self.device, dtype=torch.long)
        self._clock = G[:, -1].clone()
        self._bound_tensor = torch.as_tensor(self._bound_over_tau, device=self.device, dtype=torch.float32)
        self._hashed_until = L
        self._layer_scans = self._layer_skipped = 0
        self._layer_candidates = (
            torch.zeros(self.H, device=self.device, dtype=torch.long) if self.cfg.layer_scan else None
        )
        self._next_scan = 1
        self._cycle_stop = self._cycle_stripe = self._cycles = 0
        self._refresh_due = False
        self._retire_due = False
        dev = self.device
        cap_c = max(L + max_new_tokens + 64, 256)

        # 1. Exact vectorized ripple retirement mask at t = L - 1
        g_end = G[:, -1:]  # (H, 1)
        norms = torch.linalg.norm(k_loc, dim=-1)  # (H, L)
        eta = torch.exp(-(g_end - G).clamp(min=0.0)) * norms  # (H, L)
        is_active_r = eta > float(self.cfg.eps_loc)  # (H, L)
        is_active_r[:, -1] = True  # always keep latest token ripple

        head_nr = is_active_r.sum(dim=1).to(torch.int32)
        max_nr = int(head_nr.max().item())
        cap_r = max(max_nr + max_new_tokens + 64, 256)

        self.cap_c = cap_c
        self.cap_r = cap_r

        # 2. Populate Content Bank C directly (U_c = v_c, mu_far/mu_near split by retirement)
        self._c_k_sem = torch.empty((H, cap_c, 32), dtype=torch.float32, device=dev)
        self._c_k_sem[:, :L].copy_(k_sem)
        self._c_u = torch.zeros((H, cap_c, 64), dtype=torch.float32, device=dev)
        self._c_u[:, :L].copy_(v)
        self._c_mu_far = torch.zeros((H, cap_c), dtype=torch.float32, device=dev)
        self._c_mu_near = torch.zeros((H, cap_c), dtype=torch.float32, device=dev)
        self._c_mu_far[:, :L] = (~is_active_r).to(torch.float32)
        self._c_mu_near[:, :L] = is_active_r.to(torch.float32)
        self._c_alive = torch.zeros((H, cap_c), dtype=torch.uint8, device=dev)
        self._c_alive[:, :L] = 1
        self._c_far_tested = torch.zeros((H, cap_c), dtype=torch.uint8, device=dev)
        self._c_last_envelope = torch.zeros((H, cap_c), dtype=torch.float32, device=dev)
        self._c_ripple_deg = torch.zeros((H, cap_c), dtype=torch.int32, device=dev)
        self._c_ripple_deg[:, :L] = is_active_r.to(torch.int32)

        # 3. The index needs the same per-head stride as the content bank.
        self._c_hlo = self._c_hhi = None
        if self.cfg.use_simhash64:
            self._c_hlo = torch.empty((H, cap_c), dtype=torch.int32, device=dev)
            self._c_hhi = torch.empty_like(self._c_hlo)
            hlo, hhi = compute_simhash64(k_sem)
            self._c_hlo[:, :L].copy_(hlo)
            self._c_hhi[:, :L].copy_(hhi)

        # 4. Pack ONLY active ripples (~350/head) tightly into Ripple Overlay R!
        self._r_k_loc = torch.zeros((H, cap_r, 32), dtype=torch.float32, device=dev)
        self._r_G = torch.zeros((H, cap_r), dtype=torch.float32, device=dev)
        self._r_norm = torch.zeros((H, cap_r), dtype=torch.float32, device=dev)
        self._r_idx = torch.full((H, cap_r, 8), -1, dtype=torch.int64, device=dev)
        self._r_w = torch.zeros((H, cap_r, 8), dtype=torch.float32, device=dev)
        self._r_owner = torch.full((H, cap_r), -1, dtype=torch.int64, device=dev)
        self._r_alive = torch.zeros((H, cap_r), dtype=torch.uint8, device=dev)

        if max_nr > 0:
            perm_r = torch.argsort(is_active_r.to(torch.uint8), dim=1, descending=True, stable=True)[
                :, :max_nr
            ]
            h_idx = self._h_idx
            r_valid = torch.arange(max_nr, device=dev, dtype=torch.int32).unsqueeze(0) < head_nr.unsqueeze(1)
            self._r_k_loc[:, :max_nr] = k_loc[h_idx, perm_r]
            self._r_G[:, :max_nr] = G[h_idx, perm_r]
            self._r_norm[:, :max_nr] = norms[h_idx, perm_r]
            self._r_idx[:, :max_nr, 0] = torch.where(r_valid, perm_r, torch.full_like(perm_r, -1))
            self._r_w[:, :max_nr, 0] = r_valid.to(torch.float32)
            self._r_owner[:, :max_nr] = torch.where(r_valid, perm_r, torch.full_like(perm_r, -1))
            self._r_alive[:, :max_nr] = r_valid.to(torch.uint8)

        self._ret_cnt.copy_(L - head_nr)

        self._base_nc = torch.full((H,), L, dtype=torch.int32, device=dev)
        # Append beyond the padded prefix to avoid racing reads on shorter heads.
        self._base_nr = torch.full_like(head_nr, max_nr)
        self._max_base_nc = L
        self._max_base_nr = max_nr
        self._step_offset = 0
        self._decode_steps = 0

        # Async compaction sweep covers [8 .. L) in bounded micro-batches!
        self._snap_nc = L
        self._cursor = min(8, L)
        self._pending = None
        self._sweep_compacted = False

        max_tiles = triton.cdiv(cap_c, 64)
        self._mu_ripple = torch.zeros((H, cap_c), dtype=torch.float32, device=dev)
        self._tmp = torch.empty((H, max_tiles, 65), dtype=torch.float32, device=dev)
        self._out = torch.empty((H, 64), dtype=torch.float32, device=dev)
        self._head_tiles = torch.empty((H,), dtype=torch.int32, device=dev)
        self._max_new_tokens = max_new_tokens
        self._track_snapshot_storage()

    def _track_snapshot_storage(self) -> None:
        """Protect base storage when the caller drops a cache with a reader in flight."""
        if self._comp_stream is None:
            return
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor) and name.startswith(
                (
                    "_c_",
                    "_r_",
                    "_h_idx",
                    "_bound_over_tau",
                    "_bound_tensor",
                    "_sharing_counts",
                    "_mid_cnt",
                    "_far_cnt",
                )
            ):
                value.record_stream(self._comp_stream)

    def _launch_layer_scan(self) -> None:
        """All eligible rows this turn. The batch size limits workspace only."""
        n = self._max_base_nc + self._step_offset
        nr = self._max_base_nr + self._step_offset
        self._layer_scans += 1
        self._cursor = self._snap_nc
        if n <= 8:
            return

        # One eligibility pass. Pack a rectangular list on device, padding
        # shorter heads with distinct ineligible rows (rechecked below).
        priority = sharing_triton.layer_priority(self, n, nr)
        lengths = (priority >= 0).sum(1)
        width = int(lengths.max().item())
        self._layer_candidates += lengths
        if not width:
            return
        # The first pass can be dense. Do not exclude the whole bank from
        # receiving by nominating every non-anchor as a source at once.
        groups = triton.cdiv(width, self.cfg.async_budget)
        if width == n - 8 and width > 1:
            groups = max(groups, 2)
        stream = self._comp_stream
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream(self.device))
            priority.record_stream(stream)
            self._clock.record_stream(stream)
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            if groups == 1:
                order = priority.topk(width, dim=1, sorted=False).indices
            else:
                order = torch.argsort((priority < 0).byte(), dim=1, stable=True)[:, :width]
            for group in range(groups):
                atoms = order[:, group::groups].contiguous()
                if not self._launch_stage_a_microbatch(refresh=True, selection=atoms):
                    raise RuntimeError("Layer scan already has a reader")
                if group + 1 < groups:
                    # Dependent batches must see earlier transfers. Fence only
                    # these writes, leaving the final read-only batch in flight.
                    self._try_commit_pending(blocking=True)
                    if group + 2 == groups and stream is not None:
                        self._layer_fence = stream.record_event()

    def _wait_layer_writes(self):
        if self._layer_fence is not None:
            torch.cuda.current_stream(self.device).wait_event(self._layer_fence)
            self._layer_fence = None

    def _launch_stage_a_microbatch(
        self, refresh: bool = False, selection: Optional[torch.Tensor] = None
    ) -> bool:
        """Launch one prompt stripe or one rolling batch of eligible atoms."""
        if self._pending is not None:
            return False
        H, dev = self.H, self.device
        N = self._max_base_nc + self._step_offset if refresh else self._snap_nc
        if N <= 8 or (not refresh and self._cursor >= N):
            return False
        budget = int(self.cfg.async_budget)
        cycle = refresh and self.cfg.scan_every > 0
        if selection is not None:
            M, stripe, stripes = selection.shape[1], 0, 1
        elif cycle:
            # Freeze only the source range. Destinations and ripple bounds
            # include all arrivals through the current step. Keep eight anchors.
            if not self._cycle_stop:
                self._cycle_stop = N
            stripes = triton.cdiv(self._cycle_stop - 8, budget)
            stripe = self._cycle_stripe
            M = (self._cycle_stop - 9 - stripe) // stripes + 1
            self._cycle_stripe += 1
        elif refresh:
            M = min(budget, N - 8)
            stripe, stripes = 0, 1  # rolling uses priority selection
        else:
            # Interleave positions so neighbors can receive from one another.
            stripes = triton.cdiv(N - 8, budget)
            stripe = (self._cursor - 8) // budget
            M = (N - 9 - stripe) // stripes + 1
            self._cursor = min(N, self._cursor + budget)
        nr = self._max_base_nr + (self._step_offset if refresh else 0)
        now = self._clock
        if self.cfg.use_simhash64 and self._hashed_until < N:
            lo, hi = compute_simhash64(self._c_k_sem[:, self._hashed_until : N])
            self._c_hlo[:, self._hashed_until : N] = lo
            self._c_hhi[:, self._hashed_until : N] = hi
            self._hashed_until = N

        # Record GPU-side dependency so compaction_stream sees any prior commit without stalling CPU
        ready_ev = torch.cuda.Event()
        if self._comp_stream is not None:
            ready_ev.record(torch.cuda.current_stream(dev))

        ctx = torch.cuda.stream(self._comp_stream) if self._comp_stream is not None else nullcontext()
        with ctx:
            if self._comp_stream is not None:
                self._comp_stream.wait_event(ready_ev)

            if self._comp_stream is not None:
                now.record_stream(self._comp_stream)
            fused = self.cfg.fused_stripes and self.cfg.use_simhash64 and self.cfg.shard_width is None
            if fused:
                (
                    cand_atoms,
                    cand_mid,
                    cand_r_pos,
                    valid_row,
                    cand_mu,
                    cand_v,
                    cand_k,
                    cand_lo,
                    cand_hi,
                    tested,
                    raw,
                    forbid,
                ) = sharing_triton.prepare(
                    self, N, nr, now, M, stripe, stripes, refresh and not cycle, cycle, selection
                )
                cand_eps_v = torch.full_like(cand_mu, float(self.cfg.eps_v))
            else:
                mass = self._c_mu_far[:, :N] + self._c_mu_near[:, :N]
                b = modulation_envelope(
                    self._r_idx[:, :nr],
                    self._r_w[:, :nr],
                    self._r_norm[:, :nr],
                    self._r_G[:, :nr],
                    now,
                    mass,
                    self._bound_over_tau,
                )
                owners = self._r_owner[:, :nr]
                reverse = torch.full((H, N), -1, device=dev, dtype=torch.long)
                rpos = torch.arange(nr, device=dev).expand(H, -1)
                reverse.scatter_reduce_(
                    1, owners.clamp_min(0), torch.where(owners >= 0, rpos, -1), reduce="amax"
                )
                alive = self._c_alive[:, :N] != 0
                deg = self._c_ripple_deg[:, :N]
                # Direct owners transfer their unit ripple plus any far mass.
                # Keep already shared destinations until their incoming links retire.
                mid = (deg == 1) & (reverse >= 0)
                far = (deg == 0) & (self._c_far_tested[:, :N] == 0)
                if cycle:
                    far = deg == 0  # New receivers may now be available.
                eligible = alive & (mid | far)
                eligible[:, :8] = False
                if refresh and not cycle:
                    # Retry after appreciable damping or retirement.
                    last = self._c_last_envelope[:, :N]
                    eligible &= far | (last == 0) | (b <= 0.5 * last)
                    priority = torch.where(far, 3.0, torch.where(last == 0, 2.0, 1.0)) + 0.5 / (1.0 + b)
                    cand_atoms = (
                        selection
                        if selection is not None
                        else priority.masked_fill(~eligible, -1.0).topk(M, dim=1, sorted=False).indices
                    )
                else:
                    cand_atoms = (
                        (8 + stripe + stripes * torch.arange(M, device=dev)).expand(H, -1).contiguous()
                    )
                valid_row = eligible.gather(1, cand_atoms)
                cand_mid = mid.gather(1, cand_atoms).to(torch.int8)
                cand_r_pos = reverse.gather(1, cand_atoms)
                tested = b.gather(1, cand_atoms)
                cand_k = self._c_k_sem[self._h_idx, cand_atoms]
                cand_mu = mass.gather(1, cand_atoms)
                cand_v = self._c_u[self._h_idx, cand_atoms] / cand_mu.clamp_min(1e-12).unsqueeze(-1)
                cand_eps_v = torch.full_like(cand_mu, float(self.cfg.eps_v))
                forbid = ~alive
                forbid.scatter_(1, cand_atoms, valid_row | forbid.gather(1, cand_atoms))

            # Optional sharded window vs full 8B/atom SimHash scan
            s_col = 0
            e_col = N
            if self.cfg.shard_width is not None and self.cfg.shard_width < N:
                s_col = self._shard_cursor
                e_col = min(N, s_col + int(self.cfg.shard_width))
                self._shard_cursor = 0 if e_col >= N else e_col

            # Top-8 kernels pad missing neighbors. Never fit a padded row.
            # Unsharded selections always retain eight protected anchors.
            if not fused:
                valid_row &= (~forbid[:, s_col:e_col]).sum(1, keepdim=True) >= 8
            if self.cfg.use_simhash64:
                if not fused:
                    cand_lo = self._c_hlo.gather(1, cand_atoms)
                    cand_hi = self._c_hhi.gather(1, cand_atoms)
                nbr_idx = batched_simhash64_topk8(
                    cand_k,
                    cand_lo,
                    cand_hi,
                    self._c_k_sem,
                    self._c_hlo,
                    self._c_hhi,
                    forbid,
                    N,
                    valid_row=valid_row,
                    start_col=s_col,
                    end_col=e_col,
                )
            else:
                forbid[:, :s_col] = True
                forbid[:, e_col:] = True
                # Exact Top-8 over the same eligible set.
                sim = torch.bmm(cand_k, self._c_k_sem[:, :N].transpose(1, 2))
                nbr_idx = batched_topk8(sim, forbid, valid_row=valid_row)

            accepted_u8, c_out = batched_fit_gate8_readonly(
                cand_k,
                self._c_k_sem,
                nbr_idx,
                cand_v,
                self._c_u,
                cand_mu,
                self._c_mu_far,
                self._c_mu_near,
                cand_eps_v,
                valid_row,
                self.tau,
                self.cfg.eps_k,
                iters=self.cfg.nnls_iters,
                check_applied=True,
            )
            if fused:
                counts = sharing_triton.certify(
                    self, accepted_u8, c_out, nbr_idx, cand_v, cand_mu, tested, raw, cand_mid, refresh
                )
            else:
                safe, _ = response_gate(
                    cand_atoms, nbr_idx, c_out, mass, self._c_u, cand_v, b, self.cfg.response_tol
                )
                accepted = accepted_u8.bool() & safe
                hits_active = ((c_out > 0) & (deg[self._h_idx[:, :, None], nbr_idx] > 0)).any(-1)
                counts = torch.stack(
                    (
                        (accepted & hits_active & ~cand_mid.bool()).sum(),
                        (accepted & hits_active & cand_mid.bool()).sum(),
                        (accepted & ~hits_active & cand_mid.bool()).sum(),
                        (accepted & refresh).sum(),
                        (accepted_u8.bool() & ~safe).sum(),
                    )
                )
                accepted_u8 = accepted.byte()

            done_ev = torch.cuda.Event()
            done_ev.record(
                self._comp_stream if self._comp_stream is not None else torch.cuda.current_stream(dev)
            )

        self._pending = _PendingAsyncJob(
            counts=counts,
            tested_envelope=tested,
            valid_row=valid_row,
            cand_atoms=cand_atoms,
            cand_is_mid=cand_mid,
            cand_r_pos=cand_r_pos,
            cand_mu=cand_mu,
            cand_v=cand_v,
            nbr_idx=nbr_idx,
            accepted_u8=accepted_u8,
            c_out=c_out,
            done_event=done_ev,
        )
        return True

    def _try_commit_pending(self, blocking: bool = False) -> bool:
        """Poll the reader or queue a stream wait when explicitly draining."""
        job = self._pending
        if job is None:
            return False
        if not blocking and not job.done_event.query():
            return False
        if blocking:
            torch.cuda.current_stream(self.device).wait_event(job.done_event)

        M = job.cand_atoms.shape[1]
        with torch.cuda.device(self.device):
            _batched_coarsen_apply_finish_kernel[(self.H * M,)](
                job.accepted_u8,
                job.valid_row.to(torch.uint8).contiguous(),
                job.cand_atoms,
                job.cand_is_mid,
                job.cand_r_pos,
                job.cand_mu,
                job.cand_v,
                job.nbr_idx.contiguous(),
                job.c_out,
                self._c_alive,
                self._c_mu_far,
                self._c_mu_near,
                self._c_u,
                self._c_ripple_deg,
                self._r_idx,
                self._r_w,
                self._r_owner,
                self._mid_cnt,
                self._far_cnt,
                M,
                self.cap_c,
                self.cap_r,
                num_warps=2,
            )
        self._sharing_counts += job.counts
        if self.cfg.fused_stripes:
            sharing_triton.mark_tested(self, job, M)
        else:
            self._c_far_tested.scatter_(
                1,
                job.cand_atoms,
                torch.where(
                    job.valid_row & ~job.cand_is_mid.bool(), 1, self._c_far_tested.gather(1, job.cand_atoms)
                ),
            )
            self._c_last_envelope.scatter_(
                1,
                job.cand_atoms,
                torch.where(
                    job.valid_row, job.tested_envelope, self._c_last_envelope.gather(1, job.cand_atoms)
                ),
            )
        # Ensure PyTorch's caching allocator does not recycle comp_stream tensors before inference_stream finishes
        if self._comp_stream is not None:
            cur_s = torch.cuda.current_stream(self.device)
            for t in (
                job.counts,
                job.tested_envelope,
                job.valid_row,
                job.cand_atoms,
                job.cand_is_mid,
                job.cand_r_pos,
                job.cand_mu,
                job.cand_v,
                job.nbr_idx,
                job.accepted_u8,
                job.c_out,
            ):
                t.record_stream(cur_s)
        self._pending = None
        self._commits_done += 1
        if self._cycle_stop and self._cycle_stripe * self.cfg.async_budget >= self._cycle_stop - 8:
            self._cycles += 1
            self._cycle_stripe = self._cycle_stop = 0
        return True

    @torch.no_grad()
    def compact_per_head_and_shrink(self, extra_steps: Optional[int] = None) -> None:
        """Pack C and R, remap live links and invalidate the index. This can synchronize."""
        self._wait_layer_writes()
        # Ensure any in-flight Stage A is committed before remapping indices
        if self._pending is not None:
            self._try_commit_pending(blocking=True)

        H = self.H
        dev = self.device
        extra = max(0, self._max_new_tokens - self._decode_steps) + 64 if extra_steps is None else extra_steps
        cur_nc = self._max_base_nc + self._step_offset
        cur_nr = self._max_base_nr + self._step_offset

        # 1. Per-head content compaction
        live_c = self._c_alive[:, :cur_nc] != 0
        head_nc = live_c.sum(dim=1).to(torch.int32)
        max_nc = int(head_nc.max().item()) if cur_nc > 0 else 0
        new_cap_c = max(max_nc + extra, 256)

        if cur_nc > 0:
            perm_c = torch.argsort(self._c_alive[:, :cur_nc], dim=1, descending=True, stable=True)[:, :max_nc]
            remap = torch.full((H, cur_nc), -1, dtype=torch.int64, device=dev)
            ar_c = torch.arange(max_nc, device=dev, dtype=torch.int64).unsqueeze(0).expand(H, -1)
            remap.scatter_(1, perm_c, ar_c)
            h_idx = self._h_idx

            def _shrink_c(old: torch.Tensor) -> torch.Tensor:
                out = torch.zeros((H, new_cap_c, *old.shape[2:]), dtype=old.dtype, device=dev)
                if max_nc > 0:
                    out[:, :max_nc] = old[h_idx, perm_c]
                return out

            self._c_k_sem = _shrink_c(self._c_k_sem)
            self._c_u = _shrink_c(self._c_u)
            self._c_mu_far = _shrink_c(self._c_mu_far)
            self._c_mu_near = _shrink_c(self._c_mu_near)
            self._c_alive = _shrink_c(self._c_alive)
            self._c_far_tested = _shrink_c(self._c_far_tested)
            self._c_last_envelope = _shrink_c(self._c_last_envelope)
            self._c_ripple_deg = _shrink_c(self._c_ripple_deg)
            if self.cfg.use_simhash64:
                self._c_hlo = torch.empty((H, new_cap_c), device=dev, dtype=torch.int32)
                self._c_hhi = torch.empty_like(self._c_hlo)
                self._hashed_until = 0
            self.cap_c = new_cap_c

            if cur_nr > 0:
                r_idx = self._r_idx[:, :cur_nr]
                mapped_idx = remap.gather(1, r_idx.clamp(min=0).reshape(H, cur_nr * 8)).reshape(H, cur_nr, 8)
                self._r_idx[:, :cur_nr] = torch.where(r_idx >= 0, mapped_idx, r_idx)
                r_own = self._r_owner[:, :cur_nr]
                mapped_own = remap.gather(1, r_own.clamp(min=0))
                self._r_owner[:, :cur_nr] = torch.where(r_own >= 0, mapped_own, r_own)

        # 2. Per-head tight compaction of R
        live_r = self._r_alive[:, :cur_nr] != 0
        head_nr = live_r.sum(dim=1).to(torch.int32)
        max_nr = int(head_nr.max().item()) if cur_nr > 0 else 0
        new_cap_r = max(max_nr + extra, 256)

        if cur_nr > 0:
            perm_r = torch.argsort(self._r_alive[:, :cur_nr], dim=1, descending=True, stable=True)[:, :max_nr]
            h_idx = self._h_idx

            def _shrink_r(old: torch.Tensor, fill_val: float = 0.0) -> torch.Tensor:
                out = torch.full((H, new_cap_r, *old.shape[2:]), fill_val, dtype=old.dtype, device=dev)
                if max_nr > 0:
                    out[:, :max_nr] = old[h_idx, perm_r]
                return out

            self._r_k_loc = _shrink_r(self._r_k_loc, 0.0)
            self._r_G = _shrink_r(self._r_G, 0.0)
            self._r_norm = _shrink_r(self._r_norm, 0.0)
            self._r_idx = _shrink_r(self._r_idx, -1)
            self._r_w = _shrink_r(self._r_w, 0.0)
            self._r_owner = _shrink_r(self._r_owner, -1)
            self._r_alive = _shrink_r(self._r_alive, 0)
            self.cap_r = new_cap_r

        self._base_nc = torch.full_like(head_nc, max_nc)
        # Append beyond the padded prefix to avoid racing reads on shorter heads.
        self._base_nr = torch.full_like(head_nr, max_nr)
        self._max_base_nc = max_nc
        self._max_base_nr = max_nr
        self._step_offset = 0
        self._snap_nc = max_nc
        self._cursor = max_nc  # Already compacted up to max_nc
        self._cycle_stop = self._cycle_stripe = 0  # remapped indices invalidate a partial pass
        self._sweep_compacted = True
        self._track_snapshot_storage()

        max_tiles = triton.cdiv(self.cap_c, 64)
        self._mu_ripple = torch.zeros((H, self.cap_c), dtype=torch.float32, device=dev)
        self._tmp = torch.empty((H, max_tiles, 65), dtype=torch.float32, device=dev)

    @torch.no_grad()
    def drain_compaction(self, compact: bool = True) -> int:
        """Deterministically run all remaining micro-batches to completion (useful for testing/idle flush)."""
        self._wait_layer_writes()
        rounds = 0
        if self.cfg.layer_scan and self._cursor < self._snap_nc and self._pending is None:
            before = self._commits_done
            self._launch_layer_scan()
            rounds = self._commits_done - before + int(self._pending is not None)
        while self._pending is not None or self._cursor < self._snap_nc:
            if self._pending is not None:
                self._try_commit_pending(blocking=True)
            if self._cursor < self._snap_nc:
                self._launch_stage_a_microbatch()
                rounds += 1
        if compact and not self._sweep_compacted:
            self.compact_per_head_and_shrink()
        return rounds

    @torch.no_grad()
    def decode_step(
        self,
        q_sem: torch.Tensor,  # (H, 32)
        k_sem: torch.Tensor,  # (H, 32)
        q_loc: torch.Tensor,  # (H, 32)
        k_loc: torch.Tensor,  # (H, 32)
        v: torch.Tensor,  # (H, 64)
        G_t: torch.Tensor,  # (H,)
        enable_async: bool = True,
    ) -> torch.Tensor:
        """Three attention kernels plus optional maintenance and one-time repacking."""
        H = self.H

        self._wait_layer_writes()
        # Step A: Non-blocking commit of previous Stage A ONLY if compaction_stream already finished!
        if enable_async:
            self._try_commit_pending(blocking=False)
            # If the full prefill sweep just finished & committed, trigger 1-time tight physical compaction!
            if (
                self.cfg.compact_on_sweep_done
                and (not self._sweep_compacted)
                and self._pending is None
                and self._cursor >= self._snap_nc
            ):
                self.compact_per_head_and_shrink()

        # Step B: 3-Launch Fused Split-K Flash-Decoding on main inference_stream
        step_off = self._step_offset
        max_old_nr = self._max_base_nr + step_off
        max_new_nc = self._max_base_nc + step_off + 1
        if max_new_nc > self.cap_c or max_old_nr >= self.cap_r:
            raise RuntimeError("Decode reserve exhausted. Increase max_new_tokens at prefill.")
        max_tiles_grid = triton.cdiv(max_new_nc, 64)
        max_tiles_buf = self._tmp.shape[1]

        with torch.cuda.device(self.device):
            _qnm2_decode_append_and_scatter_kernel[(H * (max_old_nr + 1),)](
                q_loc.contiguous(),
                k_sem.contiguous(),
                k_loc.contiguous(),
                v.contiguous(),
                G_t.contiguous(),
                self._base_nc,
                self._base_nr,
                self._head_tiles,
                self._c_k_sem,
                self._c_u,
                self._c_mu_far,
                self._c_mu_near,
                self._c_alive,
                self._c_far_tested,
                self._c_last_envelope,
                self._c_ripple_deg,
                self._r_k_loc,
                self._r_G,
                self._r_norm,
                self._r_idx,
                self._r_w,
                self._r_owner,
                self._r_alive,
                self._mu_ripple,
                step_off,
                max_old_nr,
                self.cap_c,
                self.cap_r,
                self.tau,
                num_warps=1,
                enable_fp_fusion=False,
            )
            _qnm2_decode_content_tiles_kernel[(H, max_tiles_grid)](
                q_sem.contiguous(),
                self._base_nc,
                self._c_k_sem,
                self._c_u,
                self._c_mu_far,
                self._c_mu_near,
                self._c_alive,
                self._mu_ripple,
                self._tmp,
                step_off,
                self.cap_c,
                max_tiles_buf,
                self.tau,
                BLOCK_N=64,
                num_warps=2,
                enable_fp_fusion=False,
            )
            _batched_decode_reduce_kernel[(H, 4)](
                self._tmp,
                self._head_tiles,
                self._out,
                max_tiles_buf * 65,
                BLOCK_T=64,
                num_warps=2,
                enable_fp_fusion=False,
            )

        self._step_offset += 1
        self._decode_steps += 1

        # Step C: maintenance after this layer has finished reading the bank.
        if enable_async:
            # Periodic lightweight ripple retirement for newly generated tokens
            # A pending job reads both mass buffers and degrees. Defer the
            # mutation to the first commit boundary without blocking decode.
            self._clock = G_t.contiguous()
            if self.cfg.layer_scan:
                if (self._decode_steps - 1) % self._layer_count != self._layer_index:
                    return self._out
                if self._pending is not None:
                    self._layer_skipped += 1
                    return self._out
                self._retire_due = True
            else:
                self._retire_due |= self._decode_steps % self.cfg.coarsen_every == 0
            if self._retire_due and self._pending is None:
                self._retire_due = False
                self._refresh_due = not (self.cfg.scan_every or self.cfg.layer_scan)
                cur_nr = self._max_base_nr + self._step_offset
                if cur_nr > 1:
                    with torch.cuda.device(self.device):
                        _batched_retire_ripples_kernel[(H * (cur_nr - 1),)](
                            self._r_G,
                            self._r_norm,
                            self._r_idx,
                            self._r_w,
                            self._r_owner,
                            self._r_alive,
                            G_t.contiguous(),
                            self._c_mu_far,
                            self._c_mu_near,
                            self._c_ripple_deg,
                            self._ret_cnt,
                            cur_nr,
                            self.cap_c,
                            self.cap_r,
                            float(self.cfg.eps_loc),
                            num_warps=1,
                        )

                    # A final float32 subtraction can leave a tiny signed mass.
                    self._c_mu_near.masked_fill_(self._c_ripple_deg == 0, 0.0)
            if self.cfg.layer_scan:
                self._launch_layer_scan()
            elif self.cfg.scan_every:
                # A late reader defers a launch. Never queue a catch-up burst.
                if self._pending is None and self._decode_steps >= self._next_scan:
                    if self._launch_stage_a_microbatch(refresh=self._cursor >= self._snap_nc):
                        self._next_scan = self._decode_steps + self.cfg.scan_every
            elif self._cursor < self._snap_nc:
                self._launch_stage_a_microbatch()
            elif self._pending is None and self._refresh_due:
                self._refresh_due = False
                self._launch_stage_a_microbatch(refresh=True)

        return self._out

    def stats(self) -> Dict[str, float]:
        self._wait_layer_writes()
        cur_nc = self._max_base_nc + self._step_offset
        cur_nr = self._max_base_nr + self._step_offset
        n_c_live = int((self._c_alive[:, :cur_nc] != 0).sum().item())
        live_r = self._r_alive[:, :cur_nr] != 0
        n_r_live = int(live_r.sum().item())
        n_links = int(((self._r_idx[:, :cur_nr] >= 0) & live_r.unsqueeze(-1)).sum().item())
        scalars = n_c_live * (self.d_sem + self.d_v + 1) + n_r_live * (self.d_loc + 1) + 2 * n_links
        return {
            "n_content": float(n_c_live),
            "n_ripples": float(n_r_live),
            "logical_scalars": float(scalars),
            "active_coarsened": float(self._mid_cnt.sum().item()),
            "far_to_active": int(self._sharing_counts[0]),
            "active_to_active": int(self._sharing_counts[1]),
            "active_to_inactive": int(self._sharing_counts[2]),
            "rolling_transfers": int(self._sharing_counts[3]),
            "mix_rejected": int(self._sharing_counts[4]),
            "far_coarsened": float(self._far_cnt.sum().item()),
            "ripples_retired": float(self._ret_cnt.sum().item()),
            "layer_scans": self._layer_scans,
            "layer_skipped": self._layer_skipped,
            "layer_candidates": int(self._layer_candidates.sum()) if self.cfg.layer_scan else 0,
            "completed_cycles": self._cycles,
            "commits_done": float(self._commits_done),
            "sweep_done": float(self._cursor >= self._snap_nc and self._pending is None),
            "compacted": float(self._sweep_compacted),
        }

    def physical_kv_bytes(self) -> int:
        """Allocated tensor capacity including metadata, padding and hash, excluding scratch."""
        return sum(
            t.numel() * t.element_size()
            for name, t in vars(self).items()
            if name.startswith(("_c_", "_r_", "_base_")) and isinstance(t, torch.Tensor)
        )

    def live_bytes(self) -> int:
        """Logical payload only, excluding metadata and spare capacity."""
        return int(self.stats()["logical_scalars"]) * 4

    def value_energy_fp64(self) -> float:
        """FP64 value energy of the stored FP32 values E_V = 0.5 * sum_alive mu_tot * ||U / mu_tot||^2."""
        self._wait_layer_writes()
        cur_nc = self._max_base_nc + self._step_offset
        alive = self._c_alive[:, :cur_nc] != 0
        mu = self._c_mu_far[:, :cur_nc].double() + self._c_mu_near[:, :cur_nc].double()
        u = self._c_u[:, :cur_nc].double()
        safe_mu = torch.where(alive, mu.clamp(min=1e-12), torch.ones_like(mu))
        v = u / safe_mu.unsqueeze(-1)
        e = 0.5 * (mu * (v * v).sum(dim=-1))
        return float(torch.where(alive, e, torch.zeros_like(e)).sum().item())


@torch.no_grad()
def prefill_layers(
    model: QNMTransformerLM,
    prompt_ids: torch.Tensor,
    config: SharedCacheConfig,
    max_new_tokens: int = 256,
) -> Tuple[List[SharedLayerCache], List[torch.Tensor], torch.Tensor]:
    """Run dense prefill and register the async cache. No RKHS work before decode."""
    dev = prompt_ids.device
    comp_stream = torch.cuda.Stream(device=dev) if (config.use_async_stream and dev.type == "cuda") else None

    x = model.embed(prompt_ids)
    caches: List[SharedLayerCache] = []
    g_ends: List[torch.Tensor] = []

    for block in model.blocks:
        attn = block.attn
        xn = block.norm1(x)
        qs, ks, ql, kl, v, G = attn.compute_qkv_gamma(xn, offset=0)
        layer = SharedLayerCache(
            attn.n_heads,
            attn.d_sem,
            attn.d_loc,
            attn.d_v,
            attn.tau,
            config,
            dev,
            compaction_stream=comp_stream,
        )
        if config.q_loc_bound is None and attn.qk_norm_mode == "subspace":
            layer._bound_over_tau = (
                attn.d_loc**0.5 / attn.tau
            ) * attn.q_loc_norm.weight.detach().abs().amax()
        layer.load_prompt(
            ks[0].float(), kl[0].float(), v[0].float(), G[0].float(), max_new_tokens=max_new_tokens
        )
        layer._layer_index, layer._layer_count = len(caches), len(model.blocks)
        if config.scan_every and config.stagger_scans:
            layer._next_scan += len(caches) * config.scan_every // len(model.blocks)
        caches.append(layer)
        g_ends.append(G[0, :, -1].float().contiguous())

        x = x + prefill_attention(attn, qs, ks, ql, kl, v, G)
        del qs, ks, ql, kl, v, G
        x = x + block.ffn(block.norm2(x))

    logits = model._project_logits(model.final_norm(x[:, -1:, :]))[0, 0]
    return caches, g_ends, logits
