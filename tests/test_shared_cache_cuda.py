"""CUDA checks for shared KV kernels, layer scheduling and graph replay."""

from __future__ import annotations

import math

import pytest
import torch

pytest.importorskip("triton")
if not torch.cuda.is_available() or torch.version.hip:
    pytest.skip("NVIDIA CUDA required", allow_module_level=True)

from qnm_rope.shared_cache import decode_step as step
from qnm_rope.shared_cache import prefill as shared_prefill
from qnm_rope.shared_cache.decode_triton import FullQNMDecodeCache
from qnm_rope.shared_cache.engine import SharedCacheConfig, SharedLayerCache
from qnm_rope.shared_cache.simhash import batched_simhash64_topk8, compute_simhash64


def test_simhash64_cpu_cuda_exact_and_angular_recall() -> None:
    """1. Triton 64-bit SimHash matches CPU bit-for-bit.
    2. Top-16 SimHash -> Exact Re-Rank Top-8 recovers high-cosine near-duplicates with >= 98% recall."""
    torch.manual_seed(123)
    dev = torch.device("cuda")
    H, N, M = 4, 2048, 32
    base_k = torch.nn.functional.normalize(torch.randn((H, N, 32), device=dev), dim=-1) * math.sqrt(32.0)

    # Bit-exact CPU vs CUDA hash check
    lo_gpu, hi_gpu = compute_simhash64(base_k)
    lo_cpu, hi_cpu = compute_simhash64(base_k.cpu())
    assert torch.equal(lo_gpu.cpu(), lo_cpu)
    assert torch.equal(hi_gpu.cpu(), hi_cpu)

    # Plant exact / near-identical clones at known indices so true Top-1 cosine > 0.99
    target_idx = torch.randint(0, N, (H, M), device=dev)
    h_ar = torch.arange(H, device=dev).unsqueeze(1)
    cand_k = base_k[h_ar, target_idx] + 0.05 * torch.randn((H, M, 32), device=dev)
    cand_lo, cand_hi = compute_simhash64(cand_k)
    forbid = torch.zeros((H, N), dtype=torch.bool, device=dev)

    nbr_idx = batched_simhash64_topk8(cand_k, cand_lo, cand_hi, base_k, lo_gpu, hi_gpu, forbid, N)
    # Check that planted near-duplicate is recovered as exact Top-1 neighbor!
    top1_hits = (nbr_idx[:, :, 0] == target_idx).float().mean().item()
    assert top1_hits >= 0.98, f"Expected >= 98% exact top-1 recovery on near-clones, got {top1_hits:.3f}"


def test_shared_prefill_exact_decode_equivalence() -> None:
    """With enable_async=False and eps_loc=0.0 (no retirement), SharedLayerCache matches
    FullQNMDecodeCache bit-closely (< 1e-4 FP32) over 16 autoregressive decode steps."""
    torch.manual_seed(42)
    dev = torch.device("cuda")
    H, L, T_gen = 4, 512, 16
    tau = 8.0

    k_sem = torch.nn.functional.normalize(torch.randn((H, L, 32), device=dev), dim=-1) * math.sqrt(32.0)
    k_loc = torch.nn.functional.normalize(torch.randn((H, L, 32), device=dev), dim=-1) * math.sqrt(32.0)
    v = torch.randn((H, L, 64), device=dev)
    G = torch.cumsum(torch.full((H, L), 0.02, device=dev), dim=-1)

    fc = FullQNMDecodeCache(H, 32, 32, 64, tau, L + T_gen + 32, dev)
    fc.prefill_load(k_sem, k_loc, G, v)

    cfg = SharedCacheConfig(eps_loc=0.0, use_async_stream=False)
    c21 = SharedLayerCache(H, 32, 32, 64, tau, cfg, dev)
    c21.load_prompt(k_sem, k_loc, v, G, max_new_tokens=T_gen)

    g_cur = G[:, -1].clone()
    max_diff = 0.0
    for _ in range(T_gen):
        g_cur = g_cur + 0.02
        qs = torch.randn((H, 32), device=dev)
        ks = torch.nn.functional.normalize(torch.randn((H, 32), device=dev), dim=-1) * math.sqrt(32.0)
        ql = torch.randn((H, 32), device=dev)
        kl = torch.nn.functional.normalize(torch.randn((H, 32), device=dev), dim=-1) * math.sqrt(32.0)
        vn = torch.randn((H, 64), device=dev)

        o_f = fc.decode_step(qs, ks, ql, kl, vn, g_cur)
        o_21 = c21.decode_step(qs, ks, ql, kl, vn, g_cur, enable_async=False)
        max_diff = max(max_diff, float((o_f - o_21).abs().max().item()))

    assert max_diff < 1e-4, f"Exact decode mismatch: {max_diff}"


def test_shared_async_compaction_energy_monotonicity_and_anytime_exactness() -> None:
    """Verify:
    1. Every async micro-batch commit strictly obeys FP64 value-energy monotonicity (E_V' <= E_V).
    2. Absorption counts reconcile with the live content bank.
    3. Attention output before vs after per-head physical compaction is bit-identical (< 1e-5)."""
    torch.manual_seed(7)
    dev = torch.device("cuda")
    H, L = 4, 1024
    tau = 8.0

    # Construct clustered semantic keys + values so many far merges occur
    centers_k = torch.nn.functional.normalize(torch.randn((H, 64, 32), device=dev), dim=-1) * math.sqrt(32.0)
    centers_v = torch.randn((H, 64, 64), device=dev) * 0.5
    assign = torch.randint(0, 64, (H, L), device=dev)
    h_ar = torch.arange(H, device=dev).unsqueeze(1)
    k_sem = centers_k[h_ar, assign] + 0.05 * torch.randn((H, L, 32), device=dev)
    v = centers_v[h_ar, assign] + 0.05 * torch.randn((H, L, 64), device=dev)
    k_loc = torch.nn.functional.normalize(torch.randn((H, L, 32), device=dev), dim=-1) * math.sqrt(32.0)
    G = torch.cumsum(torch.full((H, L), 0.05, device=dev), dim=-1)  # strong damping -> ~90% far retired

    cfg = SharedCacheConfig(
        eps_loc=0.05,
        eps_k=0.35,
        eps_v=2.0,
        async_budget=128,
        use_async_stream=True,
        use_simhash64=True,
        compact_on_sweep_done=False,
    )
    c21 = SharedLayerCache(H, 32, 32, 64, tau, cfg, dev)
    c21.load_prompt(k_sem, k_loc, v, G, max_new_tokens=64)

    # Audit FP64 value energy across EVERY single async micro-batch commit!
    e_prev = c21.value_energy_fp64()
    total_commits = 0
    while c21._pending is not None or c21._cursor < c21._snap_nc:
        if c21._cursor < c21._snap_nc and c21._pending is None:
            c21._launch_stage_a_microbatch()
        if c21._pending is not None:
            c21._try_commit_pending(blocking=True)
            total_commits += 1
            e_now = c21.value_energy_fp64()
            assert e_now <= e_prev + 1e-6, (
                f"FP64 energy violation at commit {total_commits}: {e_now} > {e_prev}"
            )
            e_prev = e_now

    st_before = c21.stats()
    assert st_before["far_coarsened"] > 2000, f"Expected heavy far merging on clustered data, got {st_before}"
    assert st_before["n_content"] < 0.4 * H * L
    assert st_before["n_content"] + st_before["active_coarsened"] + st_before["far_coarsened"] == H * L

    # Check exact attention equivalence BEFORE vs AFTER per-head physical compaction & shrink!
    qs = torch.randn((H, 32), device=dev)
    ks = torch.randn((H, 32), device=dev)
    ql = torch.randn((H, 32), device=dev)
    kl = torch.randn((H, 32), device=dev)
    vn = torch.randn((H, 64), device=dev)
    g_next = G[:, -1] + 0.05

    # Clone state before compaction by evaluating 1 decode step, rolling back step_offset, compacting, re-evaluating
    out_pre = c21.decode_step(qs, ks, ql, kl, vn, g_next, enable_async=False).clone()
    c21._step_offset -= 1
    c21._decode_steps -= 1
    c21._mu_ripple.zero_()

    c21.compact_per_head_and_shrink()
    out_post = c21.decode_step(qs, ks, ql, kl, vn, g_next, enable_async=False).clone()

    diff = float((out_pre - out_post).abs().max().item())
    assert diff < 1e-5, f"Compaction changed decode output by {diff}"
    assert c21.cap_c < L, f"Expected physical cap_c shrink below L={L}, got {c21.cap_c}"


def _small_cache(length, budget=16, **kwargs):
    dev = torch.device("cuda")
    cfg = SharedCacheConfig(async_budget=budget, **kwargs)
    cache = SharedLayerCache(2, 32, 32, 64, 8.0, cfg, dev)
    # Identical keys/values make all allowed transfers attractive.
    k = torch.ones(2, length, 32, device=dev)
    g = torch.arange(length, device=dev).float().expand(2, -1).contiguous()
    cache.load_prompt(k, k, k.repeat(1, 1, 2), g, max_new_tokens=8)
    return cache


@pytest.mark.parametrize("use_hash", [False, True])
def test_mixed_receivers_and_no_padding(use_hash):
    c = _small_cache(128, use_simhash64=use_hash)
    # Leave fewer than eight receivers in the first shard. A padded
    # neighbor must never receive mass, even if its key is a perfect fit.
    c.cfg.shard_width = 4
    c._launch_stage_a_microbatch()
    c._try_commit_pending(blocking=True)
    assert c.stats()["far_coarsened"] == 0
    c.cfg.shard_width = None
    c.drain_compaction(compact=False)
    assert c.stats()["far_coarsened"] > 0
    assert c.stats()["active_coarsened"] > 0
    check_links(c)
    c.compact_per_head_and_shrink()
    check_links(c)


def check_links(c):
    links = c._r_idx.flatten(1)
    valid = links >= 0
    assert torch.all(c._c_alive.gather(1, links.clamp_min(0))[valid] == 1)
    mass = torch.zeros_like(c._c_mu_near)
    mass.scatter_add_(1, links.clamp_min(0), c._r_w.flatten(1) * valid)
    torch.testing.assert_close(mass, c._c_mu_near, rtol=2e-6, atol=2e-6)
    degree = torch.zeros_like(c._c_ripple_deg).scatter_add_(1, links.clamp_min(0), valid.int())
    assert torch.equal(degree, c._c_ripple_deg)


def test_retirement_waits_for_commit(monkeypatch):
    c = _small_cache(128, coarsen_every=2)
    k = torch.ones(2, 32, device=c.device)

    def append(t):
        c.decode_step(k, k, k, k, k.repeat(1, 2), torch.full((2,), float(t), device=c.device))

    append(128)
    assert c._pending is not None
    before = c._ret_cnt.clone()
    with monkeypatch.context() as mp:
        mp.setattr(c, "_try_commit_pending", lambda blocking=False: False)
        append(129)
        assert c._retire_due and torch.equal(before, c._ret_cnt)
    c._try_commit_pending(blocking=True)
    append(130)
    c.drain_compaction()
    assert not c._retire_due and (c._ret_cnt > before).all()


def test_short_prompt_drain_and_reserve():
    c = _small_cache(8)
    assert c._cursor == c._snap_nc
    assert c.drain_compaction() == 0
    c._step_offset = c.cap_r
    k = torch.ones(2, 32, device=c.device)
    with pytest.raises(RuntimeError, match="reserve"):
        c.decode_step(k, k, k, k, k.repeat(1, 2), k[:, 0])
    with pytest.raises(ValueError, match="budget"):
        _small_cache(12, budget=0)


def fields(cache, qs, qr, now):
    """Independent FP64 read of both unnormalized sums for a packed or sparse state."""
    c = cache
    mask = c._c_alive.bool()
    idx = c._r_idx
    logits = (c._r_k_loc.double() * qr[:, None]).sum(-1) / c.tau
    w = (logits * (c._r_G.double() - now[:, None]).exp()).exp()
    effective = c._c_mu_far.double().clone()
    effective.scatter_add_(
        1, idx.flatten(1).clamp_min(0), (c._r_w.double() * w.unsqueeze(-1) * (idx >= 0)).flatten(1)
    )
    k = (c._c_k_sem.double() * qs[:, None]).sum(-1) / c.tau
    probs = torch.where(mask, k.exp() * effective, 0.0)
    mass = (c._c_mu_far.double() + c._c_mu_near.double()).clamp_min(1e-12)
    return probs.sum(-1), ((probs / mass).unsqueeze(-1) * c._c_u.double()).sum(1)


@pytest.mark.parametrize("use_hash", [True, False])
def test_partial_sharing_preserves_both_fields(use_hash):
    torch.manual_seed(123)
    dev = torch.device("cuda")
    H, L = 2, 64
    cfg = SharedCacheConfig(use_simhash64=use_hash, eps_loc=0.0, coarsen_every=1)
    c = SharedLayerCache(H, 32, 32, 64, 8.0, cfg, dev)
    # Eight different semantic groups. All 64 distinct rotary phases must survive.
    k = torch.eye(32, device=dev)[:8].repeat(H, L // 8, 1) * 4
    v = torch.randn(H, 8, 64, device=dev).repeat(1, L // 8, 1)
    r = torch.randn_like(k)
    g = torch.arange(L, device=dev).repeat(H, 1).float() * 0.015
    c.load_prompt(k, r, v, g, 16)
    # A direct owner has already received two units of identical far content.
    c._c_mu_far[:, 10] = 2.0
    c._c_u[:, 10] *= 3
    probes = [
        (torch.randn_like(r[:, 0]), torch.randn_like(r[:, 0]), g[:, -1] + age) for age in (0.0, 0.5, 5.0)
    ]
    ref = [fields(c, *args) for args in probes]
    c.drain_compaction()
    check_links(c)
    assert c.stats()["n_ripples"] == H * L and c.stats()["n_content"] == H * 8
    assert c.stats()["active_to_active"] == H * (L - 8)
    assert torch.allclose(c._c_mu_far.sum(1), torch.full((H,), 2.0, device=dev))
    assert not any(
        name.startswith("_r_") and isinstance(t, torch.Tensor) and t.shape[-1] == 64
        for name, t in vars(c).items()
        if isinstance(t, torch.Tensor) and t.ndim > 2
    )
    for args, reference in zip(probes, ref):
        torch.testing.assert_close(fields(c, *args), reference, atol=2e-5, rtol=2e-5)
    # Exercise actual fused decode on shared ripples, then retire them.
    qs, qr, now = probes[0]
    out = c.decode_step(qs, k[:, 0], qr, r[:, 0], v[:, 0], now, enable_async=False)
    z, m = fields(c, qs, qr, now)
    torch.testing.assert_close(out.double(), m / z[:, None], atol=2e-5, rtol=2e-5)
    c.cfg.eps_loc = 0.05
    c.decode_step(qs, k[:, 0], qr, r[:, 0], v[:, 0], now + 20)
    c.drain_compaction()
    check_links(c)
    assert c.stats()["n_ripples"] == H
    assert torch.allclose(c._c_mu_far.sum(1), torch.full((H,), L + 3.0, device=dev))


def test_decode_arrivals_join_shared_bank():
    c = _small_cache(96, coarsen_every=4)
    c.drain_compaction()
    old_count = c.stats()["n_content"]
    k = torch.ones(2, 32, device=c.device)
    for j in range(8):
        c.decode_step(k, k, k, k, k.repeat(1, 2), torch.full((2,), 95.0 + j, device=c.device))
        if (j + 1) % 4 == 0:
            c.drain_compaction()
    check_links(c)
    assert c.stats()["rolling_transfers"] > 0
    assert c.stats()["n_content"] < old_count + 16


def test_fused_prompt_stripes_match_reference():
    """Same snapshot, nonuniform clocks, partial stripes and competing receivers."""
    torch.manual_seed(37)
    dev = torch.device("cuda")
    H, L = 2, 519
    ix = torch.randint(32, (H, L), device=dev)
    heads = torch.arange(H, device=dev)[:, None]
    keys = torch.randn(H, 32, 32, device=dev)[heads, ix] + 0.03 * torch.randn(H, L, 32, device=dev)
    values = torch.randn(H, 32, 64, device=dev)[heads, ix] + 0.03 * torch.randn(H, L, 64, device=dev)
    g = torch.tensor([[0.025], [0.06]], device=dev) * torch.arange(L, device=dev)
    cache = SharedLayerCache(H, 32, 32, 64, 8.0, SharedCacheConfig(async_budget=97), dev)
    cache.load_prompt(keys, torch.randn_like(keys), values, g, 4)
    for refresh in [False] * math.ceil((L - 8) / cache.cfg.async_budget) + [True]:
        if refresh:
            cache.compact_per_head_and_shrink()
            cache._clock = cache._clock + 1.5
        cursor = cache._cursor
        cache.cfg.fused_stripes = False
        assert cache._launch_stage_a_microbatch(refresh=refresh)
        ref = cache._pending
        ref.done_event.synchronize()
        cache._pending = None
        cache._cursor = cursor
        cache.cfg.fused_stripes = True
        assert cache._launch_stage_a_microbatch(refresh=refresh)
        job = cache._pending
        job.done_event.synchronize()
        for field in (
            "cand_atoms",
            "valid_row",
            "cand_is_mid",
            "cand_r_pos",
            "nbr_idx",
            "accepted_u8",
            "counts",
        ):
            assert torch.equal(getattr(ref, field), getattr(job, field)), field
        for field in ("cand_v", "cand_mu", "tested_envelope", "c_out"):
            torch.testing.assert_close(getattr(ref, field), getattr(job, field), rtol=2e-6, atol=1e-6)
        assert cache._try_commit_pending(blocking=True)
    stats = cache.stats()
    assert min(stats[k] for k in ("far_to_active", "active_coarsened", "mix_rejected")) > 0
    check_links(cache)


@torch.no_grad()
def test_graph_live_position_and_clock_reset():
    from qnm_rope.model import QNMTransformerConfig, QNMTransformerLM
    from qnm_rope.shared_cache import GraphDecoder

    torch.manual_seed(20)
    model = (
        QNMTransformerLM(
            QNMTransformerConfig(n_layers=2, max_seq_len=160, vocab_size=128, gamma_mode="dynamic")
        )
        .cuda()
        .eval()
    )
    tokens = torch.randint(128, (1, 160), device="cuda")
    graph = GraphDecoder(model)
    for n, mode in [(128, "full"), (96, "hash512")]:
        caches, clocks, _ = prefill(model, tokens[:, :n], mode, 6)
        ref, ref_clocks, _ = prefill(model, tokens[:, :n], mode, 6)
        graph.reset(caches, clocks, n)
        for pos in range(n, n + 6):
            token = tokens[:, pos : pos + 1]
            for c in ref:
                if getattr(c, "_pending", None) is not None:
                    c._try_commit_pending(blocking=True)
            expected = step(model, ref, ref_clocks, token, pos)
            torch.testing.assert_close(graph.step(token), expected, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(graph.clocks, ref_clocks)


@pytest.mark.parametrize("fused", [True, False])
def test_cycle_coverage_and_arrivals(fused):
    # Leave holes in place to check addresses without a remap.
    c = _small_cache(
        43, budget=9, scan_every=2, compact_on_sweep_done=False, coarsen_every=3, fused_stripes=fused
    )
    k = torch.ones(2, 32, device=c.device)
    seen = []
    launches = []
    stop = prior = 0
    for t in range(1, 41):
        if c._pending is not None:
            c._try_commit_pending(blocking=True)
        if c._cycles != prior:
            assert sorted(seen) == list(range(8, stop))
            seen.clear()
            prior = c._cycles
        c.decode_step(k, k, k, k, k.repeat(1, 2), torch.full((2,), 42.0 + t, device=c.device))
        if c._pending is None:
            continue
        job = c._pending
        job.done_event.synchronize()
        launches.append(t)
        assert job.cand_atoms.shape[1] <= 9
        if c._cycle_stop:
            if not seen:
                stop = c._cycle_stop
                assert stop == 43 + t
            seen.extend(job.cand_atoms[0].tolist())
    assert launches == list(range(1, 41, 2))
    assert c._cycles >= 2 and c.stats()["rolling_transfers"] > 0
    assert c.drain_compaction(compact=False) == 0
    assert c._pending is None
    check_links(c)


def test_cycle_retries_far_and_restarts_after_pack():
    c = _small_cache(41, budget=8, scan_every=1)
    c.drain_compaction()
    k = torch.ones(2, 32, device=c.device)
    # Even an eight-anchor bank can grow again.
    for i in range(5):
        if c._pending:
            c._try_commit_pending(blocking=True)
        c.decode_step(k, k, k, k, k.repeat(1, 2), torch.full((2,), 41.0 + i, device=c.device))
    c.drain_compaction()
    assert c._cycles > 0
    check_links(c)
    with pytest.raises(ValueError, match="scan_every"):
        _small_cache(30, scan_every=-1)
    with pytest.raises(ValueError, match="unsharded"):
        _small_cache(30, scan_every=1, shard_width=16)


@pytest.mark.parametrize("fused", [True, False])
def test_cycle_revisits_rejected_far_sources(fused):
    c = _small_cache(96, budget=16, scan_every=1, fused_stripes=fused)
    # Emulate a previous rejection of these far atoms, then admit matches.
    c._c_far_tested[:, 8:60] = 1
    assert c._launch_stage_a_microbatch(refresh=True)
    job = c._pending
    job.done_event.synchronize()
    mask = job.cand_atoms < 60
    assert mask.any() and job.valid_row[mask].all() and job.accepted_u8[mask].any()
    c._try_commit_pending(blocking=True)
    check_links(c)


@torch.no_grad()
def test_cycle_staggered_layers():
    from qnm_rope.model import QNMTransformerConfig, QNMTransformerLM

    torch.manual_seed(5)
    model = QNMTransformerLM(QNMTransformerConfig(n_layers=2, max_seq_len=128, vocab_size=128)).cuda().eval()
    ids = torch.randint(128, (1, 128), device="cuda")
    caches, g, _ = prefill(model, ids[:, :72], "cycle64x2", 8)
    for j in range(8):
        for c in caches:
            if c._pending:
                c._try_commit_pending(blocking=True)
        step(model, caches, g, ids[:, 72 + j : 73 + j], 72 + j)
        assert [c._pending is not None for c in caches] == [j % 2 == 0, j % 2 == 1]
    for c in caches:
        c.drain_compaction()
        assert c._sweep_compacted and c._cycles >= 1
        check_links(c)


@pytest.mark.parametrize("fused", [True, False])
def test_layer_scan_all_candidates_and_retries(fused):
    c = _small_cache(83, budget=11, layer_scan=True, fused_stripes=fused)
    c._launch_layer_scan()
    c.drain_compaction(compact=False)
    assert c._commits_done == 7
    assert c.stats()["layer_candidates"] == 2 * 75
    assert c.stats()["n_content"] == 16
    check_links(c)
    c._launch_layer_scan()
    assert c._pending is None and c._layer_scans == 2
    with pytest.raises(ValueError, match="layer_scan"):
        _small_cache(24, layer_scan=True, scan_every=1)


def test_layer_scan_sparse_retry_and_padding():
    c = _small_cache(96, budget=4, layer_scan=True)
    # Disable merges so only newly eligible rows get scheduled next.
    c._c_u.normal_()
    c._launch_layer_scan()
    c.drain_compaction(compact=False)
    assert c.stats()["n_content"] == 192
    c._c_far_tested[0, 10:21] = 0
    c._c_far_tested[1, 30] = 0
    before = c._layer_candidates.clone()
    c._launch_layer_scan()
    c.drain_compaction(compact=False)
    assert (c._layer_candidates - before).tolist() == [11, 1]
    assert c._c_far_tested[:, 8:80].all()
    c._clock = c._clock + 2.0
    before = c.stats()["layer_candidates"]
    c._launch_layer_scan()
    c.drain_compaction(compact=False)
    assert c.stats()["layer_candidates"] > before
    check_links(c)


@torch.no_grad()
def test_layer_scan_round_robin_and_delayed_reader(monkeypatch):
    from qnm_rope.model import QNMTransformerConfig, QNMTransformerLM
    from qnm_rope.shared_cache import GraphDecoder

    torch.manual_seed(19)
    m = QNMTransformerLM(QNMTransformerConfig(n_layers=2, max_seq_len=128, vocab_size=128)).cuda().eval()
    ids = torch.randint(128, (1, 128), device="cuda")
    caches, g, _ = prefill(m, ids[:, :80], "layer", 8)
    decoder = GraphDecoder(m)
    decoder.reset(caches, g, 80)
    assert torch.isfinite(decoder.step(ids[:, 80:81])).all()
    assert [c._layer_scans for c in caches] == [1, 0]
    first = caches[0]._pending
    assert first is not None
    with monkeypatch.context() as mp:

        def defer(blocking=False):
            assert not blocking
            return False

        mp.setattr(caches[0], "_try_commit_pending", defer)
        for t in [81, 82]:
            assert torch.isfinite(decoder.step(ids[:, t : t + 1])).all()
        assert caches[0]._pending is first and caches[0]._layer_skipped == 1
    assert [c._layer_scans for c in caches] == [1, 1]
    for t in range(83, 88):
        torch.cuda.synchronize()
        assert torch.isfinite(decoder.step(ids[:, t : t + 1])).all()
    assert [c._layer_scans for c in caches] == [3, 4]
    for c in caches:
        c.drain_compaction()
        stats = c.stats()
        assert stats["n_content"] + stats["active_coarsened"] + stats["far_coarsened"] == c.H * 88
        check_links(c)


@torch.no_grad()
def prefill(model, prompt_ids, mode, max_new_tokens):
    from qnm_rope.shared_cache.decode_triton import prefill_attention

    if mode != "full":
        cfg = {
            "hash512": SharedCacheConfig(async_budget=512),
            "cycle64x2": SharedCacheConfig(async_budget=64, scan_every=2),
            "layer": SharedCacheConfig(layer_scan=True),
        }[mode]
        return shared_prefill(model, prompt_ids, max_new_tokens, cfg)
    L = int(prompt_ids.shape[1])
    device = prompt_ids.device
    max_cap = L + max_new_tokens + 64
    x = model.embed(prompt_ids)
    caches = []
    g_ends = []

    for block in model.blocks:
        attn = block.attn
        xn = block.norm1(x)
        qs, ks, ql, kl, v, G = attn.compute_qkv_gamma(xn, offset=0)
        fc = FullQNMDecodeCache(attn.n_heads, attn.d_sem, attn.d_loc, attn.d_v, attn.tau, max_cap, device)
        fc.prefill_load(ks[0].float(), kl[0].float(), G[0].float(), v[0].float())
        caches.append(fc)
        g_ends.append(G[0, :, -1].float().contiguous())
        x = x + prefill_attention(attn, qs, ks, ql, kl, v, G)
        del qs, ks, ql, kl, v, G
        x = x + block.ffn(block.norm2(x))

    next_tok = model._project_logits(model.final_norm(x[:, -1:, :])).argmax(dim=-1)
    del x
    return caches, g_ends, next_tok


@pytest.mark.parametrize("mode", ["static", "dynamic"])
def test_shared_generation(mode):
    from qnm_rope import QNMTransformerConfig, QNMTransformerLM

    torch.manual_seed(42)
    cfg = QNMTransformerConfig(vocab_size=128, n_layers=2, max_seq_len=128, gamma_mode=mode)
    model = QNMTransformerLM(cfg).cuda().eval()
    prompt = torch.randint(cfg.vocab_size, (1, 80), device="cuda")
    cache = SharedCacheConfig(layer_scan=True, async_budget=64)
    _, _, logits = shared_prefill(model, prompt, 4, cache)
    tokens, stats = model.generate(prompt, 4, temperature=0, shared_cache=cache)
    assert tokens.shape == (1, 84)
    assert torch.equal(tokens[:, :80], prompt)
    assert tokens[0, 80] == logits.argmax()
    assert stats["content_records"] + stats["absorbed"] == 84 * cfg.n_layers * cfg.n_heads
