"""Reference checks for sort-free projection, fused RKHS gates and compact storage."""
import pytest
import torch

from qnm_rope import HAS_TRITON, QNMDualZoneCache, project_subsimplex, solve_subsimplex_rkhs_nnls


def test_active_set_identity():
    gen = torch.Generator().manual_seed(177)
    x = torch.randn(2048, 8, generator=gen, dtype=torch.float64).clamp_min(0)
    x[:5] = torch.tensor([[0.] * 8, [.125] * 8, [.01] * 8, [.5] * 8, [2., 1.] + [0.] * 6])
    excess = (x[:, None, :] - x[:, :, None]).clamp_min(0).sum(-1)
    keep = (excess < 1) & (x > 0)
    theta = ((keep * x).sum(-1) - 1).clamp_min(0) / keep.sum(-1).clamp_min(1)
    torch.testing.assert_close((x - theta[:, None]).clamp_min(0), project_subsimplex(x),
                               atol=2e-15, rtol=0)


def test_zone_growth_preserves_live_rows():
    torch.manual_seed(5)
    kwargs = dict(d_sem=4, d_loc=4, d_v=8, tau=3., nnls_m=4, absorb_batch=1000,
                  eps_loc=.1, max_capacity=2048, dtype=torch.float64)
    ref = QNMDualZoneCache(**kwargs)
    opt = QNMDualZoneCache(**kwargs, compact_cache=True, fused_rkhs=True)
    for i in range(12):
        batch = [torch.randn(64, width, dtype=torch.float64) for width in [4, 4, 4, 4, 8]]
        g = .015 * torch.arange(64*i, 64*(i+1), dtype=torch.float64)
        torch.testing.assert_close(ref.step_chunk(*batch, g), opt.step_chunk(*batch, g), atol=0, rtol=0)
    assert opt.n_sem > 256 and opt.n_loc > 128
    assert opt.storage_bytes < ref.storage_bytes
    assert ref.flush_absorption() == opt.flush_absorption()
    assert opt.value_energy() == ref.value_energy()


cuda = pytest.mark.skipif(not (HAS_TRITON and torch.cuda.is_available()), reason="requires CUDA/Triton")


@cuda
def test_fused_solver_fp32():
    torch.manual_seed(141)
    x = torch.randn(131, 32, device="cuda")
    a = x[:, None] + .25 * torch.randn(131, 8, 32, device="cuda")
    a[:4] = x[:4, None]
    a[4:7] = 0.
    a[7:11] = -x[7:11, None]
    ref, err = solve_subsimplex_rkhs_nnls(x, a, 8., 25)
    c, e = solve_subsimplex_rkhs_nnls(x, a, 8., 25, fused=True)
    assert (c >= 0).all() and (c.sum(-1) <= 1.000001).all()
    torch.testing.assert_close(c, ref, atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(e.square(), err.square(), atol=3e-6, rtol=1e-5)


@cuda
@pytest.mark.parametrize("reject", [0, 7, 31])
def test_fused_batch_shared_destinations_and_ward_gate(reject):
    torch.manual_seed(42)
    n, base = 31, 9
    keys = torch.randn(base+n, 32, device="cuda")
    keys[base:] = keys[0] + .03 * torch.randn_like(keys[base:])
    values = .01 * torch.randn(base+n, 64, device="cuda")
    values[base:base+reject] += 3.
    caches = []
    for fused in [False, True]:
        cache = QNMDualZoneCache(32, 32, 64, tau=8., eps_k=.35, eps_v=2.,
                                 device="cuda", fused_rkhs=fused, compact_cache=fused)
        cache._n_sem = n + base
        cache._sem_k_sem[:cache.n_sem] = keys
        cache._sem_v[:cache.n_sem] = values
        cache._sem_mu[:cache.n_sem] = 1.
        before = cache.value_energy()
        cache._absorb_batch(n)
        assert cache.total_absorbed == n - reject
        assert cache.value_energy() <= before + 1e-5
        assert (cache._sem_mu[:cache.n_sem] > 0).all()
        caches.append(cache)
    ref, opt = caches
    for attr in ref._far:
        torch.testing.assert_close(getattr(ref, attr)[:ref.n_sem], getattr(opt, attr)[:opt.n_sem],
                                   atol=4e-5, rtol=1e-5)


@cuda
def test_parallel_chunks_keep_order_and_pending_state():
    from qnm_rope.parallel_prefill import parallel_prefill

    torch.manual_seed(11)
    h, length = 4, 512
    # Heads include no migration, partial migration, and immediate migration.
    # Every input has head-interleaved strides, as in a linear projection.
    def rand(width):
        return torch.randn(length, h, width, device="cuda").transpose(0, 1)

    qs, ks, ql, kl, v = rand(32), rand(32), rand(32), rand(32), rand(64)
    ks = ks * .04 + ks[:, :1]
    v.mul_(.02)
    kl[2, ::3] *= .001
    kl[3].zero_()
    g = torch.tensor([0., .02, .01, .05], device="cuda")[:, None] * torch.arange(length, device="cuda")
    args = qs, ks, ql, kl, v, g

    def make():
        return QNMDualZoneCache(32, 32, 64, tau=8., eps_k=.35, eps_v=2., device="cuda",
                                fused_rkhs=True, compact_cache=True)

    heads = [make() for _ in range(h)]
    out = torch.empty_like(v)
    assert parallel_prefill(*args, heads, out)
    for i, fast in enumerate(heads):
        ref = make()
        for t in range(0, length, 64):
            y = ref.step_chunk(*(a[i, t:t+64] for a in args))
            torch.testing.assert_close(out[i, t:t+64], y, atol=3e-6, rtol=1e-4)
        assert (fast.n_loc, fast.n_sem, fast.pending_migrated, fast.total_migrated, fast.total_absorbed) == (
            ref.n_loc, ref.n_sem, ref.pending_migrated, ref.total_migrated, ref.total_absorbed)
        for name in ref._near + ref._far:
            n = ref.n_loc if name in ref._near else ref.n_sem
            torch.testing.assert_close(getattr(fast, name)[:n], getattr(ref, name)[:n], atol=1e-5, rtol=2e-5)
        assert fast.flush_absorption() == ref.flush_absorption()


@cuda
def test_parallel_prefill_continues_into_decode():
    from qnm_rope import QNMTransformerConfig, QNMTransformerLM
    torch.manual_seed(137)
    cfg = QNMTransformerConfig(vocab_size=128, n_layers=2, max_seq_len=600, gamma_mode="static",
                               fused_rkhs=True, compact_cache=True, eps_loc=.6)
    model = QNMTransformerLM(cfg).cuda().eval()
    # The last 11 prompt tokens go through the standard partial-chunk path.
    ids = torch.randint(128, (1, 459), device="cuda")
    ref, a = model.generate(ids, max_new_tokens=4, temperature=0.)
    cfg.parallel_prefill = True
    out, b = model.generate(ids, max_new_tokens=4, temperature=0.)
    torch.testing.assert_close(out, ref)
    assert a["avg_loc_slots"] == b["avg_loc_slots"]
    assert a["avg_sem_slots"] == b["avg_sem_slots"]
    assert a["avg_migrated"] > 0


@cuda
def test_migration_plan_handles_threshold_equality_and_plateaus():
    from qnm_rope.parallel_prefill import _routes
    # At equality migration happens at the first available boundary, never
    # earlier than the chunk containing that token, even with a flat gamma.
    g = torch.zeros(2, 192, device="cuda")
    g[1, 64:] = 1.
    kl = torch.zeros(2, 192, 32, device="cuda")
    kl[:, :, 0] = 1.
    kl[1, :64, 0] = 2.
    when, order, plan, committed = _routes(g, kl, 1.)
    assert (when[0] == torch.arange(3).repeat_interleave(64).numpy()).all()
    assert (when[1, :128] == 1).all()
    assert (order[1] == torch.arange(192).numpy()).all()
    assert plan[:, 1, 3].tolist() == [0, 120, 64]
    assert committed.tolist() == [192, 192]


@cuda
def test_wide_near_field_falls_back_before_mutating_caches():
    from qnm_rope.parallel_prefill import parallel_prefill
    key = torch.ones(1, 2112, 32, device="cuda")
    v = torch.ones(1, 2112, 64, device="cuda")
    g = torch.zeros(1, 2112, device="cuda")
    cache = QNMDualZoneCache(32, 32, 64, tau=8., device="cuda", compact_cache=True, fused_rkhs=True)
    out = torch.zeros_like(v)
    assert not parallel_prefill(key, key, key, key, v, g, [cache], out)
    assert cache.total_tokens == 0 and cache.total_slots == 0
    assert torch.count_nonzero(out) == 0


@cuda
@pytest.mark.parametrize("near,far", [(0, 0), (64, 0), (0, 65), (67, 129), (128, 1025)])
def test_decode_tiles_share_one_softmax(near, far):
    import copy
    torch.manual_seed(124)
    cache = QNMDualZoneCache(32, 32, 64, tau=8., device="cuda", compact_cache=True)
    cache._ensure_cap(near, near=True)
    cache._ensure_cap(far)
    cache._n_loc, cache._n_sem = near, far
    for field in cache._near + cache._far:
        getattr(cache, field).normal_()
    cache._sem_mu.uniform_(.1, 4.)
    other = copy.deepcopy(cache)
    args = [torch.randn(n, device="cuda") for n in (32, 32, 32, 32, 64)]
    args.append(torch.tensor(3., device="cuda"))
    ref = cache.step(*args, enable_absorption=False)
    out = other.step(*args, enable_absorption=False, fused_decode=True)
    torch.testing.assert_close(out, ref, atol=2.e-6, rtol=2.e-5)
    for name in cache._near:
        torch.testing.assert_close(getattr(cache, name)[:near+1], getattr(other, name)[:near+1],
                                   atol=0, rtol=0)


@cuda
def test_decode_keeps_migration_and_absorption_boundaries():
    import copy
    torch.manual_seed(115)
    ref = [QNMDualZoneCache(32, 32, 64, tau=8., eps_loc=.1, eps_k=.35, eps_v=2.,
                            absorb_batch=8, device="cuda", fused_rkhs=True) for _ in range(3)]
    fast = copy.deepcopy(ref)
    for t in range(34):
        g = torch.tensor([0., .5, 1.], device="cuda") * t
        for i, (a, b) in enumerate(zip(ref, fast)):
            args = [torch.randn(n, device="cuda") for n in (32, 32, 32, 32, 64)]
            args[1].mul_(.02)
            args[4].mul_(.02)
            if t % 3 == 1:
                args[3].zero_()
            y = a.step(*args, g[i])
            z = b.step(*args, g[i], check_migrate=False, fused_decode=True)
            torch.testing.assert_close(y, z, atol=2.e-6, rtol=2.e-5)
        QNMDualZoneCache.migrate_decode_heads(fast, g)
        for a, b in zip(ref, fast):
            assert (a.n_loc, a.n_sem, a.pending_migrated, a.total_absorbed) == (
                b.n_loc, b.n_sem, b.pending_migrated, b.total_absorbed)
            torch.testing.assert_close(a._loc_G[:a.n_loc], b._loc_G[:b.n_loc])
            torch.testing.assert_close(a._sem_k_sem[:a.n_sem], b._sem_k_sem[:b.n_sem])
    assert sum(h.total_absorbed for h in fast) > 0
