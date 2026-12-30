"""Paired FP32, B=1 QNM-S cache runs. No training. Run from the repository root.

python -m experiments.benchmark_rkhs --out runs/rkhs.json --length 4096 --repeats 3
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from experiments.eval_15m_suite import load_15m_checkpoint
from experiments.eval_v16_matched_cache import C, ROOT
from qnm_rope import HAS_TRITON, QNMDualZoneCache, solve_subsimplex_rkhs_nnls


def sync_time():
    torch.cuda.synchronize()
    return perf_counter()


def dense_heads(attn, x):
    """Uncompressed FP32 control. Batch heads, keep the same causal chunks and retain KV."""
    qs, ks, ql, kl, v, g = (a[0] for a in attn.compute_qkv_gamma(x))
    length = x.shape[1]
    out = torch.empty_like(v)
    pos = torch.arange(length, device=x.device)
    for start in range(0, length, 64):
        stop = min(start + 64, length)
        rows = slice(start, stop)
        content = torch.bmm(qs[:, rows], ks[:, :stop].transpose(1, 2))
        rotary = torch.bmm(ql[:, rows], kl[:, :stop].transpose(1, 2))
        decay = (g[:, :stop, None].transpose(1, 2) - g[:, rows, None]).clamp_max_(0).exp_()
        logits = content.addcmul_(decay, rotary).div_(attn.tau)
        logits.masked_fill_(pos[:stop] > pos[rows, None], -torch.inf)
        torch.bmm(logits.softmax(-1), v[:, :stop], out=out[:, rows])
    return attn.o_proj(out.transpose(0, 1).reshape(1, length, -1)), (ks, kl, v, g)


def prefill(model, ids, mode):
    # As in generate(), retain all 32 heads through the last logit. Exclude
    # the following numerical comparison and storage accounting from time.
    model.cfg.parallel_prefill = mode == "parallel"
    model.cfg.fused_rkhs = mode in ("fused", "parallel")
    model.cfg.compact_cache = mode in ("fused", "reference", "parallel")
    caches, dense = [], []
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    start = sync_time()
    x = model.embed(ids)
    for block in model.blocks:
        if mode == "dense_heads":
            out, state = dense_heads(block.attn, block.norm1(x))
            dense.extend(state)
        else:
            out, heads, _ = block.attn.forward_dual_zone(
                block.norm1(x), enable_absorption=(mode != "dense"), **C
            )
            caches.extend(heads)
        x = x + out
        x = x + block.ffn(block.norm2(x))
    last = model._project_logits(model.final_norm(x[:, -1:]))
    elapsed = sync_time() - start
    peak = torch.cuda.max_memory_allocated() - baseline
    # Compare hidden states everywhere and logits over the last 128 positions.
    tail = model._project_logits(model.final_norm(x[:, -128:]))
    stats = {
        "seconds": elapsed, "slots": sum(h.total_slots for h in caches),
        "near": sum(h.n_loc for h in caches), "absorbed": sum(h.total_absorbed for h in caches),
        "allocated_bytes": sum(h.storage_bytes for h in caches),
        "dense_live_bytes": len(caches) * ids.shape[1] * 129 * 4,
    }
    stats["peak_extra_bytes"] = peak
    if dense:
        records = model.cfg.n_heads * len(model.blocks) * ids.shape[1]
        stats.update(slots=records, near=records, dense_live_bytes=records * 129 * 4,
                     allocated_bytes=sum(a.untyped_storage().nbytes() for a in dense))
    return stats, x, tail, last


def audit(model, ids):
    """Replay identical candidate batches before and after fusion, outside prefill timing."""
    samples = []
    old = QNMDualZoneCache._absorb_batch
    batches = 0

    def capture(cache, count):
        nonlocal batches
        if batches % 19 == 0:
            end = cache.n_sem
            base = max(8, end - count)
            keys = cache._sem_k_sem
            tgt = keys[base:end].clone()
            idx = torch.topk(tgt @ keys[:base].T, 8, dim=-1).indices
            samples.append((tgt, keys[idx], cache.tau, cache._sem_mu[idx],
                            cache._sem_v[idx], cache._sem_v[base:end].clone()))
        batches += 1
        old(cache, count)

    with patch.object(QNMDualZoneCache, "_absorb_batch", capture):
        prefill(model, ids, "fused")

    def fit(fast):
        return [solve_subsimplex_rkhs_nnls(x, a, tau, 25, fused=fast)
                for x, a, tau, *_ in samples]

    def gates(rows):
        masks = []
        for (c, e), (_, _, _, mu, v, tgt) in zip(rows, samples):
            # All newly migrated candidates have unit mass.
            dm = torch.where(c > 1.e-4, c, 0.)
            dv = (v - tgt[:, None]).square().sum(-1)
            cost = .5 * (mu * dm / (mu + dm) * dv).sum(-1)
            masks.append((e <= C["eps_k"]) & (cost <= C["eps_v"]) & (dm > 0).any(-1))
        return torch.cat(masks)

    ref, fast = fit(False), fit(True)
    dt = {False: [], True: []}
    for i in range(5):
        for fused in (bool(i % 2), not bool(i % 2)):
            t = sync_time()
            fit(fused)
            dt[fused].append(1000 * (sync_time() - t) / len(samples))
    c, e = [torch.cat(items) for items in zip(*ref)]
    f, g = [torch.cat(items) for items in zip(*fast)]
    return {
        "batches": batches, "sample_batches": len(samples), "candidates": len(c),
        "max_abs_coeff": (f - c).abs().max().item(),
        "max_abs_squared_residual": (e.square() - g.square()).abs().max().item(),
        "different_gates": (gates(ref) != gates(fast)).sum().item(),
        "ref_ms_per_batch": dt[False], "fused_ms_per_batch": dt[True],
    }


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "ckpt_final.pt")
    ap.add_argument("--val-bin", type=Path)
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fast-only", action="store_true", help="Storage scaling run without paired timing.")
    ap.add_argument("--parallel", action="store_true", help="Compare parallel prefill with serial fused and batched dense.")
    args = ap.parse_args()
    if not torch.cuda.is_available() or not HAS_TRITON:
        ap.error("requires CUDA and Triton")
    import triton
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    val = args.val_bin or json.loads(args.checkpoint.with_name("config.json").read_text())["args"]["val_bin"]
    data = np.memmap(val, dtype=np.uint16, mode="r")[:args.length]
    ids = torch.tensor(data.astype(np.int64), device="cuda")[None]
    model = load_15m_checkpoint("qnm_rope", str(args.checkpoint), 32768, args.length, torch.device("cuda"))
    cfg = model.cfg
    assert cfg.gamma_mode == "static" and (cfg.nnls_m, cfg.d_sem, cfg.d_v, cfg.absorb_batch) == (8, 32, 64, 64)
    assert len(data) == args.length and args.length >= 512 and args.repeats >= 1
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  length=len(data), thresholds=C, checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  input_sha256=hashlib.sha256(data).hexdigest(), trials=[])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    modes = ["fused"] if args.fast_only else ["reference", "fused", "dense"]
    if args.parallel:
        modes = ["parallel", "dense_heads"] if args.fast_only else ["fused", "parallel", "dense_heads"]
    for mode in modes:
        prefill(model, ids if args.parallel else ids[:, :512], mode)
    for i in range(args.repeats):
        outputs = {}
        for mode in modes[i % len(modes):] + modes[:i % len(modes)]:
            stats, *outputs_for_mode = prefill(model, ids, mode)
            outputs[mode] = outputs_for_mode
            report["trials"].append(dict(mode=mode, trial=i, **stats))
            print(mode, stats, flush=True)
        if not args.fast_only:
            r, f = (outputs["fused"], outputs["parallel"]) if args.parallel else (outputs["reference"], outputs["fused"])
            report.setdefault("comparison", []).append(dict(
                max_hidden=(r[0] - f[0]).abs().max().item(),
                max_tail_logit=(r[1] - f[1]).abs().max().item(),
                mean_tail_logit=(r[1] - f[1]).abs().mean().item(),
                top1_mismatch=(r[1].argmax(-1) != f[1].argmax(-1)).sum().item(),
            ))
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    if not args.fast_only and not args.parallel:
        report["solver"] = audit(model, ids)
        print(report["solver"], flush=True)
    report["median_seconds"] = {k: median(t["seconds"] for t in report["trials"] if t["mode"] == k) for k in modes}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
