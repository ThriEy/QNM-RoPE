"""B=1 FP32 decode on a fixed ClimbMix continuation; excludes prefill and cache cloning."""
import argparse
import copy
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from experiments.eval_15m_suite import load_15m_checkpoint
from experiments.eval_v16_matched_cache import C, ROOT
from qnm_rope import HAS_TRITON


def forward(model, ids, state=None, offset=0, compress=True):
    x = model.embed(ids)
    result = []
    for i, block in enumerate(model.blocks):
        caches, g = state[i] if state else (None, None)
        y, caches, g = block.attn.forward_dual_zone(
            block.norm1(x), caches=caches, offset=offset, gamma_prefix=g,
            enable_absorption=compress, **C)
        x = x + y
        x = x + block.ffn(block.norm2(x))
        result.append((caches, g))
    return model._project_logits(model.final_norm(x[:, -1:])), result


def measure(model, initial, tokens, offset, mode):
    state = copy.deepcopy(initial)
    model.cfg.fused_decode = mode != "serial"
    outputs = []
    torch.cuda.synchronize()
    start = perf_counter()
    for t in range(tokens.shape[1] - 1):
        y, state = forward(model, tokens[:, t:t+1], state, offset + t, mode != "dense")
        outputs.append(y)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    logits = torch.cat(outputs, dim=1)[0]
    caches = [h for heads, _ in state for h in heads]
    stats = dict(ms_per_token=elapsed * 1000 / len(outputs),
                 slots=sum(h.total_slots for h in caches),
                 allocated_bytes=sum(h.storage_bytes for h in caches),
                 nll=torch.nn.functional.cross_entropy(logits, tokens[0, 1:]).item())
    return logits, stats


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "ckpt_final.pt")
    ap.add_argument("--val-bin", type=Path)
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not HAS_TRITON or not torch.cuda.is_available():
        ap.error("requires CUDA and Triton")
    if min(args.steps, args.repeats, args.length) < 1:
        ap.error("positive length, steps and repeats required")
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    val = args.val_bin or json.loads(args.checkpoint.with_name("config.json").read_text())["args"]["val_bin"]
    n = args.length
    data = np.memmap(val, dtype=np.uint16, mode="r")[:n + args.steps + 1]
    assert len(data) == n + args.steps + 1
    ids = torch.tensor(data.astype(np.int64), device="cuda")[None]
    model = load_15m_checkpoint("qnm_rope", str(args.checkpoint), 32768, len(data), torch.device("cuda"))
    model.cfg.parallel_prefill = model.cfg.fused_rkhs = model.cfg.compact_cache = True
    modes = ["serial", "fused", "dense"]
    # Both compressed variants use independent copies of exactly the same initial cache.
    compressed = forward(model, ids[:, :n])[1]
    dense = forward(model, ids[:, :n], compress=False)[1]
    states = {"serial": compressed, "fused": compressed, "dense": dense}
    tokens = ids[:, n:]
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, length=n,
                  steps=args.steps, thresholds=C, trials=[])
    for k in modes:
        measure(model, states[k], tokens[:, :min(33, args.steps+1)], n, k)
    for i in range(args.repeats):
        trial, scores = {}, {}
        for k in modes[i % 3:] + modes[:i % 3]:
            scores[k], trial[k] = measure(model, states[k], tokens, n, k)
        a, b = scores["serial"], scores["fused"]
        trial.update(max_abs=(a-b).abs().max().item(), mean_abs=(a-b).abs().mean().item(),
                     top1_mismatch=(a.argmax(-1) != b.argmax(-1)).sum().item())
        print(trial, flush=True)
        report["trials"].append(trial)
    report["median_ms"] = {k: median(r[k]["ms_per_token"] for r in report["trials"]) for k in modes}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
