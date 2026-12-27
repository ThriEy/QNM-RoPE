"""Inference-only QNM-S cache study. Run from the repository root via
python -m experiments.eval_v16_matched_cache --out-dir runs/stage3_ablations_s42/v16_matched --workers 4
Use --mode 8k for the eight long-text sequences. Each pair stays together. All policies use the same FP32 CPU model and 64-token chunks.
"""

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from experiments.eval_15m_suite import load_15m_checkpoint
from experiments.eval_causal_and_counterfactual import build_counterfactual_copy_pairs
from experiments.run_kv_and_mechanisms import run_fp64_energy_audit
from qnm_rope import absorption, evaluate_kv_compression, load_token_bytes

ROOT = Path("runs/stage3_ablations_s42/gamma_static_learnable")
C = {"eps_loc": 0.05, "eps_k": 0.35, "eps_v": 2.0}
B = {"eps_loc": 0.05, "eps_k": 0.25, "eps_v": 1.0}
POLICIES = (
    "full",
    "migrate",
    "C",
    "single",
    "h2o80",
    "cosine80",
    "window80",
    "stream80",
    "single_0.40",
    "single_0.45",
)
METHODS = {"h2o": "h2o", "cosine": "cosine_merge", "window": "sliding_window", "stream": "streaming_llm"}
SEED, PAIRS, GAP, SPAN, CUE = 2028, 24, 2048, 128, 16


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def initialize(folder, checkpoint, val_bin, token_bytes):
    global model, tb, mm, repeated, control, out
    torch.set_num_threads(1)
    torch.manual_seed(42)
    out = Path(folder)
    mm = np.memmap(val_bin, dtype=np.uint16, mode="r")
    tb = load_token_bytes(str(token_bytes))
    model = load_15m_checkpoint("qnm_rope", str(checkpoint), 32768, 8192, torch.device("cpu"))
    assert model.cfg.gamma_mode == "static" and model.cfg.absorb_batch == 64 and model.cfg.nnls_m == 8
    repeated, control = build_counterfactual_copy_pairs(mm, PAIRS, SPAN, GAP, SEED)
    assert torch.equal(repeated[:, SPAN:], control[:, SPAN:])
    assert torch.equal(repeated[:, -SPAN:], repeated[:, :SPAN])


def single_fit(k_target, k_neighbors, tau, iters):
    """Keep the same top-8 candidate set but send unit mass only to its top dot-product key.
    Compute the exact relative RKHS residual for c=e1 with the same numerical safeguards.
    """
    key = k_neighbors[:, 0]
    self_dot = (k_target * k_target).sum(-1) / tau
    neighbor_dot = (key * key).sum(-1) / tau
    cross = (key * k_target).sum(-1) / tau
    peak = torch.maximum(self_dot, torch.maximum(neighbor_dot, cross))
    ktt = (self_dot - peak).clamp(min=-60).exp().clamp(min=1e-12)
    kii = (neighbor_dot - peak).clamp(min=-60).exp()
    kti = (cross - peak).clamp(min=-60).exp()
    err = ((ktt - 2 * kti + kii).clamp(min=0) / ktt).sqrt()
    c = k_target.new_zeros(k_neighbors.shape[:2])
    c[:, 0] = 1
    return c, err


def predict(inp, policy):
    if policy == "migrate":
        # Disabling absorption would also disable migration. Keep 64-token chunks.
        with patch.object(model.cfg, "absorb_batch", inp.size(1) + 2):
            return evaluate_kv_compression(model, inp, method="qnm_dual_zone", **C)
    if policy in ("C", "B"):
        return evaluate_kv_compression(model, inp, method="qnm_dual_zone", **(C if policy == "C" else B))
    if policy.startswith("single"):
        k = float(policy.split("_")[1]) if "_" in policy else C["eps_k"]
        with patch.object(absorption, "solve_subsimplex_rkhs_nnls", single_fit):
            return evaluate_kv_compression(model, inp, method="qnm_dual_zone", **{**C, "eps_k": k})
    if policy == "full":
        return evaluate_kv_compression(model, inp, method="full")
    return evaluate_kv_compression(
        model, inp, method=METHODS[policy[:-2]], budget=round(inp.size(1) * int(policy[-2:]) / 100)
    )


@torch.inference_mode()
def measure(seq, policy, n_tail, check=False):
    # Only the scored positions need vocabulary projection. This leaves attention untouched.
    inputs, labels = seq[:, :-1], seq[0, -n_tail:]
    t0 = time.perf_counter()
    h = model.final_norm.register_forward_hook(lambda mod, args, result: result[:, -n_tail:])
    try:
        logits, stats = predict(inputs, policy)
    finally:
        h.remove()
    elapsed = time.perf_counter() - t0
    assert logits.shape[1] == n_tail
    if check and policy == "full":
        dense = model(inputs)[0, -n_tail:]
        diff = float((logits[0] - dense).abs().max())
        assert diff < 0.001, diff
        stats["max_delta_vs_dense"] = diff
    nll = F.cross_entropy(logits[0], labels, reduction="none")
    sizes = tb[labels]
    mask = sizes > 0
    bits = float(nll[mask].sum()) / math.log(2)
    nbytes = int(sizes[mask].sum())
    assert nbytes > 0 and math.isfinite(bits)
    if "avg_migrated" in stats:
        assert abs(stats["avg_total_slots"] + stats["avg_absorbed"] - inputs.size(1)) < 1e-6
        assert stats["avg_migrated"] > 0
        if policy == "migrate":
            assert stats["avg_absorbed"] == 0
        stats["logical_ratio"] = (129 * stats["avg_loc_slots"] + 97 * stats["avg_sem_slots"]) / (
            129 * inputs.size(1)
        )
    return dict(
        bits=bits,
        nbytes=nbytes,
        bpb=bits / nbytes,
        correct=int((logits[0].argmax(-1) == labels).sum()),
        tokens=n_tail,
        seconds=elapsed,
        **stats,
    )


@torch.inference_mode()
def execute(job):
    task, i = job
    if task == "audit":
        sample = torch.from_numpy(np.array(mm[:4096], dtype=np.int64)).unsqueeze(0)
        data = {}
        for label, cfg in (("C", C), ("B", B)):
            audit = run_fp64_energy_audit(model, sample[:, :-1], **cfg)
            data[label] = dict(**audit, **cfg, retention=1 - audit["total_absorbed"] / (4095 * 32))
            save(out / "energy.json", data)
        return data
    if task in ("4k", "8k"):
        length = 4096 if task == "4k" else 8192
        seq = torch.from_numpy(np.array(mm[i * length : (i + 1) * length], dtype=np.int64)).unsqueeze(0)
        policies = (
            ["full", "migrate", "C", "single"]
            if task == "4k"
            else ["full", "C", "single", "single_0.45"]
        )
        data = {p: measure(seq, p, 1024) for p in policies}
        save(out / f"{task}_{i:02d}.json", data)
        return {p: (row["retention_ratio"], row["bpb"]) for p, row in data.items()}
    result = {}
    for p in task.split(","):
        rows = {}
        for name, seq in (("repeat", repeated), ("control", control)):
            rows[name] = measure(seq[i : i + 1], p, SPAN - CUE, check=i == 0)
        assert rows["repeat"]["nbytes"] == rows["control"]["nbytes"]
        save(out / f"pair_{i:02d}_{p}.json", rows)
        result[p] = [
            round(sum(z["retention_ratio"] for z in rows.values()) / 2, 5),
            round(rows["control"]["bpb"] - rows["repeat"]["bpb"], 6),
            round(sum(z["seconds"] for z in rows.values()), 3),
        ]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "ckpt_final.pt")
    ap.add_argument("--val-bin")
    ap.add_argument("--token-bytes")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mode", choices=["pilot", "main", "audit", "extra", "8k"], default="main")
    ap.add_argument("--policies", nargs="+", default=list(POLICIES))
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(args.checkpoint.with_name("config.json").read_text())["args"]
    val = args.val_bin or cfg["val_bin"]
    tok = args.token_bytes or cfg["token_bytes"]
    settings = {
        "model_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(Path(val).read_bytes()).hexdigest(),
        "bytes_sha256": hashlib.sha256(Path(tok).read_bytes()).hexdigest(),
        "seed": SEED,
        "pairs": PAIRS,
        "gap": GAP,
        "span": SPAN,
        "cue": CUE,
        "chunk": 64,
        "dtype": "CPU float32",
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "C": C,
        "B": B,
    }
    if (out / "protocol.json").exists():
        assert settings == json.loads((out / "protocol.json").read_text())
    else:
        save(out / "protocol.json", settings)
    jobs = []
    if args.mode in ("audit", "main"):
        if not (out / "energy.json").exists() or "B" not in json.loads(
            (out / "energy.json").read_text()
        ):
            jobs.append(("audit", 0))
        if not (out / "4k_00.json").exists():
            jobs.append(("4k", 0))
    if args.mode in ("pilot", "main", "extra"):
        for i in range(2 if args.mode == "pilot" else PAIRS):
            missing = [p for p in args.policies if not (out / f"pair_{i:02d}_{p}.json").exists()]
            if missing:
                jobs.append((",".join(missing), i))
    if args.mode == "8k":
        jobs.extend(("8k", i) for i in range(8) if not (out / f"8k_{i:02d}.json").exists())
    if not jobs:
        return
    initargs = (out, args.checkpoint, val, tok)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(jobs)), initializer=initialize, initargs=initargs
    ) as pool:
        for job, result in zip(jobs, pool.map(execute, jobs)):
            print(round(time.perf_counter() - t0, 1), job, result, flush=True)


if __name__ == "__main__":
    main()
