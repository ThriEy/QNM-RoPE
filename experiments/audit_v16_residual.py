"""Observe the unmodified 4K C compression path. Audit effective transfer coefficients in FP64."""

import argparse
import hashlib
import json
import sys
from inspect import unwrap
from pathlib import Path

import numpy as np
import torch

from experiments import eval_v16_matched_cache as run


def residual(target, keys, tau, c):
    # Divide each kernel by K(target,target) before computing the squared distance.
    shift = (target * target).sum(-1)
    G = ((keys @ keys.transpose(1, 2) - shift[:, None, None]) / tau).exp()
    g = ((torch.bmm(keys, target[:, :, None]).squeeze(-1) - shift[:, None]) / tau).exp()
    return (1 - 2 * (c * g).sum(-1) + (c * (G @ c[:, :, None]).squeeze(-1)).sum(-1)).clamp(min=0).sqrt()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-bin")
    ap.add_argument("--token-bytes")
    args = ap.parse_args()
    folder = args.out_dir
    proto = json.loads((folder / "protocol.json").read_text())
    cfg = json.loads((run.ROOT / "config.json").read_text())["args"]
    val = Path(args.val_bin or cfg["val_bin"])
    tok = Path(args.token_bytes or cfg["token_bytes"])
    ckpt = run.ROOT / "ckpt_final.pt"
    for key, path in (("model", ckpt), ("val", val), ("bytes", tok)):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == proto[key + "_sha256"]
    run.initialize(folder, ckpt, val, tok)
    original = json.loads((folder / "4k_00.json").read_text())["C"]
    batch = unwrap(run.absorption.QNMDualZoneCache._absorb_batch).__code__
    # At the return of the fit we need the original candidate keys, since
    # _absorb_batch can compact their backing storage before it returns.
    fit = unwrap(run.absorption.solve_subsimplex_rkhs_nnls).__code__
    captured = []
    rows = []

    def observe(frame, event, arg):
        if event != "return":
            return
        if frame.f_code is fit:
            z = frame.f_locals
            captured.append((z["k_target"].double(), z["k_neighbors"].double(), z["tau"]))
        elif frame.f_code is batch and "absorb_mask" in frame.f_locals:
            z = frame.f_locals
            k, keys, tau = captured.pop()
            mask = z["absorb_mask"]
            if not mask.any():
                return
            a, b = z["c_all"][mask].double(), z["c_eff"][mask].double()
            e1 = residual(k[mask], keys[mask], tau, a)
            e2 = residual(k[mask], keys[mask], tau, b)
            rows.append(torch.stack([z["rel_err_all"][mask].double(), e1, e2, (a - b).sum(-1)], dim=1))

    seq = torch.from_numpy(np.array(run.mm[:4096], dtype=np.int64)).unsqueeze(0)
    prior = sys.getprofile()
    try:
        sys.setprofile(observe)
        actual = run.measure(seq, "C", 1024)
    finally:
        sys.setprofile(prior)
    assert not captured
    for k in ["bits", "nbytes", "avg_absorbed", "avg_migrated"]:
        assert original[k] == actual[k], k
    v = torch.cat(rows, dim=0)
    assert len(v) == original["avg_absorbed"] * 32 and torch.isfinite(v).all()
    gate = run.C["eps_k"]
    result = {
        "eps_k": gate,
        "threshold": 1e-4,
        "absorbed": len(v),
        "batches": len(rows),
        "fitted_fp32_max": float(v[:, 0].max()),
        "fitted_fp64_max": float(v[:, 1].max()),
        "effective_fp64_max": float(v[:, 2].max()),
        "fitted_over_gate_fp64": int((v[:, 1] > gate).sum()),
        "effective_over_gate_fp64": int((v[:, 2] > gate).sum()),
        "rows_with_dropped_coeff": int((v[:, 3] > 0).sum()),
        "max_removed_coefficient_sum": float(v[:, 3].max()),
        "max_residual_increase": float((v[:, 2] - v[:, 1]).max()),
    }
    print(result)
    run.save(folder / "effective_residual.json", result)


if __name__ == "__main__":
    main()
