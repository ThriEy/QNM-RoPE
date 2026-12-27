"""Automated Pipeline for the 5 Targeted Follow-Up Experiments.

Order (fastest feedback -> training -> complete evaluation):
  1. Train zero_damping_32_32 (15M, 4000 steps, bs=8, ga=4, --no-cuda-graph --gpu-duty 0.90)
  2. Re-run ablation_suite deep eval (adds zero_damping_32_32 to standard copy + entropy tables)
  3. Run eval_causal_and_counterfactual.py across ALL 16 trained 15M models (equal-pos counterfactual copy,
     counterbalanced conflict overwrite, mean-replacement gamma, & S2 constant-total-damping position intervention)
  4. Run eval_static_cache_8k.py (QNM-RoPE-Static 8x8K Dual-Zone RKHS + D=2048 Copy KV + FP64 audit)
  5. Sync all Markdown experiment archive logs
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import List


def _run(cmd: List[str], tag: str) -> None:
    print(f"\n{'='*78}\n[FOLLOWUP] >>> START {tag}\n  CMD: {' '.join(cmd)}\n{'='*78}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=False)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"[FOLLOWUP] FAILED {tag} (exit={res.returncode}, {dt/60:.1f} min)")
    print(f"[FOLLOWUP] <<< DONE  {tag} ({dt/60:.1f} min)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Run all 5 follow-up experiments sequentially.")
    p.add_argument("--train-dir", type=str, required=True)
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--token-bytes", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-duty", type=float, default=0.90)
    args = p.parse_args()

    py = sys.executable
    ab_root = Path(f"runs/stage3_ablations_s{args.seed}")
    zd_dir = ab_root / "zero_damping_32_32"

    # 1. Train zero_damping_32_32 (15M)
    if (zd_dir / "summary.json").exists():
        print("[FOLLOWUP] Skipping already completed zero_damping_32_32", flush=True)
    else:
        _run(
            [
                py, "-m", "experiments.train_lm",
                "--pe", "qnm_rope", "--ablation", "zero_damping_32_32",
                "--out-dir", str(zd_dir),
                "--train-dir", args.train_dir,
                "--val-bin", args.val_bin,
                "--token-bytes", args.token_bytes,
                "--vocab-size", "32768",
                "--seq-len", "1024",
                "--batch-size", "8",
                "--grad-accum", "4",
                "--total-tokens", "131072000",
                "--max-steps", "4000",
                "--lr", "0.001",
                "--weight-decay", "0.1",
                "--schedule", "wsd",
                "--no-cuda-graph",
                "--gpu-duty", str(args.gpu_duty),
                "--log-every", "200",
                "--eval-every", "1000",
                "--val-seqs", "64",
                "--eval-extrap-lens", "1024", "2048", "4096", "8192", "16384", "32768",
                "--extrap-seqs", "8",
                "--seed", str(args.seed),
            ],
            "Train_zero_damping_32_32",
        )
        _run([py, "-m", "experiments.export_experiment_logs"], "Sync_Logs_After_ZeroDamping")

    # 2. Refresh ablation_suite deep eval (now includes zero_damping_32_32!)
    _run(
        [
            py, "-m", "experiments.eval_15m_suite",
            "--mode", "ablation_suite",
            "--ckpt-root", str(ab_root),
            "--val-bin", args.val_bin,
            "--token-bytes", args.token_bytes,
            "--out-json", str(ab_root / "ablation_deep_eval.json"),
        ],
        "Ablation_DeepEval_With_ZeroDamping",
    )

    # 3. Equal-Position Counterfactual Copy + Counterbalanced Overwrite + Mean-Replacement + S2 Position Interventions
    _run(
        [
            py, "-m", "experiments.eval_causal_and_counterfactual",
            "--val-bin", args.val_bin,
            "--token-bytes", args.token_bytes,
            "--out-json", str(ab_root / "causal_and_counterfactual_eval.json"),
        ],
        "Causal_And_Counterfactual_Suite",
    )

    # 4. QNM-RoPE-Static 8K Dual-Zone Cache Validation (8x8K + D=2048 Copy + FP64 Audit)
    _run(
        [
            py, "-m", "experiments.eval_static_cache_8k",
            "--static-ckpt", str(ab_root / "gamma_static_learnable" / "ckpt_final.pt"),
            "--val-bin", args.val_bin,
            "--token-bytes", args.token_bytes,
            "--n-seqs", "8",
            "--out-json", str(ab_root / "static_cache_8k_validation.json"),
        ],
        "Static_8K_Cache_Validation",
    )

    # 5. Final log sync
    _run([py, "-m", "experiments.export_experiment_logs"], "Final_Sync_Logs")
    print("\n[FOLLOWUP] ALL 5 FOLLOW-UP EXPERIMENTS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
