"""Automated GPU Pipeline for Step 1 (Finish 10-PE + 10-PE Deep Eval) & Step 2 (5 Core Ablations + Deep Eval).

Enforces `--batch-size 8 --grad-accum 4 --no-cuda-graph --gpu-duty 0.90` on every training run,
skips already completed checkpoints (`summary.json` exists), and re-exports Markdown logs after
every single milestone so raw records are always up-to-date.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import List


CORE_ABLATIONS = [
    "split_0_64_pure_damped_rope",
    "split_64_0_pure_nope_norm",
    "gamma_static_learnable",
    "qknorm_joint",
    "no_slow_anchor",
]


def _run(cmd: List[str], tag: str) -> None:
    print(f"\n{'='*78}\n[PIPELINE] >>> START {tag}\n  CMD: {' '.join(cmd)}\n{'='*78}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=False)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"[PIPELINE] FAILED {tag} (exit={res.returncode}, {dt/60:.1f} min)")
    print(f"[PIPELINE] <<< DONE  {tag} ({dt/60:.1f} min)", flush=True)


def _sync_logs(py: str) -> None:
    _run([py, "-m", "experiments.export_experiment_logs"], "sync_experiment_logs")


def main() -> None:
    p = argparse.ArgumentParser(description="Run Step 1 (hybrid_rnope + fire + 10-PE deep eval) and Step 2 (5 core ablations + eval).")
    p.add_argument("--train-dir", type=str, required=True)
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--token-bytes", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-duty", type=float, default=0.90)
    p.add_argument("--skip-step1", action="store_true")
    p.add_argument("--skip-step2", action="store_true")
    args = p.parse_args()

    py = sys.executable
    common_train = [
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
    ]

    # Step 1: Finish remaining 2 PEs (hybrid_rnope, fire) & re-run full 10-PE deep eval
    if not args.skip_step1:
        for pe in ["hybrid_rnope", "fire"]:
            out_dir = Path(f"runs/stage2_15m_s{args.seed}/{pe}")
            if (out_dir / "summary.json").exists():
                print(f"[PIPELINE] Skipping already completed PE: {pe}", flush=True)
            else:
                _run(
                    [py, "-m", "experiments.train_lm", "--pe", pe, "--out-dir", str(out_dir)] + common_train,
                    f"Stage2_15M_{pe}",
                )
                _sync_logs(py)

        _run(
            [
                py, "-m", "experiments.eval_15m_suite",
                "--mode", "pe_suite",
                "--ckpt-root", f"runs/stage2_15m_s{args.seed}",
                "--val-bin", args.val_bin,
                "--token-bytes", args.token_bytes,
                "--out-json", f"runs/stage2_15m_s{args.seed}/deep_15m_eval_suite.json",
            ],
            "Stage2_10PE_DeepEval",
        )
        _sync_logs(py)

    # Step 2: Train 5 Core QNM-RoPE Ablations & run Ablation Deep Eval (Copy + Entropy)
    if not args.skip_step2:
        ab_root = Path(f"runs/stage3_ablations_s{args.seed}")
        for ab in CORE_ABLATIONS:
            out_dir = ab_root / ab
            if (out_dir / "summary.json").exists():
                print(f"[PIPELINE] Skipping already completed ablation: {ab}", flush=True)
            else:
                _run(
                    [py, "-m", "experiments.train_lm", "--pe", "qnm_rope", "--ablation", ab, "--out-dir", str(out_dir)] + common_train,
                    f"Stage3_Ablation_{ab}",
                )
                _sync_logs(py)

        _run(
            [
                py, "-m", "experiments.eval_15m_suite",
                "--mode", "ablation_suite",
                "--ckpt-root", str(ab_root),
                "--val-bin", args.val_bin,
                "--token-bytes", args.token_bytes,
                "--out-json", str(ab_root / "ablation_deep_eval.json"),
            ],
            "Stage3_Ablation_DeepEval",
        )
        _sync_logs(py)

    print("\n[PIPELINE] ALL REQUESTED STAGES FINISHED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
