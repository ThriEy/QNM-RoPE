"""Master v2 Sequential Pipeline: Core Fixes -> Retrain QNM-D & Aligned Ablations -> Full 12-Model Matrices -> Fair Cache.

Executes everything strictly in order with `--batch-size 8 --grad-accum 4 --no-cuda-graph --gpu-duty 0.90`:
  0. Safely backs up legacy v1 QNM-D (`qnm_rope_v1_invd`) and v1 branching ablations (`qknorm_joint_v1`, `no_slow_anchor_v1`)
  1. Retrains QNM-D v2 (`gamma_scale_mode="inv_sqrt_d"`, `wd=0` on gamma, bitwise-aligned initial backbone)
  2. Retrains/trains 4 bitwise-aligned ablations:
     - `qknorm_joint` (v2)
     - `no_slow_anchor` (v2)
     - `qnm_d_zero_floor` (all-zero floor `(0, 0, 0, 0)`)
     - `zero_damping_hope_grid` (HoPE high-freq grid + independent norm + zero damping)
  3. Runs ALL 5 complete cross-model evaluation matrices (zero missing cells):
     - Full 10-PE deep eval (`eval_15m_suite.py --mode pe_suite`, incl. L0-L7 intervention & 4K entropy)
     - Full ablation deep eval (`eval_15m_suite.py --mode ablation_suite`)
     - Full 12+ model Equal-Position Counterfactual Copy + ALL 12+ model Counterbalanced Overwrite + v2 Mean-Replacement + S2 Position Interventions
     - Stage 1 Synthetic 11-PE suite (`run_stage1_hexagon.py`, now incl. `qnm_static` + v2 `qnm_rope`)
     - 10%-budget Uptraining (`RoPE -> QNM-D v2` vs `DroPE`)
  4. Runs Fair Iso-Budget (65%-80%) Cache Comparison (`SW/Streaming/H2O/Cosine-Merge` vs QNM-D v2 & QNM-S on D=2048 Copy n=16 & 8K LM n=8)
     + 4K->32K Retention Scaling + Stage-2 Absorption CUDA Wall-Clock Breakdown + FP64 Energy Audit
  5. Auto-exports all Markdown experiment archive logs after every milestone.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List


def _run(cmd: List[str], tag: str) -> None:
    print(f"\n{'='*80}\n[V2-PIPE] >>> START {tag}\n  CMD: {' '.join(cmd)}\n{'='*80}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=False)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"[V2-PIPE] FAILED {tag} (exit={res.returncode}, {dt/60:.1f} min)")
    print(f"[V2-PIPE] <<< DONE  {tag} ({dt/60:.1f} min)", flush=True)


def _backup_v1_if_needed(src: Path, dst: Path) -> None:
    if src.exists() and not dst.exists():
        # Check if src is legacy v1 (lacks gamma_scale_mode == "inv_sqrt_d" in config.json)
        cfg_p = src / "config.json"
        if cfg_p.exists() and '"gamma_scale_mode": "inv_sqrt_d"' not in cfg_p.read_text(encoding="utf-8"):
            print(f"[V2-PIPE] Backing up legacy v1 checkpoint: {src} -> {dst}", flush=True)
            shutil.move(str(src), str(dst))


def main() -> None:
    p = argparse.ArgumentParser(description="Run full Stage-1 v2 retraining, 5-matrix completion, and fair cache eval.")
    p.add_argument("--train-dir", type=str, required=True)
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--token-bytes", type=str, required=True)
    p.add_argument("--tokenizer-json", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-duty", type=float, default=0.90)
    args = p.parse_args()

    py = sys.executable
    s2 = Path(f"runs/stage2_15m_s{args.seed}")
    s3 = Path(f"runs/stage3_ablations_s{args.seed}")

    # 0. Backup legacy v1 checkpoints cleanly before retraining v2
    _backup_v1_if_needed(s2 / "qnm_rope", s2 / "qnm_rope_v1_invd")
    _backup_v1_if_needed(s3 / "qknorm_joint", s3 / "qknorm_joint_v1_invd")
    _backup_v1_if_needed(s3 / "no_slow_anchor", s3 / "no_slow_anchor_v1_invd")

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

    # 1. Retrain QNM-D v2 (inv_sqrt_d + wd=0 on gamma + bitwise aligned init)
    if not (s2 / "qnm_rope" / "summary.json").exists():
        _run(
            [py, "-m", "experiments.train_lm", "--pe", "qnm_rope", "--out-dir", str(s2 / "qnm_rope")] + common_train,
            "Train_QNM_D_v2",
        )
        _run([py, "-m", "experiments.export_experiment_logs"], "Sync_Logs_After_QNM_D_v2")
    else:
        print("[V2-PIPE] QNM-D v2 already trained, skipping.", flush=True)

    # 2. Train/Retrain 4 bitwise-aligned ablations
    for ab in ["qknorm_joint", "no_slow_anchor", "qnm_d_zero_floor", "zero_damping_hope_grid"]:
        ab_dir = s3 / ab
        if not (ab_dir / "summary.json").exists():
            _run(
                [py, "-m", "experiments.train_lm", "--pe", "qnm_rope", "--ablation", ab, "--out-dir", str(ab_dir)] + common_train,
                f"Train_Ablation_{ab}",
            )
            _run([py, "-m", "experiments.export_experiment_logs"], f"Sync_Logs_After_{ab}")
        else:
            print(f"[V2-PIPE] Ablation {ab} already trained, skipping.", flush=True)

    # 3A. Full 10-PE deep eval (updates QNM-D v2 Copy, KV-Copy, Entropy, L0-L7 intervention)
    _run(
        [
            py, "-m", "experiments.eval_15m_suite",
            "--mode", "pe_suite",
            "--ckpt-root", str(s2),
            "--val-bin", args.val_bin,
            "--token-bytes", args.token_bytes,
            "--out-json", str(s2 / "deep_15m_eval_suite.json"),
        ],
        "Eval_10PE_DeepSuite_v2",
    )

    # 3B. Full ablation deep eval (all ablations incl. zero_floor & hope_grid)
    _run(
        [
            py, "-m", "experiments.eval_15m_suite",
            "--mode", "ablation_suite",
            "--ckpt-root", str(s3),
            "--val-bin", args.val_bin,
            "--token-bytes", args.token_bytes,
            "--out-json", str(s3 / "ablation_deep_eval.json"),
        ],
        "Eval_Ablation_DeepSuite_v2",
    )

    # 3C. Full 12+ model Equal-Position Counterfactual Copy + ALL 12+ model Counterbalanced Overwrite + Mean-Replacement + S2 Interventions
    _run(
        [
            py, "-m", "experiments.eval_causal_and_counterfactual",
            "--val-bin", args.val_bin,
            "--token-bytes", args.token_bytes,
            "--out-json", str(s3 / "causal_and_counterfactual_eval.json"),
        ],
        "Eval_Causal_Counterfactual_All12_v2",
    )

    # 3D. Static vs Dynamic focused diagnostic suite (with QNM-D v2!)
    _run(
        [
            py, "-m", "experiments.eval_static_vs_dynamic",
            "--val-bin", args.val_bin,
            "--token-bytes", args.token_bytes,
            "--out-json", str(s3 / "static_vs_dynamic_probes.json"),
        ],
        "Eval_Static_vs_Dynamic_v2",
    )

    # 3E. Stage 1 Synthetic 11-PE suite (MQAR, Passkey, Selective Copy — incl. qnm_static + QNM-D v2!)
    _run(
        [
            py, "-m", "experiments.run_stage1_hexagon",
            "--tasks", "mqar", "passkey", "selective_copy",
            "--seed", str(args.seed),
            "--out-json", f"runs/stage1_hexagon_s{args.seed}.json",
        ],
        "Stage1_Synthetic_11PE_v2",
    )

    # 3F. 10%-budget Uptraining (RoPE -> QNM-D v2 vs DroPE)
    _run(
        [
            py, "-m", "experiments.run_uptraining_drope_check",
            "--rope-ckpt", str(s2 / "rope" / "ckpt_final.pt"),
            "--train-dir", args.train_dir,
            "--val-bin", args.val_bin,
            "--token-bytes", args.token_bytes,
            "--steps", "400",
            "--out-dir", "runs/roi1_uptrain_15m",
        ],
        "Uptraining_RoPE_to_QNM_D_v2",
    )

    _run([py, "-m", "experiments.export_experiment_logs"], "Sync_Logs_Before_Cache")

    # 4. Fair Iso-Budget (65%-80%) Cache Eval + 4K->32K Retention Scaling + Stage-2 Wall-Clock Breakdown + FP64 Audit
    cache_cmd = [
        py, "-m", "experiments.eval_cache_fair_and_timing",
        "--qnm-d-ckpt", str(s2 / "qnm_rope" / "ckpt_final.pt"),
        "--qnm-s-ckpt", str(s3 / "gamma_static_learnable" / "ckpt_final.pt"),
        "--val-bin", args.val_bin,
        "--token-bytes", args.token_bytes,
        "--n-copy-samples", "16",
        "--n-8k-seqs", "8",
        "--out-json", str(s3 / "cache_isobudget_and_wallclock.json"),
    ]
    if args.tokenizer_json:
        cache_cmd.extend(["--tokenizer-json", args.tokenizer_json])
    _run(cache_cmd, "Fair_IsoBudget_Cache_And_WallClock_v2")

    # 5. Final Markdown Log Export
    _run([py, "-m", "experiments.export_experiment_logs"], "Final_Sync_All_Logs_v2")
    print("\n[V2-PIPE] ALL V2 STAGES COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
