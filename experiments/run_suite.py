"""Batch Experiment Queue Runner (Multi-Seed 7-PE Main Suite, 4-Axis Ablations, & Synthetic Tasks).

Supports `--dry-run` to inspect the full command queue without touching the GPU,
and `--skip-existing` to resume interrupted multi-seed runs cleanly.

Examples:
    # Preview the full 3-seed 7-PE main comparison queue (safe while GPU is busy):
    python experiments/run_suite.py --suite main7 --seeds 42 43 44 --dry-run

    # Launch when GPU is free:
    python experiments/run_suite.py --suite main7 --seeds 42 43 44 \
        --train-dir /path/to/train_stage1 --val-bin /path/to/val.bin \
        --token-bytes /path/to/token_bytes.npy --out-root runs/main7_15m
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

from experiments.ablation_configs import make_ablation_suite
from qnm_rope import SUPPORTED_PE_TYPES


def build_commands(args: argparse.Namespace) -> List[List[str]]:
    py = sys.executable
    cmds: List[List[str]] = []

    if args.suite == "main7":
        for seed in args.seeds:
            for pe in SUPPORTED_PE_TYPES:
                out_dir = Path(args.out_root) / f"{pe}_s{seed}"
                if args.skip_existing and (out_dir / "summary.json").exists():
                    continue
                cmd = [
                    py, "experiments/train_lm.py",
                    "--pe", pe,
                    "--seed", str(seed),
                    "--vocab-size", str(args.vocab_size),
                    "--seq-len", str(args.seq_len),
                    "--batch-size", str(args.batch_size),
                    "--grad-accum", str(args.grad_accum),
                    "--total-tokens", str(args.total_tokens),
                    "--schedule", args.schedule,
                    "--out-dir", str(out_dir),
                    "--eval-extrap-lens", *[str(x) for x in args.extrap_lens],
                ]
                if args.train_dir:
                    cmd += ["--train-dir", args.train_dir]
                if args.val_bin:
                    cmd += ["--val-bin", args.val_bin]
                if args.token_bytes:
                    cmd += ["--token-bytes", args.token_bytes]
                cmds.append(cmd)

    elif args.suite == "ablations":
        abl_names = list(make_ablation_suite(vocab_size=args.vocab_size).keys())
        for seed in args.seeds:
            for name in abl_names:
                out_dir = Path(args.out_root) / f"abl_{name}_s{seed}"
                if args.skip_existing and (out_dir / "summary.json").exists():
                    continue
                cmd = [
                    py, "experiments/train_lm.py",
                    "--ablation", name,
                    "--seed", str(seed),
                    "--vocab-size", str(args.vocab_size),
                    "--seq-len", str(args.seq_len),
                    "--batch-size", str(args.batch_size),
                    "--grad-accum", str(args.grad_accum),
                    "--total-tokens", str(args.total_tokens),
                    "--schedule", args.schedule,
                    "--out-dir", str(out_dir),
                    "--eval-extrap-lens", *[str(x) for x in args.extrap_lens],
                ]
                if args.train_dir:
                    cmd += ["--train-dir", args.train_dir]
                if args.val_bin:
                    cmd += ["--val-bin", args.val_bin]
                if args.token_bytes:
                    cmd += ["--token-bytes", args.token_bytes]
                cmds.append(cmd)

    elif args.suite == "synthetic":
        for task in ("passkey", "mqar", "var_tracking", "selective_copy"):
            for seed in args.seeds:
                out_json = Path(args.out_root) / f"syn_{task}_s{seed}.json"
                if args.skip_existing and out_json.exists():
                    continue
                cmd = [
                    py, "experiments/run_synthetic.py",
                    "--task", task,
                    "--pe", *SUPPORTED_PE_TYPES,
                    "--train-len", "256",
                    "--eval-lens", "256", "512", "1024", "2048",
                    "--steps", "1200",
                    "--seed", str(seed),
                    "--out-json", str(out_json),
                ]
                cmds.append(cmd)
    else:
        raise ValueError(f"Unknown suite: {args.suite}")

    return cmds


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-seed experiment queue runner for QNM-RoPE.")
    p.add_argument("--suite", type=str, required=True, choices=["main7", "ablations", "synthetic"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--train-dir", type=str, default=None)
    p.add_argument("--val-bin", type=str, default=None)
    p.add_argument("--token-bytes", type=str, default=None)
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--total-tokens", type=int, default=131_072_000)
    p.add_argument("--schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    p.add_argument("--extrap-lens", nargs="+", type=int, default=[1024, 2048, 4096, 8192, 16384, 32768])
    p.add_argument("--out-root", type=str, default="runs/suite")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cmds = build_commands(args)
    print(f"[run_suite] suite={args.suite} | total_jobs={len(cmds)} | dry_run={args.dry_run}")
    for idx, cmd in enumerate(cmds, 1):
        print(f"  [{idx:02d}/{len(cmds):02d}] {' '.join(cmd)}")
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
