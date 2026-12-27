"""Lightweight Pretrained RoPE -> QNM-RoPE & DroPE (RoPE -> NoPE) Recalibration Benchmark.

Follows the DroPE (Sakana AI, 2025) & SWAN-GPT (2025) uptraining protocol:
  1. Loads an already-trained standard RoPE checkpoint (`--rope-ckpt`).
  2. Converts weights losslessly into:
     - `QNM-Uptrain`: RoPE -> QNM-RoPE (maps q/k RMSNorm weights into independent subspace norms,
       initializes gamma_proj near gentle damping)
     - `DroPE`:       RoPE -> NoPE (drops RoPE entirely, keeps all weights)
  3. Runs a brief recalibration budget (default: 400 steps = 10% of 4000-step pretraining).
  4. Evaluates zero-shot 1K -> 32K Multi-BPB before and after recalibration.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

from experiments.ablation_configs import make_15m_config
from experiments.train_lm import Uint16ShardStream, build_optimizer, load_val_chunks, lr_multiplier
from qnm_rope import build_lm, evaluate_lm_multi_bpb, load_token_bytes


def transfer_rope_weights(rope_state: Dict[str, torch.Tensor], target_model: torch.nn.Module, target_pe: str) -> None:
    """Copy all shared Transformer weights from a RoPE checkpoint into QNM-RoPE or NoPE."""
    tgt_sd = target_model.state_dict()
    copied = 0
    for k, v in rope_state.items():
        if k in tgt_sd and tgt_sd[k].shape == v.shape:
            tgt_sd[k].copy_(v)
            copied += 1

    # For QNM-RoPE, split RoPE's full-dim q_norm/k_norm weights into independent subspace norms
    if target_pe == "qnm_rope":
        d_sem = target_model.cfg.d_sem
        for idx, blk in enumerate(target_model.blocks):
            qn_key = f"blocks.{idx}.attn.q_norm.weight"
            kn_key = f"blocks.{idx}.attn.k_norm.weight"
            if qn_key in rope_state and blk.attn.q_sem_norm is not None and blk.attn.q_loc_norm is not None:
                tgt_sd[f"blocks.{idx}.attn.q_sem_norm.weight"].copy_(rope_state[qn_key][:d_sem])
                tgt_sd[f"blocks.{idx}.attn.q_loc_norm.weight"].copy_(rope_state[qn_key][d_sem:])
            if kn_key in rope_state and blk.attn.k_sem_norm is not None and blk.attn.k_loc_norm is not None:
                tgt_sd[f"blocks.{idx}.attn.k_sem_norm.weight"].copy_(rope_state[kn_key][:d_sem])
                tgt_sd[f"blocks.{idx}.attn.k_loc_norm.weight"].copy_(rope_state[kn_key][d_sem:])

    target_model.load_state_dict(tgt_sd)
    print(f"  [transfer] Loaded {copied} matching tensors from RoPE checkpoint into {target_pe}", flush=True)


def run_recalibration(
    target_pe: str,
    rope_state: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    tb_table: torch.Tensor | None,
) -> Dict[str, object]:
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    max_len = max([args.seq_len] + list(args.eval_lens))
    cfg = make_15m_config(
        pe_type=target_pe,
        vocab_size=args.vocab_size,
        max_seq_len=max_len + 64,
        train_seq_len=args.seq_len,
    )
    if target_pe == "qnm_rope" and getattr(args, "zero_floor", False):
        cfg.gamma_min_scale = (0.0, 0.0, 0.0, 0.0)
    cfg.use_triton = device.type == "cuda"
    model = build_lm(cfg).to(device)
    transfer_rope_weights(rope_state, model, target_pe)

    stream = Uint16ShardStream(args.train_dir, seq_len=args.seq_len, vocab_size=cfg.vocab_size, seed=args.seed + 100)
    opt = build_optimizer(model, lr=args.lr, weight_decay=0.1, use_fused=(device.type == "cuda"))
    duty = max(0.1, min(1.0, float(args.gpu_duty)))

    print(f"\n=== Recalibrating RoPE -> {target_pe} ({args.steps} steps, lr={args.lr}, duty={duty:.2f}) ===", flush=True)
    for step in range(args.steps):
        step_t0 = time.perf_counter()
        mult = lr_multiplier(step, args.steps, schedule="cosine", warmup_frac=0.10)
        for pg in opt.param_groups:
            pg["lr"] = args.lr * mult

        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            inp, tgt = stream.sample_batch(args.batch_size, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(inp)
                loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), tgt.reshape(-1))
            (loss / args.grad_accum).backward()
            step_loss += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if device.type == "cuda" and duty < 0.999:
            torch.cuda.synchronize()
            busy = time.perf_counter() - step_t0
            sleep_s = busy * (1.0 - duty) / duty
            if sleep_s > 0.001:
                time.sleep(sleep_s)

        if (step + 1) % max(1, args.steps // 4) == 0 or step == 0:
            print(f"  [{target_pe:8s}] step {step+1:4d}/{args.steps} | loss={step_loss:.4f} | lr={args.lr*mult:.2e}", flush=True)

    extrap: Dict[str, object] = {}
    for elen in args.eval_lens:
        seqs = load_val_chunks(args.val_bin, n_seqs=args.extrap_seqs, seq_len=elen, vocab_size=cfg.vocab_size)
        m = evaluate_lm_multi_bpb(
            model, seqs, token_bytes_table=tb_table, tail_window=args.seq_len,
            prefix_window=args.seq_len, use_bf16=use_bf16,
        )
        extrap[str(elen)] = m
        print(
            f"  [{target_pe:8s}] L={elen:5d} | full={m['full_bpb']:.4f} | tail_1k={m['tail_bpb']:.4f} "
            f"| delta={m['delta_bpb']:+.4f} | ppl={m['full_ppl']:.2f}",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"uptrain_rope_to_{target_pe}.pt"
    torch.save({"model": model.state_dict(), "pe_type": target_pe, "steps": args.steps}, ckpt_path)
    return {"target_pe": target_pe, "steps": args.steps, "extrapolation": extrap, "checkpoint": str(ckpt_path)}


def main() -> None:
    p = argparse.ArgumentParser(description="RoPE -> QNM-RoPE & DroPE (RoPE -> NoPE) lightweight recalibration.")
    p.add_argument("--rope-ckpt", type=str, required=True)
    p.add_argument("--targets", nargs="+", default=["qnm_rope", "nope"], choices=["qnm_rope", "nope"])
    p.add_argument("--train-dir", type=str, default=None)
    p.add_argument("--val-bin", type=str, default=None)
    p.add_argument("--token-bytes", type=str, default=None)
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--steps", type=int, default=400, help="Recalibration steps (400 = 10% of 4000-step pretraining).")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gpu-duty", type=float, default=0.90)
    p.add_argument("--eval-lens", nargs="+", type=int, default=[1024, 2048, 4096, 8192, 16384, 32768])
    p.add_argument("--extrap-seqs", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--zero-floor", action="store_true", help="Use all-zero gamma_min_scale=(0,0,0,0) for QNM-RoPE.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=str, default="runs/uptrain_15m")
    args = p.parse_args()

    device = torch.device(args.device)
    raw = torch.load(args.rope_ckpt, map_location="cpu", weights_only=True)
    rope_state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    tb_table = load_token_bytes(args.token_bytes) if args.token_bytes is not None else None

    results = {"rope_ckpt": args.rope_ckpt, "runs": {}}
    for tgt in args.targets:
        results["runs"][tgt] = run_recalibration(tgt, rope_state, args, device, tb_table)

    out_path = Path(args.out_dir) / "uptrain_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved uptraining summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
