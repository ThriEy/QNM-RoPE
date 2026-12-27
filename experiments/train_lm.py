"""15M Autoregressive Language Model Pretraining Script for QNM-RoPE & All 7 PE Baselines / Ablations.

Features:
  - Identical Transformer backbone across all 7 PE variants & 10 QNM-RoPE ablations
  - Zero-copy uint16 `.bin` shard streaming (`--train-dir`, `--val-bin`) + exact True BPB via `token_bytes.npy`
  - Synthetic random-stream fallback when `--train-dir` is omitted (for fast CPU/CI smoke tests)
  - WSD (Warmup-Stable-Decay) or Cosine LR schedule, AdamW with decoupled weight decay, BF16 AMP, grad accum
  - Saves checkpoints (`ckpt_final.pt`), JSONL training log, and runs optional post-training
    1K -> 32K Multi-BPB extrapolation & QNM mechanism diagnostics

Example (run when GPU is free):
    python experiments/train_lm.py --pe qnm_rope --seed 42 \
        --train-dir /path/to/train_shards --val-bin /path/to/val.bin \
        --token-bytes /path/to/token_bytes.npy --vocab-size 32768 \
        --seq-len 1024 --batch-size 16 --grad-accum 4 --total-tokens 300000000 \
        --eval-extrap-lens 1024 2048 4096 8192 16384 32768 --out-dir runs/qnm_s42
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from experiments.ablation_configs import make_15m_config, make_ablation_suite
from qnm_rope import (
    QNMTransformerConfig,
    QNMTransformerLM,
    SUPPORTED_PE_TYPES,
    build_lm,
    evaluate_lm_multi_bpb,
    extract_gamma_profile,
    load_token_bytes,
    run_subspace_intervention,
)


class Uint16ShardStream:
    """Zero-copy memmap sampler over a directory of uint16 `.bin` token shards (or synthetic fallback)."""

    def __init__(
        self,
        train_dir: Optional[str],
        seq_len: int,
        vocab_size: int,
        seed: int = 42,
    ) -> None:
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size)
        self.rng = np.random.default_rng(int(seed))
        self.shards: List[np.memmap] = []
        self.weights: Optional[np.ndarray] = None

        if train_dir is not None:
            p = Path(train_dir)
            files = sorted(p.glob("*.bin")) if p.is_dir() else [p]
            min_toks = self.seq_len + 2
            lengths: List[int] = []
            for f in files:
                mm = np.memmap(str(f), dtype=np.uint16, mode="r")
                if mm.size >= min_toks:
                    self.shards.append(mm)
                    lengths.append(int(mm.size))
            if not self.shards:
                raise ValueError(f"No valid uint16 .bin shards with >= {min_toks} tokens found in {train_dir}")
            w = np.asarray(lengths, dtype=np.float64)
            self.weights = w / w.sum()

    def sample_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        L = self.seq_len
        if not self.shards:
            arr = self.rng.integers(0, self.vocab_size, size=(batch_size, L + 1), dtype=np.int64)
            t = torch.from_numpy(arr).to(device=device, non_blocking=True)
            return t[:, :-1], t[:, 1:]

        assert self.weights is not None
        shard_ids = self.rng.choice(len(self.shards), size=batch_size, p=self.weights)
        buf = np.empty((batch_size, L + 1), dtype=np.int64)
        for i, sid in enumerate(shard_ids):
            mm = self.shards[int(sid)]
            start = int(self.rng.integers(0, mm.size - L - 1))
            buf[i] = mm[start : start + L + 1]
        t = torch.from_numpy(buf).to(device=device, non_blocking=True)
        return t[:, :-1], t[:, 1:]


def load_val_chunks(
    val_bin: Optional[str],
    n_seqs: int,
    seq_len: int,
    vocab_size: int,
    seed: int = 12345,
) -> torch.Tensor:
    """Load deterministic contiguous validation sequences of shape (n_seqs, seq_len)."""
    if val_bin is None:
        g = torch.Generator().manual_seed(seed)
        return torch.randint(0, vocab_size, (n_seqs, seq_len), generator=g, dtype=torch.long)

    mm = np.memmap(val_bin, dtype=np.uint16, mode="r")
    needed = n_seqs * seq_len
    if mm.size < needed:
        raise ValueError(f"Validation file {val_bin} has {mm.size} tokens; need {needed} for {n_seqs}x{seq_len}")
    arr = np.array(mm[:needed], dtype=np.int64).reshape(n_seqs, seq_len)
    return torch.from_numpy(arr)


def lr_multiplier(step: int, total_steps: int, schedule: str, warmup_frac: float = 0.05, decay_frac: float = 0.20) -> float:
    warmup = max(1, int(round(total_steps * warmup_frac)))
    if step < warmup:
        return float(step + 1) / float(warmup)
    if schedule == "cosine":
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    # WSD (Warmup-Stable-Decay): flat plateau then smooth cosine decay to 0.05x
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    decay_start = max(warmup, total_steps - decay_steps)
    if step < decay_start:
        return 1.0
    prog = (step - decay_start) / max(1, total_steps - decay_start)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, use_fused: bool = False) -> torch.optim.AdamW:
    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name or "embed" in name or "gamma" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    kwargs = {"lr": lr, "betas": (0.9, 0.95), "eps": 1e-8}
    if use_fused:
        kwargs["fused"] = True
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        **kwargs,
    )


def build_config_from_args(args: argparse.Namespace) -> QNMTransformerConfig:
    max_len = max([args.seq_len] + list(args.eval_extrap_lens))
    if args.ablation is not None:
        suite = make_ablation_suite(
            vocab_size=args.vocab_size,
            max_seq_len=max_len + 64,
            train_seq_len=args.seq_len,
        )
        if args.ablation not in suite:
            raise ValueError(f"Unknown ablation {args.ablation!r}. Choose from {list(suite.keys())}")
        cfg = suite[args.ablation]
    else:
        cfg = make_15m_config(
            pe_type=args.pe,
            vocab_size=args.vocab_size,
            max_seq_len=max_len + 64,
            train_seq_len=args.seq_len,
        )
    if args.d_model is not None:
        d_k = args.d_model // (args.n_heads or cfg.n_heads)
        cfg = QNMTransformerConfig(
            pe_type=cfg.pe_type,
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            n_layers=args.n_layers or cfg.n_layers,
            n_heads=args.n_heads or cfg.n_heads,
            d_k=d_k,
            d_v=d_k,
            d_sem=d_k // 2 if cfg.d_sem not in (0, cfg.d_k) else (0 if cfg.d_sem == 0 else d_k),
            d_loc=d_k - (d_k // 2) if cfg.d_loc not in (0, cfg.d_k) else (0 if cfg.d_loc == 0 else d_k),
            max_seq_len=max_len + 64,
            yarn_orig_max_seq_len=args.seq_len,
            gamma_mode=cfg.gamma_mode,
            qk_norm_mode=cfg.qk_norm_mode,
            gamma_min_scale=cfg.gamma_min_scale,
            swa_window=min(cfg.swa_window, args.seq_len // 2),
            hybrid_global_every=cfg.hybrid_global_every,
        )
    cfg.use_triton = args.device.startswith("cuda")
    return cfg


def train(args: argparse.Namespace) -> Dict[str, object]:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_cuda_graph = bool(args.cuda_graph and device.type == "cuda")

    cfg = build_config_from_args(args)
    model = build_lm(cfg).to(device)
    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, use_fused=(device.type == "cuda"))

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = args.max_steps if args.max_steps is not None else max(1, args.total_tokens // tokens_per_step)

    stream = Uint16ShardStream(args.train_dir, seq_len=args.seq_len, vocab_size=cfg.vocab_size, seed=args.seed)
    tb_table = load_token_bytes(args.token_bytes) if args.token_bytes is not None else None
    val_seqs = load_val_chunks(args.val_bin, n_seqs=args.val_seqs, seq_len=args.seq_len, vocab_size=cfg.vocab_size)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    (out_dir / "config.json").write_text(json.dumps({"args": vars(args), "model_cfg": asdict(cfg)}, indent=2), encoding="utf-8")

    n_params = sum(p.numel() for p in model.parameters())
    n_non_emb = n_params - model.embed.weight.numel()
    run_label = args.ablation or cfg.pe_type
    print(
        f"[train_lm] label={run_label} | seed={args.seed} | device={device} | bf16={use_bf16} | graph={use_cuda_graph} | "
        f"params={n_params:,} (non_emb={n_non_emb:,}) | steps={total_steps} ({total_steps * tokens_per_step:,} tok)"
    )

    # Optional CUDA Graph capture for microbatch forward + backward (eliminates Windows WDDM launch overhead!)
    g_replay = None
    g_inp = None
    g_tgt = None
    g_loss = None
    if use_cuda_graph:
        model.train()
        # Allocate persistent grad buffers once so CUDA Graph accumulates into fixed addresses
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.zeros_like(p)
        g_inp = torch.zeros((args.batch_size, args.seq_len), dtype=torch.long, device=device)
        g_tgt = torch.zeros((args.batch_size, args.seq_len), dtype=torch.long, device=device)
        g_loss = torch.zeros((), dtype=torch.float32, device=device)

        # Warmup on a side stream (compiles Triton kernels & cuBLAS handles before graph capture)
        torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
        s_warm = torch.cuda.Stream()
        s_warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_warm):
            for _ in range(3):
                opt.zero_grad(set_to_none=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits_w = model(g_inp)
                    loss_w = F.cross_entropy(logits_w.view(-1, cfg.vocab_size), g_tgt.view(-1))
                (loss_w / args.grad_accum).backward()
        torch.cuda.current_stream().wait_stream(s_warm)
        opt.zero_grad(set_to_none=False)

        g_replay = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_replay):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits_g = model(g_inp)
                loss_g = F.cross_entropy(logits_g.view(-1, cfg.vocab_size), g_tgt.view(-1))
            g_loss.copy_(loss_g.detach().float())
            (loss_g / args.grad_accum).backward()
        opt.zero_grad(set_to_none=False)
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    last_train_loss = 0.0
    history: List[Dict[str, float]] = []
    duty = max(0.1, min(1.0, float(args.gpu_duty)))

    with log_path.open("w", encoding="utf-8") as log_f:
        for step in range(total_steps):
            step_t0 = time.perf_counter()
            mult = lr_multiplier(step, total_steps, schedule=args.schedule)
            for pg in opt.param_groups:
                pg["lr"] = args.lr * mult

            model.train()
            opt.zero_grad(set_to_none=(not use_cuda_graph))
            step_loss_acc = 0.0
            for _ in range(args.grad_accum):
                inp, tgt = stream.sample_batch(args.batch_size, device=device)
                if use_cuda_graph:
                    assert g_inp is not None and g_tgt is not None and g_replay is not None and g_loss is not None
                    g_inp.copy_(inp, non_blocking=True)
                    g_tgt.copy_(tgt, non_blocking=True)
                    g_replay.replay()
                    if (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == total_steps:
                        step_loss_acc += float(g_loss.item()) / args.grad_accum
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        logits = model(inp)
                        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), tgt.reshape(-1))
                    (loss / args.grad_accum).backward()
                    if (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == total_steps:
                        step_loss_acc += float(loss.item()) / args.grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            if step_loss_acc > 0.0:
                last_train_loss = step_loss_acc

            if device.type == "cuda" and duty < 0.999:
                torch.cuda.synchronize()
                step_busy = time.perf_counter() - step_t0
                sleep_s = step_busy * (1.0 - duty) / duty
                if sleep_s > 0.001:
                    time.sleep(sleep_s)

            if (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == total_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                tok_seen = (step + 1) * tokens_per_step
                rec: Dict[str, float] = {
                    "step": float(step + 1),
                    "tokens": float(tok_seen),
                    "lr": args.lr * mult,
                    "train_loss": last_train_loss,
                    "tok_per_sec": tok_seen / max(elapsed, 1e-6),
                }
                if (step + 1) % args.eval_every == 0 or (step + 1) == total_steps:
                    val_metrics = evaluate_lm_multi_bpb(
                        model, val_seqs, bytes_per_token=args.bytes_per_token,
                        token_bytes_table=tb_table, tail_window=args.seq_len,
                        prefix_window=args.seq_len, use_bf16=use_bf16,
                    )
                    rec["val_bpb"] = float(val_metrics["full_bpb"])
                    rec["val_ppl"] = float(val_metrics["full_ppl"])
                    print(
                        f"  step {step+1:5d}/{total_steps} | loss={last_train_loss:.4f} | "
                        f"val_bpb={rec['val_bpb']:.4f} | {rec['tok_per_sec']:,.0f} tok/s",
                        flush=True,
                    )
                else:
                    print(
                        f"  step {step+1:5d}/{total_steps} | loss={last_train_loss:.4f} | "
                        f"lr={rec['lr']:.2e} | {rec['tok_per_sec']:,.0f} tok/s",
                        flush=True,
                    )
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                history.append(rec)

    ckpt_path = out_dir / "ckpt_final.pt"
    torch.save({"model": model.state_dict(), "model_cfg": asdict(cfg), "seed": args.seed}, ckpt_path)

    extrap_report: Dict[str, object] = {}
    for elen in args.eval_extrap_lens:
        eseqs = load_val_chunks(args.val_bin, n_seqs=args.extrap_seqs, seq_len=elen, vocab_size=cfg.vocab_size)
        extrap_report[str(elen)] = evaluate_lm_multi_bpb(
            model, eseqs, bytes_per_token=args.bytes_per_token,
            token_bytes_table=tb_table, tail_window=args.seq_len,
            prefix_window=args.seq_len, use_bf16=use_bf16,
        )

    mechanisms = None
    if isinstance(model, QNMTransformerLM):
        probe = val_seqs[:1].to(device)
        prof = extract_gamma_profile(model, probe[:, :-1])
        interv = run_subspace_intervention(model, probe[:, :-1], probe[:, 1:])
        mechanisms = {
            "gamma_mean": prof["gamma_mean"].tolist(),
            "half_life": prof["half_life"].tolist(),
            "subspace_intervention": interv,
        }

    summary = {
        "label": run_label,
        "pe_type": cfg.pe_type,
        "seed": args.seed,
        "params": n_params,
        "non_emb_params": n_non_emb,
        "final_train_loss": last_train_loss,
        "final_val_bpb": history[-1].get("val_bpb") if history else None,
        "extrapolation": extrap_report,
        "mechanisms": mechanisms,
        "checkpoint": str(ckpt_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="15M LM pretraining harness for QNM-RoPE & 7 PE baselines.")
    p.add_argument("--pe", type=str, default="qnm_rope", choices=list(SUPPORTED_PE_TYPES))
    p.add_argument("--ablation", type=str, default=None, help="Optional named ablation from ablation_configs.py")
    p.add_argument("--train-dir", type=str, default=None, help="Directory of uint16 .bin training shards.")
    p.add_argument("--val-bin", type=str, default=None, help="Path to uint16 validation .bin file.")
    p.add_argument("--token-bytes", type=str, default=None, help="Path to token_bytes.npy for exact True BPB.")
    p.add_argument("--bytes-per-token", type=float, default=1.0, help="Fallback bytes/token if token_bytes is None.")
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--d-model", type=int, default=None, help="Optional width override (default: 15M preset).")
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--total-tokens", type=int, default=131_072_000)
    p.add_argument("--max-steps", type=int, default=None, help="Overrides --total-tokens when set.")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    p.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=False, help="Capture microbatch fwd+bwd in CUDA Graph.")
    p.add_argument("--gpu-duty", type=float, default=0.90, help="GPU duty cycle cap in (0.1, 1.0] to keep Windows UI responsive.")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--val-seqs", type=int, default=32)
    p.add_argument("--eval-extrap-lens", nargs="*", type=int, default=[])
    p.add_argument("--extrap-seqs", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=str, default="runs/default")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
