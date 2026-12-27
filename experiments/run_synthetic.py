"""Unified Synthetic Retrieval & Length-Extrapolation Trainer/Evaluator.

Trains any subset of the 7 PE baselines (`qnm_rope, rope, nope, alibi, yarn, fox, hybrid_rnope`)
on `passkey`, `mqar`, `var_tracking`, or `selective_copy` at `train_len` and evaluates zero-shot
length extrapolation across `eval_lens` (e.g., 1x, 2x, 4x, 8x).

Example (run when GPU is free):
    python experiments/run_synthetic.py --task mqar --pe qnm_rope rope nope alibi fox \
        --train-len 256 --eval-lens 256 512 1024 2048 --steps 1000 --seed 42
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from qnm_rope import (
    IGNORE_INDEX,
    QNMTransformerConfig,
    QNMTransformerLM,
    SUPPORTED_PE_TYPES,
    build_lm,
    build_synthetic_dataset,
    run_subspace_intervention,
)


@torch.no_grad()
def evaluate_task(
    model: torch.nn.Module,
    task: str,
    seq_len: int,
    vocab_size: int,
    n_samples: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    seed: int,
) -> Dict[str, float]:
    model.eval()
    ds = build_synthetic_dataset(task=task, seq_len=seq_len, n_samples=n_samples, vocab_size=vocab_size, seed=seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    exact_seq = 0
    total_seq = 0

    for inp, tgt in loader:
        inp = inp.to(device)
        tgt = tgt.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            logits = model(inp)
        loss = F.cross_entropy(logits.float().view(-1, vocab_size), tgt.view(-1), ignore_index=IGNORE_INDEX, reduction="sum")
        valid = tgt != IGNORE_INDEX
        preds = logits.argmax(dim=-1)
        total_loss += float(loss.item())
        total_tokens += int(valid.sum().item())
        correct_tokens += int(((preds == tgt) & valid).sum().item())

        for b in range(inp.shape[0]):
            vb = valid[b]
            if vb.any():
                total_seq += 1
                if bool((preds[b][vb] == tgt[b][vb]).all().item()):
                    exact_seq += 1

    return {
        "loss": total_loss / max(1, total_tokens),
        "token_acc": correct_tokens / max(1, total_tokens),
        "exact_match": exact_seq / max(1, total_seq),
    }


def train_and_eval_one(args: argparse.Namespace, pe_type: str, device: torch.device) -> Dict[str, object]:
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    max_eval_len = max(args.eval_lens + [args.train_len])
    cfg = QNMTransformerConfig(
        pe_type=pe_type,
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_k=args.d_model // args.n_heads,
        d_v=args.d_model // args.n_heads,
        max_seq_len=max_eval_len + 64,
        yarn_orig_max_seq_len=args.train_len,
        swa_window=max(64, args.train_len // 2),
        use_triton=(device.type == "cuda"),
    )
    model = build_lm(cfg).to(device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    train_ds = build_synthetic_dataset(
        task=args.task,
        seq_len=args.train_len,
        n_samples=args.steps * args.batch_size,
        vocab_size=args.vocab_size,
        seed=args.seed,
    )
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    model.train()
    last_loss = 0.0
    for step, (inp, tgt) in enumerate(loader):
        if step >= args.steps:
            break
        # Cosine LR schedule with 10% warmup
        warmup = max(1, args.steps // 10)
        if step < warmup:
            lr_mult = float(step + 1) / float(warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        inp = inp.to(device)
        tgt = tgt.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(inp)
            loss = F.cross_entropy(logits.float().view(-1, args.vocab_size), tgt.view(-1), ignore_index=IGNORE_INDEX)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        if args.log_every > 0 and ((step + 1) % args.log_every == 0 or step == 0):
            with torch.no_grad():
                valid = tgt != IGNORE_INDEX
                tr_acc = float(((logits.argmax(dim=-1) == tgt) & valid).sum().item()) / max(1, int(valid.sum().item()))
            print(f"    [{pe_type:12s}] step {step+1:4d}/{args.steps} | loss={last_loss:.4f} | tr_acc={tr_acc:.3f}", flush=True)

    eval_results: Dict[str, Dict[str, float]] = {}
    for elen in args.eval_lens:
        eval_bs = max(1, min(args.batch_size, max(1, (args.batch_size * args.train_len) // elen)))
        eval_results[str(elen)] = evaluate_task(
            model=model,
            task=args.task,
            seq_len=elen,
            vocab_size=args.vocab_size,
            n_samples=args.eval_samples,
            batch_size=eval_bs,
            device=device,
            use_bf16=use_bf16,
            seed=args.seed + 7777,
        )

    intervention = None
    if isinstance(model, QNMTransformerLM):
        probe_ds = build_synthetic_dataset(
            task=args.task, seq_len=args.train_len, n_samples=min(32, args.eval_samples),
            vocab_size=args.vocab_size, seed=args.seed + 9999,
        )
        p_inp, p_tgt = next(iter(DataLoader(probe_ds, batch_size=min(32, args.eval_samples), shuffle=False)))
        intervention = run_subspace_intervention(model, p_inp.to(device), p_tgt.to(device), ignore_index=IGNORE_INDEX)

    return {
        "pe_type": pe_type,
        "params": sum(p.numel() for p in model.parameters()),
        "final_train_loss": last_loss,
        "eval_by_len": eval_results,
        "subspace_intervention": intervention,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic retrieval & length extrapolation benchmark.")
    parser.add_argument("--task", type=str, default="mqar", choices=["passkey", "mqar", "var_tracking", "selective_copy"])
    parser.add_argument("--pe", nargs="+", default=list(SUPPORTED_PE_TYPES), choices=list(SUPPORTED_PE_TYPES))
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--train-len", type=int, default=256)
    parser.add_argument("--eval-lens", nargs="+", type=int, default=[256, 512, 1024, 2048])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--log-every", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    summary: List[Dict[str, object]] = []
    for pe in args.pe:
        res = train_and_eval_one(args, pe, device)
        summary.append(res)
        acc_str = " | ".join(
            f"L={k}: acc={v['token_acc']:.3f} em={v['exact_match']:.3f}"
            for k, v in res["eval_by_len"].items()
        )
        print(f"[{pe:12s}] train_loss={res['final_train_loss']:.4f} | {acc_str}")

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"args": vars(args), "results": summary}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
