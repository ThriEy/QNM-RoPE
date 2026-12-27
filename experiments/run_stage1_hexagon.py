"""Stage 1: 10-PE Hexagon Synthetic Benchmark Suite (GPU-vectorized, official task specs).

Runs all 9 distinct training PEs + zero-shot YaRN (loaded directly from RoPE weights) = 10 PEs on:
  1. Official HazyResearch Zoology MQAR (L_train=64, K=4 -> eval 64, 128, 256, 512, 1024)
  2. Official Passkey Retrieval (L_train=128, 4 digits -> eval 128, 256, 512, 1024)
  3. Official Mamba/CoPE Selective Copy (L_train=64, M=8, NO answer leak -> eval 64, 128, 256, 512)

Also runs layer-wise causal subspace intervention (`zero_loc` / `zero_sem`) on QNM-RoPE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from qnm_rope import IGNORE_INDEX, QNMTransformerConfig, QNMTransformerLM, build_lm, extract_gamma_profile

TRAIN_PES = ("qnm_rope", "qnm_static", "rope", "nope", "alibi", "fox", "hybrid_rnope", "hope", "xpos", "fire")


def batch_zoology_mqar(B: int, L: int, device: torch.device, K: int = 4, vocab: int = 64, power_a: float = 0.01) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact HazyResearch Zoology `multiquery_ar` (contiguous KV prefix, power-law queries, 0 filler, no leak)."""
    ctx_len = 2 * K
    key_pool = (vocab - 1) // 2
    keys = torch.argsort(torch.rand(B, key_pool, device=device), dim=-1)[:, :K] + 1
    vals = torch.argsort(torch.rand(B, key_pool, device=device), dim=-1)[:, :K] + 1 + key_pool
    inp = torch.zeros((B, L), dtype=torch.long, device=device)
    inp[:, 0:ctx_len:2] = keys
    inp[:, 1:ctx_len:2] = vals
    n_slots = L - ctx_len
    gaps = torch.arange(1, n_slots + 1, device=device, dtype=torch.float32)
    probs = (gaps.pow(-power_a) / gaps.pow(-power_a).sum()).unsqueeze(0).expand(B, n_slots)
    q_pos = ctx_len + torch.multinomial(probs, num_samples=K, replacement=False)
    inp.scatter_(1, q_pos, keys)
    tgt = torch.full((B, L), IGNORE_INDEX, dtype=torch.long, device=device)
    tgt.scatter_(1, q_pos, vals)
    return inp, tgt


def batch_passkey(B: int, L: int, device: torch.device, k_digits: int = 4, vocab: int = 64, depth_lo: float = 0.05, depth_hi: float = 0.85) -> Tuple[torch.Tensor, torch.Tensor]:
    """Official Autoregressive Single-Needle Passkey Retrieval (Mohtashami & Jaggi / FoPE / RULER).

    Tokens: 0=BOS, 1=NEEDLE_START, 2=NEEDLE_END, 3=QUERY_CUE, 4..13=digits(0..9), 14..vocab-1=distractors.
    At tail: autoregressive teacher-forced `[QUERY_CUE, d0, d1, d2] -> target [d0, d1, d2, d3]`.
    """
    seq = torch.randint(14, vocab, (B, L + 1), device=device)
    seq[:, 0] = 0
    digits = torch.randint(0, 10, (B, k_digits), device=device) + 4

    max_p = L - 2 * k_digits - 4
    lo = max(1, int(depth_lo * max_p))
    hi = max(lo + 1, int(depth_hi * max_p))
    pos = torch.randint(lo, hi, (B, 1), device=device)
    seq.scatter_(1, pos, torch.ones((B, 1), dtype=torch.long, device=device))
    offs = torch.arange(1, k_digits + 1, device=device).view(1, k_digits)
    seq.scatter_(1, pos + offs, digits)
    seq.scatter_(1, pos + k_digits + 1, torch.full((B, 1), 2, dtype=torch.long, device=device))

    q_start = L - k_digits
    seq[:, q_start] = 3
    seq[:, q_start + 1 : q_start + 1 + k_digits] = digits
    inp = seq[:, :-1]
    tgt = torch.full((B, L), IGNORE_INDEX, dtype=torch.long, device=device)
    tgt[:, q_start : q_start + k_digits] = digits
    return inp, tgt


def batch_selective_copy(B: int, L: int, device: torch.device, M: int = 8, vocab: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """Official Autoregressive Selective Copy (Mamba / CoPE): M marked tokens scattered in blanks ->
    teacher-forced tail `[COPY_START, p_0, ..., p_{M-2}] -> target [p_0, ..., p_{M-1}]`.
    """
    seq = torch.zeros((B, L + 1), dtype=torch.long, device=device)
    payload = torch.randint(2, 18, (B, M), device=device)
    usable = L - M - 2
    rand_pos = torch.argsort(torch.rand(B, usable, device=device), dim=-1)[:, :M] + 1
    rand_pos, _ = torch.sort(rand_pos, dim=-1)
    seq.scatter_(1, rand_pos, payload)

    q_start = L - M
    seq[:, q_start] = 1  # COPY_START
    seq[:, q_start + 1 : q_start + 1 + M] = payload
    inp = seq[:, :-1]
    tgt = torch.full((B, L), IGNORE_INDEX, dtype=torch.long, device=device)
    tgt[:, q_start : q_start + M] = payload
    return inp, tgt


def batch_var_tracking(B: int, L: int, device: torch.device, num_hops: int = 2, num_chains: int = 3, vocab: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """RULER-style Multi-Hop Variable Tracking (2-hop pointer chaining across distractor spans).

    Tokens: 0=BOS, 1=ASSIGN, 2=QUERY, 3..26=var_ids, 27..42=root_vals, 43..63=distractors.
    """
    seq = torch.randint(43, vocab, (B, L), device=device)
    seq[:, 0] = 0
    total_vars = num_chains * (num_hops + 1)
    var_ids = (torch.argsort(torch.rand(B, 24, device=device), dim=-1)[:, :total_vars] + 3).view(B, num_chains, num_hops + 1)
    root_vals = torch.randint(0, 16, (B, num_chains), device=device) + 27

    n_stmts = num_chains * (num_hops + 1)
    usable = L - 6
    stride = max(4, usable // n_stmts)
    s_idx = 0
    for hop in range(num_hops + 1):
        for c in range(num_chains):
            base_p = 1 + s_idx * stride
            jitter = torch.randint(0, max(1, stride - 3), (B, 1), device=device)
            p = (base_p + jitter).clamp(max=L - 6)
            lhs = var_ids[:, c, hop : hop + 1]
            rhs = root_vals[:, c : c + 1] if hop == 0 else var_ids[:, c, hop - 1 : hop]
            seq.scatter_(1, p, lhs)
            seq.scatter_(1, p + 1, torch.ones((B, 1), dtype=torch.long, device=device))
            seq.scatter_(1, p + 2, rhs)
            s_idx += 1

    # Query random chain's terminal variable at tail
    q_chain = torch.randint(0, num_chains, (B,), device=device)
    b_idx = torch.arange(B, device=device)
    q_var = var_ids[b_idx, q_chain, num_hops]
    ans = root_vals[b_idx, q_chain]
    seq[:, L - 2] = 2
    seq[:, L - 1] = q_var
    tgt = torch.full((B, L), IGNORE_INDEX, dtype=torch.long, device=device)
    tgt[:, L - 1] = ans
    return seq, tgt


TASK_CONFIGS = {
    "mqar": {"fn": batch_zoology_mqar, "train_len": 64, "eval_lens": [64, 128, 256, 512, 1024], "steps": 1000, "n_layers": 2},
    "passkey": {"fn": batch_passkey, "train_len": 128, "eval_lens": [128, 256, 512, 1024], "steps": 1000, "n_layers": 2},
    "selective_copy": {"fn": batch_selective_copy, "train_len": 64, "eval_lens": [64, 128, 256, 512], "steps": 1200, "n_layers": 2},
    "var_tracking": {"fn": batch_var_tracking, "train_len": 128, "eval_lens": [128, 256, 512, 1024], "steps": 1500, "n_layers": 3},
}


@torch.no_grad()
def eval_model_on_lengths(model: torch.nn.Module, batch_fn, eval_lens: List[int], device: torch.device, eval_batches: int = 4, eval_bs: int = 128) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    for el in eval_lens:
        bs = max(16, min(eval_bs, max(16, (eval_bs * 128) // el)))
        tot = 0
        corr = 0
        torch.manual_seed(9999 + el)
        for _ in range(eval_batches):
            inp, tgt = batch_fn(bs, el, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(inp)
            v = tgt != IGNORE_INDEX
            corr += int(((logits.argmax(dim=-1) == tgt) & v).sum().item())
            tot += int(v.sum().item())
        out[str(el)] = corr / max(1, tot)
    return out


@torch.no_grad()
def layerwise_intervention(model: QNMTransformerLM, batch_fn, eval_len: int, device: torch.device) -> Dict[str, float]:
    model.eval()
    torch.manual_seed(7777 + eval_len)
    inp, tgt = batch_fn(256, eval_len, device)
    v = tgt != IGNORE_INDEX
    n_v = max(1, int(v.sum().item()))

    res: Dict[str, float] = {}
    full_lg = model(inp)
    res["full"] = float(((full_lg.argmax(-1) == tgt) & v).sum().item()) / n_v
    for li in range(len(model.blocks)):
        for mode in ("zero_loc", "zero_sem"):
            x = model.embed(inp)
            for idx, blk in enumerate(model.blocks):
                x = blk(x, ablate_override=(mode if idx == li else None))
            lg = model._project_logits(model.final_norm(x))
            res[f"L{li}_{mode}"] = float(((lg.argmax(-1) == tgt) & v).sum().item()) / n_v
    return res


def run_task(task_name: str, seed: int, device: torch.device) -> Dict[str, object]:
    spec = TASK_CONFIGS[task_name]
    batch_fn = spec["fn"]
    train_len = spec["train_len"]
    eval_lens = spec["eval_lens"]
    steps = spec["steps"]
    n_layers = spec["n_layers"]
    max_len = max(eval_lens) + 32

    print(f"\n================ STAGE 1: {task_name.upper()} (L_train={train_len} -> {eval_lens}, seed={seed}) ================", flush=True)
    task_out: Dict[str, object] = {"train_len": train_len, "eval_lens": eval_lens, "models": {}, "qnm_mechanisms": None}
    rope_state = None

    for pe in TRAIN_PES:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        pe_type = "qnm_rope" if pe == "qnm_static" else pe
        gamma_mode = "static" if pe == "qnm_static" else "dynamic"
        cfg = QNMTransformerConfig(
            pe_type=pe_type,
            vocab_size=64,
            d_model=128,
            n_layers=n_layers,
            n_heads=4,
            d_k=32,
            d_v=32,
            max_seq_len=max_len,
            yarn_orig_max_seq_len=train_len,
            swa_window=max(16, train_len // 2),
            hybrid_global_every=n_layers,
            gamma_mode=gamma_mode,
            use_triton=(device.type == "cuda"),
        )
        m = build_lm(cfg).to(device)
        decay_p, no_decay_p = [], []
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "norm" in n or "bias" in n or "embed" in n or "gamma" in n:
                no_decay_p.append(p)
            else:
                decay_p.append(p)
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 0.01}, {"params": no_decay_p, "weight_decay": 0.0}],
            lr=1e-3,
        )

        m.train()
        last_loss = 0.0
        for step in range(1, steps + 1):
            inp, tgt = batch_fn(128, train_len, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = m(inp)
                loss = F.cross_entropy(logits.float().view(-1, 64), tgt.view(-1), ignore_index=IGNORE_INDEX)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.item())

        if pe == "rope":
            rope_state = {k: v.detach().clone() for k, v in m.state_dict().items()}

        accs = eval_model_on_lengths(m, batch_fn, eval_lens, device)
        task_out["models"][pe] = {"train_loss": last_loss, "acc_by_len": accs}
        acc_str = " | ".join(f"L={k}:{v:.3f}" for k, v in accs.items())
        print(f"  [{pe:12s}] loss={last_loss:.4f} | {acc_str}", flush=True)

        if pe == "qnm_rope" and isinstance(m, QNMTransformerLM):
            probe_inp, _ = batch_fn(8, eval_lens[-1], device)
            prof = extract_gamma_profile(m, probe_inp)
            iv_train = layerwise_intervention(m, batch_fn, train_len, device)
            iv_extrap = layerwise_intervention(m, batch_fn, eval_lens[-2], device)
            task_out["qnm_mechanisms"] = {
                "gamma_mean": prof["gamma_mean"].tolist(),
                "half_life": prof["half_life"].tolist(),
                "intervention_train_len": iv_train,
                "intervention_extrap_len": iv_extrap,
            }
            print(f"    -> QNM intervention (L={train_len}): {iv_train}", flush=True)
            print(f"    -> QNM intervention (L={eval_lens[-2]}): {iv_extrap}", flush=True)

    # Zero-shot YaRN evaluated directly on RoPE weights (exact official usage, zero extra training!)
    if rope_state is not None:
        yarn_cfg = QNMTransformerConfig(
            pe_type="yarn", vocab_size=64, d_model=128, n_layers=n_layers, n_heads=4,
            d_k=32, d_v=32, max_seq_len=max_len, yarn_orig_max_seq_len=train_len, use_triton=False,
        )
        m_yarn = build_lm(yarn_cfg).to(device)
        m_yarn.load_state_dict(rope_state, strict=False)
        accs_y = eval_model_on_lengths(m_yarn, batch_fn, eval_lens, device)
        task_out["models"]["yarn_zs"] = {"train_loss": task_out["models"]["rope"]["train_loss"], "acc_by_len": accs_y}
        acc_str = " | ".join(f"L={k}:{v:.3f}" for k, v in accs_y.items())
        print(f"  [{'yarn_zs':12s}] (from rope) | {acc_str}", flush=True)

    return task_out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=["mqar", "passkey", "selective_copy"], choices=list(TASK_CONFIGS.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default="runs/stage1_hexagon_s42.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_res = {"seed": args.seed, "tasks": {}}
    for t in args.tasks:
        all_res["tasks"][t] = run_task(t, args.seed, device)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved full Stage 1 Hexagon results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
