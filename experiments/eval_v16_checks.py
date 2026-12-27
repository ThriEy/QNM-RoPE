"""Recheck reference full-attention and energy protocols, plus paired branch interventions.
Run after eval_v16_matched_cache with --out-dir pointing to its results folder.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.eval_causal_and_counterfactual import (
    build_counterbalanced_overwrite_tuples,
    eval_counterbalanced_overwrite,
    eval_equal_pos_counterfactual_copy,
)
from experiments.eval_v16_matched_cache import (
    CUE,
    GAP,
    PAIRS,
    ROOT,
    SEED,
    SPAN,
    B,
    C,
    build_counterfactual_copy_pairs,
    load_15m_checkpoint,
    load_token_bytes,
    run_fp64_energy_audit,
    save,
)
from qnm_rope.kernels import HAS_TRITON


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-bin")
    ap.add_argument("--token-bytes")
    args = ap.parse_args()
    folder = args.out_dir
    protocol = json.loads((folder / "protocol.json").read_text())
    cfg = json.loads((ROOT / "config.json").read_text())["args"]
    torch.set_num_threads(1)
    device = torch.device("cuda")
    assert torch.cuda.is_bf16_supported() and HAS_TRITON
    ckpt = ROOT / "ckpt_final.pt"
    val = Path(args.val_bin or cfg["val_bin"])
    tok = Path(args.token_bytes or cfg["token_bytes"])
    for key, path in [("model", ckpt), ("val", val), ("bytes", tok)]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol[key + "_sha256"]
    mm = np.memmap(val, dtype=np.uint16, mode="r")
    tb = load_token_bytes(str(tok))
    model = load_15m_checkpoint("qnm_rope", str(ckpt), 32768, 32768, device)
    path = folder / "cuda_checks.json"
    data = json.loads(path.read_text()) if path.exists() else {"device": torch.cuda.get_device_name()}
    if "table2" not in data:
        data["table2"] = eval_equal_pos_counterfactual_copy(model, mm, tb, [GAP], device=device)[
            str(GAP)
        ]
        save(path, data)
        print("Table 2", data["table2"], flush=True)
    if "content_conflict" not in data:
        content_ckpt = ROOT.parent / "split_64_0_pure_nope_norm" / "ckpt_final.pt"
        content = load_15m_checkpoint("qnm_rope", str(content_ckpt), 32768, 32768, device)
        assert content.cfg.d_loc == 0
        data["content_sha256"] = hashlib.sha256(content_ckpt.read_bytes()).hexdigest()
        pairs = build_counterbalanced_overwrite_tuples(mm, n_samples=32, seed=2029)
        data["content_conflict"] = eval_counterbalanced_overwrite(content, pairs, tb, device=device)
        data["static_check"] = eval_counterbalanced_overwrite(
            model, pairs, tb, gap2_list=[512], device=device
        )
        save(path, data)
        print("Conflict", data["content_conflict"]["512"], data["static_check"], flush=True)

    # For each branch, use both contexts and score identical targets at identical positions.
    rep, ctrl = build_counterfactual_copy_pairs(mm, PAIRS, SPAN, GAP, SEED)
    probes = data.setdefault("probes", {})
    for name in ["full"] + [f"L{n}_{b}" for n in range(8) for b in ("loc", "sem")]:
        if name in probes:
            continue
        hook = None
        if name != "full":
            layer, branch = name.split("_")

            def intervene(mod, args, kwargs, branch=branch):
                return args, dict(kwargs, ablate_override="zero_" + branch)

            hook = model.blocks[int(layer[1:])].register_forward_pre_hook(intervene, with_kwargs=True)
        rows = []
        try:
            for i in range(PAIRS):
                row = {}
                for k, batch in (("repeat", rep), ("control", ctrl)):
                    seq = batch[i : i + 1].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(seq[:, :-1])
                    y = seq[0, -(SPAN - CUE) :]
                    losses = F.cross_entropy(logits[0, -len(y) :].float(), y, reduction="none").cpu()
                    sizes = tb[y.cpu()]
                    row[k] = float(losses[sizes > 0].sum()) / math.log(2)
                    row["bytes"] = int(sizes.sum())
                    del logits
                rows.append(row)
        finally:
            if hook is not None:
                hook.remove()
        probes[name] = rows
        save(path, data)
        gain = sum(x["control"] - x["repeat"] for x in rows) / sum(x["bytes"] for x in rows)
        print(name, gain, flush=True)
        if name == "full":
            assert abs(gain - data["table2"]["cf_copy_gain"]) < 1e-5

    sample = torch.from_numpy(np.array(mm[:4095], dtype=np.int64)).unsqueeze(0).to(device)
    for label, cfg in (("C", C), ("B", B)):
        key = "fp64_from_cuda_" + label
        if key not in data:
            data[key] = run_fp64_energy_audit(model, sample, **cfg)
            save(path, data)
        print(key, data[key], flush=True)


if __name__ == "__main__":
    main()
