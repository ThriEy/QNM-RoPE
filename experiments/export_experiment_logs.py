"""Export All Raw QNM-RoPE Experiment Artifacts into Structured Markdown Archive Logs.

Reads all raw JSON / JSONL outputs under `runs/` and writes self-contained,
reproducible, raw Markdown logs into `docs/experiment_logs/`:
  - README.md                                        : Master registry & live status
  - 01_stage1_synthetic_10pe.md                      : Stage 1 synthetic 10-PE suite
  - 02_stage2_15m_pretrain_10pe.md                   : Stage 2 15M LM pretraining (1K -> 32K)
  - 03_deep_15m_eval_copy_entropy_kv_intervention.md : Zero-retraining 5-part deep eval
  - 04_uptraining_and_rkhs_diagnostics.md            : Uptraining, KV Pareto, FP64 audit, token gamma_t
  - 05_stage3_ablations_15m.md                       : Stage 3 5-axis core QNM-RoPE ablations

Designed to be re-run idempotently after every completed run.
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


PE_ORDER = [
    "qnm_rope",
    "qnm_static",
    "fox",
    "xpos",
    "rope",
    "yarn_zs",
    "alibi",
    "hope",
    "hybrid_rnope",
    "fire",
    "nope",
]

ABLATION_ORDER = [
    "qnm_rope_default",
    "gamma_static_learnable",
    "zero_damping_32_32",
    "zero_damping_hope_grid",
    "static_split_0_64_pure_damped_rope",
    "static_qknorm_joint",
    "qnm_d_zero_floor",
    "split_0_64_pure_damped_rope",
    "split_64_0_pure_nope_norm",
    "qknorm_joint",
    "no_slow_anchor",
]


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _fmt(val: Any, digits: int = 4, fallback: str = "-") -> str:
    if val is None:
        return fallback
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def _export_stage1(runs_root: Path, out_dir: Path, ts: str) -> str:
    p = runs_root / "stage1_hexagon_s42.json"
    data = _load_json(p)
    lines = [
        "# Experiment Log 01: Stage 1 Synthetic 10-PE Benchmark (`seed=42`)",
        "",
        f"- **Updated**: `{ts}`",
        f"- **Source JSON**: `runs/stage1_hexagon_s42.json`",
        "- **Protocol**: 2-layer Transformer (`d_model=128, H=4, d_k=32`), 10 parameter-matched PE families, official Zoology MQAR (`L_train=64, K=4 -> 1024`), Passkey (`L_train=128 -> 1024`), Selective Copy (`L_train=64 -> 512`).",
        "",
    ]
    if data is None:
        lines.append("> Pending: `runs/stage1_hexagon_s42.json` not found.")
        (out_dir / "01_stage1_synthetic_10pe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return "Pending"

    tasks = data.get("tasks", {})
    for tname, tdata in tasks.items():
        eval_lens = [str(x) for x in tdata.get("eval_lens", [])]
        lines.append(f"## Task: `{tname}` (`train_len={tdata.get('train_len')}`)")
        lines.append("")
        hdr = "| PE Variant | Final Train Loss | " + " | ".join(f"Acc@{L}" for L in eval_lens) + " |"
        sep = "| :--- | ---: | " + " | ".join("---:" for _ in eval_lens) + " |"
        lines.extend([hdr, sep])
        models = tdata.get("models", {})
        ordered = [k for k in PE_ORDER if k in models] + [k for k in models if k not in PE_ORDER]
        for pe in ordered:
            m = models[pe]
            accs = m.get("acc_by_len", {})
            row = f"| `{pe}` | {_fmt(m.get('train_loss'), 5)} | " + " | ".join(_fmt(accs.get(L), 4) for L in eval_lens) + " |"
            lines.append(row)
        lines.append("")

        mech = tdata.get("qnm_mechanisms")
        if mech:
            lines.append(f"### QNM-RoPE Mechanistic Diagnostics (`{tname}`)")
            lines.append("")
            lines.append("- **Mean Damping Rate `gamma_mean` (Layer x Head)**:")
            for li, row in enumerate(mech.get("gamma_mean", [])):
                vals = ", ".join(f"{float(v):.5f}" for v in row)
                hl = ", ".join(f"{float(v):.2f}" for v in mech.get("half_life", [[]])[li]) if li < len(mech.get("half_life", [])) else "-"
                lines.append(f"  - `L{li}`: `gamma=[{vals}]` | `half_life(tokens)=[{hl}]`")
            iv_tr = mech.get("intervention_train_len", {})
            iv_ex = mech.get("intervention_extrap_len", {})
            if iv_tr or iv_ex:
                lines.append("")
                lines.append("| Intervention Mode | Train-Length Acc | Extrap-Length Acc |")
                lines.append("| :--- | ---: | ---: |")
                keys = list(dict.fromkeys(list(iv_tr.keys()) + list(iv_ex.keys())))
                for k in keys:
                    lines.append(f"| `{k}` | {_fmt(iv_tr.get(k), 4)} | {_fmt(iv_ex.get(k), 4)} |")
            lines.append("")

    (out_dir / "01_stage1_synthetic_10pe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"Complete ({len(tasks)} tasks)"


def _export_stage2(runs_root: Path, out_dir: Path, ts: str) -> str:
    stage2 = runs_root / "stage2_15m_s42"
    lines = [
        "# Experiment Log 02: Stage 2 15M ClimbMix Pretraining (`1K -> 32K`, `seed=42`)",
        "",
        f"- **Updated**: `{ts}`",
        "- **Backbone**: Decoder-only Transformer (`d_model=256, n_layers=8, n_heads=4, d_k=64, SwiGLU=768, vocab=32768`, tied embeddings, ~15.22M total / ~6.83M non-embedding).",
        "- **Training Protocol**: `seq_len=1024, batch_size=8, grad_accum=4` (`32,768 tok/step`), `max_steps=4000` (`131,072,000 tokens`, ~19.2x non-emb Chinchilla), `AdamW lr=1e-3, wd=0.1, grad_clip=1.0`, WSD schedule, BF16 AMP, `--no-cuda-graph --gpu-duty 0.90`, exact True BPB via `token_bytes.npy`.",
        "- **Source Root**: `runs/stage2_15m_s42/`",
        "",
    ]

    entries: Dict[str, Dict[str, Any]] = {}
    if stage2.exists():
        for pe in PE_ORDER:
            if pe == "yarn_zs":
                ys = _load_json(stage2 / "yarn_zs_summary.json")
                if ys:
                    entries["yarn_zs"] = {"summary": ys, "log": [], "config": None}
            else:
                sp = stage2 / pe / "summary.json"
                sd = _load_json(sp)
                if sd:
                    entries[pe] = {
                        "summary": sd,
                        "log": _load_jsonl(stage2 / pe / "train_log.jsonl"),
                        "config": _load_json(stage2 / pe / "config.json"),
                    }

    done_n = len(entries)
    lines.append(f"## 1. Main Comparison Table ({done_n}/10 PE Variants Completed)")
    lines.append("")
    lens = ["1024", "2048", "4096", "8192", "16384", "32768"]
    lines.append("### 1A. Tail-1K True BPB (last 1,024 tokens per sequence; 8 eval seqs/length)")
    lines.append("")
    lines.append("| PE Variant | Params | 1K Val BPB (64 seq) | 1K Tail | 2K Tail | 4K Tail | 8K Tail | 16K Tail | 32K Tail | 32K Full PPL | Avg tok/s |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    stage2_pes = [p for p in PE_ORDER if p != "qnm_static"]
    for pe in stage2_pes:
        if pe not in entries:
            lines.append(f"| `{pe}` | - | *(pending)* | - | - | - | - | - | - | - | - |")
            continue
        sd = entries[pe]["summary"]
        log = entries[pe]["log"]
        ext = sd.get("extrapolation", {})
        tps = log[-1].get("tok_per_sec") if log else None
        params = sd.get("params")
        p_str = f"{int(params):,d}" if params is not None else "-"
        t_str = f"{float(tps):,.0f}" if tps is not None else "-"
        tails = [_fmt(ext.get(L, {}).get("tail_bpb"), 4) for L in lens]
        ppl32 = _fmt(ext.get("32768", {}).get("full_ppl"), 2)
        lines.append(
            f"| `{pe}` | {p_str} | {_fmt(sd.get('final_val_bpb'), 4)} | "
            + " | ".join(tails)
            + f" | {ppl32} | {t_str} |"
        )
    lines.append("")

    lines.append("### 1B. Full-Sequence True BPB & Delta BPB (`tail - prefix`)")
    lines.append("")
    lines.append("| PE Variant | 1K Full | 2K Full | 4K Full | 8K Full | 16K Full | 32K Full | 4K Delta | 8K Delta | 32K Delta |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for pe in PE_ORDER:
        if pe not in entries:
            continue
        ext = entries[pe]["summary"].get("extrapolation", {})
        fulls = [_fmt(ext.get(L, {}).get("full_bpb"), 4) for L in lens]
        d4 = _fmt(ext.get("4096", {}).get("delta_bpb"), 4)
        d8 = _fmt(ext.get("8192", {}).get("delta_bpb"), 4)
        d32 = _fmt(ext.get("32768", {}).get("delta_bpb"), 4)
        lines.append(f"| `{pe}` | " + " | ".join(fulls) + f" | {d4} | {d8} | {d32} |")
    lines.append("")

    lines.append("## 2. Per-Model Training Trajectories (Raw `train_log.jsonl` Milestones)")
    lines.append("")
    for pe in PE_ORDER:
        if pe not in entries or not entries[pe]["log"]:
            continue
        log = entries[pe]["log"]
        lines.append(f"### `{pe}`")
        lines.append("")
        lines.append("| Step | Tokens | LR | Train Loss | Val BPB (64 seq) | Val PPL | Throughput (tok/s) |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in log:
            step = int(r.get("step", 0))
            if step in (1, 1000, 2000, 3000, 4000) or "val_bpb" in r:
                lines.append(
                    f"| {step} | {int(r.get('tokens', 0)):,d} | {float(r.get('lr', 0.0)):.2e} | "
                    f"{_fmt(r.get('train_loss'), 4)} | {_fmt(r.get('val_bpb'), 4)} | "
                    f"{_fmt(r.get('val_ppl'), 2)} | {float(r.get('tok_per_sec', 0.0)):,.0f} |"
                )
        lines.append("")

    # QNM learned gamma profile from summary
    if "qnm_rope" in entries and entries["qnm_rope"]["summary"].get("mechanisms"):
        mech = entries["qnm_rope"]["summary"]["mechanisms"]
        lines.append("## 3. Learned 15M QNM-RoPE Damping Spectrum (`gamma_mean` & Effective Half-Life)")
        lines.append("")
        lines.append("| Layer | H0 gamma (HL) | H1 gamma (HL) | H2 gamma (HL) | H3 gamma (HL) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        g_mat = mech.get("gamma_mean", [])
        hl_mat = mech.get("half_life", [])
        for li, grow in enumerate(g_mat):
            hlrow = hl_mat[li] if li < len(hl_mat) else [None] * len(grow)
            cells = [f"{float(g):.5f} ({float(h):.0f})" for g, h in zip(grow, hlrow)]
            lines.append(f"| `L{li}` | " + " | ".join(cells) + " |")
        lines.append("")

    (out_dir / "02_stage2_15m_pretrain_10pe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"{done_n}/10 PEs complete"


def _export_deep_eval(runs_root: Path, out_dir: Path, ts: str) -> str:
    p = runs_root / "stage2_15m_s42" / "deep_15m_eval_suite.json"
    data = _load_json(p)
    lines = [
        "# Experiment Log 03: Zero-Retraining 5-Part Deep Evaluation over 15M Checkpoints",
        "",
        f"- **Updated**: `{ts}`",
        "- **Source JSON**: `runs/stage2_15m_s42/deep_15m_eval_suite.json`",
        "- **Script**: `experiments/eval_15m_suite.py`",
        "",
    ]
    if data is None:
        lines.append("> Pending: `deep_15m_eval_suite.json` not found.")
        (out_dir / "03_deep_15m_eval_copy_entropy_kv_intervention.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return "Pending"

    loaded = data.get("models_loaded", [])
    lines.append(f"- **Models Evaluated ({len(loaded)})**: `{', '.join(loaded)}`")
    lines.append("")

    # 1. Repeated-Span Copy
    rsc = data.get("repeated_span_copy", {})
    dists = ["256", "512", "1024", "2048", "4096", "6144"]
    lines.append("## 1. Real-Text Repeated-Span Copy (`span_len=128, cue_len=16, n_samples=16`)")
    lines.append("")
    lines.append("Metric: `Copy BPB (Copy Gain = First BPB - Copy BPB | Copy Acc)`. Positive gain means lower BPB on the second occurrence. Its position and prefix also differ.")
    lines.append("")
    lines.append("| PE Variant | " + " | ".join(f"D={d}" for d in dists) + " |")
    lines.append("| :--- | " + " | ".join("---:" for _ in dists) + " |")
    ordered = [k for k in PE_ORDER if k in rsc] + [k for k in rsc if k not in PE_ORDER]
    for pe in ordered:
        row_cells = []
        for d in dists:
            cell = rsc[pe].get(d)
            if not cell:
                row_cells.append("-")
            else:
                row_cells.append(f"{cell['copy_bpb']:.3f} ({cell['copy_gain']:+.3f} / {100*cell['copy_acc']:.1f}%)")
        lines.append(f"| `{pe}` | " + " | ".join(row_cells) + " |")
    lines.append("")

    # 2. Attention Entropy & Far-Field Mass
    ent = data.get("attention_entropy_4k", {})
    if ent:
        lines.append("## 2. Attention Entropy & Far-Field Attention Mass (`L=4096`, distance `> 1024`)")
        lines.append("")
        lines.append("| PE Variant | Mean Attention Entropy (nats) | Far-Field Mass `>1K` (%) |")
        lines.append("| :--- | ---: | ---: |")
        ordered_e = [k for k in PE_ORDER if k in ent] + [k for k in ent if k not in PE_ORDER]
        for pe in ordered_e:
            e = ent[pe]
            lines.append(f"| `{pe}` | {_fmt(e.get('mean_entropy_nats'), 4)} | {100.0 * float(e.get('far_field_mass_gt_1k', 0.0)):.2f}% |")
        lines.append("")

    # 3. KV Compression under Long-Range Copy (D=2048)
    kvc = data.get("kv_compression_on_copy_d2048", [])
    if kvc:
        lines.append("## 3. KV-Cache Compression under Long-Range Repeated-Span Copy (`D=2048, n_samples=4`)")
        lines.append("")
        lines.append("| Config | KV Retention | First BPB | Copy BPB (↓) | Copy Gain (↑) | Copy Acc (↑) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for row in kvc:
            lines.append(
                f"| `{row['label']}` | {100.0*float(row['retention']):.1f}% | "
                f"{row['first_bpb']:.4f} | {row['copy_bpb']:.4f} | {row['copy_gain']:+.4f} | {100.0*float(row['copy_acc']):.2f}% |"
            )
        lines.append("")

    # 4. Layer-Wise Causal Subspace Intervention
    lwi = data.get("layerwise_intervention_15m", {})
    if lwi:
        lines.append("## 4. Layer-Wise Causal Subspace Intervention (`L0..L7`, 15M QNM-RoPE)")
        lines.append("")
        lines.append(
            f"- Baseline: `1K LM NLL = {lwi.get('baseline_1k_lm_loss', 0.0):.4f} nats` | "
            f"`D=2048 Copy BPB = {lwi.get('baseline_d2048_copy_bpb', 0.0):.4f}`"
        )
        lines.append("")
        lines.append("QNM-D. We zero the corresponding Q/K components across all heads of one layer. Values remain intact.")
        lines.append("")
        lines.append("| Layer | 1K LM ΔNLL (zero rotary score) | 1K LM ΔNLL (zero content score) | D=2048 Copy ΔBPB (zero rotary score) | D=2048 Copy ΔBPB (zero content score) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for row in lwi.get("layers", []):
            lines.append(
                f"| `L{int(row['layer'])}` | {row['delta_lm_zero_loc']:+.4f} | {row['delta_lm_zero_sem']:+.4f} | "
                f"{row['delta_copy_zero_loc']:+.4f} | {row['delta_copy_zero_sem']:+.4f} |"
            )
        lines.append("")

    # 5. Training-Free Log-Scaling
    ls = data.get("qnm_log_scaling_32k", {})
    if ls:
        lines.append("## 5. Training-Free Log-Attention Scaling Diagnostic on QNM-RoPE (`q_sem * (1 + alpha * ln(t/1024))`)")
        lines.append("")
        lines.append("| Alpha | 1K Tail | 4K Tail | 8K Tail | 16K Tail | 32K Tail | 32K Full |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k, v in ls.items():
            lines.append(
                f"| `{k}` | {_fmt(v.get('L1024_tail'), 4)} | {_fmt(v.get('L4096_tail'), 4)} | "
                f"{_fmt(v.get('L8192_tail'), 4)} | {_fmt(v.get('L16384_tail'), 4)} | "
                f"{_fmt(v.get('L32768_tail'), 4)} | {_fmt(v.get('L32768_full'), 4)} |"
            )
        lines.append("")

    (out_dir / "03_deep_15m_eval_copy_entropy_kv_intervention.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"Complete ({len(loaded)} models)"


def _export_uptrain_and_rkhs(runs_root: Path, out_dir: Path, ts: str) -> str:
    up = _load_json(runs_root / "roi1_uptrain_15m" / "uptrain_summary.json")
    dd = _load_json(runs_root / "stage2_15m_s42" / "qnm_rope" / "deep_diagnostics.json")
    kv4 = _load_json(runs_root / "stage2_15m_s42" / "qnm_rope" / "kv_pareto_4k.json")
    lines = [
        "# Experiment Log 04: Uptraining Recalibration, RKHS KV Pareto, FP64 Energy Audit & Token-Level `gamma_t`",
        "",
        f"- **Updated**: `{ts}`",
        "- **Sources**: `runs/roi1_uptrain_15m/uptrain_summary.json`, `runs/stage2_15m_s42/qnm_rope/deep_diagnostics.json`, `runs/stage2_15m_s42/qnm_rope/kv_pareto_4k.json`",
        "",
    ]

    if up:
        lines.append("## 1. 10%-Budget Uptraining Recalibration (`RoPE -> QNM-RoPE` vs `DroPE: RoPE -> NoPE`, 400 steps)")
        lines.append("")
        lines.append("| Target PE | 1K Tail | 2K Tail | 4K Tail | 8K Tail | 16K Tail | 32K Tail | 32K Full BPB | 32K Full PPL |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k, v in up.get("runs", {}).items():
            ext = v.get("extrapolation", {})
            tails = [_fmt(ext.get(L, {}).get("tail_bpb"), 4) for L in ["1024", "2048", "4096", "8192", "16384", "32768"]]
            lines.append(
                f"| `{k}` | " + " | ".join(tails) + f" | {_fmt(ext.get('32768', {}).get('full_bpb'), 4)} | {_fmt(ext.get('32768', {}).get('full_ppl'), 2)} |"
            )
        lines.append("")

    if dd:
        ea = dd.get("fp64_energy_audit")
        if ea:
            lines.append("## 2. FP64 Dual-Zone Value-Energy Monotonicity Audit (`L=4096`, all 8 layers x 4 heads)")
            lines.append("")
            for k, v in ea.items():
                lines.append(f"- `{k}`: `{v}`")
            lines.append("")

        kvp = dd.get("kv_pareto", {})
        if isinstance(kvp, dict):
            for seq_len_key, rows in kvp.items():
                n_seqs_tag = f", n_seqs={rows[0].get('n_seqs', 1)}" if rows and "n_seqs" in rows[0] else ""
                has_delta = bool(rows and any("delta_tail_bpb_mean" in r for r in rows))
                lines.append(f"## 3. Language Modeling KV-Cache Pareto (`L={seq_len_key}{n_seqs_tag}`)")
                lines.append("")
                if has_delta:
                    lines.append("| Method | Retention | Avg Slots | Full BPB | Tail BPB | `ΔTail BPB` (mean ± std) |")
                    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
                else:
                    lines.append("| Method | Retention | Avg Slots | Full BPB | Tail BPB |")
                    lines.append("| :--- | ---: | ---: | ---: | ---: |")
                for row in rows:
                    ret = row.get("retention", row.get("avg_retention"))
                    ret_std = row.get("retention_std")
                    if ret is not None and ret_std is not None:
                        ret_s = f"{100.0*float(ret):.1f}±{100.0*float(ret_std):.1f}%"
                    elif ret is not None:
                        ret_s = f"{100.0*float(ret):.1f}%"
                    else:
                        ret_s = "-"
                    if has_delta:
                        dm = row.get("delta_tail_bpb_mean")
                        ds = row.get("delta_tail_bpb_std")
                        d_s = f"{float(dm):+.5f}±{float(ds):.5f}" if (dm is not None and ds is not None and row.get("label") != "full") else "0.00000"
                        lines.append(
                            f"| `{row.get('label', '-')}` | {ret_s} | {_fmt(row.get('avg_slots'), 1)} | "
                            f"{_fmt(row.get('full_bpb'), 4)} | {_fmt(row.get('tail_bpb'), 4)} | {d_s} |"
                        )
                    else:
                        lines.append(
                            f"| `{row.get('label', '-')}` | {ret_s} | {_fmt(row.get('avg_slots'), 1)} | "
                            f"{_fmt(row.get('full_bpb'), 4)} | {_fmt(row.get('tail_bpb'), 4)} |"
                        )
                lines.append("")

        tg = dd.get("token_gamma")
        if isinstance(tg, dict):
            lines.append("## 4. Emergent Token-Level Damping Rate `gamma_t` (Last Layer `L7`)")
            lines.append("")
            hi = tg.get("highest_damping_last_layer", [])
            lo = tg.get("lowest_damping_last_layer", [])
            if hi:
                lines.append("### Highest Damping Tokens (`L7`)")
                lines.append("")
                lines.append("| Rank | Position | Token | `gamma_t` |")
                lines.append("| ---: | ---: | :--- | ---: |")
                for idx, item in enumerate(hi[:12], 1):
                    tok_s = repr(item.get("token", item.get("tok", "")))
                    lines.append(
                        f"| {idx} | {item.get('pos', item.get('position', '-'))} | `{tok_s}` | {_fmt(item.get('gamma', item.get('gamma_t')), 5)} |"
                    )
                lines.append("")
            if lo:
                lines.append("### Lowest Damping Tokens (`L7`)")
                lines.append("")
                lines.append("| Rank | Position | Token | `gamma_t` |")
                lines.append("| ---: | ---: | :--- | ---: |")
                for idx, item in enumerate(lo[:12], 1):
                    tok_s = repr(item.get("token", item.get("tok", "")))
                    lines.append(
                        f"| {idx} | {item.get('pos', item.get('position', '-'))} | `{tok_s}` | {_fmt(item.get('gamma', item.get('gamma_t')), 5)} |"
                    )
                lines.append("")

    if kv4:
        rows = kv4 if isinstance(kv4, list) else kv4.get("kv_pareto", kv4.get("results", []))
        if isinstance(rows, list) and rows:
            lines.append("## 5. Early 4K KV-Cache Pareto Archive (`runs/stage2_15m_s42/qnm_rope/kv_pareto_4k.json`)")
            lines.append("")
            lines.append("| Method | Retention | Full BPB | Tail BPB |")
            lines.append("| :--- | ---: | ---: | ---: |")
            for row in rows:
                ret = row.get("retention", row.get("avg_retention"))
                ret_s = f"{100.0*float(ret):.1f}%" if ret is not None else "-"
                lines.append(
                    f"| `{row.get('label', '-')}` | {ret_s} | "
                    f"{_fmt(row.get('full_bpb'), 4)} | {_fmt(row.get('tail_bpb'), 4)} |"
                )
            lines.append("")

    (out_dir / "04_uptraining_and_rkhs_diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_sec = sum(x is not None for x in (up, dd, kv4))
    return f"Complete ({n_sec}/3 sources)"


def _export_stage3_ablations(runs_root: Path, out_dir: Path, ts: str) -> str:
    ab_root = runs_root / "stage3_ablations_s42"
    base_summary = _load_json(runs_root / "stage2_15m_s42" / "qnm_rope" / "summary.json")
    base_deep = _load_json(runs_root / "stage2_15m_s42" / "deep_15m_eval_suite.json")
    ab_deep = _load_json(ab_root / "ablation_deep_eval.json")

    lines = [
        "# Experiment Log 05: Stage 3 Core QNM-RoPE Ablation Matrix (`15M, seed=42`)",
        "",
        f"- **Updated**: `{ts}`",
        "- **Training Protocol**: Identical to Stage 2 (`4000 steps x 32,768 = 131M tok`, `bs=8, ga=4, duty=0.90`).",
        "- **References**: `qnm_rope_default` (QNM-D), `gamma_static_learnable` (QNM-S). The remaining five rows are retrained controls, including `zero_damping_32_32`.",
        "",
    ]

    entries: Dict[str, Dict[str, Any]] = {}
    if base_summary:
        entries["qnm_rope_default"] = {"summary": base_summary, "log": _load_jsonl(runs_root / "stage2_15m_s42" / "qnm_rope" / "train_log.jsonl")}
    if ab_root.exists():
        for name in ABLATION_ORDER[1:]:
            sd = _load_json(ab_root / name / "summary.json")
            if sd:
                entries[name] = {"summary": sd, "log": _load_jsonl(ab_root / name / "train_log.jsonl")}

    done_ab = len([k for k in ABLATION_ORDER[1:] if k in entries])
    lines.append(f"## 1. 1K -> 32K Extrapolation Summary ({done_ab}/{len(ABLATION_ORDER)-1} Stage 3 Runs Completed)")
    lines.append("")
    lens = ["1024", "2048", "4096", "8192", "16384", "32768"]
    lines.append("| Variant | 1K Val BPB (64 seq) | 1K Tail | 2K Tail | 4K Tail | 8K Tail | 16K Tail | 32K Tail | 32K Full PPL |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in ABLATION_ORDER:
        if name not in entries:
            lines.append(f"| `{name}` | *(pending)* | - | - | - | - | - | - | - |")
            continue
        sd = entries[name]["summary"]
        ext = sd.get("extrapolation", {})
        tails = [_fmt(ext.get(L, {}).get("tail_bpb"), 4) for L in lens]
        ppl32 = _fmt(ext.get("32768", {}).get("full_ppl"), 2)
        lines.append(f"| `{name}` | {_fmt(sd.get('final_val_bpb'), 4)} | " + " | ".join(tails) + f" | {ppl32} |")
    lines.append("")

    lines.append("### Full-sequence BPB and cumulative training throughput at the final logged step")
    lines.append("")
    lines.append("| Variant | Params | 1K | 2K | 4K | 8K | 16K | 32K | tok/s |")
    lines.append("| :--- |" + " ---: |" * 8)
    for name, entry in entries.items():
        sd = entry["summary"]
        ext = sd.get("extrapolation", {})
        full = [_fmt(ext.get(L, {}).get("full_bpb"), 4) for L in lens]
        log = entry["log"]
        speed = _fmt(log[-1].get("tok_per_sec"), 0) if log else "-"
        lines.append(f"| `{name}` | {sd.get('params', '-')} | " + " | ".join(full) + f" | {speed} |")
    lines.append("")

    # Deep copy + attention entropy comparison if available
    rsc_map: Dict[str, Any] = {}
    ent_map: Dict[str, Any] = {}
    if base_deep:
        if "qnm_rope" in base_deep.get("repeated_span_copy", {}):
            rsc_map["qnm_rope_default"] = base_deep["repeated_span_copy"]["qnm_rope"]
        if "qnm_rope" in base_deep.get("attention_entropy_4k", {}):
            ent_map["qnm_rope_default"] = base_deep["attention_entropy_4k"]["qnm_rope"]
    if ab_deep:
        for k, v in ab_deep.get("repeated_span_copy", {}).items():
            rsc_map[k] = v
        for k, v in ab_deep.get("attention_entropy_4k", {}).items():
            ent_map[k] = v

    if rsc_map:
        dists = ["256", "512", "1024", "2048", "4096", "6144"]
        lines.append("## 2. Ablation Real-Text Repeated-Span Copy & Attention Entropy")
        lines.append("")
        lines.append("Each cell gives repeated BPB (first minus repeated BPB / token accuracy).")
        lines.append("")
        lines.append("| Variant | " + " | ".join(f"D={d}" for d in dists) + " | Entropy (4K) | Far mass >1K |")
        lines.append("| :--- |" + " ---: |" * (len(dists) + 2))
        for name in ABLATION_ORDER:
            if name not in rsc_map:
                continue
            e = ent_map.get(name, {})
            e_s = _fmt(e.get("mean_entropy_nats"), 4)
            f_s = f"{100.0*float(e['far_field_mass_gt_1k']):.2f}%" if "far_field_mass_gt_1k" in e else "-"
            cells = []
            for d in dists:
                row = rsc_map[name].get(d)
                cells.append(
                    f"{row['copy_bpb']:.3f} ({row['copy_gain']:+.3f} / {100*row['copy_acc']:.1f}%)" if row else "-"
                )
            lines.append(f"| `{name}` | " + " | ".join(cells) + f" | {e_s} | {f_s} |")
        lines.append("")

    (out_dir / "05_stage3_ablations_15m.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"{done_ab}/{len(ABLATION_ORDER)-1} stage 3 runs complete"


def _export_static_vs_dynamic(runs_root: Path, out_dir: Path, ts: str) -> str:
    p = runs_root / "stage3_ablations_s42" / "static_vs_dynamic_probes.json"
    data = _load_json(p)
    lines = [
        "# Experiment Log 06: QNM-RoPE-Static vs QNM-RoPE-Dynamic Trade-off & Weakness Probes",
        "",
        f"- **Updated**: `{ts}`",
        "- **Source JSON**: `runs/stage3_ablations_s42/static_vs_dynamic_probes.json`",
        "- **Script**: `experiments/eval_static_vs_dynamic.py`",
        "",
    ]
    if data is None:
        lines.append("> Pending: `static_vs_dynamic_probes.json` not found.")
        (out_dir / "06_static_vs_dynamic_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return "Pending"

    ov = data.get("conflicting_span_overwrite", {})
    if ov:
        gaps = ["64", "128", "256", "512"]
        lines.append("## 1. Natural-Text Conflicting-Span Overwrite (`[Cue+Old] + <bos> + [Cue+New] + Gap2 + [Cue]`)")
        lines.append("")
        lines.append("Metric: `Fresh Copy BPB (Recency Margin = Stale-Fresh BPB | Fresh Win Rate)`.")
        lines.append("")
        lines.append("| Model | " + " | ".join(f"G2={g}" for g in gaps) + " |")
        lines.append("| :--- | " + " | ".join("---:" for _ in gaps) + " |")
        for m, mdata in ov.items():
            cells = [
                f"{mdata[g]['fresh_copy_bpb']:.3f} ({mdata[g]['recency_margin_bpb']:+.3f} / {100*mdata[g]['fresh_win_rate']:.0f}%)"
                for g in gaps
                if g in mdata
            ]
            lines.append(f"| `{m}` | " + " | ".join(cells) + " |")
        lines.append("")

    sc = data.get("short_range_copy", {})
    if sc:
        ds = ["64", "128", "256", "512"]
        lines.append("## 2. Short-to-Mid-Range Real-Text Copy (`D=64..512`)")
        lines.append("")
        lines.append("| Model | " + " | ".join(f"D={d}" for d in ds) + " |")
        lines.append("| :--- | " + " | ".join("---:" for _ in ds) + " |")
        for m, mdata in sc.items():
            cells = [
                f"{mdata[d]['copy_bpb']:.3f} ({mdata[d]['copy_gain']:+.3f} / {100*mdata[d]['copy_acc']:.1f}%)"
                for d in ds
                if d in mdata
            ]
            lines.append(f"| `{m}` | " + " | ".join(cells) + " |")
        lines.append("")

    st = data.get("stratified_1k_val_bpb", {})
    if st:
        lines.append("## 3. Stratified 1K ClimbMix Val BPB by Token Regime")
        lines.append("")
        lines.append("| Model | All | Post-`<|bos|>` (<=32 tok) | Post-Newline (<=4 tok) | Body |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for m, mdata in st.items():
            lines.append(
                f"| `{m}` | {mdata['all']:.4f} | {mdata['post_bos_32']:.4f} | "
                f"{mdata['post_newline_4']:.4f} | {mdata['body']:.4f} |"
            )
        lines.append("")

    pk = data.get("packed_doc_interference", {})
    if pk:
        lines.append("## 4. Packed-Document `<|bos|>` Boundary Interference (`512 unrelated + 256 target`)")
        lines.append("")
        lines.append("| Model | First-32 Iso | First-32 Packed (`Δ`) | Full-255 Packed (`Δ`) | Cross-`<|bos|>` Leak (First-32) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for m, mdata in pk.items():
            f32 = mdata["first_32"]
            f255 = mdata["first_255"]
            lines.append(
                f"| `{m}` | {f32['isolated_bpb']:.4f} | {f32['packed_bpb']:.4f} ({f32['contam_delta_bpb']:+.4f}) | "
                f"{f255['packed_bpb']:.4f} ({f255['contam_delta_bpb']:+.4f}) | {100*mdata['attn_leak_early32_docB']:.2f}% |"
            )
        lines.append("")

    syn = data.get("synthetic_stress_tests", {})
    if syn:
        lines.append("## 5. Controlled Synthetic Stress Tests (`2-layer d=128, 800 steps`)")
        lines.append("")
        for tname, tdata in syn.items():
            lines.append(f"### `{tname}`")
            lines.append("")
            first_m = next(iter(tdata.values()))
            cols = list(first_m["eval"].keys())
            lines.append("| Model | Train Loss | " + " | ".join(cols) + " |")
            lines.append("| :--- | ---: | " + " | ".join("---:" for _ in cols) + " |")
            for m, mdata in tdata.items():
                vals = [f"{mdata['eval'][c]:.3f}" for c in cols]
                lines.append(f"| `{m}` | {mdata['train_loss']:.4f} | " + " | ".join(vals) + " |")
            lines.append("")

    profiles = data.get("gamma_profiles", {})
    if profiles:
        keys = ["static_gamma_lh", "dynamic_mean_gamma_lh", "dynamic_bos_gamma_lh",
                "dynamic_nl_gamma_lh", "dynamic_body_gamma_lh"]
        lines.extend([
            "## 6. Damping profiles on one 4K sequence (`gamma_profiles`)", "",
            "BOS = 0, newline = 205, body = all other IDs. Only the stratified BPB probe also counts 10405 as newline.",
            "Means weight layer-head pairs equally.", "",
            "| Layer/head | QNM-S | QNM-D | D BOS | D newline | D body |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        rows = []
        for li, layer in enumerate(profiles["static_gamma_lh"]):
            for hi in range(len(layer)):
                row = [profiles[k][li][hi] for k in keys]
                rows.append(row)
                lines.append(f"| L{li}/H{hi} | " + " | ".join(f"{v:.5f}" for v in row) + " |")
        if rows:
            lines.append("| Mean | " + " | ".join(f"{sum(c)/len(rows):.5f}" for c in zip(*rows)) + " |")
            lines.append("")
            lines.append(f"BOS above body: {sum(r[2] > r[4] for r in rows)}/{len(rows)}. "
                         f"Newline above body: {sum(r[3] > r[4] for r in rows)}/{len(rows)}.")
        lines.append("")

    (out_dir / "06_static_vs_dynamic_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"Complete ({len(data)} probes)"


def _export_followup_causal_and_static_cache(runs_root: Path, out_dir: Path, ts: str) -> str:
    p_cf = runs_root / "stage3_ablations_s42" / "causal_and_counterfactual_eval.json"
    p_sc = runs_root / "stage3_ablations_s42" / "static_cache_8k_validation.json"
    d_cf = _load_json(p_cf)
    d_sc = _load_json(p_sc)
    lines = [
        "# Experiment Log 07: Unconfounded Counterfactual Copy, Causal Gamma Interventions & Static 8K Cache",
        "",
        f"- **Updated**: `{ts}`",
        "- **Sources**: `runs/stage3_ablations_s42/causal_and_counterfactual_eval.json`, `runs/stage3_ablations_s42/static_cache_8k_validation.json`",
        "",
    ]
    if d_cf is None and d_sc is None:
        lines.append("> Pending.")
        (out_dir / "07_causal_counterfactual_and_static_cache.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return "Pending"

    if d_cf:
        cf = d_cf.get("equal_pos_counterfactual_copy", {})
        if cf:
            dists = ["64", "128", "256", "512", "1024", "2048", "4096", "6144"]
            lines.append("## 1. Equal-Position Paired Counterfactual Copy (`control_bpb - repeat_bpb`, 24 pairs per gap, seed 2028, target and distractor fixed)")
            lines.append("")
            lines.append("| Model | " + " | ".join(f"D={d}" for d in dists) + " |")
            lines.append("| :--- | " + " | ".join("---:" for _ in dists) + " |")
            order = ["qnm_rope", "gamma_static_learnable", "zero_damping_32_32", "fox", "alibi", "hybrid_rnope", "yarn_zs", "xpos", "hope", "fire", "rope", "nope"]
            ordered = [k for k in order if k in cf] + [k for k in cf if k not in order]
            for m in ordered:
                cells = [f"{cf[m][d]['cf_copy_gain']:+.3f}" if d in cf[m] else "-" for d in dists]
                lines.append(f"| `{m}` | " + " | ".join(cells) + " |")
            lines.append("")

        cb = d_cf.get("counterbalanced_overwrite", {})
        if cb:
            gaps = ["64", "128", "256", "512"]
            lines.append("## 2. Counterbalanced Conflicting-Span Overwrite (`A->B` & `B->A` averaged, 32 pairs in both orders, seed 2029, both candidates sampled independently of the cue)")
            lines.append("")
            lines.append("| Model | " + " | ".join(f"G2={g} (Win% / Margin)" for g in gaps) + " |")
            lines.append("| :--- | " + " | ".join("---:" for _ in gaps) + " |")
            for m, md in cb.items():
                cells = [f"{100*md[g]['fresh_win_rate']:.1f}% ({md[g]['recency_margin_bpb']:+.3f})" for g in gaps if g in md]
                lines.append(f"| `{m}` | " + " | ".join(cells) + " |")
            lines.append("")

        mr = d_cf.get("mean_replacement", {})
        if mr:
            lines.append("## 3. Dynamic Damping Mean-Replacement Intervention (Same Weights, Zero Retraining)")
            lines.append("")
            lines.append("| Mode | 1K All | Post-NL | CF D=512 | CF D=2048 | CB-OW G2=512 (Win% / Margin) | 32K PPL |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for m, md in mr.items():
                st = md["stratified_1k"]
                cf_m = md["cf_copy"]
                ow = md["cb_overwrite"]["512"]
                ppl32 = md["extrap"]["32768"]["full_ppl"]
                lines.append(
                    f"| `{m}` | {st['all']:.4f} | {st['post_newline_4']:.4f} | "
                    f"{cf_m['512']['cf_copy_gain']:+.3f} | {cf_m['2048']['cf_copy_gain']:+.3f} | "
                    f"{100*ow['fresh_win_rate']:.1f}% ({ow['recency_margin_bpb']:+.3f}) | {ppl32:.2f} |"
                )
            lines.append("")

        pi = d_cf.get("position_intervention", {})
        if pi:
            ctr = pi.get("constant_total_redistribution", {})
            if ctr:
                lines.append("## 4A. Constant-Total-Damping Redistribution (per-head sum fixed within each intervention; positive shifts move damping from the final gap to the interval from the end of the old continuation through the new one)")
                lines.append("")
                lines.append("| Shift `delta` | G2=256 Win% | G2=256 Margin | G2=512 Win% | G2=512 Margin |")
                lines.append("| :--- | ---: | ---: | ---: | ---: |")
                for dk, dv in ctr.items():
                    lines.append(
                        f"| `{dk}` | {100*dv['256']['fresh_win_rate']:.1f}% | {dv['256']['recency_margin_bpb']:+.4f} | "
                        f"{100*dv['512']['fresh_win_rate']:.1f}% | {dv['512']['recency_margin_bpb']:+.4f} |"
                    )
                lines.append("")
            bs = pi.get("boundary_spike", {})
            if bs:
                lines.append("## 4B. Targeted Single-Token Damping Spike (Between Old/New vs After New)")
                lines.append("")
                lines.append("| Location | Added `gamma` | G2=256 Win% | G2=256 Margin | G2=512 Win% | G2=512 Margin |")
                lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
                for loc, ld in bs.items():
                    for ak, av in ld.items():
                        lines.append(
                            f"| `{loc}` | `{ak}` | {100*av['256']['fresh_win_rate']:.1f}% | {av['256']['recency_margin_bpb']:+.4f} | "
                            f"{100*av['512']['fresh_win_rate']:.1f}% | {av['512']['recency_margin_bpb']:+.4f} |"
                        )
                lines.append("")

    if d_sc:
        p8 = d_sc.get("kv_pareto_8k", [])
        if p8:
            lines.append(f"## 5A. QNM-RoPE-Static 8K Dual-Zone RKHS Cache (`n_seqs={p8[0].get('n_seqs', 8)}`)")
            lines.append("")
            lines.append("| Config | Retention (mean ± std) | Avg Slots | Full BPB | Tail BPB | `ΔTail BPB` (mean ± std) |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            for r in p8:
                lines.append(
                    f"| `{r['label']}` | {100*r['retention']:.1f}±{100*r['retention_std']:.1f}% | {r['avg_slots']:.1f} | "
                    f"{r['full_bpb']:.4f} | {r['tail_bpb']:.4f} | {r['delta_tail_bpb_mean']:+.5f}±{r['delta_tail_bpb_std']:.5f} |"
                )
            lines.append("")
        kc = d_sc.get("kv_copy_d2048", [])
        if kc:
            lines.append("## 5B. QNM-RoPE-Static KV Compression under Long-Range Copy (`D=2048`)")
            lines.append("")
            lines.append("| Config | Retention | Copy BPB (↓) | Copy Gain (↑) | Copy Acc (↑) |")
            lines.append("| :--- | ---: | ---: | ---: | ---: |")
            for r in kc:
                lines.append(
                    f"| `{r['label']}` | {100*r['retention']:.1f}% | {r['copy_bpb']:.4f} | {r['copy_gain']:+.4f} | {100*r['copy_acc']:.2f}% |"
                )
            lines.append("")
        au = d_sc.get("fp64_energy_audit")
        if au:
            lines.append("## 5C. QNM-RoPE-Static FP64 Energy Audit (`L=4096`)")
            lines.append("")
            for k, v in au.items():
                lines.append(f"- `{k}`: `{v}`")
            lines.append("")

    (out_dir / "07_causal_counterfactual_and_static_cache.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    done_parts = int(d_cf is not None) + int(d_sc is not None)
    return f"Complete ({done_parts}/2 suites)"


def _export_cache_isobudget(runs_root: Path, out_dir: Path, ts: str) -> str:
    p = runs_root / "stage3_ablations_s42" / "cache_isobudget_and_wallclock.json"
    data = _load_json(p)
    lines = [
        "# Experiment Log 09: Fair Iso-Budget KV Cache, 4K->32K Retention Scaling & Stage-2 Wall-Clock Breakdown",
        "",
        f"- **Updated**: `{ts}`",
        "- **Source JSON**: `runs/stage3_ablations_s42/cache_isobudget_and_wallclock.json`",
        "- **Script**: `experiments/eval_cache_fair_and_timing.py`",
        "",
    ]
    if data is None:
        lines.append("> Pending.")
        (out_dir / "09_cache_isobudget_and_wallclock.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return "Pending"

    for key, title in (
        ("qnm_d_copy_d2048_isobudget", "1. QNM-D (v2) Iso-Budget D=2048 Long-Range Copy (`n=16`)"),
        ("qnm_s_copy_d2048_isobudget", "2. QNM-S Iso-Budget D=2048 Long-Range Copy (`n=16`)"),
    ):
        rows = data.get(key, [])
        if rows:
            lines.append(f"## {title}")
            lines.append("")
            lines.append("| Config | Retention | First BPB | Copy BPB (↓) | Copy Gain (↑) | Copy Acc (↑) |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            for r in rows:
                lines.append(
                    f"| `{r['label']}` | {100*r['retention']:.1f}% | {r['first_bpb']:.4f} | "
                    f"{r['copy_bpb']:.4f} | {r['copy_gain']:+.4f} | {100*r['copy_acc']:.2f}% |"
                )
            lines.append("")

    rows8 = data.get("qnm_d_8k_isobudget", [])
    if rows8:
        lines.append(f"## 3. QNM-D (v2) Iso-Budget 8K Language Modeling (`n_seqs={rows8[0].get('n_seqs', 8)}`)")
        lines.append("")
        lines.append("| Config | Retention (mean ± std) | Avg Slots | Full BPB | Tail BPB | `ΔTail BPB` (mean ± std) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for r in rows8:
            lines.append(
                f"| `{r['label']}` | {100*r['retention']:.1f}±{100*r['retention_std']:.1f}% | {r['avg_slots']:.1f} | "
                f"{r['full_bpb']:.4f} | {r['tail_bpb']:.4f} | {r['delta_tail_bpb_mean']:+.5f}±{r['delta_tail_bpb_std']:.5f} |"
            )
        lines.append("")

    for key, title in (
        ("qnm_d_scaling_and_wallclock", "4A. QNM-D (v2) Retention Scaling (4K->32K) & Stage-2 Wall-Clock Breakdown"),
        ("qnm_s_scaling_and_wallclock", "4B. QNM-S Retention Scaling (4K->32K) & Stage-2 Wall-Clock Breakdown"),
    ):
        rows = data.get(key, [])
        if rows:
            lines.append(f"## {title}")
            lines.append("")
            lines.append("| Length | Retention | Loc Slots | Sem Slots | Attn (ms) | Mig (ms) | Top-m (ms) | PGD-25 (ms) | Merge (ms) | Stage-2 Share | ms/batch |")
            lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for r in rows:
                lines.append(
                    f"| {r['seq_len']} | {100*r['retention_ratio']:.1f}% | {r['avg_loc_slots']:.1f} | {r['avg_sem_slots']:.1f} | "
                    f"{r['attn_ms']:.0f} | {r['migration_ms']:.0f} | {r['topk_search_ms']:.0f} | {r['nnls_pgd25_ms']:.0f} | "
                    f"{r['merge_ms']:.0f} | {r['stage2_share_pct']:.1f}% | {r['stage2_ms_per_batch']:.2f} |"
                )
            lines.append("")

    au = data.get("qnm_d_fp64_audit")
    if au:
        lines.append("## 5. QNM-D (v2) FP64 Energy Monotonicity Audit (`L=4096`)")
        lines.append("")
        for k, v in au.items():
            lines.append(f"- `{k}`: `{v}`")
        lines.append("")

    qs_gaps = _load_json(runs_root / "stage3_ablations_s42" / "qnm_s_final_gaps.json")
    if qs_gaps:
        rows_qs8 = qs_gaps.get("qnm_s_8k_isobudget", [])
        if rows_qs8:
            lines.append(f"## 6. Canonical QNM-RoPE (QNM-S) Iso-Budget 8K Language Modeling (`n_seqs={rows_qs8[0].get('n_seqs', 8)}`)")
            lines.append("")
            lines.append("| Config | Retention (mean ± std) | Avg Slots | Full BPB | Tail BPB | `ΔTail BPB` (mean ± std) |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            for r in rows_qs8:
                lines.append(
                    f"| `{r['label']}` | {100*r['retention']:.1f}±{100*r['retention_std']:.1f}% | {r['avg_slots']:.1f} | "
                    f"{r['full_bpb']:.4f} | {r['tail_bpb']:.4f} | {r['delta_tail_bpb_mean']:+.5f}±{r['delta_tail_bpb_std']:.5f} |"
                )
            lines.append("")
        lwi_qs = qs_gaps.get("layerwise_intervention_qnm_s", {})
        if lwi_qs:
            lines.append("## 7. Canonical QNM-RoPE (QNM-S) Layer-Wise Causal Subspace Intervention (`L0..L7`)")
            lines.append("")
            lines.append(
                f"- Baseline: `1K LM NLL = {lwi_qs.get('baseline_1k_lm_loss', 0.0):.4f} nats` | "
                f"`D=2048 Copy BPB = {lwi_qs.get('baseline_d2048_copy_bpb', 0.0):.4f}`"
            )
            lines.append("")
            lines.append("| Layer | 1K LM ΔNLL (zero rotary) | 1K LM ΔNLL (zero content) | D=2048 Copy ΔBPB (zero rotary) | D=2048 Copy ΔBPB (zero content) |")
            lines.append("| :--- | ---: | ---: | ---: | ---: |")
            for row in lwi_qs.get("layers", []):
                lines.append(
                    f"| `L{int(row['layer'])}` | {row['delta_lm_zero_loc']:+.4f} | {row['delta_lm_zero_sem']:+.4f} | "
                    f"{row['delta_copy_zero_loc']:+.4f} | {row['delta_copy_zero_sem']:+.4f} |"
                )
            lines.append("")

    (out_dir / "09_cache_isobudget_and_wallclock.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "Complete (iso-budget + timing)"


def main() -> None:
    p = argparse.ArgumentParser(description="Export all raw QNM-RoPE experiment artifacts to Markdown logs.")
    p.add_argument("--runs-root", type=str, default="runs")
    p.add_argument("--out-dir", type=str, default="docs/experiment_logs")
    args = p.parse_args()

    runs_root = Path(args.runs_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    s1 = _export_stage1(runs_root, out_dir, ts)
    s2 = _export_stage2(runs_root, out_dir, ts)
    s3 = _export_deep_eval(runs_root, out_dir, ts)
    s4 = _export_uptrain_and_rkhs(runs_root, out_dir, ts)
    s5 = _export_stage3_ablations(runs_root, out_dir, ts)
    s6 = _export_static_vs_dynamic(runs_root, out_dir, ts)
    s7 = _export_followup_causal_and_static_cache(runs_root, out_dir, ts)
    s9 = _export_cache_isobudget(runs_root, out_dir, ts)

    index_lines = [
        "# QNM-RoPE Experiment Archive",
        "",
        "For the static model and equal-position cache comparisons, see the [results guide](../results/README.md). In stage 2, `qnm_rope` denotes QNM-D. The static checkpoint is `gamma_static_learnable`.",
        "",
        f"- **Last Synced**: `{ts}`",
        "- **Auto-Generator**: `python -m experiments.export_experiment_logs`",
        "- **Hardware & Duty Policy**: RTX 5070 Ti Laptop GPU (12 GB VRAM), `--batch-size 8 --grad-accum 4 --no-cuda-graph --gpu-duty 0.90`.",
        "",
        "| Log File | Experiment Scope | Current Status |",
        "| :--- | :--- | :--- |",
        f"| [01_stage1_synthetic_10pe.md](01_stage1_synthetic_10pe.md) | Stage 1 Synthetic 11-PE (MQAR / Passkey / Selective Copy + QNM-S + Intervention) | {s1} |",
        f"| [02_stage2_15m_pretrain_10pe.md](02_stage2_15m_pretrain_10pe.md) | Stage 2 15M ClimbMix Pretraining (`1K -> 32K`, 10-PE family) | {s2} |",
        f"| [03_deep_15m_eval_copy_entropy_kv_intervention.md](03_deep_15m_eval_copy_entropy_kv_intervention.md) | Zero-Retraining 5-Part Deep Eval (Repeated-Span Copy, Entropy, KV-Copy, L0-L7) | {s3} |",
        f"| [04_uptraining_and_rkhs_diagnostics.md](04_uptraining_and_rkhs_diagnostics.md) | Uptraining (`RoPE->QNM` vs `DroPE`), 4K/8K KV Pareto, FP64 Audit, Token `gamma_t` | {s4} |",
        f"| [05_stage3_ablations_15m.md](05_stage3_ablations_15m.md) | Stage 3 Core QNM-RoPE Ablations (incl. `zero_floor`, `zero_damping`, `hope_grid`) | {s5} |",
        f"| [06_static_vs_dynamic_analysis.md](06_static_vs_dynamic_analysis.md) | QNM-RoPE-Static vs Dynamic Trade-off & Weakness Probes (Overwrite / Boundary / Short-Copy) | {s6} |",
        f"| [07_causal_counterfactual_and_static_cache.md](07_causal_counterfactual_and_static_cache.md) | Unconfounded Counterfactual Copy, Mean-Replacement, S2 Position Interventions & Static 8K Cache | {s7} |",
        f"| [09_cache_isobudget_and_wallclock.md](09_cache_isobudget_and_wallclock.md) | Fair Iso-Budget (65%-80%) Cache, Cosine-Merge, 4K->32K Scaling, Wall-Clock & QNM-S L0-L7 | {s9} |",
        "",
    ]
    # Keep the independently supplied CPU summaries intact on subsequent exports.
    cpu_checks = out_dir / "08_cpu_fp32_checks.md"
    if cpu_checks.is_file():
        index_lines.insert(-2, f"| [{cpu_checks.name}]({cpu_checks.name}) | NoPE equivalence, original-pair reversal and 4K migration | Author-supplied CPU FP32 summaries |")
    (out_dir / "README.md").write_text("\n".join(index_lines), encoding="utf-8")
    print(f"[export_experiment_logs] Synced {out_dir}: S1={s1} | S2={s2} | S3={s3} | S4={s4} | S5={s5} | S6={s6} | S7={s7} | S9={s9}", flush=True)


if __name__ == "__main__":
    main()
