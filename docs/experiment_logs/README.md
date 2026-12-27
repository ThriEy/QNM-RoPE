# QNM-RoPE Experiment Archive

For the static model and equal-position cache comparisons, see the [results guide](../results/README.md). In stage 2, `qnm_rope` denotes QNM-D. The static checkpoint is `gamma_static_learnable`.

- **Last Synced**: `2026-12-26 23:59:53`
- **Auto-Generator**: `python -m experiments.export_experiment_logs`
- **Hardware & Duty Policy**: RTX 5070 Ti Laptop GPU (12 GB VRAM), `--batch-size 8 --grad-accum 4 --no-cuda-graph --gpu-duty 0.90`.

| Log File | Experiment Scope | Current Status |
| :--- | :--- | :--- |
| [01_stage1_synthetic_10pe.md](01_stage1_synthetic_10pe.md) | Stage 1 Synthetic 11-PE (MQAR / Passkey / Selective Copy + QNM-S + Intervention) | Complete (3 tasks) |
| [02_stage2_15m_pretrain_10pe.md](02_stage2_15m_pretrain_10pe.md) | Stage 2 15M ClimbMix Pretraining (`1K -> 32K`, 10-PE family) | 10/10 PEs complete |
| [03_deep_15m_eval_copy_entropy_kv_intervention.md](03_deep_15m_eval_copy_entropy_kv_intervention.md) | Zero-Retraining 5-Part Deep Eval (Repeated-Span Copy, Entropy, KV-Copy, L0-L7) | Complete (10 models) |
| [04_uptraining_and_rkhs_diagnostics.md](04_uptraining_and_rkhs_diagnostics.md) | Uptraining (`RoPE->QNM` vs `DroPE`), 4K/8K KV Pareto, FP64 Audit, Token `gamma_t` | Complete (1/3 sources) |
| [05_stage3_ablations_15m.md](05_stage3_ablations_15m.md) | Stage 3 Core QNM-RoPE Ablations (incl. `zero_floor`, `zero_damping`, `hope_grid`) | 10/10 stage 3 runs complete |
| [06_static_vs_dynamic_analysis.md](06_static_vs_dynamic_analysis.md) | QNM-RoPE-Static vs Dynamic Trade-off & Weakness Probes (Overwrite / Boundary / Short-Copy) | Complete (6 probes) |
| [07_causal_counterfactual_and_static_cache.md](07_causal_counterfactual_and_static_cache.md) | Unconfounded Counterfactual Copy, Mean-Replacement, S2 Position Interventions & Static 8K Cache | Complete (2/2 suites) |
| [08_cpu_fp32_checks.md](08_cpu_fp32_checks.md) | NoPE equivalence, original-pair reversal and 4K migration | Author-supplied CPU FP32 summaries |
| [09_cache_isobudget_and_wallclock.md](09_cache_isobudget_and_wallclock.md) | Fair Iso-Budget (65%-80%) Cache, Cosine-Merge, 4K->32K Scaling, Wall-Clock & QNM-S L0-L7 | Complete (iso-budget + timing) |
