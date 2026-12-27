# Experiment Log 04: Uptraining Recalibration, RKHS KV Pareto, FP64 Energy Audit & Token-Level `gamma_t`

- **Updated**: `2026-12-26 23:59:53`
- **Sources**: `runs/roi1_uptrain_15m/uptrain_summary.json`, `runs/stage2_15m_s42/qnm_rope/deep_diagnostics.json`, `runs/stage2_15m_s42/qnm_rope/kv_pareto_4k.json`

## 1. 10%-Budget Uptraining Recalibration (`RoPE -> QNM-RoPE` vs `DroPE: RoPE -> NoPE`, 400 steps)

| Target PE | 1K Tail | 2K Tail | 4K Tail | 8K Tail | 16K Tail | 32K Tail | 32K Full BPB | 32K Full PPL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qnm_rope` | 1.2467 | 1.2655 | 1.3810 | 1.4715 | 1.7021 | 1.8440 | 1.6839 | 204.78 |
| `nope` | 1.4538 | 1.7031 | 2.3775 | 2.8218 | 3.2314 | 3.3090 | 2.9929 | 12913.62 |

