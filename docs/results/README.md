# QNM-RoPE results

[Project home](../../README.md) · [Reproduction guide](../reproduction.md) · [Historical logs](../experiment_logs/README.md)

## Language modeling and retrieval

Each trained model uses eight layers, four heads per layer and a 32,768-token vocabulary. Training used ClimbMix for 4,000 steps of 32,768 tokens, seed 42. YaRN uses the RoPE checkpoint at evaluation time.

| Model | 1K val BPB ↓ | 32K PPL ↓ | Gain at 2,048 ↑ | At 4,096 ↑ | At 6,144 ↑ | Recent at 512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **QNM-RoPE** | 1.2013 | 73.82 | **0.222** | **0.117** | **0.067** | 85.9% |
| RoPE | 1.2031 | 175.91 | 0.011 | 0.011 | 0.003 | 73.4% |
| NoPE | 1.2598 | 243,213 | 0.086 | 0.095 | 0.030 | 48.4% |
| ALiBi | 1.2035 | 45.93 | 0.004 | 0.000 | 0.000 | 92.2% |
| YaRN | — | 58.28 | 0.008 | 0.001 | 0.002 | 73.4% |
| FoX | 1.1937 | 43.84 | 0.000 | 0.000 | 0.000 | 59.4% |
| Hybrid-RNoPE | 1.2029 | 48.08 | 0.040 | 0.025 | 0.019 | 59.4% |
| HoPE | 1.2041 | 181.98 | 0.076 | 0.031 | 0.007 | 93.8% |
| XPos | 1.2010 | 67.63 | 0.004 | 0.002 | 0.001 | 73.4% |
| FIRE | 1.2071 | 101.28 | 0.022 | 0.005 | 0.002 | 100.0% |

**Matched gain.** Compare a sequence `S X S` against `U X S`, where U is an unrelated span of the same length as S. Score the final 112 tokens of the last 128-token S after a 16-token cue. Gain is control BPB minus repeat BPB, pooling bits and bytes over 24 pairs per gap. Positive gains indicate that seeing S earlier helped. Values are rounded to three decimals here.

**Recent win rate.** A cue appears with two competing continuations. After a delay of 512 tokens, count how often the newer continuation has lower teacher-forced loss. Each of 32 pairs appears in both orders. Recent preference and distant retrieval can diverge.

| Variant | 32K PPL ↓ | Gain at 2,048 ↑ | Recent at 512 |
| --- | ---: | ---: | ---: |
| QNM-RoPE, static 32:32 | 73.82 | 0.222 | 85.9% |
| Zero damping, same grid | 188.44 | 0.130 | 56.2% |
| Zero damping, HoPE grid | 193.56 | 0.115 | 92.2% |
| Rotary only | 67.21 | 0.001 | 73.4% |
| Content only | 871.11 | −0.011 | 92.2% |
| Joint QK normalization | 80.10 | 0.139 | 89.1% |
| QNM-D, input-dependent | 70.39 | 0.053 | 54.7% |

See the [baseline training logs](../experiment_logs/02_stage2_15m_pretrain_10pe.md), [ablation runs](../experiment_logs/05_stage3_ablations_15m.md), [paired retrieval and conflict trials](../experiment_logs/07_causal_counterfactual_and_static_cache.md) and [content-only conflict results](checks.json). In older logs, `gamma_static_learnable` is QNM-RoPE, and the stage 2 row `qnm_rope` is QNM-D. Content only and NoPE are separate checkpoints.

## Cache policies on the same static model

All retrieval rows use the same 24 pairs, a gap of 2,048 and chunked CPU FP32 inference. The final column reports the paired difference in gain relative to full attention. We resampled pairs 20,000 times with seed 1616 and recomputed pooled BPB on every draw. The percentile intervals describe variation across test pairs at one training seed.

| Cache policy | Final slots | Repeat BPB | Control BPB | Gain ↑ | Δ gain [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 100.00% | 1.07212 | 1.29405 | +0.22193 | — |
| Sliding window | 79.98% | 1.29336 | 1.29292 | -0.00044 | -0.22237 [-0.28640, -0.16502] |
| StreamingLLM | 79.98% | 1.29345 | 1.29285 | -0.00060 | -0.22253 [-0.28658, -0.16506] |
| H₂O | 79.98% | 1.12835 | 1.29113 | +0.16278 | -0.05915 [-0.08668, -0.03825] |
| Weighted cosine | 79.98% | 1.24579 | 1.29380 | +0.04801 | -0.17392 [-0.22339, -0.12935] |
| Migration only | 100.00% | 1.07197 | 1.29405 | +0.22208 | +0.00015 [+0.00009, +0.00023] |
| One neighbor (0.35) | 80.67% | 1.07216 | 1.29401 | +0.22185 | -0.00008 [-0.00203, +0.00245] |
| One neighbor (0.40) | 79.36% | 1.07187 | 1.29415 | +0.22227 | +0.00034 [-0.00195, +0.00318] |
| One neighbor (0.45) | 78.22% | 1.07087 | 1.29418 | +0.22330 | +0.00137 [-0.00099, +0.00430] |
| **QNM RKHS C** | 78.32% | 1.06968 | 1.29429 | +0.22461 | +0.00268 [+0.00116, +0.00494] |

Operating point C uses thresholds (0.05, 0.35, 2) for migration, kernel error and value mixing. Its 78.32% of slots occupy 62.63% of the original logical payload. **At the same kernel threshold**, using up to eight neighbors saves another 2.34 percentage points of slots compared with one neighbor. At a similar retention rate, the single-neighbor control also preserves retrieval. The exploratory comparison against threshold 0.45 gives a C-minus-single gain of +0.00131 BPB, with a 95% interval of [−0.00031, +0.00314].

[Log 09](../experiment_logs/09_cache_isobudget_and_wallclock.md) reports a separate 16-sequence test that compares first and second occurrences. Its full-cache gain of 0.1312 BPB uses different positions and a different sample.

## Ordinary text and numerical checks

Each 8K block contributes its last 1,024 targets. Tail BPB pools all bytes. The mean change and standard deviation use eight equally weighted per-sequence differences versus full attention.

| Policy | Final slots | Tail BPB ↓ | Mean change | SD |
| --- | ---: | ---: | ---: | ---: |
| Full | 100.00% | 1.1424609 | +0.0000000 | 0.0000000 |
| One neighbor (0.35) | 70.40% | 1.1427736 | +0.0003461 | 0.0006330 |
| One neighbor (0.45) | 67.28% | 1.1428523 | +0.0004211 | 0.0008147 |
| **QNM RKHS C** | 66.87% | 1.1426435 | +0.0001722 | 0.0005185 |

- **4K compression.** Migration alone retains 77.29% of logical payload. After 36,714 absorptions the CPU FP32 path retains 56.23%. Recomputing residuals after coefficient thresholding gives a maximum of 0.349993, below 0.35 on this sequence.
- **Energy audit.** An independent CPU FP64 cache replay of full CUDA activations at C accepted 36,727 absorptions across 1,102 batches. Zero exceeded the energy tolerance of 1e−11. The compression run propagates compressed outputs between layers, so counts can differ.
- **Branch interventions.** On the CUDA BF16 reference path, removing layer 3 rotary scores reduces matched gain from 0.22192 to 0.01895 BPB. Removing layer 5 content scores reduces it to 0.00505. Layer indices start at zero.

## Included measurements

Run `python -m experiments.summarize_v16_cache --replay docs/results` from the repository root. This recomputes statistics from recorded losses. The data files contain no input text, token sequences or checkpoint weights.

| File | Contents |
| --- | --- |
| [paired.csv](paired.csv) | 480 observations, ten policies × 24 pairs × two contexts. Slot and logical payload columns are fractions. A blank payload field means record width was not measured. |
| [tail_8k.csv](tail_8k.csv) | Four policies × eight validation blocks, including target bytes and retained slot fractions. |
| [interventions.csv](interventions.csv) | 17 conditions × 24 pairs. `loc` removes the rotary score and `sem` removes the content score. The replay prints intact gain minus intervened gain. |
| [checks.json](checks.json) | Protocol, input fingerprints, aggregate conflict results, compression counts and numerical audits. |
