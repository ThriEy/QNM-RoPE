# Experiment Log 08 — CPU FP32 checks

Author-supplied diagnostic summaries for the manuscript revision. These checks are independent of the JSON export. The archive does not contain the underlying per-example CPU outputs.

## 1. NoPE and content only

The two models apply Q/K RMSNorm over 64 coordinates and scale scores by 1/8. Mapping content-only weights to NoPE, dropping unused rate state and renaming normalization tensors gives a strict load. For both initial and trained weights the maximum absolute logit difference is 0.0 on two deterministic length-128 inputs in CPU FP32.

Independent initialization with seed 42 produces 33 identical shared tensors out of 91. The unused linear projection consumes random draws before backbone initialization. The NumPy training stream is separate. Shard revisions were not independently verified.

| Model | First-step loss | 32K prefix 1K BPB | 32K tail BPB |
|---|---:|---:|---:|
| NoPE | 10.42406 | 1.2797 | 4.4831 |
| Content only | 10.43951 | 1.2779 | 2.2541 |

## 2. Reversing the original conflict pairs

Reuse the 32 pairs and distractors of log 06 (seed 2027). A is the original continuation and B is sampled. Each pair uses a 16-token cue, 48-token continuations, 128 intervening tokens ending at BOS, then a final gap of 512 before the test cue. Lower summed NLL over positive-byte tokens wins. The order effect in nats per continuation is half the sum of NLL(A|AB) − NLL(B|AB) and NLL(B|BA) − NLL(A|BA).

| Model | AB picks B | BA picks A | Both recent | Mean recent wins | Mean order effect | Positive effects |
|---|---:|---:|---:|---:|---:|---:|
| QNM-S | 19/32 | 31/32 | 18/32 | 78.13% | 27.43 | 32/32 |
| QNM-D | 29/32 | 32/32 | 29/32 | 95.31% | 50.45 | 32/32 |

The D minus S gap averages 17.19 percentage points. The exploratory 95% paired bootstrap interval is [9.38, 25.00] from 10,000 draws over 32 pairs, conditional on the two checkpoints. Log 07 uses different pairs and samples both continuations independently of the cue (seed 2029).

## 3. Migration versus absorption

First 4K validation chunk, 4,095 input positions, chunk size 64, C = (0.05, 0.35, 2). Migration alone uses an absorption trigger of 4,097 and verifies nonzero migrations with zero absorptions. Payload counts 129 FP32 scalars per near record and 97 per far record, including the cumulative rate or mass. It excludes unused preallocated capacity. Changes use unrounded losses.

| Model | Operation | Occupied slots | Logical payload | Tail BPB | ΔTail |
|---|---|---:|---:|---:|---:|
| QNM-S | Full | 100% | 100% | 1.226090 | 0 |
| QNM-S | Migration | 100% | 77.29% | 1.226092 | +0.000003 |
| QNM-S | Migration + C | 71.98% | 56.23% | 1.226275 | +0.000185 |
| QNM-D | Full | 100% | 100% | 1.226391 | 0 |
| QNM-D | Migration | 100% | 77.24% | 1.226382 | −0.000009 |
| QNM-D | Migration + C | 72.70% | 56.71% | 1.226430 | +0.000039 |
