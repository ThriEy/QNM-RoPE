# Fused RKHS absorption

The opt-in CUDA implementation targets FP32 inference with eight neighbors, 32 content coordinates and 64 value coordinates. Both switches default to false. Other shapes and CPU inference retain the Torch fit. For the static checkpoint and operating point C use

```python
model.cfg.fused_rkhs = True
model.cfg.compact_cache = True
tokens, stats = model.generate(ids, max_new_tokens=8, temperature=0, eps_loc=.05, eps_k=.35, eps_v=2.)
print(stats["cache_storage_bytes"])
```

The fit projects onto nonnegative coefficients of sum at most one. Let x be the positive part of the tentative iterate and F(t) the sum of positive parts of x minus t. If F(0) exceeds one, F decreases to one at the projection threshold. A positive x[i] survives exactly when F(x[i]) is below one. Evaluating these 64 differences in parallel trades quadratic work in the fixed neighbor count for a sort-free projection. The 25 updates, nearest-neighbor selection, coefficient cutoff and Ward gate are retained. Floating-point reductions, including simultaneous transfers into shared destinations, may vary.

## Reproduce

Use the static 15M checkpoint and ClimbMix validation stream described in [the reproduction guide](../../reproduction.md). Weights and data are external. The reports include input and checkpoint hashes. From the repository root with CUDA, PyTorch and Triton run

```bash
python -m pytest -q tests/test_rkhs.py
python -m experiments.benchmark_rkhs --checkpoint "$CKPT" --val-bin "$VAL" --out runs/rkhs_4096.json --length 4096 --repeats 3
for N in 8192 16384 32768; do
    python -m experiments.benchmark_rkhs --checkpoint "$CKPT" --val-bin "$VAL" --out "runs/rkhs_$N.json" --length "$N" --fast-only --repeats 1
done
```

## Interpretation

On one 4K prefix, synchronized median batch-one prefill times were 21.61 s for the reference compressed path, 2.99 s for fused compression and 0.83 s with compression disabled. Both compression paths use compact buffers. The isolated fit comparison replays 69 batches selected from the same fused execution, excluding search and transfers. Each timing is the mean milliseconds per batch in one replay. The median of five replays fell from 14.71 to 0.0444 ms. On the same 5,585 candidates the two fits gave identical decisions under a common gate. In three full trials the retained slot counts differed by at most one. No top predictions differed on the last 128 positions.

| Prefix | Dense requirement (MiB) | Fused resident buffers (MiB) | Reduction |
| --- | ---: | ---: | ---: |
| 4K | 64.5 | 40.9 | 36.6% |
| 8K | 129.0 | 74.7 | 42.1% |
| 16K | 258.0 | 129.3 | 49.9% |
| 32K | 516.0 | 226.9 | 56.0% |

Each length uses one prefix. The denominator is dense_live_bytes, the exact cost of 129 FP32 scalars per token and head including the damping coordinate. The numerator is allocated_bytes in fused mode across all cache buffers including spare capacity. Dense mode also preallocates unused far-field space, so its allocated_bytes would overstate savings. These measurements exclude temporary workspaces and model weights. They do not measure peak device memory or decoding throughput.
